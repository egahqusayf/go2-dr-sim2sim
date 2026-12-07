"""Fase 3: simpan referensi dari Isaac Lab untuk runner MuJoCo.

  1. dinamika Go2 di PhysX: urutan sendi, armature, friction, batas sendi, massa & inersia per body
  2. spesifikasi grid Fase 2: sel, 24 perintah kecepatan tetap, arah dorongan per env (generator seed 0,
     identik dengan eval_grid_isaaclab.py)
  3. trajektori acuan: 1 env, policy diberikan, perintah tetap, tanpa DR & noise -> log obs/aksi/state per step
     untuk membandingkan langkah-demi-langkah dengan MuJoCo

    ./isaaclab.sh -p <repo>/scripts/dump_isaac_reference.py --headless --checkpoint <run>/model_999.pt
Keluaran: notes/isaac_go2_dynamics.json, configs/grid_spec.json, results/sim2sim/isaac_ref_traj.npz
"""

import argparse
import json
import math
import sys
from importlib import metadata
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p07_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from grid_spec import build_cells  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="P07-Go2-DR-none-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--envs_per_cell", type=int, default=24)
parser.add_argument("--ref_cmd", type=float, nargs=3, default=[0.6, 0.0, 0.3])
parser.add_argument("--ref_steps", type=int, default=250)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def tt(x):
    return x.torch if hasattr(x, "torch") else x


def L(x):
    return tt(x).detach().cpu().numpy().tolist()


def main():
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    # ---- 2. spesifikasi grid (tidak butuh simulasi) -----------------------------------------------
    cells = build_cells()
    k = args_cli.envs_per_cell
    n = len(cells) * k
    gen = torch.Generator(device="cpu").manual_seed(0)
    cmd_set = torch.rand(k, 3, generator=gen) * 2 - 1
    theta = torch.rand(n, generator=gen) * 2 * math.pi
    spec = dict(envs_per_cell=k, num_envs=n, cells=cells, commands=cmd_set.tolist(), push_theta=theta.tolist(),
                note="env e: sel e // k, perintah commands[e % k], arah dorongan push_theta[e]")
    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs" / "grid_spec.json").write_text(json.dumps(spec))

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point"),
                                             metadata.version("rsl-rl-lib"))
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = 1
        env_cfg.seed = 0
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.events.push_robot = None
        c = env_cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1e6, 1e6)
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        uw = env.unwrapped
        robot = uw.scene["robot"]
        # ---- 1. dinamika -----------------------------------------------------------------------
        d = robot.data
        dyn = dict(
            joint_names=robot.joint_names, body_names=robot.body_names,
            joint_armature=L(d.joint_armature)[0], joint_friction_coeff=L(d.joint_friction_coeff)[0],
            joint_pos_limits=L(d.joint_pos_limits)[0], soft_joint_pos_limits=L(d.soft_joint_pos_limits)[0],
            joint_vel_limits=L(d.joint_vel_limits)[0], joint_effort_limits=L(d.joint_effort_limits)[0],
            joint_stiffness_sim=L(d.joint_stiffness)[0], joint_damping_sim=L(d.joint_damping)[0],
            default_joint_pos=L(d.default_joint_pos)[0],
            body_mass=L(d.body_mass)[0], body_inertia_diag=[r[0::4] for r in np.array(L(d.body_inertia)[0])
                                                            .reshape(-1, 9).tolist()],
            total_mass=float(tt(d.body_mass).sum()), physics_dt=uw.physics_dt, step_dt=uw.step_dt,
            decimation=env_cfg.decimation, action_scale=env_cfg.actions.joint_pos.scale,
            init_pos=list(env_cfg.scene.robot.init_state.pos), gravity=list(env_cfg.sim.gravity),
            terminations=list(uw.termination_manager.active_terms),
            reset_base=str(env_cfg.events.reset_base.params),
        )
        (ROOT / "notes" / "isaac_go2_dynamics.json").write_text(json.dumps(dyn, indent=1))
        print("DYN", {kk: dyn[kk] for kk in ["joint_armature", "joint_friction_coeff", "total_mass"]})

        # ---- 3. trajektori acuan ---------------------------------------------------------------
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=uw.device)
        runner.load(str(Path(args_cli.checkpoint).resolve()))
        policy = runner.get_inference_policy(device=uw.device)
        env.reset()
        cmd_term = uw.command_manager.get_term("base_velocity")
        cmd_term.vel_command_b[:] = torch.tensor(args_cli.ref_cmd, device=uw.device)
        obs = env.get_observations()
        log = {kk: [] for kk in ["obs", "act", "root_pos", "root_quat", "joint_pos", "joint_vel", "torque"]}
        with torch.inference_mode():
            for _ in range(args_cli.ref_steps):
                o = tt(obs["policy"] if isinstance(obs, dict) or hasattr(obs, "keys") else obs)
                a = policy(obs)
                log["obs"].append(o[0].cpu().numpy())
                log["act"].append(a[0].cpu().numpy())
                obs, _, dones, _ = env.step(a)
                log["root_pos"].append((tt(d.root_pos_w)[0] - uw.scene.env_origins[0]).cpu().numpy())
                log["root_quat"].append(tt(d.root_quat_w)[0].cpu().numpy())
                log["joint_pos"].append(tt(d.joint_pos)[0].cpu().numpy())
                log["joint_vel"].append(tt(d.joint_vel)[0].cpu().numpy())
                log["torque"].append(tt(d.applied_torque)[0].cpu().numpy())
                if bool(dones[0]):
                    break
        out = ROOT / "results" / "sim2sim"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "isaac_ref_traj.npz", cmd=np.array(args_cli.ref_cmd), **{kk: np.array(v) for kk, v in log.items()})
        print("REF_DONE steps", len(log["act"]), "final pos", log["root_pos"][-1])
        env.close()


if __name__ == "__main__":
    main()
