"""Evaluasi ketahanan pada GRID parameter dinamika, semua sel dalam SATU proses (per-env parameter).

Sel uji (default):
  heatmap : gesekan statis {0.1..1.5} x pengali massa base {0.6..2.5}       (motor 1, latensi 0, push 0)
  motor   : pengali batas torsi {0.4..1.2}                                  (sisanya nominal)
  latency : delay aktuator {0..10} step fisika = 0..50 ms                    (sisanya nominal)
  push    : dorongan kecepatan base {0..3} m/s pada t = 5 s, arah acak tetap (sisanya nominal)
Setiap sel = ENVS_PER_CELL env dengan 24 perintah kecepatan TETAP (sama untuk semua sel & metode),
tanpa resampling, tanpa noise observasi, satu episode 20 s per env.

    ./isaaclab.sh -p <repo>/scripts/eval_grid_isaaclab.py --headless --checkpoint <run>/model_999.pt
Hasil: results/eval_grid/<run>__<ckpt>.json  (metrik per sel)
"""

import argparse
import json
import math
import sys
import time
from importlib import metadata
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p07_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from grid_spec import FRICTIONS, LATENCIES, MASSES, PUSH_TIME_S, build_cells  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="P07-Go2-DR-none-v0", help="Task basis (tanpa DR) untuk membangun env uji.")
parser.add_argument("--agent_task", default=None, help="Task asal checkpoint (untuk config jaringan); default = --task.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--envs_per_cell", type=int, default=24)
parser.add_argument("--eval_seed", type=int, default=12345)
parser.add_argument("--export", action="store_true")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def tt(x):
    return x.torch if hasattr(x, "torch") else x


def main():
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.managers import EventTermCfg, SceneEntityCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    import isaaclab.envs.mdp as mdp

    cells = build_cells()
    k = args_cli.envs_per_cell
    n = len(cells) * k
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    agent_cfg = handle_deprecated_rsl_rl_cfg(
        load_cfg_from_registry(args_cli.agent_task or args_cli.task, "rsl_rl_cfg_entry_point"),
        metadata.version("rsl-rl-lib"),
    )
    with launch_simulation(env_cfg, args_cli):
        env_cfg.seed = args_cli.eval_seed
        env_cfg.scene.num_envs = n
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.events.push_robot = None
        act = env_cfg.scene.robot.actuators["base_legs"]
        act.max_delay = max(LATENCIES)
        c = env_cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1e6, 1e6)
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        uw = env.unwrapped
        dev = uw.device
        robot = uw.scene["robot"]
        ckpt = Path(args_cli.checkpoint).resolve()
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=dev)
        runner.load(str(ckpt))
        policy = runner.get_inference_policy(device=dev)
        if args_cli.export:
            runner.export_policy_to_jit(path=str(ckpt.parent / "exported"), filename="policy.pt")
            runner.export_policy_to_onnx(path=str(ckpt.parent / "exported"), filename="policy.onnx")

        # ---- parameter per env ---------------------------------------------------------------
        cell_of = torch.arange(n, device=dev) // k
        par = {key: torch.tensor([cells[i][key] for i in range(len(cells))], device=dev)[cell_of]
               for key in ["friction", "mass", "motor", "latency", "push"]}
        body_all = SceneEntityCfg("robot", body_names=".*")
        body_all.resolve(uw.scene)
        body_base = SceneEntityCfg("robot", body_names="base")
        body_base.resolve(uw.scene)
        for f in FRICTIONS:
            ids = (par["friction"] == f).nonzero().flatten().to(torch.int32)
            prm = dict(asset_cfg=body_all, static_friction_range=(f, f), dynamic_friction_range=(0.75 * f, 0.75 * f),
                       restitution_range=(0.0, 0.0), num_buckets=1)
            term = mdp.randomize_rigid_body_material(EventTermCfg(func=mdp.randomize_rigid_body_material, params=prm), uw)
            term(uw, ids, **prm)
        for m in MASSES:
            ids = (par["mass"] == m).nonzero().flatten().to(torch.int32)
            prm = dict(asset_cfg=body_base, mass_distribution_params=(m, m), operation="scale", distribution="uniform")
            term = mdp.randomize_rigid_body_mass(EventTermCfg(func=mdp.randomize_rigid_body_mass, params=prm), uw)
            term(uw, ids, **prm)
        robot.actuators["base_legs"].set_fixed_params(par["motor"], par["latency"].int())

        gen = torch.Generator(device="cpu").manual_seed(0)
        cmd_set = (torch.rand(k, 3, generator=gen) * 2 - 1).to(dev)  # 24 perintah tetap di [-1,1]^3
        theta = (torch.rand(n, generator=gen) * 2 * math.pi).to(dev)  # arah dorongan tetap
        cmd_term = uw.command_manager.get_term("base_velocity")

        env.reset()
        cmd_term.vel_command_b[:] = cmd_set[torch.arange(n, device=dev) % k]
        obs = env.get_observations()
        total_mass = tt(robot.data.body_mass).sum(dim=1)
        max_steps = int(env_cfg.episode_length_s / uw.step_dt)
        push_step = int(PUSH_TIME_S / uw.step_dt)

        # 'jatuh' = base (terminasi base_contact) ATAU kepala (Head_upper/Head_lower) menyentuh tanah > 1 N.
        # Kepala adalah body terpisah di USD Go2, jadi tidak tercakup terminasi bawaan; definisi ini sama dengan MuJoCo.
        cs = uw.scene.sensors["contact_forces"]
        head_ids = cs.find_bodies("Head_.*")[0]
        print("HEAD_BODIES", [cs.body_names[i] for i in head_ids], flush=True)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        fell = torch.zeros_like(alive)
        steps = torch.zeros(n, device=dev)
        acc = {key: torch.zeros(n, device=dev) for key in ["lin", "yaw", "pow", "h", "cot", "cot_n"]}
        t0 = time.time()
        with torch.inference_mode():
            for i in range(max_steps):
                if i == push_step:
                    ids = (alive & (par["push"] > 0)).nonzero().flatten()
                    ids32 = ids.to(torch.int32)
                    vel = tt(robot.data.root_vel_w).clone()
                    vel[ids, 0] += par["push"][ids] * torch.cos(theta[ids])
                    vel[ids, 1] += par["push"][ids] * torch.sin(theta[ids])
                    robot.write_root_velocity_to_sim_index(root_velocity=vel[ids], env_ids=ids32)
                cmd = cmd_term.vel_command_b.clone()
                obs, _, dones, _ = env.step(policy(obs))
                v = tt(robot.data.root_lin_vel_b)[:, :2]
                wz = tt(robot.data.root_ang_vel_b)[:, 2]
                p = (tt(robot.data.applied_torque) * tt(robot.data.joint_vel)).abs().sum(dim=1)
                d = dones.bool()
                hf = tt(cs.data.net_forces_w_history)[:, :, head_ids]
                head_hit = (torch.linalg.norm(hf, dim=-1).max(dim=1)[0] > 1.0).any(dim=1)
                valid = alive & ~d & ~head_hit
                a = valid.float()
                speed = v.norm(dim=1)
                acc["lin"] += a * (cmd[:, :2] - v).norm(dim=1)
                acc["yaw"] += a * (cmd[:, 2] - wz).abs()
                acc["pow"] += a * p
                acc["h"] += a * (tt(robot.data.root_pos_w)[:, 2] - uw.scene.env_origins[:, 2])
                mv = (valid & (speed > 0.1)).float()
                acc["cot"] += mv * p / (total_mass * 9.81 * speed.clamp(min=0.1))
                acc["cot_n"] += mv
                steps += alive.float()
                fell |= alive & ((d & uw.termination_manager.terminated) | head_hit)
                alive &= ~(d | head_hit)
                if not alive.any():
                    break
        st = steps.clamp(min=1)
        per_env = dict(
            lin_vel_err=acc["lin"] / st, yaw_rate_err=acc["yaw"] / st, fall=fell.float(),
            ep_len_s=steps * uw.step_dt, power_W=acc["pow"] / st, base_height=acc["h"] / st,
        )
        out_cells = []
        for ci, cell in enumerate(cells):
            sl = slice(ci * k, (ci + 1) * k)
            r = dict(cell)
            r["latency_ms"] = cell["latency"] * 1000 * uw.physics_dt
            for key, val in per_env.items():
                r[key if key != "fall" else "fall_rate"] = float(val[sl].mean())
            r["cot"] = float(acc["cot"][sl].sum() / acc["cot_n"][sl].sum().clamp(min=1))
            out_cells.append(r)
        res = dict(checkpoint=str(ckpt), fall_def="base_or_head_contact", eval_seed=args_cli.eval_seed, envs_per_cell=k, num_envs=n,
                   push_time_s=PUSH_TIME_S, eval_wall_s=time.time() - t0, cells=out_cells)
        out = ROOT / "results" / "eval_grid"
        out.mkdir(parents=True, exist_ok=True)
        fn = out / f"{ckpt.parent.name}__{ckpt.stem}.json"
        fn.write_text(json.dumps(res, indent=1))
        nom = [c for c in out_cells if c["group"] == "heatmap" and c["friction"] == 0.8 and c["mass"] == 1.0][0]
        print(f"GRID_DONE {fn} nominal: fall={nom['fall_rate']:.3f} err={nom['lin_vel_err']:.3f} h={nom['base_height']:.3f}")
        env.close()


if __name__ == "__main__":
    main()
