"""Evaluasi policy Go2 (rsl_rl) di Isaac Lab dengan seed tetap & parameter dinamika yang bisa digeser.

Metrik (dihitung pada episode PERTAMA tiap env, lalu dirata-rata):
  - lin_vel_err   : rata-rata ||v_xy_cmd - v_xy|| [m/s] selama robot hidup
  - yaw_rate_err  : rata-rata |w_z_cmd - w_z| [rad/s]
  - fall_rate     : fraksi env yang terminasi (base menyentuh tanah) sebelum time-out
  - ep_len_s      : panjang episode rata-rata [s] (maks = episode_length_s)
  - power_W       : daya mekanik rata-rata sum_j |tau_j * qd_j| [W]
  - base_height   : tinggi base rata-rata [m] (deteksi gaya merayap; berdiri default ~0,28 m)
  - cot           : cost of transport = power / (m g |v|), hanya saat |v| > 0.1 m/s

Evaluasi default = kondisi NOMINAL bersih: gesekan 0.8/0.6, massa x1.0, COM nol, tanpa dorongan,
tanpa noise observasi. Semua nilai override dicatat di JSON keluaran.

Contoh (dari folder IsaacLab):
  ./isaaclab.sh -p <repo>/scripts/eval_isaaclab.py --headless --checkpoint <run>/model_299.pt --tag nominal
  ./isaaclab.sh -p <repo>/scripts/eval_isaaclab.py --headless --checkpoint ... --friction 0.3 --mass_scale 1.5
"""

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p07_tasks  # noqa: E402,F401  (task P07-Go2-Flat-v0)
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="P07-Go2-Flat-v0")
parser.add_argument("--checkpoint", required=True, help="Path ke model_*.pt hasil train rsl_rl.")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--eval_seed", type=int, default=12345, help="Seed evaluasi; SAMA untuk semua metode.")
parser.add_argument("--tag", default="nominal")
parser.add_argument("--friction", type=float, default=0.8, help="Gesekan statis; dinamis = 0.75x.")
parser.add_argument("--mass_scale", type=float, default=1.0, help="Pengali massa base.")
parser.add_argument("--motor_strength", type=float, default=1.0, help="Pengali batas torsi motor.")
parser.add_argument("--obs_noise", action="store_true", help="Aktifkan noise observasi seperti saat training.")
parser.add_argument("--export", action="store_true", help="Ekspor policy ke JIT & ONNX di samping checkpoint.")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def tt(x) -> torch.Tensor:
    """ProxyArray (Isaac Lab 3.0) -> torch.Tensor."""
    return x.torch if hasattr(x, "torch") else x


def configure(env_cfg):
    env_cfg.seed = args_cli.eval_seed
    env_cfg.scene.num_envs = args_cli.num_envs
    ev = env_cfg.events
    f = args_cli.friction
    ev.physics_material.params["static_friction_range"] = (f, f)
    ev.physics_material.params["dynamic_friction_range"] = (0.75 * f, 0.75 * f)
    s = args_cli.mass_scale
    ev.add_base_mass.params.update(mass_distribution_params=(s, s), operation="scale", distribution="uniform")
    if getattr(ev, "base_com", None) is not None:
        ev.base_com.params["com_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
    ev.push_robot = None
    ev.base_external_force_torque = None
    env_cfg.observations.policy.enable_corruption = args_cli.obs_noise
    act = env_cfg.scene.robot.actuators["base_legs"]
    act.effort_limit = act.effort_limit * args_cli.motor_strength
    act.saturation_effort = act.saturation_effort * args_cli.motor_strength


def main():
    from rsl_rl.runners import OnPolicyRunner

    from importlib import metadata

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    with launch_simulation(env_cfg, args_cli):
        configure(env_cfg)
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        uw = env.unwrapped
        ckpt = Path(args_cli.checkpoint).resolve()
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=uw.device)
        runner.load(str(ckpt))
        policy = runner.get_inference_policy(device=uw.device)
        if args_cli.export:
            runner.export_policy_to_jit(path=str(ckpt.parent / "exported"), filename="policy.pt")
            runner.export_policy_to_onnx(path=str(ckpt.parent / "exported"), filename="policy.onnx")

        robot = uw.scene["robot"]
        n, dev = uw.num_envs, uw.device
        total_mass = float(tt(robot.data.body_mass)[0].sum())
        max_steps = int(env_cfg.episode_length_s / uw.step_dt)

        env.reset()
        obs = env.get_observations()
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
        steps = torch.zeros(n, device=dev)
        sum_lin = torch.zeros(n, device=dev)
        sum_yaw = torch.zeros(n, device=dev)
        sum_pow = torch.zeros(n, device=dev)
        sum_h = torch.zeros(n, device=dev)
        sum_cot, cnt_cot = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        t0 = time.time()
        with torch.inference_mode():
            for _ in range(max_steps):
                cmd = uw.command_manager.get_command("base_velocity").clone()  # perintah yang dikejar step ini
                obs, _, dones, _ = env.step(policy(obs))
                v = tt(robot.data.root_lin_vel_b)[:, :2]
                wz = tt(robot.data.root_ang_vel_b)[:, 2]
                tau, qd = tt(robot.data.applied_torque), tt(robot.data.joint_vel)
                p = (tau * qd).abs().sum(dim=1)
                speed = v.norm(dim=1)
                d = dones.bool()
                valid = alive & ~d  # env yg selesai di step ini sudah di-reset otomatis -> datanya bukan miliknya
                a = valid.float()
                sum_lin += a * (cmd[:, :2] - v).norm(dim=1)
                sum_yaw += a * (cmd[:, 2] - wz).abs()
                sum_pow += a * p
                sum_h += a * (tt(robot.data.root_pos_w)[:, 2] - uw.scene.env_origins[:, 2])
                moving = valid & (speed > 0.1)
                sum_cot += moving.float() * p / (total_mass * 9.81 * speed.clamp(min=0.1))
                cnt_cot += moving.float()
                steps += alive.float()
                done = d & alive
                fell |= done & uw.termination_manager.terminated
                alive &= ~done
                if not alive.any():
                    break
        st = steps.clamp(min=1)
        res = {
            "tag": args_cli.tag,
            "checkpoint": str(ckpt),
            "eval_seed": args_cli.eval_seed,
            "num_envs": n,
            "params": {
                "friction_static": args_cli.friction,
                "friction_dynamic": 0.75 * args_cli.friction,
                "mass_scale": args_cli.mass_scale,
                "motor_strength": args_cli.motor_strength,
                "obs_noise": args_cli.obs_noise,
                "push": False,
            },
            "robot_total_mass_kg": total_mass,
            "lin_vel_err": float((sum_lin / st).mean()),
            "yaw_rate_err": float((sum_yaw / st).mean()),
            "fall_rate": float(fell.float().mean()),
            "ep_len_s": float((steps * uw.step_dt).mean()),
            "power_W": float((sum_pow / st).mean()),
            "base_height": float((sum_h / st).mean()),
            "cot": float((sum_cot.sum() / cnt_cot.sum().clamp(min=1))),
            "eval_wall_s": time.time() - t0,
        }
        print("EVAL_RESULT " + json.dumps(res))
        out = ROOT / "results" / "eval"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{ckpt.parent.name}__{ckpt.stem}__{args_cli.tag}.json").write_text(json.dumps(res, indent=2))
        env.close()


if __name__ == "__main__":
    main()
