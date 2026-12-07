"""Fase 0: inspeksi env Go2 di Isaac Lab (urutan sendi, dimensi obs/aksi, dt, event DR) + render 1 frame.

Jalankan dari folder IsaacLab:
    ./isaaclab.sh -p <repo>/scripts/inspect_isaaclab_go2.py --headless --enable_cameras --num_envs 16
"""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-Unitree-Go2-v0")
parser.add_argument("--num_envs", type=int, default=16)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.scene.env_spacing = 1.5
        env_cfg.viewer.eye = (3.5, 3.5, 2.2)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.2)
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
        uw = env.unwrapped
        robot = uw.scene["robot"]

        info = {
            "task": args_cli.task,
            "obs_space": str(env.observation_space),
            "action_space": str(env.action_space),
            "physics_dt": uw.physics_dt,
            "step_dt (control)": uw.step_dt,
            "decimation": env_cfg.decimation,
            "episode_length_s": env_cfg.episode_length_s,
            "joint_names (Isaac order)": robot.joint_names,
            "body_names": robot.body_names,
            "default_joint_pos": robot.data.default_joint_pos[0].tolist(),
            "action_scale": env_cfg.actions.joint_pos.scale,
            "obs_terms": list(uw.observation_manager.active_terms["policy"]),
            "obs_term_dims": uw.observation_manager.group_obs_term_dim["policy"],
            "event_terms": {m: uw.event_manager.active_terms[m] for m in uw.event_manager.active_terms},
            "actuator": str(type(robot.actuators["base_legs"]).__name__),
        }
        print(json.dumps(info, indent=2, default=str))
        (ROOT / "notes" / "isaaclab_go2_spec.json").write_text(json.dumps(info, indent=2, default=str))

        env.reset()
        with torch.inference_mode():
            frame = None
            for i in range(120):  # zero action = berdiri di pose default
                env.step(torch.zeros(env.action_space.shape, device=uw.device))
                if i >= 60:  # renderer RTX butuh beberapa frame pemanasan
                    frame = env.render()
        if frame is not None:
            print("frame mean intensity:", float(frame.mean()))
            from PIL import Image

            Image.fromarray(frame).save(OUT / "fase0_isaaclab_go2_flat.png")
            print("saved", OUT / "fase0_isaaclab_go2_flat.png")
        env.close()


if __name__ == "__main__":
    main()
