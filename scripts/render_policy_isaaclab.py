"""Render policy Go2 terlatih di Isaac Lab -> GIF + filmstrip (kamera mengikuti robot env 0).

    ./isaaclab.sh -p <repo>/scripts/render_policy_isaaclab.py --headless --enable_cameras \
        --checkpoint <run>/model_299.pt --out_name fase1_baseline_s0
"""

import argparse
import sys
from importlib import metadata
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
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out_name", default="policy")
parser.add_argument("--steps", type=int, default=250, help="Jumlah step kontrol (50 Hz) -> 5 s.")
parser.add_argument("--vx", type=float, default=1.0, help="Perintah kecepatan maju tetap [m/s].")
parser.add_argument("--zero_init_vel", action="store_true", help="Mulai diam (untuk video berdampingan dengan MuJoCo).")
parser.add_argument("--agent_task", default=None, help="Task asal checkpoint (config jaringan); default = --task.")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    from PIL import Image
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    agent_cfg = handle_deprecated_rsl_rl_cfg(
        load_cfg_from_registry(args_cli.agent_task or args_cli.task, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib")
    )
    with launch_simulation(env_cfg, args_cli):
        env_cfg.seed = 7
        env_cfg.scene.num_envs = 1
        env_cfg.events.push_robot = None
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0, 0), "y": (0, 0), "yaw": (0, 0)}
        env_cfg.observations.policy.enable_corruption = False
        if args_cli.zero_init_vel:
            env_cfg.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in
                                                                  ["x", "y", "z", "roll", "pitch", "yaw"]}
        cmd = env_cfg.commands.base_velocity
        cmd.rel_standing_envs = 0.0
        cmd.ranges.lin_vel_x = (args_cli.vx, args_cli.vx)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        if hasattr(cmd.ranges, "heading"):
            cmd.ranges.heading = (0.0, 0.0)
        # kamera dunia TETAP yang mencakup lintasan 0..5 m (robot berjalan lurus ke +x)
        L = args_cli.vx * args_cli.steps * 0.02
        env_cfg.viewer.eye = (L / 2, -max(2.5, 0.9 * L), 0.9)
        env_cfg.viewer.lookat = (L / 2, 0.0, 0.2)
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array"))
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.unwrapped.device)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        env.reset()
        try:  # intrinsik & pose kamera viewport (untuk menyamakan kamera MuJoCo)
            import omni.usd
            from pxr import UsdGeom
            cam = UsdGeom.Camera(omni.usd.get_context().get_stage().GetPrimAtPath("/OmniverseKit_Persp"))
            tf = UsdGeom.Xformable(cam.GetPrim()).ComputeLocalToWorldTransform(0)
            print("CAMERA focal", cam.GetFocalLengthAttr().Get(), "hap", cam.GetHorizontalApertureAttr().Get(),
                  "vap", cam.GetVerticalApertureAttr().Get(), "pos", list(tf.ExtractTranslation()))
        except Exception as e:  # noqa: BLE001
            print("CAMERA ?", e)
        obs = env.get_observations()
        frames = []
        uw = env.unwrapped
        robot = uw.scene["robot"]

        def tt(x):
            return x.torch if hasattr(x, "torch") else x

        heights, vxs = [], []
        with torch.inference_mode():
            for i in range(args_cli.steps + 30):
                obs, *_ = env.step(policy(obs))
                p = tt(robot.data.root_pos_w)[0].tolist()
                heights.append(p[2])
                vxs.append(float(tt(robot.data.root_lin_vel_b)[0, 0]))
                f = uw.render()
                if i >= 30 and f is not None and i % 2 == 0:  # 30 step pemanasan renderer; GIF 25 fps
                    frames.append(Image.fromarray(f).resize((640, 360)))
        h, v = torch.tensor(heights[30:]), torch.tensor(vxs[30:])
        print(f"BASE_HEIGHT mean={h.mean():.3f} min={h.min():.3f} max={h.max():.3f} m | vx mean={v.mean():.3f} m/s")
        out = ROOT / "results" / "figures"
        frames[0].save(out / f"{args_cli.out_name}.gif", save_all=True, append_images=frames[1:], duration=40, loop=0)
        pick = [frames[k] for k in range(0, len(frames), max(1, len(frames) // 5))][:5]
        strip = Image.new("RGB", (640 * len(pick), 360))
        for k, fr in enumerate(pick):
            strip.paste(fr, (640 * k, 0))
        strip.save(out / f"{args_cli.out_name}_filmstrip.png")
        print("saved", out / f"{args_cli.out_name}.gif")
        env.close()


if __name__ == "__main__":
    main()
