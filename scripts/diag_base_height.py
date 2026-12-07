import argparse, sys
from importlib import metadata
import gymnasium as gym
import torch
import isaaclab_tasks  # noqa
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

p = argparse.ArgumentParser(); p.add_argument("--checkpoint"); p.add_argument("--out")
add_launcher_args(p); a, h = setup_preset_cli(p); sys.argv = [sys.argv[0]] + h
T = "Isaac-Velocity-Flat-Unitree-Go2-v0"

def tt(x): return x.torch if hasattr(x, "torch") else x

def main():
    from PIL import Image
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    cfg, _ = resolve_task_config(T, "")
    ag = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(T, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
    with launch_simulation(cfg, a):
        cfg.scene.num_envs = 1; cfg.events.push_robot = None
        cfg.events.reset_base.params["pose_range"] = {"x": (0, 0), "y": (0, 0), "yaw": (0, 0)}
        cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        c = cfg.commands.base_velocity; c.rel_standing_envs = 0.0
        c.ranges.lin_vel_x = (1.0, 1.0); c.ranges.lin_vel_y = (0, 0); c.ranges.ang_vel_z = (0, 0); c.ranges.heading = (0, 0)
        cfg.viewer.eye = (1.5, -3.0, 0.8); cfg.viewer.lookat = (1.5, 0.0, 0.2)  # kamera TETAP di dunia
        env = RslRlVecEnvWrapper(gym.make(T, cfg=cfg, render_mode="rgb_array"))
        uw = env.unwrapped; r = uw.scene["robot"]
        run = OnPolicyRunner(env, ag.to_dict(), log_dir=None, device=uw.device); run.load(a.checkpoint)
        pol = run.get_inference_policy(device=uw.device)
        env.reset(); obs = env.get_observations(); shots = []
        with torch.inference_mode():
            for i in range(200):
                act = torch.zeros(1, 12, device=uw.device) if i < 100 else pol(obs)
                obs, *_ = env.step(act)
                f = uw.render()
                if i in (60, 99, 130, 160, 199):
                    pos = tt(r.data.root_pos_w)[0].tolist(); q = tt(r.data.joint_pos)[0]
                    feet = tt(r.data.body_pos_w)[0][[r.body_names.index(n) for n in ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]], 2]
                    print(f"DIAG step={i} mode={'zero' if i < 100 else 'policy'} base=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.3f}) "
                          f"thigh={q[4:8].mean():.2f} calf={q[8:12].mean():.2f} feet_z={[round(x, 3) for x in feet.tolist()]}")
                    if f is not None: shots.append(Image.fromarray(f).resize((480, 270)))
        s = Image.new("RGB", (480 * len(shots), 270))
        for k, im in enumerate(shots): s.paste(im, (480 * k, 0))
        s.save(a.out); print("saved", a.out)
        env.close()

if __name__ == "__main__":
    main()
