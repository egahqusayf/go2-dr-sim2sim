"""Definisi level domain randomization (Fase 2) + task gym per level & per ablation.

Semua level = P07Go2FlatEnvCfg (Fase 1: Go2 flat resmi + reward tinggi base & kontak paha/betis)
dengan aktuator RandomizedDCMotor dan rentang DR di bawah. Noise observasi (default Isaac Lab)
AKTIF di semua level, supaya yang dibandingkan hanya randomisasi DINAMIKA.

Parameter (5 kelompok, juga unit ablation):
  friction : koefisien gesek statis semua body robot; dinamis = 0,75 x statis
  mass     : pengali massa base (log-uniform) + offset COM base x,y
  motor    : pengali batas torsi motor (stall & continuous)
  latency  : delay perintah aktuator [step fisika, 5 ms]
  push     : dorongan kecepatan base x,y tiap 10-15 s [m/s]
"""

from __future__ import annotations

import gymnasium as gym

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.utils import preset

from .actuators import RandomizedDCMotorCfg
from .go2_flat import P07Go2FlatEnvCfg, P07Go2FlatPPORunnerCfg

NOMINAL_FRICTION = 0.8

LEVELS: dict[str, dict] = {
    "none": dict(friction=(0.8, 0.8), mass=(1.0, 1.0), com=0.00, motor=(1.0, 1.0), latency=(0, 0), push=0.0),
    "narrow": dict(friction=(0.6, 1.0), mass=(0.9, 1.1), com=0.02, motor=(0.9, 1.1), latency=(0, 1), push=0.3),
    "medium": dict(friction=(0.4, 1.25), mass=(0.8, 1.25), com=0.05, motor=(0.8, 1.2), latency=(0, 3), push=0.5),
    "wide": dict(friction=(0.2, 1.5), mass=(0.6, 1.6), com=0.08, motor=(0.6, 1.4), latency=(0, 6), push=1.0),
}
GROUPS = ["friction", "mass", "motor", "latency", "push"]
ABLATION_BASE = "wide"


def apply_dr(cfg: P07Go2FlatEnvCfg, level: str, drop: str | None = None) -> None:
    """Pasang rentang DR `level`; jika `drop` diberikan, kelompok itu dikembalikan ke nilai 'none'."""
    p = dict(LEVELS[level])
    if drop is not None:
        none = LEVELS["none"]
        keys = {"friction": ["friction"], "mass": ["mass", "com"], "motor": ["motor"], "latency": ["latency"],
                "push": ["push"]}[drop]
        for k in keys:
            p[k] = none[k]
    ev = cfg.events
    f0, f1 = p["friction"]
    ev.physics_material.params["static_friction_range"] = (f0, f1)
    ev.physics_material.params["dynamic_friction_range"] = (0.75 * f0, 0.75 * f1)
    ev.add_base_mass.params.update(mass_distribution_params=p["mass"], operation="scale", distribution="log_uniform")
    # base_com adalah preset (PhysX: EventTerm, newton_mjwarp: None) -> ganti seluruhnya
    c, cz = p["com"], 0.01 if p["com"] > 0 else 0.0
    ev.base_com = preset(
        default=EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base"),
                    "com_range": {"x": (-c, c), "y": (-c, c), "z": (-cz, cz)}},
        ),
        newton_mjwarp=None,
    )
    if p["push"] > 0:
        v = p["push"]
        ev.push_robot.params["velocity_range"] = {"x": (-v, v), "y": (-v, v)}
    else:
        ev.push_robot = None
    old = cfg.scene.robot.actuators["base_legs"]
    new = RandomizedDCMotorCfg(strength_range=p["motor"], min_delay=p["latency"][0], max_delay=p["latency"][1])
    for name in old.__dataclass_fields__:  # salin SEMUA field DCMotorCfg (kp, kd, limit, armature, ...)
        if name != "class_type":
            setattr(new, name, getattr(old, name))
    cfg.scene.robot.actuators["base_legs"] = new
    cfg.dr_params = p  # disimpan ke params/env.yaml oleh train.py untuk jejak


_TASKS: list[str] = []


def _register(level: str, drop: str | None):
    tag = level if drop is None else f"{level}-no{drop}"
    env_name, agent_name = f"EnvCfg_{tag.replace('-', '_')}", f"PPO_{tag.replace('-', '_')}"

    def env_post_init(self):
        P07Go2FlatEnvCfg.__post_init__(self)
        apply_dr(self, level, drop)

    def agent_post_init(self):
        P07Go2FlatPPORunnerCfg.__post_init__(self)
        self.experiment_name = f"p07_dr_{tag.replace('-', '_')}"
        self.max_iterations = 1000

    env_cls = configclass(type(env_name, (P07Go2FlatEnvCfg,), {"__post_init__": env_post_init, "dr_params": None}))
    agent_cls = configclass(type(agent_name, (P07Go2FlatPPORunnerCfg,), {"__post_init__": agent_post_init}))
    globals()[env_name], globals()[agent_name] = env_cls, agent_cls
    task = f"P07-Go2-DR-{tag}-v0"
    gym.register(
        id=task,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:{env_name}", "rsl_rl_cfg_entry_point": f"{__name__}:{agent_name}"},
    )
    _TASKS.append(task)


for _lvl in LEVELS:
    _register(_lvl, None)
for _g in GROUPS:
    _register(ABLATION_BASE, _g)
