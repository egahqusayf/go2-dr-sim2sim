"""Task Isaac Lab khusus Project 7 (didaftarkan ke gymnasium saat modul ini di-import)."""

import gymnasium as gym

gym.register(
    id="P07-Go2-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_flat:P07Go2FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.go2_flat:P07Go2FlatPPORunnerCfg",
    },
)

from . import dr_levels  # noqa: E402,F401  (P07-Go2-DR-{none,narrow,medium,wide}-v0 & P07-Go2-DR-wide-no{grup}-v0)
