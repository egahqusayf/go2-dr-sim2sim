"""Go2 flat velocity-tracking untuk Project 7 = config resmi Isaac Lab + 2 perbaikan reward.

Alasan (Fase 1, 2026-12-07): dengan config bawaan, PPO belajar MERAYAP (tinggi base 0,12 m vs
0,28 m saat berdiri; thigh 1,44 rad vs 0,86 rad) karena tidak ada reward tinggi base dan
`undesired_contacts` dinonaktifkan untuk Go2. Gaya merayap tidak realistis untuk Go2 asli dan
membuat hasil sim-to-sim didominasi artefak model kontak.

Perubahan (selain ini SAMA dengan UnitreeGo2FlatEnvCfg / UnitreeGo2FlatPPORunnerCfg):
  + base_height_l2      target 0,30 m, bobot -50
  + undesired_contacts  paha & betis menyentuh tanah (>1 N), bobot -1
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

BASE_HEIGHT_TARGET = 0.30


@configclass
class P07Go2FlatEnvCfg(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.base_height = RewTerm(
            func=mdp.base_height_l2, weight=-50.0, params={"target_height": BASE_HEIGHT_TARGET}
        )
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]), "threshold": 1.0},
        )


@configclass
class P07Go2FlatPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "p07_go2_flat"
