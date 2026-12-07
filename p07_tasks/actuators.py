"""DCMotor + randomisasi kekuatan motor & latensi aktuator per env (Project 7, Fase 2).

Torsi = PD (kp, kd) -> clip kurva torsi-kecepatan DC, IDENTIK dengan isaaclab DCMotor, kecuali:
  * batas torsi (saturation_effort & effort_limit) dikali skala kekuatan s_e  (per env)
  * perintah posisi/kecepatan/effort ditunda d_e step fisika (1 step = sim.dt = 5 ms)  (per env)
s_e ~ U(strength_range), d_e ~ U{min_delay..max_delay} di-sampel ulang tiap reset env.
Dengan strength_range=(1,1) dan delay 0, perilakunya sama persis dengan DCMotor.

Untuk evaluasi: panggil `set_fixed_params(strength, delay)` (tensor per env) -> nilai dikunci, tidak
di-sampel ulang saat reset.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.actuators import DCMotor
from isaaclab.actuators.actuator_pd_cfg import DCMotorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions


class RandomizedDCMotor(DCMotor):
    cfg: RandomizedDCMotorCfg

    def __init__(self, cfg: RandomizedDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        n, dev = self._num_envs, self._device
        self.strength = torch.ones(n, 1, device=dev)
        self.delay = torch.zeros(n, dtype=torch.int, device=dev)
        hist = max(int(cfg.max_delay), 1)
        self._pos_buf = DelayBuffer(hist, n, device=dev)
        self._vel_buf = DelayBuffer(hist, n, device=dev)
        self._eff_buf = DelayBuffer(hist, n, device=dev)
        self._fixed = False
        self._all = torch.arange(n, device=dev)

    # ---- API evaluasi -------------------------------------------------------------------------
    def set_fixed_params(self, strength: torch.Tensor, delay_steps: torch.Tensor):
        """Kunci kekuatan [-] & delay [step fisika] per env (shape (num_envs,)); tidak diacak lagi saat reset."""
        if int(delay_steps.max()) > self._pos_buf.history_length:
            raise ValueError(f"delay {int(delay_steps.max())} > kapasitas buffer {self._pos_buf.history_length}")
        self._fixed = True
        self.strength[:, 0] = strength.to(self._device).float()
        self.delay[:] = delay_steps.to(self._device).int()
        self._apply_delay(self._all)

    # ---- internal --------------------------------------------------------------------------------
    def _apply_delay(self, env_ids):
        lag = self.delay[env_ids]
        for b in (self._pos_buf, self._vel_buf, self._eff_buf):
            b.set_time_lag(lag, env_ids)
            b.reset(env_ids)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        if env_ids is None or env_ids == slice(None):
            env_ids = self._all
        env_ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
        if not self._fixed:
            lo, hi = self.cfg.strength_range
            self.strength[env_ids, 0] = torch.empty(len(env_ids), device=self._device).uniform_(lo, hi)
            self.delay[env_ids] = torch.randint(
                self.cfg.min_delay, self.cfg.max_delay + 1, (len(env_ids),), device=self._device, dtype=torch.int
            )
        self._apply_delay(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        control_action.joint_positions = self._pos_buf.compute(control_action.joint_positions)
        control_action.joint_velocities = self._vel_buf.compute(control_action.joint_velocities)
        control_action.joint_efforts = self._eff_buf.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        s = self.strength  # (n,1)
        self._joint_vel[:] = torch.clip(self._joint_vel, min=-self._vel_at_effort_lim, max=self._vel_at_effort_lim)
        top = s * self._saturation_effort * (1.0 - self._joint_vel / self.velocity_limit)
        bottom = s * self._saturation_effort * (-1.0 - self._joint_vel / self.velocity_limit)
        lim = s * self.effort_limit
        max_effort = torch.minimum(top, lim)
        min_effort = torch.maximum(bottom, -lim)
        return torch.clip(effort, min=min_effort, max=max_effort)


@configclass
class RandomizedDCMotorCfg(DCMotorCfg):
    class_type: type = RandomizedDCMotor
    strength_range: tuple[float, float] = (1.0, 1.0)
    """Rentang pengali batas torsi [-], di-sampel per env tiap reset."""
    min_delay: int = 0
    """Delay minimum [step fisika]."""
    max_delay: int = 0
    """Delay maksimum [step fisika] (juga ukuran buffer)."""
