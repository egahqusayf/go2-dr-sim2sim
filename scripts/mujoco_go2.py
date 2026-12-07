"""Runner MuJoCo untuk policy Go2 dari Isaac Lab (Fase 3, sim-to-sim).

Konvensi disamakan dengan task Isaac Lab P07-Go2-*:
  * kontrol 50 Hz (dt fisika 5 ms, decimation 4); aksi -> target = q_default + 0,25 * aksi (tanpa clip)
  * aktuator = DCMotor Isaac Lab yang dihitung di Python tiap step fisika:
        tau = kp (q* - q) - kd qd,  kp 25, kd 0,5, lalu clip kurva torsi-kecepatan (saturasi 23,5 N m,
        v_lim 30 rad/s) x kekuatan motor; target q* bisa ditunda d step fisika (latensi)
  * observasi 48 = [v_COM base (frame base), omega base (frame base), gravitasi terproyeksi, perintah,
        q - q_default, qd, aksi terakhir]  dalam URUTAN SENDI ISAAC (hip x4, thigh x4, calf x4)
  * terminasi ('jatuh'): badan ATAU kepala menyentuh lantai > 1 N (Isaac: body base + Head_upper/Head_lower),
    atau batas waktu 20 s

Varian model (lihat build_model):
  matched   : Menagerie Go2 disamakan dengan Isaac (damping/frictionloss/armature sendi 0, massa calf 0,194 kg,
              semua geom kolisi pakai gesekan uji, condim 3). Sisa celah = mesin fisika (kontak & solver).
  menagerie : model Menagerie asli (damping 2, frictionloss 0,2, armature 0,01, massa asli, hanya kaki bergesekan),
              hanya timestep & gesekan kaki yang diatur -> "robot lain dengan model sedikit berbeda".
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "third_party" / "mujoco_menagerie" / "unitree_go2" / "scene.xml"

ISAAC_JOINTS = [f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
DEFAULT_Q = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])
KP, KD, SAT, EFF_LIM, VEL_LIM = 25.0, 0.5, 23.5, 23.5, 30.0
VEL_AT_EFF_LIM = VEL_LIM * (1.0 + EFF_LIM / SAT)
ACTION_SCALE, DT, DECIMATION, EPISODE_S, INIT_Z = 0.25, 0.005, 4, 20.0, 0.4
ISAAC_CALF_MASS = 0.154 + 0.040  # calf + foot (body terpisah di Isaac)
VARIANTS = ("matched", "menagerie")


def build_model(variant: str = "matched") -> mujoco.MjModel:
    assert variant in VARIANTS, variant
    spec = mujoco.MjSpec.from_file(str(SCENE))
    spec.option.timestep = DT
    for act in spec.actuators:  # torsi dibatasi oleh model DCMotor di Python
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    if variant == "matched":
        for j in spec.joints:
            if j.name.endswith("_joint"):
                j.damping = [0.0, 0.0, 0.0]
                j.armature = 0.0
                j.frictionloss = 0.0
        for leg in ("FL", "FR", "RL", "RR"):
            b = spec.body(f"{leg}_calf")
            r = ISAAC_CALF_MASS / b.mass
            b.mass = ISAAC_CALF_MASS
            b.inertia = [x * r for x in b.inertia]
    return spec.compile()


class Go2Sim:
    """Satu robot Go2 di MuJoCo; parameter uji diatur ulang per episode lewat reset()."""

    def __init__(self, variant: str = "matched"):
        self.variant = variant
        self.m = build_model(variant)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in ISAAC_JOINTS])
        self.vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in ISAAC_JOINTS])
        self.act_id = np.array([m.actuator(n.replace("_joint", "")).id for n in ISAAC_JOINTS])
        self.base = m.body("base").id
        self.floor = m.geom("floor").id
        col = (m.geom_contype > 0) | (m.geom_conaffinity > 0)
        self.robot_col = np.where(col & (m.geom_bodyid > 0))[0]
        # 'jatuh' = geom kolisi body base (badan + kepala) menyentuh lantai; di Isaac setara body base + Head_*
        self.base_col = set(np.where(col & (m.geom_bodyid == self.base))[0].tolist())
        self.foot = np.array([m.geom(n).id for n in ("FL", "FR", "RL", "RR")])
        # nilai asli untuk dipulihkan tiap reset
        self._mass0 = m.body_mass[self.base].copy()
        self._inertia0 = m.body_inertia[self.base].copy()
        self._friction0 = m.geom_friction.copy()
        self._condim0 = m.geom_condim.copy()
        self.total_mass0 = float(m.body_mass.sum())
        self.max_delay = 10
        self._buf = np.zeros((self.max_delay + 1, 12))

    # ---- parameter uji ------------------------------------------------------------------------
    def set_params(self, friction=0.8, mass=1.0, motor=1.0, latency=0):
        m = self.m
        m.body_mass[self.base] = self._mass0 * mass
        m.body_inertia[self.base] = self._inertia0 * mass
        m.geom_friction[:] = self._friction0
        m.geom_condim[:] = self._condim0
        if self.variant == "matched":
            # Isaac: gesekan semua body robot = f, lantai 1,0 dengan mode 'multiply' -> efektif f
            m.geom_friction[self.robot_col, 0] = friction
            m.geom_friction[self.robot_col, 1:] = 0.0
            m.geom_condim[self.robot_col] = 3
            m.geom_friction[self.floor, 0] = friction
        else:
            m.geom_friction[self.foot, 0] = friction  # kaki punya priority 1 -> gesekannya yang dipakai
        self.strength = motor
        self.delay = int(latency)
        self.total_mass = float(m.body_mass.sum())

    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [0.0, 0.0, INIT_Z]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.qadr] = DEFAULT_Q
        mujoco.mj_forward(m, d)
        self.last_action = np.zeros(12)
        self._buf[:] = DEFAULT_Q  # DelayBuffer Isaac: riwayat diisi nilai pertama
        self._buf_i = 0

    # ---- state & observasi (konvensi Isaac Lab) -----------------------------------------------------
    def rot(self):
        return self.d.xmat[self.base].reshape(3, 3)

    def base_lin_vel_b(self):
        d, R = self.d, self.rot()
        w_world = R @ d.qvel[3:6]
        r = d.xipos[self.base] - d.xpos[self.base]
        v_com = d.qvel[0:3] + np.cross(w_world, r)
        return R.T @ v_com

    def base_ang_vel_b(self):
        return self.d.qvel[3:6].copy()

    def projected_gravity(self):
        return self.rot().T @ np.array([0.0, 0.0, -1.0])

    def joint_pos(self):
        return self.d.qpos[self.qadr].copy()

    def joint_vel(self):
        return self.d.qvel[self.vadr].copy()

    def obs(self, cmd):
        return np.concatenate([self.base_lin_vel_b(), self.base_ang_vel_b(), self.projected_gravity(), cmd,
                               self.joint_pos() - DEFAULT_Q, self.joint_vel(), self.last_action]).astype(np.float32)

    def base_height(self):
        return float(self.d.qpos[2])

    # ---- aktuator + langkah -------------------------------------------------------------------------
    def _torque(self, target):
        q, qd = self.joint_pos(), self.joint_vel()
        tau = KP * (target - q) - KD * qd
        s = self.strength
        v = np.clip(qd, -VEL_AT_EFF_LIM, VEL_AT_EFF_LIM)
        top = np.minimum(s * SAT * (1.0 - v / VEL_LIM), s * EFF_LIM)
        bot = np.maximum(s * SAT * (-1.0 - v / VEL_LIM), -s * EFF_LIM)
        return np.clip(tau, bot, top)

    def step(self, action):
        """Satu langkah kontrol (4 step fisika). Return (torsi terakhir, base_contact)."""
        self.last_action = np.asarray(action, dtype=np.float64)
        target = DEFAULT_Q + ACTION_SCALE * self.last_action
        n = len(self._buf)
        for _ in range(DECIMATION):
            self._buf_i = (self._buf_i + 1) % n
            self._buf[self._buf_i] = target
            tq = self._torque(self._buf[(self._buf_i - self.delay) % n])
            self.d.ctrl[self.act_id] = tq
            mujoco.mj_step(self.m, self.d)
        return tq, self.base_contact()

    def base_contact(self, thresh=1.0):
        d = self.d
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in self.base_col and c.geom2 == self.floor) or (c.geom2 in self.base_col and c.geom1 == self.floor):
                mujoco.mj_contactForce(self.m, d, i, f6)
                if abs(f6[0]) > thresh:
                    return True
        return False

    def push(self, dvx, dvy):
        self.d.qvel[0] += dvx
        self.d.qvel[1] += dvy


class OnnxPolicy:
    def __init__(self, path):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name

    def __call__(self, obs):
        return self.s.run(None, {self.inp: obs[None, :].astype(np.float32)})[0][0]


def run_episode(sim: Go2Sim, policy, cmd, params, push=0.0, push_theta=0.0, push_time_s=5.0, record=False):
    """Satu episode 20 s, metrik sama dengan eval_grid_isaaclab.py."""
    sim.set_params(**params)
    sim.reset()
    cmd = np.asarray(cmd, dtype=np.float64)
    max_steps = int(EPISODE_S / (DT * DECIMATION))
    push_step = int(push_time_s / (DT * DECIMATION))
    acc = dict(lin=0.0, yaw=0.0, pow=0.0, h=0.0, cot=0.0, cot_n=0)
    steps, fell = 0, False
    rec = [] if record else None
    obs = sim.obs(cmd)
    for i in range(max_steps):
        if i == push_step and push > 0:
            sim.push(push * np.cos(push_theta), push * np.sin(push_theta))
        a = policy(obs)
        tq, contact = sim.step(a)
        steps += 1
        if record:
            rec.append(dict(t=(i + 1) * DT * DECIMATION, qpos=sim.d.qpos.copy(), obs=obs.copy(), act=np.array(a),
                            tq=tq.copy()))
        if contact:
            fell = True
            break
        v = sim.base_lin_vel_b()[:2]
        wz = sim.base_ang_vel_b()[2]
        p = float(np.abs(tq * sim.joint_vel()).sum())
        speed = float(np.linalg.norm(v))
        acc["lin"] += float(np.linalg.norm(cmd[:2] - v))
        acc["yaw"] += abs(cmd[2] - wz)
        acc["pow"] += p
        acc["h"] += sim.base_height()
        if speed > 0.1:
            acc["cot"] += p / (sim.total_mass * 9.81 * max(speed, 0.1))
            acc["cot_n"] += 1
        obs = sim.obs(cmd)
    st = max(steps, 1)
    out = dict(lin_vel_err=acc["lin"] / st, yaw_rate_err=acc["yaw"] / st, fall=float(fell),
               ep_len_s=steps * DT * DECIMATION, power_W=acc["pow"] / st, base_height=acc["h"] / st,
               cot_sum=acc["cot"], cot_n=acc["cot_n"])
    return (out, rec) if record else out
