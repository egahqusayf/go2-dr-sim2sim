"""Fase 3, validasi runner MuJoCo terhadap Isaac Lab (policy 'tanpa DR' s0, perintah sama).

    MUJOCO_GL=egl .venv-mujoco/bin/python scripts/validate_mujoco.py
Butuh results/sim2sim/isaac_ref_traj.npz dari dump_isaac_reference.py.
Keluaran:
  results/figures/fase3_validation_traj.png   Isaac vs MuJoCo (matched, menagerie): tinggi, v_x, w_z, sendi, torsi
  results/sim2sim/validation.json
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mujoco_go2 import DECIMATION, DT, ISAAC_JOINTS, VARIANTS, Go2Sim, OnnxPolicy, run_episode  # noqa: E402

LAB = Path.home() / "robotics" / "IsaacLab-3.0-beta2" / "logs" / "rsl_rl"
FIG = ROOT / "results" / "figures"
OUT = ROOT / "results" / "sim2sim"
INK, INK2 = "#191919", "#666666"
COL = {"isaac": "#257de0", "matched": "#f47230", "menagerie": "#00b894"}
LBL = {"isaac": "Isaac Lab (PhysX)", "matched": "MuJoCo matched", "menagerie": "MuJoCo menagerie"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2", "legend.frameon": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def quat_xyzw_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ref = np.load(OUT / "isaac_ref_traj.npz")
    cmd = ref["cmd"]
    n = len(ref["act"])
    t = (np.arange(n) + 1) * DT * DECIMATION
    onnx = sorted(glob.glob(str(LAB / "p07_dr_none" / "*none_s0" / "exported" / "policy.onnx")))[0]
    pol = OnnxPolicy(onnx)

    # Isaac: obs[0:3] v_b, obs[3:6] w_b; obs pada step i adalah state SEBELUM aksi i -> geser 1
    series = {"isaac": dict(h=ref["root_pos"][:, 2], vx=ref["obs"][1:, 0], wz=ref["obs"][1:, 5],
                            q=ref["joint_pos"], tq=ref["torque"])}
    summary = {}
    # sanity: policy ONNX vs policy Isaac pada obs Isaac yang sama
    a_onnx = np.array([pol(o) for o in ref["obs"]])
    summary["onnx_vs_isaac_action_maxabs"] = float(np.abs(a_onnx - ref["act"]).max())

    for v in VARIANTS:
        sim = Go2Sim(v)
        out, rec = run_episode(sim, pol, cmd, dict(friction=0.8), record=True)
        k = min(n, len(rec))
        obs = np.array([r["obs"] for r in rec])
        series[v] = dict(h=np.array([r["qpos"][2] for r in rec])[:k], vx=obs[1:k + 1, 0] if len(obs) > k else obs[1:, 0],
                         wz=obs[1:k + 1, 5] if len(obs) > k else obs[1:, 5],
                         q=np.array([r["qpos"][sim.qadr] for r in rec])[:k], tq=np.array([r["tq"] for r in rec])[:k])
        summary[v] = {kk: float(x) for kk, x in out.items()}
        # gerak: posisi akhir setelah n langkah
        summary[v]["fell_at_s"] = out["ep_len_s"] if out["fall"] else None
    # ringkasan statistik 1-5 s (setelah transien awal)
    win = slice(50, n)
    for k_, s in series.items():
        m = min(len(s["h"]), n)
        if m > 60:
            summary.setdefault(k_, {})
            summary[k_].update(mean_h_1to5s=float(np.mean(s["h"][50:m])), mean_vx_1to5s=float(np.mean(s["vx"][50:m - 1])),
                               mean_wz_1to5s=float(np.mean(s["wz"][50:m - 1])),
                               mean_abs_tq_1to5s=float(np.mean(np.abs(s["tq"][50:m]))))
    (OUT / "validation.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))

    # ---- gambar ----------------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.5))
    ax = axes.ravel()
    jsel = [ISAAC_JOINTS.index("FL_thigh_joint"), ISAAC_JOINTS.index("FL_calf_joint")]
    for k_, s in series.items():
        kk = len(s["h"])
        tt_ = t[:kk]
        ax[0].plot(tt_, s["h"], color=COL[k_], lw=1.6, label=LBL[k_])
        ax[1].plot(tt_[:len(s["vx"])], s["vx"], color=COL[k_], lw=1.2)
        ax[2].plot(tt_[:len(s["wz"])], s["wz"], color=COL[k_], lw=1.2)
        ax[3].plot(tt_, s["q"][:, jsel[0]], color=COL[k_], lw=1.2)
        ax[4].plot(tt_, s["q"][:, jsel[1]], color=COL[k_], lw=1.2)
        ax[5].plot(tt_, s["tq"][:, jsel[1]], color=COL[k_], lw=1.0)
    ax[1].axhline(cmd[0], color=INK2, ls=":", lw=1)
    ax[2].axhline(cmd[2], color=INK2, ls=":", lw=1)
    for a_, ttl in zip(ax, ["tinggi base [m]", "v_x base [m/s] (titik-titik = perintah)", "ω_z [rad/s] (titik-titik = perintah)",
                            "sudut FL_thigh [rad]", "sudut FL_calf [rad]", "torsi FL_calf [N m]"]):
        a_.set_title(ttl, fontsize=9, color=INK)
    for a_ in ax:
        a_.set_xlabel("waktu [s]", fontsize=8)
    for a_ in ax[:3]:
        a_.set_xlim(0, t[-1])
    for a_ in ax[3:]:
        a_.set_xlim(0, 2.0)  # zoom: gaya berjalan
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle(f"Validasi sim-to-sim: policy 'tanpa DR' s0, perintah (v_x, v_y, ω_z) = ({cmd[0]:.1f}, {cmd[1]:.1f}, {cmd[2]:.1f}), "
                 "gesekan 0,8 (panel sendi & torsi di-zoom 0–2 s)", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fase3_validation_traj.png")
    plt.close(fig)
    print("FIG", FIG / "fase3_validation_traj.png")


if __name__ == "__main__":
    main()
