"""Fase 4: statistik aksi/torsi policy di kondisi nominal (uji hipotesis 'latensi -> koreksi agresif').

Untuk tiap policy (3 seed) x 24 perintah tetap x varian MuJoCo: 10 s, gesekan 0,8, massa 1, tanpa latensi.
Metrik per episode (sebelum jatuh):
  action_rate   rata-rata |a_t - a_{t-1}| per sendi            [satuan aksi; x0,25 = rad target]
  action_mag    rata-rata |a_t|                                [satuan aksi]
  target_hf     daya spektral target sendi > 5 Hz / total      [-]   (komponen frekuensi tinggi)
  torque_rms    RMS torsi                                       [N m]
  sat_frac      fraksi sampel |tau| >= 95 % batas DCMotor       [-]
  fall          jatuh (badan/kepala) dalam 10 s                 [-]

    .venv-mujoco/bin/python scripts/analyze_action_stats.py
Keluaran: results/sim2sim/action_stats.json, results/figures/fase4_action_stats.png
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mujoco_go2 import DECIMATION, DT, SAT, VEL_AT_EFF_LIM, VEL_LIM, Go2Sim, OnnxPolicy  # noqa: E402,F401
from render_policy_mujoco import find_onnx  # noqa: E402

SPEC = json.loads((ROOT / "configs" / "grid_spec.json").read_text())
METHODS = ["none", "wide", "wide-nolatency"]
SEEDS = [0, 1, 2]
SECONDS = 10.0


def episode(args):
    variant, tag, cmd = args
    sim = Go2Sim(variant)
    pol = OnnxPolicy(find_onnx(tag))
    sim.set_params(friction=0.8)
    sim.reset()
    cmd = np.array(cmd)
    obs = sim.obs(cmd)
    acts, tqs, fell = [], [], False
    for _ in range(int(SECONDS / (DT * DECIMATION))):
        a = pol(obs)
        tq, contact = sim.step(a)
        acts.append(a)
        tqs.append(tq)
        if contact:
            fell = True
            break
        obs = sim.obs(cmd)
    A, T = np.array(acts), np.array(tqs)
    if len(A) < 25:
        return None
    A2 = A[25:]  # buang 0,5 s transien awal
    spec = np.abs(np.fft.rfft(A2 - A2.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(len(A2), DT * DECIMATION)
    lim = SAT  # batas pada kecepatan 0 (konservatif)
    return dict(action_rate=float(np.abs(np.diff(A2, axis=0)).mean()), action_mag=float(np.abs(A2).mean()),
                target_hf=float(spec[f > 5].sum() / max(spec.sum(), 1e-9)), torque_rms=float(np.sqrt((T[25:] ** 2).mean())),
                sat_frac=float((np.abs(T[25:]) >= 0.95 * lim).mean()), fall=float(fell))


def main():
    tasks, keys = [], []
    for v in ("matched", "menagerie"):
        for m in METHODS:
            for s in SEEDS:
                for cmd in SPEC["commands"]:
                    tasks.append((v, f"{m}_s{s}", cmd))
                    keys.append((v, m, s))
    with Pool(12) as p:
        res = p.map(episode, tasks, chunksize=4)
    out = {}
    for (v, m, s), r in zip(keys, res):
        if r is None:
            continue
        out.setdefault(v, {}).setdefault(m, {}).setdefault(str(s), []).append(r)
    summ = {}
    for v, d in out.items():
        for m, seeds in d.items():
            per_seed = {k: [np.mean([e[k] for e in eps]) for eps in seeds.values()] for k in seeds["0"][0]}
            summ.setdefault(v, {})[m] = {k: (float(np.mean(x)), float(np.std(x))) for k, x in per_seed.items()}
    (ROOT / "results" / "sim2sim" / "action_stats.json").write_text(json.dumps(summ, indent=1))
    for v in summ:
        print(v)
        for m in METHODS:
            print(f"  {m:15s}", "  ".join(f"{k}={mu:.3f}±{sd:.3f}" for k, (mu, sd) in summ[v][m].items()))
    plot(summ)


def plot(summ):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SERIES = {"none": "#f47230", "wide": "#ee7fac", "wide-nolatency": "#6a4ce2"}
    LBL = {"none": "tanpa DR", "wide": "lebar", "wide-nolatency": "lebar tanpa latensi"}
    keys = [("action_rate", "laju perubahan aksi |Δa|"), ("target_hf", "fraksi daya aksi > 5 Hz"),
            ("torque_rms", "torsi RMS [N m]"), ("fall", "jatuh dalam 10 s [%]")]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2", "legend.frameon": False,
                         "figure.dpi": 130, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
    vs = ["matched", "menagerie"]
    for ax, (k, ttl) in zip(axes, keys):
        x = np.arange(len(vs))
        for j, m in enumerate(METHODS):
            mu = np.array([summ[v][m][k][0] for v in vs]) * (100 if k == "fall" else 1)
            sd = np.array([summ[v][m][k][1] for v in vs]) * (100 if k == "fall" else 1)
            ax.bar(x - 0.27 + 0.27 * j, mu, 0.25, yerr=sd, color=SERIES[m], label=LBL[m], error_kw=dict(lw=0.8))
        ax.set_xticks(x, ["MuJoCo matched", "MuJoCo menagerie"])
        ax.set_title(ttl, fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle("Gaya kontrol policy di kondisi nominal (24 perintah × 3 seed, 10 s; mean ± std antar seed)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(ROOT / "results" / "figures" / "fase4_action_stats.png")


if __name__ == "__main__":
    main()
