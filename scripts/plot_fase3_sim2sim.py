"""Fase 3: perbandingan Isaac Lab vs MuJoCo (matched, menagerie) pada grid yang sama.

    .venv-mujoco/bin/python scripts/plot_fase3_sim2sim.py
Keluaran:
  results/figures/fase3_sim2sim_levels.png     jatuh nominal & OOD per level DR di 3 simulator
  results/figures/fase3_transfer_scatter.png   per checkpoint: jatuh OOD Isaac vs MuJoCo (prediksi transfer)
  results/figures/fase3_sim2sim_sweeps.png     sapuan per sumbu, Isaac vs MuJoCo menagerie, tanpa vs lebar
  results/tables/fase3_sim2sim.md/.csv
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"
SOURCES = {"isaac": ROOT / "results" / "eval_grid", "matched": ROOT / "results" / "eval_grid_mujoco" / "matched",
           "menagerie": ROOT / "results" / "eval_grid_mujoco" / "menagerie"}
SRC_LABEL = {"isaac": "Isaac Lab (training)", "matched": "MuJoCo matched", "menagerie": "MuJoCo menagerie"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SRC_COLOR = {"isaac": SERIES[0], "matched": SERIES[1], "menagerie": SERIES[2]}
INK, INK2 = "#191919", "#666666"
LEVELS = ["baseline", "none", "narrow", "medium", "wide"]
LEVEL_LABEL = {"baseline": "Fase 1 (DR bawaan)", "none": "tanpa DR", "narrow": "sempit", "medium": "sedang",
               "wide": "lebar"}
GROUP_LABEL = {"friction": "gesekan", "mass": "massa + COM", "motor": "kekuatan motor", "latency": "latensi",
               "push": "dorongan"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2", "legend.frameon": False,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.dpi": 130,
                     "savefig.bbox": "tight"})


def method_of(stem):
    name = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", stem.split("__")[0])
    return re.sub(r"_s\d+$", "", name), stem.split("__")[0]


def load():
    """data[src][method][run] = cells"""
    data = {}
    for src, d in SOURCES.items():
        data[src] = defaultdict(dict)
        for fn in sorted(d.glob("*.json")):
            m, run = method_of(fn.stem)
            data[src][m][run] = json.loads(fn.read_text())["cells"]
    return data


def is_nom(c):
    return c["group"] == "heatmap" and c["friction"] == 0.8 and c["mass"] == 1.0


def is_ood(c):
    return not (c["friction"] == 0.8 and c["mass"] == 1.0 and c["motor"] == 1.0 and c["latency"] == 0
                and c["push"] == 0)


def per_run(cells, pred, key):
    return float(np.mean([c[key] for c in cells if pred(c)]))


def stat(runs, pred, key):
    v = [per_run(c, pred, key) for c in runs.values()]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (np.nan, np.nan, 0)


def fig_levels(data):
    lv = [m for m in LEVELS if m in data["isaac"]]
    srcs = [s for s in SOURCES if data[s]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    specs = [(is_nom, "fall_rate", 100, "jatuh nominal [%]"), (is_ood, "fall_rate", 100, "jatuh OOD, 70 sel [%]"),
             (is_ood, "lin_vel_err", 1, "error kecepatan OOD [m/s]")]
    y = np.arange(len(lv))
    h = 0.8 / len(srcs)
    for ax, (pred, key, sc, xl) in zip(axes, specs):
        for j, s in enumerate(srcs):
            st = np.array([stat(data[s].get(m, {}), pred, key)[:2] for m in lv]) * sc
            ax.barh(y - 0.4 + h * (j + 0.5), st[:, 0], h * 0.9, xerr=st[:, 1], color=SRC_COLOR[s], label=SRC_LABEL[s],
                    error_kw=dict(lw=0.8))
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LEVEL_LABEL[m] for m in lv])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle("Sim-to-sim per level DR: policy dilatih di Isaac Lab, diuji di grid yang sama di 3 simulator "
                 "(mean ± std antar seed)", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fase3_sim2sim_levels.png")
    plt.close(fig)


def fig_scatter(data):
    markers = {"baseline": "s", "none": "o", "narrow": "^", "medium": "D", "wide": "P"}
    lcol = {m: SERIES[i] for i, m in enumerate(LEVELS)}
    srcs = [s for s in ("matched", "menagerie") if data[s]]
    fig, axes = plt.subplots(1, len(srcs), figsize=(5.2 * len(srcs), 4.3), squeeze=False)
    out = {}
    for ax, s in zip(axes[0], srcs):
        xs, ys = [], []
        for m in LEVELS:
            pts = [(per_run(data["isaac"][m][r], is_ood, "fall_rate") * 100, per_run(data[s][m][r], is_ood, "fall_rate") * 100)
                   for r in data[s].get(m, {}) if r in data["isaac"].get(m, {})]
            if not pts:
                continue
            p = np.array(pts)
            ax.scatter(p[:, 0], p[:, 1], s=46, marker=markers[m], color=lcol[m], edgecolor="white", lw=1,
                       label=LEVEL_LABEL[m], zorder=3)
            xs += p[:, 0].tolist()
            ys += p[:, 1].tolist()
        lim = max(max(xs), max(ys)) * 1.08
        ax.plot([0, lim], [0, lim], color="#c2c2c2", lw=1, ls="--", zorder=1)
        ax.text(lim * 0.97, lim * 0.93, "y = x", color=INK2, ha="right", fontsize=8)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        r = float(np.corrcoef(xs, ys)[0, 1])
        out[s] = r
        ax.set_title(f"{SRC_LABEL[s]}   (Pearson r = {r:.2f}, n = {len(xs)} checkpoint)", fontsize=9, color=INK)
        ax.set_xlabel("jatuh OOD di Isaac Lab [%]")
        ax.set_ylabel(f"jatuh OOD di {SRC_LABEL[s]} [%]")
    axes[0][0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Apakah ketahanan di Isaac memprediksi ketahanan setelah transfer? (1 titik = 1 checkpoint)",
                 color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "fase3_transfer_scatter.png")
    plt.close(fig)
    return out


def fig_sweeps(data, src="menagerie"):
    """Sapuan per sumbu: Isaac (garis penuh) vs MuJoCo (putus-putus), level tanpa & lebar."""
    if not data[src]:
        return
    axes_def = [("friction", lambda c, v: c["group"] == "heatmap" and c["mass"] == 1.0 and c["friction"] == v,
                 sorted({c["friction"] for c in next(iter(data["isaac"]["none"].values())) if c["group"] == "heatmap"}),
                 "gesekan statis"),
                ("mass", lambda c, v: c["group"] == "heatmap" and c["friction"] == 0.8 and c["mass"] == v,
                 sorted({c["mass"] for c in next(iter(data["isaac"]["none"].values())) if c["group"] == "heatmap"}),
                 "pengali massa base")]
    for g, lab in [("motor", "pengali torsi motor"), ("latency", "latensi [step 5 ms]"), ("push", "dorongan [m/s]")]:
        vals = sorted({c[g] for c in next(iter(data["isaac"]["none"].values())) if c["group"] == g})
        axes_def.append((g, (lambda gg: lambda c, v: c["group"] == gg and c[gg] == v)(g), vals, lab))
    lcol = {"none": SERIES[1], "wide": SERIES[4]}
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharey=True)
    for ax, (g, pred, vals, lab) in zip(axes, axes_def):
        for m in ("none", "wide"):
            for s, ls in (("isaac", "-"), (src, "--")):
                mu = [stat(data[s][m], lambda c, v=v: pred(c, v), "fall_rate")[0] * 100 for v in vals]
                ax.plot(vals, mu, ls, marker="o", ms=3.5, lw=1.8, color=lcol[m],
                        label=f"{LEVEL_LABEL[m]}, {'Isaac' if s == 'isaac' else SRC_LABEL[s]}")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("jatuh [%]")
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle(f"Sapuan satu sumbu: Isaac (garis penuh) vs {SRC_LABEL[src]} (putus-putus), tanpa DR vs lebar",
                 color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"fase3_sim2sim_sweeps_{src}.png")
    plt.close(fig)


def table(data, corr):
    methods = sorted(data["isaac"], key=lambda m: (LEVELS.index(m) if m in LEVELS else 9, m))
    cols = [(s, pred, key, sc) for s in SOURCES for (pred, key, sc) in
            [(is_nom, "fall_rate", 100), (is_nom, "lin_vel_err", 1), (is_ood, "fall_rate", 100)]]
    hdr = ["metode", "n"] + [f"{SRC_LABEL[s].split(' (')[0]}: {'nominal' if p is is_nom else 'OOD'} "
                             f"{'jatuh %' if k == 'fall_rate' else 'err m/s'}" for s, p, k, _ in cols]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    csv = ["method,n," + ",".join(f"{s}_{'nom' if p is is_nom else 'ood'}_{k}_mean,{s}_{'nom' if p is is_nom else 'ood'}_{k}_std"
                                  for s, p, k, _ in cols)]
    for m in methods:
        row, crow = [m, str(len(data["isaac"][m]))], [m, str(len(data["isaac"][m]))]
        for s, p, k, sc in cols:
            mu, sd, n = stat(data[s].get(m, {}), p, k)
            d = 3 if k == "lin_vel_err" else 1
            row.append("–" if n == 0 else f"{mu * sc:.{d}f} ± {sd * sc:.{d}f}")
            crow += [f"{mu * sc:.4f}", f"{sd * sc:.4f}"]
        lines.append("| " + " | ".join(row) + " |")
        csv.append(",".join(crow))
    note = ("\n\nJatuh = badan atau kepala menyentuh tanah (> 1 N). Nominal = gesekan 0,8, massa 1,0 (24 perintah tetap). "
            "OOD = rata-rata 70 sel non-nominal. mean ± std antar seed. Korelasi Pearson jatuh OOD Isaac vs MuJoCo "
            "per checkpoint: " + ", ".join(f"{SRC_LABEL[s]} r = {r:.2f}" for s, r in corr.items()) + ".\n")
    (TAB / "fase3_sim2sim.md").write_text("\n".join(lines) + note)
    (TAB / "fase3_sim2sim.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(lines) + note)


def main():
    data = load()
    print({s: {m: len(v) for m, v in d.items()} for s, d in data.items()})
    fig_levels(data)
    corr = fig_scatter(data)
    for s in ("matched", "menagerie"):
        fig_sweeps(data, s)
    table(data, corr)


if __name__ == "__main__":
    main()
