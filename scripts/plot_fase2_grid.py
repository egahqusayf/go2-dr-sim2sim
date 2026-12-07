"""Visual & tabel Fase 2 dari results/eval_grid/*.json (mean ± std antar seed).

    .venv-mujoco/bin/python scripts/plot_fase2_grid.py
    .venv-mujoco/bin/python scripts/plot_fase2_grid.py --grid results/eval_grid_mujoco/matched \
        --prefix fase3_mj_matched --label "MuJoCo matched"      (grid lain, nama file & judul lain)

Keluaran (results/figures/, results/tables/):
  fase2_heatmap_fall.png      jatuh (%) di grid gesekan x massa, per level DR (kotak = rentang training)
  fase2_heatmap_err.png       error kecepatan di grid yang sama
  fase2_sweeps.png            sapuan motor / latensi / dorongan, per level DR
  fase2_nominal_vs_ood.png    performa nominal vs ketahanan di luar distribusi
  fase2_ablation.png          kenaikan jatuh saat satu kelompok DR dihapus dari level 'wide'
  fase2_grid_summary.md/.csv  tabel ringkas
"""

import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "results" / "eval_grid"
PREFIX, SIM_LABEL = "fase2", "Isaac Lab"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

# palet referensi (skill dataviz): kategori berurutan tetap, sekuensial biru
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRIDC, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

LEVEL_ORDER = ["baseline", "none", "narrow", "medium", "wide"]
LEVEL_LABEL = {"baseline": "Fase 1 (DR bawaan)", "none": "tanpa DR", "narrow": "sempit", "medium": "sedang",
               "wide": "lebar"}
COLOR = {m: SERIES[i] for i, m in enumerate(LEVEL_ORDER)}
GROUPS = ["friction", "mass", "motor", "latency", "push"]
GROUP_LABEL = {"friction": "gesekan", "mass": "massa + COM", "motor": "kekuatan motor", "latency": "latensi",
               "push": "dorongan"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "legend.frameon": False,
    "figure.dpi": 130, "savefig.bbox": "tight",
})


def method_of(run: str) -> str:
    name = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", run.split("__")[0])
    return re.sub(r"_s\d+$", "", name)


def load():
    by = defaultdict(list)
    for fn in sorted(GRID.glob("*.json")):
        by[method_of(fn.stem)].append(json.loads(fn.read_text())["cells"])
    return by


def cell_stat(runs, pred, key):
    """mean, std antar seed dari rata-rata sel yang memenuhi pred."""
    vals = [np.mean([c[key] for c in cells if pred(c)]) for cells in runs]
    return float(np.mean(vals)), float(np.std(vals)), len(vals)


def train_ranges():
    """LEVELS dibaca langsung dari sumber dr_levels.py (tanpa impor isaaclab)."""
    tree = ast.parse((ROOT / "p07_tasks" / "dr_levels.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "LEVELS":
            return eval(compile(ast.Expression(node.value), "LEVELS", "eval"), {"__builtins__": {}, "dict": dict})
    raise RuntimeError("LEVELS tidak ditemukan")


def axes_of(by):
    """Nilai sumbu grid dari data (sama dengan eval_grid_isaaclab.py)."""
    cells = next(iter(by.values()))[0]
    ax = {g: sorted({c[g] for c in cells if c["group"] == g}) for g in ["motor", "latency", "push"]}
    ax["friction"] = sorted({c["friction"] for c in cells if c["group"] == "heatmap"})
    ax["mass"] = sorted({c["mass"] for c in cells if c["group"] == "heatmap"})
    return ax


def heatmaps(by, key, fname, title, fmt, scale=1.0, vmax=None):
    A = axes_of(by)
    FRICTIONS, MASSES = A["friction"], A["mass"]
    lv = [m for m in LEVEL_ORDER if m in by]
    fig, axes = plt.subplots(1, len(lv), figsize=(2.75 * len(lv) + 0.8, 3.2), squeeze=False)
    mats = []
    for m in lv:
        M = np.zeros((len(MASSES), len(FRICTIONS)))
        for i, ms in enumerate(MASSES):
            for j, f in enumerate(FRICTIONS):
                M[i, j] = cell_stat(by[m], lambda c, f=f, ms=ms: c["group"] == "heatmap" and c["friction"] == f
                                    and c["mass"] == ms, key)[0] * scale
        mats.append(M)
    vmax = vmax or max(M.max() for M in mats)
    ranges = train_ranges()
    for ax, m, M in zip(axes[0], lv, mats):
        im = ax.imshow(M, origin="lower", cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
        ax.grid(False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if M[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(len(FRICTIONS)), [f"{f:g}" for f in FRICTIONS], fontsize=7)
        ax.set_yticks(range(len(MASSES)), [f"{x:g}" for x in MASSES], fontsize=7)
        ax.set_xlabel("gesekan statis")
        if ax is axes[0][0]:
            ax.set_ylabel("pengali massa base")
        ax.set_title(f"{LEVEL_LABEL[m]}  (n={len(by[m])})")
        r = ranges.get(m) if m != "baseline" else dict(friction=(0.8, 0.8), mass=(0.8, 1.25))
        if r:  # kotak rentang training (interpolasi di indeks grid)
            fx = np.interp(r["friction"], FRICTIONS, range(len(FRICTIONS)))
            my = np.interp(r["mass"], MASSES, range(len(MASSES)))
            ax.add_patch(mpatches.Rectangle((fx[0] - 0.5, my[0] - 0.5), fx[1] - fx[0] + 1, my[1] - my[0] + 1,
                                            fill=False, ec=SERIES[1], lw=1.6, ls="--"))
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, pad=0.015)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"[{SIM_LABEL}] " + title + "   (kotak oranye putus-putus = rentang training)", color=INK, fontsize=10, y=1.02)
    fig.savefig(FIG / fname)
    plt.close(fig)


def sweeps(by):
    A = axes_of(by)
    LATENCIES, MOTORS, PUSHES = A["latency"], A["motor"], A["push"]
    lv = [m for m in LEVEL_ORDER if m in by]
    specs = [("motor", MOTORS, "pengali batas torsi motor", 1.0),
             ("latency", LATENCIES, "latensi aktuator [ms]", 5.0),
             ("push", PUSHES, "dorongan pada t = 5 s [m/s]", 1.0)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex="col")
    for col, (g, xs, xl, xscale) in enumerate(specs):
        for m in lv:
            for row, (key, sc) in enumerate([("fall_rate", 100), ("lin_vel_err", 1)]):
                st = [cell_stat(by[m], lambda c, x=x: c["group"] == g and c[g] == x, key) for x in xs]
                mu, sd = np.array([s[0] for s in st]) * sc, np.array([s[1] for s in st]) * sc
                X = np.array(xs) * xscale
                ax = axes[row, col]
                ax.plot(X, mu, "-o", color=COLOR[m], lw=2, ms=4.5, label=LEVEL_LABEL[m])
                if len(by[m]) > 1:
                    ax.fill_between(X, mu - sd, mu + sd, color=COLOR[m], alpha=0.12, lw=0)
        axes[1, col].set_xlabel(xl)
    axes[0, 0].set_ylabel("jatuh [%]")
    axes[1, 0].set_ylabel("error kecepatan [m/s]")
    for ax in axes[0]:
        ax.set_ylim(bottom=-2)
    for ax in axes[1]:
        ax.set_ylim(bottom=0)
    axes[0, 0].axvline(1.0, color=AXIS, lw=1, ls=":")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"[{SIM_LABEL}] Sapuan satu parameter (lainnya nominal) - garis = mean antar seed, pita = ± std", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"{PREFIX}_sweeps.png")
    plt.close(fig)


def ood_pred(c):
    nominal = c["friction"] == 0.8 and c["mass"] == 1.0 and c["motor"] == 1.0 and c["latency"] == 0 and c["push"] == 0
    return not nominal


def nom_pred(c):
    return c["group"] == "heatmap" and c["friction"] == 0.8 and c["mass"] == 1.0


def summary(by):
    rows = []
    for m in sorted(by, key=lambda s: (s.split("-")[0] not in LEVEL_ORDER, LEVEL_ORDER.index(s.split("-")[0])
                                         if s.split("-")[0] in LEVEL_ORDER else 9, s)):
        r = dict(method=m, n=len(by[m]))
        for tag, pred in [("nom", nom_pred), ("ood", ood_pred)]:
            for key, sc in [("fall_rate", 100), ("lin_vel_err", 1), ("power_W", 1)]:
                mu, sd, _ = cell_stat(by[m], pred, key)
                r[f"{tag}_{key}"] = (mu * sc, sd * sc)
        for g in GROUPS:
            mu, sd, _ = cell_stat(by[m], group_pred(g), "fall_rate")
            r[f"fall_{g}"] = (mu * 100, sd * 100)
        rows.append(r)
    cols = [k for k in rows[0] if k not in ("method", "n")]
    with open(TAB / f"{PREFIX}_grid_summary.csv", "w") as f:
        f.write("method,n," + ",".join(f"{c}_mean,{c}_std" for c in cols) + "\n")
        for r in rows:
            f.write(f"{r['method']},{r['n']}," + ",".join(f"{r[c][0]:.4f},{r[c][1]:.4f}" for c in cols) + "\n")
    hdr = ["metode", "n", "nominal jatuh %", "nominal err m/s", "nominal daya W", "OOD jatuh %", "OOD err m/s"] + \
          [f"jatuh % ({GROUP_LABEL[g]})" for g in GROUPS]
    keys = ["nom_fall_rate", "nom_lin_vel_err", "nom_power_W", "ood_fall_rate", "ood_lin_vel_err"] + \
           [f"fall_{g}" for g in GROUPS]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        cells = [r["method"], str(r["n"])]
        for k in keys:
            d = 3 if "err" in k else 1
            cells.append(f"{r[k][0]:.{d}f} ± {r[k][1]:.{d}f}")
        lines.append("| " + " | ".join(cells) + " |")
    note = ("\n\nJatuh = badan atau kepala menyentuh tanah. OOD = rata-rata semua 70 sel non-nominal grid (heatmap gesekan x massa + sapuan motor/latensi/dorongan). "
            "Kolom per kelompok = rata-rata sapuan satu sumbu itu (gesekan: baris massa 1,0; massa: kolom gesekan 0,8). "
            "mean ± std antar seed; 24 env per sel, perintah tetap, tanpa noise observasi.\n")
    (TAB / f"{PREFIX}_grid_summary.md").write_text("\n".join(lines) + note)
    return rows


def group_pred(g):
    if g == "friction":
        return lambda c: c["group"] == "heatmap" and c["mass"] == 1.0
    if g == "mass":
        return lambda c: c["group"] == "heatmap" and c["friction"] == 0.8
    return lambda c: c["group"] == g


def nominal_vs_ood(rows):
    d = {r["method"]: r for r in rows}
    lv = [m for m in LEVEL_ORDER if m in d]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, xl in [(axes[0], "fall_rate", "jatuh [%]"), (axes[1], "lin_vel_err", "error kecepatan [m/s]")]:
        y = np.arange(len(lv))
        nom = np.array([d[m][f"nom_{key}"] for m in lv])
        ood = np.array([d[m][f"ood_{key}"] for m in lv])
        ax.barh(y + 0.19, nom[:, 0], 0.36, xerr=nom[:, 1], color=SERIES[0], label="nominal", error_kw=dict(lw=1))
        ax.barh(y - 0.19, ood[:, 0], 0.36, xerr=ood[:, 1], color=SERIES[1], label="di luar nominal (OOD, 70 sel)",
                error_kw=dict(lw=1))
        ax.set_yticks(y, [LEVEL_LABEL[m] for m in lv])
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.suptitle(f"[{SIM_LABEL}] Performa nominal vs ketahanan per level DR (mean ± std antar seed)", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=8)
    fig.savefig(FIG / f"{PREFIX}_nominal_vs_ood.png")
    plt.close(fig)


def ablation(by):
    if "wide" not in by or not any(f"wide-no{g}" in by for g in GROUPS):
        return
    gs = [g for g in GROUPS if f"wide-no{g}" in by]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, (pfun, ttl) in zip(axes, [(group_pred, "di sumbu kelompok itu sendiri"),
                                      (lambda g: ood_pred, "rata-rata semua sel OOD")]):
        base = {g: cell_stat(by["wide"], pfun(g), "fall_rate") for g in gs}
        deltas, errs = [], []
        for g in gs:
            mu, sd, _ = cell_stat(by[f"wide-no{g}"], pfun(g), "fall_rate")
            deltas.append(100 * (mu - base[g][0]))
            errs.append(100 * np.hypot(sd, base[g][1]))
        y = np.arange(len(gs))
        ax.barh(y, deltas, 0.6, xerr=errs, color=SERIES[0], error_kw=dict(lw=1))
        span = max(abs(d) + e for d, e in zip(deltas, errs))
        for yi, v, e in zip(y, deltas, errs):
            x = v + e + 0.03 * span if v >= 0 else v - e - 0.03 * span
            ax.text(x, yi, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK)
        ax.set_xlim(min(0, min(d - e for d, e in zip(deltas, errs))) - 0.15 * span, 1.2 * span)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(y, [f"tanpa {GROUP_LABEL[g]}" for g in gs])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Δ jatuh vs 'lebar' lengkap [poin %]")
        ax.set_title(ttl)
    fig.suptitle(f"[{SIM_LABEL}] Ablation leave-one-out dari level 'lebar' (positif = kelompok itu penting)", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"{PREFIX}_ablation.png")
    plt.close(fig)


def main():
    global GRID, PREFIX, SIM_LABEL
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(GRID))
    ap.add_argument("--prefix", default=PREFIX)
    ap.add_argument("--label", default=SIM_LABEL)
    a = ap.parse_args()
    GRID, PREFIX, SIM_LABEL = Path(a.grid).resolve(), a.prefix, a.label
    by = load()
    print({m: len(v) for m, v in by.items()})
    heatmaps(by, "fall_rate", f"{PREFIX}_heatmap_fall.png", "Jatuh [%] di grid gesekan x massa", "{:.0f}", scale=100,
             vmax=100)
    heatmaps(by, "lin_vel_err", f"{PREFIX}_heatmap_err.png", "Error kecepatan [m/s] di grid gesekan x massa", "{:.2f}")
    sweeps(by)
    rows = summary(by)
    nominal_vs_ood(rows)
    ablation(by)
    print((TAB / f"{PREFIX}_grid_summary.md").read_text())


if __name__ == "__main__":
    main()
