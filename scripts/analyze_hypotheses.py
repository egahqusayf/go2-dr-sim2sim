"""Fase 4: uji H1–H3 dengan angka dari grid Isaac & MuJoCo, plus gambar ringkas.

H1  Randomisasi tingkat sedang memberi trade-off terbaik.
H2  Latensi aktuator dan kekuatan motor adalah parameter yang paling penting.
H3  Gap sim-to-sim tetap ada akibat perbedaan model kontak, tetapi mengecil dengan randomisasi yang tepat.

Uji: Welch t (dua sisi) antar metode dengan unit = seed (n = 3, atau 5 untuk baseline); paired t untuk gap
MuJoCo - Isaac per checkpoint; Spearman untuk tren gap vs level. n kecil -> daya uji rendah: p dilaporkan apa
adanya, tidak ada koreksi multiple comparison (dicatat sebagai batas).

    .venv-mujoco/bin/python scripts/analyze_hypotheses.py
Keluaran: results/tables/fase4_hypotheses.md, results/sim2sim/hypotheses.json,
          results/figures/fase4_hero.png, fase4_param_importance.png, fase4_sim2sim_gap.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_fase3_sim2sim import LEVEL_LABEL, SRC_COLOR, SRC_LABEL, is_nom, is_ood, load, per_run  # noqa: E402

FIG, TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"
LEVELS = ["none", "narrow", "medium", "wide"]
GROUPS = ["friction", "mass", "motor", "latency", "push"]
GROUP_LABEL = {"friction": "gesekan", "mass": "massa + COM", "motor": "kekuatan motor", "latency": "latensi",
               "push": "dorongan"}
SIMS = ["isaac", "matched", "menagerie"]
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2", "legend.frameon": False,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.dpi": 130,
                     "savefig.bbox": "tight"})


def vals(data, sim, method, pred, key, sc=1.0):
    return {r: per_run(c, pred, key) * sc for r, c in data[sim].get(method, {}).items()}


def welch(a, b):
    a, b = np.asarray(list(a)), np.asarray(list(b))
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(a.mean() - b.mean()), float(p)


def fmt_p(p):
    return "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")


def num(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def main():
    data = load()
    res, md = {}, ["# Fase 4: uji hipotesis H1–H3", "",
                   "Unit statistik = seed (3 per metode, 5 untuk baseline Fase 1). Welch t dua sisi; paired t untuk "
                   "gap per checkpoint; Spearman untuk tren. Tanpa koreksi multiple comparison; dengan n = 3, "
                   "p < 0,05 butuh efek besar, jadi p > 0,05 berarti *tidak terbukti*, bukan *terbukti tidak ada efek*.",
                   ""]

    # ---------------- H1 ----------------
    md += ["## H1: randomisasi tingkat sedang memberi trade-off terbaik", "",
           "| simulator | jatuh OOD sedang [%] | jatuh OOD lebar [%] | lebar − sedang | p |", "|---|---|---|---|---|"]
    h1 = {}
    for s in SIMS:
        a = vals(data, s, "wide", is_ood, "fall_rate", 100).values()
        b = vals(data, s, "medium", is_ood, "fall_rate", 100).values()
        d, p = welch(a, b)
        h1[s] = dict(medium=float(np.mean(list(b))), wide=float(np.mean(list(a))), diff=d, p=p)
        md.append(f"| {SRC_LABEL[s]} | {num(np.mean(list(b)))} | {num(np.mean(list(a)))} | {num(d)} | {fmt_p(p)} |")
    a = vals(data, "isaac", "wide", is_nom, "lin_vel_err").values()
    b = vals(data, "isaac", "medium", is_nom, "lin_vel_err").values()
    dn, pn = welch(a, b)
    a2 = vals(data, "isaac", "wide", is_nom, "power_W").values()
    b2 = vals(data, "isaac", "medium", is_nom, "power_W").values()
    dpw, ppw = welch(a2, b2)
    h1["nominal_err_wide_minus_medium"] = dict(diff=dn, p=pn)
    h1["nominal_power_wide_minus_medium"] = dict(diff=dpw, p=ppw)
    md += ["", f"Harga nominal di Isaac (lebar − sedang): error kecepatan {num(dn, 4)} m/s ({fmt_p(pn)}), "
               f"daya {num(dpw)} W ({fmt_p(ppw)}). Jatuh nominal di Isaac 0% untuk keduanya.", ""]
    # Pareto: (err nominal Isaac, jatuh OOD sim)
    pareto = {}
    for s in SIMS:
        pts = {m: (np.mean(list(vals(data, "isaac", m, is_nom, "lin_vel_err").values())),
                   np.mean(list(vals(data, s, m, is_ood, "fall_rate", 100).values()))) for m in LEVELS}
        pareto[s] = [m for m in LEVELS if not any(
            (pts[o][0] <= pts[m][0] and pts[o][1] <= pts[m][1]) and pts[o] != pts[m] for o in LEVELS)]
    h1["pareto_front"] = pareto
    md += ["Level di front Pareto (error nominal Isaac vs jatuh OOD): " +
           "; ".join(f"{SRC_LABEL[s]}: {', '.join(LEVEL_LABEL[m] for m in pareto[s])}" for s in SIMS) + ".", ""]
    res["H1"] = h1

    # ---------------- H2 ----------------
    md += ["## H2: latensi aktuator dan kekuatan motor adalah parameter paling penting", "",
           "Δ jatuh OOD (rata-rata 70 sel) saat satu kelompok dihapus dari level *lebar* [poin %], positif = penting.", "",
           "| tanpa kelompok | " + " | ".join(SRC_LABEL[s] for s in SIMS) + " |", "|---|---|---|---|"]
    h2 = {s: {} for s in SIMS}
    for g in GROUPS:
        row = [f"tanpa {GROUP_LABEL[g]}"]
        for s in SIMS:
            d, p = welch(vals(data, s, f"wide-no{g}", is_ood, "fall_rate", 100).values(),
                         vals(data, s, "wide", is_ood, "fall_rate", 100).values())
            h2[s][g] = dict(diff=d, p=p)
            row.append(f"{'**' if p < 0.05 else ''}{'+' if d >= 0 else '−'}{num(abs(d))}{'**' if p < 0.05 else ''} "
                       f"({fmt_p(p)})")
        md.append("| " + " | ".join(row) + " |")
    rank = {s: sorted(GROUPS, key=lambda g: -h2[s][g]["diff"]) for s in SIMS}
    h2["rank"] = rank
    md += ["", "Peringkat (Δ terbesar dulu): " + "; ".join(
        f"{SRC_LABEL[s]}: {' > '.join(GROUP_LABEL[g] for g in rank[s])}" for s in SIMS) + ".", ""]
    res["H2"] = h2

    # ---------------- H3 ----------------
    md += ["## H3: gap sim-to-sim tetap ada (model kontak), tetapi mengecil dengan randomisasi yang tepat", "",
           "Gap = MuJoCo − Isaac pada checkpoint yang sama (17 checkpoint level: baseline + 4 level × 3 seed).", "",
           "| gap | MuJoCo matched | MuJoCo menagerie |", "|---|---|---|"]
    h3 = {}
    methods = ["baseline"] + LEVELS
    for key, pred, sc, lab, d_ in [("fall_rate", is_ood, 100, "jatuh OOD [poin %]", 1),
                                   ("fall_rate", is_nom, 100, "jatuh nominal [poin %]", 1),
                                   ("lin_vel_err", is_nom, 1, "error kecepatan nominal [m/s]", 3)]:
        row = [lab]
        for s in ("matched", "menagerie"):
            g = []
            for m in methods:
                iv, sv = vals(data, "isaac", m, pred, key, sc), vals(data, s, m, pred, key, sc)
                g += [sv[r] - iv[r] for r in iv if r in sv]
            t, p = stats.ttest_1samp(g, 0.0)
            h3[f"{s}_{key}_{'nom' if pred is is_nom else 'ood'}"] = dict(mean=float(np.mean(g)), sd=float(np.std(g)),
                                                                        n=len(g), p=float(p))
            row.append(f"{'+' if np.mean(g) >= 0 else '−'}{num(abs(np.mean(g)), d_)} ± {num(np.std(g), d_)} ({fmt_p(p)})")
        md.append("| " + " | ".join(row) + " |")
    # kontak: gap per pita gesekan (heatmap, massa 1,0)
    md += ["", "Gap jatuh per pita gesekan (heatmap, semua massa), rata-rata 17 checkpoint [poin %]:", "",
           "| gesekan | MuJoCo matched | MuJoCo menagerie |", "|---|---|---|"]
    fr_bands = [("≤ 0,2", lambda c: c["group"] == "heatmap" and c["friction"] <= 0.2),
                ("0,35–0,8", lambda c: c["group"] == "heatmap" and 0.35 <= c["friction"] <= 0.8),
                ("≥ 1,1", lambda c: c["group"] == "heatmap" and c["friction"] >= 1.1)]
    h3["friction_bands"] = {}
    for lab, pred in fr_bands:
        row = [lab]
        for s in ("matched", "menagerie"):
            g = []
            for m in methods:
                iv, sv = vals(data, "isaac", m, pred, "fall_rate", 100), vals(data, s, m, pred, "fall_rate", 100)
                g += [sv[r] - iv[r] for r in iv if r in sv]
            h3["friction_bands"][f"{s}_{lab}"] = float(np.mean(g))
            row.append(f"{'+' if np.mean(g) >= 0 else '−'}{num(abs(np.mean(g)))}")
        md.append("| " + " | ".join(row) + " |")
    # tren gap vs level
    md += ["", "Tren gap jatuh OOD terhadap lebar DR (tanpa → lebar, 12 checkpoint), Spearman ρ:", ""]
    gaps_by_level = {}
    for s in ("matched", "menagerie"):
        xs, ys = [], []
        gaps_by_level[s] = {}
        for i, m in enumerate(LEVELS):
            iv, sv = vals(data, "isaac", m, is_ood, "fall_rate", 100), vals(data, s, m, is_ood, "fall_rate", 100)
            g = [sv[r] - iv[r] for r in iv if r in sv]
            gaps_by_level[s][m] = (float(np.mean(g)), float(np.std(g)))
            xs += [i] * len(g)
            ys += g
        rho, p = stats.spearmanr(xs, ys)
        h3[f"{s}_trend"] = dict(rho=float(rho), p=float(p), by_level=gaps_by_level[s])
        md.append(f"- {SRC_LABEL[s]}: " + ", ".join(f"{LEVEL_LABEL[m]} {num(gaps_by_level[s][m][0])}"
                                                    for m in LEVELS) + f" → ρ = {num(rho, 2)} ({fmt_p(p)})")
    res["H3"] = h3
    md.append("")
    (TAB / "fase4_hypotheses.md").write_text("\n".join(md))
    (ROOT / "results" / "sim2sim" / "hypotheses.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))
    figs(data, h2, gaps_by_level)


def figs(data, h2, gaps):
    # ---- hero: kurva performa nominal vs transfer per level ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    x = np.arange(len(LEVELS))
    for s in SIMS:
        mu = [np.mean(list(vals(data, s, m, is_ood, "fall_rate", 100).values())) for m in LEVELS]
        sd = [np.std(list(vals(data, s, m, is_ood, "fall_rate", 100).values())) for m in LEVELS]
        axes[0].errorbar(x, mu, yerr=sd, marker="o", ms=6, lw=2, capsize=3, color=SRC_COLOR[s], label=SRC_LABEL[s])
        mu = [np.mean(list(vals(data, s, m, is_nom, "lin_vel_err").values())) for m in LEVELS]
        sd = [np.std(list(vals(data, s, m, is_nom, "lin_vel_err").values())) for m in LEVELS]
        axes[1].errorbar(x, mu, yerr=sd, marker="o", ms=6, lw=2, capsize=3, color=SRC_COLOR[s], label=SRC_LABEL[s])
    for ax, yl in zip(axes, ["jatuh di 70 kondisi non-nominal [%]", "error kecepatan, kondisi nominal [m/s]"]):
        ax.set_xticks(x, [LEVEL_LABEL[m] for m in LEVELS])
        ax.set_xlabel("lebar rentang domain randomization saat training")
        ax.set_ylabel(yl)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-0.3, len(LEVELS) - 0.7)
    axes[0].set_title("Ketahanan & transfer: makin lebar DR, makin jarang jatuh", fontsize=10, color=INK)
    axes[1].set_title("Harga nominal: kecil di Isaac & MuJoCo matched", fontsize=10, color=INK)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle("Policy Go2 dilatih di Isaac Lab (PPO, 3 seed per level), diuji di Isaac & MuJoCo — mean ± std antar seed",
                 color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fase4_hero.png")
    plt.close(fig)

    # ---- pentingnya parameter (ablation) di 3 simulator ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(GROUPS))
    h = 0.26
    for j, s in enumerate(SIMS):
        d = [h2[s][g]["diff"] for g in GROUPS]
        e = []
        for g in GROUPS:
            a = list(vals(data, s, f"wide-no{g}", is_ood, "fall_rate", 100).values())
            b = list(vals(data, s, "wide", is_ood, "fall_rate", 100).values())
            e.append(float(np.hypot(np.std(a), np.std(b))))
        ax.barh(y - h + h * j, d, h * 0.92, xerr=e, color=SRC_COLOR[s], label=SRC_LABEL[s], error_kw=dict(lw=0.8))
        for yi, (dv, ev, g) in enumerate(zip(d, e, GROUPS)):
            if h2[s][g]["p"] < 0.05:
                ax.text(dv + (ev + 0.6) * np.sign(dv if dv else 1), yi - h + h * j, "*", va="center",
                        ha="left" if dv >= 0 else "right", fontsize=11, color=INK)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_yticks(y, [f"tanpa {GROUP_LABEL[g]}" for g in GROUPS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ jatuh OOD vs DR 'lebar' lengkap [poin %]  (positif = kelompok itu penting;  * p < 0,05, Welch, n = 3)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Pentingnya tiap kelompok parameter DR (ablation leave-one-out) — berbeda per simulator", color=INK,
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fase4_param_importance.png")
    plt.close(fig)

    # ---- gap sim-to-sim per level ----
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(LEVELS))
    for j, s in enumerate(("matched", "menagerie")):
        mu = [gaps[s][m][0] for m in LEVELS]
        sd = [gaps[s][m][1] for m in LEVELS]
        ax.bar(x - 0.2 + 0.4 * j, mu, 0.38, yerr=sd, color=SRC_COLOR[s], label=f"{SRC_LABEL[s]} − Isaac",
               error_kw=dict(lw=0.8))
        for xi, v in zip(x, mu):
            ax.text(xi - 0.2 + 0.4 * j, v + 1.5, num(v), ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [LEVEL_LABEL[m] for m in LEVELS])
    ax.set_ylabel("gap jatuh OOD [poin %]")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    ax.set_title("Gap sim-to-sim (MuJoCo − Isaac, checkpoint sama) mengecil dengan DR lebih lebar", fontsize=10,
                 color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "fase4_sim2sim_gap.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
