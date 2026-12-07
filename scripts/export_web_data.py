"""Ekspor angka ringkas untuk halaman portofolio (portfolio_web/data.js).

Semua angka dihitung ulang dari JSON grid (sama dengan plot_fase3_sim2sim.py), tidak disalin tangan.

    .venv-mujoco/bin/python scripts/export_web_data.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_fase3_sim2sim import is_nom, is_ood, load, per_run  # noqa: E402

LEVELS = ["baseline", "none", "narrow", "medium", "wide"]
ABL = ["friction", "mass", "motor", "latency", "push"]


def ms(v):
    return [round(float(np.mean(v)), 3), round(float(np.std(v)), 3), len(v)]


def main():
    data = load()
    out = {"levels": {}, "heat": {}, "ablation": {}, "sweeps": {}}
    any_cells = next(iter(data["isaac"]["wide"].values()))
    fr = sorted({c["friction"] for c in any_cells if c["group"] == "heatmap"})
    ma = sorted({c["mass"] for c in any_cells if c["group"] == "heatmap"})
    out["axes"] = {"friction": fr, "mass": ma}
    for src, d in data.items():
        out["levels"][src] = {}
        out["heat"][src] = {}
        out["sweeps"][src] = {}
        for m in LEVELS + ["wide-nolatency"]:
            if m not in d:
                continue
            runs = d[m]
            out["levels"][src][m] = {
                "ood_fall": ms([100 * per_run(c, is_ood, "fall_rate") for c in runs.values()]),
                "nom_fall": ms([100 * per_run(c, is_nom, "fall_rate") for c in runs.values()]),
                "nom_err": ms([per_run(c, is_nom, "lin_vel_err") for c in runs.values()]),
            }
            if m not in LEVELS:
                continue
            grid = []
            for mass in ma:
                row = []
                for f in fr:
                    v = [next(c["fall_rate"] for c in cells if c["group"] == "heatmap" and c["friction"] == f
                              and c["mass"] == mass) for cells in runs.values()]
                    row.append(round(100 * float(np.mean(v))))
                grid.append(row)
            out["heat"][src][m] = grid
            sw = {}
            for g, key in (("motor", "motor"), ("latency", "latency_ms"), ("push", "push")):
                xs = sorted({c[key] for c in any_cells if c["group"] == g})
                sw[g] = [[x, round(100 * float(np.mean([np.mean([c["fall_rate"] for c in cells
                                                                   if c["group"] == g and c[key] == x])
                                                          for cells in runs.values()])), 1)] for x in xs]
            out["sweeps"][src][m] = sw
        wide = [per_run(c, is_ood, "fall_rate") for c in d["wide"].values()]
        out["ablation"][src] = {}
        for g in ABL:
            k = f"wide-no{g}"
            if k in d:
                v = [per_run(c, is_ood, "fall_rate") for c in d[k].values()]
                out["ablation"][src][g] = round(100 * (np.mean(v) - np.mean(wide)), 1)
    dst = ROOT / "portfolio_web" / "data.js"
    dst.write_text("window.P07=" + json.dumps(out, separators=(",", ":")) + ";\n")
    print(dst, dst.stat().st_size, "bytes")
    for src in out["levels"]:
        print(src, {m: v["ood_fall"][:2] for m, v in out["levels"][src].items()})
    print(out["ablation"])


if __name__ == "__main__":
    main()
