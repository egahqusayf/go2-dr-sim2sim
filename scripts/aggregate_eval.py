"""Gabungkan JSON hasil eval_isaaclab.py -> tabel mean ± std per (metode, tag), simpan CSV + Markdown.

    python3 scripts/aggregate_eval.py --pattern "*baseline_s*__model_299__nominal.json" --out results/tables/fase1_baseline
"""

import argparse
import csv
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["lin_vel_err", "yaw_rate_err", "fall_rate", "ep_len_s", "power_W", "cot", "base_height"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="*.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted((ROOT / "results" / "eval").glob(a.pattern)):
        d = json.loads(f.read_text())
        run = Path(d["checkpoint"]).parent.name
        method = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", run)
        method = re.sub(r"_s\d+$", "", method)
        groups[(method, d["tag"])].append(d)
    rows = []
    for (method, tag), ds in sorted(groups.items()):
        row = {"method": method, "tag": tag, "n_seeds": len(ds)}
        for m in METRICS:
            v = [d[m] for d in ds]
            row[m] = f"{st.mean(v):.4f} ± {st.stdev(v) if len(v) > 1 else 0:.4f}"
        rows.append(row)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    md += ["| " + " | ".join(str(r[k]) for k in rows[0]) + " |" for r in rows]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
