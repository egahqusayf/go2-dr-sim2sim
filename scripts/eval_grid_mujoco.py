"""Fase 3: grid evaluasi Fase 2 diulang di MuJoCo untuk semua checkpoint (policy ONNX hasil ekspor).

Sel, 24 perintah tetap, dan arah dorongan identik dengan eval_grid_isaaclab.py (configs/grid_spec.json).
Episode dibagi ke proses paralel (1 episode = 1 tugas).

    .venv-mujoco/bin/python scripts/eval_grid_mujoco.py --variant matched [--pattern "*wide_s*"] [--workers 16]
Hasil: results/eval_grid_mujoco/<varian>/<run>__model_<it>.json  (format sama dengan results/eval_grid/)
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mujoco_go2 import DECIMATION, DT, Go2Sim, OnnxPolicy, run_episode  # noqa: E402

LAB = Path.home() / "robotics" / "IsaacLab-3.0-beta2" / "logs" / "rsl_rl"
SPEC = json.loads((ROOT / "configs" / "grid_spec.json").read_text())
_W = {}


def _init(variant):
    _W["sim"] = Go2Sim(variant)
    _W["pol"] = {}


def _episode(args):
    onnx, e = args
    if onnx not in _W["pol"]:
        _W["pol"] = {onnx: OnnxPolicy(onnx)}
    k = SPEC["envs_per_cell"]
    cell = SPEC["cells"][e // k]
    out = run_episode(_W["sim"], _W["pol"][onnx], SPEC["commands"][e % k],
                      dict(friction=cell["friction"], mass=cell["mass"], motor=cell["motor"], latency=cell["latency"]),
                      push=cell["push"], push_theta=SPEC["push_theta"][e], push_time_s=5.0)
    return e, out


def checkpoints(pattern):
    out = []
    for exp in ["p07_go2_flat", "p07_dr_*"]:
        for run in sorted(LAB.glob(f"{exp}/{pattern}")):
            ck = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
            onnx = run / "exported" / "policy.onnx"
            if ck and onnx.exists() and ("baseline" in run.name or ck[-1].stem == "model_999"):
                out.append((run, ck[-1], onnx))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="matched", choices=["matched", "menagerie"])
    ap.add_argument("--pattern", default="*_s[0-9]")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    outdir = ROOT / "results" / "eval_grid_mujoco" / a.variant
    outdir.mkdir(parents=True, exist_ok=True)
    cks = checkpoints(a.pattern)
    print(f"{len(cks)} checkpoint, varian {a.variant}", flush=True)
    k, n = SPEC["envs_per_cell"], SPEC["num_envs"]
    with Pool(a.workers, initializer=_init, initargs=(a.variant,)) as pool:
        for run, ck, onnx in cks:
            fn = outdir / f"{run.name}__{ck.stem}.json"
            if fn.exists() and not a.force:
                continue
            t0 = time.time()
            res = dict(pool.imap_unordered(_episode, [(str(onnx), e) for e in range(n)], chunksize=8))
            per = {key: np.array([res[e][key] for e in range(n)]) for key in res[0]}
            cells = []
            for ci, cell in enumerate(SPEC["cells"]):
                sl = slice(ci * k, (ci + 1) * k)
                r = dict(cell)
                r["latency_ms"] = cell["latency"] * 1000 * DT
                for key in ["lin_vel_err", "yaw_rate_err", "ep_len_s", "power_W", "base_height"]:
                    r[key] = float(per[key][sl].mean())
                r["fall_rate"] = float(per["fall"][sl].mean())
                r["cot"] = float(per["cot_sum"][sl].sum() / max(per["cot_n"][sl].sum(), 1))
                cells.append(r)
            fn.write_text(json.dumps(dict(checkpoint=str(ck), onnx=str(onnx), simulator="mujoco", variant=a.variant,
                                          envs_per_cell=k, num_envs=n, control_dt=DT * DECIMATION,
                                          eval_wall_s=time.time() - t0, cells=cells), indent=1))
            nom = [c for c in cells if c["group"] == "heatmap" and c["friction"] == 0.8 and c["mass"] == 1.0][0]
            ood = np.mean([c["fall_rate"] for c in cells if not (c["group"] == "heatmap" and c["friction"] == 0.8
                                                                   and c["mass"] == 1.0)])
            print(f"MJ_DONE {a.variant} {run.name} {time.time() - t0:.0f}s nominal fall={nom['fall_rate']:.3f} "
                  f"err={nom['lin_vel_err']:.3f} h={nom['base_height']:.3f} | OOD fall={ood:.3f}", flush=True)


if __name__ == "__main__":
    main()
