"""Fase 4: gabungkan GIF Isaac Lab & MuJoCo menjadi video berdampingan (baris = policy, kolom = simulator).

Input (results/figures/): fase4_isaac_<run>.gif dari render_policy_isaaclab.py (--zero_init_vel --vx 0.6
--steps 300) dan fase4_mj_<varian>_<run>.gif dari render_policy_mujoco.py (--fixed_cam --warmup 30).

    .venv-mujoco/bin/python scripts/combine_side_by_side.py --runs none_s0 wide_s0
Keluaran: results/figures/fase4_isaac_vs_mujoco.gif (+ .mp4 jika ffmpeg ada) + _filmstrip.png
"""

import argparse
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageSequence

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
LABEL = {"none": "tanpa DR", "narrow": "sempit", "medium": "sedang", "wide": "lebar"}
COLS = [("isaac", "Isaac Lab (PhysX) - tempat training"), ("matched", "MuJoCo matched"),
        ("menagerie", "MuJoCo menagerie")]


def font(sz, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def frames(path, size):
    return [f.convert("RGB").resize(size) for f in ImageSequence.Iterator(Image.open(path))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["none_s0", "wide_s0"])
    ap.add_argument("--panel", type=int, nargs=2, default=[384, 216])
    ap.add_argument("--every", type=int, default=2, help="ambil tiap frame ke-k (2 -> 12,5 fps, file lebih kecil)")
    ap.add_argument("--out", default="fase4_isaac_vs_mujoco")
    a = ap.parse_args()
    W, H = a.panel
    HEAD, ROWLAB = 34, 26
    grid = {}
    for run in a.runs:
        grid[(run, "isaac")] = frames(FIG / f"fase4_isaac_{run}.gif", (W, H))
        for v in ("matched", "menagerie"):
            grid[(run, v)] = frames(FIG / f"fase4_mj_{v}_{run}.gif", (W, H))
    n = min(len(f) for f in grid.values())
    out = []
    for i in range(0, n, a.every):
        canvas = Image.new("RGB", (W * len(COLS), HEAD + len(a.runs) * (H + ROWLAB)), (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        for j, (_, title) in enumerate(COLS):
            dr.text((j * W + 8, 8), title, fill=(25, 25, 25), font=font(15, True))
        for r, run in enumerate(a.runs):
            y0 = HEAD + r * (H + ROWLAB)
            lvl = LABEL.get(run.rsplit("_s", 1)[0], run)
            dr.text((8, y0 + 4), f"Policy: {lvl} (seed {run.rsplit('_s', 1)[1]}),  perintah v_x = 0,6 m/s,  "
                                 f"t = {i * 0.04:4.1f} s", fill=(102, 102, 102), font=font(13))
            for j, (src, _) in enumerate(COLS):
                canvas.paste(grid[(run, src)][i], (j * W, y0 + ROWLAB))
        out.append(canvas)
    gif = FIG / f"{a.out}.gif"
    out[0].save(gif, save_all=True, append_images=out[1:], duration=40 * a.every, loop=0, optimize=True)
    m = len(out)
    idx = [int(k * (m - 1) / 4) for k in range(5)]
    strip = Image.new("RGB", (out[0].width, out[0].height * len(idx)), (255, 255, 255))
    for k, i in enumerate(idx):
        strip.paste(out[i], (0, k * out[0].height))
    strip.resize((strip.width // 2, strip.height // 2)).save(FIG / f"{a.out}_filmstrip.png")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(gif), "-movflags", "faststart",
                        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(FIG / f"{a.out}.mp4")],
                       check=False)
    print("OUT", gif, f"{gif.stat().st_size / 1e6:.1f} MB", "mp4" if shutil.which("ffmpeg") else "(tanpa mp4)")


if __name__ == "__main__":
    main()
