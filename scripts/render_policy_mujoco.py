"""Fase 3: render policy (ONNX) di MuJoCo -> GIF + filmstrip, beberapa policy berdampingan.

    MUJOCO_GL=egl .venv-mujoco/bin/python scripts/render_policy_mujoco.py --variant menagerie \
        --runs none_s0 wide_s0 --out fase3_menagerie_none_vs_wide
"""

import argparse
import glob
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mujoco_go2 import DECIMATION, DT, EPISODE_S, Go2Sim, OnnxPolicy  # noqa: E402

LAB = Path.home() / "robotics" / "IsaacLab-3.0-beta2" / "logs" / "rsl_rl"
FIG = ROOT / "results" / "figures"
LABEL = {"none": "tanpa DR", "narrow": "sempit", "medium": "sedang", "wide": "lebar", "baseline": "Fase 1"}


def find_onnx(run_tag):
    hits = sorted(glob.glob(str(LAB / "*" / f"*_{run_tag}" / "exported" / "policy.onnx")))
    if not hits:
        raise FileNotFoundError(run_tag)
    return hits[-1]


def rollout(variant, onnx, cmd, seconds, params, w, h, fps_div, fixed_len=None, warmup=0):
    sim = Go2Sim(variant)
    sim.set_params(**params)
    sim.reset()
    pol = OnnxPolicy(onnx)
    r = mujoco.Renderer(sim.m, h, w)
    cam = mujoco.MjvCamera()
    if fixed_len is None:
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = sim.base
        cam.distance, cam.azimuth, cam.elevation = 1.6, 135, -18
    else:  # kamera dunia tetap, geometri sama dengan render_policy_isaaclab.py
        L = fixed_len
        eye, look = np.array([L / 2, -max(2.5, 0.9 * L), 0.9]), np.array([L / 2, 0.0, 0.2])
        dv = look - eye
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = look
        cam.distance = float(np.linalg.norm(dv))
        cam.azimuth = float(np.degrees(np.arctan2(dv[1], dv[0])))
        cam.elevation = float(np.degrees(np.arcsin(dv[2] / np.linalg.norm(dv))))
        sim.m.vis.global_.fovy = 36.0  # = kamera viewport Isaac (focal 18,15 mm, aperture 20,95 -> HFOV 60 deg, 16:9)
    frames, fell_t = [], None
    obs = sim.obs(np.array(cmd))
    for i in range(int(seconds / (DT * DECIMATION))):
        if fell_t is None:
            _, contact = sim.step(pol(obs))
            obs = sim.obs(np.array(cmd))
            if contact:
                fell_t = (i + 1) * DT * DECIMATION
        if i >= warmup and (i - warmup) % fps_div == 0:
            r.update_scene(sim.d, camera=cam)
            frames.append((r.render().copy(), (i + 1) * DT * DECIMATION, fell_t))
    return frames, fell_t


def label(img, text, sub, color):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
        f2 = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        f = f2 = ImageFont.load_default()
    dr.rectangle([0, 0, im.width, 40], fill=(255, 255, 255))
    dr.text((8, 3), text, fill=(25, 25, 25), font=f)
    dr.text((8, 22), sub, fill=color, font=f2)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="matched")
    ap.add_argument("--runs", nargs="+", default=["none_s0"])
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.6, 0.0, 0.3])
    ap.add_argument("--friction", type=float, default=0.8)
    ap.add_argument("--mass", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixed_cam", action="store_true", help="kamera dunia tetap seperti render Isaac (lurus +x)")
    ap.add_argument("--warmup", type=int, default=0, help="step kontrol sebelum frame pertama (Isaac: 30)")
    ap.add_argument("--size", type=int, nargs=2, default=[400, 300])
    a = ap.parse_args()
    (W, H), DIV = a.size, 2  # 25 fps
    L = a.cmd[0] * (a.seconds - a.warmup * DT * DECIMATION) if a.fixed_cam else None
    params = dict(friction=a.friction, mass=a.mass)
    cols = []
    for tag in a.runs:
        frames, fell = rollout(a.variant, find_onnx(tag), a.cmd, a.seconds, params, W, H, DIV, L, a.warmup)
        base_tag = tag.rsplit("_s", 1)[0]
        if base_tag.startswith("wide-no"):
            grp = {"friction": "gesekan", "mass": "massa", "motor": "motor", "latency": "latensi", "push": "dorongan"}
            lvl = f"lebar tanpa {grp.get(base_tag[7:], base_tag[7:])}"
        else:
            lvl = LABEL.get(base_tag, base_tag)
        cols.append((f"{lvl} ({tag.rsplit('_', 1)[1]}), MuJoCo {a.variant}", frames))
        print(tag, "jatuh pada", fell, "s" if fell else "(tidak jatuh)")
    gif = []
    for fi in range(len(cols[0][1])):
        row = []
        for name, frames in cols:
            img, t, fell = frames[fi]
            st = f"t = {t:4.1f} s" + (f"   JATUH di {fell:.2f} s" if fell is not None and t >= fell else "")
            row.append(label(img, name, st, (220, 60, 61) if (fell is not None and t >= fell) else (102, 102, 102)))
        canvas = Image.new("RGB", (W * len(row), H), (255, 255, 255))
        for j, im in enumerate(row):
            canvas.paste(im, (j * W, 0))
        gif.append(canvas)
    gif[0].save(FIG / f"{a.out}.gif", save_all=True, append_images=gif[1:], duration=int(1000 * DT * DECIMATION * DIV), loop=0)
    # filmstrip: 6 waktu x policy
    idx = np.linspace(0, len(gif) - 1, 6).astype(int)
    strip = Image.new("RGB", (W * len(cols), H * len(idx)), (255, 255, 255))
    for r_, i in enumerate(idx):
        strip.paste(gif[i], (0, r_ * H))
    strip = strip.resize((strip.width * 2 // 3, strip.height * 2 // 3))
    strip.save(FIG / f"{a.out}_filmstrip.png")
    print("OUT", FIG / f"{a.out}.gif", FIG / f"{a.out}_filmstrip.png")


if __name__ == "__main__":
    main()
