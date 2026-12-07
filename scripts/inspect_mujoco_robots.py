"""Fase 0: inspeksi model MuJoCo Menagerie (Go2 & ANYmal-C) dan render gambar pembanding.

Jalankan:
    MUJOCO_GL=egl .venv-mujoco/bin/python scripts/inspect_mujoco_robots.py
"""

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

ROBOTS = {
    "Unitree Go2": MENAGERIE / "unitree_go2" / "scene.xml",
    "ANYmal-C": MENAGERIE / "anybotics_anymal_c" / "scene.xml",
}


def describe(name: str, path: Path) -> mujoco.MjModel:
    m = mujoco.MjModel.from_xml_path(str(path))
    print(f"\n=== {name} ({path.relative_to(ROOT)}) ===")
    print(f"timestep={m.opt.timestep}s  nq={m.nq}  nv={m.nv}  nu={m.nu}")
    total_mass = m.body_mass.sum()
    print(f"total mass = {total_mass:.2f} kg")
    print("joint (actuated) order | gainprm[0] (kp) | biasprm[2] (-kd) | ctrlrange / forcerange")
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0]
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        print(
            f"  {i:2d} {jname:28s} kp={m.actuator_gainprm[i, 0]:7.2f} "
            f"bias_kd={m.actuator_biasprm[i, 2]:7.2f} ctrl={m.actuator_ctrlrange[i]} "
            f"force={m.actuator_forcerange[i]}"
        )
    geom_fr = {tuple(np.round(f, 3)) for f in m.geom_friction}
    print("geom friction values (slide, torsion, roll):", geom_fr)
    print("keyframes:", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, k) for k in range(m.nkey)])
    return m


def render(m: mujoco.MjModel, w: int = 640, h: int = 480) -> Image.Image:
    d = mujoco.MjData(m)
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = d.qpos[:3]
    cam.distance = 1.6 if m.body_mass.sum() < 30 else 2.6
    cam.azimuth, cam.elevation = 135, -20
    with mujoco.Renderer(m, h, w) as r:
        r.update_scene(d, cam)
        return Image.fromarray(r.render())


if __name__ == "__main__":
    tiles = []
    for name, path in ROBOTS.items():
        model = describe(name, path)
        img = render(model)
        ImageDraw.Draw(img).text((10, 10), f"MuJoCo: {name}", fill=(255, 255, 255))
        tiles.append(img)
    canvas = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width
    out = OUT / "fase0_mujoco_go2_vs_anymalc.png"
    canvas.save(out)
    print("\nsaved", out)
