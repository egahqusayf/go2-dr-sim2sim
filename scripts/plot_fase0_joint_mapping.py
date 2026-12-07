"""Fase 0: diagram pemetaan urutan sendi Isaac Lab <-> MuJoCo dan tabel perbedaan spesifikasi Go2."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
spec = json.loads((ROOT / "notes" / "isaaclab_go2_spec.json").read_text())
isaac = spec["joint_names (Isaac order)"]
legs, parts = ["FL", "FR", "RL", "RR"], ["hip", "thigh", "calf"]
mujoco = [f"{l}_{p}_joint" for l in legs for p in parts]  # urutan Menagerie (per kaki)
colors = {"hip": "#4C78A8", "thigh": "#F58518", "calf": "#54A24B"}

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1, 1.1]})
for i, (a, b) in enumerate(zip(isaac, mujoco)):
    y = 11 - i
    ax.text(0, y, f"[{i:2d}] {a}", ha="right", va="center", fontsize=10, color=colors[a.split("_")[1]], family="monospace")
    ax.text(1, y, f"[{i:2d}] {b}", ha="left", va="center", fontsize=10, color=colors[b.split("_")[1]], family="monospace")
    j = mujoco.index(a)
    ax.annotate("", xy=(0.97, 11 - j), xytext=(0.03, y), arrowprops=dict(arrowstyle="->", color="#888", lw=1))
ax.text(0, 12.3, "Isaac Lab (per TIPE sendi)", ha="right", fontsize=12, weight="bold")
ax.text(1, 12.3, "MuJoCo Menagerie (per KAKI)", ha="left", fontsize=12, weight="bold")
ax.set_xlim(-1.1, 2.1); ax.set_ylim(-1, 13); ax.axis("off")
ax.set_title("Urutan sendi BERBEDA: aksi & observasi harus dipermutasi\nmujoco_idx = [isaac.index(n) for n in mujoco_names]", fontsize=11)

rows = [
    ["Aspek", "Isaac Lab (Go2 flat)", "MuJoCo Menagerie", "Tindakan"],
    ["Physics dt", "0.005 s", "0.002 s", "set timestep=0.005"],
    ["Kontrol", "decimation 4 → 50 Hz", "-", "step policy tiap 0.02 s"],
    ["Aktuator", "DCMotor kp=25, kd=0.5", "motor torsi (kp=1)", "PD+DCMotor (Python)"],
    ["Batas torsi", "23.5 Nm (semua)", "23.7 / calf 45.4 Nm", "clip 23.5 Nm"],
    ["Aksi", "q* = q0 + 0.25·a", "-", "sama"],
    ["Gesekan kaki", "0.8 / 0.6 (multiply)", "0.8 + lantai 1.0 (max)", "samakan efektif"],
    ["Massa total", "cek di Fase 1", "15.21 kg", "bandingkan"],
    ["Observasi", "48 dim (7 term)", "-", "susun dari qpos/qvel"],
]
t = ax2.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="left", colWidths=[0.17, 0.29, 0.27, 0.27])
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 2.0)
for (r, c), cell in t.get_celld().items():
    if r == 0:
        cell.set_facecolor("#333"); cell.set_text_props(color="white", weight="bold")
    elif c == 3:
        cell.set_facecolor("#FFF3CD")
ax2.axis("off"); ax2.set_title("Hal yang wajib disamakan untuk sim-to-sim (Fase 3)", fontsize=11)
plt.tight_layout()
out = ROOT / "results" / "figures" / "fase0_joint_mapping_and_spec.png"
plt.savefig(out, dpi=130); print("saved", out)
