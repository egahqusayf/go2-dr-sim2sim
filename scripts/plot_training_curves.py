"""Plot kurva training rsl_rl dari file TensorBoard (satu atau lebih run, mis. beberapa seed).

    .venv-mujoco/bin/python scripts/plot_training_curves.py --runs <logdir1> <logdir2> ... --out results/figures/x.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = [
    ("Train/mean_reward", "Mean reward"),
    ("Train/mean_episode_length", "Episode length [step]"),
    ("Episode_Reward/track_lin_vel_xy_exp", "Reward: track lin vel xy"),
    ("Episode_Termination/base_contact", "Fraksi terminasi (jatuh)"),
]


def load(run: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag, _ in TAGS:
        if tag in ea.Tags()["scalars"]:
            ev = ea.Scalars(tag)
            out[tag] = (np.array([e.step for e in ev]), np.array([e.value for e in ev]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Baseline PPO Go2 flat (Isaac Lab)")
    a = ap.parse_args()
    data = [(Path(r).name, load(Path(r))) for r in a.runs]
    fig, axes = plt.subplots(1, len(TAGS), figsize=(4.2 * len(TAGS), 3.4))
    for ax, (tag, label) in zip(axes, TAGS):
        for name, d in data:
            if tag in d:
                ax.plot(*d[tag], lw=1.2, label=name)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("iterasi")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(a.title)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)
