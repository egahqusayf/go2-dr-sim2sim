"""Pembungkus train.py resmi Isaac Lab (rsl_rl) yang mendaftarkan task p07_tasks terlebih dahulu.

    cd ~/robotics/IsaacLab-3.0-beta2
    ./isaaclab.sh -p <repo>/scripts/train.py --task P07-Go2-Flat-v0 --headless --seed 0 --run_name baseline_s0
Log tersimpan di <IsaacLab>/logs/rsl_rl/p07_go2_flat/.
"""

import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ISAACLAB = Path.home() / "robotics" / "IsaacLab-3.0-beta2"
RSL_DIR = ISAACLAB / "scripts" / "reinforcement_learning" / "rsl_rl"

sys.path[:0] = [str(REPO), str(RSL_DIR)]
import p07_tasks  # noqa: E402,F401  (gym.register)

sys.argv[0] = str(RSL_DIR / "train.py")
runpy.run_path(str(RSL_DIR / "train.py"), run_name="__main__")
