#!/usr/bin/env bash
# Fase 3: (a) grid Isaac ulang dengan definisi jatuh badan+kepala (GPU) || (b) grid MuJoCo 2 varian (CPU).
#   bash scripts/run_fase3_queue.sh       hasil yang sudah ada dilewati
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LAB=~/robotics/IsaacLab-3.0-beta2
LOG=$REPO/logs/fase3_queue.log
(
  cd $LAB
  for run in $(ls -d logs/rsl_rl/p07_go2_flat/*baseline_s* logs/rsl_rl/p07_dr_*/*_s[0-9]); do
    ck=$(ls $run/model_*.pt | sort -V | tail -1)
    [ -f $REPO/results/eval_grid/$(basename $run)__$(basename $ck .pt).json ] && continue
    case $run in
      *p07_go2_flat*) task=P07-Go2-Flat-v0 ;;
      *) t=$(basename $run | sed -E 's/^[0-9-]+_[0-9-]+_//; s/_s[0-9]+$//'); task=P07-Go2-DR-$t-v0 ;;
    esac
    ./isaaclab.sh -p $REPO/scripts/eval_grid_isaaclab.py --headless --checkpoint $ck --agent_task $task 2>&1 \
      | grep -E "GRID_DONE|Traceback" >> $LOG
  done
  echo "[$(date +%T)] ISAAC_DONE" >> $LOG
) &
(
  for v in matched menagerie; do
    $REPO/.venv-mujoco/bin/python $REPO/scripts/eval_grid_mujoco.py --variant $v --workers 12 2>&1 \
      | grep -E "MJ_DONE|Traceback|Error" >> $LOG
  done
  echo "[$(date +%T)] MUJOCO_DONE" >> $LOG
) &
wait
echo "[$(date +%T)] FASE3_QUEUE_DONE" >> $LOG
