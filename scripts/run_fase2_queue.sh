#!/usr/bin/env bash
# Antrian Fase 2: train semua level DR & ablation, lalu evaluasi grid tiap checkpoint.
#   bash scripts/run_fase2_queue.sh            (dijalankan dari mana saja)
# Run yang model_999.pt-nya sudah ada dilewati, jadi aman dijalankan ulang.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LAB=~/robotics/IsaacLab-3.0-beta2
SEEDS="${SEEDS:-0 1 2}"
LOG=$REPO/logs/fase2_queue.log
cd $LAB
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 10 > $REPO/logs/fase2_gpu.csv 2>/dev/null &
GPU_PID=$!
grid() {  # $1 = checkpoint, $2 = agent task
  ./isaaclab.sh -p $REPO/scripts/eval_grid_isaaclab.py --headless --export --checkpoint "$1" --agent_task "$2" 2>&1 \
    | grep -E "GRID_DONE|Error" >> $LOG
}
# 0) grid baseline Fase 1 (tanpa DR, 300 iterasi)
for s in 0 1 2 3 4; do
  c=$(ls -d logs/rsl_rl/p07_go2_flat/*baseline_s$s | tail -1)/model_299.pt
  [ -f $REPO/results/eval_grid/$(basename $(dirname $c))__model_299.json ] || grid $c P07-Go2-Flat-v0
done
TASKS="none narrow medium wide wide-nofriction wide-nomass wide-nomotor wide-nolatency wide-nopush"
for t in $TASKS; do
  for s in $SEEDS; do
    exp=p07_dr_${t//-/_}
    if ls logs/rsl_rl/$exp/*_${t}_s$s/model_999.pt >/dev/null 2>&1; then continue; fi
    T0=$(date +%s)
    echo "[$(date +%T)] TRAIN $t s$s" >> $LOG
    ./isaaclab.sh -p $REPO/scripts/train.py --task P07-Go2-DR-$t-v0 --headless --seed $s --run_name ${t}_s$s \
      > $REPO/logs/train_dr_${t}_s$s.log 2>&1
    c=$(ls -d logs/rsl_rl/$exp/*_${t}_s$s | tail -1)/model_999.pt
    echo "[$(date +%T)] TRAIN_DONE $t s$s $(( $(date +%s)-T0 ))s exists=$([ -f $c ] && echo y || echo n)" >> $LOG
    [ -f $c ] && grid $c P07-Go2-DR-$t-v0
  done
done
kill $GPU_PID
echo "[$(date +%T)] QUEUE_DONE" >> $LOG
