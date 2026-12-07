#!/usr/bin/env bash
# Pantau antrian Fase 2 secara live di terminal (Ctrl+C untuk keluar; training TIDAK ikut berhenti).
#   bash scripts/watch_fase2.sh          ringkasan, diperbarui tiap 2 s
#   bash scripts/watch_fase2.sh --raw    log mentah rsl_rl dari run yang sedang berjalan (tail -f)
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOG=$REPO/logs/fase2_queue.log
TOTAL=27

current_log() { ls -t $REPO/logs/train_dr_*.log 2>/dev/null | head -1; }

if [ "${1:-}" = "--raw" ]; then
  f=$(current_log); echo "== $f =="; exec tail -n 40 -f "$f"
fi

field() {  # nilai terakhir dari baris "<nama>: <nilai>" di log rsl_rl
  grep -a "$2:" "$1" | tail -1 | awk -F': ' '{gsub(/ /,"",$2); print $2}'
}
bar() {  # $1 = sekarang, $2 = total, $3 = lebar
  local n=$(( $1 * $3 / ($2 > 0 ? $2 : 1) )); printf '['; printf '%*s' $n '' | tr ' ' '#'; printf '%*s' $(( $3 - n )) '' | tr ' ' '.'; printf ']'
}

while true; do
  f=$(current_log)
  done_n=$(grep -c TRAIN_DONE $LOG 2>/dev/null); done_n=${done_n:-0}
  it=$(grep -a "Learning iteration" "$f" | tail -1 | sed -E 's/.*iteration ([0-9]+)\/([0-9]+).*/\1 \2/')
  cur=${it% *}; max=${it#* }
  gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null)
  clear
  echo "Project 7 - Fase 2: training DR  ($(date +%T))"
  echo "================================================================"
  printf "Antrian   : %s %d/%d run selesai\n" "$(bar $done_n $TOTAL 30)" "$done_n" "$TOTAL"
  echo "Run aktif : $(basename "$f" .log | sed 's/train_dr_//')"
  printf "Iterasi   : %s %s/%s\n" "$(bar ${cur:-0} ${max:-1} 30)" "${cur:-?}" "${max:-?}"
  echo "Waktu     : $(field "$f" 'Time elapsed')   ETA run ini: $(field "$f" 'ETA')"
  echo "----------------------------------------------------------------"
  echo "Mean reward           : $(field "$f" 'Mean reward')"
  echo "Panjang episode [step]: $(field "$f" 'Mean episode length')   (maks 1000)"
  echo "Error kecepatan xy    : $(field "$f" 'error_vel_xy') m/s"
  echo "Error yaw             : $(field "$f" 'error_vel_yaw') rad/s"
  echo "Jatuh (base_contact)  : $(field "$f" 'Episode_Termination/base_contact')"
  echo "Steps per second      : $(field "$f" 'Steps per second')"
  echo "GPU (VRAM, util, suhu): $gpu"
  echo "----------------------------------------------------------------"
  echo "Riwayat antrian (5 terakhir):"
  grep -E "TRAIN_DONE|GRID_DONE|Error" $LOG | tail -5 | sed -E 's#/home/[^ ]*/eval_grid/##; s/^/  /'
  grep -q QUEUE_DONE $LOG && { echo; echo "ANTRIAN SELESAI"; break; }
  sleep 2
done
