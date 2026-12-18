#!/bin/bash
# Up to three UrsaDFT jobs at once. Each 50-atom point uses about 15 GB,
# and another training job already holds about 8 GB of the 80 GB card.
set -u
cd "$(dirname "$0")"
MAX=3
LOG=pbe_scans.log
PY=/home/Ubuntu/repro_venv/bin/python3

alive() {
  local pidfile="$1/runner.pid"
  [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null
}

slots() {
  local n=0 d
  for d in "$@"; do
    alive "$d" && n=$((n + 1))
  done
  echo "$n"
}

launch() {
  local d="$1"
  if [ -f "$d/ursadft_results.json" ] || alive "$d"; then
    return 0
  fi
  echo START "$d" >> "$LOG"
  OMP_NUM_THREADS=4 ./launch.sh "$d" >"$d/output.op" 2>"$d/output.err" &
  echo $! > "$d/runner.pid"
  echo "    pid $(cat "$d/runner.pid")" >> "$LOG"
}

# The point already relaxing was started by the sequential driver.
echo 1693490 > si3_scan/s_0.98/runner.pid

queue=()
for d in si3_scan/s_*; do
  [ -f "$d/ursadft_results.json" ] && continue
  alive "$d" && continue
  queue+=("$d")
done
queue+=(si_pore_relax)
pore_added=0

echo "POOL $(date -Is) max=$MAX pending=${#queue[@]}" >> "$LOG"

while true; do
  pending=()
  for d in "${queue[@]}"; do
    if [ -f "$d/.failed" ] || [ -f "$d/ursadft_results.json" ] || alive "$d"; then
      continue
    fi
    # A finished failure has a dead pid and no results. Do not relaunch it.
    if [ -f "$d/runner.pid" ] && ! alive "$d"; then
      echo FAIL "$d" >> "$LOG"
      touch "$d/.failed"
      rm -f "$d/runner.pid"
      continue
    fi
    pending+=("$d")
  done

  if [ "$pore_added" -eq 0 ] && [ -f si_pore_relax/relaxed.extxyz ] && ! alive si_pore_relax; then
    if "$PY" - << 'PY'
from pathlib import Path
from si_scan import build
build(Path("si_pore_relax/relaxed.extxyz"), Path("si_pore_scan"), 2)
PY
    then
      for d in si_pore_scan/s_*; do
        queue+=("$d")
        pending+=("$d")
      done
      echo PORE_SCAN_QUEUED >> "$LOG"
    else
      echo PORE_SCAN_NOT_TWOFOLD >> "$LOG"
    fi
    pore_added=1
  fi

  running=$(slots "${queue[@]}")
  for d in "${pending[@]}"; do
    [ "$running" -ge "$MAX" ] && break
    launch "$d"
    running=$((running + 1))
  done

  running=$(slots "${queue[@]}")
  if [ "$running" -eq 0 ] && [ ${#pending[@]} -eq 0 ]; then
    break
  fi
  sleep 20
done

echo PBE_SCANS_DONE >> "$LOG"
