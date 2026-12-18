#!/bin/bash
# Waits for the two ionic relaxations, then runs the constrained bond scans.
set -euo pipefail
cd "$(dirname "$0")"
while ! grep -q ALL_DONE si_relax.log; do
  if grep -q '^FAIL' si_relax.log; then
    echo "relaxation failed"
    exit 1
  fi
  sleep 30
done
/home/Ubuntu/repro_venv/bin/python3 si_scan.py
for motif in si3_scan si_edge_scan; do
  for d in "$motif"/s_*; do
    if [ -f "$d/ursadft_results.json" ]; then echo SKIP "$d"; continue; fi
    echo START "$d"
    ./launch.sh "$d" > "$d/output.op" 2> "$d/output.err" || { echo FAIL "$d"; exit 1; }
    echo DONE "$d"
  done
done
echo SCANS_DONE
