#!/bin/bash
# Threefold Si–C scan, then the hexagonal-hole edge, then its scan.
# A point that the solver rejects is recorded and skipped.
set -u
cd "$(dirname "$0")"
run_one() {
  local d="$1"
  if [ -f "$d/ursadft_results.json" ]; then echo SKIP "$d"; return 0; fi
  echo START "$d"
  if ./launch.sh "$d" > "$d/output.op" 2> "$d/output.err"; then
    echo DONE "$d"
  else
    echo FAIL "$d"
  fi
}
/home/Ubuntu/repro_venv/bin/python3 - << 'PY'
from pathlib import Path
from si_scan import build
build(Path("si3_relax/relaxed.extxyz"), Path("si3_scan"), 3)
PY
for d in si3_scan/s_*; do run_one "$d"; done
/home/Ubuntu/mace_pred/venv/bin/python3 pore.py
run_one si_pore_relax
if [ -f si_pore_relax/relaxed.extxyz ]; then
  /home/Ubuntu/repro_venv/bin/python3 - << 'PY'
from pathlib import Path
from si_scan import build
build(Path("si_pore_relax/relaxed.extxyz"), Path("si_pore_scan"), 2)
PY
  for d in si_pore_scan/s_*; do run_one "$d"; done
fi
echo PBE_SCANS_DONE
