#!/usr/bin/env bash
# Locked test runs (needs a clean, committed tree; run after freeze.py)
cd "$(dirname "$0")/.."
export FINAL_RUN=1
f() { python3 scripts/run_final.py --threads 2 "$@"; }
( f --solution rf; f --solution baseline; f --solution planned --seeds 0 1 2 ) >> logs/finalA.log 2>&1 &
( f --solution improved; f --solution planned --seeds 3 4 ) >> logs/finalC.log 2>&1 &
wait
echo ALL_DONE >> logs/finalA.log
