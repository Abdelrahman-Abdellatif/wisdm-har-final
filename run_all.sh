#!/usr/bin/env bash
# Reproduce the study.
#   bash run_all.sh /path/to/wisdm-dataset          locked test with the committed frozen settings (~4 h, 4-core CPU)
#   bash run_all.sh /path/to/wisdm-dataset --full   also re-run the whole development phase first (~+8 h);
#                                                   the re-derived choices go to configs/frozen_rerun.json for comparison
set -euo pipefail
DATA=${1:?give the path to the unzipped wisdm-dataset folder}
mkdir -p logs
cp "$DATA/activity_key.txt" activity_key.txt
python3 -m pytest -q tests                                        # unit tests
python3 scripts/build_windows.py --data "$DATA"                   # windows (+ checks the split file)
if [[ "${2:-}" == "--full" ]]; then
  bash scripts/dev_all.sh                                         # development phase, dev people only
  python3 scripts/freeze.py --out configs/frozen_rerun.json       # choices from dev results only
fi
export FINAL_RUN=1                                                # locked test: refuses to run with uncommitted code/config
f() { python3 scripts/run_final.py --threads 2 "$@"; }
( f --solution rf; f --solution baseline; f --solution planned --seeds 0 1 2 ) >> logs/finalA.log 2>&1 &
( f --solution improved; f --solution planned --seeds 3 4 ) >> logs/finalB.log 2>&1 &
wait
unset FINAL_RUN
python3 scripts/run_dev.py --threads 4 --config baseline_lr1e-3 --folds 0 --shuffle_labels --epochs 5   # network sanity
python3 scripts/run_dev.py --threads 4 --config baseline_lr1e-3 --folds 0 --batch_first 0              # reference quirk
python3 scripts/frame_check.py                                    # axis-frame evidence (dev people)
python3 scripts/run_challenge_test.py --model rf --threads 4      # dataset challenge: random vs person split
python3 scripts/run_challenge_test.py --model dcl --threads 4
python3 scripts/analyse.py                                        # every table and figure
