#!/usr/bin/env bash
# Reproduce the main comparison end to end.
#   bash run_all.sh /path/to/wisdm-dataset
# Takes about 6 hours on a 4-core CPU (no GPU used).
set -euo pipefail
DATA=${1:?give the path to the unzipped wisdm-dataset folder}
cp "$DATA/activity_key.txt" activity_key.txt
python -m pytest -q tests                                   # unit tests
python scripts/build_windows.py --data "$DATA"              # windows + split file
bash scripts/dev_queue.sh                                   # development phase (DeepConvLSTM configs)
python scripts/run_rf_dev.py                                # development phase (Random Forest grid)
python scripts/freeze.py                                    # choose settings from dev results only
FINAL_RUN=1 python scripts/run_final.py --solution rf
FINAL_RUN=1 python scripts/run_final.py --solution baseline
FINAL_RUN=1 python scripts/run_final.py --solution improved
python scripts/run_challenge_test.py --model rf             # focused test of the dataset challenge
python scripts/analyse.py                                   # all tables and figures
