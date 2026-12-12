#!/usr/bin/env bash
# Every development run of the project, in two parallel streams (2 threads each, 4 cores).
# Finished (config, fold) results are skipped, so the script can be resumed.
cd "$(dirname "$0")/.."
mkdir -p logs
d() { python3 scripts/run_dev.py --threads 2 "$@"; }
( d --config baseline_lr1e-3 --folds 0 1 2; d --config improved_lr1e-3 --folds 0 1 2; d --config clean_augment --folds 0 1 2
  d --config baseline --folds 0; d --config clean_only --folds 0 1 2 ) >> logs/dev_streamA.log 2>&1 &
( d --config window_norm_only --folds 0 1 2; d --config clean_augment_rot180 --folds 0 1 2; d --config improved --folds 0 ) >> logs/dev_streamB.log 2>&1 &
wait
# successive halving: a learning rate of 1e-4 continues to folds 1-2 only if it beat 1e-3 on fold 0
python3 - <<'PY'
import json, subprocess
for lo, hi in (("baseline", "baseline_lr1e-3"), ("improved", "improved_lr1e-3")):
    a = json.load(open(f"results/dev/{lo}_fold0_seed0.json"))["macro_f1"]
    b = json.load(open(f"results/dev/{hi}_fold0_seed0.json"))["macro_f1"]
    if a > b:
        subprocess.run(["python3", "scripts/run_dev.py", "--threads", "4", "--config", lo, "--folds", "1", "2"], check=True)
PY
python3 scripts/run_rf_dev.py
python3 scripts/sanity_shuffle_rf.py
