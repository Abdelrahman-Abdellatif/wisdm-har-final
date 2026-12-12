#!/usr/bin/env bash
# Phase 2: freeze from development results, commit, then the locked test and the network sanity checks.
cd "$(dirname "$0")/.."
while pgrep -f dev_queue5.sh > /dev/null; do sleep 30; done
# successive halving: the reference learning rate 1e-4 continues only if it beat 1e-3 on fold 0
python3 - <<'PY' > /tmp/halving.txt
import json
b4 = json.load(open("results/dev/baseline_fold0_seed0.json"))["macro_f1"]
b3 = json.load(open("results/dev/baseline_lr1e-3_fold0_seed0.json"))["macro_f1"]
print("extend" if b4 > b3 else "stop")
PY
if grep -q extend /tmp/halving.txt; then python3 scripts/run_dev.py --threads 4 --config baseline --folds 1 2 >> logs/streamA.log 2>&1; fi
python3 scripts/freeze.py > logs/freeze.log 2>&1
git add configs/frozen.json results/dev logs/freeze.log scripts && git commit -q -m "Freeze all settings from development results (before the locked test)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_012WbmRiQi4w2Jxru5ZRE1Hq"
export FINAL_RUN=1
f() { python3 scripts/run_final.py --threads 2 "$@"; }
d() { python3 scripts/run_dev.py --threads 2 "$@"; }
( f --solution rf; f --solution baseline; f --solution planned --seeds 0 1 2 ) >> logs/finalA.log 2>&1 &
( f --solution improved; f --solution planned --seeds 3 4;
  d --config baseline_lr1e-3 --folds 0 --shuffle_labels --epochs 5;
  d --config baseline_lr1e-3 --folds 0 --batch_first 0;
  python3 scripts/run_challenge_test.py --model dcl --threads 2 ) >> logs/finalB.log 2>&1 &
wait
echo ALL_DONE >> logs/finalA.log
