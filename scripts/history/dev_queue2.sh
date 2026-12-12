#!/usr/bin/env bash
# Development queue, second version (after fold-0 results showed the window-normalised model lagging).
# lr 1e-4 configs only get fold 0 first (successive halving): they get folds 1-2 only if fold 0 beats lr 1e-3.
cd "$(dirname "$0")/.."
waitpid() { while kill -0 "$1" 2>/dev/null; do sleep 20; done; }
( waitpid "${PA:-0}"
  for c in baseline_lr1e-3 clean_augment clean_only; do python3 scripts/run_dev.py --config $c --folds 0 1 2 --threads 2; done
  python3 scripts/run_dev.py --config baseline --folds 0 --threads 2 ) >> logs/streamA.log 2>&1 &
( waitpid "${PB:-0}"
  for c in improved_lr1e-3 window_norm_only; do python3 scripts/run_dev.py --config $c --folds 0 1 2 --threads 2; done
  python3 scripts/run_dev.py --config improved --folds 0 --threads 2 ) >> logs/streamB.log 2>&1 &
wait
