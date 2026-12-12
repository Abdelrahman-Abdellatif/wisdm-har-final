#!/usr/bin/env bash
# Development queue, final version (balanced over two 2-thread streams). Finished folds are skipped.
# lr 1e-4 configs get fold 0 only (successive halving: they continue only if fold 0 beats lr 1e-3).
cd "$(dirname "$0")/.."
waitpid() { while kill -0 "$1" 2>/dev/null; do sleep 20; done; }
d() { python3 scripts/run_dev.py --threads 2 "$@"; }
( waitpid "${PA:-0}"
  d --config baseline_lr1e-3 --folds 0 1 2; d --config clean_augment --folds 0 1 2
  d --config baseline --folds 0; d --config clean_only --folds 2 ) >> logs/streamA.log 2>&1 &
( waitpid "${PB:-0}"
  d --config improved_lr1e-3 --folds 0 1 2; d --config window_norm_only --folds 0 1 2
  d --config improved --folds 0; d --config clean_only --folds 0 1 ) >> logs/streamB.log 2>&1 &
wait
