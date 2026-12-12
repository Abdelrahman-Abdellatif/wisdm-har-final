#!/usr/bin/env bash
# Resumable development queue: finished (config, fold) results are skipped.
cd "$(dirname "$0")/.."
A="baseline_lr1e-3 baseline clean_only"
B="improved_lr1e-3 improved window_norm_only"
( for c in $A; do python3 scripts/run_dev.py --config $c --folds 0 1 2 --threads 2; done ) > logs/streamA.log 2>&1 &
( for c in $B; do python3 scripts/run_dev.py --config $c --folds 0 1 2 --threads 2; done ) > logs/streamB.log 2>&1 &
wait
