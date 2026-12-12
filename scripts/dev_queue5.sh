#!/usr/bin/env bash
# Resume after the cloud machine restarted (finished folds are skipped automatically).
cd "$(dirname "$0")/.."
d() { python3 scripts/run_dev.py --threads 2 "$@"; }
( d --config clean_augment_rot180 --folds 0 2; d --config baseline --folds 0; d --config clean_only --folds 2 ) >> logs/streamA.log 2>&1 &
( d --config clean_augment_rot180 --folds 1; d --config improved --folds 0; d --config clean_only --folds 0 1 ) >> logs/streamB.log 2>&1 &
wait
