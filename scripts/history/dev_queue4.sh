#!/usr/bin/env bash
# Extra development config added after fold results showed subjects 1637-1640 use a different watch axis frame.
cd "$(dirname "$0")/.."
waitpid() { while kill -0 "$1" 2>/dev/null; do sleep 20; done; }
( waitpid "${PA:-0}"; python3 scripts/run_dev.py --threads 2 --config clean_augment_rot180 --folds 0 1 ) >> logs/streamA.log 2>&1 &
( waitpid "${PB:-0}"; python3 scripts/run_dev.py --threads 2 --config clean_augment_rot180 --folds 2 ) >> logs/streamB.log 2>&1 &
wait
