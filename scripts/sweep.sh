#!/usr/bin/env bash
# The sweep behind the published results: 7 doses x 2 seeds, 4 runs at a time, 2 CPU threads each.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../results/logs
jobs=()
for seed in 0 1; do for k in 0 1 3 5 10 30 100; do jobs+=("$k $seed"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c 'python -u train.py --poison $0 --seed $1 --steps 3000 --threads 2 > ../results/logs/poison-$0_seed-$1.log 2>&1'
