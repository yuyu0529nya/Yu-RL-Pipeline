#!/usr/bin/env bash
set -euo pipefail
while ! test -f long/p0/queue.exit; do sleep 5; done
test "$(cat long/p0/queue.exit)" = 0
export P0_ARMS="uniform priority corrected dense"
bash experiments/p0_queue.sh dense greedy nll
