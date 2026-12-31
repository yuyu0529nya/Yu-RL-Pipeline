#!/usr/bin/env bash
set -euo pipefail
while ! test -f long/p0/follow.exit; do sleep 5; done
test "$(cat long/p0/follow.exit)" = 0
bash experiments/p0_queue.sh projected greedy_more nll_more
