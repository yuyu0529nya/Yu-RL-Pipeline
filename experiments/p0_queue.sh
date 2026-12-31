#!/usr/bin/env bash
set -euo pipefail
for arm in "$@"; do
  if [[ "$arm" == "verl" ]]; then
    while ! test -f long/p0/verl.exit; do sleep 5; done
    test "$(cat long/p0/verl.exit)" = 0
    test "$(wc -l < results/p0/verl/steps.txt)" -eq 104
    continue
  fi
  sleep 4
  echo "$(date -u) starting $arm"
  test ! -e long/p0/"$arm".log
  case "$arm" in
    uniform|priority|corrected|dense|projected) cmd=(bash experiments/p0_yu.sh "$arm");;
    gradients|greedy|nll|greedy_more|nll_more) cmd=(bash experiments/p0_measure.sh "$arm");;
    *) exit 2;;
  esac
  if "${cmd[@]}" >long/p0/"$arm".log 2>&1; then
    echo 0 >long/p0/"$arm".exit
    echo "$(date -u) finished $arm"
  else
    echo $? >long/p0/"$arm".exit
    exit 1
  fi
done
