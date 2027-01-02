#!/usr/bin/env bash
# Launch after both the P4-2.1 replay and the isolated SGLang setup succeed.
set -euo pipefail
umask 077
[[ "$CUDA_VISIBLE_DEVICES" == 0,1,2,3,6,7 ]]
for job in "long/p421/${1:?previous driver}" "long/p422/${2:?dependency job}"; do
    [[ "$job" =~ ^long/p42[12]/[a-z0-9_]+$ ]]
    until [[ -s "$job.rc" ]]; do
        kill -0 "$(cat "$job.pid")" || { echo "missing driver exit $job"; exit 1; }
        sleep 15
    done
    [[ "$(cat "$job.rc")" == 0 ]] || { echo "failed prerequisite $job"; exit 1; }
done
python3 -um experiments.p422_flow "${3:?smoke name}"
