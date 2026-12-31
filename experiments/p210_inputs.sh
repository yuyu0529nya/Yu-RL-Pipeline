#!/usr/bin/env bash
# Recreate all private inputs in a scratch workspace and compare immutable digests.
# MODEL must contain the matching Qwen2.5-7B-Instruct tokenizer.
set -euo pipefail
: "${MODEL:?}" "${P0_DATA:?}" "${P28_ARCHIVE:?}"
repo=$PWD
export MODEL="$(cd "$MODEL" && pwd)" P0_DATA="$(cd "$P0_DATA" && pwd)"
export P28_ARCHIVE="$(cd "$(dirname "$P28_ARCHIVE")" && pwd)/$(basename "$P28_ARCHIVE")"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
umask 077
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
ln -s "$repo/experiments" experiments
mkdir -p long/{p0,p27,p28,p29} results/{long,p0,p27/report,p28/report,p29/report}
cp "$repo/results/long/rows.json" results/long/
cp "$repo/results/p29/report/"{protocol.json,steps.csv} results/p29/report/
python3 -m experiments.p0_bank
cmp "$repo/results/p0/bank.json" results/p0/bank.json
python3 -m experiments.p27_task
python3 -m experiments.p28_data
cp results/p28/report/cases.csv results/p29/report/
python3 -m experiments.p29_data
python3 -m experiments.p210_data
python3 -m experiments.p210_replay
python3 -m experiments.p210_source
for name in inputs.json mix.csv cases.csv stress_cases.csv replay.csv; do
    cmp "$repo/results/p210/report/$name" "results/p210/report/$name"
done
echo "All P2-9 input hashes and P2-10 portable input files match."
