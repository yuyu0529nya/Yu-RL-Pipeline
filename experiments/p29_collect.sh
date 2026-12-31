#!/usr/bin/env bash
# Pull the anonymous CSV export only if its locked protocol matches this workspace.
# Invoke from the repository root, passing ssh options and user@host as arguments.
set -euo pipefail
test "$#" -ge 1
remote=${P29_REMOTE_ROOT:-/data/yu-rl-pipeline/six-1219}
[[ "$remote" =~ ^/[A-Za-z0-9_./-]+$ ]]
hash=$(python3 -c 'from experiments.p23_plan import sha; from experiments.p29_eval import OUT;print(sha(OUT/"protocol.json"))')
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$@" \
    "cd $remote && test \"\$(cat long/p29/queue.exit)\" = 0 && test \"\$(cat long/p29/cpu.exit)\" = 0 && cd results/p29/report && echo '$hash  protocol.json' | sha256sum -c - >&2 && test -s stress_summary.csv && test -s verdict.json && tar -cf - *.csv *.json" \
    > "$scratch/tables.tar"
python3 - "$scratch/tables.tar" <<'PY'
import re, sys, tarfile
from pathlib import Path
from experiments.p29_eval import OUT
with tarfile.open(sys.argv[1]) as archive:
    files = archive.getmembers()
    assert all(f.isfile() and re.fullmatch(r"[a-z_]+\.(csv|json)", f.name) for f in files)
    assert len(files)==len({f.name for f in files})
    for member in files:
        content=archive.extractfile(member).read()
        if (OUT/member.name).exists() and member.name in ("protocol.json","training.csv","steps.csv","cases.csv","mix.csv","stress_cases.csv","snapshots.csv"):
            assert (OUT/member.name).read_bytes()==content,member.name
    for member in files:
        (OUT/member.name).write_bytes(archive.extractfile(member).read())
PY
python3 -m experiments.p29_breakdown
python3 -m experiments.p29_chart
(cd results/p29/report && shasum -a 256 *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p29_verify
python3 -m experiments.p29_primary
