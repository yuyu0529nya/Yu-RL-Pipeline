#!/usr/bin/env bash
# Fetch only anonymized exports. SSH options and the host are supplied by the operator.
set -euo pipefail
test "$#" -ge 1
repo=$PWD
remote=${P210_REMOTE_ROOT:-/data/yu-rl-pipeline/six-1219}
[[ "$remote" =~ ^/[A-Za-z0-9_./-]+$ ]]
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
hash=$(python3 -c 'from experiments.p23_plan import sha; from experiments.p210_plan import OUT,protocol,read; p=OUT/"protocol.json"; assert read(p)==protocol(); print(sha(p))')
ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$@" \
  "cd $remote/results/p210/report && echo '$hash  protocol.json' | sha256sum -c - >&2 && test -s verdict.json && sha256sum -c checks.sha256 >/dev/null && tar -cf - *.csv *.json checks.sha256" >"$work/report.tar"
mkdir -p "$work/results/p210/report"
ln -s "$repo/results/p29" "$work/results/p29"
ln -s "$repo/experiments" "$work/experiments"
(
    cd "$work"
    export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    python3 - <<'PY'
from pathlib import Path
import tarfile,re
with tarfile.open("report.tar") as a:
    names=set()
    for f in a:
        assert f.isfile() and f.name not in names
        assert f.name=="checks.sha256" or re.fullmatch(r"[a-z_]+\.(?:csv|json)",f.name)
        names.add(f.name)
        (Path("results/p210/report")/f.name).write_bytes(a.extractfile(f).read())
PY
    python3 -m experiments.p210_verify
)
for f in "$work"/results/p210/report/*; do
    existing="results/p210/report/$(basename "$f")"
    if test -f "$existing"; then cmp "$f" "$existing"; fi
done
cp "$work"/results/p210/report/* results/p210/report/
