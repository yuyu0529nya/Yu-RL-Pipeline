#!/usr/bin/env bash
set -euo pipefail
python3 -m experiments.p25_select
for job in tail both both_b base_b; do
    if [[ ! -e long/p25/$job.exit ]]; then
        bash experiments/p25_job.sh "$job" "${job%_b}"
    fi
    test "$(cat long/p25/$job.exit)" = 0
    python3 - "$job" <<'PY'
import sys,json
from experiments.p25_plan import ROOT
from experiments.p23_plan import sha
name=sys.argv[1]
base=ROOT/"base"
trial=ROOT/name
a,b=[[json.loads(line) for line in (p/"steps.jsonl").read_text().splitlines()] for p in (base,trial)]
assert len(a)==len(b)==24
for i,(u,v) in enumerate(zip(a,b,strict=True),1):
    for k in ("grad","weights","canceled"):
        assert u[k]==v[k],(name,i,k)
    assert [r[:3] for r in u["samples"]]==[r[:3] for r in v["samples"]],(name,i,"samples")
    f=f"v{i}/adapter_model.safetensors"
    assert sha(base/f)==sha(trial/f)
assert sha(base/"valid.json")==sha(trial/"valid.json")
print("PASS",name,len(b),sum(r["seconds"] for r in b),sum(bool(r.get("splits")) for r in b),flush=True)
PY
done
