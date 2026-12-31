"""Cache non-pickled token IDs once. Inputs are public teacher trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from tau2_rl_pipeline.trajectories import read_data

parser = argparse.ArgumentParser()
parser.add_argument("data")
parser.add_argument("model")
parser.add_argument("output")
args = parser.parse_args()
tok = AutoTokenizer.from_pretrained(args.model)
rows = read_data(args.data, tok)
sha = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
if sha != "47ac93ec21f326e5d0124e9496ea15a7d5816c0157e76618bd5f742cb8e992d0":
    raise ValueError("expected the pinned ds_114 data")
print(
    sha,
    len(rows),
    sorted(len(r["ids"]) for r in rows),
    sum(len(r["pos"]) for r in rows),
)
Path(args.output).write_text(json.dumps({"data_sha": sha, "rows": rows}))
