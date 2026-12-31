"""Evaluate frozen adapters against the next tool in successful public 7B traces."""

import argparse
import hashlib
import itertools
import json
import math
import tarfile
from collections import Counter
from pathlib import Path


def extract(archive):
    if (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        != "430a7b637763ffcc795873f0ac9ad68f8e37fa6bf1375a065fde0a2c0616905f"
    ):
        raise ValueError("unexpected artifact version")
    with tarfile.open(archive) as f:
        rows = [
            r
            for r in map(
                json.loads,
                f.extractfile("outputs/nail_down_0705/line1_prmlata_eval.jsonl"),
            )
            if r["reward"] == 1
        ]
    rows.sort(key=lambda r: (int(r["task_id"]), r["trial"]))
    # Retain only history fields visible to the router.
    return [
        {
            "task_id": r["task_id"],
            "messages": [
                {k: m.get(k) for k in ("role", "content", "tool_calls")}
                for m in r["messages"]
            ],
        }
        for r in rows
    ]


def nearest(train, test):
    """Token unigram + bigram TF-IDF, cosine nearest neighbour. Train-only IDF."""

    def counts(row):
        x = row["x"]
        return Counter(x) + Counter(itertools.pairwise(x))

    df = Counter()
    for e in train:
        df.update(counts(e).keys())

    def vector(row):
        v = {
            k: (1 + math.log(n)) * math.log((1 + len(train)) / (1 + df[k]))
            for k, n in counts(row).items()
            if k in df
        }
        norm = math.sqrt(sum(w * w for w in v.values())) or 1.0
        return {k: w / norm for k, w in v.items() if w}

    bank = [vector(e) for e in train]
    out = []
    for e in test:
        query = vector(e)
        scores = [sum(w * ref.get(k, 0.0) for k, w in query.items()) for ref in bank]
        out.append(train[scores.index(max(scores))]["y"])
    return out


def evaluate(args):
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from experiments.router import LETTERS, build

    tok = AutoTokenizer.from_pretrained(args.model)
    compact = args.mode == "compact"
    train, val = build(args.data, tok, compact)
    test, other = build(args.test, tok, compact)
    assert not other and len(test) == 409
    assert not {r["task"] for r in train + val} & {r["task"] for r in test}
    ids = torch.tensor(
        [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS], device="cuda"
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    head = base.get_output_embeddings().weight[ids].detach()

    @torch.no_grad()
    def infer(m, rows):
        m.eval()
        out = []
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            n = max(len(e["x"]) for e in batch)
            x = torch.tensor(
                [e["x"] + [tok.pad_token_id] * (n - len(e["x"])) for e in batch],
                device="cuda",
            )
            last = torch.tensor([len(e["x"]) - 1 for e in batch], device="cuda")
            h = m.model(input_ids=x, use_cache=False).last_hidden_state
            out.extend(
                F.linear(h[torch.arange(len(batch), device="cuda"), last], head)
                .argmax(1)
                .tolist()
            )
        return out

    def scores(data):
        return [{"key": e["key"], "task": e["task"], "label": e["y"]} for e in data]

    result = {"internal": scores(val), "transfer": scores(test)}

    def record(name, v, t):
        for split, pred in zip(result.values(), [v, t], strict=True):
            for row, y in zip(split, pred, strict=True):
                row[name] = y
        print(
            name,
            sum(y == r["y"] for y, r in zip(v, val, strict=True)),
            sum(y == r["y"] for y, r in zip(t, test, strict=True)),
            flush=True,
        )

    record("nearest", nearest(train, val), nearest(train, test))
    record("base", infer(base, val), infer(base, test))
    for arm in ["sft", "gated"]:
        for seed in [137, 241, 353]:
            name = f"{arm}-{seed}"
            path = args.root / args.mode / name
            model = PeftModel.from_pretrained(base, path / "adapter")
            predicted = infer(model.get_base_model(), val)
            stored = json.loads((path / "router.jsonl").read_text().splitlines()[-1])[
                "predictions"
            ]
            if predicted != [e["prediction"] for e in stored]:
                raise ValueError("adapter reload check failed")
            record(name, predicted, infer(model.get_base_model(), test))
            base = model.unload()
    (args.root / f"transfer-{args.mode}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--mode", choices=["router", "compact"])
    p.add_argument("--data", type=Path)
    p.add_argument("--model")
    p.add_argument("--root", type=Path, default=Path("results"))
    args = p.parse_args()
    if args.archive:
        args.test.write_text(
            "".join(json.dumps(x) + "\n" for x in extract(args.archive))
        )
    else:
        evaluate(args)
