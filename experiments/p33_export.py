"""Reduce intrusive trace and CUDA-event probes to anonymous timing tables."""

import json
from collections import defaultdict

from experiments.p32_plan import GPUS
from experiments.p34_control import ROOT
from experiments.r2_stats import save


def lines(path):
    with path.open() as f:
        return [json.loads(s) for s in f]


def export(trace, dest):
    raw = lines(trace / "steps.jsonl")
    assert len(raw) == 4
    calls = []
    layers = []
    decode = []
    events = defaultdict(list)
    for rank, gpu in enumerate(GPUS.split(",")):
        stats = lines(trace / f"sync_{rank}.jsonl")
        times = lines(trace / f"decode_{gpu}.jsonl")
        updates = lines(trace / f"load_{gpu}.jsonl")
        assert [x["step"] for x in updates] == list(range(5))
        for r, u, d, p in zip(raw, stats, times, updates[1:], strict=True):
            k = r["step"]
            assert k == u["step"] == d["step"] == p["step"]
            assert (
                r["weights"] == u["weight"] and u["equal"] and u["elements"] == 2523136
            )
            assert len(r["routes"]) == u["groups"] and u["local"] == sum(
                j == rank for _, j in r["routes"]
            )
            assert len(u["measures"]) == 8
            for trial, mode, ms in u["measures"]:
                calls.append(
                    {"rank": rank, "step": k, "trial": trial, "mode": mode, "ms": ms}
                )
            stages = d["events"]
            events[k].append(
                dict(
                    rank=rank,
                    step=k,
                    groups=u["groups"],
                    local=u["local"],
                    height=u["max_owner_groups"],
                    elements=u["elements"],
                    equal=int(u["equal"]),
                    update_ms=u["update_ms"],
                    load_ms=p["publish_ms"],
                    blocks=d["blocks"],
                    min_free=d["min_free"],
                    tokens=sum(x[1] for x in d["calls"].values()),
                    engine_ms=sum(x[2] for x in d["calls"].values()),
                    **{
                        f"{key}_ms": stages[key][1]
                        for key in ("prefill", "decoder", "head", "sampler")
                    },
                )
            )
            for size, (n, active, total) in d["calls"].items():
                decode.append(
                    {
                        "step": k,
                        "rank": rank,
                        "graph": int(size),
                        "calls": n,
                        "returned": active,
                        "ms": total,
                    }
                )
    for k, items in events.items():
        assert {r["height"] for r in items} == {max(r["local"] for r in items)}
        assert sum(r["local"] for r in items) == items[0]["groups"]
        layers.extend(items)
    save(dest / "collective.csv", calls)
    save(dest / "stages.csv", layers)
    save(dest / "graphs.csv", decode)


def micro(folder, dest):
    vocab = []
    for rank in range(6):
        for row in json.loads((folder / f"vocab_{rank}.json").read_text()):
            us = row.pop("us")
            vocab.append({**row, **{f"us{i}": v for i, v in enumerate(us)}})
    save(dest / "vocabulary.csv", vocab)


def gradients(folders, dest):
    data = []
    for folder in folders:
        for rank in range(6):
            for row in lines(ROOT / folder / f"{rank}.jsonl"):
                assert row["rank"] == rank
                data.append(dict(source=folder, **row))
    save(dest / "gradients.csv", data)


def adapters(dest):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    last = load_file("long/adapter/adapter_model.safetensors")
    table = []
    for step in range(1, 25):
        cur = load_file(ROOT / f"base_a/v{step}/adapter_model.safetensors")
        assert set(last) == set(cur) and len(cur) == 112
        assert all(t.dtype == torch.float32 for t in cur.values())
        diff = [
            int((v.view(torch.int32) != last[n].view(torch.int32)).sum())
            for n, v in cur.items()
        ]
        table.append(
            {
                "step": step,
                "elements": sum(v.numel() for v in cur.values()),
                "changed": sum(diff),
                "tensors": len(cur),
                "changed_tensors": sum(x > 0 for x in diff),
            }
        )
        last = cur
    save(dest / "deltas.csv", table)


if __name__ == "__main__":
    import sys

    dest = ROOT / "report"
    dest.mkdir(exist_ok=True)
    export(ROOT / sys.argv[1], dest)
    micro(ROOT / "vocab", dest)
    save(
        dest / "gate.csv",
        [
            r
            for i in range(6)
            for r in json.loads((ROOT / f"gate/gate_{i}.json").read_text())
        ],
    )
    gradients(sys.argv[2:], dest)
    adapters(dest)
