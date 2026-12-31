"""Numerically identify BF16 dot-product sum order using cancellation probes."""

import json
import os
import tempfile
from pathlib import Path

from experiments.p24_plan import OUT


def groups(torch, x, w, anchor=0):
    # +2^40 and -2^40 erase an isolated +1 until the two branches meet.
    # Sweep the +1 column. Non-survivors form the smallest common subtree.
    n, k = w.shape
    idx = torch.arange(n, device="cuda")
    result = {}
    pivots = set(range(1, 18)) | {2**i for i in range(1, k.bit_length())}
    pivots.update(range(256, k, 256))
    pivots.update(range(1024, k, 1024))
    for b in sorted(i for i in pivots if i < k and i != anchor):
        chunk = []
        for start in range(0, k, n):
            w.zero_()
            w[idx, (idx + start) % k] = 1
            w[:, anchor] = 2**40
            w[:, b] = -(2**40)
            chunk.append(torch.nn.functional.linear(x, w)[0])
        arr = torch.cat(chunk)[:k]
        assert ((arr == 0) | (arr == 1)).all()
        lost = (arr == 0).nonzero().flatten().tolist()
        result[b] = {"count": len(lost), "first": lost[:16], "last": lost[-3:]}
    return result


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[
        0
    ]
    import torch

    results = {}
    for n, k in [
        (37888, 3584),
        (3584, 18944),
        (3584, 3584),
        (4608, 3584),
        (152064, 3584),
    ]:
        x = torch.ones((1, k), dtype=torch.bfloat16, device="cuda")
        w = torch.ones((n, k), dtype=x.dtype, device="cuda")
        for _ in range(5):
            torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as p:
            torch.nn.functional.linear(x, w)
        with tempfile.NamedTemporaryFile(suffix=".json") as file:
            p.export_chrome_trace(file.name)
            ks = [
                e
                for e in json.loads(Path(file.name).read_text())["traceEvents"]
                if e.get("cat") == "kernel"
            ]
        item = [
            {"name": e["name"], "grid": e["args"]["grid"], "block": e["args"]["block"]}
            for e in ks
        ]
        print(
            n,
            k,
            [(i["name"][133:220], i["grid"], i["block"]) for i in item],
            flush=True,
        )
        probe = groups(torch, x, w) if n in (37888, 3584) else {}
        key = f"{n}x{k}"
        results[key] = {"ops": item, "tree": probe}
        seen = set()
        for col, d in probe.items():
            if d["count"] not in seen:
                print(col, d, flush=True)
                seen.add(d["count"])
        del w, x
    (OUT / "reduction.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
