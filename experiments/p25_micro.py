"""Matched BF16 projection microbenchmarks on real MLP matrices."""

import json
import os
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

from experiments import p24_native
from experiments.p24_micro import load, time_graphs
from experiments.p24_ops import SHAPES
from experiments.p25_ops import pack, project
from experiments.p25_plan import ROOT

BATCHES = (1, 2, 4, 8, 12, 16)


def trace(x, w):
    import torch

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as p:
        torch.nn.functional.linear(x, w)
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        p.export_chrome_trace(f.name)
        return [
            {"name": e["name"], "block": e["args"]["block"], "grid": e["args"]["grid"]}
            for e in json.loads(Path(f.name).read_text())["traceEvents"]
            if e.get("cat") == "kernel"
        ]


def worker(folder, kind, widths, modes):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(271000)
    layers = [3, 7, 10, 14]
    ws = [load(kind, l)[0] for l in layers]
    cache = [pack(w) for w in ws]
    old = [p24_native.pack(w)[0] for w in ws] if 1 in widths else []
    n, k = SHAPES[kind]
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    for m in widths:
        data = []
        xs = [torch.randn((m, k), device="cuda", dtype=torch.bfloat16) for w in ws]

        def run(x, i, v, m=m):
            if v == "control":
                if m == 1:
                    return p24_native.gemv(x, ws[i], old[i], 3)
                return torch.nn.functional.linear(x, ws[i])
            return project(x, ws[i], cache[i][0], v)

        def call(v, xs=xs, run=run):
            for i, x in enumerate(xs):
                run(x, i, v)

        call("control")
        kernels = trace(xs[0], ws[0])
        cases = ["control", *modes]
        stats = {v: [0, 0, 0.0] for v in cases}
        for _ in range(6):
            for i in range(len(ws)):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                ref = run(x, i, "control")
                for v in modes:
                    got = run(x, i, v)
                    stats[v][0] += int(
                        (ref.view(torch.int16) != got.view(torch.int16)).sum().item()
                    )
                    stats[v][1] += ref.numel()
                    stats[v][2] = max(
                        stats[v][2], (ref.float() - got.float()).abs().max().item()
                    )
        times = time_graphs({v: lambda v=v: call(v) for v in cases}, 3, 16)
        for v in cases:
            us = [t / len(ws) for t in times[v]]
            data.append(
                {
                    "device": gpu,
                    "kind": kind,
                    "n": n,
                    "k": k,
                    "m": m,
                    "mode": v,
                    "diff": stats[v][0],
                    "checked": stats[v][1],
                    "amax": stats[v][2],
                    "median_us": st.median(us),
                    "us": us,
                }
            )
        print(
            kind,
            m,
            "diff",
            stats[modes[0]][0],
            [(d["mode"], round(d["median_us"], 2)) for d in data],
            flush=True,
        )
        (folder / f"{kind}_{m}.json").write_text(
            json.dumps({"samples": data, "native": kernels}, indent=2)
        )


def launch(folder, modes):
    folder.mkdir(parents=True, exist_ok=False)
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(ids) == 6
    procs = []
    for i, gpu in enumerate(ids):
        kinds = "gate" if i < 3 else "down"
        which = BATCHES[2 * (i % 3) : 2 * (i % 3 + 1)]
        args = [
            sys.executable,
            "-u",
            "-m",
            "experiments.p25_micro",
            "worker",
            str(folder),
            kinds,
            *map(str, which),
            *modes,
        ]
        procs.append(
            subprocess.Popen(args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
        )
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(codes)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(
            Path(sys.argv[2]), sys.argv[3], list(map(int, sys.argv[4:6])), sys.argv[6:]
        )
    else:
        launch(ROOT / sys.argv[1], sys.argv[2:])
