"""Probe an alternative MMA orientation for the dominant batch-16 graph."""

import ctypes as ct
import json
from functools import lru_cache
from pathlib import Path

from experiments.p25_ops import aligned, pack, project


@lru_cache(maxsize=1)
def gate16():
    f = ct.CDLL(str(Path("long/p34/libgate.so").resolve())).gate16
    f.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
    return f


def transpose(x, w, p, mode):
    import torch

    if not (
        x.shape == (16, 3584)
        and w.shape == (37888, 3584)
        and p.numel() == w.numel() * 3 // 8
        and x.dtype == w.dtype == torch.bfloat16
        and p.dtype == torch.int32
        and x.is_cuda
        and x.device == w.device == p.device
        and x.get_device() == torch.cuda.current_device()
        and all(aligned(t) for t in (x, w, p))
    ):
        raise ValueError("Unsupported gate layout")
    y = x.new_empty((16, 37888))
    rc = gate16()(
        x.data_ptr(),
        w.data_ptr(),
        p.data_ptr(),
        y.data_ptr(),
        mode,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"gate16 {rc}")
    return y


def probe(root, rank):
    import torch

    from experiments.p24_micro import load, time_graphs

    torch.manual_seed(34000 + rank)
    rows = []
    for layer in range(1 + rank, 28, 6):
        w, _ = load("gate", layer)
        cache, escapes = pack(w)
        x = torch.randn((16, 3584), device=w.device, dtype=w.dtype)
        ops = {0: lambda x=x, w=w, p=cache: project(x, w, p, 5)}
        ops.update(
            {
                i: lambda i=i, x=x, w=w, p=cache: transpose(x, w, p, i)
                for i in range(1, 6)
            }
        )
        ref = ops[0]()
        diffs = {
            i: int((ref.view(torch.int16) != f().view(torch.int16)).sum())
            for i, f in ops.items()
        }
        times = time_graphs(ops, 8, 12)
        for i in ops:
            rows.append(
                dict(
                    rank=rank,
                    layer=layer,
                    impl=i,
                    mismatch=diffs[i],
                    elements=ref.numel(),
                    escapes=escapes,
                    **{f"us{j}": v for j, v in enumerate(times[i])},
                )
            )
    (root / f"gate_{rank}.json").write_text(json.dumps(rows))
