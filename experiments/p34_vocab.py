"""Exact BF16 vocabulary projections and a real-weight L40S timing probe."""

import ctypes as ct
import json
from pathlib import Path

from experiments.p25_ops import aligned

SHAPE = (152064, 3584)


class Vocabulary:
    def __init__(self, w):
        import torch

        if not (
            w.is_cuda
            and aligned(w)
            and w.get_device() == torch.cuda.current_device()
            and tuple(w.shape) == SHAPE
            and w.dtype == torch.bfloat16
            and not w.requires_grad
        ):
            raise ValueError("Expected the frozen BF16 Qwen vocabulary")
        self.w = w
        self.version = w._version if not w.is_inference() else None
        self.p = torch.empty(w.numel() * 3 // 8, device=w.device, dtype=torch.int32)
        self.lib = ct.CDLL(str(Path("long/p34/libvocab.so").resolve()))
        ptr = ct.c_void_p
        self.lib.vocab_pack.argtypes = [ptr] * 4
        self.lib.vocab_matmul.argtypes = [ptr] * 4 + [ct.c_int, ct.c_int, ptr]
        stats = self.p.new_zeros(2)
        rc = self.lib.vocab_pack(
            w.data_ptr(),
            self.p.data_ptr(),
            stats.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"vocab_pack {rc}")
        mismatch, self.escapes = stats.tolist()
        if mismatch:
            raise RuntimeError(f"{mismatch} changed BF16 vectors")

    def __call__(self, x, mode):
        import torch

        m, k = x.shape
        if not (
            1 <= m <= 16
            and k == SHAPE[1]
            and x.dtype == self.w.dtype
            and x.device == self.w.device
            and x.get_device() == torch.cuda.current_device()
            and aligned(x)
            and (self.version is None or self.version == self.w._version)
        ):
            raise ValueError("Invalid vocabulary input or modified weights")
        y = x.new_empty(m, SHAPE[0])
        rc = self.lib.vocab_matmul(
            x.data_ptr(),
            self.w.data_ptr(),
            self.p.data_ptr(),
            y.data_ptr(),
            m,
            mode,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"vocab_matmul {rc}")
        return y


def probe(root, rank):
    import torch

    from experiments.p24_micro import load, time_graphs

    torch.manual_seed(32034 + rank)
    w, _ = load("head", 0)
    op = Vocabulary(w)
    rows = []
    for m in range(1, 17):
        x = torch.randn((m, 3584), device="cuda", dtype=torch.bfloat16)
        ops = {0: lambda x=x: torch.nn.functional.linear(x, w)}
        ops.update({i: lambda i=i, x=x: op(x, i) for i in range(1, 6)})
        ref = ops[0]()
        diffs = {
            i: int((ref.view(torch.int16) != f().view(torch.int16)).sum())
            for i, f in ops.items()
        }
        times = time_graphs(ops, 3, 8)
        for i in ops:
            rows.append(
                {
                    "rank": rank,
                    "m": m,
                    "impl": i,
                    "mismatch": diffs[i],
                    "elements": ref.numel(),
                    "escapes": op.escapes,
                    "us": times[i],
                }
            )
    (root / f"vocab_{rank}.json").write_text(json.dumps(rows))
