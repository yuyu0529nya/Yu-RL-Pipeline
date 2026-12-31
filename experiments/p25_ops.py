"""Coalesced BF16 tiles for decode. Prefill and unsupported shapes use vLLM."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

from experiments.p24_ops import SHAPES

P = ct.c_void_p
I = ct.c_int


@lru_cache(maxsize=1)
def lib():
    dll = ct.CDLL(str(Path("long/p25/libmma.so").resolve()))
    dll.p25_pack.argtypes = [P, P, P, I, I, P]
    dll.p25_mm.argtypes = [P, P, P, P, I, I, I, I, P]
    dll.p25_pack.restype = dll.p25_mm.restype = I
    return dll


def aligned(x):
    return x.is_contiguous() and x.data_ptr() % 16 == 0


def pack(w):
    import torch

    if not (
        w.is_cuda
        and w.get_device() == torch.cuda.current_device()
        and aligned(w)
        and w.dtype == torch.bfloat16
        and tuple(w.shape) in SHAPES.values()
    ):
        raise ValueError("Expected frozen Qwen BF16 weights")
    n, k = w.shape
    cache = torch.empty(3 * n * k // 8, device=w.device, dtype=torch.int32)
    stats = torch.zeros(2, dtype=torch.int32, device=w.device)
    rc = lib().p25_pack(
        w.data_ptr(),
        cache.data_ptr(),
        stats.data_ptr(),
        n,
        k,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"p25_pack {rc}")
    errors, escapes = stats.tolist()
    if errors:
        raise ArithmeticError(f"{errors} incorrect packed vectors")
    return cache, escapes


def project(x, w, p, mode):
    import torch

    m, k = x.shape
    n = w.size(0)
    if not (
        1 <= m <= 16
        and w.shape == (n, k)
        and (n, k) in SHAPES.values()
        and x.dtype == w.dtype == torch.bfloat16
        and p.numel() == 3 * n * k // 8
        and p.dtype == torch.int32
        and x.is_cuda
        and x.device == w.device == p.device
        and x.get_device() == torch.cuda.current_device()
        and all(aligned(t) for t in (x, w, p))
    ):
        raise ValueError("Unexpected BF16 decode input")
    y = x.new_empty((m, n))
    rc = lib().p25_mm(
        x.data_ptr(),
        w.data_ptr(),
        p.data_ptr(),
        y.data_ptr(),
        m,
        n,
        k,
        int(mode),
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"p25_mm {rc}")
    return y
