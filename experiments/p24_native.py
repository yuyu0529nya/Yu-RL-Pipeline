"""CUDA interface for the optional BF16 read cache. No changes to the model files."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

P = ct.c_void_p
I = ct.c_int


@lru_cache(maxsize=1)
def lib():
    module = ct.CDLL(str(Path("long/p24/libbf16.so").resolve()))
    module.pack_bf.argtypes = [P, P, I, P, P]
    module.pack_bf.restype = I
    module.gemv_bf.argtypes = [P, P, P, P, I, I, I, P, P]
    module.gemv_bf.restype = I
    return module


def pack(w):
    import torch

    if not (
        w.is_cuda
        and w.is_contiguous()
        and w.dtype == torch.bfloat16
        and w.numel() % 256 == 0
        and w.data_ptr() % 16 == 0
        and 0 < w.numel() // 8 < 2**30
        and w.get_device() == torch.cuda.current_device()
    ):
        raise ValueError("Requires aligned contiguous CUDA BF16 vectors")
    n = w.numel() // 8
    packed = torch.empty(n * 3, dtype=torch.int32, device=w.device)
    stats = torch.zeros(2, dtype=torch.int32, device=w.device)
    err = lib().pack_bf(
        w.data_ptr(),
        packed.data_ptr(),
        n,
        stats.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"pack_bf error {err}")
    diff, escapes = stats.tolist()
    if diff:
        raise ArithmeticError(f"{diff} corrupt BF16 vectors")
    return packed, escapes


def gemv(x, w, p, variant):
    import torch

    n, k = w.shape
    if not (
        x.shape == (1, k)
        and x.dtype == w.dtype == torch.bfloat16
        and p.dtype == torch.int32
        and p.numel() == 3 * n * k // 8
        and x.is_cuda
        and x.device == p.device == w.device
        and x.get_device() == torch.cuda.current_device()
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, w, p))
    ):
        raise ValueError("Expected compatible BF16 row, matrix and read cache")
    y = x.new_empty((1, n))
    tmp = torch.empty_like(x) if int(variant) >= 6 else None
    err = lib().gemv_bf(
        x.data_ptr(),
        w.data_ptr(),
        p.data_ptr(),
        y.data_ptr(),
        n,
        k,
        int(variant),
        tmp.data_ptr() if tmp is not None else None,
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"gemv_bf error {err}")
    return y
