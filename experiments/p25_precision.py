"""Align response-sharded model computation with the reference 4 x 2816 path."""

from contextlib import contextmanager
from functools import partial

import torch


class KeysValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(w)
        # Bias and the shape-dependent K partition affect BF16 rounding.
        # Preserve the reference dispatch without replicating other layers.
        full = x.repeat(4 // x.size(0), 1, 1)
        with reduced(True):
            return torch.nn.functional.linear(full, w, b)[: x.size(0)].contiguous()

    @staticmethod
    def backward(ctx, dy):
        (w,) = ctx.saved_tensors
        return dy @ w, None, None


class FrozenHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        return torch.nn.functional.linear(x, w)

    @staticmethod
    def backward(ctx, dy):
        (w,) = ctx.saved_tensors
        batch, length, vocab = dy.shape
        with reduced(True):
            full = dy.new_zeros((4, length, vocab))
            full[:batch].copy_(dy)
            out = torch.mm(full.view(-1, vocab), w).view(4, length, -1)
        return out[:batch].contiguous(), None


@contextmanager
def reduced(value):
    backend = torch.backends.cuda.matmul
    previous = backend.allow_bf16_reduced_precision_reduction
    backend.allow_bf16_reduced_precision_reduction = value
    try:
        yield
    finally:
        backend.allow_bf16_reduced_precision_reduction = previous


def kv_forward(layer, x):
    return KeysValues.apply(x, layer.weight, layer.bias)


def head_forward(layer, x):
    return FrozenHead.apply(x, layer.weight)


@contextmanager
def match_shape(rep):
    base = rep.model.get_base_model()
    bindings = [(base.lm_head, head_forward)]
    for layer in base.model.layers:
        attn = layer.self_attn
        bindings.extend(
            [(attn.k_proj, kv_forward), (attn.v_proj.base_layer, kv_forward)]
        )
    saved = []
    with reduced(False):
        try:
            for module, fn in bindings:
                assert (
                    not module.weight.requires_grad
                    and module.weight.dtype == torch.bfloat16
                )
                saved.append((module, module.__dict__.get("forward")))
                module.forward = partial(fn, module)
            yield
        finally:
            for module, forward in saved:
                if forward is None:
                    del module.forward
                else:
                    module.forward = forward
