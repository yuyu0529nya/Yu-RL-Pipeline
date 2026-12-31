"""Skip padded work without changing response, LoRA or loss reduction shapes."""

from contextlib import contextmanager

from experiments.p27_task import CAP, WIDTH
from experiments.p32_compact import narrowed, window

TOTAL = WIDTH + CAP


@contextmanager
def extra(model, w, mode):
    import torch
    import torch.nn.functional as F

    parts = set(mode.split("+"))
    assert parts <= {"q", "o", "kv", "head", "sdpa", "mlp", "bwd", "sdq"}
    patches = []

    def bind(module, name, make):
        old = getattr(module, name)
        patches.append((module, name, vars(module).get(name)))
        setattr(module, name, make(old))

    def trim(old):
        def forward(x):
            assert x.shape[:2] == (4, TOTAL)
            y = old(x[:, w.left : w.right].contiguous())
            return F.pad(y, (0, 0, w.left, TOTAL - w.right))

        return forward

    def attn(old):
        # Exclude only whole tiles of inactive positions. Positions, causal
        # mask, scales and all key/value heads still come from Transformers.
        left = w.left // 128 * 128
        right = (w.right + 127) // 128 * 128
        kv = slice(left, right) if "sdpa" in parts else slice(None)

        def forward(q, k, v, attn_mask=None, **kw):
            assert q.size(-2) == TOTAL and k.size(-2) == TOTAL
            assert attn_mask is not None and attn_mask.shape[-2:] == (TOTAL, TOTAL)
            y = old(
                q[:, :, left:right, :],
                k[:, :, kv, :],
                v[:, :, kv, :],
                attn_mask=attn_mask[:, :, left:right, kv],
                **kw,
            )
            return F.pad(y, (0, 0, left, TOTAL - right))

        return forward

    class Tail(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            ctx.save_for_backward(weight)
            return F.linear(x[:, WIDTH - 1 :].contiguous(), weight)

        @staticmethod
        def backward(ctx, dy):
            (weight,) = ctx.saved_tensors
            if "bwd" in parts:
                dx = dy @ weight
                return F.pad(dx, (0, 0, WIDTH - 1, 0)), None
            # Full dX matmul has a shape-dependent K split. Keep it unless
            # the complete same-batch replay also passes on the smaller shape.
            dx = F.pad(dy, (0, 0, WIDTH - 1, 0)) @ weight
            return dx, None

    base = model.get_base_model()
    try:
        if "head" in parts:
            bind(
                base.lm_head,
                "forward",
                lambda _: lambda x: Tail.apply(x, base.lm_head.weight),
            )
        if w.length < TOTAL:
            for layer in base.model.layers:
                a = layer.self_attn
                if "q" in parts:
                    bind(a.q_proj.base_layer, "forward", trim)
                if "o" in parts:
                    bind(a.o_proj, "forward", trim)
                if "kv" in parts:
                    bind(a.k_proj, "forward", trim)
                    bind(a.v_proj.base_layer, "forward", trim)
            if "sdpa" in parts or "sdq" in parts:
                bind(F, "scaled_dot_product_attention", attn)
        yield
    finally:
        for module, name, prev in reversed(patches):
            if prev is None:
                delattr(module, name)
            else:
                setattr(module, name, prev)


def compute(rep, group, mode):
    from experiments.p27_loss import backward
    from experiments.p32_compact import compute as old

    if mode in {"dense", "mlp"}:
        return old(rep, group, mode)
    if mode in ("span", "span+head", "shared", "shared+head"):
        from experiments.p34_span import compact

        with (
            compact(rep.model, group, shared=mode.startswith("shared")),
            extra(rep.model, window(group), "head" if "head" in mode else "mlp"),
        ):
            return backward(rep, group)
    w = window(group)
    with narrowed(rep.model, w, "mlp"), extra(rep.model, w, mode):
        return backward(rep, group)
