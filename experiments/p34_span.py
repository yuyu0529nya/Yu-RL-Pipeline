"""Keep activations compact across decoder layers. Preserve projection shapes
that affect BF16 rounding, the LoRA parameter-gradient order and the loss grid.
"""

from contextlib import contextmanager

from experiments.p27_task import CAP, WIDTH
from experiments.p32_compact import PAD, TESTED, Window, window

TOTAL = WIDTH + CAP


def span(group):
    previous = window(group)
    ids = group[0][0]
    begin = next(i for i, x in enumerate(ids[:WIDTH]) if x != PAD)
    end = WIDTH + previous.longest
    first = begin // 128 * 128
    length = next(n for n in TESTED if n % 128 == 0 and n >= end - first)
    start = min(first, TOTAL - length)
    assert start <= begin < end <= start + length and start % 128 == 0
    return Window(start, start + length, previous.longest)


@contextmanager
def compact(model, group, shared=False):
    import torch.nn.functional as F

    w = span(group)
    if w.length == TOTAL:
        yield
        return
    active = slice(w.left, w.right)
    layers = model.get_base_model().model.layers
    patches = []

    def bind(module, wrap):
        patches.append((module, module.__dict__.get("forward")))
        module.forward = wrap(module.forward)

    def full(x):
        return F.pad(x, (0, 0, w.left, TOTAL - w.right))

    # Let all three input-gradient branches accumulate into the same tensor,
    # in the original autograd order. Padding each branch independently changes
    # the BF16 sum even when their individual projections agree.
    buffer = []

    def attention(old):
        def forward(*args, **kw):
            assert not buffer
            buffer.append(full(kw["hidden_states"]))
            try:
                return old(*args, **kw)
            finally:
                buffer.clear()

        return forward

    def dense_projection(old):
        # Q and V have LoRA-B weight gradients reduced over 4 x 2816.
        # K and V have shape-dependent BF16 partitions. Restore the original
        # positions for these three calls, then retain only the active rows.
        def forward(x, *args, **kw):
            return old(buffer[0] if shared else full(x), *args, **kw)[
                :, active, :
            ].contiguous()

        return forward

    def selected(old, first, last):
        def forward(x, **kw):
            assert not kw["use_cache"] and kw["past_key_values"] is None
            if first:
                x = x[:, active, :].contiguous()
            assert tuple(x.shape[:2]) == (4, w.length)
            mask = kw["attention_mask"]
            assert mask.shape[-2:] == (TOTAL, TOTAL)
            kw.update(
                attention_mask=mask[:, :, active, active],
                position_ids=kw["position_ids"][:, active],
                cache_position=kw["cache_position"][active],
                position_embeddings=tuple(
                    t[:, active, :] for t in kw["position_embeddings"]
                ),
            )
            y = old(x, **kw)
            return full(y) if last else y

        return forward

    try:
        for i, layer in enumerate(layers):
            bind(layer, lambda f, i=i: selected(f, i == 0, i + 1 == len(layers)))
            a = layer.self_attn
            if shared:
                bind(a, attention)
            for proj in (a.q_proj, a.k_proj, a.v_proj):
                bind(proj, dense_projection)
        yield
    finally:
        for module, old in reversed(patches):
            if old is None:
                del module.forward
            else:
                module.forward = old
