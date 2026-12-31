"""Use the completed rollout lengths to size frozen, token-local work.

The full attention mask, positions, LoRA matmuls and loss reductions stay on
the original 4 x 2816 grid. No target or GRPO group is truncated.
"""

from contextlib import contextmanager
from dataclasses import dataclass

from experiments.p27_task import CAP, WIDTH

PAD = 151643
# Only use widths that passed the small GPU probe. Smaller matmul shapes
# (including a 1024-token span) changed the BF16 reduction in a frozen MLP.
TESTED = (1216, 1280, 1408, 1728, 1792, 1856, 1984, 2112, 2176, 2496, WIDTH + CAP)


@dataclass(frozen=True)
class Window:
    left: int
    right: int
    longest: int

    @property
    def length(self):
        return self.right - self.left


def window(group):
    rows, scores = group
    assert len(rows) == len(scores) == 4
    prompt = rows[0][:WIDTH]
    left = next(i for i, v in enumerate(prompt) if v != PAD)
    assert all(row[:WIDTH] == prompt for row in rows)
    assert PAD not in prompt[left:]
    lengths = [len(row) - WIDTH for row in rows]
    assert 0 < min(lengths) <= max(lengths) <= CAP
    need = WIDTH + max(lengths) - left
    span = next(length for length in TESTED if length >= need)
    start = min(left, WIDTH + CAP - span)
    return Window(start, start + span, max(lengths))


@contextmanager
def narrowed(model, w, kind):
    """Patch only this Ray learner, through checkpoint recomputation as well."""
    assert kind in ("mlp", "head", "compact", "aligned", "both_aligned")
    import torch.nn.functional as F

    base = model.get_base_model()
    patches = []

    def bind(module, wrapper):
        patches.append((module, module.__dict__.get("forward")))
        module.forward = wrapper(module.forward)

    def trim(original):
        def forward(x):
            assert x.shape[:2] == (4, WIDTH + CAP)
            y = original(x[:, w.left : w.right].contiguous())
            return F.pad(y, (0, 0, w.left, WIDTH + CAP - w.right))

        return forward

    def output(original):
        keep = WIDTH if kind in ("aligned", "both_aligned") else CAP + 1

        def forward(x):
            return original(x[:, -keep:].contiguous())

        return forward

    try:
        if kind in ("compact", "mlp", "both_aligned") and w.length < WIDTH + CAP:
            for layer in base.model.layers:
                bind(layer.mlp, trim)
        if kind != "mlp":
            bind(base.lm_head, output)
        yield
    finally:
        for module, previous in patches:
            if previous is None:
                del module.forward
            else:
                module.forward = previous


def compute(rep, group, kind):
    from experiments.p27_loss import backward

    if kind == "dense":
        return backward(rep, group)
    with narrowed(rep.model, window(group), kind):
        return backward(rep, group)
