"""Use the new layout on the 27 cached gate/up projections, never on down."""

from collections import Counter
from copy import copy

from experiments.p24_ops import SHAPES, ReadCache
from experiments.p25_ops import aligned, pack, project

# Single row uses pairwise shuffles. Batches 2..8 and 12..16 use MMA.
MODES = {1: 2, 2: 3, 4: 3, 8: 3, 12: 5, 16: 5}


class Tiles:
    def __init__(self):
        self.layers = 0
        self.escapes = 0
        self.nbytes = 0
        self.captured = Counter()

    def attach(self, state, layer):
        import torch

        w = layer.weight
        if not (
            w.shape == SHAPES["gate"] and layer.bias is None and not w.requires_grad
        ):
            raise ValueError("Expected the frozen gate/up projection")
        p, n = pack(w)
        state.saved.append(p)
        state.escapes += n
        self.layers += 1
        self.nbytes += p.nbytes
        self.escapes += n
        method = copy(layer.quant_method)
        original = method.apply

        def apply(module, x, bias=None):
            m = x.shape[0]
            if (
                module is layer
                and module.weight is w
                and bias is None
                and m in MODES
                and x.ndim == 2
                and x.shape[1] == 3584
                and x.dtype == w.dtype
                and x.device == w.device
                and aligned(x)
                and torch.cuda.is_current_stream_capturing()
            ):
                self.captured[m] += 1
                state.calls += 1
                return project(x, w, p, MODES[m])
            return original(module, x, bias)

        method.apply = apply
        layer.quant_method = method

    def summary(self):
        counts = dict(self.captured)
        if (
            self.layers != 27
            or not {1, 2, 4, 8, 16} <= set(counts)
            or min(counts.values()) < 27
        ):
            raise RuntimeError(f"Missing decoder graphs: {counts}")
        return {
            "layers": self.layers,
            "bytes": self.nbytes,
            "escapes": self.escapes,
            "captures": counts,
            "modes": MODES,
        }


def activate():
    tiles = Tiles()
    original = ReadCache.attach

    def attach(state, layer, kind):
        if kind == "gate":
            return tiles.attach(state, layer)
        return original(state, layer, kind)

    ReadCache.attach = attach
    return tiles
