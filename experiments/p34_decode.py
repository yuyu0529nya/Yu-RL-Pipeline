"""Specialize vLLM V0's logits path and avoid returning unused partial strings."""

from collections import Counter
from copy import copy

from experiments.p25_ops import aligned
from experiments.p34_vocab import Vocabulary

# The single-request GEMV differed on every tested GPU. Keep vLLM there.
MODES = {m: 3 if m <= 8 else 2 for m in range(2, 17)}


class Decode:
    def __init__(self, features):
        self.gate = "gate" in features
        self.vocab = "vocab" in features
        self.final = "final" in features
        self.calls = Counter()
        self.fallback = 0
        self.requests = 0
        self.gate_captures = 0

    def install(self, engine):
        from vllm.sampling_params import RequestOutputKind

        runner = engine.model_executor.driver_worker.model_runner
        if self.final:
            request = engine.add_request

            def add(key, prompt, params, **kwargs):
                assert params.n == 1 and not params.detokenize
                params.output_kind = RequestOutputKind.FINAL_ONLY
                self.requests += 1
                return request(key, prompt, params, **kwargs)

            engine.add_request = add
        if not self.vocab:
            return
        layer = runner.get_model().lm_head
        w = layer.weight
        self.op = Vocabulary(w)
        method = copy(layer.quant_method)
        old = method.apply

        def apply(module, x, bias=None):
            m = len(x)
            if (
                module is layer
                and module.weight is w
                and m in MODES
                and bias is None
                and x.ndim == 2
                and aligned(x)
                and x.dtype == w.dtype
            ):
                self.calls[m] += 1
                return self.op(x, MODES[m])
            self.fallback += 1
            return old(module, x, bias)

        method.apply = apply
        layer.quant_method = method

    def summary(self, engine):
        assert self.gate_captures >= 27 if self.gate else self.gate_captures == 0
        assert bool(self.calls) == self.vocab
        assert bool(self.requests) == self.final
        return {
            "gate16": self.gate_captures,
            "requests": self.requests,
            "calls": dict(self.calls),
            "fallback": self.fallback,
            "blocks": engine.cache_config.num_gpu_blocks,
            "bytes": self.op.p.nbytes if self.vocab else 0,
            "escapes": self.op.escapes if self.vocab else 0,
        }


def configure(features):
    from experiments import p24_ops

    flags = set(features.split("+"))
    assert flags <= {"vocab", "final", "gate"}
    selected = Decode(flags)
    if "gate" in flags:
        from experiments import p25_install
        from experiments.p34_gate import transpose

        normal = p25_install.project

        def project(x, w, p, mode):
            if x.shape[0] == 16:
                selected.gate_captures += 1
                return transpose(x, w, p, 3)
            return normal(x, w, p, mode)

        p25_install.project = project
    if "vocab" in flags:
        # Exchange eight 97 MiB single-request down caches for one 780 MiB
        # vocabulary cache. The number of KV blocks and memory budget stay fixed.
        old = p24_ops.layout

        def layout(name):
            assert name == "wide"
            targets = old(name)
            assert len(targets) == 39 and all(k == "down" for _, k in targets[-8:])
            return targets[:-8]

        p24_ops.layout = layout
    return selected
