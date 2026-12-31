"""Specialize frozen BF16 MLP weights only after vLLM has allocated its KV cache."""

from experiments.p24_native import gemv, pack

SHAPES = {"gate": (37888, 3584), "down": (3584, 18944)}


def layout(spec):
    # Keep a 5.5 GiB free-memory guard during actual training.
    if spec == "wide":
        return [(i, "gate") for i in range(1, 28)] + [(i, "down") for i in range(3, 15)]
    specs = {"down": (28, 0), "gate": (0, 16), "both": (28, 2)}
    down, gate = specs[spec]
    return [(i, "down") for i in range(down)] + [
        (i, "gate") for i in range(3, 3 + gate)
    ]


def eligible(x, w, shape):
    return (
        x.shape == (1, shape[1])
        and x.dtype == w.dtype
        and x.is_contiguous()
        and x.device == w.device
        and x.data_ptr() % 16 == 0
    )


class ReadCache:
    def __init__(self, variant):
        self.variant = variant
        self.scope, self.kernel = variant.split("_")
        self.targets = layout(self.scope)
        self.saved = []
        self.escapes = 0
        self.calls = 0

    def attach(self, layer, kind):
        import torch

        w = layer.weight
        shape = SHAPES[kind]
        if (
            w.shape != shape
            or w.requires_grad
            or w.dtype != torch.bfloat16
            or layer.bias is not None
        ):
            raise ValueError("Expected unquantized frozen Qwen MLP")
        p, count = pack(w)
        self.saved.append(p)
        self.escapes += count
        # Quantization methods may be shared. Install on this instance only.
        from copy import copy

        method = copy(layer.quant_method)
        normal = method.apply

        def apply(mod, x, bias=None):
            if (
                mod is layer
                and mod.weight is w
                and bias is None
                and eligible(x, w, shape)
            ):
                self.calls += 1
                return gemv(x, w, p, self.kernel)
            return normal(mod, x, bias)

        method.apply = apply
        layer.quant_method = method

    def prepare(self, runner):
        import torch

        model = runner.get_model()
        if self.saved or len(model.model.layers) != 28:
            raise RuntimeError("Expected one capture and 28 decoder layers")
        with torch.inference_mode():
            for i, kind in self.targets:
                mlp = model.model.layers[i].mlp
                self.attach(mlp.down_proj if kind == "down" else mlp.gate_up_proj, kind)

    def summary(self):
        assert len(self.saved) == len(self.targets) and self.calls >= len(self.saved)
        return {
            "variant": self.variant,
            "layers": len(self.saved),
            "escapes": self.escapes,
            "bytes": sum(p.nbytes for p in self.saved),
            "calls_including_capture": self.calls,
        }


def enable(variant):
    from vllm.worker.model_runner import GPUModelRunnerBase

    state = ReadCache(variant)
    original = GPUModelRunnerBase.capture_model

    def capture(runner, kv_caches):
        state.prepare(runner)
        return original(runner, kv_caches)

    GPUModelRunnerBase.capture_model = capture
    return state
