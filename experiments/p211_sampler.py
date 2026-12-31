"""Four equispaced draws at a naturally emitted USER-count field in V0.

Run the regular P2-8 sampler for the *whole* batch, then replace only the
eligible categorical draws before returning its CPU outputs to the engine.
This preserves the CUDA RNG cadence for any given batch of active requests.
Each slot retains its own model distribution. Dependence between slots is
intentional. It does not imply an unchanged GRPO gradient estimator.
"""

import math
import random
from collections import Counter

# Qwen2.5 token IDs for ' {"user_turns":'. Never append this prefix or exclude
# any token, including whitespace, from the next-token distribution.
PREFIX = (5212, 872, 37274, 82, 788)
TAG = "p211_slot"
GROUP = 4


def phase(seed, step, idx):
    """Use the training slot ID, never rank, sequence ID, array position or label."""
    return random.Random(f"p211-count-v1/{seed}/{step}/{idx}").getrandbits(52)


def uniform(offset, k):
    """Uniform midpoint on a 52-bit grid. Integer rotation avoids rounding to 1."""
    assert 0 <= k < GROUP
    return (((offset + k * (1 << 50)) % (1 << 52)) + 0.5) / (1 << 52)


def inverse_cdf(logits, indices, uniforms):
    """Return chosen token, policy log probability, rank and its CDF interval."""
    import torch

    assert logits.ndim == 2 and len(indices) == len(uniforms) > 0
    device = logits.device
    x = logits.index_select(0, torch.tensor(indices, device=device)).float()
    cdf = torch.softmax(x, dim=-1).cumsum(dim=-1, dtype=torch.float64)
    cdf /= cdf[:, -1:].clone()
    u = torch.tensor(uniforms, dtype=torch.float64, device=device)[:, None]
    token = torch.searchsorted(cdf, u, right=True)
    hi = cdf.gather(1, token)
    lo = cdf.gather(1, (token - 1).clamp_min(0)).masked_fill_(token == 0, 0)
    # Same FP32 log probabilities and rank convention as p28_sample.
    lp = torch.log_softmax(x, dim=-1)
    value = lp.gather(1, token)
    rank = (lp > value).sum(1, keepdim=True, dtype=torch.int32) + 1
    return torch.cat((token.double(), value, rank, lo, hi), dim=1).tolist()


def verify(record, replies, seed, step, indices):
    """Validate one anonymous trace against final token IDs. Step is zero-based."""
    assert (record["seed"], record["step"]) == (seed, step + 1)
    assert record["indices"] == list(indices)
    assert len(indices) == len(replies) == record["groups"] > 0
    assert record["requests"] == GROUP * len(indices)
    assert all(len(batch) == GROUP for batch in replies)
    expected = {
        (j, k)
        for j, batch in enumerate(replies)
        for k, y in enumerate(batch)
        if len(y) > len(PREFIX) and tuple(y[: len(PREFIX)]) == PREFIX
    }
    count = Counter()
    changed = digits = 0
    for j, k, old, new, lp, rank, u, lo, hi in record["events"]:
        expected.remove((j, k))
        assert min(old, new) >= 0 and rank >= 1
        assert new == replies[j][k][len(PREFIX)]
        assert u == uniform(phase(seed, step, indices[j]), k)
        assert 0 <= lo <= u < hi <= 1
        assert math.isfinite(lp) and lp <= 0
        assert math.isclose(math.exp(lp), hi - lo, rel_tol=1e-4, abs_tol=1e-11)
        count[j] += 1
        changed += old != new
        digits += 15 <= new <= 24
    assert not expected
    assert record["applied"] == sum(count.values())
    assert record["full_groups"] == sum(n == GROUP for n in count.values())
    assert record["digits"] == digits and record["changed"] == changed


class Controller:
    """One producer, one open step, any number of chunked batches or waves."""

    def __init__(self):
        self.active = False

    def begin(self, seed, step, indices):
        assert not self.active and len(set(indices)) == len(indices) > 0
        self.seed, self.step, self.indices = seed, step, list(indices)
        self.offsets = [phase(seed, step, i) for i in indices]
        self.marked = set()
        self.events = []
        self.active = True
        self.pending = {}

    def mark(self, params, j, k):
        assert self.active and 0 <= j < len(self.indices) and 0 <= k < GROUP
        assert (j, k) not in self.marked
        # Require P2-8's unmodified full-vocabulary law. Any future filtering,
        # penalties or alternate temperature must define its own sampling rule.
        assert (
            params.n == 1
            and params.seed is None
            and params.temperature == params.top_p == 1.0
            and params.top_k == -1
            and params.min_p == params.min_tokens == 0
            and params.logprobs == 0
            and params.prompt_logprobs is None
            and params.repetition_penalty == 1.0
            and params.frequency_penalty == params.presence_penalty == 0.0
            and not params.logits_processors
            and not getattr(params, "allowed_token_ids", None)
            and not getattr(params, "logit_bias", None)
        )
        # V0 copies SamplingParams. These plain integers survive that copy and
        # let the four members arrive in different decode batches or orders.
        params.extra_args = {**(params.extra_args or {}), TAG: (self.step, j, k)}
        self.marked.add((j, k))
        self.pending[j, k] = 0

    def apply(self, logits, sm, out, logprob):
        if not self.active or not self.pending:
            return
        candidates = []
        for g, result in zip(sm.seq_groups, out.outputs, strict=True):
            if not result.samples:
                continue  # Chunked prefill with no token emitted.
            tag = (g.sampling_params.extra_args or {}).get(TAG)
            if tag is None:
                raise RuntimeError("P2-11 request metadata missing in V0")
            step, j, k = tag
            assert step == self.step and (j, k) in self.marked
            if (j, k) not in self.pending:
                continue
            assert len(result.samples) == len(g.sample_indices) == 1
            sample = result.samples[0]
            pos = self.pending[j, k]
            if pos == len(PREFIX):
                u = uniform(self.offsets[j], k)
                candidates.append((j, k, sample, g.sample_indices[0], u))
            elif sample.output_token == PREFIX[pos]:
                self.pending[j, k] += 1
                continue
            # Prefix mismatch leaves this response entirely on the P2-8 path.
            del self.pending[j, k]
        if not candidates:
            return
        draws = inverse_cdf(
            logits, [c[3] for c in candidates], [c[4] for c in candidates]
        )
        for (j, k, sample, _, u), (token, lp, rank, lo, hi) in zip(
            candidates, draws, strict=True
        ):
            old = int(sample.output_token)
            new, rank = int(token), int(rank)
            sample.output_token = new
            sample.logprobs = {new: logprob(lp, rank)}
            self.events.append([j, k, old, new, lp, rank, u, lo, hi])

    def finish(self, replies):
        assert self.active and len(self.marked) == GROUP * len(self.indices)
        assert not self.pending
        counts = Counter(ev[0] for ev in self.events)
        record = {
            "step": self.step + 1,
            "seed": self.seed,
            "indices": self.indices,
            "groups": len(replies),
            "requests": len(self.marked),
            "applied": len(self.events),
            "full_groups": sum(n == GROUP for n in counts.values()),
            "digits": sum(15 <= ev[3] <= 24 for ev in self.events),
            "changed": sum(ev[2] != ev[3] for ev in self.events),
            "events": sorted(self.events),
        }
        verify(record, replies, self.seed, self.step, self.indices)
        self.active = False
        return record


def install():
    """Install in a dedicated V0 single-step producer, after model setup."""
    from vllm.model_executor.layers import sampler

    from experiments import p28_sample

    assert sampler.Sampler.forward.__module__ != __name__
    p28_sample.install()
    original = sampler.Sampler.forward
    controller = Controller()

    def forward(self, logits, sampling_metadata):
        if controller.active:
            # This integration updates the normal single-step CPU return only.
            assert not self.include_gpu_probs_tensor
            assert not sampling_metadata.skip_sampler_cpu_output
        output = original(self, logits, sampling_metadata)
        controller.apply(logits, sampling_metadata, output, sampler.Logprob)
        return output

    sampler.Sampler.forward = forward
    return controller
