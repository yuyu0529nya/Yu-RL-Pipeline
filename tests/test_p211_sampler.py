"""The V0 hook can be exercised on CPU without installing vLLM or Ray."""

import importlib.util
import json
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments import p211_sampler as sampler


def params():
    return SimpleNamespace(
        n=1,
        seed=None,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0,
        min_tokens=0,
        logprobs=0,
        prompt_logprobs=None,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        logits_processors=None,
        extra_args=None,
    )


def sample_batch(requests, tokens, indices=None):
    if indices is None:
        indices = list(range(len(tokens)))
    groups, outputs = [], []
    for req, token, row in zip(requests, tokens, indices, strict=True):
        # Simulate SamplingParams being copied through serialization.
        req = SimpleNamespace(**json.loads(json.dumps(vars(req))))
        groups.append(SimpleNamespace(sampling_params=req, sample_indices=[row]))
        outputs.append(
            SimpleNamespace(
                samples=[]
                if token is None
                else [SimpleNamespace(output_token=token, logprobs={token: (-1.0, 1)})]
            )
        )
    return SimpleNamespace(seq_groups=groups), SimpleNamespace(outputs=outputs)


class TestPhases(unittest.TestCase):
    def test_equal_spacing_and_complete_circles(self):
        for off in [0, 1, 2**52 - 1, sampler.phase(41, 109, 3071)]:
            points = sorted(sampler.uniform(off, k) for k in range(4))
            self.assertTrue(0 < points[0] and points[-1] < 1)
            for j in range(1, 4):
                self.assertEqual(points[j] - points[j - 1], 0.25)
        self.assertEqual(sampler.phase(41, 11, 3), sampler.phase(41, 11, 3))
        self.assertNotEqual(sampler.phase(41, 11, 3), sampler.phase(41, 12, 3))

    @unittest.skipUnless(sys.version_info >= (3, 10), "V0 training uses Python 3.10+")
    def test_reject_modified_policies_and_unmarked_requests(self):
        controller = sampler.Controller()
        controller.begin(0, 6, [13])
        req = params()
        req.top_p = 0.88
        with self.assertRaises(AssertionError):
            controller.mark(req, 0, 0)
        controller.mark(params(), 0, 0)
        with self.assertRaises(AssertionError):
            controller.mark(params(), 0, 0)
        with self.assertRaises(RuntimeError):
            controller.apply(None, *sample_batch([params()], [13]), None)

    @unittest.skipUnless(sys.version_info >= (3, 10), "V0 training uses Python 3.10+")
    def test_ineligible_prefix_does_not_resample(self):
        controller = sampler.Controller()
        controller.begin(0, 0, [7])
        requests = [params() for _ in range(4)]
        for k, req in enumerate(requests):
            controller.mark(req, 0, k)
        sm, out = sample_batch(requests, [24, 31, 11, 12])
        controller.apply(None, sm, out, None)
        result = controller.finish(
            [[[s.output_token] for g in out.outputs for s in g.samples]]
        )
        self.assertEqual((result["requests"], result["applied"]), (4, 0))


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "torch required for inverse CDF"
)
class TestOnlineDraws(unittest.TestCase):
    def test_group_members_have_uniform_marginals_on_full_vocabulary(self):
        import torch

        base = torch.tensor([0.0, 0.125, 0.0, 0.25, 0.125, 0.50, 0.0])
        # Exhaust a uniform offset grid for each slot independently.
        u = [sampler.uniform(i << 47, k) for i in range(32) for k in range(4)]
        x = torch.log(base).expand(128, -1)
        before = torch.random.get_rng_state()
        result = sampler.inverse_cdf(x, list(range(len(u))), u)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for k in range(4):
            tokens = [int(r[0]) for r in result[k::4]]
            self.assertEqual(
                [tokens.count(i) for i in range(len(base))], [0, 4, 0, 8, 4, 16, 0]
            )
        for q, (token, lp, rank, lo, hi) in zip(u, result, strict=True):
            self.assertTrue(lo <= q < hi)
            self.assertAlmostEqual(math.exp(lp), hi - lo, places=6)
            self.assertEqual(rank, int((base > base[int(token)]).sum()) + 1)
        # Same control coordinates, but each slot uses its own logits.
        z = torch.eye(4).log()
        self.assertEqual(
            [int(r[0]) for r in sampler.inverse_cdf(z, [3, 0, 1, 2], u[:4])],
            [3, 0, 1, 2],
        )

    def test_mixed_prefill_and_independent_arrival(self):
        import torch

        controller = sampler.Controller()
        controller.begin(41, 2, [320, 9])
        requests = [[params() for _ in range(4)] for _ in range(2)]
        for j, reqs in enumerate(requests):
            for k, req in enumerate(reqs):
                controller.mark(req, j, k)
        replies = [[[] for _ in range(4)] for _ in range(2)]
        for j, slots in [(1, [2, 0]), (0, [3, 1, 2, 0]), (1, [1, 3])]:
            n = len(slots)
            reqs = [requests[j][k] for k in slots]
            for token in (None, *sampler.PREFIX, 42):
                # Send the second group's last member down the default path.
                tokens = [
                    0 if j == 1 and k == 3 and token == sampler.PREFIX[0] else token
                    for k in slots
                ]
                sm, out = sample_batch(reqs, tokens, list(reversed(range(n))))
                logits = torch.full((n, 256), -math.inf)
                logits[:, [15, 16, 17, 220]] = 0
                controller.apply(logits, sm, out, lambda p, r: (p, r))
                for k, result in zip(slots, out.outputs, strict=True):
                    if result.samples:
                        z = result.samples[0]
                        self.assertIn(z.output_token, z.logprobs)
                        replies[j][k].append(z.output_token)
        record = controller.finish(replies)
        self.assertEqual(record["requests"], 8)
        self.assertEqual(record["applied"], 7)
        self.assertEqual(record["full_groups"], 1)
        self.assertEqual(record["changed"], 7)
        self.assertEqual({y[-1] for y in replies[0]}, {15, 16, 17, 220})
        self.assertEqual(replies[1][3][-1], 42)
        restored = json.loads(json.dumps(record))
        sampler.verify(restored, replies, 41, 2, [320, 9])
        restored["events"][0][6] = 1.0
        with self.assertRaises(AssertionError):
            sampler.verify(restored, replies, 41, 2, [320, 9])

    def test_hook_drains_original_rng_and_keeps_logprob(self):
        import torch

        class Sampler:
            include_gpu_probs_tensor = False

            def forward(self, logits, sampling_metadata):
                raise AssertionError("simple decode must reach compact path")

        def output(results, sm, prompt, logs, other):
            groups = []
            for (ids, _), lp in zip(results, logs, strict=True):
                groups.append(
                    SimpleNamespace(
                        samples=[SimpleNamespace(output_token=ids[0], logprobs=lp[0])]
                    )
                )
            return SimpleNamespace(outputs=groups)

        draws = []

        def original(probs, n, g):
            draws.append(len(probs))
            return torch.zeros(len(probs), 1, dtype=torch.int64)

        mock = SimpleNamespace(
            Sampler=Sampler,
            Logprob=lambda p, r: (p, r),
            _multinomial=original,
            _build_sampler_output=output,
        )
        layer = SimpleNamespace(sampler=mock)
        with patch.dict("sys.modules", {"vllm.model_executor.layers": layer}):
            ctl = sampler.install()
            ctl.begin(0, 0, [55])
            requests = [params() for _ in range(4)]
            for k, req in enumerate(requests):
                ctl.mark(req, 0, k)
            groups = [
                SimpleNamespace(
                    is_prompt=False,
                    do_sample=True,
                    seq_ids=[i],
                    sample_indices=[i],
                    generator=None,
                    sampling_params=req,
                )
                for i, req in enumerate(requests)
            ]
            sm = SimpleNamespace(seq_groups=groups, skip_sampler_cpu_output=False)
            op = Sampler()
            for token in sampler.PREFIX:
                # Keep this test independent of the model's full vocabulary.
                ctl.apply(None, *sample_batch(requests, [token] * 4), None)
            out = op.forward(torch.zeros((4, 4)), sm)
            tokens = [z.samples[0].output_token for z in out.outputs]
            self.assertEqual(sorted(tokens), [0, 1, 2, 3])
            self.assertEqual(op.p28_calls, 1)
            self.assertEqual(draws, [4])
            for z in out.outputs:
                seq = z.samples[0]
                self.assertAlmostEqual(
                    seq.logprobs[seq.output_token][0], math.log(0.25)
                )
            record = ctl.finish([[[*sampler.PREFIX, k] for k in tokens]])
            self.assertEqual(record["changed"], 3)
