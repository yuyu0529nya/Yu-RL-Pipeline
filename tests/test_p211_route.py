"""CPU checks for strong scaling, ordered GRPO dispatch and split decode batches."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments import p25_route, p27_route, p28_plan, p211_route, p211_sampler
from experiments.p211_route import WORLDS, devices, generate, rate, run_step, tail_teams


class RouteTests(unittest.TestCase):
    def test_devices_lr_and_teams(self):
        for value in ("", "-1", "1,1", "1,2,3", "0, 1", "01"):
            with self.assertRaises(ValueError):
                devices(value)
        self.assertEqual(devices("0,1,3,4,5,7"), list("013457"))
        for k in range(200):
            self.assertEqual(rate(k, 200), p28_plan.rate(k))
        for n in (2, 12, 24, 200):
            self.assertEqual(rate(0, n), 8e-5)
            self.assertAlmostEqual(rate(n // 2, n), 5e-5)
            self.assertTrue(2e-5 < rate(n - 1, n) < 8e-5)
        previous = p25_route.TEAMS
        for world in WORLDS:
            with tail_teams(world):
                for team in p25_route.TEAMS:
                    self.assertEqual(len(set(team)), 4)
                    self.assertTrue(set(team) <= set(range(world)))
                if world >= 4:
                    for busy in range(world):
                        live = [int(r == busy) for r in range(world)]
                        ranks = p25_route.targets(0, live, [], 1, False)
                        self.assertNotIn(busy, ranks)
                        self.assertEqual(len(ranks), 4 if world >= 6 else 1)
            self.assertIs(p25_route.TEAMS, previous)

    def simulate(self, world, mixed, run=run_step):
        # Eager remote calls, deliberately out-of-order group returns.
        order = list(reversed(range(24)))
        args = SimpleNamespace(
            world=world,
            ordered=True,
            cancel_uniform=False,
            rank_only=True,
            mode="pool",
            drain_first=True,
            out="tmp",
            order=order,
        )
        data = [{"x": [i]} for i in range(24)]
        producers = []
        learners = []
        assignments = []
        reduced = []

        def groups(step, rows):
            assignments.append([idx for idx, _ in rows])
            for j in reversed(range(len(rows))):
                idx = rows[j][0]
                rewards = [0.625] * 3 + [1 if idx in mixed else 0.625]
                yield (j, [[idx, k] for k in range(4)], rewards, 0, 1, [])

        def backward(step, slot, group):
            self.assertIn(order[slot], mixed)
            self.assertEqual(
                group[0], [[order[slot], order[slot], k] for k in range(4)]
            )
            return (0, 1, 1)

        def reduce(slots):
            reduced.append(slots)
            return (0.1, "same")

        def remote(fn):
            return SimpleNamespace(remote=fn)

        for rank in range(world):

            def shard(step, slot, group, ranks, rank=rank):
                backward(step, slot, group)
                self.assertIn(rank, ranks)
                return (0, 1, int(rank == ranks[0]), 16)

            producers.append(
                SimpleNamespace(
                    groups=remote(groups), publish=remote(lambda version, path: version)
                )
            )
            learners.append(
                SimpleNamespace(
                    ordered_backward=remote(backward),
                    ordered_reduce=remote(reduce),
                    response_shard=remote(shard),
                )
            )
        ray = SimpleNamespace(
            get=lambda obj: obj,
            wait=lambda refs, num_returns, **kw: (
                refs[:num_returns],
                refs[num_returns:],
            ),
        )
        with patch.dict(sys.modules, {"ray": ray}):
            out = run(0, args, data, producers, learners)
        self.assertEqual(
            assignments, [order[j : j + 24 // world] for j in range(0, 24, 24 // world)]
        )
        self.assertEqual([s[0] for s in out["samples"]], order)
        self.assertEqual(len(out["generations"]), world)
        slots = [i for i, v in enumerate(order) if v in mixed]
        self.assertEqual(sorted(slot for slot, _ in out["routes"]), slots)
        self.assertEqual(reduced, [slots] * world)
        self.assertEqual(sum(rec[2] for rec in out["backwards"]), len(slots))
        self.assertFalse(out["canceled"])
        return out

    @unittest.skipUnless(sys.version_info >= (3, 10), "V0 training uses Python 3.10+")
    def test_scaling_and_legacy_routing(self):
        for mixed in (set(), {0}, set(range(0, 24, 2)), set(range(24))):
            for world in WORLDS:
                out = self.simulate(world, mixed)
                if world == 6:
                    legacy = self.simulate(6, mixed, p27_route.run_step)
                    self.assertEqual(out.keys(), legacy.keys())
                    self.assertEqual(out["routes"], legacy["routes"])

    @unittest.skipUnless(sys.version_info >= (3, 10), "V0 training uses Python 3.10+")
    def test_strata_survive_separate_callbacks(self):
        # All answers with a given k are decoded together. No two members
        # of the same group arrive at the sampler at the same time.
        for world in (1, 2, 4, 6, 8):
            with self.subTest(world=world), tempfile.TemporaryDirectory() as tmp:
                self.split_callbacks(world, Path(tmp))

    def split_callbacks(self, world, folder):
        width = 24 // world
        controller = p211_sampler.Controller()
        requests = []
        state = []

        def params(**kw):
            return SimpleNamespace(
                **kw,
                extra_args=None,
                min_p=0,
                min_tokens=0,
                prompt_logprobs=None,
                repetition_penalty=1,
                frequency_penalty=0,
                presence_penalty=0,
                logits_processors=None,
            )

        def add(request_id, prompt, sampling, lora_request):
            self.assertEqual(prompt["prompt_token_ids"], [77])
            requests.append((request_id, sampling))

        def sample():
            state.append(1)
            k = requests[-1][1].extra_args[p211_sampler.TAG][-1]
            batch = [
                item
                for item in requests
                if item[1].extra_args[p211_sampler.TAG][-1] == k
            ]
            requests[:] = [item for item in requests if item not in batch]
            metadata = SimpleNamespace(
                seq_groups=[
                    SimpleNamespace(sampling_params=p, sample_indices=[j])
                    for j, (_, p) in enumerate(batch)
                ]
            )
            sequences = [[] for _ in batch]
            for tok in (*p211_sampler.PREFIX, 15):
                outputs = [
                    SimpleNamespace(samples=[SimpleNamespace(output_token=tok)])
                    for _ in batch
                ]
                controller.apply(
                    None, metadata, SimpleNamespace(outputs=outputs), lambda *a: a
                )
                for seq, r in zip(sequences, outputs, strict=True):
                    seq.append(r.samples[0].output_token)
            return [
                SimpleNamespace(
                    finished=True,
                    request_id=i,
                    outputs=[SimpleNamespace(token_ids=seq + [151645])],
                )
                for (i, _), seq in zip(batch, sequences, strict=True)
            ]

        def draw(logits, indices, u):
            return [
                (16 + j, math.log(0.25), 1, j / 4, (j + 1) / 4)
                for j in (int(4 * v) for v in u)
            ]

        engine = SimpleNamespace(
            has_unfinished_requests=lambda: bool(requests), add_request=add, step=sample
        )
        actor = SimpleNamespace(
            folder=folder,
            tok=SimpleNamespace(batch_decode=lambda replies, **kw: replies),
            strata=controller,
            stream_seed=41,
            width=width,
            llm=SimpleNamespace(llm_engine=engine),
            adapter=None,
            ready=lambda: "0",
        )

        def rng_state():
            n = len(state)
            return SimpleNamespace(tolist=lambda: [n])

        cuda = SimpleNamespace(
            manual_seed=lambda seed: None,
            get_rng_state=rng_state,
            set_rng_state=lambda draws: self.assertEqual(draws.tolist(), [len(state)]),
        )
        torch = SimpleNamespace(cuda=cuda, equal=lambda x, y: x.tolist() == y.tolist())
        rows = [(i, {"x": [151643, 77], "gold": {}}) for i in range(width)]
        with (
            patch.dict(
                sys.modules,
                {"torch": torch, "vllm": SimpleNamespace(SamplingParams=params)},
            ),
            patch.object(p211_sampler, "inverse_cdf", draw),
            patch.object(p211_route, "fields", lambda *a: 0),
            patch.object(p211_route, "reward", float),
        ):
            for step in range(2):
                actor.version = step
                output = list(generate(actor, step, rows))
                self.assertEqual(len(output), width)
                for j, replies, *_ in output:
                    self.assertEqual(sorted(t[-2] for t in replies), [16, 17, 18, 19])
        logs = [
            json.loads(line)
            for line in (folder / "strata_0.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["full_groups"] for r in logs], [width, width])
        self.assertEqual([r["requests"] for r in logs], [4 * width] * 2)
        self.assertEqual(len(state), 8)
