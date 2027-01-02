"""CPU check of AReaL's task API with existing answers. No new model outputs."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from areal.utils.data import concat_padded_tensors
from areal.utils.hf_utils import load_hf_tokenizer

from experiments.p423_online import (
    GRPOConfig,
    load_expr_config,
    make_workflow,
    ordered,
    read,
)
from experiments.p423_reward import item


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    config = parser.parse_args().config
    cfg, _ = load_expr_config(["--config", str(config)], GRPOConfig)
    t = load_hf_tokenizer(cfg.actor.path)
    rows = read("long/p211/271000.json")["train"]
    answers = sorted(
        json.loads(l)
        for p in Path("results/p422/smoke02").glob("scores_*.jsonl")
        for l in p.read_text().splitlines()
    )
    assert len(answers) == 288

    flow = make_workflow(cfg, t)

    class Replay:
        """Supply fixed token IDs and synthetic metadata in place of a GPU server."""

        def __init__(self, slot):
            self.slot = slot
            self.count = 0

        def get_version(self):
            return self.slot // 24

        async def agenerate(self, req):
            rec = answers[self.slot * 4 + self.count]
            self.count += 1
            assert rec[1] == self.slot
            ids = rec[-1]
            return SimpleNamespace(
                input_tokens=req.input_ids,
                output_tokens=ids,
                input_len=len(req.input_ids),
                output_len=len(ids),
                output_logprobs=[0.0] * len(ids),
                output_versions=[self.get_version()] * len(ids),
            )

    async def test():
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            for k in range(3):
                tasks = [
                    flow.arun_episode(Replay(i), item(rows, i))
                    for i in range(k * 24, (k + 1) * 24)
                ]
                res = await asyncio.gather(*tasks)
                batch = concat_padded_tensors(res[::-1])
                final = ordered(batch, k, rows, t, folder)
                assert len(final["rewards"]) == 96
            results = [
                json.loads(l)
                for l in (folder / "scores.jsonl").read_text().splitlines()
            ]
            assert results == answers
            print(
                "AReaL: CPU replay from 288 stored answers, 3 batches in reversed order. IDs, prompts and scores match. Versions and log probabilities are simulated."
            )

    asyncio.run(test())


if __name__ == "__main__":
    main()
