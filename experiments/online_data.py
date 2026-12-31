"""Identical pretokenized 768-token prompts for veRL and local training."""

import json
import os
from pathlib import Path

import torch


class Airline(torch.utils.data.Dataset):
    def __init__(self, data_files, **kwargs):
        self.rows = json.loads(Path(os.environ["BENCH_ROWS"]).read_text())["train"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        ids, name = self.rows[index]
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "position_ids": torch.arange(len(ids)),
            "raw_prompt_ids": ids,
            "data_source": "airline",
            "reward_model": {"ground_truth": name, "style": "rule"},
            "extra_info": {"index": index},
        }


def compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs):
    hit = int('"' in solution_str and solution_str.split('"')[0] == ground_truth)
    with open(os.environ["BENCH_SCORES"], "a") as f:
        f.write(json.dumps([extra_info["index"], hit]) + "\n")
    return float(hit)


if __name__ == "__main__":
    from types import SimpleNamespace

    from transformers import AutoTokenizer

    from experiments.actor_data import prompts

    train, valid = prompts(
        SimpleNamespace(data=Path(os.environ["BASE"]) / "encoded.json"),
        AutoTokenizer.from_pretrained(os.environ["MODEL"]),
    )
    assert len(train) >= 384
    print(len(train), len(valid))
    Path(os.environ["BENCH_ROWS"]).write_text(
        json.dumps(
            {"train": [x[2:] for x in train[:384]], "valid": [x[2:] for x in valid]}
        )
    )
