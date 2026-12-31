"""veRL dataset and reward plugin. The active token IDs also feed Yu."""

import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from experiments.p27_task import WIDTH, fields, read, reward, tokenizer


class Calls(torch.utils.data.Dataset):
    def __init__(self, data_files, **kwargs):
        self.rows = read(Path(os.environ["LONG_ROWS"]))["train"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = r["x"]
        padding = WIDTH - len(x)
        assert padding >= 0 and 151643 not in x
        ids = torch.tensor([151643] * padding + x, dtype=torch.long)
        mask = ids.ne(151643).long()
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "position_ids": (mask.cumsum(0) - 1).clamp(min=0),
            "raw_prompt_ids": x,
            "data_source": "airline",
            "reward_model": {"style": "rule", "ground_truth": r["gold"]},
            "extra_info": {"index": i},
        }


@lru_cache(maxsize=1)
def tok():
    return tokenizer()


def compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs):
    stats = fields(solution_str, ground_truth, tok())
    with open(os.environ["LONG_SCORES"], "a") as f:
        print(json.dumps([extra_info["index"], stats, solution_str]), file=f)
    return reward(stats)
