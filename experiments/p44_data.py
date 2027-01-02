"""veRL task plug-in for the GSM8K launch."""

import json
import os

from experiments.p27_data import Calls as FixedWidth
from experiments.p44_task import fields, reward


class Calls(FixedWidth):
    def __getitem__(self, i):
        item = super().__getitem__(i)
        item["data_source"] = "gsm8k"
        return item


def compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs):
    assert data_source == "gsm8k"
    stats = fields(solution_str, ground_truth)
    with open(os.environ["LONG_SCORES"], "a") as f:
        print(json.dumps([extra_info["index"], stats, solution_str]), file=f)
    return reward(stats)
