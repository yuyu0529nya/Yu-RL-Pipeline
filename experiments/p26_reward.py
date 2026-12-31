"""Native veRL custom reward. The upstream trainer and reward manager are unmodified."""

import json
import os

from experiments.p26_task import score


def compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs):
    result = score(solution_str, ground_truth)
    with open(os.environ["LONG_SCORES"], "a") as f:
        f.write(json.dumps([extra_info["index"], result, solution_str]) + "\n")
    return float(result)
