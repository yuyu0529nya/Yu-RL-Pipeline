"""Serializable AReaL reward function for worker processes."""

from functools import lru_cache

from experiments.p27_task import fields, reward, tokenizer


@lru_cache(maxsize=1)
def worker_tokenizer():
    return tokenizer()


def item(rows, slot):
    # Only ids are sent to SGLang. The reward pool receives task metadata too.
    row = rows[slot]
    return dict(slot=slot, ids=row["x"], gold=row["gold"])


def score(prompt, completions, prompt_ids, completion_ids, ids, gold, **kwargs):
    assert list(prompt_ids) == ids
    t = worker_tokenizer()
    text = t.decode(completion_ids, skip_special_tokens=True)
    return reward(fields(text, gold, t))
