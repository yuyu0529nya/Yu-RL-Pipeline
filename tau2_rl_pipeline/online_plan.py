"""Fixed-budget, cold-start replay. Never look at the current batch's rewards."""

import random


def choose(step, seed, history, adaptive, max_visits=12):
    if step < 8:
        return list(range(step * 24, step * 24 + 24))
    if set(history) != set(range(192)):
        raise ValueError("incomplete first pass")
    if not adaptive:
        bank = list(range(192))
        random.Random(seed + step // 8).shuffle(bank)
        i = 24 * (step % 8)
        return bank[i : i + 24]
    rng = random.Random(seed + step * 997)
    bank = list(range(192))
    rng.shuffle(bank)

    def priority(i):
        hits, visits = history[i]
        p = (hits + 0.5) / (4 * visits + 1)
        return 1 - p**4 - (1 - p) ** 4

    # Reserve four slots for under-sampled prompts, cap each prompt at
    # max_visits visits including the first pass, and never repeat within a step.
    explore = sorted(bank, key=lambda i: history[i][1])[:4]
    candidates = [i for i in bank if i not in explore and history[i][1] < max_visits]
    selected = explore + sorted(candidates, key=priority, reverse=True)[:20]
    rng.shuffle(selected)
    assert len(selected) == 24
    return selected


def observe(history, samples):
    for i, scores in samples:
        if len(scores) != 4 or not set(scores) <= {0, 1}:
            raise ValueError("expected a complete four-answer group")
        hits, visits = history.get(i, (0, 0))
        history[i] = (hits + sum(scores), visits + 1)


def stratified(seed, step, history):
    """One draw per random stratum. Return indices, inclusion probabilities and loss weights."""
    if step < 8 or set(history) != set(range(192)):
        raise ValueError("requires one completed uniform pass")
    rng = random.Random(seed + 997 * step)
    order = list(range(192))
    rng.shuffle(order)
    result = []
    for offset in range(0, 192, 8):
        block = order[offset : offset + 8]
        scores = []
        for i in block:
            h, n = history[i]
            p = (h + 0.5) / (4 * n + 1)
            scores.append(1 - p**4 - (1 - p) ** 4)
        total = sum(scores)
        probs = [0.5 / 8 + 0.5 * v / total for v in scores]
        j = rng.choices(range(8), weights=probs)[0]
        result.append((block[j], probs[j], 1 / (8 * probs[j])))
    return result
