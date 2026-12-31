"""Determine the next 48 training prompts using only completed groups."""

import random


def live_plan(step, rep, history):
    fresh = list(range(48 * step, 48 * (step + 1)))
    if step < 4:
        return fresh
    rng = random.Random(8501 + rep * 100 + step)
    candidates = sorted(history)
    rng.shuffle(candidates)

    def uncertainty(i):
        hits, total = history[i]
        p = (hits + 0.5) / (total + 1)
        return p * (1 - p)

    replay = sorted(candidates, key=uncertainty, reverse=True)[:24]
    selected = fresh[:24] + replay
    rng.shuffle(selected)
    return selected


def observe(history, feedback):
    for idx, correct in feedback:
        a, n = history.get(idx, (0, 0))
        history[idx] = (a + correct, n + 4)
