"""Conservative reward certificates for a four-response, first-tool-call-only GRPO task."""

import json

from experiments.framework_export import score
from experiments.tool_calls import END

PREFIX = '{"name": "'
JSON_WS = " \t\n\r"


def certificate(text, gold, finished=False):
    """Return 0/1 only when every possible suffix has the same reward.

    A valid top-level JSON object can still have duplicate keys until closed.
    An unfinished JSON value or partial UTF-8 sequence is never used as proof.
    """
    if finished:
        return score(text, gold)
    # Only the first call can affect the score, including when later text
    # contains undecodable bytes. Stay conservative inside the call.
    if "\ufffd" in text and "\ufffd" in text.partition(END)[0]:
        return None
    if END in text:
        return score(text, gold)
    if "}" not in text:
        return None
    raw = PREFIX + text
    try:
        obj, end = json.JSONDecoder().raw_decode(raw)
    except (ValueError, RecursionError):
        return None
    if obj != gold:
        return 0
    # A correct JSON value needs the first delimiter to follow only JSON
    # whitespace. The delimiter itself may span decode chunks.
    suffix = raw[end:].lstrip(JSON_WS)
    return None if END.startswith(suffix) else 0


def uniform(values):
    return len(values) == 4 and None not in values and len(set(values)) == 1


class Group:
    """Each engine gets four requests per prompt, with cumulative token outputs."""

    def __init__(self, gold):
        self.gold = gold
        self.ids = [None] * 4
        self.done = [False] * 4
        self.proof = [None] * 4
        self.threshold = [16] * 4
        self.emitted = False

    def update(self, k, ids, finished, decode):
        if self.emitted or self.done[k] or not ids:
            return
        self.ids[k] = ids
        if finished or (self.proof[k] is None and len(ids) >= self.threshold[k]):
            item = certificate(decode(ids), self.gold, finished)
            if self.proof[k] is not None and self.proof[k] != item:
                raise ValueError("Streaming certificate disagrees with completion")
            self.proof[k] = item
            self.threshold[k] = len(ids) + (8 if len(ids) < 128 else 32)
        self.done[k] = finished

    def collect(self):
        if self.emitted or not (all(self.done) or uniform(self.proof)):
            return None
        assert all(self.ids) and None not in self.proof
        self.emitted = True
        return (
            [list(v) for v in self.ids],
            self.proof.copy(),
            [i for i in range(4) if not self.done[i]],
        )


def replay(group, gold, decode):
    """Lower token usage on fixed trajectories. This is not a GPU timing estimate."""
    state = Group(gold)
    queue = [min(16, len(items)) for items in group]
    while True:
        n = min(queue)
        for k in range(4):
            if queue[k] != n:
                continue
            seq = group[k]
            state.update(k, seq[:n], n == len(seq), decode)
            if n == len(seq):
                queue[k] = float("inf")
            elif state.proof[k] is None:
                queue[k] = min(len(seq), state.threshold[k])
            else:
                queue[k] = len(seq)
        if all(state.done) or uniform(state.proof):
            return [v[:n] for v in group], state.proof.copy()


def can_retire(groups, decode=None):
    # Do not change the co-batch for a single potentially useful request.
    if not all(g.emitted or all(g.done) or uniform(g.proof) for g in groups):
        return False
    if decode is not None:
        # A previously certified request may now end in a partial character.
        # Defer cancellation until the entire saved prefix can be verified.
        for g in groups:
            if g.emitted:
                continue
            for k, seq in enumerate(g.ids):
                if not g.done[k] and certificate(decode(seq), g.gold) is None:
                    return False
    return True


def drain(engine, rows, step, tok, limit, rank_only=False):
    """Cancel only certified uniform groups, never the suffix of a mixed group."""
    from time import perf_counter

    groups = [Group(row["gold"]) for _, row in rows]
    offset = 4 * step * len(rows)

    def decode(ids):
        return tok.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    while engine.has_unfinished_requests():
        ready = []
        for result in engine.step():
            j, k = divmod(int(result.request_id) - offset, 4)
            assert 0 <= j < len(groups)
            ids = result.outputs[0].token_ids
            assert len(ids) <= limit
            groups[j].update(k, ids, result.finished, decode)
        abort = []
        allow = not rank_only or can_retire(groups, decode)
        for j, g in enumerate(groups):
            if not allow and not all(g.done):
                continue
            if not rank_only and not can_retire([g], decode):
                continue
            done = g.collect()
            if done is None:
                continue
            replies, scores, canceled = done
            for k, seq in enumerate(replies):
                assert 0 < len(seq) <= limit
                assert certificate(decode(seq), g.gold, k not in canceled) == scores[k]
            abort.extend(str(offset + 4 * j + k) for k in canceled)
            ready.append((j, replies, scores, perf_counter(), canceled))
        if abort:
            engine.abort_request(abort)
        yield from ready
    assert all(g.emitted for g in groups)
