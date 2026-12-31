"""Post-hoc user-turn confusion matrices on training samples and common greedy eval."""

import json
from collections import Counter

from experiments.p26_stats import group
from experiments.p27_diagnostics import evidence_error
from experiments.p27_task import SEEDS, STEPS, N, read, tokenizer
from experiments.p28_data import LOG, OUT, ROOT
from experiments.p28_metrics import ARMS
from experiments.p28_plan import CHECKS, policies
from experiments.r2_inputs import make
from experiments.r2_stats import save


def predicted(text, gold):
    error = evidence_error(text, gold)
    if error == "invalid":
        return "invalid"
    line = text.lstrip().removeprefix("EVIDENCE:").lstrip().partition("\n")[0]
    val = json.loads(line.strip().strip("`").strip())["user_turns"]
    return str(val) if type(val) is int else "invalid"


def observed(bank, t):
    def decode(y):
        text = t.decode(y[:96], skip_special_tokens=True)
        return text if "\n" in text else t.decode(y, skip_special_tokens=True)

    for seed in SEEDS:
        seq = make(STEPS, seed)
        path = ROOT / f"verl_{seed}" / "scores.jsonl"
        with path.open() as f:
            for j, line in zip(range(96 * STEPS), f, strict=True):
                slot, _, text = json.loads(line)
                assert slot == j // 4
                yield "train", "verl", seed, (j // 1920 + 1) * 20, seq[slot], text
        with (ROOT / f"yu_{seed}" / "steps.jsonl").open() as f:
            for j, line in zip(range(STEPS), f, strict=True):
                item = json.loads(line)
                assert item["step"] == j + 1 and len(item["samples"]) == 24
                for i, (idx, _, ys, _) in enumerate(item["samples"]):
                    assert idx == seq[24 * j + i] and len(ys) == 4
                    for y in ys:
                        yield "train", "yu", seed, (j // 20 + 1) * 20, idx, decode(y)
    for rank in range(6):
        with (ROOT / "heldout" / f"{rank}.jsonl").open() as f:
            for (key, step), line in zip(policies(), f, strict=True):
                if not step or key.startswith("prior_"):
                    continue
                name, k, _, batch = json.loads(line)
                assert (name, k) == (key, step)
                arm, s = name.split("_")
                assert [b[0] for b in batch] == list(range(N, len(bank)))[rank::6]
                for idx, _, y in batch:
                    yield "heldout", arm, int(s), k, idx, decode(y)


def matrix():
    bank = read(LOG / "bank.json")
    cnt = Counter()
    for mode, arm, seed, k, i, text in observed(bank, tokenizer()):
        gold = bank[i]["gold"]["evidence"]
        cnt[mode, arm, seed, k, gold["user_turns"], predicted(text, gold)] += 1
    keys = ["mode", "arm", "seed", "end", "actual", "prediction", "n"]
    return [dict(zip(keys, (*k, v), strict=True)) for k, v in sorted(cnt.items())]


def audit_counts(counts, cases, table):
    groups = group(counts, "mode", "arm", "seed", "end")
    assert len(groups) == 2 * len(SEEDS) * (STEPS // 20 + len(CHECKS))
    held = group([r for r in table if r["version"] == "p28"], "arm", "seed", "step")
    for arm in ARMS:
        for seed in map(str, SEEDS):
            seq = make(STEPS, int(seed))
            for mode, ends in (
                ("train", range(20, STEPS + 1, 20)),
                ("heldout", CHECKS),
            ):
                for k in ends:
                    b = groups[mode, arm, seed, str(k)]
                    assert len(b) == len(group(b, "actual", "prediction"))
                    dist = Counter()
                    for r in b:
                        assert int(r["n"]) > 0
                        dist[r["actual"]] += int(r["n"])
                    if mode == "train":
                        assert dist == Counter(
                            cases[i]["turns"]
                            for i in seq[(k - 20) * 24 : k * 24]
                            for _ in range(4)
                        )
                    else:
                        z = held[arm, seed, str(k)]
                        assert dist == Counter(
                            cases[int(r["case"])]["turns"] for r in z
                        )
                        assert sum(
                            int(r["n"]) for r in b if r["prediction"] != r["actual"]
                        ) == sum(
                            r["history_check"] in ("invalid", "turns", "both")
                            for r in z
                        )


if __name__ == "__main__":
    from experiments.p28_verify import rows

    assert __debug__
    result = matrix()
    save(OUT / "counts.csv", result)
    audit_counts(rows("counts"), rows("cases"), rows("eval"))
    print("Checked", sum(r["n"] for r in result), "user counts.")
