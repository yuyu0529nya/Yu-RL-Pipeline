"""Task-only interface for native slime and SGLang. No rollout implementation here."""

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from experiments.p27_task import fields, reward, tokenizer
from experiments.p421_plan import SEEDS, read, sha


@lru_cache(maxsize=1)
def input_rows():
    return read(Path(os.environ["P422_ROWS"]))["train"]


@lru_cache(maxsize=1)
def tok():
    return tokenizer()


async def score(args, sample, **kwargs):
    """Re-use P3 rules and record only complete on-policy generations."""
    slot = int(sample.label)
    row = input_rows()[slot]
    n = sample.response_length
    assert 0 < n <= 1280 and sample.tokens[:-n] == row["x"]
    answer = list(sample.tokens[-n:])
    stats = fields(tok().decode(answer, skip_special_tokens=True), row["gold"], tok())
    rec = [int(sample.index), slot, stats, answer]
    # One line per response. Concurrent Ray workers use distinct files.
    with (Path(os.environ["P422_RUN"]) / f"scores_{os.getpid()}.jsonl").open("a") as f:
        print(json.dumps(rec, separators=(",", ":")), file=f)
    return reward(stats)


def materialize():
    dest = Path("long/p422")
    dest.mkdir(parents=True, exist_ok=True)
    output = Path("results/p422/report")
    output.mkdir(parents=True, exist_ok=True)
    t = tok()
    bank = read("long/p211/mix.json")
    prepared = {}
    for seed in SEEDS:
        source = Path(f"long/p211/{seed}.json")
        rows = read(source)["train"][: 24 * 24]
        order = read(source.with_suffix(".order"))[: 24 * 24]
        assert len(rows) == 576 and [bank[i] for i in order] == rows
        lines = []
        for k, row in enumerate(rows):
            ids = row["x"]
            prompt = t.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            assert (
                len(ids) <= 1536 and t.encode(prompt, add_special_tokens=False) == ids
            ), (seed, k)
            lines.append(
                json.dumps(
                    dict(input=prompt, label=k),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        p = dest / f"prompts_{seed}.jsonl"
        content = "\n".join(lines) + "\n"
        if p.exists():
            assert p.read_text() == content
        else:
            with p.open("x") as f:
                f.write(content)
        prepared[str(seed)] = dict(
            source=sha(source),
            prompt_file=sha(p),
            num_prompts=len(rows),
            prompt_tokens=sum(len(x["x"]) for x in rows),
        )
        print(seed, len(rows), "verified prompt ID sequences")
    from experiments.p421_plan import seal

    seal(output / "inputs.json", prepared)


if __name__ == "__main__":
    assert len(sys.argv) == 1
    materialize()
