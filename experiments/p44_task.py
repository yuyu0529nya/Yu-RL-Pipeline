"""GSM8K transfer. Strict last-line numeric match on the official splits."""

import json
import random
import re
from decimal import Decimal
from pathlib import Path

from experiments.p421_plan import SEEDS, seal, sha

LOG = Path("long/p44")
RAW = LOG / "gsm8k"
OUT = Path("results/p44")
REPORT = OUT / "report"
FILES = {
    "train": (7473, "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"),
    "test": (1319, "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
}
SYSTEM = "Solve the math problem. Show your calculation, then end with a line containing #### followed by the numeric answer only."
NUM = re.compile(r"####[ \t]*([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)")


def final(text):
    m = NUM.fullmatch(text.strip().split("\n")[-1].strip())
    if not m or len(m[1]) > 128:
        return None
    return Decimal(m[1].replace(",", ""))


def fields(text, label, t=None):
    value = final(text)
    return dict(
        parsed=int(value is not None), correct=int(value == Decimal(label["answer"]))
    )


def reward(stats):
    return float(stats["correct"])


def read_raw(t, key):
    p = RAW / (key + ".jsonl")
    count, digest = FILES[key]
    assert sha(p) == digest
    data = []
    for line in p.open():
        record = json.loads(line)
        result = final(record["answer"])
        assert result is not None
        prompt = t.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": record["question"]},
            ],
            tokenize=True,
            add_generation_prompt=True,
        )
        assert 0 < len(prompt) <= 1536 and 151643 not in prompt
        data.append(dict(x=prompt, gold={"answer": str(result)}))
    assert len(data) == count
    return data


def persist(path, rows):
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    if path.exists():
        assert path.read_text() == data
    else:
        with path.open("x") as f:
            f.write(data)
    return sha(path)


def prepare():
    from experiments.p27_task import tokenizer

    t = tokenizer()
    REPORT.mkdir(parents=True, exist_ok=True)
    train = read_raw(t, "train")
    test = read_raw(t, "test")
    assert len({tuple(r["x"]) for r in train + test}) == len(train) + len(test)
    items = {"test": persist(LOG / "test.json", test)}
    for seed in SEEDS:
        order = random.Random(seed).sample(range(len(train)), 24 * 24)
        items[str(seed)] = persist(
            LOG / f"{seed}.json", dict(train=[train[i] for i in order])
        )
        items[str(seed) + ".order"] = persist(LOG / f"{seed}.order", order)
    report = dict(
        source="https://github.com/openai/grade-school-math/tree/master/grade_school_math/data",
        raw={k: dict(rows=v[0], sha256=v[1]) for k, v in FILES.items()},
        split_overlap=0,
        inputs=items,
        system=SYSTEM,
        steps=24,
        groups=24,
        samples=4,
        score="Last line must be #### followed by a signed integer or decimal. Exact numeric equality.",
        scope="Frozen P4-2.1 veRL settings. Yu P3-4 kernels and ordinary sampling without airline-specific counting strata.",
    )
    seal(REPORT / "inputs.json", report)
    print(
        "Validated GSM8K",
        len(train),
        len(test),
        "max prompt",
        max(len(r["x"]) for r in train + test),
    )


if __name__ == "__main__":
    prepare()
