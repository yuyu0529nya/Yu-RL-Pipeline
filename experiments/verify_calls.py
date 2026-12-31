"""Rebuild exact inputs from the pinned public bank and rescore every 7B output."""

import json
import os
import sys
from pathlib import Path

from transformers import AutoTokenizer

from experiments.tool_calls import END, make_rows, score


def main(folder):
    train, valid = make_rows()
    req = json.loads((folder / "requests.json").read_text())
    assert train == req["train"] and valid == req["valid"]
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    (stop,) = tok.encode(END, add_special_tokens=False)
    ends = {"tag": 0, "eos": 0, "other": 0}
    checked = 0
    for file in sorted(folder.glob("rank*.json")):
        record = json.loads(file.read_text())
        for r in record["samples"]:
            row = train[r["idx"]]
            for y, given in zip(r["y"], r["scores"]):
                decoded = tok.decode(y, clean_up_tokenization_spaces=False)
                assert given == score(decoded, row["gold"])
                ends[
                    "tag"
                    if y[-1] == stop
                    else "eos"
                    if y[-1] == tok.eos_token_id
                    else "other"
                ] += 1
                checked += 1
    assert checked == 2304
    print(
        "Rebuilt",
        len(train),
        "training prompts and",
        len(valid),
        "held out. Rescored",
        checked,
        ends,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
