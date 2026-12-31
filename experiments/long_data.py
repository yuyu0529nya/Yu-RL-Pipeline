"""A single ordered prompt bank and JSON equality reward shared by all online engines."""

import json
import os
from pathlib import Path

import torch

from experiments.tool_calls import END, score


def exact(text, gold):
    # The first completed tool call is evaluated, even when the answer continues.
    left, marker, _ = text.partition(END)
    return score(left + marker, gold)[-1]


class Calls(torch.utils.data.Dataset):
    def __init__(self, data_files, **kwargs):
        self.rows = json.loads(Path(os.environ["LONG_ROWS"]).read_text())["train"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        ids = row["x"]
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "position_ids": torch.arange(len(ids)),
            "raw_prompt_ids": ids,
            "data_source": "airline",
            "reward_model": {"style": "rule", "ground_truth": row["gold"]},
            "extra_info": {"index": i},
        }


def compute_score(data_source, solution_str, ground_truth, extra_info, **kw):
    hit = exact(solution_str, ground_truth)
    with open(os.environ["LONG_SCORES"], "a") as f:
        f.write(json.dumps([extra_info["index"], hit, solution_str]) + "\n")
    return float(hit)


def prepare():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, set_seed

    folder = Path("results/long")
    bank = json.loads(Path("results/seven/calls/requests.json").read_text())
    chosen = {}
    for split, n in [("train", 192), ("valid", 48)]:
        rows = [
            {**row, "x": row["x"][-768:]} for row in bank[split] if len(row["x"]) >= 768
        ][:n]
        assert len(rows) == n and len({tuple(r["x"]) for r in rows}) == n
        chosen[split] = rows
    assert not {r["task"] for r in chosen["train"]} & {
        r["task"] for r in chosen["valid"]
    }
    (folder / "rows.json").write_text(json.dumps(chosen))
    base = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL"], dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    set_seed(271)
    m = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    m.print_trainable_parameters()
    m.save_pretrained("long/adapter", save_embedding_layers=False)


if __name__ == "__main__":
    prepare()
