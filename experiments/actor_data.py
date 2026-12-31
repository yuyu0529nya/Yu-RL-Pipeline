"""Common sampled tool-name continuations for the three policy-update paths."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

HOLDOUT = {"3", "9", "18", "27", "38", "48"}
PREFIX = '<tool_call>\n{"name": "'
K, R, L = 4, 8, 768


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    return p


def load_model(a):
    set_seed(137)
    base = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    base.config.use_cache = False
    return PeftModel.from_pretrained(base, a.adapter, is_trainable=True)


def prompts(a, tok):
    seen = set()
    train, valid = [], []
    for i, row in enumerate(json.loads(a.data.read_text())["rows"]):
        text = tok.decode(row["ids"], clean_up_tokenization_spaces=False)
        offset = 0
        while (j := text.find(PREFIX, offset)) >= 0:
            offset = j + len(PREFIX)
            ids = tok.encode(text[:offset], add_special_tokens=False)[-L:]
            if len(ids) != L or tuple(ids) in seen:
                continue
            seen.add(tuple(ids))
            split = valid if row["task"] in HOLDOUT else train
            split.append((i, offset, ids, text[offset:].split('"')[0]))
    random.Random(137).shuffle(train)
    return train, valid


@torch.no_grad()
def generate(model, x, share, seed):
    """Fixed horizon. Sample all tokens, including any after the name delimiter."""
    rng = torch.Generator(device="cuda").manual_seed(seed)
    cache = None
    if not share:
        x = x.repeat_interleave(K, 0)
    ids, logp = [], []
    for t in range(R):
        y = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        z, cache = y.logits[:, -1].float(), y.past_key_values
        if share and t == 0:
            z = z.repeat_interleave(K, 0)
            cache.batch_repeat_interleave(K)
        lp = z.log_softmax(-1)
        x = (lp - torch.empty_like(lp).exponential_(generator=rng).log()).argmax(
            -1, keepdim=True
        )
        ids.append(x)
        logp.append(lp.gather(1, x))
    return torch.cat(ids, 1), torch.cat(logp, 1)


def rewards(tok, ids, gold):
    texts = tok.batch_decode(ids, clean_up_tokenization_spaces=False)
    return [
        int('"' in text and text.split('"')[0] == gold[i // K])
        for i, text in enumerate(texts)
    ]


def main(a):
    a.out.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    train, valid = prompts(a, tok)
    print(len(train), len(valid), flush=True)
    model = load_model(a).eval()
    batch = 4
    count = 8 if a.smoke else 192
    assert len(train) >= count
    inputs = torch.tensor([row[2] for row in train[:count]], device="cuda")
    for share in [False, True]:
        generate(model, inputs[:batch], share, 1)
    samples, times = [], []
    for i, x in enumerate(inputs.split(batch)):
        outputs = {}
        for share in [False, True] if i % 2 == 0 else [True, False]:
            torch.cuda.synchronize()
            t = time.perf_counter()
            outputs[share] = generate(model, x, share, 137 + i)
            torch.cuda.synchronize()
            times.append(
                {"batch": i, "shared": share, "seconds": time.perf_counter() - t}
            )
        gold = [v[3] for v in train[i * batch : (i + 1) * batch]]
        scores = {b: rewards(tok, outputs[b][0], gold) for b in outputs}
        for j in range(batch):
            idx = i * batch + j
            sl = slice(j * K, (j + 1) * K)
            samples.append(
                {
                    "row": train[idx][0],
                    "offset": train[idx][1],
                    "prompt_hash": hashlib.sha256(
                        json.dumps(train[idx][2]).encode()
                    ).hexdigest(),
                    "tokens": outputs[False][0][sl].tolist(),
                    "old": outputs[False][1][sl].tolist(),
                    "reward": scores[False][sl],
                    "shared_reward": scores[True][sl],
                    "same_sequence": (outputs[False][0][sl] == outputs[True][0][sl])
                    .all(-1)
                    .tolist(),
                }
            )
    mixed = sum(0 < sum(v["reward"]) < K for v in samples)
    report = {
        "model": Path(a.model).name,
        "adapter": digest(a.adapter / "adapter_model.safetensors"),
        "data_sha": json.loads(a.data.read_text())["data_sha"],
        "times": times,
        "samples": samples,
        "mixed": mixed,
        "prefix": L,
        "response": R,
        "group": K,
    }
    (a.out / "tape.json").write_text(json.dumps(report, indent=1) + "\n")
    print(
        "mixed",
        mixed,
        "scores",
        sum(sum(v["reward"]) for v in samples),
        "s",
        [sum(v["seconds"] for v in times if v["shared"] == b) for b in (False, True)],
        "MiB",
        torch.cuda.max_memory_allocated() / 2**20,
    )


if __name__ == "__main__":
    main(arguments().parse_args())
