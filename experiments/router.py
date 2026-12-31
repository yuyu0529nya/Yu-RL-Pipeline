"""Constrained one-step policy on logged dialogue prefixes, NOT interactive tau2."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from tau2_rl_pipeline.reward import _normalize_rewards

TOOLS = [
    "book_reservation",
    "calculate",
    "cancel_reservation",
    "get_reservation_details",
    "get_user_details",
    "list_all_airports",
    "search_direct_flight",
    "search_onestop_flight",
    "send_certificate",
    "transfer_to_human_agents",
    "update_reservation_baggages",
    "update_reservation_flights",
    "update_reservation_passengers",
    "get_flight_status",
]
# Partial credit for matching the broad capability. Defined before any training.
FAMILY = [
    "write",
    "other",
    "write",
    "lookup",
    "lookup",
    "search",
    "search",
    "search",
    "write",
    "handoff",
    "write",
    "write",
    "write",
    "lookup",
]
LETTERS = "ABCDEFGHIJKLMN"
GROUP = 8
HOLDOUT = {"3", "9", "18", "27", "38", "48"}


def compact_prefix(messages, tok):
    """Keep user intent and past calls visible when tool JSON fills the window."""

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    users = [m.get("content") or "" for m in messages if m["role"] == "user"]
    calls = [
        c["name"]
        for m in messages
        if m["role"] == "assistant"
        for c in (m.get("tool_calls") or [])
    ]
    intent = encode("Initial request: " + (users[0] if users else ""))[:80]
    recent = encode("\nLatest user: " + (users[-1] if len(users) > 1 else ""))[:72]
    ledger = encode("\nTools used: ") + encode(" -> ".join(calls) or "none")[-64:]
    last = messages[-1]
    suffix = encode("\nLast " + last["role"] + ": " + (last.get("content") or ""))
    return intent + recent + ledger + suffix[: 320 - len(intent + recent + ledger)]


def build(path, tok, compact=False):
    policy = (
        "Choose the next airline tool. Respond with only its letter.\n"
        + "\n".join(f"{k}: {v}" for k, v in zip(LETTERS, TOOLS, strict=True))
    )
    template = tok.apply_chat_template(
        [{"role": "system", "content": policy}, {"role": "user", "content": "HISTORY"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    start, end = [
        tok.encode(s, add_special_tokens=False) for s in template.split("HISTORY")
    ]
    train, valid = [], []
    for i, line in enumerate(path.read_text().splitlines()):
        r = json.loads(line)
        history = []
        for j, m in enumerate(r["messages"]):
            calls = m.get("tool_calls") or []
            if m["role"] == "assistant" and calls:
                prefix = tok.encode("\n".join(history), add_special_tokens=False)
                # A fixed context budget, preserving the beginning and the recent tool result.
                context = prefix if len(prefix) <= 320 else prefix[:96] + prefix[-224:]
                if compact:
                    context = compact_prefix(r["messages"][:j], tok)
                label = TOOLS.index(calls[0]["name"])
                dest = valid if r["task_id"] in HOLDOUT else train
                dest.append(
                    {
                        "key": f"{i}.{j}",
                        "task": r["task_id"],
                        "x": start + context + end,
                        "y": label,
                    }
                )
            # Append only AFTER emitting the example. Never include a gold tool name
            # from the current message, including its natural language preamble.
            text = m.get("content") or ""
            history.append(
                m["role"]
                + ": "
                + text
                + " ".join(c["name"] + json.dumps(c["arguments"]) for c in calls)
            )
    if {tuple(e["x"]) for e in train} & {tuple(e["x"]) for e in valid}:
        raise ValueError("identical context across splits")
    return train, valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--arm", choices=["sft", "binary", "shaped", "gated"], required=True
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--compact", action="store_true")
    a = parser.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)

    def emit(kind, **kw):
        with (a.out / "router.jsonl").open("a") as f:
            print(json.dumps(dict(kind=kind, **kw)), file=f)
        print(kind, str(kw)[:150], flush=True)

    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    train, valid = build(a.data, tok, a.compact)
    letters = [tok.encode(k, add_special_tokens=False) for k in LETTERS]
    assert all(len(t) == 1 for t in letters)
    ids = torch.tensor([t[0] for t in letters], device="cuda")
    family = torch.tensor([FAMILY.index(f) for f in FAMILY], device="cuda")
    random.Random(a.seed).shuffle(train)
    if a.smoke:
        train = sorted(train, key=lambda e: -len(e["x"]))[:32]
        valid = valid[:16]
    model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda(),
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.0)
    head = model.get_output_embeddings().weight[ids].detach()
    generator = torch.Generator(device="cuda").manual_seed(a.seed)
    emit(
        "config",
        seed=a.seed,
        arm=a.arm,
        compact=a.compact,
        model=Path(a.model).name,
        group=GROUP,
        data_sha=hashlib.sha256(a.data.read_bytes()).hexdigest(),
        smoke=a.smoke,
        train=len(train),
        valid=len(valid),
        majority=Counter(e["y"] for e in train).most_common(1)[0][0],
        init_sha=hashlib.sha256(
            b"".join(p.detach().float().cpu().numpy().tobytes() for p in params)
        ).hexdigest(),
    )

    def forward(batch):
        # Right padding after each decision point cannot affect earlier causal states.
        n = max(len(e["x"]) for e in batch)
        tokens = torch.tensor(
            [e["x"] + [tok.pad_token_id] * (n - len(e["x"])) for e in batch],
            device="cuda",
        )
        last = torch.tensor([len(e["x"]) - 1 for e in batch], device="cuda")
        hidden = (
            model.get_base_model()
            .model(input_ids=tokens, use_cache=False)
            .last_hidden_state
        )
        logits = F.linear(
            hidden[torch.arange(len(batch), device="cuda"), last], head
        ).float()
        return logits, torch.tensor([e["y"] for e in batch], device="cuda")

    @torch.no_grad()
    def evaluate(phase):
        model.eval()
        preds = []
        for i in range(0, len(valid), 16):
            batch = valid[i : i + 16]
            logits, _ = forward(batch)
            for e, p in zip(batch, logits.argmax(-1).tolist(), strict=True):
                preds.append(
                    {
                        "key": e["key"],
                        "task": e["task"],
                        "label": e["y"],
                        "prediction": p,
                        "context": hashlib.sha256(
                            json.dumps(e["x"]).encode()
                        ).hexdigest()[:20],
                    }
                )
        emit(
            phase,
            hits=sum(e["label"] == e["prediction"] for e in preds),
            predictions=preds,
        )
        model.train()

    evaluate("before")
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(train), 16):
        batch = train[i : i + 16]
        t = time.perf_counter()
        stats = {}
        for reuse in range(2):
            opt.zero_grad(set_to_none=True)
            logits, y = forward(batch)
            if a.arm == "sft":
                loss = F.cross_entropy(logits, y)
            else:
                logp = logits.log_softmax(-1)
                if reuse == 0:
                    with torch.no_grad():
                        actions = torch.multinomial(
                            logp.exp(), GROUP, replacement=True, generator=generator
                        )
                        ref = logp.gather(1, actions)
                        correct = (actions == y[:, None]).float()
                        partial = (family[actions] == family[y, None]).float()
                        shaped = (
                            correct if a.arm == "binary" else correct + 0.25 * partial
                        )
                        raw = correct.flatten().tolist()
                        adv = _normalize_rewards(
                            shaped.flatten().tolist(),
                            valid_mask=[1.0] * len(raw),
                            n_samples_per_prompt=GROUP,
                            apply_std=True,
                            outcomes=raw if a.arm == "gated" else None,
                        )
                        adv = torch.tensor(adv, device="cuda").view_as(ref)
                        stats = {
                            "actions": actions.tolist(),
                            "wins": correct.sum(1).tolist(),
                            "active": (adv.abs().sum(1) > 0).tolist(),
                        }
                ratio = (logp.gather(1, actions) - ref).exp()
                loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        torch.cuda.synchronize()
        emit(
            "step",
            step=i // 16,
            keys=[e["key"] for e in batch],
            labels=y.tolist(),
            loss=loss.item(),
            seconds=time.perf_counter() - t,
            allocated=torch.cuda.max_memory_allocated(),
            **stats,
        )
    evaluate("after")
    model.save_pretrained(a.out / "adapter")


if __name__ == "__main__":
    main()
