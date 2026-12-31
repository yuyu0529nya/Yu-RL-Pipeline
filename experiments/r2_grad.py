"""Replay real HSDP batches through the online learner. Compare all adapter gradients."""

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from peft import PeftModel
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from experiments import p0_shards as shards
from experiments.framework_export import score
from experiments.long_live import TrainingReplica
from experiments.long_report import records
from experiments.p0_grad import compare

ROOT = Path("results/r2")


def check(seq, stop):
    ends = {151643, 151645}
    if stop:
        ends.add(151658)
    assert 1 <= len(seq) <= 256 and not (ends & set(seq[:-1]))
    assert len(seq) == 256 or seq[-1] in ends


def verify(k, batch, labels, train, tok, order, close):
    x = batch["input_ids"]
    mask = batch["response_mask"]
    assert torch.equal(x[:, 768:], batch["responses"]) and x.shape == (96, 1024)
    assert torch.equal(mask, batch["attention_mask"][:, 768:])
    assert torch.equal(mask, torch.arange(256)[None, :] < mask.sum(1, keepdim=True))
    h = torch.tensor([z[1] for z in labels], dtype=torch.float).reshape(24, 4)
    expected = ((h - h.mean(1, keepdim=True)) / (h.std(1, keepdim=True) + 1e-6)).view(
        96, 1
    ) * mask
    assert torch.allclose(expected, batch["advantages"], atol=1e-6)
    counts = [0, 0]
    for j, n in enumerate(mask.sum(1).tolist()):
        slot, hit, text = labels[j]
        assert slot == (k - 1) * 24 + j // 4
        row = train[order[slot]]
        assert x[j, :768].tolist() == row["x"]
        seq = x[j, 768 : 768 + n].tolist()
        check(seq, close)
        assert all(v == 151643 for v in x[j, 768 + n :].tolist())
        actual = tok.decode(seq, skip_special_tokens=True)
        assert actual == text and score(actual, row["gold"]) == hit
        counts[0] += seq[-1] == 151658
        counts[1] += n
    return counts


def reference(replica, groups):
    """Weighted direct GRPO gradient at ratio=1, retaining zero-reward groups."""
    replica.optim.zero_grad(set_to_none=True)
    for ids, hits, w in groups:
        x = torch.tensor([s + [151643] * (1024 - len(s)) for s in ids], device="cuda")
        lens = torch.tensor([len(s) - 768 for s in ids], device="cuda")
        reward = torch.tensor(hits, device="cuda", dtype=torch.float)
        adv = (reward - reward.mean()) / (reward.std() + 1e-6)
        pos = torch.arange(1024, device="cuda")[None, :].expand(4, -1)
        full = pos < 768 + lens[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = replica.model(
                input_ids=x,
                attention_mask=full.long(),
                position_ids=pos,
                use_cache=False,
            ).logits[:, -257:-1]
            lp = torch.stack(
                [
                    torch.nn.functional.log_softmax(z, dim=-1)
                    .gather(-1, lab[:, None])
                    .squeeze(-1)
                    for z, lab in zip(logits, x[:, 768:])
                ]
            )
            del logits
        loss = (-lp * adv[:, None] * full[:, 768:]).sum(1) / lens
        (loss.sum() * (w / 16)).backward()
        del lp, loss


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 6
    base = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL"], dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    base.to(torch.bfloat16)
    base.enable_input_require_grads()
    model = (
        PeftModel.from_pretrained(base, str(shards.BASE), is_trainable=True)
        .cuda()
        .train()
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    named = {
        k.replace(".default.", "."): p
        for k, p in model.named_parameters()
        if p.requires_grad
    }
    assert sum(p.numel() for p in named.values()) == 2523136
    rep = TrainingReplica.__new__(TrainingReplica)
    rep.model = model
    rep.native_dense = True
    rep.answer_head = False
    rep.optim = torch.optim.AdamW(named.values(), lr=1e-5)
    train = json.loads(Path("results/long/rows.json").read_text())["train"]
    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    for arm in os.environ["R2_GRAD"].split():
        d = ROOT / arm
        native = arm in ("A", "B")
        if native:
            shards.DUMP = Path(f"long/r2/{arm}-shards")
            samples = records(d / "scores.jsonl")
            order = json.loads(Path("long/r2/24-271000.order").read_text())
        else:
            samples = records(d / "steps.jsonl")
        keys = sorted(named) if native else list(named)
        if not rank:
            out = (d / "gradient.jsonl").open("x")
        for k in range(1, 25) if native else range(9, 33):
            rep.version = k - 1
            if native:
                pre, g, batch = shards.join(k, "pre")
                target = torch.cat([g[n].flatten() for n in keys])
                labels = samples[96 * (k - 1) : 96 * k]
                if not rank:
                    counts = verify(k, batch, labels, train, tok, order, arm == "B")
                    if k == 1:
                        assert shards.fingerprint(pre) == shards.fingerprint(
                            load_file(shards.BASE / shards.KEY)
                        )
                    if k == 24:
                        post = shards.join(k, "post")[0]
                        official = load_file(
                            d / "global_step_24/actor/lora_adapter" / shards.KEY
                        )
                        assert shards.fingerprint(post) == shards.fingerprint(official)
            else:
                pre = load_file(d / f"v{k - 1}" / shards.KEY)
                target = torch.load(
                    d / f"g{k}.pt", map_location="cpu", weights_only=True
                )
                counts = [None, None]
            assert pre.keys() == named.keys() and target.norm() < 1
            with torch.no_grad():
                for key, p in named.items():
                    p.copy_(pre[key])
            groups = []
            for j in range(4 * rank, 4 * rank + 4):
                if native:
                    sl = slice(4 * j, 4 * j + 4)
                    hits = [l[1] for l in labels[sl]]
                    if sum(hits) in (0, 4):
                        continue
                    sizes = batch["response_mask"][sl].sum(1).tolist()
                    ids = [
                        batch["input_ids"][4 * j + t, : 768 + n].tolist()
                        for t, n in enumerate(sizes)
                    ]
                    groups.append((ids, hits))
                else:
                    r = samples[k - 1]
                    idx, hits, seqs, _ = r["samples"][j]
                    ids = [train[idx]["x"] + y for y in seqs]
                    groups.append(
                        (ids, hits, r["design"][j][2] if "design" in r else 1.0)
                    )
            if native:
                rep.backward(k - 1, groups)
            else:
                reference(rep, groups)
            flat = torch.cat(
                [
                    (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                    for p in (named[n] for n in keys)
                ]
            )
            dist.all_reduce(flat)
            flat.div_(6)
            if not rank:
                info = compare(target, flat.cpu())
                result = {
                    "arm": arm,
                    "step": k,
                    "target": target.double().norm().item(),
                    "closed_at_end": counts[0],
                    "tokens": counts[1],
                    **info,
                }
                print(json.dumps(result), file=out, flush=True)
                print("CHECK", arm, k, info["cos"], info["rel"], flush=True)
        if not rank:
            out.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
