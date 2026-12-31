"""Paired-completion gradient replay starting at the observed native policy."""

import json
import os

import torch
import torch.distributed as dist
from peft import PeftModel
from transformers import AutoModelForCausalLM

from experiments.p0_shards import BASE, PROBES, ROOT, join
from tau2_rl_pipeline.policy import token_loss
from tau2_rl_pipeline.ragged import trie_log_probs


def compare(u, v):
    a, b = u.double(), v.double()
    na, nb = a.norm().item(), b.norm().item()
    if not na:
        assert not nb
        return {"norm": 0, "cos": None, "rel": None, "max_abs": 0}
    return {
        "norm": nb,
        "cos": (a @ b).item() / (na * nb) if nb else 0,
        "rel": (a - b).norm().item() / na,
        "max_abs": (a - b).abs().max().item(),
    }


def run():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 6
    base = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL"], dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    matched = bool(os.getenv("P0_MATCH"))
    if matched:
        base.to(torch.bfloat16)
        base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(BASE), is_trainable=True).cuda().train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    named = {
        k.replace(".default.", "."): p
        for k, p in model.named_parameters()
        if p.requires_grad
    }
    keys = sorted(named)
    assert sum(p.numel() for p in named.values()) == 2523136
    if rank == 0:
        fout = (ROOT / ("matched.jsonl" if matched else "gradients.jsonl")).open("x")
    for k in PROBES:
        pre, g, batch = join(k, "pre")
        assert pre.keys() == named.keys()
        with torch.no_grad():
            for name, p in named.items():
                p.copy_(pre[name])
        target = torch.cat([g[n].flatten() for n in keys])
        result = {
            "step": k,
            "native_norm": target.norm().item(),
            "mixed": int(batch["advantages"][::4, 0].ne(0).sum()),
        }
        probes = {}
        for mode in ["tree", "aligned", "dense"]:
            model.zero_grad(set_to_none=True)
            for start in range(rank * 16, rank * 16 + 16, 4):
                sl = slice(start, start + 4)
                if not batch["advantages"][sl].ne(0).any():
                    continue
                x = batch["input_ids"][sl].cuda()
                mask = batch["response_mask"][sl].cuda()
                adv = batch["advantages"][sl].cuda()
                lens = mask.sum(1)
                assert torch.equal(adv, adv[:, :1] * mask)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if mode == "tree":
                        lp = trie_log_probs(model, x, lens.tolist(), 256)
                    else:
                        full = batch["attention_mask"][sl].cuda()
                        logits = model(
                            input_ids=x,
                            attention_mask=full,
                            position_ids=torch.arange(1024, device=x.device).expand(
                                4, -1
                            )
                            if matched
                            else (full.cumsum(1) - 1).clamp_min(0),
                            use_cache=False,
                            logits_to_keep=257 if mode == "aligned" else 0,
                        ).logits[:, -257:-1, :]
                        lp = torch.stack(
                            [
                                torch.nn.functional.log_softmax(z, dim=-1)
                                .gather(-1, lab[:, None])
                                .squeeze(-1)
                                for z, lab in zip(logits, x[:, 768:])
                            ]
                        )
                        del logits
                scale = 1 if mode == "tree" else 6
                loss = (
                    (token_loss(lp, lp.detach(), adv) * mask).sum(1) / lens
                ).sum() / (96 // scale)
                loss.backward()
                del loss, lp
            flat = torch.cat(
                [
                    (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                    for p in (named[n] for n in keys)
                ]
            )
            dist.all_reduce(flat)
            if mode != "tree":
                flat.div_(6)
            if rank == 0:
                probes[mode] = flat.cpu()
                result[mode] = compare(target, probes[mode])
        if rank == 0:
            result["tree_vs_dense"] = compare(probes["dense"], probes["tree"])
            result["aligned_vs_dense"] = compare(probes["dense"], probes["aligned"])
            print(json.dumps(result), file=fout, flush=True)
            print(
                "P0",
                k,
                result["mixed"],
                [(m, result[m]["cos"], result[m]["rel"]) for m in probes],
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    run()
