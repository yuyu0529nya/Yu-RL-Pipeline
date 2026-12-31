"""Same left padding, positions, normalization and dense response loss as veRL."""

import torch

from experiments.p27_task import CAP, WIDTH
from tau2_rl_pipeline.policy import token_loss


def backward(rep, group, part=0, parts=1):
    ids, scores = group
    assert len(ids) == len(scores) == 4 and len(set(scores)) > 1
    n = 4 // parts
    sub = slice(part * n, (part + 1) * n)
    local = ids[sub]
    width = WIDTH + CAP
    lens = torch.tensor([len(y) - WIDTH for y in local], device="cuda")
    x = torch.tensor([y + [151643] * (width - len(y)) for y in local], device="cuda")
    h = torch.tensor(scores, dtype=torch.float, device="cuda")
    adv = ((h - h.mean()) / (h.std() + 1e-6))[sub]
    mask = torch.arange(CAP, device="cuda") < lens[:, None]
    attn = torch.cat([x[:, :WIDTH].ne(151643), mask], dim=1).long()
    positions = (attn.cumsum(1) - 1).clamp(min=0)
    # Match veRL positions even on the masked response suffix.
    positions[:, WIDTH:] = attn[:, :WIDTH].sum(1, keepdim=True) + torch.arange(
        CAP, device="cuda"
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = rep.model(
            input_ids=x, attention_mask=attn, position_ids=positions, use_cache=False
        ).logits[:, -(CAP + 1) : -1]
        lp = torch.stack(
            [
                torch.nn.functional.log_softmax(z, dim=-1)
                .gather(-1, y[:, None])
                .squeeze(-1)
                for z, y in zip(logits, x[:, WIDTH:], strict=True)
            ]
        )
        del logits
    loss = ((token_loss(lp, lp.detach(), adv[:, None]) * mask).sum(1) / lens).sum() / 16
    loss.backward()
