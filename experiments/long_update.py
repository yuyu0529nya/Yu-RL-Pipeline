"""Specialized on-policy update for the six-worker Qwen LoRA experiment."""

import math

import torch
import torch.distributed as dist

from tau2_rl_pipeline.policy import token_loss
from tau2_rl_pipeline.ragged import trie_log_probs


def regroup(batch):
    # One global group of four stays together. Exchange only IDs, lengths and
    # advantages, then balance FSDP call counts with zero-weight groups.
    ids, mask, adv = (batch[k] for k in ("input_ids", "response_mask", "advantages"))
    assert ids.shape == (16, 1024) and mask.shape == adv.shape == (16, 256)
    assert (mask == (torch.arange(256) < mask.sum(1, keepdim=True))).all()
    assert torch.equal(adv, adv[:, :1] * mask)
    assert (ids.reshape(4, 4, -1)[:, :, :768] == ids[::4, None, :768]).all()

    def gather(t):
        local = t.cuda().contiguous()
        buf = torch.empty((96, *t.shape[1:]), device="cuda", dtype=t.dtype)
        dist.all_gather_into_tensor(buf, local)
        return buf.view(24, 4, -1)

    groups = gather(torch.cat((ids, mask.sum(1, keepdim=True)), 1))
    scores = gather(adv[:, :1])
    live = scores.ne(0).any(dim=(1, 2)).nonzero().flatten().tolist()
    work = []
    for j in range(dist.get_rank(), len(live), 6):
        i = live[j]
        work.append((groups[i], scores[i]))
    if len(work) < max(1, math.ceil(len(live) / 6)):
        work.append((groups[0], torch.zeros_like(scores[0])))
    return work, len(live)


def update(actor, data):
    cfg = actor.config
    assert dist.get_world_size() == 6 and data.meta_info["temperature"] == 1
    assert cfg.ppo_mini_batch_size == 16 and cfg.ppo_epochs == 1
    assert cfg.loss_agg_mode == "seq-mean-token-mean" and cfg.entropy_coeff == 0
    assert not cfg.use_kl_loss and not cfg.get("use_rollout_log_probs", False)
    assert cfg.policy_loss.loss_mode == "vanilla" and actor.scaler is None
    actor.actor_module.train()
    actor.actor_optimizer.zero_grad()
    work, n = regroup(data.batch)
    total = 0.0
    for group, adv in work:
        lengths = group[:, -1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = trie_log_probs(
                actor.actor_module, group[:, :-1].contiguous(), lengths.tolist(), 256
            )
        mask = torch.arange(256, device="cuda") < lengths[:, None]
        # FSDP averages six ranks. Preserve the original denominator, also
        # when filtering groups or inserting dummy backward calls.
        loss = ((token_loss(lp, lp.detach(), adv) * mask).sum(1) / lengths).sum() / 16
        loss.backward()
        total += loss.detach().item()
    norm = actor._optimizer_step().item()
    actor.actor_optimizer.zero_grad()
    if not math.isfinite(norm):
        raise ValueError("nonfinite gradient")
    return {
        "actor/grad_norm": [norm],
        "actor/pg_loss": [total],
        "yu/mixed": [n],
        "yu/backwards_per_rank": [len(work)],
    }
