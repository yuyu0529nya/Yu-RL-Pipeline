"""Group-relative clipped policy updates on equal-length completions."""

import torch


def advantages(rewards):
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)


def token_loss(logp, old, adv):
    ratio = (logp - old).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)


def response_log_probs(model, x, r, selected):
    logits = model(
        input_ids=x, use_cache=False, logits_to_keep=r + 1 if selected else 0
    ).logits
    return (
        logits[:, -r - 1 : -1]
        .float()
        .log_softmax(-1)
        .gather(-1, x[:, -r:, None])
        .squeeze(-1)
    )


def tree_inputs(x, r, dtype):
    """One prefix with independent branches. The final target needs no input."""
    n, total = x.shape
    length = total - r
    if (
        length < 1
        or r < 1
        or not torch.equal(x[:, :length], x[:1, :length].expand(n, -1))
    ):
        raise ValueError(
            "tree attention requires identical, nonempty unpadded prefixes"
        )
    ids = torch.cat((x[0, :length], x[:, length:-1].reshape(-1)))
    idx = torch.arange(ids.numel(), device=x.device)
    branches = (idx - length).clamp_min(0) // max(1, r - 1)
    positions = torch.where(idx < length, idx, idx - branches * (r - 1))
    visible = (idx[None, :] <= idx[:, None]) & (
        (idx[None, :] < length) | (branches[:, None] == branches[None, :])
    )
    mask = torch.zeros(visible.shape, dtype=dtype, device=x.device).masked_fill_(
        ~visible, -torch.inf
    )
    return ids[None], positions[None], mask[None, None]


def tree_log_probs(model, x, r):
    ids, pos, mask = tree_inputs(x, r, model.get_input_embeddings().weight.dtype)
    # First response token in each branch uses the same prefix prediction.
    out = model(
        input_ids=ids,
        position_ids=pos,
        attention_mask=mask,
        use_cache=False,
        logits_to_keep=1 + x.size(0) * (r - 1),
    )
    lp = out.logits[0].float().log_softmax(-1)
    first = lp[0].gather(0, x[:, -r])
    rest = lp[1:].gather(1, x[:, x.size(1) - r + 1 :].reshape(-1, 1))
    return torch.cat((first[:, None], rest.reshape(x.size(0), r - 1)), dim=1)


def update(model, optimizer, micro, mode):
    if mode not in ("full", "selected", "tree"):
        raise ValueError(mode)

    def step(x, old, adv):
        for ids, lp, a in zip(x.split(micro), old.split(micro), adv.split(micro)):
            if mode == "tree":
                new = tree_log_probs(model, ids, old.size(1))
            else:
                new = response_log_probs(model, ids, old.size(1), mode == "selected")
            (token_loss(new, lp, a).sum() / old.numel()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return step
