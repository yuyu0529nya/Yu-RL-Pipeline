"""Partition whole GRPO groups and compensate for DDP's gradient averaging."""

from contextlib import nullcontext


def windows(count, world, rank, global_groups=6):
    if not 0 <= rank < world or global_groups < 1 or global_groups % world:
        raise ValueError("use an integral number of groups per replica")
    for start in range(0, count, global_groups):
        actual = min(global_groups, count - start)
        # The last global batch may be short. Every rank still enters the
        # same collectives. Inactive slots repeat one group with zero weight.
        yield [
            (start + i if i < actual else start, world / actual if i < actual else 0.0)
            for i in range(rank, global_groups, world)
        ]


def accumulate_tree(model, optimizer, groups):
    """One optimizer step. Synchronize only the final microbatch."""
    import torch

    from .policy import token_loss, tree_log_probs

    for i, (x, old, adv) in enumerate(groups):
        with model.no_sync() if i + 1 < len(groups) else nullcontext():
            loss = token_loss(tree_log_probs(model, x, old.size(1)), old, adv)
            loss.mean().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
