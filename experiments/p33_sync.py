"""Sparse transport of single-owner GRPO gradients, with ordered FP32 summation.

A learner sends only the rows it owns. Agree on the ownership table first,
then use a rectangular all-gather of height max(groups on one learner).
No lossy conversion, dropped gradient, partial update or stale adapter.
"""


def row_plan(slots, ownership):
    if list(slots) != sorted(set(slots)) or not set(slots) <= set(range(24)):
        raise ValueError("Invalid global slot order")
    index = {}
    width = 0
    for rank, owned in enumerate(ownership):
        if list(owned) != sorted(set(owned)):
            raise ValueError("Invalid local slot order")
        width = max(width, len(owned))
        for row, slot in enumerate(owned):
            if slot in index:
                raise ValueError("Two ranks own the same gradient")
            index[slot] = (rank, row)
    if set(index) != set(slots):
        raise ValueError("Missing or extraneous gradient")
    return width, [rank * width + row for rank, row in (index[k] for k in slots)]


def gather(parts, slots, params):
    import torch
    import torch.distributed as dist

    n = sum(p.numel() for p in params)
    world = dist.get_world_size()
    assert world == 6
    keys = sorted(parts)
    assert all(0 <= i < 24 for i in keys)
    local = torch.tensor(
        [int(i in parts) for i in range(24)], dtype=torch.int32, device=params[0].device
    )
    all_keys = local.new_empty(world * 24)
    dist.all_gather_into_tensor(all_keys, local)
    ownership = [
        [j for j, v in enumerate(row) if v] for row in all_keys.view(world, 24).tolist()
    ]
    height, take = row_plan(slots, ownership)
    result = params[0].new_zeros(n)
    if not height:
        return result, 0
    send = result.new_zeros((height, n))
    for i, k in enumerate(keys):
        assert parts[k].dtype == result.dtype == torch.float32
        send[i].copy_(parts[k])
    recv = result.new_empty((world * height, n))
    dist.all_gather_into_tensor(recv, send)
    for j in take:
        result.add_(recv[j])
    return result, height


def apply_gather(rep, slots):
    parts = getattr(rep, "parts", {})
    flat, _height = gather(parts, slots, rep.params)
    parts.clear()
    return rep.apply_gradient(flat)
