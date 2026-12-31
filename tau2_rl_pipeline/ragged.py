"""One shared causal prefix, right-padded inputs, unpadded independent branches."""

import torch


def packed_tree(x, lengths, width, dtype):
    """Return tokens, positions and a 4-D SDPA mask for only the live positions."""
    prefix = x.size(1) - width
    if (
        prefix < 1
        or len(lengths) != x.size(0)
        or not all(0 < n <= width for n in lengths)
    ):
        raise ValueError("nonempty prefix and branches required")
    if not torch.equal(x[:, :prefix], x[:1, :prefix].expand(x.size(0), -1)):
        raise ValueError("all branches must share their full prefix")
    ids = torch.cat(
        [x[0, :prefix]] + [x[j, prefix : prefix + n - 1] for j, n in enumerate(lengths)]
    )
    # Every branch has its own positions and can attend to the common prefix.
    idx = torch.arange(ids.numel(), device=x.device)
    ends = torch.tensor([n - 1 for n in lengths], device=x.device).cumsum(0)
    group = torch.bucketize(idx - prefix, ends, right=True)
    offsets = torch.cat([ends.new_zeros(1), ends])
    pos = idx - offsets[group]
    visible = (idx[None, :] <= idx[:, None]) & (
        (idx[None, :] < prefix) | (group[:, None] == group[None, :])
    )
    mask = torch.zeros(visible.shape, dtype=dtype, device=x.device).masked_fill_(
        ~visible, -torch.inf
    )
    return ids[None], pos[None], mask[None, None]


def packed_log_probs(model, x, lengths, width):
    """Keep the shared first prediction once. Never normalize over padding."""
    dtype = model.get_input_embeddings().weight.dtype
    ids, pos, mask = packed_tree(x, lengths, width, dtype)
    count = sum(lengths) - len(lengths)
    out = model(
        input_ids=ids,
        position_ids=pos,
        attention_mask=mask,
        use_cache=False,
        logits_to_keep=1 + count,
    )
    lp = out.logits[0].float().log_softmax(-1)
    first = lp[0].gather(0, x[:, -width])
    targets = torch.cat(
        [
            x[j, x.size(1) - width + 1 : x.size(1) - width + n]
            for j, n in enumerate(lengths)
        ]
    )
    rest = lp[1:].gather(1, targets[:, None]).flatten()
    rows = []
    i = 0
    for j, n in enumerate(lengths):
        rows.append(
            torch.cat([first[j : j + 1], rest[i : i + n - 1], lp.new_zeros(width - n)])
        )
        i += n - 1
    return torch.stack(rows)


def trie_layout(answers):
    """Merge only identical token histories. Node zero predicts the first token."""
    children = {}
    nodes, depths, parents = [], [], []
    ancestors = [[]]
    for answer in answers:
        if not answer:
            raise ValueError("empty answer")
        node = 0
        source = []
        for t in answer[:-1]:
            source.append(node)
            key = (node, t)
            if key not in children:
                child = len(nodes) + 1
                children[key] = child
                nodes.append(t)
                depths.append(len(ancestors[node]))
                ancestors.append(ancestors[node] + [child])
            node = children[key]
        parents.append(source + [node])
    return nodes, depths, ancestors, parents


def trie_log_probs(model, x, lengths, width):
    """Score every target, reducing duplicate LM head rows and attention work."""
    prefix = x.size(1) - width
    if (
        prefix < 1
        or len(lengths) != x.size(0)
        or not all(0 < n <= width for n in lengths)
    ):
        raise ValueError("invalid branch length")
    if not torch.equal(x[:, :prefix], x[:1, :prefix].expand(x.size(0), -1)):
        raise ValueError("prefix mismatch")
    # Include the synchronization, construction and upload in benchmark timing.
    rows = x[:, prefix:].tolist()
    nodes, depths, paths, parents = trie_layout([r[:n] for r, n in zip(rows, lengths)])
    ids = torch.cat([x[0, :prefix], x.new_tensor(nodes)])
    pos = torch.cat(
        [torch.arange(prefix, device=x.device), prefix + x.new_tensor(depths)]
    )
    valid = torch.ones(
        (ids.numel(), ids.numel()), device=x.device, dtype=torch.bool
    ).tril_()
    suffix = valid[prefix:, prefix:]
    suffix.zero_()
    if nodes:
        indices = [(i, j - 1) for i, path in enumerate(paths[1:]) for j in path]
        i, j = x.new_tensor(indices).unbind(1)
        suffix[i, j] = True
    mask = torch.zeros_like(valid, dtype=model.get_input_embeddings().weight.dtype)
    mask.masked_fill_(~valid, -torch.inf)
    out = model(
        input_ids=ids[None],
        position_ids=pos[None],
        attention_mask=mask[None, None],
        use_cache=False,
        logits_to_keep=len(nodes) + 1,
    )
    lp = out.logits[0].float().log_softmax(-1)
    parent = x.new_tensor([p + [-1] * (width - len(p)) for p in parents])
    return lp[parent.clamp_min(0), x[:, prefix:]].masked_fill(parent < 0, 0)
