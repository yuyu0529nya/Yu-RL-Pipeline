"""Memory-bounded exact teacher forcing with a frozen output projection."""

import torch
import torch.nn.functional as F


def backward_ce(
    model, tokens, positions, denominator, *, selected=True, chunk=1024, train=True
):
    """Compute one trajectory sum. Backpropagate loss / global target count.

    positions index hidden states, NOT labels. Accumulate dL/dhidden for disjoint
    tiles and backpropagate through the transformer once. No head LoRA supported.
    """
    if chunk < 1 or denominator < 1 or positions.numel() == 0:
        raise ValueError("positive tile and nonempty targets required")
    head = model.get_output_embeddings()
    if any(p.requires_grad for p in head.parameters()):
        raise ValueError("output projection must be frozen")
    hidden = (
        model.get_base_model()
        .model(input_ids=tokens[None, :], use_cache=False)
        .last_hidden_state[0]
    )
    labels = tokens[positions + 1]
    if selected:
        hidden = hidden.index_select(0, positions)
    else:
        labels = torch.full_like(tokens, -100).scatter_(0, positions, labels)
    leaf = hidden.detach().requires_grad_(train)
    totals = torch.zeros(2, device=tokens.device)
    for start in range(0, len(leaf), chunk):
        sl = slice(start, start + chunk)
        logits = head(leaf[sl]).float()
        loss = F.cross_entropy(logits, labels[sl], reduction="sum")
        totals[0] += loss.detach()
        if train:
            (loss / denominator).backward()
        else:
            totals[1] += (logits.argmax(-1) == labels[sl]).sum()
        del logits, loss
    if train:
        hidden.backward(leaf.grad)
    return totals
