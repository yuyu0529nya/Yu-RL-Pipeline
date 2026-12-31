"""Shard one GRPO group by response. Keep one owner of the exact LoRA weight gradient."""

import time
from datetime import timedelta

import torch
import torch.distributed as dist

from tau2_rl_pipeline.policy import token_loss


def initialize(rep):
    from experiments.p25_route import TEAMS

    # Device-bound NCCL splits require *all* parent ranks, including nonmembers.
    rep._tail_groups = {}
    for ranks in TEAMS:
        pg = dist.new_group(list(ranks), backend="nccl", timeout=timedelta(seconds=100))
        if rep.rank in ranks:
            rep._tail_groups[ranks] = pg
    dist.barrier()


class OrderedGrad:
    """Compute dW = dY.T @ X with the same BF16 operands and row order as B=4.

    Adding four rounded BF16 dW values loses low bits. Gather the saved linear
    operands instead. Input gradients and frozen layers stay local to a response.
    """

    def __init__(self, rep, ranks):
        assert (
            list(ranks) == sorted(set(ranks))
            and rep.rank in ranks
            and len(ranks) in (2, 4)
        )
        self.rep = rep
        self.owner = ranks[0]
        self.mine = self.owner == rep.rank
        self.ranks = tuple(ranks)
        self.group = rep._tail_groups[self.ranks]
        self.grads = {}
        self.tickets = set()
        self.handles = []
        self.bytes = 0

    def gather(self, t):
        t = t.detach().reshape(-1, t.shape[-1]).contiguous()
        assert t.dtype == torch.bfloat16
        n = len(self.ranks)
        self.bytes += t.nbytes * (n - 1)
        buf = t.new_empty((t.shape[0] * n, t.shape[1])) if self.mine else None
        pieces = list(buf.chunk(n)) if self.mine else None
        dist.gather(t, gather_list=pieces, dst=self.owner, group=self.group)
        return buf

    def hook(self, mod, args, y):
        if not torch.is_grad_enabled() or not y.requires_grad:
            return
        x = args[0].detach().to(torch.bfloat16)
        weight = mod.weight

        def save(dy):
            assert id(weight) not in self.tickets
            self.tickets.add(id(weight))
            rows = self.gather(x)
            delta = self.gather(dy)
            if self.mine:
                from experiments.p25_precision import reduced

                # The operands are full size again. Use the same reduction mode
                # as the original four-row training backward, especially LoRA-B.
                with reduced(True):
                    self.grads[id(weight)] = torch.mm(delta.T, rows).to(weight.dtype)

        y.register_hook(save)

    def __enter__(self):
        for module in self.rep.model.modules():
            if isinstance(module, torch.nn.Linear) and module.weight.requires_grad:
                assert module.bias is None and 8 in module.weight.shape
                self.handles.append(module.register_forward_hook(self.hook))
        assert len(self.handles) == 112
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    def flat(self):
        assert len(self.tickets) == 112
        if self.mine:
            return torch.cat([self.grads[id(w)].flatten() for w in self.rep.params])
        return None


def loss_shard(rep, group, idx, num):
    ids, scores = group
    cap = rep.response_limit
    width = 768 + cap
    assert len(scores) == len(ids) == 4 and 0 < sum(scores) < 4
    count = 4 // num
    rows = slice(idx * count, (idx + 1) * count)
    local = ids[rows]
    lens = torch.tensor([len(y) - 768 for y in local], device="cuda")
    x = torch.tensor([y + [151643] * (width - len(y)) for y in local], device="cuda")
    reward = torch.tensor(scores, device="cuda", dtype=torch.float)
    adv = ((reward - reward.mean()) / (reward.std() + 1e-6))[rows]
    mask = torch.arange(cap, device="cuda") < lens[:, None]
    # Preserve the explicit SDPA mask for a full-length shard when any other
    # row is padded. Qwen2 otherwise switches to the implicit causal kernel.
    attn = (torch.arange(width, device="cuda") < 768 + lens[:, None]).long()
    if all(len(y) == width for y in local) and any(len(y) < width for y in ids):
        attn = {
            "full_attention": torch.ones(
                (count, 1, width, width), dtype=torch.bool, device="cuda"
            ).tril_()
        }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = rep.model(
            input_ids=x,
            attention_mask=attn,
            position_ids=torch.arange(width, device="cuda").expand(count, -1),
            use_cache=False,
            logits_to_keep=0,
        ).logits[:, -(cap + 1) : -1, :]
        lp = torch.stack(
            [
                torch.nn.functional.log_softmax(z, dim=-1)
                .gather(-1, lab[:, None])
                .squeeze(-1)
                for z, lab in zip(logits, x[:, 768:], strict=True)
            ]
        )
        del logits
    loss = ((token_loss(lp, lp.detach(), adv[:, None]) * mask).sum(1) / lens).sum() / 16
    loss.backward()


def split(rep, step, group, ranks):
    assert step == rep.version and rep.native_dense and not rep.answer_head
    start = time.perf_counter()
    rep.optim.zero_grad(set_to_none=True)
    from experiments.p25_precision import match_shape

    with match_shape(rep), OrderedGrad(rep, ranks) as collector:
        loss_shard(rep, group, ranks.index(rep.rank), len(ranks))
    flat = collector.flat()
    torch.cuda.synchronize()
    return (
        flat,
        [start, time.perf_counter(), int(rep.rank == ranks[0])],
        collector.bytes,
    )
