"""Replicated LoRA actors and six independent rollout engines, no stale weights."""

import hashlib
import json
import os
import socket
import sys
import time
from argparse import Namespace
from pathlib import Path

import ray
import torch
import torch.distributed as dist
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from experiments.long_data import exact
from experiments.long_slime import engines
from tau2_rl_pipeline.policy import token_loss
from tau2_rl_pipeline.ragged import trie_log_probs


class TrainingReplica:
    def __init__(self, rank, url, args, shared=None):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        assert torch.cuda.device_count() == 1
        torch.cuda.set_device(0)
        dist.init_process_group(
            "nccl",
            init_method=url,
            rank=rank,
            world_size=getattr(args, "world", 6),
            device_id=torch.device("cuda", 0),
        )
        self.rank = rank
        self.audit_grad = getattr(args, "audit_grad", False)
        self.out = Path(args.out)
        base = AutoModelForCausalLM.from_pretrained(
            args.hf_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.response_limit = getattr(args, "response_limit", 256)
        self.answer_head = getattr(args, "answer_head", False)
        self.native_dense = getattr(args, "native_dense", False)
        if self.native_dense:
            # Match the native actor's buffer conversion before PEFT initialization.
            base.to(torch.bfloat16)
            base.enable_input_require_grads()
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
        if shared is not None:
            from experiments.p1_share import bind

            self.shared_refs, self.shared_bytes = bind(model, shared)
        self.model = model.cuda().train()
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        assert sum(p.numel() for p in self.params) == 2523136
        self.optim = torch.optim.AdamW(self.params, lr=1e-5, weight_decay=0.0)
        self.version = 0

    def ready(self):
        return os.environ["CUDA_VISIBLE_DEVICES"]

    def backward(self, step, groups, reset=True):
        assert step == self.version
        if reset:
            self.optim.zero_grad(set_to_none=True)
        start = time.perf_counter()
        for ids, scores, *weight in groups:
            lens = [len(s) - 768 for s in ids]
            cap = self.response_limit
            assert len(lens) == 4 and min(lens) > 0 and max(lens) <= cap
            width = 768 + cap
            x = torch.tensor(
                [s + [151643] * (width - len(s)) for s in ids], device="cuda"
            )
            reward = torch.tensor(scores, device="cuda", dtype=torch.float)
            adv = (reward - reward.mean()) / (reward.std() + 1e-6)
            lengths = torch.tensor(lens, device="cuda")
            mask = torch.arange(cap, device="cuda") < lengths[:, None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if self.native_dense:
                    full = (
                        torch.arange(width, device=x.device)[None, :]
                        < 768 + lengths[:, None]
                    ).long()
                    logits = self.model(
                        input_ids=x,
                        attention_mask=full,
                        position_ids=torch.arange(width, device=x.device).expand(4, -1),
                        use_cache=False,
                        logits_to_keep=cap + 1 if self.answer_head else 0,
                    ).logits[:, -(cap + 1) : -1, :]
                    lp = torch.stack(
                        [
                            torch.nn.functional.log_softmax(z, dim=-1)
                            .gather(-1, lab[:, None])
                            .squeeze(-1)
                            for z, lab in zip(logits, x[:, 768:])
                        ]
                    )
                    del logits
                else:
                    lp = trie_log_probs(self.model, x, lens, cap)
            # Local /16 then global /6 reproduces the native gradient scaling order.
            scale = 6 if self.native_dense else 1
            loss = (
                (token_loss(lp, lp.detach(), adv[:, None]) * mask).sum(1) / lengths
            ).sum() / (96 // scale)
            if weight:
                assert len(weight) == 1 and 0 < weight[0] <= 2
                loss = loss * weight[0]
            loss.backward()
        torch.cuda.synchronize()
        return [start, time.perf_counter(), len(groups)]

    def flat_gradient(self):
        return torch.cat(
            [
                (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                for p in self.params
            ]
        )

    def reduce(self):
        flat = self.flat_gradient()
        dist.all_reduce(flat)
        return self.apply_gradient(flat)

    def apply_gradient(self, flat):
        if self.native_dense:
            flat.div_(6)
        for p, g in zip(self.params, flat.split([p.numel() for p in self.params])):
            p.grad = g.view_as(p)
        norm = torch.nn.utils.clip_grad_norm_(
            self.params, 1.0, error_if_nonfinite=True
        ).item()
        if self.audit_grad and not self.rank and 8 <= self.version < 32:
            torch.save(flat.detach().cpu(), self.out / f"g{self.version + 1}.pt")
        self.optim.step()
        self.version += 1
        path = self.out / f"v{self.version}"
        if not self.rank:
            self.model.save_pretrained(path, save_embedding_layers=False)
        torch.cuda.synchronize()
        return norm, hashlib.sha256(
            torch.cat([p.detach().flatten() for p in self.params])
            .float()
            .cpu()
            .numpy()
            .tobytes()
        ).hexdigest()


Trainer = ray.remote(num_gpus=0.5, num_cpus=0.5)(TrainingReplica)


def main(out, mode):
    assert mode in ("stream", "serial")
    args = Namespace(
        out=str(out),
        hf_checkpoint=os.environ["MODEL"],
        adapter=str(Path("long/adapter").resolve()),
    )
    rows = json.loads((out.parent / "rows.json").read_text())["train"]
    ray.init(
        address="local",
        num_cpus=32,
        num_gpus=6,
        include_dashboard=False,
        object_store_memory=4294967296,
    )
    pg = placement_group([{"GPU": 1, "CPU": 1} for _ in range(6)], strategy="PACK")
    ray.get(pg.ready())
    rollouts = engines(args, (pg, list(range(6))))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    trainers = [
        Trainer.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=i
            )
        ).remote(i, url, args)
        for i in range(6)
    ]
    devices = ray.get([t.ready.remote() for t in trainers])
    assert devices == ray.get([e.ready.remote() for e in rollouts])
    assert ray.get([e.publish.remote(0, args.adapter) for e in rollouts]) == [0] * 6
    for step in range(8):
        start = time.perf_counter()
        batch = rows[24 * step : 24 * (step + 1)]
        pending = {
            e.run.remote(step, batch[i * 4 : i * 4 + 4], True): i
            for i, e in enumerate(rollouts)
        }
        intervals = [None] * 6
        tasks = {}
        rewards = {}
        # Every rank owns four groups. Serial and stream differ only in the
        # dependency on the slowest generator, never in the reduction order.
        if mode == "serial":
            ray.wait(list(pending), num_returns=6)
        while pending:
            ready, _ = ray.wait(list(pending))
            ref = ready[0]
            rank = pending.pop(ref)
            replies, a, b = ray.get(ref)
            intervals[rank] = [a - start, b - start]
            assert len(replies) == 16
            groups = []
            for j in range(4):
                i = rank * 4 + j
                row = batch[i]
                seqs = replies[4 * j : 4 * (j + 1)]
                scores = [exact(text, row["gold"]) for _, text, _ in seqs]
                rewards[i] = [
                    [
                        24 * step + i,
                        h,
                        len(ids),
                        hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        hashlib.sha256(text.encode()).hexdigest(),
                    ]
                    for h, (ids, text, _) in zip(scores, seqs)
                ]
                if 0 < sum(scores) < 4:
                    groups.append(([row["x"] + ids for ids, _, _ in seqs], scores))
            tasks[rank] = trainers[rank].backward.remote(step, groups)
        generated = time.perf_counter()
        traces = ray.get([tasks[r] for r in range(6)])
        trained = time.perf_counter()
        states = ray.get([t.reduce.remote() for t in trainers])
        assert len(set(states)) == 1
        reduced = time.perf_counter()
        path = str(out / f"v{step + 1}")
        assert (
            ray.get([e.publish.remote(step + 1, path) for e in rollouts])
            == [step + 1] * 6
        )
        end = time.perf_counter()
        record = {
            "step": step + 1,
            "seconds": end - start,
            "mode": mode,
            "grad": states[0][0],
            "weights": states[0][1],
            "gen": generated - start,
            "tail": trained - generated,
            "reduce": reduced - trained,
            "publish": end - reduced,
            "generations": intervals,
            "backwards": [[a - start, b - start, n] for a, b, n in traces],
        }
        with (out / "scores.jsonl").open("a") as f:
            for i in range(24):
                for score in rewards[i]:
                    print(json.dumps(score), file=f)
        with (out / "steps.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        print("YU_STEP", step + 1, record["seconds"], record["grad"], flush=True)
    if os.getenv("LONG_EVAL"):
        from experiments.long_eval import evaluate

        paths = [("initial", Path(args.adapter))]
        paths.extend(
            (arm, out.parent / arm / "v8") for arm in os.environ["LONG_EVAL"].split(",")
        )
        evaluate(rollouts, out.parent, paths)
    ray.shutdown()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
