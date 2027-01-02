"""AReaL's FSDP PPO actor and SGLang workflow with a fixed on-policy task stream.

Adapt the supplied adapter and LR schedule. Use native rollout_batch for a strict
version barrier. Report this as an AReaL API integration with synchronous steps.
"""

import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from areal.api.alloc_mode import AllocationMode
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.api.io_struct import FinetuneSpec, WeightUpdateMeta
from areal.engine.ppo.actor import FSDPPPOActor
from areal.engine.sglang_remote import RemoteSGLangEngine
from areal.utils import seeding
from areal.utils.data import tensor_container_to
from areal.workflow.rlvr import RLVRWorkflow
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from experiments.p27_task import fields, reward
from experiments.p211_route import rate
from experiments.p421_plan import read
from experiments.p423_plan import SOURCE
from experiments.p423_publish import publish_paused
from experiments.p423_reward import item, score


class MatchedActor(FSDPPPOActor):
    def _apply_peft_wrapper(self):
        super()._apply_peft_wrapper()
        initial = load_file("long/adapter/adapter_model.safetensors", device="cpu")
        set_peft_model_state_dict(self.model, initial)
        obs = get_peft_model_state_dict(self.model)
        assert len(obs) == 112 and obs.keys() == initial.keys()
        assert all(
            torch.equal(obs[k].detach().cpu().float(), v) for k, v in initial.items()
        )
        assert (
            sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            == 2523136
        )


class TaskWorkflow(RLVRWorkflow):
    async def arun_episode(self, engine, data):
        result = await super().arun_episode(engine, data)
        assert len(result["rewards"]) == 4
        result["slot"] = torch.full((4,), data["slot"], dtype=torch.int64)
        return result


def make_workflow(config, t):
    return TaskWorkflow(
        reward_fn=score,
        gconfig=config.gconfig,
        tokenizer=t,
        get_input_ids_fn=lambda x, *args: x,
        data_extract_prompt_fn=lambda data: data["ids"],
    )


def ordered(batch, step, rows, t, out):
    slot = batch.pop("slot").reshape(-1)
    assert len(slot) == 96
    order = torch.argsort(slot, stable=True)
    assert slot[order].tolist() == [24 * step + i // 4 for i in range(96)]
    batch = {k: v[order] for k, v in batch.items()}
    mask = batch["loss_mask"].bool()
    assert (batch["versions"][mask] == step).all()
    assert (batch["attention_mask"][mask]).all()
    with (out / "scores.jsonl").open("a") as f:
        for i in range(96):
            j = 24 * step + i // 4
            word = batch["input_ids"][i]
            prefix = word[batch["attention_mask"][i] & (~mask[i])].tolist()
            reply = word[mask[i]].tolist()
            assert prefix == rows[j]["x"] and 0 < len(reply) <= 1280
            stats = fields(
                t.decode(reply, skip_special_tokens=True), rows[j]["gold"], t
            )
            assert float(batch["rewards"][i]) == reward(stats)
            print(
                json.dumps([step * 96 + i, j, stats, reply], separators=(",", ":")),
                file=f,
            )
    return batch


def main():
    config, _ = load_expr_config(sys.argv[1:], GRPOConfig)
    out = Path(os.environ["P423_RUN"])
    n = int(os.environ["P423_STEPS"])
    assert n in (2, 24)
    assert os.environ["CUDA_VISIBLE_DEVICES"].split(",") == ["3", "6", "7"]
    rank = int(os.environ["RANK"])
    seeding.set_random_seed(config.seed, key=f"trainer{rank}")
    strategy = AllocationMode.from_str(config.allocation_mode).train
    assert strategy.world_size == strategy.data_parallel_size == 3
    actor = MatchedActor(config=config.actor)
    actor.create_process_group(parallel_strategy=strategy)
    rollout = RemoteSGLangEngine(config.rollout)
    rollout.initialize(train_data_parallel_size=1)
    ft = FinetuneSpec(total_train_epochs=1, dataset_size=n * 24, train_batch_size=24)
    actor.initialize(None, ft)
    meta = WeightUpdateMeta.from_disk(
        config.saver.experiment_name,
        config.saver.trial_name,
        config.saver.fileroot,
        use_lora=True,
        clear_checkpoint_after_load=False,
    )
    actor.connect_engine(rollout, meta)
    t = actor.tokenizer
    rows = read(config.train_dataset.path)["train"]

    workflow = make_workflow(config, t)
    split = runpy.run_path(str(SOURCE / "examples/lora/gsm8k_grpo_lora.py"))[
        "bcast_and_split_from_rank0"
    ]
    seen = []

    def audit_step(opt, args, kwargs):
        group = opt.param_groups[0]
        assert len(opt.param_groups) == 1 and group["weight_decay"] == 0
        assert tuple(group["betas"]) == (0.9, 0.999)
        assert any(p.grad is not None for p in group["params"] if p.requires_grad)
        seen.append(group["lr"])

    handle = actor.optimizer.register_step_pre_hook(audit_step)

    def barrier():
        torch.cuda.synchronize()
        dist.barrier(group=actor.cpu_group)

    def publish(k):
        publish_paused(actor, rollout, meta, k, rank)
        if rank == 0:
            root = Path(meta.path)
            if k in (0, 20, n):
                folder = out / f"v{k}"
                folder.mkdir()
                for name in ("adapter_model.safetensors", "adapter_config.json"):
                    shutil.copyfile(root / name, folder / name)
            with (out / "publish.jsonl").open("a") as f:
                print(json.dumps([k, time.monotonic_ns(), seen[-1:]]), file=f)
        barrier()
        rollout.resume()

    publish(0)
    for step in range(n):
        assert actor.get_version() == rollout.get_version() == step
        tic = time.monotonic()
        batch = None
        if rank == 0:
            data = [item(rows, j) for j in range(step * 24, (step + 1) * 24)]
            batch = rollout.rollout_batch(data, workflow=workflow)
            batch = ordered(batch, step, rows, t, out)
            batch = tensor_container_to(batch, actor.device)
        batch = split(batch, granularity=4)
        barrier()
        generated = time.monotonic()
        batch["prox_logp"] = actor.compute_logp(batch)
        actor.compute_advantages(batch)
        for group in actor.optimizer.param_groups:
            group["lr"] = rate(step, n)
        actor.ppo_update(batch)
        assert len(seen) == step + 1 and seen[step] == rate(step, n)
        barrier()
        trained = time.monotonic()
        publish(step + 1)
        if rank == 0:
            print(
                "P423_STEP",
                step + 1,
                generated - tic,
                trained - generated,
                time.monotonic() - tic,
                flush=True,
            )
    handle.remove()
    version = actor.get_version()
    assert version == rollout.get_version() == len(seen) == n
    rollout.destroy()
    actor.destroy()
    with (out / f"rank{rank}.done").open("x") as f:
        json.dump(dict(rank=rank, version=version, updates=len(seen)), f)


if __name__ == "__main__":
    main()
