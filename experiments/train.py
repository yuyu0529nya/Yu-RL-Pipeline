"""One fixed-order LoRA epoch. Single GPU or synchronous data parallelism."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import peft
import torch
import torch.distributed as dist
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, set_seed

from tau2_rl_pipeline.projection import backward_ce
from tau2_rl_pipeline.trajectories import partition


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="encoded.json")
    p.add_argument("--mode", choices=["all", "selected", "balanced"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    if world > 1:
        dist.init_process_group(
            "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
        )
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)

    def sync():
        torch.cuda.synchronize()
        if world > 1:
            dist.barrier()
            torch.cuda.synchronize()

    sync()
    set_seed(args.seed)
    data = json.loads(Path(args.data).read_text())
    rows = data["rows"]
    valid_ids = {"3", "9", "18", "27", "38", "48"}
    train = [i for i, r in enumerate(rows) if r["task"] not in valid_ids]
    valid = [i for i, r in enumerate(rows) if r["task"] in valid_ids]
    if not valid or not train or len(train) % args.batch:
        raise ValueError("use ds_114 and a batch size dividing the training set")
    random.Random(args.seed).shuffle(train)
    if args.smoke:
        train = sorted(train, key=lambda i: -len(rows[i]["ids"]))[: args.batch]
        valid = valid[:2]

    def ids(i):
        return torch.tensor(rows[i]["ids"], device="cuda"), torch.tensor(
            rows[i]["pos"], device="cuda"
        )

    model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda(),
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    params = [x for x in model.parameters() if x.requires_grad]
    if world > 1:
        for x in params:
            dist.broadcast(x.data, 0)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)

    def digest():
        h = hashlib.sha256()
        for x in params:
            h.update(x.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()

    def emit(kind, **values):
        with (out / f"rank{rank}.jsonl").open("a") as f:
            print(json.dumps(dict(kind=kind, rank=rank, **values)), file=f)
        if rank == 0:
            print(kind, str(values)[:200], flush=True)

    emit(
        "config",
        mode=args.mode,
        world=world,
        seed=args.seed,
        chunk=args.chunk,
        batch=args.batch,
        model=Path(args.model).name,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        peft=peft.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        trainable=sum(x.numel() for x in params),
        data_sha=data["data_sha"],
        encoded_sha=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        init_sha=digest(),
        smoke=args.smoke,
        devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )

    @torch.no_grad()
    def evaluate(phase):
        model.eval()
        for i in valid[rank::world]:
            n = len(rows[i]["pos"])
            total = backward_ce(model, *ids(i), n, train=False, chunk=args.chunk)
            emit(
                phase,
                index=i,
                task=rows[i]["task"],
                tokens=n,
                nll_sum=total[0].item(),
                correct=int(total[1]),
            )
        model.train()

    evaluate("before")
    # Warm up the actual training path without changing weights or optimizer state.
    warm = train[0]
    backward_ce(
        model,
        *ids(warm),
        len(rows[warm]["pos"]),
        selected=args.mode != "all",
        chunk=args.chunk,
    )
    opt.zero_grad(set_to_none=True)
    sync()
    torch.cuda.reset_peak_memory_stats()
    for step, start in enumerate(range(0, len(train), args.batch)):
        batch = train[start : start + args.batch]
        lens = [len(rows[i]["ids"]) for i in batch]
        pick = partition(lens, world, args.mode == "balanced")[rank]
        local = [batch[j] for j in pick]
        n = sum(len(rows[i]["pos"]) for i in batch)
        sync()
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        total = torch.zeros(2, device="cuda")
        for i in local:
            total += backward_ce(
                model, *ids(i), n, selected=args.mode != "all", chunk=args.chunk
            )
        torch.cuda.synchronize()
        compute = time.perf_counter() - t
        if world > 1:
            # SUM: each rank already divided by the global assistant-token count.
            buf = torch.nn.utils.parameters_to_vector([x.grad for x in params])
            dist.all_reduce(buf)
            torch.nn.utils.vector_to_parameters(buf, [x.grad for x in params])
            dist.all_reduce(total)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sync()
        emit(
            "step",
            step=step,
            batch=batch,
            local=local,
            inputs=sum(lens[j] for j in pick),
            targets=sum(len(rows[i]["pos"]) for i in local),
            compute=compute,
            seconds=time.perf_counter() - t,
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            loss=total[0].item() / n,
            norm=norm.item(),
        )
    evaluate("after")
    emit("done", final_sha=digest())
    if args.save and rank == 0:
        model.save_pretrained(out / "adapter")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
