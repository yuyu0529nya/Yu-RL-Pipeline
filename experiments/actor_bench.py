"""Replay the very same on-device data, resetting weights and AdamW per arm."""

import gc
import hashlib
import json
import tempfile
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from experiments.actor_data import K, L, R, arguments, digest, load_model, prompts
from experiments.upstream_actors import slime_update, verl_update
from tau2_rl_pipeline import policy


def inputs(a):
    tape = json.loads((a.out / "tape.json").read_text())
    assert tape["adapter"] == digest(a.adapter / "adapter_model.safetensors")
    train, valid = prompts(a, AutoTokenizer.from_pretrained(a.model))
    groups = []
    for i, v in enumerate(tape["samples"]):
        prefix = train[i][2]
        assert (
            v["prompt_hash"] == hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
        )
        if 0 < sum(v["reward"]) < K:
            x = torch.tensor([prefix + ids for ids in v["tokens"]], device="cuda")
            assert x.size() == (K, L + R) and (x[:, -1] != 0).all()
            adv = policy.advantages(
                torch.tensor(v["reward"], device="cuda", dtype=torch.float32)
            )
            groups.append(
                (x, torch.tensor(v["old"], device="cuda"), adv[:, None].expand(K, R))
            )
    return groups, valid


def make_step(arm, model, params):
    opt = torch.optim.AdamW(params, lr=1e-6, weight_decay=0.0)
    name, n = arm.split("-")
    if name == "verl":
        step = verl_update(model, opt, int(n))
    elif name == "slime":
        step = slime_update(model, opt, int(n))
    else:
        step = policy.update(model, opt, int(n), name)
    return step, opt


@torch.no_grad()
def heldout(model, valid, tok):
    model.eval()
    ids = torch.tensor([v[2] for v in valid], device="cuda")
    predictions = []
    for x in ids.split(16):
        cache = None
        outputs = []
        for _ in range(R):
            y = model(
                input_ids=x, use_cache=True, past_key_values=cache, logits_to_keep=1
            )
            cache = y.past_key_values
            x = y.logits[:, -1].argmax(-1, keepdim=True)
            outputs.append(x)
        predictions.extend(
            tok.batch_decode(torch.cat(outputs, 1), clean_up_tokenization_spaces=False)
        )
    model.train()
    return [
        int('"' in text and text.split('"')[0] == v[3])
        for v, text in zip(valid, predictions)
    ]


def run(a):
    groups, valid = inputs(a)
    if a.smoke:
        groups = groups[:2]
    model = load_model(a).train()
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]

    def reset():
        with torch.no_grad():
            for p, v in zip(params, initial):
                p.copy_(v)
                p.grad = None

    def call(step, group):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            step(*group)
        torch.cuda.synchronize()

    tok = AutoTokenizer.from_pretrained(a.model)
    if a.smoke:
        valid = valid[:8]
    before = heldout(model, valid, tok)
    ref = {}
    arms = a.arms.split(",")
    assert arms[0] == "full-1" and groups
    with (a.out / (a.label + ".jsonl")).open("x") as f:
        for rep in range(a.reps):
            for arm in arms:
                print("start", arm, rep, flush=True)
                reset()
                step, opt = make_step(arm, model, params)
                if rep == 0:

                    def capture(*args, arm=arm):
                        ref[arm] = (
                            torch.cat([p.grad.flatten() for p in params])
                            .detach()
                            .cpu()
                            .double()
                        )

                    h = opt.register_step_pre_hook(capture)
                for group in groups[:2]:
                    call(step, group)
                    if rep == 0:
                        h.remove()
                reset()
                del step, opt
                gc.collect()
                step, opt = make_step(arm, model, params)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for group in groups:
                    start = time.perf_counter()
                    call(step, group)
                    times.append(time.perf_counter() - start)
                peak = torch.cuda.max_memory_allocated() / 2**20
                delta = (
                    torch.cat(
                        [(p.detach() - v).flatten() for p, v in zip(params, initial)]
                    )
                    .cpu()
                    .double()
                )
                if rep == 0 and arm == "full-1":
                    ref["delta"] = delta
                cos = torch.nn.functional.cosine_similarity
                report = {
                    "arm": arm,
                    "rep": rep,
                    "seconds": times,
                    "peak_mib": peak,
                    "grad_norm": ref[arm].norm().item(),
                    "grad_cos": cos(ref[arm], ref["full-1"], dim=0).item(),
                    "delta_cos": cos(delta, ref["delta"], dim=0).item(),
                    "delta_norm": delta.norm().item(),
                    "tape_sha": digest(a.out / "tape.json"),
                    "gpu": torch.cuda.get_device_name(),
                }
                if rep == 0:
                    report.update(before=before, after=heldout(model, valid, tok))
                print(
                    arm,
                    sum(times),
                    peak,
                    report["grad_cos"],
                    report["delta_cos"],
                    flush=True,
                )
                print(json.dumps(report), file=f, flush=True)
                del step, opt, delta
            shift = (len(arms) + 2) // 3
            arms = arms[shift:] + arms[:shift]


if __name__ == "__main__":
    p = arguments()
    p.add_argument(
        "--arms", default="full-1,verl-1,slime-1,selected-1,verl-4,selected-4,tree-4"
    )
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--label", required=True)
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group(
            "nccl", init_method="file://" + tmp + "/store", world_size=1, rank=0
        )
        try:
            run(p.parse_args())
        finally:
            dist.destroy_process_group()
