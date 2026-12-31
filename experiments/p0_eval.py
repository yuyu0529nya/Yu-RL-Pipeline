"""Score all saved policies using a common held-out set and one inference stack."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.framework_export import score
from experiments.p0_plan import EVAL, ROOT
from experiments.tool_calls import END


def policies(mode):
    if mode.endswith("_more"):
        for k in EVAL[1:]:
            yield "projected", k, ROOT / "projected" / f"v{k}"
        return
    yield "initial", 0, Path("long/adapter")
    for k in EVAL[1:]:
        yield "verl", k, Path(f"long/p0/verl-{k}")
        for arm in os.getenv("P0_ARMS", "uniform priority corrected").split():
            yield arm, k, ROOT / arm / f"v{k}"


def greedy(rows):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    model = LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.62,
        max_model_len=1024,
        max_num_batched_tokens=8192,
        max_num_seqs=64,
        enable_lora=True,
        max_lora_rank=8,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        seed=0,
        disable_log_stats=True,
        load_format="safetensors",
    )
    tok = model.get_tokenizer()

    def infer(version, path):
        model.reset_prefix_cache()
        if version > 1:
            model.llm_engine.remove_lora(version - 1)
        req = LoRARequest(str(version), version, str(path.resolve()))
        model.llm_engine.add_lora(req)
        answers = model.generate(
            [{"prompt_token_ids": r["x"]} for r in rows],
            SamplingParams(temperature=0.0, max_tokens=256, detokenize=False),
            lora_request=req,
            use_tqdm=False,
        )
        results = []
        for row, ans in zip(rows, answers, strict=True):
            ids = ans.outputs[0].token_ids
            text = tok.decode(ids, skip_special_tokens=True)
            results.append(
                [
                    score(text, row["gold"]),
                    len(ids),
                    int(END in text),
                    hashlib.sha256(text.encode()).hexdigest(),
                ]
            )
        return results

    return infer


def nll(rows):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    model = (
        PeftModel.from_pretrained(
            AutoModelForCausalLM.from_pretrained(
                os.environ["MODEL"], dtype=torch.bfloat16, attn_implementation="sdpa"
            ),
            "long/adapter",
            is_trainable=True,
        )
        .cuda()
        .eval()
    )
    params = {
        k.replace(".default.", "."): p
        for k, p in model.named_parameters()
        if p.requires_grad
    }

    @torch.inference_mode()
    def infer(version, path):
        weights = load_file(path / "adapter_model.safetensors")
        assert params.keys() == weights.keys()
        for k, p in params.items():
            p.copy_(weights[k])
        out = []
        for pos in range(0, len(rows), 8):
            block = rows[pos : pos + 8]
            width = max(len(r["y"]) for r in block)
            x = torch.tensor(
                [r["x"] + r["y"] + [151643] * (width - len(r["y"])) for r in block],
                device="cuda",
            )
            logits = model(x, logits_to_keep=width + 1, use_cache=False).logits[:, :-1]
            loss = torch.nn.functional.cross_entropy(
                logits.float().transpose(1, 2), x[:, 768:], reduction="none"
            )
            out.extend([float(l[: len(r["y"])].mean()) for r, l in zip(block, loss)])
            del logits
        return out

    return infer


def worker(mode, rank):
    bank = Path("long/p0/eval_bank.json")
    assert (
        hashlib.sha256(bank.read_bytes()).hexdigest()
        == json.loads((ROOT / "bank.json").read_text())["sha256"]
    )
    rows = json.loads(bank.read_text())[rank::6]
    infer = (greedy if mode.startswith("greedy") else nll)(rows)
    with (ROOT / mode / f"rank{rank}.jsonl").open("x") as f:
        for v, (arm, k, p) in enumerate(policies(mode), 1):
            out = infer(v, p)
            assert len(out) == len(rows)
            print(json.dumps([arm, k, out]), file=f, flush=True)
            if not rank:
                print("P0", mode, arm, k, flush=True)


def main(mode):
    gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(gpus)) == len(gpus) == 6
    (ROOT / mode).mkdir()
    children = [
        subprocess.Popen(
            [sys.executable, "-u", "-m", "experiments.p0_eval", mode, str(i)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=g),
        )
        for i, g in enumerate(gpus)
    ]
    codes = [c.wait() for c in children]
    assert not any(codes), codes


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        worker(sys.argv[1], int(sys.argv[2]))
