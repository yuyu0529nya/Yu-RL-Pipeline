"""vLLM rollout and versioned PEFT transport for the slime v0.2.0 FSDP loop."""

import functools
import hashlib
import json
import operator
import os
import shutil
import time
from argparse import Namespace
from pathlib import Path

import ray
import torch
import torch.distributed as dist
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from experiments.long_data import exact


def config():
    args = Namespace(
        hf_checkpoint=os.environ["MODEL"],
        adapter=str(Path("long/adapter").resolve()),
        out=os.environ["SLIME_OUT"],
        train_backend="fsdp",
        num_gpus_per_node=6,
        actor_num_nodes=1,
        actor_num_gpus_per_node=6,
        rollout_num_gpus=6,
        rollout_num_gpus_per_engine=1,
        train_env_vars={},
        train_memory_margin_bytes=0,
        distributed_backend="nccl",
        distributed_timeout_minutes=10,
        context_parallel_size=1,
        colocate=True,
        offload_rollout=False,
        offload_train=False,
        use_critic=False,
        kl_coef=0.0,
        use_kl_loss=False,
        entropy_coef=0.0,
        use_tis=False,
        eps_clip=0.2,
        eps_clip_high=0.2,
        clip_grad=1.0,
        advantage_estimator="grpo",
        rewards_normalization=True,
        grpo_std_normalization=True,
        use_rollout_logprobs=False,
        true_on_policy_mode=False,
        calculate_per_token_loss=False,
        gradient_checkpointing=True,
        attn_implementation="sdpa",
        optimizer="adam",
        lr=1e-5,
        weight_decay=0.0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        max_tokens_per_gpu=4096,
        seed=42,
        rollout_seed=0,
        rollout_temperature=1.0,
        rollout_batch_size=24,
        n_samples_per_prompt=4,
        micro_batch_size=int(os.getenv("SLIME_MICRO", "4")),
        engine_sleep=os.getenv("SLIME_SLEEP") == "1",
        global_batch_size=96,
        num_rollout=int(os.getenv("SLIME_STEPS", "8")),
        graphs=os.getenv("SLIME_GRAPHS") == "1",
        gpu_fraction=float(os.getenv("SLIME_GPU_FRACTION", "0.46")),
        start_rollout_id=0,
        rollout_global_dataset=False,
        buffer_filter_path=None,
        reward_key=None,
        rollout_function_path="experiments.long_slime.generate",
        eval_function_path="experiments.long_slime.generate",
        custom_reward_post_process_path=None,
        sglang_router_ip=None,
        sglang_router_port=None,
        sglang_speculative_algorithm=None,
        ref_update_interval=None,
        save_interval=None,
        eval_interval=None,
        load=None,
        save=None,
        multimodal_keys=None,
        load_debug_rollout_data=None,
        save_debug_rollout_data=None,
        save_debug_train_data=None,
        log_level="INFO",
        balance_abs_threshold=None,
        log_reward_category=None,
    )
    for key in [
        "debug_train_only",
        "debug_rollout_only",
        "use_routing_replay",
        "use_fault_tolerance",
        "use_wandb",
        "use_tensorboard",
        "wandb_always_use_train_step",
        "check_weight_update_equal",
        "ci_test",
        "enable_weights_backuper",
        "use_dynamic_batch_size",
        "use_pytorch_profiler",
        "record_memory_history",
        "balance_data",
        "log_passrate",
        "fsdp_cpu_offload",
    ]:
        setattr(args, key, False)
    (Path(args.out) / "config.json").write_text(json.dumps(vars(args), indent=2))
    return args


class RolloutEngine:
    def __init__(self, args):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
        self.tok = AutoTokenizer.from_pretrained(args.hf_checkpoint)
        self.sleep_after_rollout = getattr(args, "engine_sleep", False)
        self.sleeping = False
        self.llm = LLM(
            enable_sleep_mode=self.sleep_after_rollout,
            model=args.hf_checkpoint,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=768 + getattr(args, "response_limit", 256),
            max_num_seqs=32,
            gpu_memory_utilization=getattr(args, "gpu_fraction", 0.46),
            enable_lora=True,
            max_lora_rank=8,
            max_loras=1,
            enable_prefix_caching=True,
            enforce_eager=not getattr(args, "graphs", False),
            enable_chunked_prefill=True,
            max_num_batched_tokens=8192,
            disable_log_stats=True,
            load_format="safetensors",
            seed=getattr(args, "engine_seed", 0),
        )
        self.params = SamplingParams(
            n=1,
            logprobs=0,
            repetition_penalty=1.0,
            detokenize=False,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=256,
        )
        self.version = -1

    def ready(self):
        return os.environ["CUDA_VISIBLE_DEVICES"]

    def publish(self, version, path):
        from vllm.lora.request import LoRARequest

        assert version == self.version + 1
        if self.sleeping:
            self.llm.wake_up()
            self.sleeping = False
        self.llm.reset_prefix_cache()
        if self.version >= 0:
            self.llm.llm_engine.remove_lora(self.version + 1)
        self.adapter = LoRARequest(str(version + 1), version + 1, path)
        self.llm.llm_engine.add_lora(self.adapter)
        self.version = version
        return version

    def greedy(self, version, rows):
        from vllm import SamplingParams

        assert self.version == version
        outputs = self.llm.generate(
            [{"prompt_token_ids": r["x"]} for r in rows],
            SamplingParams(temperature=0.0, max_tokens=256, detokenize=False),
            use_tqdm=False,
            lora_request=self.adapter,
        )
        ids = [list(r.outputs[0].token_ids) for r in outputs]
        return list(
            zip(self.tok.batch_decode(ids, skip_special_tokens=True), map(len, ids))
        )

    def run(self, version, rows, timed=False):
        assert self.version == version
        queries = [{"prompt_token_ids": r["x"]} for r in rows for _ in range(4)]
        start = time.perf_counter()
        results = self.llm.generate(
            queries, self.params, use_tqdm=False, lora_request=self.adapter
        )
        end = time.perf_counter()
        ids = [list(r.outputs[0].token_ids) for r in results]
        probs = [
            [d[t].logprob for t, d in zip(seq, r.outputs[0].logprobs)]
            for seq, r in zip(ids, results)
        ]
        answers = list(
            zip(ids, self.tok.batch_decode(ids, skip_special_tokens=True), probs)
        )
        if self.sleep_after_rollout:
            self.llm.sleep(level=1)
            self.sleeping = True
        return (answers, start, end) if timed else answers


Engine = ray.remote(num_cpus=0.5, num_gpus=0.5)(RolloutEngine)


def engines(args, pg):
    group, order = pg
    pool = [
        Engine.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=group, placement_group_bundle_index=i
            )
        ).remote(args)
        for i in order[:6]
    ]
    assert len(set(ray.get([e.ready.remote() for e in pool]))) == 6
    return pool


def generate(args, rollout_id, data_source, evaluation):
    from slime.utils.types import Sample

    rows = json.loads(Path(os.environ["LONG_ROWS"]).read_text())["train"][
        24 * rollout_id : 24 * (rollout_id + 1)
    ]
    outputs = ray.get(
        [
            e.run.remote(rollout_id, rows[i * 4 : i * 4 + 4])
            for i, e in enumerate(data_source.engines)
        ]
    )
    samples = []
    with open(args.out + "/scores.jsonl", "a") as f:
        for i, (ids, text, probs) in enumerate(
            functools.reduce(operator.iadd, outputs, [])
        ):
            row = rows[i // 4]
            index = rollout_id * 24 + i // 4
            hit = exact(text, row["gold"])
            entry = [index, hit, len(ids)]
            if args.num_rollout == 24:
                entry.append(ids)
            print(json.dumps(entry), file=f)
            samples.append(
                Sample(
                    index=index * 4 + i % 4,
                    group_index=index,
                    tokens=row["x"] + ids,
                    response=text,
                    response_length=len(ids),
                    reward=float(hit),
                    rollout_log_probs=probs,
                    status=Sample.Status.TRUNCATED
                    if len(ids) == 256
                    else Sample.Status.COMPLETED,
                )
            )
    assert len(samples) == 96
    return samples


class Publish:
    def __init__(self, args, model):
        self.args, self.model, self.version = args, model, 0

    def connect_rollout_engines(self, engines, lock):
        self.pool = engines

    def update_weights(self):
        from safetensors.torch import load_file, save_file

        weights = {}
        for key, value in self.model.named_parameters():
            if value.requires_grad:
                full = value.detach().full_tensor()
                if not dist.get_rank():
                    weights[key.replace(".default.", ".")] = full.cpu().contiguous()
        v = self.version
        if dist.get_rank() == 0:
            path = Path(self.args.out) / f"v{v}"
            path.mkdir()
            base = Path(self.args.adapter)
            if v == 0:
                original = load_file(base / "adapter_model.safetensors")
                assert weights.keys() == original.keys()
                assert all(torch.equal(weights[k], original[k]) for k in original)
            shutil.copy(base / "adapter_config.json", path)
            save_file(
                weights, path / "adapter_model.safetensors", metadata={"format": "pt"}
            )
            digest = hashlib.sha256(
                (path / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            assert (
                ray.get([e.publish.remote(v, str(path)) for e in self.pool]) == [v] * 6
            )
            with open(self.args.out + "/weights.txt", "a") as f:
                print(v, digest, file=f)
        dist.barrier()
        self.version += 1
