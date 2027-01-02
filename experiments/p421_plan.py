"""P4-2.1 long-response veRL tuning. No optimizer or dataset changes."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

LOG = Path("long/p421")
OUT = Path("results/p421")
REPORT = OUT / "report"
DEVICES = "0,1,2,3,6,7"
SEEDS = (271000, 271041, 271097)
PILOTS = {173: 80, 283: 140}
# Order balanced across frameworks and seeds. "fast" is the P3-4 main variant.
FORMAL = ("verl_a", "fast_a", "fast_b", "verl_b", "verl_c", "fast_c")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def seal(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Frozen record differs: {path}")
    else:
        with path.open("x") as f:
            json.dump(data, f, sort_keys=True, indent=2)
            f.write("\n")


def make_pilots():
    LOG.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    rows = read("long/p211/271041.json")["train"]
    assert len(rows) == 4800
    for seed, offset in PILOTS.items():
        p = LOG / f"pilot{seed}.json"
        doc = {"train": rows[offset * 24 :] + rows[: offset * 24]}
        if p.exists():
            assert read(p) == doc
        else:
            with p.open("x") as f:
                json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class Config:
    shard: int = 3
    update: int = 4
    logprob: int = 4
    checkpoint: bool = True
    vram: float = 0.42
    packed: bool = False
    fused: str = ""
    batch_tokens: int = 8192
    max_seqs: int = 32
    prefetch: bool = False
    compile_entropy: bool = False
    chunk_entropy: bool = False

    fsdp2: bool = False
    reshard: bool = True

    def record(self):
        values = asdict(self)
        if not self.fsdp2:
            assert self.reshard
            del values["fsdp2"], values["reshard"]
        return values

    def overrides(self):
        assert self.shard in (1, 2, 3, 6)
        assert self.update in (1, 2, 4, 8, 16) and self.logprob in (1, 2, 4, 8, 16)
        assert 0.32 <= self.vram <= 0.65 and self.max_seqs >= 16
        assert self.fused in ("", "torch", "triton")
        values = {
            "actor.fsdp_config.fsdp_size": self.shard,
            "actor.ppo_micro_batch_size_per_gpu": self.update,
            "rollout.log_prob_micro_batch_size_per_gpu": self.logprob,
            "model.enable_gradient_checkpointing": self.checkpoint,
            "rollout.gpu_memory_utilization": self.vram,
            "rollout.max_num_batched_tokens": self.batch_tokens,
            "rollout.max_num_seqs": self.max_seqs,
            "actor.fsdp_config.forward_prefetch": self.prefetch,
            "actor.entropy_from_logits_with_chunking": self.chunk_entropy,
            "actor.use_torch_compile": self.compile_entropy,
            "model.use_remove_padding": self.packed,
            "model.use_fused_kernels": bool(self.fused),
        }
        if self.fsdp2:
            values["actor.strategy"] = "fsdp2"
            values["actor.fsdp_config.strategy"] = "fsdp2"
            values["actor.fsdp_config.reshard_after_forward"] = self.reshard
        if self.packed:
            values["model.override_config.attn_implementation"] = "flash_attention_2"
        if self.fused:
            values["model.fused_kernel_options.impl_backend"] = self.fused
        return [
            "actor_rollout_ref." + k + "=" + str(v).lower() for k, v in values.items()
        ]


FIRST = {
    "s00": Config(),
    "s01": Config(2),
    "s02": Config(2, 8, 8),
    "s03": Config(1, 4, 4, vram=0.38),
    "s04": Config(3, 4, 4, False),
    "s05": Config(2, 4, 8),
}


def command(name, spec, seed, steps):
    folder = str(OUT / name)
    if name.startswith("fast_"):
        assert steps == 24 and seed in SEEDS
        return [
            "bash",
            "experiments/p34_job.sh",
            folder,
            str(seed),
            "24",
            "native",
            "dense",
            "gate+vocab+final",
            "shared+head",
        ]
    if seed in PILOTS:
        path, engine = LOG / f"pilot{seed}.json", seed
    else:
        assert seed in SEEDS
        path, engine = Path(f"long/p211/{seed}.json"), seed - 271000
    args = [
        "bash",
        "experiments/p421_verl.sh",
        folder,
        str(path),
        str(engine),
        str(steps),
    ]
    if spec != Config():
        args += spec.overrides()
    return args


def protocol():
    make_pilots()
    files = [LOG / f"pilot{s}.json" for s in PILOTS]
    files += [Path(f"long/p211/{s}.{ext}") for s in SEEDS for ext in ("json", "order")]
    files += [
        Path("long/p211/mix.json"),
        Path("long/adapter/adapter_model.safetensors"),
    ]
    files += [
        Path("experiments") / f
        for f in (
            "p421_verl.sh",
            "run_verl_long.sh",
            "p34_job.sh",
            "p34_yu.py",
            "p32_yu.py",
            "p27_data.py",
            "p27_task.py",
            "r2_seed.py",
        )
    ]
    data = dict(
        devices=DEVICES,
        seeds=list(SEEDS),
        steps=24,
        width=1536,
        cap=1280,
        prompts=24,
        replies=4,
        temp=1,
        lr=8e-5,
        min_lr_ratio=0.25,
        model="Qwen2.5-7B-Instruct",
        precision="bf16",
        rank=8,
        alpha=16,
        first={k: v.record() for k, v in FIRST.items()},
        pilots="Only training rows from 271041, rotated 80/140 batches. Engine seeds 173/283. Three steps to screen, five to re-rank finalists.",
        selection="Top three valid distinct configurations by pooled response tokens per training second, retain stock as a control. Fresh five-step confirmation. Choose best confirmation throughput before formal jobs. Reject corrupt, non-finite, incomplete or aborted runs.",
        formal=list(FORMAL),
        primary="Pooled response tokens / complete job second across all three seeds; also report loop throughput, step P95, effective groups, GPU hours, memory and busy time. No quality noninferiority conclusion from 24 steps.",
        files={str(p): sha(p) for p in files},
    )
    seal(REPORT / "protocol.json", data)


if __name__ == "__main__":
    protocol()
