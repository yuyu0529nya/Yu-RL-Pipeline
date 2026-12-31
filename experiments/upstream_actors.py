"""Pinned actor updates on a shared HF or DDP model. No Ray cluster or remote engines."""

from __future__ import annotations

import ast
import hashlib
import inspect
import logging
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.nn.functional
import torch.nn.functional as F

from experiments.actor_data import K

VERL = "ec53e7a8b88e2b9dbdca40af07fd84b1e1b735cdf75378ab284383640b44f5bf"
SLIME = {
    "backends/fsdp_utils/actor.py": "3b9725e3df4c1f588c260b75c5357a74bf2923157cf4fb7c819af58bdd5d1fca",
    "backends/fsdp_utils/data_packing.py": "1bbb82a3c13c9ebd629cc29a516b58e07534c64cbd324b7a0eb37eeabaef454d",
    "utils/tracking_utils.py": "515517fcfecaa29ac3207ec0ca40787c648d80546b5a89a33bb3484ad1efb06a",
    "utils/ppo_utils.py": "667be3abc4319ac51947fb398bf7f4ad515843ee79f9c8f2496b37417ad3a9cd",
}


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Wrong upstream revision: {path}")
    return raw


def slime_class():
    # Import only the original functions reachable at CP=1, without the
    # Ray worker constructor, ring_flash_attn or SGLang weight transport.
    root = Path(find_spec("slime").origin).parent
    env = {"torch": torch, "dist": dist, "F": F, "logger": logging.getLogger("slime")}
    for file, names in [
        ("utils/ppo_utils.py", ["compute_policy_loss", "compute_approx_kl"]),
        ("utils/tracking_utils.py", ["log"]),
        ("backends/fsdp_utils/data_packing.py", ["unpack_sequences"]),
        (
            "backends/fsdp_utils/actor.py",
            [
                "selective_log_softmax_raw",
                "gather_log_probs_packed",
                "get_logprob_and_entropy_with_cp",
                "sum_of_sample_mean",
                "_get_model_inputs_args",
                "_train_step",
            ],
        ),
    ]:
        path = root / file
        tree = ast.parse(checked(path, SLIME[file]))
        methods = [
            n
            for cls in tree.body
            if isinstance(cls, ast.ClassDef) and cls.name == "FSDPTrainRayActor"
            for n in cls.body
        ]
        functions = [
            n
            for n in tree.body + methods
            if isinstance(n, ast.FunctionDef) and n.name in names
        ]
        assert len(names) == len(functions)
        exec(  # noqa: S102 - only SHA-256 pinned upstream functions
            compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), env
        )
        if "log" in names:
            env["tracking_utils"] = SimpleNamespace(log=env["log"])
    return type(
        "SlimeStep", (), {k: env[k] for k in ("_get_model_inputs_args", "_train_step")}
    )


class RectangularSDPA(torch.nn.Module):
    """Convert equal-length packed IO to a batch for isolated HF attention."""

    def __init__(self, model, micro):
        super().__init__()
        self.model = model
        self.micro = micro

    def forward(self, input_ids, position_ids, attention_mask):
        assert attention_mask is None
        y = self.model(
            input_ids=input_ids.view(self.micro, -1),
            position_ids=position_ids.view(self.micro, -1),
        )
        return SimpleNamespace(logits=y.logits.flatten(0, 1).unsqueeze(0))


def slime_update(model, optimizer, micro):
    if micro not in (1, K):
        raise ValueError(micro)
    actor = slime_class()()
    actor.model = model if micro == 1 else RectangularSDPA(model, micro)
    actor.optimizer = optimizer
    actor.cp_rank = actor.global_step = 0
    actor.cp_size = 1
    actor.dp_size = dist.get_world_size()
    actor.cp_group = actor.dp_group = dist.group.WORLD
    actor.args = SimpleNamespace(
        rollout_temperature=1.0,
        true_on_policy_mode=True,
        use_rollout_logprobs=True,
        advantage_estimator="grpo",
        eps_clip=0.2,
        eps_clip_high=0.2,
        use_tis=False,
        calculate_per_token_loss=False,
        entropy_coef=0.0,
        use_kl_loss=False,
        global_batch_size=K * actor.dp_size,
        clip_grad=1.0,
        use_wandb=False,
        use_tensorboard=False,
    )

    def step(x, old, adv, response_mask=None):
        width = old.size(1)
        mask = torch.ones_like(old) if response_mask is None else response_mask
        if response_mask is not None and (x[:, -1] == 0).any():
            raise ValueError("upstream unpacker treats final zero as padding")
        metrics = {}
        positions = torch.arange(x.size(1), device=x.device)
        if micro == K:
            batch = {
                "tokens": x.flatten(),
                "position_ids": positions.repeat(K),
                "cu_seqlens": torch.arange(K + 1) * x.size(1),
                "response_lengths": [width] * K,
                "advantages": adv.flatten(),
                "rollout_log_probs": old.flatten(),
                "loss_masks": mask.flatten(),
            }
            actor._train_step(batch, metrics, 0, [1])
            return
        for j in range(K):
            batch = {
                "tokens": x[j],
                "position_ids": positions,
                "cu_seqlens": torch.tensor([0, x.size(1)]),
                "response_lengths": [width],
                "advantages": adv[j],
                "rollout_log_probs": old[j],
                "loss_masks": mask[j],
            }
            actor._train_step(batch, metrics, j, [K])

    return step


def verl_update(model, optimizer, micro):
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    checked(Path(inspect.getfile(DataParallelPPOActor)), VERL)
    cfg = OmegaConf.create(
        {
            "ulysses_sequence_parallel_size": 1,
            "entropy_from_logits_with_chunking": False,
            "use_torch_compile": False,
            "fsdp_config": {"dtype": "bfloat16"},
            "ppo_mini_batch_size": K,
            "ppo_micro_batch_size_per_gpu": micro,
            "ppo_epochs": 1,
            "use_dynamic_bsz": False,
            "use_rollout_log_probs": True,
            "entropy_coeff": 0.0,
            "use_kl_loss": False,
            "loss_agg_mode": "seq-mean-token-mean",
            "policy_loss": {"loss_mode": "vanilla"},
            "grad_clip": 1.0,
            "clip_ratio": 0.2,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
        }
    )
    actor = DataParallelPPOActor(cfg, model, optimizer)

    def step(x, old, adv, response_mask=None):
        width = old.size(1)
        attention = torch.ones_like(x)
        if response_mask is None:
            response_mask = torch.ones_like(old)
        else:
            attention[:, -width:] = response_mask
        data = DataProto.from_dict(
            tensors={
                "input_ids": x,
                "responses": x[:, -width:],
                "position_ids": torch.arange(x.size(1), device=x.device).expand_as(x),
                "attention_mask": attention,
                "response_mask": response_mask,
                "old_log_probs": old,
                "advantages": adv,
            },
            meta_info={"temperature": 1.0},
        )
        actor.update_policy(data)

    return step
