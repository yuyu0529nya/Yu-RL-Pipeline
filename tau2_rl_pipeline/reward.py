"""Reward shaping for tau2-bench rollouts.

Entry point: `--custom-reward-post-process-path reward.tau2_reward_post_process`
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from typing import TYPE_CHECKING

import torch

from tau2_rl_pipeline.env import (
    PartialScoreWeights,
    compute_partial_score_from_reward_info,
    parse_reward_info,
)

if TYPE_CHECKING:
    from slime.utils.types import Sample


CURRICULUM_SOLVED_THRESHOLD = 0.75
CURRICULUM_HARD_THRESHOLD = 0.25


class _Curriculum:
    """Process-local curriculum tracker.

    Note: In distributed Ray settings, each worker maintains its own tracker
    instance. This is a best-effort heuristic; disable via TAU2_USE_CURRICULUM=0
    for fully deterministic behavior across workers.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._attempts: dict[tuple, int] = defaultdict(int)
        self._successes: dict[tuple, int] = defaultdict(int)

    def enabled(self) -> bool:
        return os.environ.get("TAU2_USE_CURRICULUM", "1") == "1"

    def min_attempts(self) -> int:
        return int(os.environ.get("TAU2_CURRICULUM_MIN_ATTEMPTS", "5"))

    def solved_weight(self) -> float:
        return float(os.environ.get("TAU2_CURRICULUM_SOLVED_WEIGHT", "0.1"))

    def hard_weight(self) -> float:
        return float(os.environ.get("TAU2_CURRICULUM_HARD_WEIGHT", "0.5"))

    def score_batch(self, keys, outcomes, valid):
        """Use only previous batches. Reordering a GRPO group cannot change its weights."""
        if not self.enabled():
            return [float(v) for v in valid]
        with self._lock:
            weights = [
                self._weight(k) if v else 0.0 for k, v in zip(keys, valid, strict=True)
            ]
            for k, y, v in zip(keys, outcomes, valid, strict=True):
                if k is not None and v:
                    self._attempts[k] += 1
                    self._successes[k] += int(y >= 1.0)
            return weights

    def _weight(self, key):
        attempts = self._attempts.get(key, 0)
        if not attempts or attempts < self.min_attempts():
            return 1.0
        rate = self._successes.get(key, 0) / attempts
        if rate > CURRICULUM_SOLVED_THRESHOLD:
            return self.solved_weight()
        if rate < CURRICULUM_HARD_THRESHOLD:
            return self.hard_weight()
        return 1.0


def _key(metadata):
    tid = metadata.get("task_id")
    if tid is None:
        tid = metadata.get("tau2_task_id")
    if tid is None or tid == "":
        return None
    return (metadata.get("domain"), metadata.get("split", "train"), str(tid))


_curriculum = _Curriculum()


def _alpha(domain: str | None) -> float:
    base = float(os.environ.get("TAU2_REWARD_ALPHA", "0.25"))
    if os.environ.get("TAU2_DOMAIN_ADAPTIVE_ALPHA", "1") != "1" or not domain:
        return base
    # Telecom uses a higher multiplier to compensate for dual-control communication overhead.
    mult = {"retail": 0.8, "airline": 1.0, "telecom": 1.6}.get(domain, 1.0)
    return base * mult


def _partial_weights(domain: str | None) -> PartialScoreWeights:
    action = float(os.environ.get("TAU2_PARTIAL_ACTION_WEIGHT", "0.5"))
    communicate = float(os.environ.get("TAU2_PARTIAL_COMMUNICATE_WEIGHT", "0.15"))
    env_assertion = float(os.environ.get("TAU2_PARTIAL_ENV_ASSERTION_WEIGHT", "0.35"))
    db = float(os.environ.get("TAU2_PARTIAL_DB_WEIGHT", "0.0"))

    if (
        domain == "telecom"
        and os.environ.get("TAU2_TELECOM_COMMUNICATION_BOOST", "1") == "1"
    ):
        return PartialScoreWeights(
            action=0.35, communicate=0.35, env_assertion=0.30, db=0.0
        )

    return PartialScoreWeights(
        action=action, communicate=communicate, env_assertion=env_assertion, db=db
    )


def _flatten(samples: list[Sample] | list[list[Sample]]) -> list[Sample]:
    if not samples:
        return []
    if isinstance(samples[0], list):
        return [s for group in samples for s in group]
    return list(samples)


def _normalize_rewards(
    rewards: list[float],
    *,
    valid_mask: list[float],
    n_samples_per_prompt: int,
    apply_std: bool,
    outcomes: list[float] | None = None,
) -> list[float]:
    if not rewards:
        return []
    if n_samples_per_prompt <= 0:
        raise ValueError(
            f"n_samples_per_prompt must be >= 1 (got {n_samples_per_prompt})"
        )
    if len(rewards) % n_samples_per_prompt != 0:
        raise ValueError(
            "Reward count must be a multiple of n_samples_per_prompt "
            f"(count={len(rewards)}, n_samples_per_prompt={n_samples_per_prompt})."
        )

    rewards_t = torch.tensor(rewards, dtype=torch.float).view(-1, n_samples_per_prompt)
    mask_t = torch.tensor(valid_mask, dtype=torch.float).view(-1, n_samples_per_prompt)

    denom = mask_t.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (rewards_t * mask_t).sum(dim=-1, keepdim=True) / denom
    centered = (rewards_t - mean) * mask_t

    if apply_std:
        var = (centered**2).sum(dim=-1, keepdim=True) / denom
        centered = centered / (torch.sqrt(var) + 1e-6)

    # Identical FP32 scores can acquire spurious advantages via reduction roundoff.
    high = rewards_t.masked_fill(mask_t == 0, -torch.inf).amax(1, keepdim=True)
    low = rewards_t.masked_fill(mask_t == 0, torch.inf).amin(1, keepdim=True)
    centered = centered.masked_fill(high <= low, 0.0)
    if outcomes is not None:
        binary = torch.tensor(outcomes).view_as(mask_t)
        if not torch.all((binary == 0) | (binary == 1) | (mask_t == 0)):
            raise ValueError("Outcome gate requires binary task rewards")
        has_success = ((binary == 1) & mask_t.bool()).any(1, keepdim=True)
        has_failure = ((binary == 0) & mask_t.bool()).any(1, keepdim=True)
        centered = centered.masked_fill(~(has_success & has_failure), 0.0)
    return centered.flatten().tolist()


def tau2_reward_post_process(
    args, samples: list[Sample] | list[list[Sample]]
) -> tuple[list[float], list[float]]:
    flat = _flatten(samples)

    raw_rewards: list[float] = []
    shaped_rewards: list[float] = []
    keys = [_key(s.metadata or {}) for s in flat]
    normalize = (
        args.advantage_estimator in {"grpo", "gspo", "reinforce_plus_plus_baseline"}
        and args.rewards_normalization
    )
    gate = os.environ.get("TAU2_OUTCOME_GATE", "0") == "1"
    if gate and not normalize:
        raise ValueError("Outcome gate requires group normalization")
    if normalize:
        n = args.n_samples_per_prompt
        if (
            n < 1
            or len(flat) % n
            or any(isinstance(g, list) and len(g) != n for g in samples)
        ):
            raise ValueError("Incomplete rollout group")
        if any(len(set(keys[i : i + n])) != 1 for i in range(0, len(keys), n)):
            raise ValueError("Mixed tasks inside a GRPO group")
    valid_mask: list[float] = []

    for sample in flat:
        task_reward = float(sample.get_reward_value(args))
        raw_rewards.append(task_reward)

        metadata = sample.metadata or {}
        domain = metadata.get("domain")

        reward_info = parse_reward_info({"reward_info": metadata.get("reward_info")})
        partial_score, partial_components = compute_partial_score_from_reward_info(
            reward_info,
            weights=_partial_weights(domain),
            normalize_over_present=True,
        )

        shaped = task_reward + _alpha(domain) * partial_score
        is_valid = not sample.remove_sample
        valid_mask.append(1.0 if is_valid else 0.0)
        shaped_rewards.append(float(shaped) if is_valid else 0.0)

        sample.metadata = {
            **metadata,
            "raw_reward": task_reward,
            "partial_score": partial_score,
            "partial_components": partial_components,
            "shaped_reward": shaped,
        }

    if normalize and shaped_rewards:
        shaped_rewards = _normalize_rewards(
            shaped_rewards,
            valid_mask=valid_mask,
            n_samples_per_prompt=args.n_samples_per_prompt,
            apply_std=(
                args.advantage_estimator in {"grpo", "gspo"}
                and args.grpo_std_normalization
            ),
            outcomes=raw_rewards if gate else None,
        )
    weights = _curriculum.score_batch(keys, raw_rewards, valid_mask)
    for sample, w in zip(flat, weights, strict=True):
        sample.metadata["curriculum_weight"] = w
    if os.environ.get("TAU2_APPLY_CURRICULUM_WEIGHTS", "1") == "1":
        shaped_rewards = [r * w for r, w in zip(shaped_rewards, weights, strict=True)]
    return raw_rewards, shaped_rewards
