"""Expose vLLM's existing seed parameter to Hydra, without changing rollout code."""

from dataclasses import dataclass

from verl.workers.config import RolloutConfig


@dataclass
class SeededRollout(RolloutConfig):
    seed: int = 0
