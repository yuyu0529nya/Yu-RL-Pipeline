"""Hydra schema extension for the native veRL 0.6.1 rollout bypass setting."""

from dataclasses import dataclass
from typing import Any

from verl.workers.config import PolicyLossConfig


@dataclass
class BypassPolicyLossConfig(PolicyLossConfig):
    # apply_rollout_correction writes this optional key on the driver.
    rollout_correction: Any = None
