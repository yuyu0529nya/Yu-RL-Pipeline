"""Lightweight data and training utilities with optional slime hooks."""

__all__ = ["generate", "tau2_reward_post_process"]


def __getattr__(name):
    if name == "generate":
        from .rollout import generate

        return generate
    if name == "tau2_reward_post_process":
        from .reward import tau2_reward_post_process

        return tau2_reward_post_process
    raise AttributeError(name)
