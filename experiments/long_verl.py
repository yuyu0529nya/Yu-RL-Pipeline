"""Install a benchmark-only actor into a fresh private copy of veRL 0.6.1."""

import hashlib
import shutil
import sys
from pathlib import Path

src, dest = map(Path, sys.argv[1:3])
shutil.copytree(
    src / "verl", dest / "verl", ignore=shutil.ignore_patterns("__pycache__")
)
driver = dest / "verl/trainer/ppo/ray_trainer.py"
actor = dest / "verl/workers/actor/dp_actor.py"
assert (
    hashlib.sha256(driver.read_bytes()).hexdigest()
    == "423b50445817f6d788fd1a6a3894f448d951f09e3aea8f7db71f8c1dc64b836b"
)
assert (
    hashlib.sha256(actor.read_bytes()).hexdigest()
    == "ec53e7a8b88e2b9dbdca40af07fd84b1e1b735cdf75378ab284383640b44f5bf"
)
text = driver.read_text()
a = text.index("                    if bypass_recomputing_logprobs:  # Use")
b = text.index("                    if self.use_reference_policy:", a)
driver.write_text(
    text[:a]
    + """                    assert not self.use_reference_policy and not self.use_critic
                    assert not self.config.algorithm.use_kl_in_reward
                    assert "rollout_log_probs" not in batch.batch
                    batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
"""
    + text[b:]
)
text = actor.read_text()
a = text.index(
    "        # make sure we are in training mode", text.index("    def update_policy(")
)
if sys.argv[3:] == ["dense"]:
    # On-policy branch overwrites old_log_prob with log_prob.detach().
    body = (
        text[a:]
        .replace('            "old_log_probs",\n', "")
        .replace('old_log_prob = model_inputs["old_log_probs"]', "old_log_prob = None")
    )
    body = body.replace(
        "        metrics = {}",
        """        assert on_policy and not self.config.get("use_rollout_log_probs", False)
        metrics = {}""",
    )
else:
    assert not sys.argv[3:]
    body = """        from experiments.long_update import update
        return update(self, data)
"""
actor.write_text(text[:a] + body)
