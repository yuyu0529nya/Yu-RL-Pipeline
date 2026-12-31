"""Prepare a private copy of veRL for the 0.6.1 bypass metadata compatibility run."""

import hashlib
import shutil
import sys
from pathlib import Path

src, dest = map(Path, sys.argv[1:])
shutil.copytree(src / "verl", dest / "verl")
p = dest / "verl/trainer/ppo/ray_trainer.py"
if (
    hashlib.sha256(p.read_bytes()).hexdigest()
    != "423b50445817f6d788fd1a6a3894f448d951f09e3aea8f7db71f8c1dc64b836b"
):
    raise ValueError("Expected pinned veRL 0.6.1 ray_trainer.py")
text = p.read_text()
line = (
    "                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`\n"
)
assert text.count(line) == 1
p.write_text(
    text.replace(
        line,
        line
        + '                        batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature\n',
    )
)
