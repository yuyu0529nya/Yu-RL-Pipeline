"""Build a private HF directory. Never change the original checkpoint or framework."""

import json
import os
import shutil
from pathlib import Path

from experiments.p421_plan import seal, sha


def prepare():
    parent = Path(os.environ["MODEL"]).resolve()
    assert parent.name == "Qwen2.5-7B-Instruct"
    src = Path(os.environ["SLIME_SRC"])
    paths = {
        src
        / "slime/backends/fsdp_utils/actor.py": "3b9725e3df4c1f588c260b75c5357a74bf2923157cf4fb7c819af58bdd5d1fca",
        src
        / "slime/ray/rollout.py": "287d4f32c70dc0caf87abf94d8f46e536a508ba8a8f3adabb96dd68fb6135d30",
        Path(
            "online/slime020/train.py"
        ): "058a41d5a4dcda80e5c5ef13d42851bc008fe0cea67be77c311638b2f94c8d33",
    }
    for path, digest in paths.items():
        assert sha(path) == digest, path
    adapter = Path("long/adapter/adapter_model.safetensors")
    assert (
        sha(adapter)
        == "bdd22a8c4a8b3fde7bca7682aa1143303e38a0c623e63243d6e47f6d6a25bbb6"
    )
    folder = Path("long/p422/qwen_qv")
    folder.mkdir(parents=True, exist_ok=True)
    for file in parent.iterdir():
        if (
            file.name.startswith(".")
            or not file.is_file()
            or file.name == "config.json"
        ):
            continue
        target = folder / file.name
        if not target.is_symlink():
            target.symlink_to(file)
        assert target.resolve() == file
    config = json.loads((parent / "config.json").read_text())
    assert config["model_type"] == "qwen2"
    config["auto_map"] = {"AutoModelForCausalLM": "p422_model.Qwen2WithQVAdapter"}
    seal(folder / "config.json", config)
    shutil.copyfile("experiments/p422_model.py", folder / "p422_model.py")
    print(
        "Verified upstream trainer and SGLang rollout manager. Q/V adapter is a custom HF model interface."
    )


if __name__ == "__main__":
    prepare()
