"""Single-node, single-writer GRPO checkpoints. A directory rename commits a step."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ADAPTER = "adapter_model.safetensors"
PAYLOAD = (
    ADAPTER,
    "adapter_config.json",
    "optimizer.pt",
    "streams.json",
    "record.json",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, value):
    data = json.dumps(value, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    sync(path.parent)


def prepare(root, config, resume):
    """Only the experiment lock holder calls this. Never silently reset a run."""
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
        write(root / "config.json", config)
    require(read(root / "config.json") == config, "run configuration changed")
    history = sorted(root.glob("step-*"))
    for i, path in enumerate(history, 1):
        require(path.name == f"step-{i:06d}", "gap in committed steps")
    require(len(history) <= config["steps"], "unexpected checkpoint")
    if history:
        verify(history[-1], config, len(history))
    return len(history)


def verify(path, config, step):
    info = read(path / "manifest.json")
    require(
        info
        == {
            "config": digest(config),
            "step": step,
            "files": {name: sha(path / name) for name in PAYLOAD},
        },
        "checkpoint integrity failure",
    )
    record = read(path / "record.json")
    streams = read(path / "streams.json")
    require(
        record["step"] == step and record["adapter"] == info["files"][ADAPTER],
        "wrong adapter version",
    )
    require(
        len(streams) == config["world"]
        and record["streams"] == [digest(x) for x in streams],
        "wrong rollout streams",
    )
    return record


def commit(root, config, record, streams, adapter, save_optimizer, before_commit=None):
    step = record["step"]
    stage = Path(tempfile.mkdtemp(prefix=f".pending-{step:06d}-", dir=root))
    for name in (ADAPTER, "adapter_config.json"):
        shutil.copyfile(adapter / name, stage / name)
        sync(stage / name)
    save_optimizer(stage / "optimizer.pt")
    sync(stage / "optimizer.pt")
    write(stage / "streams.json", streams)
    write(stage / "record.json", record)
    files = {name: sha(stage / name) for name in PAYLOAD}
    require(
        record["adapter"] == files[ADAPTER]
        and len(streams) == config["world"]
        and record["streams"] == [digest(x) for x in streams],
        "incomplete checkpoint",
    )
    if before_commit:
        before_commit(stage)
    write(
        stage / "manifest.json",
        {"config": digest(config), "step": step, "files": files},
    )
    stage.rename(root / f"step-{step:06d}")
    sync(root)


def trainables(model):
    return {
        k.replace(".default.", "."): p
        for k, p in model.named_parameters()
        if p.requires_grad
    }


def save_adam(model, optim, path, step):
    import torch

    params = trainables(model)
    require(
        len(optim.param_groups) == 1
        and list(map(id, params.values()))
        == list(map(id, optim.param_groups[0]["params"])),
        "optimizer parameter order",
    )
    require(
        all(optim.state[p]["step"].item() == step for p in params.values()),
        "stale AdamW step",
    )
    torch.save(
        {"version": step, "names": list(params), "adam": optim.state_dict()}, path
    )


def restore_adam(model, optim, path, step, lr):
    """Load exactly the same LoRA file as the rollout engines. No base-model copies."""
    import torch
    from safetensors.torch import load_file

    state = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
    weights = load_file(path / ADAPTER)
    params = trainables(model)
    require(
        state["version"] == step
        and state["names"] == list(params)
        and params.keys() == weights.keys(),
        "trainable layout changed",
    )
    require(
        len(optim.param_groups) == 1
        and list(map(id, params.values()))
        == list(map(id, optim.param_groups[0]["params"])),
        "optimizer parameter order",
    )
    with torch.no_grad():
        for name, p in params.items():
            w = weights[name]
            require(p.shape == w.shape and p.dtype == w.dtype, "LoRA layout changed")
            p.copy_(w)
    optim.load_state_dict(state["adam"])
    optim.zero_grad(set_to_none=True)
    require(
        optim.param_groups[0]["lr"] == lr
        and all(optim.state[p]["step"].item() == step for p in params.values()),
        "AdamW clock mismatch",
    )
