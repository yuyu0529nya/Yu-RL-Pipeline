"""Join real HSDP shards. No optimizer math or state is reconstructed."""

import hashlib
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from experiments.p0_plan import ROOT, plan

BASE = Path("long/adapter")
DUMP = Path("long/p0-shards")
KEY = "adapter_model.safetensors"
PROBES = [1, 2, 8, 9, 16, 24, 25, 32, 40, 48, 49, 56, 64, 72, 73, 80, 88, 96, 97, 104]


def join(k, tag):
    reference = load_file(BASE / KEY)
    shards = [
        torch.load(DUMP / f"{k}-{i}-{tag}.pt", map_location="cpu", weights_only=True)
        for i in range(6)
    ]
    assert all(len(z["params"]) == len(reference) and z["step"] == k for z in shards)
    values = {}
    grads = {}
    for bunch in zip(*(z["params"] for z in shards)):
        p = bunch[0]
        assert p["fqns"] == ["weight"] and all(x["name"] == p["name"] for x in bunch)
        name = (
            p["name"]
            .replace("_fsdp_wrapped_module.", "")
            .replace("default._flat_param", "weight")
        )
        shape = reference[name].shape
        n = reference[name].numel()
        assert p["sizes"] == [n]
        for field, dest in (
            [("value", values), ("grad", grads)]
            if tag == "pre"
            else [("value", values)]
        ):
            parts = [p[field] for p in bunch]
            assert all(torch.equal(a, b) for a, b in zip(parts[:3], parts[3:]))
            dest[name] = torch.cat(parts[:3])[:n].view(shape).contiguous().clone()
    assert values.keys() == reference.keys()
    data = {}
    if tag == "pre":
        for key in shards[0]["data"]:
            data[key] = torch.cat([z["data"][key] for z in shards])
    return values, grads, data


def fingerprint(values):
    d = hashlib.sha256()
    for k in sorted(values):
        d.update(values[k].float().numpy().tobytes())
    return d.hexdigest()


def export(steps):
    ref = load_file(BASE / KEY)
    train = json.loads(Path("results/long/rows.json").read_text())["train"]
    order = plan()
    scores = list(
        map(json.loads, (ROOT / "verl/scores.jsonl").read_text().splitlines())
    )
    log = (ROOT / "verl/console.log").read_text(errors="replace")
    out = []
    for k in steps:
        pre, g, batch = join(k, "pre")
        post, _, _ = join(k, "post")
        if k == 1:
            print(
                "initial max abs",
                max((pre[key] - ref[key]).abs().max().item() for key in ref),
            )
            assert fingerprint(pre) == fingerprint(ref)
        x = batch["input_ids"]
        mask = batch["response_mask"]
        adv = batch["advantages"]
        assert x.shape == (96, 1024) and torch.equal(x[:, 768:], batch["responses"])
        assert torch.equal(mask, batch["attention_mask"][:, 768:])
        assert torch.equal(mask, torch.arange(256)[None, :] < mask.sum(1, keepdim=True))
        ids = order[(k - 1) * 24 : k * 24]
        assert all(x[j, :768].tolist() == train[ids[j // 4]]["x"] for j in range(96))
        h = torch.tensor(
            [s[1] for s in scores[(k - 1) * 96 : k * 96]], dtype=torch.float
        ).reshape(24, 4)
        expected = (
            (h - h.mean(1, keepdim=True)) / (h.std(1, keepdim=True) + 1e-6)
        ).view(96, 1) * mask
        assert torch.allclose(expected, adv, atol=1e-6)
        norm = torch.cat([g[key].flatten() for key in sorted(g)]).norm().item()
        actual = float(
            re.search(
                rf"step:{k} - actor/entropy:.*?actor/grad_norm:(?:np.float64\()?([.eE0-9+-]+)",
                log,
            )[1]
        )
        print(k, norm, actual, flush=True)
        target = Path(f"long/p0/verl-{k}")
        target.mkdir(exist_ok=True)
        save_file(post, target / KEY)
        shutil.copyfile(BASE / "adapter_config.json", target / "adapter_config.json")
        official = ROOT / f"verl/global_step_{k}/actor/lora_adapter" / KEY
        same = None
        if official.exists():
            other = load_file(official)
            same = fingerprint(other) == fingerprint(post)
            assert same
        out.append(
            {
                "step": k,
                "norm": norm,
                "reported": actual,
                "initial": fingerprint(pre),
                "updated": fingerprint(post),
                "native_checkpoint": same,
                "mixed": int(((h.sum(1) > 0) & (h.sum(1) < 4)).sum()),
            }
        )
    if steps == PROBES:
        (ROOT / "shards.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    import sys

    export(list(map(int, sys.argv[1:])) or PROBES)
