"""Compare full LoRA gradients, updates and restored AdamW states by branch."""

import json
import statistics as st
import sys

import torch

from experiments.framework_export import score
from experiments.p0_grad import compare
from experiments.p15_stats import OUT, ROOT, digest
from experiments.r2_stats import mask_check, records, save


def difference(a, b):
    if torch.equal(a, b):
        return 1, 0.0, 0.0, int(bool(a.count_nonzero()))
    if not a.count_nonzero():
        return 0, 1.0, float(b.abs().max()), 0
    c = compare(a, b)
    return c["cos"], c["rel"], c["max_abs"], 1


def check(name):
    from tokenizers import Tokenizer

    d = ROOT / name
    cfg = json.loads((d / "config.json").read_text())
    tok = Tokenizer.from_file(cfg["hf_checkpoint"] + "/tokenizer.json")
    bank = json.loads((ROOT.parent / "long/rows.json").read_text())["train"]
    trials = records(d / "paired.jsonl")
    assert len(trials) == 32 and len({tuple(t["rng"]) for t in trials}) == 32
    details = []
    evidence = []
    for step, t in enumerate(trials, 1):
        assert step == t["step"]
        rec = t["records"]
        for r in rec.values():
            if "samples" not in r:
                continue
            assert len(r["samples"]) == 24
            for idx, h, ys, _ in r["samples"]:
                assert len(h) == len(ys) == 4
                for reward, y in zip(h, ys, strict=True):
                    mask_check(y, False)
                    assert (
                        score(
                            tok.decode(y, skip_special_tokens=True), bank[idx]["gold"]
                        )
                        == reward
                    )
        vectors = {
            k: torch.load(
                d / "vectors" / f"{step}-{k}.pt", map_location="cpu", weights_only=True
            )
            for k in rec
        }
        for k, v in vectors.items():
            assert v["grad"].numel() == v["delta"].numel() == 2523136
            assert torch.isfinite(v["grad"]).all() and torch.isfinite(v["delta"]).all()
            evidence.append(
                {
                    "step": step,
                    "branch": k,
                    "initial": t["start"],
                    "after": t["fingerprints"][k],
                    "weights": rec[k]["weights"],
                    "sha256": digest(d / "vectors" / f"{step}-{k}.pt"),
                }
            )
        for label, x, y in [
            ("live_engine", "stock_sync", "stock_pool"),
            ("live_seeded", "stable_sync", "stable_pool"),
            ("fixed_normal", "normal_local", "normal_spread"),
            ("fixed_ordered", "ordered_local", "ordered_spread"),
            ("fixed_reference", "normal_local", "ordered_local"),
            ("fixed_source", t["source"], "ordered_local"),
        ]:
            a, b = rec[x], rec[y]
            row = {
                "label": label,
                "step": step,
                "active_rng_states": len(set(t["rng"])),
            }
            if label.startswith("live"):
                a1, b1 = a["samples"], b["samples"]
                assert [r[0] for r in a1] == [r[0] for r in b1]
                row.update(
                    {
                        "diff_seq": sum(
                            u != v for l, r in zip(a1, b1) for u, v in zip(l[2], r[2])
                        ),
                        "diff_reward": sum(
                            u != v for l, r in zip(a1, b1) for u, v in zip(l[1], r[1])
                        ),
                        "sync_hits": sum(sum(r[1]) for r in a1),
                        "pool_hits": sum(sum(r[1]) for r in b1),
                        "sync_s": a["seconds"],
                        "pool_s": b["seconds"],
                        "sync_tokens": sum(len(z) for r in a1 for z in r[2]),
                        "pool_tokens": sum(len(z) for r in b1 for z in r[2]),
                    }
                )
            for field in ("grad", "delta"):
                p, q = vectors[x][field], vectors[y][field]
                cos, rel, mx, nz = difference(p, q)
                row.update(
                    {
                        field + "_exact": int(torch.equal(p, q)),
                        field + "_nonzero": nz,
                        field + "_cos": cos,
                        field + "_rel": rel,
                        field + "_max": mx,
                    }
                )
            row["weight_exact"] = int(a["weights"] == b["weights"])
            row["state_exact"] = int(t["fingerprints"][x] == t["fingerprints"][y])
            details.append(row)
    save(OUT / f"{name}_steps.csv", details)
    save(OUT / f"{name}_hashes.csv", evidence)
    summary = []
    for label in dict.fromkeys(r["label"] for r in details):
        rows = [r for r in details if r["label"] == label]
        s = {"label": label, "steps": len(rows)}
        for field in (
            "grad_exact",
            "grad_nonzero",
            "delta_exact",
            "weight_exact",
            "state_exact",
        ):
            s[field] = sum(r[field] for r in rows)
        for field in ("grad", "delta"):
            nonzero = [r for r in rows if r[field + "_nonzero"]]
            s[field + "_cos"] = st.mean(r[field + "_cos"] for r in nonzero)
            s[field + "_rel"] = st.mean(r[field + "_rel"] for r in nonzero)
            s[field + "_worst"] = max(r[field + "_rel"] for r in nonzero)
        if label.startswith("live"):
            for key in ("diff_seq", "diff_reward", "sync_hits", "pool_hits"):
                s[key] = sum(r[key] for r in rows)
            for prefix in ("sync", "pool"):
                seconds = sum(r[prefix + "_s"] for r in rows)
                s[prefix + "_seconds"] = seconds
                s[prefix + "_tok_s"] = (
                    sum(r[prefix + "_tokens"] for r in rows) / seconds
                )
        summary.append(s)
        print(
            label,
            s["grad_exact"],
            s["weight_exact"],
            s["state_exact"],
            s["grad_rel"],
            s["delta_rel"],
            s.get("diff_seq"),
            s.get("diff_reward"),
            s.get("pool_tok_s"),
        )
    save(OUT / f"{name}.csv", summary)
    strict = next(r for r in summary if r["label"] == "fixed_ordered")
    assert (
        strict["grad_nonzero"] >= 20
        and strict["grad_exact"] == strict["state_exact"] == strict["delta_exact"] == 32
    )
    assert all(
        r["grad_cos"] >= 0.9999 and r["grad_rel"] <= 0.01
        for r in summary
        if r["label"] == "fixed_reference"
    )


if __name__ == "__main__":
    check(sys.argv[1])
