"""Two training-only screening orders. Lock one native config before the paired test."""

from dataclasses import replace
from pathlib import Path

from experiments.p421_plan import (
    FIRST,
    FORMAL,
    LOG,
    REPORT,
    SEEDS,
    Config,
    protocol,
    read,
    seal,
    sha,
)
from experiments.p421_queue import exclusive, job
from experiments.p421_stats import save, screen

# The second pass covers FSDP2, full sharding, remove-padding, fused
# linear+entropy, batch sizes, activation checkpointing and vLLM batching.
# All trials retain the full veRL logprob, entropy and optimizer update path.
PACKED = {
    "s06": Config(6, 4, 4, packed=True),
    "s07": Config(3, 4, 4, packed=True),
    "s08": Config(2, 4, 4, packed=True),
    "s09": Config(2, 8, 8, packed=True),
    "s10": Config(2, 4, 4, packed=True, fsdp2=True),
    "s11": Config(2, 4, 4, False, packed=True),
    "s12": Config(2, 8, 8, packed=True, fused="torch"),
    "s13": Config(2, 8, 8, packed=True, fused="triton"),
    "s14": Config(2, 4, 4, packed=True, fsdp2=True, reshard=False),
    "s15": Config(2, 16, 16, packed=True, fused="triton"),
}
FLASH_SHA = "ce91e246f21d61ad66b1a7555340dbaa28e4aa86edcf00c18f0837422939b529"


def ranking(rows):
    return sorted(rows, key=lambda row: (-row["loop_tps"], row["step_s"], row["job"]))


def trials(mapping, seed, steps, filename):
    rows = []
    for name, cfg in mapping.items():
        if job(name, cfg, seed, steps, optional=True):
            if cfg.shard == 1:
                print("EXCLUDED", name, "single-rank NO_SHARD group")
                continue
            row = screen(name)
            rows.append(row)
            print(
                "SCORE",
                name,
                round(row["loop_tps"], 2),
                round(row["step_s"], 2),
                flush=True,
            )
            save(filename, ranking(rows))
    assert rows
    return ranking(rows)


def extensions(best, used):
    # Local search around the leading feasible choice. Do not run duplicates.
    s = best.shard
    options = [
        replace(
            best,
            vram=0.37 if best.vram != 0.37 else 0.42,
            max_seqs=16,
            batch_tokens=4096,
        ),
        replace(best, prefetch=True)
        if s > 1
        else replace(best, update=2, logprob=4, checkpoint=False),
        replace(best, logprob=min(16, best.logprob * 2), chunk_entropy=True),
        replace(best, update=max(2, best.update // 2), checkpoint=False),
        replace(best, update=8 if best.update == 4 else 4, logprob=8),
        replace(best, fused="triton" if best.fused != "triton" else "torch"),
        replace(best, packed=True, vram=0.38, max_seqs=16, batch_tokens=16384),
    ]
    extra = {}
    for cfg in options:
        if cfg not in used and cfg not in extra.values():
            extra[f"x{len(extra):02d}"] = cfg
    return extra


def first_check():
    for name in FIRST:
        rc = LOG / f"{name}.exit"
        assert rc.exists() and (name != "s00" or rc.read_text().strip() == "0"), name
    assert sha(LOG / "fa.verified.whl") == FLASH_SHA
    assert (LOG / "fa/flash_attn/__init__.py").is_file()


def select():
    first_check()
    seal(
        REPORT / "round2.json",
        dict(
            flash=FLASH_SHA,
            configs={n: c.record() for n, c in PACKED.items()},
            driver=sha(Path(__file__)),
        ),
    )
    grid = {**FIRST, **PACKED}
    scores = trials(grid, 173, 3, "screen")
    extra = extensions(grid[scores[0]["job"]], list(grid.values()))
    seal(REPORT / "refine.json", {k: v.record() for k, v in extra.items()})
    grid.update(extra)
    scores = ranking(scores + trials(extra, 173, 3, "refine"))
    save("tuning", scores)
    winners = [r["job"] for r in scores[:3]]
    assert len(winners) == 3
    if "s00" not in winners:
        winners.append("s00")
    finalists = {"c_" + k: grid[k] for k in winners}
    seal(
        REPORT / "finalists.json",
        dict(jobs=winners, ranking=[r["job"] for r in scores]),
    )
    confirmation = trials(finalists, 283, 5, "confirm")
    assert any(r["job"] == "c_s00" for r in confirmation)
    selected = confirmation[0]["job"]
    assert len(confirmation) >= 2
    data = dict(
        winner=selected,
        config=finalists[selected].record(),
        training_only=True,
        signatures={
            n: sha(REPORT / n)
            for n in (
                "protocol.json",
                "round2.json",
                "refine.json",
                "tuning.csv",
                "confirm.csv",
                "finalists.json",
            )
        },
    )
    seal(REPORT / "winner.json", data)
    print("LOCKED", data, flush=True)
    return finalists[selected]


def formal():
    d = read(REPORT / "winner.json")
    assert all(sha(REPORT / n) == v for n, v in d["signatures"].items())
    selected = Config(**d["config"])
    for name in FORMAL:
        seed = SEEDS["abc".index(name[-1])]
        job(name, selected if name.startswith("verl_") else None, seed, 24)
        print("FORMAL", name, "finished", flush=True)


if __name__ == "__main__":
    with exclusive():
        protocol()
        if not (REPORT / "winner.json").exists():
            select()
        formal()
