"""Evaluate fresh, fixed registrations once per policy. Keep all traces server-side."""

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from experiments import p1_air as w
from experiments import p1_eval as harness
from experiments.p15_air import ARMS, EXTRA, PLAN, TEST, FlightSession
from experiments.p15_sft import checkpoint
from experiments.p15_stats import LOG, OUT, ROOT, SEEDS, digest, read_csv

RAW = LOG / "episodes"


def policies():
    yield "initial", checkpoint("initial", SEEDS[0])
    for i, seed in enumerate(SEEDS):
        names = [a for a in (*ARMS, *EXTRA) if a != "initial"]
        for a in names[i:] + names[:i]:
            yield f"{a}_{seed}", checkpoint(a, seed)
        for a in ARMS[i:] + ARMS[:i]:
            yield f"post_{a}_{seed}", ROOT / "sft" / f"{a}_{seed}"


def checks():
    plan = json.loads(PLAN.read_text())
    for file in [
        TEST,
        Path(__file__),
        w.DATA / "db.json",
        w.DATA / "policy.md",
        Path(harness.__file__),
        Path("experiments/p15_air.py"),
        Path("experiments/p1_session.py"),
        Path(w.__file__),
        w.ROOT / "src/tau2/domains/airline/tools.py",
    ]:
        assert digest(file) == plan["sha256"][file.name]
    expected = {
        r["name"]: r["sha256"]
        for r in read_csv(Path("results/r2/p4/hashes.csv"))
        if r["step"] == "200"
    }
    for r in read_csv(OUT / "sft_runs.csv"):
        name = r["arm"] + "_" + r["seed"]
        if r["arm"] == "initial":
            name = "initial"
        assert r["start"] == expected.setdefault(name, r["start"])
        expected["post_" + r["arm"] + "_" + r["seed"]] = r["final"]
    for path, key in (
        (OUT / "hashes.csv", "mix"),
        (OUT / "det_hashes.csv", "det"),
        (OUT / "bat_hashes.csv", "bat"),
        (Path("results/p1/report/evidence.csv"), "ipc"),
    ):
        for r in read_csv(path):
            if r["arm"].startswith(key):
                n = f"{key}_{271000 + int(r['arm'][3:])}"
                assert expected.setdefault(n, r["final"]) == r["final"]
    return expected


def score(rank, gpu, barrier):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from experiments.p15_shrink import install

    install(True)
    api = w.load_world()
    original = api.db.get_hash()
    expected = checks()
    cases = json.loads(TEST.read_text())[rank::6]
    assert len(cases) == 20
    # The spawned worker has a private module instance. Keep P1's generation
    # loop intact, replacing only its customer factory in this process.
    harness.Session = FlightSession
    model = LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.67,
        max_model_len=w.LIMIT,
        max_num_batched_tokens=8192,
        max_num_seqs=40,
        enable_lora=True,
        max_lora_rank=8,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        seed=0,
        disable_log_stats=True,
        load_format="safetensors",
    )
    params = SamplingParams(
        temperature=0.0, max_tokens=w.MAX_REPLY, skip_special_tokens=True
    )
    for v, (name, path) in enumerate(policies(), 1):
        sha = digest(path / "adapter_model.safetensors")
        assert sha == expected[name], name
        barrier.wait(timeout=900)
        t = time.time()
        model.reset_prefix_cache()
        if v > 1:
            model.llm_engine.remove_lora(v - 1)
        req = LoRARequest(name, v, str(path.resolve()))
        model.llm_engine.add_lora(req)
        sessions = harness.run_one(model, req, params, api, cases)
        end = time.time()
        assert original == api.db.get_hash()
        record = {
            "start": t,
            "end": end,
            "name": name,
            "rank": rank,
            "gpu": gpu,
            "sha256": sha,
            "rows": [s.compact() for s in sessions],
            "messages": [s.messages for s in sessions],
        }
        with (RAW / f"{name}-{rank}.json").open("x") as f:
            json.dump(record, f)
        if not rank:
            print("EVAL", name, round(end - t, 2), flush=True)


def worker(rank, gpu, barrier):
    try:
        score(rank, gpu, barrier)
    except BaseException:
        barrier.abort()
        raise


def main():
    gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(gpus)) == len(gpus) == 6
    expected = checks()
    for name, path in policies():
        assert digest(path / "adapter_model.safetensors") == expected[name]
    RAW.mkdir()
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(6)
    t = time.time()
    processes = [
        ctx.Process(target=worker, args=(r, g, barrier)) for r, g in enumerate(gpus)
    ]
    for p in processes:
        p.start()
    for p in processes:
        p.join()
    assert all(p.exitcode == 0 for p in processes)
    (RAW / "wall.json").write_text(json.dumps({"started": t, "ended": time.time()}))


if __name__ == "__main__":
    main()
