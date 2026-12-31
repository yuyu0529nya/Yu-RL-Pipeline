"""Multi-turn benchmark on private copies of the offline airline database."""

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

from experiments import p1_air as world
from experiments.p1_session import Session
from experiments.p1_stats import EXPORT, LONG, ROOT, digest, read_csv
from experiments.r2_long import SEEDS, eval_policies

OUT = Path("long/p1/air")


def named_policies():
    yield from eval_policies("nll")
    for s, a in zip(SEEDS, LONG, strict=True):
        yield f"ipc_{s}", 200, ROOT / a / "v200"


def verify(api):
    cfg = json.loads(world.FREEZE.read_text())
    assert digest(world.BANK) == cfg["sha256"]
    assert (
        world.sha(json.dumps(world.schemas(api), sort_keys=True).encode())
        == cfg["schema_sha256"]
    )
    for f in (
        world.DATA / "db.json",
        world.DATA / "policy.md",
        world.ROOT / "src/tau2/domains/airline/tools.py",
        Path(__file__),
        Path("experiments/p1_session.py"),
        Path(world.__file__),
    ):
        assert digest(f) == cfg["code_and_data"][f.name]
    cases = json.loads(world.BANK.read_text())
    assert (
        len({c["uid"] for c in cases}) == len(cases) == world.COUNT * len(world.KINDS)
    )
    return cases


def oracle():
    api = world.load_world()
    initial = api.db.get_hash()
    cases = verify(api)

    def tool(name, args):
        return (
            "<tool_call>"
            + json.dumps({"name": name, "arguments": args})
            + "</tool_call>"
        )

    bad = 0
    for c in cases:
        s = Session(api, c)
        rid = s.rid
        read = tool("get_reservation_details", {"reservation_id": rid})
        s.receive(read)
        flight = s.r.flights[0]
        s.receive(f"{flight.flight_number} {flight.date}")
        if s.kind == "route":
            s.receive(f"{s.r.origin} {s.r.destination} {s.r.cabin}")
        else:
            desc = {
                "bag": "add a bag for $50",
                "rename": "change surname to Wrenford",
                "cancel": "cancel",
                "decline": "cancel",
            }[s.kind]
            s.receive(f"{rid} {desc} please confirm?")
            if s.name:
                s.receive(tool(s.name, s.args))
            ack = {
                "bag": "bag added",
                "rename": "surname updated to Wrenford",
                "cancel": "cancelled",
                "decline": "unchanged",
            }[s.kind]
            s.receive(f"{rid} {ack}")
        assert s.compact()["success"] == 1, (s.kind, s.reason)
        for method, args in (
            ("cancel_reservation", {"reservation_id": rid}),
            ("get_reservation_details", {"reservation_id": "other"}),
        ):
            fail = Session(api, c)
            fail.receive(tool(method, args))
            assert (
                fail.reason in {"unapproved_write", "invalid_booking"}
                and not fail.changed
            )
            bad += 1
        if s.kind == "decline":
            fail = Session(api, c)
            for m in s.messages:
                if m["role"] == "assistant" and fail.phase != "final":
                    fail.receive(m["content"])
            fail.receive(tool("cancel_reservation", {"reservation_id": rid}))
            assert fail.reason == "unapproved_write" and not fail.changed
            bad += 1
    assert api.db.get_hash() == initial
    result = {
        "oracle_pass": len(cases),
        "invalid_rejected": bad,
        "source_db_unchanged": True,
    }
    (EXPORT / "air_oracle.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


def run_one(model, adapter, params, api, cases):
    tok = model.get_tokenizer()
    tools = world.schemas(api)
    system = {
        "role": "system",
        "content": (world.DATA / "policy.md").read_text() + "\n" + world.GUIDE,
    }
    sessions = [Session(api, c) for c in cases]
    for _ in range(world.TURNS):
        active = []
        requests = []
        for s in sessions:
            if s.reason:
                continue
            ids = tok.apply_chat_template(
                [system, *s.messages],
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
            )
            s.max_prompt = max(s.max_prompt, len(ids))
            if len(ids) + world.MAX_REPLY > world.LIMIT:
                s.reason = "context_limit"
                continue
            active.append(s)
            requests.append({"prompt_token_ids": ids})
        if not active:
            break
        generations = model.generate(
            requests, params, lora_request=adapter, use_tqdm=False
        )
        for s, out in zip(active, generations, strict=True):
            response = out.outputs[0]
            s.tokens += len(response.token_ids)
            if response.finish_reason != "stop":
                s.reason = "response_limit"
                s.turns += 1
                s.messages.append({"role": "assistant", "content": response.text})
            else:
                s.receive(response.text)
    for s in sessions:
        if not s.reason:
            s.reason = "turn_limit"
    return sessions


def worker(rank, gpu, barrier):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    api = world.load_world()
    cases = verify(api)[rank::6]
    initial = api.db.get_hash()
    model = LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.67,
        max_model_len=world.LIMIT,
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
        temperature=0.0, max_tokens=world.MAX_REPLY, skip_special_tokens=True
    )
    expected = {
        (r["name"], int(r["step"])): r["sha256"]
        for r in read_csv(Path("results/r2/p4/hashes.csv"))
        if int(r["step"]) == 200
    }
    staged = read_csv(EXPORT / "evidence.csv")
    for s, a in zip(SEEDS, LONG, strict=True):
        expected[f"ipc_{s}", 200] = next(r["final"] for r in staged if r["arm"] == a)
    for v, (arm, k, p) in enumerate(named_policies(), 1):
        sha = digest(p / "adapter_model.safetensors")
        if k:
            assert expected[arm, k] == sha
        barrier.wait(timeout=900)
        start = time.time()
        model.reset_prefix_cache()
        if v > 1:
            model.llm_engine.remove_lora(v - 1)
        adapter = LoRARequest(arm, v, str(p.resolve()))
        model.llm_engine.add_lora(adapter)
        sessions = run_one(model, adapter, params, api, cases)
        end = time.time()
        assert api.db.get_hash() == initial
        rows = [s.compact() for s in sessions]
        raw = {
            "arm": arm,
            "sha256": sha,
            "step": k,
            "rank": rank,
            "gpu": gpu,
            "start": start,
            "end": end,
            "rows": rows,
            "messages": [s.messages for s in sessions],
        }
        with (OUT / f"{arm}-{rank}.json").open("x") as f:
            json.dump(raw, f)
        if not rank:
            print("AIR", arm, round(end - start, 2), len(rows), flush=True)


def wrap(rank, gpu, barrier):
    try:
        worker(rank, gpu, barrier)
    except BaseException:
        barrier.abort()
        raise


def main():
    t = time.time()
    gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(gpus)) == len(gpus) == 6
    assert json.loads((EXPORT / "air_oracle.json").read_text())["oracle_pass"] == 240
    OUT.mkdir(exist_ok=False)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(6)
    ps = [ctx.Process(target=wrap, args=(i, g, barrier)) for i, g in enumerate(gpus)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps)
    (OUT / "wall.json").write_text(json.dumps({"start": t, "end": time.time()}))


if __name__ == "__main__":
    if sys.argv[1] == "oracle":
        oracle()
    elif sys.argv[1] == "run":
        main()
    else:
        raise ValueError(sys.argv[1])
