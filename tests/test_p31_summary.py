"""No files or GPUs. Use in-memory online timing fixtures and portable CSV fields."""

import csv
import io
import unittest
from xml.etree import ElementTree

from experiments.p31_summary import ARMS, WORLDS, chart, summarize


def run(arm, world, duration, tokens=9600, mixed=12, startup=30):
    key = {"arm": arm, "world": str(world), "seed": "271000"}
    durations = [duration] * 24 if not isinstance(duration, list) else duration
    steps = [
        {
            **key,
            "step": str(i + 1),
            "seconds": str(t),
            "gen": str(t * 0.6),
            "tokens": str(tokens),
            "mixed": str(mixed),
        }
        for i, t in enumerate(durations)
    ]
    job = {
        **key,
        "monitor_s": str(sum(durations) + startup),
        "peak_gib": "38.25",
        "job_busy": "83",
        "steps": "24",
        "answers": "2304",
        "tokens": str(24 * tokens),
    }
    return steps, job


def inputs(*runs):
    return [s for block, _ in runs for s in block], [job for _, job in runs]


def one(table, **selectors):
    match = [r for r in table if all(r[k] == v for k, v in selectors.items())]
    assert len(match) == 1
    return match[0]


class Scaling(unittest.TestCase):
    def test_true_single_baseline_and_warm_window(self):
        args = inputs(
            run("yu", 1, [60, 40] + [10] * 22),
            run("yu", 4, 4),
            run("verl", 1, 25),
            run("verl", 4, 10),
        )
        data = summarize(reversed(args[0]), args[1])
        single = one(data["scaling"], world=1, arm="yu")
        self.assertEqual(single["seconds"], 320)
        self.assertEqual(single["p95"], 40)
        self.assertEqual(single["tok_s"], 720)
        self.assertEqual(single["mixed"], 288)
        self.assertEqual(single["effective"], 0.5)
        self.assertEqual(single["effective_s"], 0.9)
        self.assertEqual(single["speedup"], 1)
        self.assertEqual(single["job_tok_s"], 230400 / 350)
        multi = one(data["scaling"], world=4, arm="yu")
        self.assertEqual(multi["tok_s"], 2400)
        self.assertAlmostEqual(multi["efficiency"], 2400 / (4 * 720))
        self.assertEqual(multi["gpu_h"], 4 * 96 / 3600)
        self.assertEqual(multi["job_gpu_h"], 4 * 126 / 3600)
        warm = one(data["warm"], world=4, arm="yu")
        self.assertEqual(warm["steps"], 22)
        self.assertEqual(warm["groups"], 22 * 24)
        self.assertEqual(warm["efficiency"], 0.625)
        self.assertEqual(warm["job_gpu_h"], "")
        self.assertEqual(warm["job_busy"], "")
        self.assertEqual(warm["peak_gib"], "")
        self.assertEqual(warm["steps_s"], 0.25)
        self.assertAlmostEqual(warm["gen"], 2.4)
        self.assertAlmostEqual(warm["after"], 1.6)
        self.assertEqual(one(data["warm"], world=1, arm="yu")["p95"], 10)
        self.assertEqual(one(data["scaling"], world=4, arm="verl")["efficiency"], 0.625)

    def test_paired_different_lengths_and_overheads(self):
        data = summarize(
            *inputs(
                run("verl", 2, 10, mixed=0, startup=20),
                run("yu", 2, 5, tokens=4800, startup=80),
            )
        )
        r = one(data["paired"], scope="full", world=2)
        self.assertEqual(r["tok_speedup"], 1)
        self.assertEqual(r["step_speedup"], 2)
        self.assertEqual(r["length_delta"], -50)
        self.assertEqual(r["p95_reduction"], 0.5)
        self.assertEqual(r["gpu_savings"], 0.5)
        self.assertAlmostEqual(r["job_gpu_savings"], 1 - 200 / 260)
        self.assertEqual(r["effective_speedup"], "")
        self.assertEqual(r["effective_pp"], 50)
        w = one(data["paired"], scope="warm", world=2)
        self.assertEqual(w["job_gpu_savings"], "")
        self.assertEqual(w["step_speedup"], 2)

    def test_missing_and_incomplete_never_supply_a_baseline(self):
        steps, jobs = inputs(run("yu", 2, 3), run("verl", 2, 7), run("yu", 1, 6))
        steps.pop()
        jobs.append({"arm": "verl", "world": "1", "seed": "271000", "status": "OOM"})
        data = summarize(steps, jobs)
        for name in ("scaling", "warm"):
            table = data[name]
            self.assertEqual(one(table, world=1, arm="yu")["status"], "incomplete")
            self.assertEqual(one(table, world=1, arm="verl")["status"], "oom")
            self.assertEqual(one(table, world=8, arm="verl")["status"], "missing")
            self.assertTrue(all(r["efficiency"] == r["speedup"] == "" for r in table))
        self.assertEqual(one(data["paired"], scope="full", world=1)["gpu_savings"], "")
        self.assertAlmostEqual(
            one(data["paired"], scope="full", world=2)["tok_speedup"], 7 / 3
        )
        svg = chart(data)
        self.assertIn("缺单卡基准", svg)
        self.assertIn("显存不足", svg)
        self.assertIn("记录不完整", svg)

    def test_integrity_checks(self):
        block, job = run("yu", 8, 4)
        for steps, jobs in [
            (block + block[:1], [job]),
            (block, [job, job]),
            (block, [dict(job, seed="42")]),
            (block, [dict(job, world="3")]),
            (block, [dict(job, monitor_s="20")]),
            (block, [dict(job, tokens="1")]),
            (block, [dict(job, job_busy="nan")]),
            (block[:-1] + [dict(block[-1], gen="9")], [job]),
            (block[:-1] + [dict(block[-1], mixed="25")], [job]),
        ]:
            with self.assertRaises(ValueError):
                summarize(steps, jobs)

    def test_full_grid_csv_and_xml(self):
        data = summarize(
            *inputs(
                *(
                    run(a, w, (160 if a == "verl" else 80) / w)
                    for w in WORLDS
                    for a in ARMS
                )
            )
        )
        for table in data.values():
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
            self.assertEqual(len(table), 10)
            self.assertTrue(all(r["status"] == "ok" for r in table))
        root = ElementTree.fromstring(chart(data))
        self.assertEqual(root.attrib["role"], "img")
        self.assertNotIn("缺测", chart(data))
        self.assertIn("缺测", chart(summarize([], [])))
