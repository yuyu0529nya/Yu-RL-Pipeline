import tempfile
import unittest
from pathlib import Path

from experiments.framework_export import score
from experiments.framework_report import compare
from experiments.long_report import read


class FrameworkTests(unittest.TestCase):
    def test_first_closed_call_only(self):
        gold = {"name": "lookup", "arguments": {"id": 8}}
        answer = 'lookup", "arguments":{"id":8}}'
        self.assertEqual(score(answer, gold), 0)
        self.assertEqual(score(answer + "</tool_call>trailing", gold), 1)
        self.assertEqual(score("wrong</tool_call>" + answer + "</tool_call>", gold), 0)

    def test_24_updates_and_order_check(self):
        scores = [[i // 4, int(i % 4 == 0), None] for i in range(2304)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "steps.txt").write_text(
                "".join(
                    f"step:{k} - training/global_step:{k} - prompt_length/mean:768 - "
                    "critic/score/mean:0.25 - timing_s/step:4 - response_length/mean:150 - "
                    "response_length/clip_ratio:0 - timing_s/gen:2 - timing_s/old_log_prob:0.5 - "
                    "timing_s/update_actor:1.5 - actor/grad_norm:np.float64(0.25)\n"
                    for k in range(1, 25)
                )
            )
            steps = read(path, 24, scores)
            self.assertEqual(steps[-1]["step"], 24)
            self.assertEqual(sum(r["mixed"] for r in steps), 576)
            scores[-1][0] = 0
            with self.assertRaises(AssertionError):
                read(path, 24, scores)

    def test_time_speedup_and_throughput_have_different_numerators(self):
        audit = [[i // 4, 0, 1, "h", i // 4] for i in range(2304)]

        def run(seconds, tokens):
            summary = {
                "arm": "a",
                "seconds": seconds,
                "tokens_s": tokens / seconds,
                "mixed_s": 10 / seconds,
                "tokens": tokens,
                "job_peak_MiB": 10,
                "seconds_per_step": seconds / 24,
                "gen_s": 1,
            }
            return ([{"seconds": seconds / 24}] * 24, summary, audit)

        delta = compare(run(96, 4000), run(48, 3000))
        self.assertEqual(delta["time_ratio"], 2)
        self.assertEqual(delta["time_saved_pct"], 50)
        self.assertEqual(delta["tokens_ratio"], 1.5)
        self.assertEqual(delta["faster_steps"], 24)
