"""SVG tests use in-memory tables only and never write a report or figure."""

import unittest
from xml.etree import ElementTree

from experiments import p211_chart as ch


def fixture():
    tables = {k: [] for k in ch.TABLES}
    for k in ch.CHECKS:
        for a, inc in zip(ch.ARMS, [1, 0, 2]):
            for seed in ch.SEED_KEYS:
                m = 3 if seed == "all" else 1
                bucket = []
                for b, n in ch.SIZES.items():
                    score = min(n, n // 2 + inc + k // 50) * m
                    row = {
                        "arm": a,
                        "seed": seed,
                        "step": k,
                        "turns": b,
                        "n": n * m,
                        "joint": score - m,
                        "call": score + m,
                        "correct": score,
                    }
                    bucket.append(row)
                    if k == 200 and seed == "all" and a == "yu":
                        tables["prior_changes"].append(
                            {
                                "arm": "yu",
                                "prior_arm": "yu",
                                "seed": "all",
                                "turns": b,
                                "metric": "count",
                                "n": n * m,
                                "prior_hits": score - 3,
                                "hits": score,
                                "gain": 4,
                                "loss": 1,
                                "both": score - 4,
                                "neither": n * m - score - 1,
                            }
                        )
                tables["count_curve"].extend(bucket)
                overall = {"arm": a, "seed": seed, "step": k, "turns": "all"}
                for field in ("n", "joint", "correct", "call"):
                    overall[field] = sum(r[field] for r in bucket)
                tables["count_curve"].append(overall)
    for metric in ("joint", "call"):
        v, _, y = [
            r[metric]
            for r in tables["count_curve"]
            if r["turns"] == "all" and r["seed"] == "all" and r["step"] == 200
        ]
        tables["intervals"].append(
            {
                "primary": 1,
                "reference": "verl",
                "split": "all",
                "metric": metric,
                "n": 2310,
                "ref_hits": v,
                "yu_hits": y,
                "pp": 100 * (y - v) / 2310,
                "lo": -2.04,
                "hi": 3.56,
            }
        )
    return {
        key: [{k: str(v) for k, v in r.items()} for r in data]
        for key, data in tables.items()
    }


class ChartTests(unittest.TestCase):
    def test_render_and_scales(self):
        data = fixture()
        svg = ch.chart(data)
        self.assertEqual(svg, ch.chart(data))
        root = ElementTree.fromstring(svg)
        panels = [
            line
            for line in root.findall(".//{*}polyline")
            if len(line.get("points").split()) == 7
        ]
        self.assertEqual(len(panels), 15)
        for arm in ch.ARMS:
            self.assertEqual(sum(p.get("data-arm") == arm for p in panels), 5)
        for p in panels:
            points = [float(x.split(",")[0]) for x in p.get("points").split()]
            self.assertAlmostEqual(
                points[1] - points[0], 2 * (points[-1] - points[-2]), delta=0.04
            )
        for label in (
            "1 条用户消息",
            "至少 4 条用户消息",
            "180 次预测",
            "198 次预测",
            "1,539 次预测",
            "393 次预测",
            "改对 4 条，改错 1 条",
            "[-2.04, +3.56]",
            "Yu 独立采样",
            "Yu 分层采样",
        ):
            self.assertIn(label, svg)

    def test_inconsistent_triplets_or_history_are_rejected(self):
        for name, field in [
            ("count_curve", "n"),
            ("count_curve", "correct"),
            ("prior_changes", "gain"),
            ("prior_changes", "prior_hits"),
            ("intervals", "yu_hits"),
            ("intervals", "pp"),
        ]:
            with self.subTest(name=name, field=field):
                data = fixture()
                data[name][0][field] = "905"
                with self.assertRaises(AssertionError):
                    ch.chart(data)

    def test_duplicate_or_missing_row(self):
        for name in ch.TABLES:
            for duplicate in (True, False):
                data = fixture()
                if duplicate:
                    data[name].append(data[name][-1])
                else:
                    data[name].pop()
                with self.assertRaises(AssertionError):
                    ch.chart(data)
