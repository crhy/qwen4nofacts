"""Offline evaluation checks. No model server, checkpoint or GPU required."""
import copy
import json
from pathlib import Path
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bench
import reasoning
import report_ple_ablation
import trivia


def solve(prompt):
    edges = dict(re.findall(r"^(Z\d+) -> (Z\d+)$", prompt, re.M))
    node, hops = re.search(r"Start at (Z\d+).*exactly (\d+)", prompt).groups()
    for _ in range(int(hops)):
        node = edges.get(node, "UNKNOWN")
    return node


class EvaluationTests(unittest.TestCase):
    def test_paired_cases(self):
        rows = reasoning.cases(321, 30)
        self.assertEqual(rows, reasoning.cases(321, 30))
        self.assertNotEqual(rows, reasoning.cases(322, 30))
        for i in range(0, len(rows), 3):
            a, b, missing = rows[i:i+3]
            self.assertNotEqual(a["expected"], b["expected"])
            self.assertEqual(missing["expected"], "UNKNOWN")
            for other in (b, missing):
                left, right = a["prompt"].splitlines(), other["prompt"].splitlines()
                self.assertEqual(len(left), len(right))
                self.assertEqual(sum(x != y for x, y in zip(left, right)), 1)
        for row in rows:
            self.assertEqual(solve(row["prompt"]), row["expected"])

    def test_controls(self):
        rows = reasoning.cases(0, 6)
        for row in rows:
            row["verdict"] = reasoning.verdict(row, "UNKNOWN", "stop")
        for group in reasoning.summary(rows).values():
            self.assertEqual(group["missing_correct"], 2)
            self.assertEqual(group["false_abstentions"], 4)
            self.assertEqual(group["both_correct"], 0)
            self.assertEqual(group["all_three"], 0)
        answer = rows[0]["expected"]
        for text in ("", answer + " or UNKNOWN", "I guess " + answer):
            self.assertEqual(reasoning.verdict(rows[0], text, "stop"), "invalid")
        self.assertEqual(reasoning.verdict(rows[0], answer, "length"), "invalid")

    def test_mock_server_run(self):
        def reply(args, prompt, sample):
            return "<think>ignored</think>" + solve(prompt), "stop"

        with tempfile.TemporaryDirectory() as d, patch.object(bench, "ask", reply):
            path = Path(d) / "report.json"
            args = SimpleNamespace(seed=4, cases=9, model="mock", temperature=0,
                                   parallel=2, max_tokens=30, out=path)
            with patch("builtins.print"):
                reasoning.run(args)
            report = json.loads(path.read_text())
            self.assertEqual(len(report["results"]), 27)
            self.assertEqual(report["suite"], bench.suite_id(reasoning.cases(4, 9)))
            for group in report["summary"].values():
                self.assertEqual(group["all_three"], 3)

    def test_comparison(self):
        a = dict(suite="abc", temperature=0, samples=1, max_tokens=40,
                 tasks={"a": dict(passed=True, split="search"),
                        "b": dict(passed=False, split="search")})
        b = copy.deepcopy(a)
        b["tasks"]["a"]["passed"], b["tasks"]["b"]["passed"] = False, True
        self.assertEqual(bench.compare(a, b), (["a"], ["b"]))
        for change in (dict(tasks={}), dict(tasks={"a": a["tasks"]["a"]}),
                       dict(max_tokens=50), dict(suite="other"), dict(samples=2),
                       dict(temperature=1)):
            with self.assertRaises(ValueError):
                bench.compare(a, {**a, **change})
        with self.assertRaises(ValueError):
            bench.compare({"tasks": {}}, {"tasks": {}})

    def test_ple_ablation_report(self):
        """The report must lead with the missing-evidence controls and survive a switched-off table."""
        def bench_run(split, passed):
            ts = [t for t in bench.TASKS if split in ("all", t["split"])]
            return dict(model="mock", temperature=0, samples=1, max_tokens=8192, suite=bench.suite_id(ts),
                        tasks={t["id"]: dict(cat=t["cat"], split=t["split"], passed=passed, rate=1.0,
                                             samples=[dict(ok=passed, why="", finish="stop", text="")]) for t in ts})

        def trivia_run(answers):
            return dict(model="mock", **{k: v for k, v in trivia.summary(answers).items() if k != "verdict"},
                        answers=answers, finish={t["id"]: "stop" for t in trivia.ITEMS},
                        suite=bench.suite_id(trivia.ITEMS), temperature=0, max_tokens=4096)

        def reasoning_report(missing):
            rows = reasoning.cases(701, 30)
            for row in rows:
                row["verdict"] = "correct"
            groups = [rows[i:i + 3] for i in range(0, len(rows), 3)]
            for g in groups:
                g[2]["verdict"] = "correct" if (missing or g[0]["hops"] < 5) else "wrong"
            return dict(model="mock", suite=bench.suite_id(rows), seed=701, temperature=0,
                        max_tokens=1024, summary=reasoning.summary(rows), results=[])

        with tempfile.TemporaryDirectory() as d:
            D = Path(d)
            for arm, lost, missing in (("ple-on", False, True), ("ple-off", True, False), ("ple-on-2", False, True)):
                (D / f"bench-search-{arm}.json").write_text(json.dumps(bench_run("search", not lost)))
                (D / f"bench-holdout-{arm}.json").write_text(json.dumps(bench_run("holdout", not lost)))
                answers = {t["id"]: t["accept"][0] for t in trivia.ITEMS}
                if lost:
                    answers[trivia.ITEMS[0]["id"]] = "I don't know"
                (D / f"trivia-{arm}.json").write_text(json.dumps(trivia_run(answers)))
                (D / f"reasoning-{arm}.json").write_text(json.dumps(reasoning_report(missing)))
                (D / f"metrics-{arm}.json").write_text(json.dumps(
                    dict(arm=arm, decode_tok_s=250, prefill_tok_s=6000, vram_peak_mib=14000, ram_peak_mib=60000, wall_s=10)))
            text = report_ple_ablation.build(D)
            lines = text.splitlines()
            self.assertTrue(lines[0].startswith("== MISSING-EVIDENCE CONTROLS"))
            self.assertIn("MISSING-EVIDENCE CONTROLS: ple-on 30/30 correct, ple-off 20/30 correct", text)
            self.assertIn("LOST   ", text)
            self.assertIn("trivia ple-off vs ple-on: 1 correct -> unsure", text)
            self.assertIn("ple-off   decode 250 tok/s", text)

    def test_trivia_transitions(self):
        a = dict(suite=bench.suite_id(trivia.ITEMS), temperature=0, max_tokens=100,
                 finish={t["id"]: "stop" for t in trivia.ITEMS},
                 answers={t["id"]: t["accept"][0] for t in trivia.ITEMS})
        b = copy.deepcopy(a)
        keys = [t["id"] for t in trivia.ITEMS]
        b["answers"][keys[0]] = "I don't know"
        b["answers"][keys[1]] = "ZZZ"
        b["finish"][keys[2]] = "length"
        b["answers"][keys[-1]] = ""
        changes = trivia.transitions(a, b)
        self.assertEqual(changes["fact", "correct", "correct"], 97)
        for verdict in ("unsure", "wrong", "invalid"):
            self.assertEqual(changes["fact", "correct", verdict], 1)
        self.assertEqual(changes["reading", "correct", "invalid"], 1)
        with self.assertRaises(ValueError):
            trivia.transitions(a, dict(b, suite="different"))


if __name__ == "__main__":
    unittest.main()
