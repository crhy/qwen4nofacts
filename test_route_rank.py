"""Checks for route_rank.py on a synthetic trace. No engine, model server or GPU required."""
import json
import pathlib
import struct
import tempfile
import unittest

import route_rank


def record(layer, ids, weights):
    return struct.pack("<ii", layer, len(ids)) + struct.pack("<%di" % len(ids), *ids) \
        + struct.pack("<%df" % len(weights), *weights)


def dump(rows):
    return b"".join(record(l, ids, w) for l, ids, w in rows)


class RankTests(unittest.TestCase):
    def setUp(self):
        self.d = pathlib.Path(tempfile.mkdtemp())
        # task A (algorithms): 4 positions per layer, prompt = first 2. task B (parsing): 3 positions, prompt = first 1.
        a = dump([(0, [3, 7], [0.5, 0.25]), (0, [3, 9], [0.5, 0.25]),
                  (0, [7, 9], [0.6, 0.4]), (0, [3, 7], [0.7, 0.3]),
                  (1, [1, 2], [0.9, 0.1]), (1, [1, 2], [0.9, 0.1]),
                  (1, [2, 3], [0.5, 0.5]), (1, [1, 3], [0.8, 0.2])])
        b = dump([(0, [5], [0.8]), (0, [5], [0.2]), (0, [5, 7], [0.3, 0.7]),
                  (1, [1], [0.4]), (1, [2], [0.6]), (1, [1, 2], [0.5, 0.5])])
        (self.d / "a.bin").write_bytes(a)
        (self.d / "b.bin").write_bytes(b)
        meta = self.d / "meta.jsonl"
        meta.write_text(json.dumps(dict(task="algorithms/x", cat="algorithms", dump=str(self.d / "a.bin"),
                                        prompt_positions=2)) + "\n"
                        + json.dumps(dict(task="parsing/y", cat="parsing", dump=str(self.d / "b.bin"),
                                          prompt_positions=1)) + "\n")
        self.meta = str(meta)

    def test_stream_matches_whole_read(self):
        full = list(route_rank.read_dump(self.d / "a.bin"))
        chunks = list(route_rank.read_dump(self.d / "a.bin", chunk=5))
        self.assertEqual(full, chunks)
        self.assertEqual(len(full), 8)
        self.assertEqual(full[0], (0, [3, 7], [0.5, 0.25]))

    def test_prompt_answer_split_and_totals(self):
        _, per_task, combined = route_rank.collect(self.meta)
        s = combined[0][3]
        self.assertEqual(s["c"], 3)
        self.assertAlmostEqual(s["w"], 1.7)
        self.assertEqual((s["pc"], s["ac"]), (2, 1))
        self.assertAlmostEqual(s["pw"], 1.0)
        self.assertAlmostEqual(s["aw"], 0.7)
        b = per_task[1][1][0][5]
        self.assertEqual((b["pc"], b["ac"]), (1, 2))
        self.assertAlmostEqual(b["w"], 1.3)

    def test_categories(self):
        _, _, combined = route_rank.collect(self.meta)
        self.assertEqual(sorted(combined[0][3]["cats"]), ["algorithms"])
        self.assertAlmostEqual(combined[0][3]["cats"]["algorithms"][0], 1.7, places=5)
        self.assertEqual(combined[0][3]["cats"]["algorithms"][1], 3)
        self.assertAlmostEqual(combined[0][5]["cats"]["parsing"][0], 1.3, places=5)
        self.assertEqual(combined[0][5]["cats"]["parsing"][1], 3)
        self.assertAlmostEqual(combined[0][7]["cats"]["algorithms"][0], 1.15, places=5)
        self.assertAlmostEqual(combined[0][7]["cats"]["parsing"][0], 0.7, places=5)

    def test_single_category_and_halves(self):
        _, per_task, combined = route_rank.collect(self.meta)
        single = {l: sorted(e for e, s in combined[l].items() if len(s["cats"]) == 1) for l in combined}
        self.assertEqual(single[0], [3, 5, 9])
        self.assertEqual(single[1], [3])
        halves = route_rank.bottom_half_agreement(per_task)
        self.assertIsNotNone(halves)
        j, o, n = halves
        self.assertEqual(n, 2)
        self.assertTrue(0 <= j <= o <= 1)

    def test_rank_writes_json(self):
        out = self.d / "rank.json"
        args = type("A", (), dict(meta=self.meta, out=str(out), top=3))()
        route_rank.cmd_rank(args)
        r = json.loads(out.read_text())
        self.assertEqual(r["ranking"], "usage")
        self.assertIn("not REAP", r["note"])
        self.assertEqual(r["tasks"], 2)
        self.assertIn("3", r["layers"]["0"])
        self.assertEqual(r["single_category_experts"]["1"], [3])
        self.assertIn("mean_jaccard", r["halves_bottom_25_percent"])


class TokenizeTests(unittest.TestCase):
    def test_bpe_and_specials(self):
        d = pathlib.Path(tempfile.mkdtemp()) / "tokenizer"
        d.mkdir(parents=True)
        vocab = {"<|im_start|>": 0, "<|im_end|>": 1, "<think>": 2, "</think>": 3, "h": 10, "i": 11, "hi": 12}
        (d / "vocab.json").write_text(json.dumps(vocab))
        (d / "merges.txt").write_text("#version: 0.1\nh i\n")
        (d / "tokenizer.json").write_text("{}")
        vocab_, rank, pre = route_rank.load_tokenizer(d)
        ids = route_rank.tokenize_prompt("hi", vocab_, rank, pre, "xhigh")
        self.assertEqual(ids[0], 0)
        self.assertEqual(ids[-1], 2)
        self.assertIn(12, ids)


if __name__ == "__main__":
    unittest.main()