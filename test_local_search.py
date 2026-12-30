"""Checks local_search.py against a fake server and a fake pruner: ranking, the cut, keep or undo,
the halved step, resuming, and the random arm. No engine, no GPU, no 15 GB model.
Run: python3 -m unittest test_local_search"""
import http.server, json, pathlib, shutil, struct, tempfile, threading, unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import bench, local_search
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGMLQuantizationType
import gguf_prune

PICKS = [t for t in bench.TASKS if t["split"] == "search" and t["lang"] in ("python", "sql", "bash")][:6]
assert len(PICKS) >= 4
FENCE = bench.FENCE


def answer(t, ok):
    body = t["ref"] if ok else ("print(1)" if t["lang"] == "python" else "SELECT 1")
    return f"```{FENCE[t['lang']]}\n{body}\n```"


class Handler(http.server.BaseHTTPRequestHandler):
    text = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = json.dumps({"choices": [{"message": {"content": self.text[body["messages"][0]["content"]],
                                       "finish_reason": "stop"}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


def fake_server():
    Handler.text = {bench.prompt_for(t): answer(t, True) for t in PICKS}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def fake_cut(source, out, keep, jobs=1):
    pathlib.Path(out).write_text(json.dumps(keep))
    return len(keep[0])


def dump(path, layers, n, weights):
    """A --dump-routing trace: one record per layer per position, as route_rank.py reads it."""
    with open(path, "wb") as f:
        for pos in range(4):
            for l in range(layers):
                ids = sorted(range(n), key=lambda e: -weights[l][e])[:8]
                f.write(struct.pack("<ii", l, len(ids)))
                f.write(struct.pack("<%di" % len(ids), *ids))
                f.write(struct.pack("<%df" % len(ids), *[weights[l][e] for e in ids]))


class Tests(unittest.TestCase):
    def setUp(self):
        self.d = pathlib.Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.d)
        self.gguf = self.d / "m.gguf"; self.gguf.write_bytes(b"x" * 1024)
        self.cfg = self.d / "cfg.json"
        self.cfg.write_text(json.dumps(dict(args=["--native", "old.gguf", "--pack", "oldpack",
                                                 "--expert-profile", "p.bin", "--kv", "q4_0"], port=8080)))
        self.meta = self.d / "meta.jsonl"
        w = [[float(i + 1) for i in range(16)] for _ in range(3)]
        dump(self.d / "trace.bin", 3, 16, w)
        self.meta.write_text(json.dumps(dict(task="x", cat="algorithms", dump=str(self.d / "trace.bin"),
                                             prompt_positions=2)) + "\n")

    def args(self, **over):
        a = dict(run=str(self.d / "run"), gguf=str(self.gguf), pack=str(self.d / "pack"), strata_dir=str(self.d),
                 cfg=str(self.cfg), meta=str(self.meta), arm="usage", seed=0, step=0.5, allow_lost=0,
                 min_experts=2, experts=16, layers=3, used=2, jobs=1, model="local", port=8099,
                 max_tokens=64, temperature=0.0, parallel=2, timeout=60, python="python3", forget=False)
        a.update(over)
        return SimpleNamespace(**a)

    def run_loop(self, a, fail=()):
        """The loop with serve, pack, cut and score faked. score passes every task except, on the first
        trial after the baseline, the one named in fail."""
        calls = {"n": 0}

        def score(url, model, ids, a):
            res = {i: True for i in ids}
            if fail and calls["n"] == 2:                       # the baseline uses two score calls
                res[fail[0]] = False
            calls["n"] += 1
            return res

        with patch.object(bench, "TASKS", PICKS), patch.object(local_search, "serve", lambda *a, **k: None), \
                patch.object(local_search, "pack", lambda g, b, o, p: str(o)), \
                patch.object(local_search, "cut", fake_cut), \
                patch.object(local_search, "score", score), patch("builtins.print"):
            st = local_search.loop(a)
        return st

    def test_score_passes_the_references(self):
        srv, url = fake_server()
        try:
            got = local_search.score(url, "m", [t["id"] for t in PICKS], self.args())
            self.assertEqual(got, {t["id"]: True for t in PICKS})
        finally:
            srv.shutdown()

    def test_ranking_and_keeps(self):
        keep0 = [list(range(16))] * 3
        order = local_search.ranking(str(self.meta), keep0, "usage", 0)
        self.assertEqual(order[0][:3], [15, 14, 13])                      # the heaviest experts first
        keep = local_search.keep_lists(order, 4)
        self.assertEqual([len(k) for k in keep], [12] * 3)
        self.assertEqual(keep[1], sorted(order[1][:12]))
        rnd = local_search.ranking("", keep0, "random", 7)
        self.assertEqual(sorted(rnd[0]), list(range(16)))
        self.assertNotEqual(rnd, local_search.ranking("", keep0, "random", 8))
        with self.assertRaises(ValueError):
            local_search.ranking("", keep0, "usage", 0)

    def test_config_drops_the_profile_and_points_at_the_cut(self):
        c = json.loads(local_search.config(str(self.cfg), 9001, "cut.gguf", "pack-cut", "cut-12").read_text())
        self.assertEqual(c["args"][c["args"].index("--native") + 1], "cut.gguf")
        self.assertEqual(c["args"][c["args"].index("--pack") + 1], "pack-cut")
        self.assertNotIn("--expert-profile", c["args"])
        self.assertEqual(c["port"], 9001)

    def test_loop_keeps_undos_and_halves_the_step(self):
        a = self.args()
        st = self.run_loop(a, fail=())
        self.assertEqual([e["what"] for e in st["log"]], ["16 -> 8", "8 -> 2"])
        self.assertTrue(all(e["accepted"] for e in st["log"]))
        self.assertEqual(st["keep"][0], [14, 15])                         # the two heaviest experts
        self.assertTrue(st["done"])

        b = self.args(run=str(self.d / "run2"), fail=("algorithms/merge_intervals",))
        st2 = self.run_loop(b, fail=("algorithms/merge_intervals",))
        self.assertEqual([e["accepted"] for e in st2["log"]], [False, True, True, True, True])
        self.assertEqual(st2["log"][0]["lost"], ["algorithms/merge_intervals"])
        self.assertEqual([e["what"] for e in st2["log"]],
                         ["16 -> 8", "16 -> 12", "12 -> 8", "8 -> 4", "4 -> 2"])
        self.assertEqual(st2["keep"][0], [14, 15])

    def test_resume_continues_from_state(self):
        a = self.args(run=str(self.d / "res"))
        first = self.run_loop(a)
        self.assertTrue(first["done"])
        with patch.object(bench, "TASKS", PICKS), patch("builtins.print"):
            again = local_search.loop(a)
        self.assertEqual(len(again["log"]), len(first["log"]))            # no second baseline, no new trials
        b = self.args(run=str(self.d / "res"), step=0.25)
        with self.assertRaises(ValueError):
            local_search.loop(b)

    def test_cut_writes_a_real_gguf(self):
        src = self.d / "real.gguf"
        w = GGUFWriter(src, "testmoe", use_temp_file=True)
        w.add_uint32("testmoe.expert_count", 16); w.add_uint32("testmoe.expert_used_count", 8)
        w.add_uint32("testmoe.block_count", 3); w.add_string("general.name", "t")
        rng = np.random.default_rng(0)
        w.add_tensor("token_embd.weight", rng.normal(size=(256, 8)).astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
        for i in range(3):
            for name, shape in (("ffn_gate_exps", (2, 16, 256)), ("ffn_up_exps", (2, 16, 256)),
                                ("ffn_down_exps", (2, 4, 256))):
                w.add_tensor(f"blk.{i}.{name}.weight", rng.normal(size=shape).astype(np.float32),
                             raw_shape=shape[::-1], raw_dtype=GGMLQuantizationType.F32)
            w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", rng.normal(size=(2, 256)).astype(np.float32),
                         raw_shape=(256, 2), raw_dtype=GGMLQuantizationType.F32)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        keep = [[15, 14, 13, 12, 11, 10, 9, 8]] * 3
        for jobs in (1, 2):
            out = self.d / f"cut{jobs}.gguf"
            self.assertEqual(local_search.cut(str(src), out, keep, jobs), 8)
            r = GGUFReader(out)
            self.assertEqual(int(r.fields["testmoe.expert_count"].contents()), 8)
            self.assertEqual(int(r.fields["testmoe.block_count"].contents()), 3)
            t = [t for t in r.tensors if t.name == "blk.1.ffn_gate_exps.weight"][0]
            self.assertEqual(tuple(int(d) for d in t.shape), (2, 16, 8))
            gate = [t for t in GGUFReader(src).tensors if t.name == "blk.1.ffn_gate_exps.weight"][0]
            self.assertTrue(np.allclose(gguf_prune.elements(t)[0], gguf_prune.elements(gate)[0][..., keep[0]]))
            with self.assertRaises(ValueError):
                local_search.cut(str(src), out, keep, jobs)

    def test_estimate_runs_on_the_real_file(self):
        real = pathlib.Path("/media/rhy/data/Models/Swift-Qwen4-Heretic/swift-heretic-trunk40.gguf")
        if not real.exists():
            self.skipTest("the local model is not on this machine")
        log = pathlib.Path("/media/rhy/data/strata-qwen4/wt-main/terminal/strata-swift-heretic.log")
        a = SimpleNamespace(gguf=str(real), log=str(log) if log.exists() else None, jobs=8, step=0.125,
                            min_experts=48, max_tokens=64, parallel=4, run=str(self.d))
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            local_search.estimate(a)
        out = buf.getvalue()
        self.assertIn("256 experts per layer", out)
        self.assertIn("13.", out)                                          # the first cut is about 13.5 GB
        self.assertIn("20 GB floor", out)


if __name__ == "__main__":
    unittest.main()