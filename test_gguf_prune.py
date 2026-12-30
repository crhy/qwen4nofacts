"""Checks gguf_prune.py on a small GGUF built here: order, router rows, metadata, byte equality, refusals.
Run: python3 -m unittest test_gguf_prune"""
import json, pathlib, shutil, subprocess, sys, tempfile, unittest
import numpy as np
import gguf_prune
from gguf import GGUFReader, GGUFWriter, quants
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import quant_shape_to_byte_shape

DIM, LAYERS, USED = 256, 3, 8                                       # hidden size, layers, experts a token uses
EXPS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
SHAPES = {"ffn_gate_exps.weight": (DIM, 4), "ffn_up_exps.weight": (DIM, 4), "ffn_down_exps.weight": (DIM, DIM)}   # as the reader reports them, expert axis last


def build(path, quant, n):
    """A tiny model: quantized expert tensors and a router per layer, plain tensors around them.
    Shapes are as the reader reports them, so the expert axis is last."""
    w = GGUFWriter(path, "testmoe", use_temp_file=True)
    w.add_uint32("testmoe.expert_count", n); w.add_uint32("testmoe.expert_used_count", USED)
    w.add_uint32("testmoe.block_count", LAYERS); w.add_string("general.name", "test")
    w.add_array("testmoe.tags", ["a", "b"]); w.add_array("testmoe.dims", [1, 2, 3])
    rng = np.random.default_rng(0)
    w.add_tensor("token_embd.weight", rng.normal(size=(DIM, 32)).astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
    for i in range(LAYERS):
        for name in EXPS:
            shape = SHAPES[name] + (n,)
            if quant == GGMLQuantizationType.F32:
                w.add_tensor(f"blk.{i}.{name}", rng.normal(size=shape).astype(np.float32), raw_shape=shape[::-1], raw_dtype=quant)
            else:
                block, size = GGML_QUANT_SIZES[quant]
                vals = rng.normal(size=shape).astype(np.float32)
                byte_shape = quant_shape_to_byte_shape(shape[::-1], quant)
                packed = (quants._type_traits[quant].quantize(vals.reshape((-1, block)))
                          if quant in (GGMLQuantizationType.Q8_0, GGMLQuantizationType.BF16)
                          else gguf_prune.repack(vals.reshape((-1, block)), quant))
                w.add_tensor(f"blk.{i}.{name}", packed.reshape(byte_shape),
                             raw_shape=byte_shape, raw_dtype=quant)
        w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", rng.normal(size=(n, DIM)).astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
        w.add_tensor(f"blk.{i}.attn_q.weight", rng.normal(size=(DIM, DIM)).astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def read(path):
    r = GGUFReader(path)
    return {t.name: (gguf_prune.elements(t), tuple(int(d) for d in t.shape)) for t in r.tensors}, r


class Test(unittest.TestCase):
    def setUp(self):
        self.d = pathlib.Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.d)

    def test_f32_bytes_are_copied(self):
        src, out = self.d / "a.gguf", self.d / "b.gguf"
        build(src, GGMLQuantizationType.F32, 256)
        keep = [[5, 2, 9, 0, 12, 1, 14, 7, 200, 33, 64, 128, 255, 100, 42, 77]] * LAYERS
        self.assertEqual(gguf_prune.prune(src, out, keep), 16)
        before, _ = read(src); after, r = read(out)
        self.assertEqual(int(r.fields["testmoe.expert_count"].contents()), 16)
        self.assertEqual(r.fields["testmoe.tags"].contents(), ["a", "b"])
        self.assertEqual(r.fields["testmoe.dims"].contents(), [1, 2, 3])
        self.assertTrue(np.array_equal(after["token_embd.weight"][0], before["token_embd.weight"][0]))
        for i in range(LAYERS):
            for name in EXPS:
                key = f"blk.{i}.{name}"
                self.assertTrue(np.array_equal(after[key][0], before[key][0][..., keep[i]]), f"{key} values and order")
                self.assertEqual(after[key][1], SHAPES[name] + (16,))
            self.assertTrue(np.array_equal(after[f"blk.{i}.ffn_gate_inp.weight"][0], before[f"blk.{i}.ffn_gate_inp.weight"][0][:, keep[i]]))
            self.assertTrue(np.array_equal(after[f"blk.{i}.attn_q.weight"][0], before[f"blk.{i}.attn_q.weight"][0]))

    def test_bf16_is_byte_exact_and_quantized_types_keep_values(self):
        for quant, n, keep_n in ((GGMLQuantizationType.BF16, 256, 16), (GGMLQuantizationType.Q8_0, 256, 32),
                                 (GGMLQuantizationType.IQ3_XXS, 512, 256)):
            src, out = self.d / f"{quant.name}.gguf", self.d / f"{quant.name}-cut.gguf"
            build(src, quant, n)
            block = GGML_QUANT_SIZES[quant][0] if quant != GGMLQuantizationType.F32 else 1
            keep = [list(range(s, s + keep_n)) for s in (0, block, 0)]      # aligned to the block: byte-exact slicing
            self.assertEqual(gguf_prune.prune(src, out, keep), keep_n)
            before, _ = read(src); after, _ = read(out)
            for i in range(LAYERS):
                for name in EXPS:
                    key = f"blk.{i}.{name}"
                    want = before[key][0][..., keep[i]]
                    self.assertEqual(after[key][1], SHAPES[name] + (keep_n,), f"{quant.name} {key}")
                    if quant == GGMLQuantizationType.BF16:
                        self.assertTrue(np.array_equal(after[key][0], want), f"{quant.name} {key}")       # copied bytes, no re-encoding
                    else:
                        self.assertTrue(np.allclose(after[key][0], want, rtol=0.05, atol=0.05 * np.abs(want).max()),
                                        f"{quant.name} {key} values")
                self.assertTrue(np.array_equal(after[f"blk.{i}.ffn_gate_inp.weight"][0], before[f"blk.{i}.ffn_gate_inp.weight"][0][:, keep[i]]))

    def test_refusals(self):
        src, out = self.d / "r.gguf", self.d / "r-cut.gguf"
        build(src, GGMLQuantizationType.F32, 256)
        good = [list(range(16))] * LAYERS
        for keep, why in ((good[:2], "layers"), ([list(range(16)), list(range(15)), list(range(16))], "same number"),
                          ([list(range(7))] * LAYERS, "fewer"), ([[0, 0] + list(range(1, 15))] * LAYERS, "twice"),
                          ([[0, 1] + list(range(2, 15)) + [256]] * LAYERS, "outside")):
            try:
                gguf_prune.prune(src, out, keep)
            except ValueError as e:
                self.assertIn(why, str(e))
            else:
                self.fail(f"accepted {why}: {keep}")
            self.assertFalse(out.exists())
        gguf_prune.prune(src, out, good)
        try:
            gguf_prune.prune(src, out, good)
        except ValueError as e:
            self.assertIn("already exists", str(e))
        else:
            self.fail("overwrote an existing file")
        self.assertTrue(out.exists())

    def test_cli(self):
        src, out, kf = self.d / "c.gguf", self.d / "c-cut.gguf", self.d / "keep.json"
        build(src, GGMLQuantizationType.F32, 256)
        kf.write_text(json.dumps([list(range(8)), list(range(2, 10)), list(range(10, 18))]))
        run = lambda *a: subprocess.run([sys.executable, "gguf_prune.py", *map(str, a)], capture_output=True, text=True,
                                        cwd=pathlib.Path(__file__).parent)
        self.assertIn("give one of", run(src, "--out", out).stderr)
        self.assertEqual(run(src, "--keep-file", kf, "--out", out).returncode, 0)
        self.assertEqual(run(src, "--keep-file", kf, "--out", out).returncode, 1)
        after, _ = read(out)
        self.assertEqual(after["blk.0.ffn_gate_inp.weight"][1], (DIM, 8))
        self.assertEqual(after["blk.2.ffn_down_exps.weight"][1], (DIM, DIM, 8))
        self.assertTrue(np.array_equal(after["blk.1.ffn_gate_exps.weight"][0], read(src)[0]["blk.1.ffn_gate_exps.weight"][0][..., 2:10]))


if __name__ == "__main__":
    unittest.main()