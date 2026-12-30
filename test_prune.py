# SPDX-License-Identifier: LicenseRef-rhY-1.0 OR GPL-3.0-or-later
"""Checks prune.py on a tiny random Qwen 4 model, on CPU. Run: python3 test_prune.py"""
import argparse, collections, json, pathlib, tempfile
import torch
from transformers import AutoModelForCausalLM, Qwen4MoeTextConfig
import bench, prune, trivia
torch.set_num_threads(1)                                     # far faster for tiny tensors

class Tok:                                                   # character tokenizer: enough to drive the real code
    pad_token_id = eos_token_id = 0
    def apply_chat_template(s, m, **k): return "U:" + m[0]["content"][:40] + "\nA:"
    def __call__(s, t, **k): return {"input_ids": [min(ord(c), 127) for c in t]}
    def decode(s, r, **k): return "".join(chr(int(x) % 128) for x in r)
    def save_pretrained(s, d): pass

def tiny():
    torch.manual_seed(0)
    c = Qwen4MoeTextConfig(vocab_size=128, hidden_size=32, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=8,
        num_experts_per_tok=2, hc_lowrank=8, ple_layer_ids=[1], ple_embed_dim=32, ngram_vocab_size_base=50, heads_per_ngram=2, split_ngram_parts=2, indexer_head_dim=16,
        indexer_n_heads=2, eos_token_id=0, pad_token_id=0)
    m = AutoModelForCausalLM.from_config(c).float()
    for q in m.parameters():
        if q.dim() > 1: torch.nn.init.normal_(q, std=0.3)
    return prune.Engine(m, Tok())

ids = torch.randint(1, 128, (2, 24)); logits = lambda m: m(input_ids=ids, use_cache=False).logits.detach()
e = tiny(); full = logits(e.model); allk = [list(range(8))] * 4; keep = [[0, 2, 3, 5, 7], [1, 2, 3, 4, 5], [0, 1, 2, 6, 7], [3, 4, 5, 6, 7]]

# removing experts must equal blocking them in the router of the full model
hs = [b.gate.register_forward_hook(lambda g, a, o, k=k: (lambda w: (o[0], (w[0] / w[0].sum(-1, keepdim=True)), w[1]))(
      o[0].masked_fill(~torch.isin(torch.arange(8), torch.tensor(k)), -1e9).softmax(-1).topk(2, -1))) for b, k in zip(e.blocks, keep)]
want = logits(e.model); [h.remove() for h in hs]
e.apply(keep, True); cut = logits(e.model)
assert torch.allclose(cut, want, atol=1e-4) and not torch.allclose(cut, full, atol=1e-2)
e.apply(keep, False); bare = logits(e.model); assert not torch.allclose(bare, cut, atol=1e-2)
e.apply(allk, True); assert torch.equal(logits(e.model), full)                      # undo is exact
loss, use = e.loss_and_usage([([5, 6, 7], [8, 9, 10])]); assert all(abs(u.sum().item() - 6) < 1e-3 for u in use)
# REAP scores must equal running each chosen expert on its own, one token at a time
seen = []; h = e.blocks[1].experts.register_forward_pre_hook(lambda m, args: seen.append(args))
_, reap = e.loss_and_reap([([5, 6, 7], [8, 9, 10])]); h.remove(); x, ix, w = seen[0]; alone = collections.defaultdict(list)
with torch.inference_mode():
  for t in range(len(x)):
    for s in range(2): alone[ix[t, s].item()].append(e.blocks[1].experts(x[t:t + 1], ix[t:t + 1, s:s + 1], w[t:t + 1, s:s + 1]).norm().item())
assert len(x) == 6 and all(abs(reap[1][i].item() - (sum(alone[i]) / len(alone[i]) if alone[i] else 0)) < 1e-4 for i in range(8))
# one expert with huge outputs is found, by its original number, and never cut however low it scores
e.apply(keep, True); b = e.blocks[1].experts; old = b.down_proj.data.clone()
rows = [([5, 6, 7], [8, 9, 10])]; seen.clear(); h = b.register_forward_pre_hook(lambda m, args: seen.append(args)); e._loss(rows); h.remove()
s = seen[0][1][0, 0].item(); b.down_proj.data[s] *= 1000
assert e.super_experts(rows) == [[], [keep[1][s]], [], []]; b.down_proj.data = old; e.apply(allk, True)
assert prune.choose([[2, 4, 6, 8]], [torch.tensor([.1, .4, .3, .2])], [[2]], 2) == [[2, 4]]
assert prune.choose([[2, 4, 6, 8]], [torch.tensor([.1, .4, .3, .2])], [[]], 2) == [[4, 6]]
# With normalization disabled the selected probabilities need not sum to one.
for block in e.blocks:
    block.gate.norm_topk_prob = False
_, raw = e.loss_and_usage([([5, 6, 7], [8, 9, 10])])
assert all(0 < u.sum().item() < 6 for u in raw)
for block in e.blocks:
    block.gate.norm_topk_prob = True
for bad in ([0, 0], [-1, 2], [1, 8]):
    try:
        e.apply([bad] * 4, False)
    except ValueError:
        assert e.now == allk and torch.equal(logits(e.model), full)
    else:
        raise AssertionError("invalid experts accepted")
assert len(e.generate(["a", "bbb", "cc"], 2, 5, False)) == 3

# an exported model reloads as a normal, smaller model with identical output
with tempfile.TemporaryDirectory() as d:                     # calibration takes code and skips prose
    for f in ("a.py", "b.c", "README.md", "notes.TXT"): (pathlib.Path(d) / f).write_text("x = 1\n" * 20)
    assert len(prune.calibration(e, d, 64)) == 2 and len(prune.calibration(e, d, 1)) == 1
with tempfile.TemporaryDirectory() as d:
    size = sum(p.numel() for p in e.model.parameters())
    prune.export(e, dict(keep=keep, ple=False), d)
    m = AutoModelForCausalLM.from_pretrained(d).float().eval()
    assert m.config.num_experts == 5 and sum(p.numel() for p in m.parameters()) < size and torch.allclose(logits(m), bare, atol=1e-4)

# the search accepts, halves, stops, logs and resumes correctly, using a scorer that breaks when too many experts go
e = tiny(); calls = []
def fake(engine, split, a, only=None, max_fail=None):
    if only and len(only) == 69 and "steady" not in engine.__dict__: engine.steady = 1; return {t: t != "sql/streaks" for t in only}, {}
    ts = only or [t["id"] for t in bench.TASKS if t["split"] == split]; calls.append(split)
    bad = len(engine.now[0]) < 4
    return {t: not (bad and i < 5) for i, t in enumerate(ts)}, {t: "x = 1" for t in ts}
fakequiz = lambda engine, a: trivia.summary({t["id"]: "I don't know" if len(engine.now[0]) < 8 else t["accept"][0] for t in trivia.ITEMS})
with tempfile.TemporaryDirectory() as d:
    a = argparse.Namespace(run=d, model="tiny", step=0.4, allow_lost=2, max_loss_rise=99, min_experts=0, milestone=2, batch=4, max_new=8, thinking=False, calib="bench.py", calib_pieces=64, rank="reap")
    st = prune.search(e, a, fake, fakequiz)
    assert len(st["keep"][0]) == 4 and st["ple"] is False and st["done"] and len(e.now[0]) == 4
    assert [x["accepted"] for x in st["log"] if "accepted" in x][-1] is False
    assert st["unsteady"] == ["sql/streaks"] and len(st["base"]) == 68 and "sql/streaks" not in st["answers"]
    assert st["trivia"]["known"] == 100 and st["log"][-1]["trivia"]["known"] == 0 and st["log"][-1]["trivia"]["unsure"] == 100
    assert json.loads((pathlib.Path(d) / "state.json").read_text())["keep"] == st["keep"]
    n = len(calls); e2 = tiny(); st2 = prune.search(e2, a, fake, fakequiz); assert st2["keep"] == st["keep"] and e2.now == e.now and calls[n:] == []; prune.report(st)
    assert st2["log"][-1]["lost"] == st2["log"][-1]["gained"] == []
    # Resume just after the first expert cut. The next accepted cut is a milestone.
    a.run = d + "/interrupted"
    def interrupted(engine, split, args, only=None, max_fail=None):
        if len(engine.now[0]) < 5:
            raise InterruptedError
        return fake(engine, split, args, only, max_fail)
    try:
        prune.search(tiny(), a, interrupted, fakequiz)
    except InterruptedError:
        pass
    else:
        raise AssertionError("did not simulate an interrupted search")
    def interrupt_report(engine, split, args, only=None, max_fail=None):
        if split == "holdout":
            raise InterruptedError
        return fake(engine, split, args, only, max_fail)
    try:
        prune.search(tiny(), a, interrupt_report, fakequiz)
    except InterruptedError:
        pass
    else:
        raise AssertionError("missed a milestone after resume")
    n = len(calls)
    continued = prune.search(tiny(), a, fake, fakequiz)
    assert calls[n] == "holdout" and "pending_holdout" not in continued
    assert continued["keep"] == st["keep"]
    assert any(event["what"] == "4 experts" for event in continued["log"])
    a.thinking = True
    try:
        prune.search(tiny(), a, fake, fakequiz)
    except ValueError as error:
        assert "settings" in str(error)
    else:
        raise AssertionError("resumed with changed generation settings")
    a.thinking = False
    a.run, a.rank = d + "/usage", "usage"; st = prune.search(tiny(), a, fake, fakequiz); assert len(st["keep"][0]) == 4
    a.run, a.max_loss_rise = d + "/b", -99                                           # an impossible loss limit must reject every cut
    st = prune.search(tiny(), a, fake, fakequiz); assert len(st["keep"][0]) == 8 and st["ple"] is True

# the memory-saving loss equals the plain calculation
r = [([5, 6, 7], list(range(1, 100)) * 4)]; lg = e.model(input_ids=torch.tensor([r[0][0] + r[0][1]]), use_cache=False).logits[0, 2:-1].detach()
assert abs(e._loss(r) - torch.nn.functional.cross_entropy(lg, torch.tensor(r[0][1])).item()) < 1e-4
# a hopeless cut stops after the first batch, starting with the tasks it was told to run first
ids_ = [t["id"] for t in bench.TASKS if t["split"] == "search"][::-1]
r, _ = prune.score(e, "search", argparse.Namespace(batch=4, max_new=4, thinking=False), ids_, 2); assert list(r) == ids_[:4]

# the real scorer runs end to end on real model output
r, _ = prune.score(e, "holdout", argparse.Namespace(batch=16, max_new=4, thinking=False)); assert len(r) == 31 and not any(r.values())
q = prune.quiz(e, argparse.Namespace(batch=40, max_new=4, thinking=False)); assert q["known"] + q["made_up"] + q["unsure"] == 100 and q["known"] < 5
print("all prune checks passed")
