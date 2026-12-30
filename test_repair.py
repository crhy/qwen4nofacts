# SPDX-License-Identifier: LicenseRef-rhY-1.0 OR GPL-3.0-or-later
"""Checks repair.py on a tiny random Qwen 4 model, on CPU. Run: python3 test_repair.py"""
import argparse, json, pathlib, tempfile
from unittest.mock import patch
import torch
from transformers import AutoModelForCausalLM, Qwen4MoeTextConfig
import bench, repair, trivia
torch.set_num_threads(1)                                     # far faster for tiny tensors

class Tok:
    eos_token_id = 0
    def apply_chat_template(s, m, **k): return "U:" + m[0]["content"] + "\nA:"
    def __call__(s, t, **k): return {"input_ids": [min(ord(c), 127) for c in t]}

# test questions and repeats never reach the training data; blank and cut-off answers are dropped
ok = "Write a function that doubles every number in a list."
assert repair.clean([ok, ok, " ", bench.prompt_for(bench.TASKS[0]), "Please help. " + bench.prompt_for(bench.TASKS[50]), trivia.ITEMS[0]["prompt"]]) == [ok]
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); (d / "p").write_text("".join(json.dumps({"prompt": x}) + "\n" for x in (ok, "blank", "long")))
    says = {ok: ("<think>hm</think> def f(x): ...", "stop"), "blank": (" ", "stop"), "long": ("def", "length")}
    with patch.object(bench, "ask", lambda a, p, i: says[p]): repair.collect(argparse.Namespace(prompts=d / "p", out=d / "o", parallel=2))
    assert [json.loads(l) for l in (d / "o").read_text().splitlines()] == [dict(prompt=ok, answer="def f(x): ...")]

torch.manual_seed(0)
c = Qwen4MoeTextConfig(vocab_size=128, hidden_size=32, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_key_head_dim=8,
    linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=4,
    num_experts_per_tok=2, hc_lowrank=8, indexer_head_dim=16, indexer_n_heads=2, eos_token_id=0, pad_token_id=0)
m = AutoModelForCausalLM.from_config(c, dtype=torch.bfloat16)                        # the precision real checkpoints use
old = {k: v.clone() for k, v in m.state_dict().items()}
a = argparse.Namespace(rank=4, lr=1e-2, epochs=6, batch=4, max_len=64, seed=0)
start, end = repair.train(m, Tok(), [dict(prompt=f"n{i}", answer="x = 1") for i in range(40)] + [dict(prompt="p" * 99, answer="y")], a)
assert end < start - 0.3, (start, end)                                              # the frozen random output layer limits how low it can go
new = m.state_dict(); assert new.keys() == old.keys() and all(new[k].dtype == old[k].dtype for k in old)
diff = {k for k in old if not torch.equal(old[k], new[k])}
assert not any(".experts." in k or "embed" in k or "lm_head" in k for k in diff)     # experts and vocabulary stay frozen
assert sum(k.endswith("mlp.gate.weight") for k in diff) == 4 and any("shared_expert." in k for k in diff)
with tempfile.TemporaryDirectory() as d:                                              # the saved model is the trained one
    m.save_pretrained(d); r = AutoModelForCausalLM.from_pretrained(d, dtype="auto").eval(); m.eval(); ids = torch.randint(1, 128, (2, 24))
    with torch.no_grad(): assert torch.equal(r(input_ids=ids, use_cache=False).logits, m(input_ids=ids, use_cache=False).logits)
print("all repair checks passed")
