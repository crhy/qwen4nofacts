#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-rhY-1.0 OR GPL-3.0-or-later
"""Win back some of what pruning lost, by training the pruned model on the original model's own answers.

  repair.py collect --url http://localhost:8080/v1 --model original --prompts prompts.jsonl --out answers.jsonl
  repair.py train --model pruned-model --data answers.jsonl --out repaired-model

prompts.jsonl holds one {"prompt": "..."} per line. Use programming prompts that need no general knowledge: whatever facts
the original puts in its answers, this teaches back. Prompts that overlap the benchmark or trivia questions are dropped.

Follows section 5.7 of arXiv 2607.16721: the surviving experts stay frozen, the routers are trained in full and the other
layers get low-rank updates. Training needs torch, transformers and accelerate.
"""
import argparse, concurrent.futures as cf, hashlib, json, pathlib, random, re
import bench, trivia

def grams(text, n=13):
    w = re.findall(r"\w+", text.lower()); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)} or {tuple(w)}

def clean(prompts):
    """Drop repeats and anything sharing 13 words in a row with a test question."""
    tests = set().union(*(grams(bench.prompt_for(t)) for t in bench.TASKS), *(grams(t["prompt"]) for t in trivia.ITEMS))
    return [p for p in dict.fromkeys(prompts) if p.strip() and not grams(p) & tests]

def collect(a):
    given = [json.loads(l)["prompt"] for l in pathlib.Path(a.prompts).read_text().splitlines() if l.strip()]
    prompts = clean(given)
    with cf.ThreadPoolExecutor(a.parallel) as ex: replies = list(ex.map(lambda p: bench.ask(a, p, 0), prompts))
    rows = [dict(prompt=p, answer=x.rsplit("</think>", 1)[-1].strip()) for p, (x, why) in zip(prompts, replies) if why != "length"]
    rows = [r for r in rows if r["answer"]]
    pathlib.Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(given)} prompts, {len(given) - len(prompts)} dropped as repeats or test overlap, {len(prompts) - len(rows)} blank or cut off, {len(rows)} saved")

def encode(tok, row, max_len):
    s = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p, y = (tok(x, add_special_tokens=False)["input_ids"] for x in (s, row["answer"]))
    return (p, y + [tok.eos_token_id]) if len(p) + len(y) < max_len else None

def train(model, tok, data, a):
    """Train in place. Returns held-out loss (before, after)."""
    import torch
    from torch.nn.utils import parametrize
    class Update(torch.nn.Module):
        """Weight + update, in the weight's own precision. What is trained is then exactly what gets saved: small updates
        cannot disappear when merged. The update itself is kept in float32 so tiny steps still add up."""
        def __init__(self, w, rank):
            super().__init__(); f = dict(device=w.device, dtype=torch.float32)
            if rank: self.a, self.b = torch.nn.Parameter(torch.randn(rank, w.shape[1], **f) / w.shape[1] ** 0.5), torch.nn.Parameter(torch.zeros(w.shape[0], rank, **f))
            else: self.a, self.b = None, torch.nn.Parameter(torch.zeros(w.shape, **f))
        def forward(self, w): return (w.float() + (self.b if self.a is None else self.b @ self.a)).to(w.dtype)
    rows = [r for r in (encode(tok, d, a.max_len) for d in data) if r]
    random.Random(a.seed).shuffle(rows); n = max(1, len(rows) // 20); held, rows = rows[:n], rows[n:]
    if not rows: raise ValueError("not enough answers that fit --max-len")
    torch.manual_seed(a.seed); model.requires_grad_(False); dev = model.get_input_embeddings().weight.device
    moe = [m for m in model.modules() if hasattr(getattr(m, "experts", None), "gate_up_proj")]
    if not moe: raise ValueError("no fused mixture-of-experts layers found")
    def digest():
        h = hashlib.sha256()
        for m in moe:
            for p in m.experts.parameters(): h.update(p.detach().cpu().contiguous().flatten().view(torch.uint8).numpy())
        return h.hexdigest()
    frozen, head = digest(), model.get_output_embeddings()
    wrapped = [(m.gate, 0) for m in moe] + [(m, min(a.rank, *m.weight.shape)) for m in model.modules() if isinstance(m, torch.nn.Linear) and m is not head]
    before = [m.weight.detach().cpu().clone() for m, _ in wrapped]
    for m, rank in wrapped: parametrize.register_parametrization(m, "weight", Update(m.weight, rank))
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"training {sum(p.numel() for p in params) / 1e6:.1f}M values on {len(rows)} answers, {n} held out", flush=True)
    def loss(row):
        p, y = row
        out = model(input_ids=torch.tensor([p + y], device=dev), use_cache=False, logits_to_keep=len(y) + 1).logits[0, :-1]
        return torch.nn.functional.cross_entropy(out.float(), torch.tensor(y, device=out.device))
    def test():
        model.eval()
        with torch.no_grad(): return sum(loss(r).item() * len(r[1]) for r in held) / sum(len(r[1]) for r in held)
    start = test(); opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    steps = a.epochs * -(-len(rows) // a.batch); step = 0
    for epoch in range(a.epochs):
        random.Random(a.seed + epoch).shuffle(rows)
        for s in range(0, len(rows), a.batch):
            model.train(); part = rows[s:s + a.batch]; tot = 0.0
            for r in part: l = loss(r) / len(part); l.backward(); tot += l.item()
            if tot != tot: raise ValueError("loss is not a number: lower --lr")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for g in opt.param_groups: g["lr"] = a.lr * min(1, (step + 1) / max(1, steps // 20)) * (1 - step / steps)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0 or step == steps: print(f"step {step}/{steps}: loss {tot:.4f}", flush=True)
    end = test(); model.gradient_checkpointing_disable()
    for m, _ in wrapped: parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
    changed = sum(not torch.equal(o, m.weight.detach().cpu()) for o, (m, _) in zip(before, wrapped))
    if digest() != frozen: raise RuntimeError("the frozen experts changed")
    if not changed: raise RuntimeError("no weight changed: raise --lr or --epochs")
    print(f"held-out loss {start:.4f} -> {end:.4f}; {changed} of {len(wrapped)} weights changed, experts untouched", flush=True)
    if end >= start: print("WARNING: held-out loss did not improve")
    return start, end

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("collect"); c.add_argument("--url", required=True); c.add_argument("--model", default="local"); c.add_argument("--prompts", required=True); c.add_argument("--out", required=True)
    c.add_argument("--parallel", type=int, default=4); c.add_argument("--max-tokens", type=int, default=2048); c.add_argument("--temperature", type=float, default=0.0); c.add_argument("--timeout", type=int, default=600)
    t = s.add_parser("train"); t.add_argument("--model", required=True); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--rank", type=int, default=64); t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--epochs", type=int, default=1); t.add_argument("--batch", type=int, default=4)
    t.add_argument("--max-len", type=int, default=4096); t.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "collect": collect(a)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model, tok = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto", device_map="auto"), AutoTokenizer.from_pretrained(a.model)
        train(model, tok, [json.loads(l) for l in pathlib.Path(a.data).read_text().splitlines() if l.strip()], a)
        model.save_pretrained(a.out); tok.save_pretrained(a.out); print("saved", a.out)
