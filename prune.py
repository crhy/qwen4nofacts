#!/usr/bin/env python3
"""Remove the phrase-memory table and the least useful experts from a mixture-of-experts model while it keeps passing bench.py.

  prune.py search --run runs/a      start, or resume, a pruning search
  prune.py report --run runs/a                             show every cut tried and what it cost
  prune.py export --run runs/a --out pruned-model              write the current best as a smaller checkpoint

Every layer always keeps the same number of experts, so the result is an ordinary, smaller model.
Runs model-written code: use a container or VM. Needs torch and transformers.
"""
import argparse, collections, concurrent.futures as cf, json, os, pathlib, time
import torch
import bench, trivia

class Engine:
    def __init__(self, model, tok):
        self.model, self.tok = model.eval(), tok
        self.blocks = [m for m in model.modules() if hasattr(getattr(m, "experts", None), "gate_up_proj") and hasattr(getattr(m, "gate", None), "weight")]
        assert self.blocks, "no fused mixture-of-experts layers found"
        assert all(p.device.type != "meta" for p in model.parameters()), "model is partly offloaded; it must fit in GPU and RAM"
        self.params = [(b.gate.weight, b.experts.gate_up_proj, b.experts.down_proj) for b in self.blocks]
        self.orig = [[p.data.cpu().clone() for p in ps] for ps in self.params]     # untouched copy, so any cut can be undone exactly
        self.n = self.orig[0][0].shape[0]
        self.top_k = self.blocks[0].gate.top_k
        self.ple = [(m, m.ple) for m in model.modules() if getattr(m, "ple", None) is not None]
        self.text_config = getattr(model.config, "text_config", None) or model.config
        self.ple_ids = getattr(self.text_config, "ple_layer_ids", None)
        self.now = [list(range(self.n)) for _ in self.blocks]

    def apply(self, keep, ple):
        if (len(keep) != len(self.blocks) or len({len(k) for k in keep}) != 1
                or len(keep[0]) < self.top_k
                or any(any(type(i) is not int or not 0 <= i < self.n for i in k)
                       or len(set(k)) != len(k) for k in keep)):
            raise ValueError("invalid expert selection")
        for b, ps, os_, k, old in zip(self.blocks, self.params, self.orig, keep, self.now):
            if k != old:
                for p, o in zip(ps, os_): p.data = o[k].to(p.device)
            b.gate.num_experts = b.experts.num_experts = len(k)
        self.now = [list(k) for k in keep]
        for layer, table in self.ple: layer.ple = table if ple else None
        self.text_config.ple_layer_ids = self.ple_ids if ple else None
        self.text_config.num_experts = len(keep[0])

    def size(self): return sum(p.numel() for p in self.model.parameters())

    def _loss(self, rows):
        """Mean loss per answer token. rows are (prompt token ids, answer token ids)."""
        tot = n = 0
        dev = self.model.get_input_embeddings().weight.device
        with torch.inference_mode():
            for p, a in rows:
                # only the answer positions, and a few at a time as floats: the vocabulary is huge
                logits = self.model(input_ids=torch.tensor([p + a], device=dev), use_cache=False, logits_to_keep=len(a) + 1).logits[0, :-1]
                y = torch.tensor(a, device=logits.device)
                tot += sum(torch.nn.functional.cross_entropy(l.float(), t, reduction="sum").item() for l, t in zip(logits.split(256), y.split(256))); n += len(a)
        return tot / n

    def _watch(self, rows, see):
        """Loss, while calling see(layer, expert, its raw outputs, their routing weights) for every expert that runs."""
        def hook(i):
            def f(experts, args):
                x, ix, w = args
                for e in ix.unique().tolist():
                    t, s = torch.where(ix == e)
                    gate, up = torch.nn.functional.linear(x[t], experts.gate_up_proj[e]).chunk(2, -1)
                    see(i, e, torch.nn.functional.linear(experts.act_fn(gate) * up, experts.down_proj[e]).float(), w[t, s].float())
            return f
        hs = [b.experts.register_forward_pre_hook(hook(i)) for i, b in enumerate(self.blocks)]
        try: return self._loss(rows)
        finally:
            for h in hs: h.remove()

    def loss_and_reap(self, rows):
        """Also return, per layer, each current expert's REAP score (arXiv 2510.13999, eq. 9): the mean of routing weight times
        output norm over the tokens that chose it. Unlike total use, this spares experts that are rare but matter when called."""
        tot = [torch.zeros(len(k), dtype=torch.float64) for k in self.now]; cnt = [t.clone() for t in tot]
        def see(i, e, y, w): tot[i][e] += (y.norm(dim=-1) * w).double().sum().item(); cnt[i][e] += len(y)
        return self._watch(rows, see), [t / c.clamp(min=1) for t, c in zip(tot, cnt)]      # never chosen: 0, so first to go

    def super_experts(self, rows):
        """Per layer, original ids of experts with extreme output spikes; losing a few of these can break a model (arXiv 2507.23279).
        The paper also requires the layer to be one that builds up huge activations; leaving that out can only protect more."""
        top = torch.zeros(len(self.blocks), len(self.now[0]))
        def see(i, e, y, w): top[i, e] = max(top[i, e].item(), y.abs().max().item())
        self._watch(rows, see)
        hit = (top > torch.quantile(top.flatten(), 0.995)) & (top > top.max() / 10)
        return [[k[e] for e in h.nonzero().flatten().tolist()] for k, h in zip(self.now, hit)]

    def loss_and_usage(self, rows):
        """Also return, per layer, how much routing weight each current expert receives."""
        use = [torch.zeros(len(k), dtype=torch.float64) for k in self.now]
        def hook(i):
            def f(gate, args, output):
                # Read the actual Qwen routing decision, including norm_topk_prob.
                # Replaying the projection costs a second matmul and can change weights.
                _, w, ix = output
                if w.shape != ix.shape or ix.shape[-1] != self.top_k:
                    raise ValueError("unexpected router output")
                use[i].index_add_(0, ix.flatten().cpu(), w.flatten().double().cpu())
            return f
        hs = [b.gate.register_forward_hook(hook(i)) for i, b in enumerate(self.blocks)]
        try: return self._loss(rows), use
        finally:
            for h in hs: h.remove()

    def chat_ids(self, prompt, thinking):
        s = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def generate(self, prompts, batch, max_new, thinking):
        ids = [self.chat_ids(p, thinking) for p in prompts]
        out, order = [None] * len(ids), sorted(range(len(ids)), key=lambda i: len(ids[i]))
        dev = self.model.get_input_embeddings().weight.device
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        for s in range(0, len(order), batch):
            part = order[s:s + batch]; m = max(len(ids[i]) for i in part)
            x = torch.tensor([[pad] * (m - len(ids[i])) + ids[i] for i in part], device=dev)
            mask = torch.tensor([[0] * (m - len(ids[i])) + [1] * len(ids[i]) for i in part], device=dev)
            with torch.inference_mode(): y = self.model.generate(input_ids=x, attention_mask=mask, max_new_tokens=max_new, do_sample=False, pad_token_id=pad)
            for i, r in zip(part, y): out[i] = self.tok.decode(r[m:], skip_special_tokens=True)
        return out

def score(engine, split, a, only=None, max_fail=None):
    """Return ({task id: passed}, {task id: answer}). `only` lists ids to run, in order; stop once more than max_fail have failed."""
    by = {t["id"]: t for t in bench.TASKS if t["split"] == split}
    tasks = [by[i] for i in (by if only is None else only)]
    size = a.batch if max_fail is not None else max(1, len(tasks))
    oks, texts = {}, {}
    with cf.ThreadPoolExecutor(min(4, os.cpu_count())) as ex:
        for s in range(0, len(tasks), size):
            part = tasks[s:s + size]
            out = engine.generate([bench.prompt_for(t) for t in part], a.batch, a.max_new, a.thinking)
            for t, x, ok in zip(part, out, ex.map(lambda z: bench.check(z[0], bench.extract(z[1]))[0], zip(part, out))): oks[t["id"]], texts[t["id"]] = ok, x
            if max_fail is not None and sum(not v for v in oks.values()) > max_fail: break
    return oks, texts

def quiz(engine, a):
    texts = engine.generate([t["prompt"] for t in trivia.ITEMS], a.batch, a.max_new if a.thinking else 64, a.thinking)
    return trivia.summary({t["id"]: x for t, x in zip(trivia.ITEMS, texts)})

PROSE = {".md", ".markdown", ".rst", ".txt", ".html", ".htm", ".log", ".csv"}      # general text in the mix ruined code skills in REAP and REAM

def calibration(engine, path, pieces, limit=1024):
    """Turn a folder (or file) of source code into loss rows: one piece per file, at most `pieces`, spread over the files."""
    root = pathlib.Path(path); rows = []
    for f in [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts and p.suffix.lower() not in PROSE):
        try: ids = engine.tok(f.read_text()[:limit * 8], add_special_tokens=False)["input_ids"][:limit]
        except (UnicodeDecodeError, OSError): continue
        if len(ids) >= 32: rows.append((ids[:1], ids[1:]))
    assert rows, f"no usable source files in {path}"
    return rows[::max(1, -(-len(rows) // pieces))]

def choose(keep, scores, protect, n):
    """The n best experts of each layer. Protected ones come first."""
    out = []
    for k, u, safe in zip(keep, scores, protect):
        u = u.clone(); u[[i for i, e in enumerate(k) if e in safe]] = float("inf")
        out.append(sorted(k[i] for i in u.argsort(descending=True, stable=True)[:n].tolist()))
    return out

def search(engine, a, score=score, quiz=quiz):
    run = pathlib.Path(a.run); run.mkdir(parents=True, exist_ok=True); path = run / "state.json"
    def save(st):
        tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(st)); tmp.replace(path)
    settings = {k: getattr(a, k) for k in ("thinking", "max_new", "batch", "step", "min_experts",
                                           "max_loss_rise", "allow_lost", "milestone", "calib", "calib_pieces", "rank")}
    settings.update(coding=bench.suite_id(bench.TASKS), trivia=bench.suite_id(trivia.ITEMS))
    if path.exists():
        st = json.loads(path.read_text())
        if st["model"] != a.model or st.get("settings") != settings:
            raise ValueError("model, settings or tasks differ, or legacy run. Use a new --run directory")
    else:
        print("scoring the original model", flush=True)
        ok, texts = score(engine, "search", a); hold, _ = score(engine, "holdout", a); facts = quiz(engine, a)
        # answers can shift with how tasks are batched together, so only tasks that pass again in another order count
        again, _ = score(engine, "search", a, [k for k, v in ok.items() if v][::-1])
        unsteady = [k for k, v in again.items() if not v]; ok = {k: again.get(k, False) for k in ok}
        st = dict(model=a.model, settings=settings, unsteady=unsteady, keep=engine.now, ple=bool(engine.ple), step=None, done=False, log=[], hold=hold, trivia=facts,
                  base=[k for k, v in ok.items() if v], answers={k: texts[k] for k, v in ok.items() if v})
        if not st["base"]:
            raise ValueError("the original model passed no tasks: check the model, chat template and --max-new")
        save(st)
        print(f"original: search {len(st['base'])}/{len(ok)} ({len(unsteady)} more passed only once), holdout {sum(hold.values())}/{len(hold)}; {trivia.line(facts)}", flush=True)
    by = {t["id"]: t for t in bench.TASKS}
    rows = [(engine.chat_ids(bench.prompt_for(by[k]), a.thinking), engine.tok(x, add_special_tokens=False)["input_ids"][:a.max_new]) for k, x in st["answers"].items()]
    rows = [r for r in rows if r[1]] + (calibration(engine, a.calib, a.calib_pieces) if a.calib else [])
    fragile = collections.Counter(k for e in st["log"] if "accepted" in e for k in e.get("lost") or [])
    if not rows:
        raise ValueError("no answer tokens available for calibration")
    if "super" not in st:                                   # found once, on the original model
        engine.apply([list(range(engine.n))] * len(engine.blocks), bool(engine.ple))
        st["super"] = engine.super_experts(rows); save(st)
        print(f"{sum(map(len, st['super']))} super experts protected: " + ", ".join(f"layer {i} {k}" for i, k in enumerate(st["super"]) if k), flush=True)
    def trial(keep, ple, loss0, what):
        """Cheap loss check first, then the real tasks. Accept only if both hold."""
        t0 = time.time(); engine.apply(keep, ple); loss = engine._loss(rows); lost, reason = None, "loss"
        if loss <= loss0 + a.max_loss_rise:
            # tasks that broke before go first, and a hopeless cut is dropped as soon as it has lost too many
            ok, _ = score(engine, "search", a, sorted(st["base"], key=lambda k: -fragile[k]), a.allow_lost)
            lost = [k for k, v in ok.items() if not v]; fragile.update(lost); reason = "tasks"
        good = lost is not None and len(lost) <= a.allow_lost
        st["log"].append(dict(what=what, accepted=good, experts=len(keep[0]), params=engine.size(), loss=round(loss, 4), lost=lost, ran=len(ok) if lost is not None else 0, seconds=round(time.time() - t0)))
        print(f"{'KEEP' if good else 'UNDO'} {what}: loss {loss0:.3f} -> {loss:.3f}" + (f", lost {len(lost)} {lost}" if lost is not None else ", tasks skipped") + ("" if good else f" (failed on {reason})"), flush=True)
        if good: st.update(keep=keep, ple=ple)
        else: engine.apply(st["keep"], st["ple"])
        return good
    def holdout(tag):                                       # reported only: neither result influences which experts are cut
        h, _ = score(engine, "holdout", a)
        lost, gained = bench.changes(st["hold"], h)
        q = quiz(engine, a)
        st["log"].append(dict(what=tag, experts=len(st["keep"][0]), params=engine.size(), holdout=sum(h.values()), lost=lost, gained=gained, trivia=q))
        st.pop("pending_holdout", None)
        save(st)
        print(f"holdout lost {lost}, gained {gained}", flush=True)
        print(f"holdout at {tag}: {sum(h.values())}/{len(h)} (original {sum(st['hold'].values())}); {trivia.line(q)} (original known {st['trivia']['known']})", flush=True)

    def checkpoint(tag=None):
        # An interrupted evaluation must be retried before another cut.
        if tag:
            st["pending_holdout"] = tag
        save(st)
        if tag:
            holdout(tag)

    engine.apply(st["keep"], st["ple"])
    if st.get("pending_holdout"):
        holdout(st["pending_holdout"])
    if st["ple"] and not any(e["what"] == "phrase table" for e in st["log"]):
        good = trial(st["keep"], False, engine._loss(rows), "phrase table")
        checkpoint("no phrase table" if good else None)
    st["step"] = st["step"] or max(1, int(engine.n * a.step))
    accepted = sum(e.get("accepted", False) for e in st["log"] if e["what"] != "phrase table")
    while not st["done"]:
        n = len(st["keep"][0]); step = min(st["step"], n - max(a.min_experts, engine.top_k))
        if step < 1: st["done"] = True; save(st); break
        loss0, use = (engine.loss_and_reap if a.rank == "reap" else engine.loss_and_usage)(rows)            # re-ranked each time: routing shifts after a cut
        keep = choose(st["keep"], use, st["super"], n - step)
        if trial(keep, st["ple"], loss0, f"{n} -> {n - step} experts per layer"):
            accepted += 1
            checkpoint(f"{n - step} experts" if accepted % a.milestone == 0 else None)
            continue
        elif step == 1: st["done"] = True
        else: st["step"] = step // 2
        save(st)
    if not (st["log"] and "holdout" in st["log"][-1] and st["log"][-1]["what"].startswith("end")): holdout(f"end, {len(st['keep'][0])} experts")
    return st

def report(st):
    b = st["trivia"]; print(f"{st['model']}: original passed {len(st['base'])} search and {sum(st['hold'].values())} holdout tasks; {trivia.line(b)}\n")
    print(f"{'experts':>7} {'params':>8} {'4.5-bit':>8} {'3-bit':>8}  result")
    for e in st["log"]:
        if "accepted" in e: r = f"{'KEEP' if e['accepted'] else 'undo'} {e['what']}: loss {e['loss']}, " + ("tasks skipped" if e["lost"] is None else f"lost {len(e['lost'])} of {e['ran']} run {' '.join(e['lost'])}")
        else: r = f"---- {e['what']}: holdout {e['holdout']}/{len(st['hold'])}, {trivia.line(e['trivia'])}"
        print(f"{e['experts']:7} {e['params'] / 1e9:7.2f}B {e['params'] * 4.5 / 8e9:6.2f}GB {e['params'] * 3 / 8e9:6.2f}GB  {r}")

def load(name, ple=True):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    cfg = AutoConfig.from_pretrained(name)
    if not ple: (getattr(cfg, "text_config", None) or cfg).ple_layer_ids = None      # never loads the table
    model = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype="auto", device_map="auto")
    return Engine(model, AutoTokenizer.from_pretrained(name))

def export(engine, st, out):
    engine.apply(st["keep"], st["ple"])
    engine.model.save_pretrained(out); engine.tok.save_pretrained(out)
    print(f"{sum(p.numel() for p in engine.model.parameters()) / 1e9:.3f}B parameters, {len(st['keep'][0])} experts per layer, phrase table {'kept' if st['ple'] else 'removed'}: {out}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("search"); r.add_argument("--model", default="ukisai/Swift-Qwen4-35B-A3B", help="starting model: a Hugging Face id or a local checkpoint path"); r.add_argument("--run", required=True)
    r.add_argument("--step", type=float, default=0.125, help="first cut, as a share of each layer's experts; halved after each failure")
    r.add_argument("--allow-lost", type=int, default=2, help="tasks the original passed that a cut may lose in total")
    r.add_argument("--max-loss-rise", type=float, default=0.3, help="skip the tasks if one cut raises loss by more than this")
    r.add_argument("--min-experts", type=int, default=0); r.add_argument("--milestone", type=int, default=4, help="check holdout and trivia after this many accepted cuts")
    r.add_argument("--batch", type=int, default=8); r.add_argument("--max-new", type=int, default=3072); r.add_argument("--thinking", action="store_true")
    r.add_argument("--calib", help="folder of ordinary source code, used with the task answers to rank experts and measure loss (recommended)")
    r.add_argument("--calib-pieces", type=int, default=64, help="files to use from --calib, 1024 tokens each; more is slower and steadier")
    r.add_argument("--rank", choices=("reap", "usage"), default="reap", help="score experts by weight x output norm when chosen, or by total routing weight")
    q = s.add_parser("report"); q.add_argument("--run", required=True)
    e = s.add_parser("export"); e.add_argument("--run", required=True); e.add_argument("--out", required=True)
    a = p.parse_args()
    f = pathlib.Path(a.run) / "state.json"
    st = json.loads(f.read_text()) if f.exists() else None
    if a.cmd == "search":
        if min(a.batch, a.max_new, a.milestone, a.calib_pieces) < 1 or min(a.allow_lost, a.min_experts) < 0 or not 0 < a.step <= 1:
            p.error("check batch, max-new, milestone, calib-pieces, allow-lost, min-experts and step (0 < step <= 1)")
        search(load(a.model, st is None or st["ple"]), a)
    elif st is None: p.error(f"no saved run in {a.run}")
    elif a.cmd == "report": report(st)
    else:
        export(load(st["model"], st["ple"]), st, a.out)
