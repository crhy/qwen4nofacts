#!/usr/bin/env python3
"""Rank the experts Swift Heretic actually routes, from the engine's --dump-routing trace.

  route_rank.py rank --meta meta.jsonl [--out rank.json] [--top 10]
  route_rank.py tokenize --pack DIR [--effort xhigh]     prompt text on stdin, comma-separated ids on stdout

A trace is a stream of records, one per layer per position: int32 layer, int32 k, k int32 expert ids,
k float32 routing weights - exactly what `strata generate --dump-routing PATH` writes (src/program/
generate.cpp, drive_pool). A one-shot generate run records the true routing weights; the --serve path
fuses them into the kernel and records unit weights, so collect_routing.sh runs one-shot.

This is USAGE ranking: per layer, each expert's total routing weight and count, split prompt vs answer
and per task category. The trace carries no output sizes, so it is not REAP (weight x output norm);
the doorbell publishes only ids and weights, and no dump flag records per-expert outputs, so the
output side would need an engine change (the per-expert rows exist inside expert_pool_dispatch, in
`out`, before moe_combine weights them).

meta.jsonl has one line per trace: {"task": id, "cat": category, "dump": path, "prompt_positions": n}.
The first `prompt_positions` records of each layer are the prompt tokens; the rest are the answer.
"""
import argparse, collections, json, pathlib, re, struct, sys

NOTE = ("usage ranking: total routing weight and count per expert. The --dump-routing trace carries no "
        "output sizes, so this is not REAP; recording the output side would need an engine change.")


def read_dump(path, chunk=1 << 20):
    """Yield (layer, ids, weights) records from a trace file, as a stream."""
    with open(path, "rb") as f:
        buf = b""
        while True:
            data = f.read(chunk)
            if not data:
                break
            buf += data
            off = 0
            while off + 8 <= len(buf):
                layer, k = struct.unpack_from("<ii", buf, off)
                end = off + 8 + 8 * k
                if end > len(buf):
                    break
                yield layer, list(struct.unpack_from("<%di" % k, buf, off + 8)), \
                      list(struct.unpack_from("<%df" % k, buf, off + 8 + 4 * k))
                off = end
            buf = buf[off:]


def _blank():
    return dict(w=0.0, c=0, pw=0.0, pc=0, aw=0.0, ac=0, cats=collections.defaultdict(lambda: [0.0, 0]))


def collect(meta_path):
    """Per-task expert totals and the combined stats. Returns (rows, per_task, combined)."""
    rows = [json.loads(line) for line in pathlib.Path(meta_path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("meta.jsonl is empty")
    per_task, combined = [], _blank_tree()
    for row in rows:
        p = int(row["prompt_positions"])
        by_layer = collections.defaultdict(list)
        for layer, ids, w in read_dump(row["dump"]):
            by_layer[layer].append((ids, w))
        task = {}
        for layer, recs in by_layer.items():
            d = {}
            for pos, (ids, w) in enumerate(recs):
                prompt = pos < p
                for e, wi in zip(ids, w):
                    s = d.setdefault(e, _blank())
                    s["w"] += wi; s["c"] += 1
                    if prompt: s["pw"] += wi; s["pc"] += 1
                    else: s["aw"] += wi; s["ac"] += 1
                    cat = s["cats"][row["cat"]]; cat[0] += wi; cat[1] += 1
            task[layer] = d
            for e, s in d.items():
                t = combined.setdefault(layer, {}).setdefault(e, _blank())
                for k in ("w", "c", "pw", "pc", "aw", "ac"):
                    t[k] += s[k]
                for cat, (cw, cc) in s["cats"].items():
                    tc = t["cats"].setdefault(cat, [0.0, 0]); tc[0] += cw; tc[1] += cc
        per_task.append((row, task))
    return rows, per_task, combined


def _blank_tree():
    return collections.defaultdict(dict)


def bottom_half_agreement(per_task):
    """Split the tasks into two halves by meta order; per layer, how much the two halves agree on the
    bottom 25% of experts by total routing weight. Returns (mean jaccard, mean overlap fraction)."""
    n = len(per_task)
    halves = [per_task[:n // 2], per_task[n // 2:]]
    if not halves[0] or not halves[1]:
        return None
    jac, ovl, layers = [], [], 0
    for layer in sorted({l for _, t in per_task for l in t}):
        per_half = []
        for half in halves:
            use = collections.Counter()
            for _, t in half:
                for e, s in t.get(layer, {}).items():
                    use[e] += s["w"]
            if not use:
                per_half.append(set())
                continue
            cut = max(1, len(use) // 4)
            per_half.append({e for e, _ in sorted(use.items(), key=lambda kv: kv[1])[:cut]})
        a, b = per_half
        if not a or not b:
            continue
        layers += 1
        jac.append(len(a & b) / len(a | b))
        ovl.append(len(a & b) / min(len(a), len(b)))
    if not layers:
        return None
    return sum(jac) / layers, sum(ovl) / layers, layers


def cmd_rank(a):
    rows, per_task, combined = collect(a.meta)
    tasks = [r["task"] for r in rows]
    layers = sorted(combined)
    single = {str(l): sorted(e for e, s in combined[l].items() if len(s["cats"]) == 1) for l in layers}
    halves = bottom_half_agreement(per_task)
    out = {
        "ranking": "usage",
        "note": NOTE,
        "tasks": len(tasks),
        "layers": {str(l): {str(e): dict(w=s["w"], c=s["c"], prompt_w=s["pw"], prompt_c=s["pc"],
                                         answer_w=s["aw"], answer_c=s["ac"],
                                         cats={c: v for c, v in sorted(s["cats"].items())})
                            for e, s in sorted(combined[l].items())} for l in layers},
        "single_category_experts": single,
        "halves_bottom_25_percent": None if halves is None else
            dict(mean_jaccard=round(halves[0], 4), mean_overlap=round(halves[1], 4), layers=halves[2]),
    }
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"wrote {a.out}")
    print(NOTE)
    for l in layers:
        top = sorted(combined[l].items(), key=lambda kv: -kv[1]["w"])[:a.top]
        print(f"layer {l:>2}: " + ", ".join(f"e{e} w={s['w']:.1f} c={s['c']}" for e, s in top))
    only = {l: v for l, v in single.items() if v}
    print(f"experts used by exactly one category: {sum(len(v) for v in only.values())} "
          f"({len(only)} of {len(layers)} layers)" + ("" if not only else "; e.g. layer " +
          next(iter(only)) + ": " + ",".join(map(str, only[next(iter(only))][:8]))))
    if halves:
        print(f"two halves of the prompts, bottom 25% per layer: mean jaccard {halves[0]:.3f}, "
              f"mean overlap {halves[1]:.3f} over {halves[2]} layers")


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def load_tokenizer(tokdir):
    vocab = json.loads((pathlib.Path(tokdir) / "vocab.json").read_text())
    merges = []
    for line in (pathlib.Path(tokdir) / "merges.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        a, b = line.split(" ", 1)
        merges.append((a, b))
    pre = None
    tj = pathlib.Path(tokdir) / "tokenizer.json"
    if tj.exists():
        pre = json.loads(tj.read_text()).get("pre_pattern")
    if pre:
        for a, b in ((r"[^\r\n\p{L}\p{N}]", r"[^\r\n\w]"), (r"[\p{L}\p{M}]", r"[^\W\d_]"),
                     (r"[^\s\p{L}\p{M}\p{N}]", r"[^\s\w]"), (r"\p{N}", r"\d"),
                     (r"\p{L}", r"[^\W\d_]")):
            pre = pre.replace(a, b)
        pre = re.compile(pre)
    return vocab, {p: i for i, p in enumerate(merges)}, pre


def _bpe(word, vocab, rank, uni):
    symbols = [uni[b] for b in word.encode("utf-8")]
    while len(symbols) > 1:
        best, bi = None, None
        for i in range(len(symbols) - 1):
            r = rank.get((symbols[i], symbols[i + 1]))
            if r is not None and (bi is None or r < bi):
                best, bi = i, r
        if best is None:
            break
        symbols[best:best + 2] = [symbols[best] + symbols[best + 1]]
    out = []
    for s in symbols:
        if s in vocab:
            out.append(vocab[s])
        else:
            out.extend(vocab.get(ch, 0) for ch in s)
    return out


def tokenize_prompt(text, vocab, rank, pre, effort):
    specials = {"<|im_start|>": vocab["<|im_start|>"], "<|im_end|>": vocab["<|im_end|>"],
                "<think>": vocab["<think>"], "</think>": vocab["</think>"]}
    wrapped = (f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
               f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>")
    uni = _bytes_to_unicode()
    ids = []
    for part in re.split(r"(<\|im_start\|>|<\|im_end\|>|<think>|</think>)", wrapped):
        if part in specials:
            ids.append(specials[part])
        elif part:
            for word in (pre.findall(part) if pre else re.findall(r"\S+", part)):
                ids.extend(_bpe(word, vocab, rank, uni))
    return ids


def cmd_tokenize(a):
    vocab, rank, pre = load_tokenizer(pathlib.Path(a.pack) / "tokenizer")
    print(",".join(map(str, tokenize_prompt(sys.stdin.read(), vocab, rank, pre, a.effort))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("rank"); r.add_argument("--meta", required=True); r.add_argument("--out")
    r.add_argument("--top", type=int, default=10)
    t = s.add_parser("tokenize"); t.add_argument("--pack", required=True); t.add_argument("--effort", default="xhigh")
    a = p.parse_args()
    {"rank": cmd_rank, "tokenize": cmd_tokenize}[a.cmd](a)