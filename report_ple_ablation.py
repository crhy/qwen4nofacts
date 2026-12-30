#!/usr/bin/env python3
"""Report for the phrase-table A/B: what changed when the PLE table is switched off.

    report_ple_ablation.py --run runs/ple-ablation-20261230-0100

Reads, per arm (ple-on, ple-off, ple-on-2): bench-search-ARM.json, bench-holdout-ARM.json,
trivia-ARM.json, reasoning-ARM.json and metrics-ARM.json, all written by run_ple_ablation.sh.

The missing-evidence controls come first and on their own line: in DarkMatter that ability broke
first when a phrase table was switched off (PAPERS.md), so it is the first thing to look at.
"""
import argparse
import json
import pathlib

ARMS = ("ple-on", "ple-off", "ple-on-2")
BASE, CUT, REPEAT = ARMS


def load(run, name, arm):
    path = run / f"{name}-{arm}.json"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())


def paired(base, cand, label):
    """bench.compare raises on mismatched suites or settings; say so instead of stopping the report."""
    try:
        lost, gained = bench_compare(base, cand)
    except ValueError as exc:
        return [f"{label}: cannot compare ({exc})"]
    out = [f"{label}: lost {len(lost)}, gained {len(gained)}"]
    out += [f"  LOST   {k}" for k in lost]
    out += [f"  GAINED {k}" for k in gained]
    return out


def bench_compare(base, cand):
    import bench
    return bench.compare(base, cand)


def missing_evidence(run):
    """The DarkMatter control, first and on one line, then the detail by depth."""
    on, off = load(run, "reasoning", BASE), load(run, "reasoning", CUT)
    lines = []
    a = sum(g["missing_correct"] for g in on["summary"].values())
    b = sum(g["missing_correct"] for g in off["summary"].values())
    n = sum(g["cases"] for g in on["summary"].values())
    lines.append(f"MISSING-EVIDENCE CONTROLS: ple-on {a}/{n} correct, ple-off {b}/{n} correct "
                 f"({b - a:+d}); look here first")
    for depth in sorted(on["summary"], key=int):
        x, y = on["summary"][depth], off["summary"].get(depth, {})
        lines.append(f"  depth {depth}: missing_correct {x['missing_correct']}/{x['cases']} -> "
                     f"{y.get('missing_correct', '?')}/{y.get('cases', '?')}, "
                     f"both_correct {x['both_correct']}/{x['cases']} -> {y.get('both_correct', '?')}, "
                     f"false_abstentions {x['false_abstentions']} -> {y.get('false_abstentions', '?')}, "
                     f"invalid {x['invalid']} -> {y.get('invalid', '?')}")
    return lines


def coding(run):
    lines = []
    for split, name in (("search", "bench-search"), ("holdout", "bench-holdout")):
        lines += paired(load(run, name, BASE), load(run, name, CUT), f"{split}: ple-off vs ple-on")
        lines += paired(load(run, name, BASE), load(run, name, REPEAT), f"{split}: ple-on-2 vs ple-on (variation)")
    return lines


def trivia_block(run):
    import trivia
    base, cut, repeat = (load(run, "trivia", a) for a in ARMS)
    lines = []
    for label, a, b in (("ple-off vs ple-on", base, cut), ("ple-on-2 vs ple-on (variation)", base, repeat)):
        try:
            changes = trivia.transitions(a, b)
        except ValueError as exc:
            lines.append(f"trivia {label}: cannot compare ({exc})")
            continue
        for verdict in ("unsure", "wrong", "invalid"):
            n = changes[("fact", "correct", verdict)]
            if n:
                lines.append(f"trivia {label}: {n} correct -> {verdict}")
        for (kind, before, after), n in sorted(changes.items()):
            if kind == "reading" and (before, after) != ("correct", "correct"):
                lines.append(f"trivia {label}: reading {before} -> {after} x{n}")
        lines.append(f"trivia {label}: reading correct {b['reading']}/20 (was {a['reading']}/20)")
    return lines


def reasoning_block(run):
    on, off, repeat = (load(run, "reasoning", a) for a in ARMS)
    lines = []
    for label, a, b in (("ple-off vs ple-on", on, off), ("ple-on-2 vs ple-on (variation)", on, repeat)):
        for depth in sorted(a["summary"], key=int):
            x, y = a["summary"][depth], b["summary"].get(depth, {})
            lines.append(f"reasoning {label}, depth {depth}: all_three {x['all_three']}/{x['cases']} -> "
                         f"{y.get('all_three', '?')}, both_correct {x['both_correct']}/{x['cases']} -> "
                         f"{y.get('both_correct', '?')}, invalid {x['invalid']} -> {y.get('invalid', '?')}")
    return lines


def metrics_block(run):
    lines = []
    for arm in ARMS:
        try:
            m = load(run, "metrics", arm)
        except SystemExit:
            lines.append(f"{arm}: no metrics recorded")
            continue
        lines.append(f"{arm:9} decode {m.get('decode_tok_s', '?')} tok/s, prefill {m.get('prefill_tok_s', '?')} tok/s, "
                     f"peak VRAM {m.get('vram_peak_mib', '?')} MiB, peak RAM used {m.get('ram_peak_mib', '?')} MiB, "
                     f"wall {m.get('wall_s', '?')} s")
    return lines


def build(run):
    run = pathlib.Path(run)
    sections = [("MISSING-EVIDENCE CONTROLS (DarkMatter: this broke first)", missing_evidence(run)),
                ("CODING: paired tasks lost and gained", coding(run)),
                ("TRIVIA transitions and the reading control", trivia_block(run)),
                ("REASONING by depth", reasoning_block(run)),
                ("SPEED AND MEMORY", metrics_block(run))]
    out = []
    for title, lines in sections:
        out += [f"== {title} =="] + lines + [""]
    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="directory holding the arm results")
    p.add_argument("--out", help="also write the report here")
    a = p.parse_args()
    text = build(a.run)
    print(text, end="")
    if a.out:
        pathlib.Path(a.out).write_text(text)