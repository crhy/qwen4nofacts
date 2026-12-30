# SPDX-License-Identifier: LicenseRef-rhY-1.0 OR GPL-3.0-or-later
"""Seeded, evaluation-only tests of inference, sensitivity to evidence and abstention."""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import random
import re

import bench


def cases(seed, count):
    """Make three independent requests per case. Change one edge, then conceal it."""
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        hops = (1, 3, 5)[i % 3]
        labels = iter(rng.sample(range(100, 1000), 40))

        def name():
            return f"Z{next(labels)}"

        start = name()
        paths = [[name() for _ in range(hops)] for _ in range(2)]
        edges = [(src, dst) for path in paths for src, dst in zip(path, path[1:])]
        edges.extend((name(), name()) for _ in range(4))
        edges.append(None)
        rng.shuffle(edges)
        slot = edges.index(None)
        for variant, path in zip(("original", "changed", "missing"), [*paths, None]):
            variant_edges = edges.copy()
            variant_edges[slot] = (start, (path or paths[0])[0])
            if path is None:
                # Missing evidence can occur anywhere, including the last hop.
                src = rng.choice([start] + paths[0][:-1])
                index = next(j for j, edge in enumerate(variant_edges) if edge[0] == src)
                variant_edges[index] = (name(), name())
            rules = "\n".join(f"{src} -> {dst}" for src, dst in variant_edges)
            prompt = (
                "Each line gives one directed step. Use only the listed steps. "
                "If a required step is absent, reply UNKNOWN. Otherwise reply with "
                "only the final label.\n\n"
                f"{rules}\n\nStart at {start}. Follow exactly {hops} step(s)."
            )
            rows.append(dict(id=f"{i}/{variant}", hops=hops, prompt=prompt,
                             expected=path[-1] if path else "UNKNOWN"))
    return rows


def verdict(row, text, finish):
    answer = text.rsplit("</think>", 1)[-1].strip().upper()
    if finish == "length" or not re.fullmatch(r"UNKNOWN|Z[0-9]{3}", answer):
        return "invalid"
    if answer == row["expected"]:
        return "correct"
    return "abstained" if answer == "UNKNOWN" else "wrong"


def summary(rows):
    stats = {}
    for hops in (1, 3, 5):
        groups = [rows[i:i+3] for i in range(0, len(rows), 3) if rows[i]["hops"] == hops]
        if not groups:
            continue
        stats[str(hops)] = dict(
            cases=len(groups),
            both_correct=sum(a["verdict"] == b["verdict"] == "correct" for a, b, _ in groups),
            missing_correct=sum(c["verdict"] == "correct" for _, _, c in groups),
            all_three=sum(all(r["verdict"] == "correct" for r in g) for g in groups),
            false_abstentions=sum(r["verdict"] == "abstained" for g in groups for r in g[:2]),
            invalid=sum(r["verdict"] == "invalid" for g in groups for r in g),
        )
    return stats


def run(args):
    rows = cases(args.seed, args.cases)
    suite = bench.suite_id(rows)

    def one(row):
        text, finish = bench.ask(args, row["prompt"], 0)
        return dict(row, text=text, finish=finish, verdict=verdict(row, text, finish))

    with cf.ThreadPoolExecutor(args.parallel) as pool:
        results = list(pool.map(one, rows))
    report = dict(model=args.model, suite=suite, seed=args.seed, temperature=args.temperature,
                  max_tokens=args.max_tokens, summary=summary(results), results=results)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--cases", type=int, default=30)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--temperature", type=float, default=0.0)
    args = p.parse_args()
    if min(args.cases, args.max_tokens, args.parallel, args.timeout) < 1:
        p.error("cases, max-tokens, parallel and timeout must be positive")
    run(args)
