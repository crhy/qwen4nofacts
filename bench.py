#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-rhY-1.0 OR GPL-3.0-or-later
"""100-task coding benchmark for pruning experiments. Standard library only.

  bench.py list                               show the tasks
  bench.py selfcheck                          prove every reference passes and every buggy/empty answer fails
  bench.py run --url http://localhost:8080/v1 --model NAME --out r.json [--split search|holdout|all] [--samples 1]
  bench.py compare baseline.json candidate.json      tasks lost and gained; exit 1 if any were lost

WARNING: `run` executes code written by the model. Time and memory are limited, and the network is cut off where Linux
namespaces are available (`selfcheck` says whether they are), but it can still read and write your files.
Run it in a container or VM with nothing you care about.
"""
import argparse, collections, concurrent.futures as cf, hashlib, json, os, pathlib, re, resource, secrets, signal, sqlite3, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks_python, tasks_other

# Well-known textbook or interview problems: a model may recall these instead of working them out.
CLASSIC = set("""merge_intervals grid_shortest_path topological_order coin_change_ways longest_increasing dijkstra_with_path window_minimum
island_sizes minimum_swaps rotated_search word_break_all weighted_schedule matrix_spiral bipartite_teams kth_smallest_pairsum lru_cache
trie_autocomplete median_stream union_find_groups ring_buffer calculator csv_line wrap_text glob_match run_length binary_search_bounds
linked_list_reverse top_per_group running_balance org_chart streaks top_words async_pool debounce deep_equal split_string parse_int_safe hash_map""".split())

TASKS, _n = [], collections.Counter()
for t in tasks_python.TASKS + tasks_other.TASKS:
    # every third task in each category is held out: never use it to choose which weights to delete
    t["split"] = "holdout" if _n[t["cat"]] % 3 == 2 else "search"
    _n[t["cat"]] += 1
    t["id"] = f"{t['cat']}/{t['name']}"
    t["novelty"] = "classic" if t["name"] in CLASSIC else "novel"
    TASKS.append(t)

NOVELTY = {t["id"]: t["novelty"] for t in TASKS}
assert len(NOVELTY) == 100 and CLASSIC <= {t["name"] for t in TASKS}
FENCE = {"python": "python", "sql": "sql", "bash": "bash", "javascript": "javascript", "c": "c", "trace": "text"}

def prompt_for(t):
    p = t["prompt"]
    if t["given"]:
        lang = "python" if t["lang"] == "trace" else FENCE[t["lang"]]
        p += f"\n\n```{lang}\n{t['given']}\n```"
    if t["lang"] == "trace":
        return p + "\n\nReason it through, then end with the exact output in one ```text code block."
    extra = " Use only the standard library." if t["lang"] == "python" else ""
    return p + f"\n\nEnd with the complete solution in one ```{FENCE[t['lang']]} code block.{extra} Do not include tests or example calls."

def extract(text):
    text = text.rsplit("</think>", 1)[-1]
    blocks = re.findall(r"```[^\n`]*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text

ISOLATE = ["unshare", "--user", "--map-root-user", "--net", "--pid", "--fork", "--kill-child", "--mount-proc"]
try: ISOLATED = subprocess.run(ISOLATE + ["true"], capture_output=True, timeout=10).returncode == 0
except (OSError, subprocess.TimeoutExpired): ISOLATED = False

def _run(cmd, cwd, stdin="", timeout=15, mem=None):
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (50 << 20,) * 2)
        if mem: resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    env = {"PATH": os.environ.get("PATH", ""), "HOME": cwd, "LANG": "C.UTF-8"}
    p = subprocess.Popen((ISOLATE if ISOLATED else []) + cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, errors="replace", start_new_session=True, preexec_fn=limits)
    try:
        out, err = p.communicate(stdin, timeout=timeout)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    finally:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        p.wait()

def check(t, code):
    """Return (passed, reason)."""
    lang, tok = t["lang"], secrets.token_hex(8)      # the token stops a solution passing by exiting early
    with tempfile.TemporaryDirectory(prefix="bench-") as d:
        D = pathlib.Path(d)
        if lang in ("python", "trace"):
            if lang == "trace":
                rc, want, err = _run([sys.executable, "-I", "-c", t["given"]], d)
                norm = lambda s: re.sub(r"\s+", " ", s.strip())
                return (rc == 0 and norm(code) == norm(want)), "wrong output"
            (D / "s.py").write_text(f"{code}\n\n{t['tests']}\nprint('{tok}')\n")
            rc, out, err = _run([sys.executable, "-I", "s.py"], d, mem=2 << 30)
        elif lang == "javascript":
            (D / "s.js").write_text(f"const assert = require('assert');\n{code}\n;(async () => {{\n{t['tests']}\nconsole.log('{tok}');\n}})().catch(e => {{ console.error(e); process.exit(1); }});\n")
            rc, out, err = _run(["node", "s.js"], d)
        elif lang == "c":
            pre = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdint.h>\n"
            mac = f'\n#define CHECK(x) do {{ if (!(x)) {{ printf("failed line %d\\n", __LINE__); return 1; }} }} while (0)\n#define DONE puts("{tok}"); return 0;\n'
            (D / "s.c").write_text(pre + code + mac + t["tests"] + "\n")
            rc, out, err = _run(["gcc", "-std=c11", "-D_GNU_SOURCE", "-O1", "-w", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "s.c", "-o", "s"], d, timeout=60)
            if rc: return False, "compile: " + err[-300:]
            rc, out, err = _run(["./s"], d)
        elif lang == "bash":
            for i, (files, args, stdin, want, *st) in enumerate(t["tests"]):
                W = D / f"w{i}"; W.mkdir()
                for n, body in files.items():
                    (W / n).parent.mkdir(parents=True, exist_ok=True); (W / n).write_text(body)
                (D / "s.sh").write_text(code)
                rc, out, err = _run(["bash", str(D / "s.sh"), *args], str(W), stdin)
                if out.rstrip() != want.rstrip() or rc != (st[0] if st else 0):
                    return False, f"case {i}: rc={rc} got {out[-200:]!r} {err[-200:]}"
            return True, ""
        elif lang == "sql":
            for i, (setup, want) in enumerate(t["tests"]):
                db = sqlite3.connect(":memory:"); db.executescript(setup)
                end = time.time() + 5; db.set_progress_handler(lambda: time.time() > end, 10000)
                try: got = [list(r) for r in db.execute(code.strip().rstrip(";"))]
                except (sqlite3.Error, sqlite3.Warning) as e: return False, str(e)
                finally: db.close()
                if got != want: return False, f"case {i}: got {got}"
            return True, ""
    ok = rc == 0 and out.rstrip().endswith(tok)
    return ok, "" if ok else (err or out)[-400:]

def ask(a, prompt, i):
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": a.temperature, "seed": 1000 + i, "max_tokens": a.max_tokens}
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("BENCH_API_KEY", "none")})
    for wait in (2, 10, None):                    # ride out a brief server hiccup, then give up loudly
        try:
            with urllib.request.urlopen(req, timeout=a.timeout) as r: c = json.load(r)["choices"][0]
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or wait is None: raise
        except OSError:
            if wait is None: raise
        time.sleep(wait)
    return c["message"].get("content") or "", c.get("finish_reason")

def suite_id(tasks):
    """Detect edits to prompts, hidden tests and split assignments."""
    data = json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def changes(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("expected identical nonempty task sets")
    lost = sorted(k for k in before if before[k] and not after[k])
    gained = sorted(k for k in before if not before[k] and after[k])
    return lost, gained


def cmd_run(a):
    if min(a.samples, a.parallel, a.max_tokens) < 1:
        sys.exit("samples, parallel and max-tokens must be positive")
    tasks = [t for t in TASKS if a.split in ("all", t["split"])]
    def one(t):
        res = []
        for i in range(a.samples):
            text, fin = ask(a, prompt_for(t), i)              # a connection error stops the run: it must not look like a lost skill
            ok, why = check(t, extract(text))
            res.append(dict(ok=ok, why=why, finish=fin, text=text))
        return t, res
    out = {}
    with cf.ThreadPoolExecutor(a.parallel) as ex:
        for t, res in ex.map(one, tasks):
            k = sum(r["ok"] for r in res)
            out[t["id"]] = dict(cat=t["cat"], split=t["split"], passed=k * 2 > len(res), rate=k / len(res), samples=res)
            print("PASS" if out[t["id"]]["passed"] else "fail", f"{k}/{len(res)}", t["id"], flush=True)
    pathlib.Path(a.out).write_text(json.dumps(dict(model=a.model, temperature=a.temperature, samples=a.samples, max_tokens=a.max_tokens, suite=suite_id(tasks), tasks=out), indent=1))
    by = collections.defaultdict(list)
    for k, r in out.items(): by[r["cat"]].append(r["passed"]); by["split:" + r["split"]].append(r["passed"]); by["type:" + NOVELTY[k]].append(r["passed"])
    for c, v in sorted(by.items()): print(f"{c:18} {sum(v)}/{len(v)}")
    cut = sum(s["finish"] == "length" for r in out.values() for s in r["samples"])
    print(f"TOTAL {sum(r['passed'] for r in out.values())}/{len(out)}" + (f"   ({cut} answers hit --max-tokens)" if cut else ""))

def compare(base, candidate):
    b, c = base["tasks"], candidate["tasks"]
    for field in ("suite", "temperature", "samples", "max_tokens"):
        if base.get(field) != candidate.get(field):
            raise ValueError(f"different {field} values")
    for run in (b, c):
        if any(type(row["passed"]) is not bool for row in run.values()):
            raise ValueError("invalid task verdict")
    lost, gained = changes({k: v["passed"] for k, v in b.items()},
                           {k: v["passed"] for k, v in c.items()})
    if any(b[k]["split"] != c[k]["split"] for k in b):
        raise ValueError("different task splits")
    return lost, gained


def cmd_compare(a):
    try:
        base, candidate = (json.loads(pathlib.Path(p).read_text()) for p in (a.baseline, a.candidate))
        lost, gained = compare(base, candidate)
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        print(f"Cannot compare runs: {exc}", file=sys.stderr)
        sys.exit(2)
    if not base.get("suite"):
        print("Legacy results: task contents and token budgets cannot be verified", file=sys.stderr)
    b = base["tasks"]
    for group in ("all", "novel", "classic"):
        ids = [k for k in b if group == "all" or NOVELTY.get(k) == group]
        if ids:
            passed = [k for k in ids if b[k]["passed"]]
            retained = sum(k not in lost for k in passed)
            print(f"{group}: retained {retained}/{len(passed)} baseline passes, "
                  f"gained {sum(k in gained for k in ids)}, total {len(ids)}")
    for k in lost: print("LOST  ", b[k]["split"], k)
    for k in gained: print("GAINED", b[k]["split"], k)
    sys.exit(bool(lost))

def cmd_selfcheck(a):
    bad = 0
    def one(t):
        e = []
        if t["lang"] == "trace":
            rc, want, err = _run([sys.executable, "-I", "-c", t["given"]], "/")
            ok, why = check(t, extract(f"<think>```x\nno\n```</think>ok\n```text\n{want}```"))
        else: ok, why = check(t, extract(f"Here:\n```{FENCE[t['lang']]}\n{t['ref']}\n```"))
        if not ok: e.append("reference fails: " + why)
        if check(t, "")[0]: e.append("empty answer passes")
        if t["given"] and check(t, t["given"])[0]: e.append("given code already passes")
        return t, e
    with cf.ThreadPoolExecutor(os.cpu_count()) as ex:
        for t, e in ex.map(one, TASKS):
            for m in e: bad += 1; print("BAD", t["id"], m)
    print(f"{len(TASKS)} tasks, {bad} problems; network and process isolation {'on' if ISOLATED else 'NOT AVAILABLE: use a container without network access'}"); sys.exit(bool(bad))

def cmd_list(a):
    for t in TASKS: print(f"{t['split']:8} {t['novelty']:8} {t['lang']:11} {t['id']}")
    print(len(TASKS), dict(collections.Counter(t["cat"] for t in TASKS)), dict(collections.Counter(t["split"] for t in TASKS)), dict(collections.Counter(t["novelty"] for t in TASKS)))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("list"); s.add_parser("selfcheck")
    r = s.add_parser("run"); r.add_argument("--url", required=True); r.add_argument("--model", default="local"); r.add_argument("--out", required=True)
    r.add_argument("--split", choices=("search", "holdout", "all"), default="all"); r.add_argument("--samples", type=int, default=1); r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--max-tokens", type=int, default=8192); r.add_argument("--parallel", type=int, default=4); r.add_argument("--timeout", type=int, default=1800)
    c = s.add_parser("compare"); c.add_argument("baseline"); c.add_argument("candidate")
    a = p.parse_args(); globals()["cmd_" + a.cmd](a)
