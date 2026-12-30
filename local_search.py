#!/usr/bin/env python3
"""Cut experts out of the local Swift Heretic GGUF, one cut at a time, judged by the 69 search tasks.

  local_search.py loop --run runs/nf06 --gguf T.gguf --pack PACK --strata-dir DIR --cfg CFG [--arm usage|random]
  local_search.py report --run runs/nf06
  local_search.py compare --run runs/usage --run runs/random
  local_search.py estimate --gguf T.gguf [--log LOG] [--jobs 8]

A trial ranks the experts (route_rank.py's usage from the --dump-routing traces, or at random), cuts
with gguf_prune.py, serves the cut with the engine on its own port, scores the 69 search tasks, and
keeps the cut when it lost no more than --allow-lost of the tasks the original passed. A failed cut is
undone and the step halves. state.json lets a stopped run continue. The 31 holdout tasks, trivia and
reasoning.py are reported, never used to choose a cut. Runs model-written code: use a container or VM.
"""
import argparse, concurrent.futures as cf, json, pathlib, random, re, shutil, subprocess, sys, time, urllib.request
import numpy as np
import bench, gguf_prune, route_rank
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGML_QUANT_SIZES, GGUFValueType

LAYER = re.compile(r"blk\.(\d+)\.")
RATE = {"IQ2_XXS": 3241, "IQ3_S": 997}          # repack blocks per second per job, measured on this machine


def ranking(meta, keep, arm, seed):
    """Per layer, the current experts best first. `usage` is route_rank.py's total routing weight;
    `random` is a seeded shuffle, the arm that shows whether the ranking matters at the same size."""
    if arm == "random":
        rng = random.Random(seed)
        return [rng.sample(k, len(k)) for k in keep]
    if not meta:
        raise ValueError("the usage arm needs --meta meta.jsonl from the routing traces")
    _, _, combined = route_rank.collect(meta)
    return [sorted(k, key=lambda e: (-combined.get(l, {}).get(e, {}).get("w", 0.0), e)) for l, k in enumerate(keep)]


def keep_lists(order, step):
    """The best len - step experts of each layer, in id order (an aligned list copies source blocks)."""
    return [sorted(k[:len(k) - step]) for k in order]


def _slice(args):
    source, idxs, keep = args
    reader = GGUFReader(source)
    out = []
    for i in idxs:
        t = reader.tensors[i]
        values, dtype, shape = gguf_prune.slice_tensor(t, keep[int(LAYER.match(t.name).group(1))])
        out.append((t.name, np.ascontiguousarray(values).tobytes(), dtype, t.tensor_type, shape))
    return out


def cut(source, out, keep, jobs=1):
    """Write the cut GGUF: expert and router tensors sliced (in parallel over layers), everything else
    copied byte for byte, `expert_count` updated. Returns the kept count."""
    reader = GGUFReader(source)
    n, used, layers = gguf_prune.counts(reader)
    k = gguf_prune.check(keep, n, used, layers)
    out = pathlib.Path(out)
    if out.exists():
        raise ValueError(f"{out} already exists")
    expert = [i for i, t in enumerate(reader.tensors)
              if LAYER.match(t.name) and (gguf_prune.EXPERT.search(t.name) or gguf_prune.ROUTER.search(t.name))]
    rest = [i for i in range(len(reader.tensors)) if i not in set(expert)]
    if jobs > 1 and expert:
        with cf.ProcessPoolExecutor(jobs) as ex:
            sliced = [x for part in ex.map(_slice, [(source, expert[i::jobs], keep) for i in range(jobs)]) for x in part]
    else:
        sliced = _slice((source, expert, keep))
    tmp = out.with_name(out.name + ".tmp")
    writer = GGUFWriter(tmp, str(reader.fields["general.architecture"].contents()), use_temp_file=True)
    writer.add_custom_alignment(reader.alignment)
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key in ("general.architecture", "general.alignment") or key.endswith("expert_count"):
            continue
        value, vtype = field.contents(), field.types[0]
        writer.add_key_value(key, value, vtype, field.types[-1] if vtype == GGUFValueType.ARRAY else None)
    writer.add_uint32(next(key for key in reader.fields if key.endswith("expert_count")), k)
    for name, data, dtype, ttype, shape in sliced:
        writer.add_tensor(name, np.frombuffer(data, dtype=dtype), raw_shape=shape, raw_dtype=ttype)
    for i in rest:
        t = reader.tensors[i]
        writer.add_tensor(t.name, np.ascontiguousarray(t.data), raw_shape=tuple(int(d) for d in t.data.shape),
                          raw_dtype=t.tensor_type)
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    tmp.replace(out)
    return k


def pack(cut_gguf, base, out, python):
    """A pack for the cut: native_experts.txt carries absolute offsets into the GGUF, so every cut needs
    its own. dense.bin is hard-linked from --base, so it costs almost no extra disk."""
    r = subprocess.run([python, "tools/iq_pack.py", "--gguf", str(cut_gguf), "--base", str(base), "--out", str(out)],
                       capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"iq_pack.py failed: {r.stderr[-400:]}")
    return out


def serve(cfg, port, python, strata_dir, wait=900):
    """Start the engine on a config copy and wait until it answers. The live config is never edited."""
    subprocess.run(["pkill", "-f", f"serve/server.py --engine strata --config {cfg}"], capture_output=True)
    log = open(pathlib.Path(cfg).with_suffix(".log"), "wb")
    p = subprocess.Popen([python, "serve/server.py", "--engine", "strata", "--config", str(cfg), "--port", str(port)],
                         cwd=strata_dir, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < wait:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if json.load(r).get("loaded"):
                    return p
        except OSError:
            pass
        time.sleep(5)
    raise ValueError(f"the engine did not load in {wait} s")


def score(url, model, ids, a):
    """{task id: passed} for the given ids, through bench.py's own prompt, checker and HTTP client."""
    by = {t["id"]: t for t in bench.TASKS}
    ns = argparse.Namespace(url=url, model=model, temperature=a.temperature, max_tokens=a.max_tokens, timeout=a.timeout)

    def one(t):
        text, _ = bench.ask(ns, bench.prompt_for(t), 0)
        return t["id"], bench.check(t, bench.extract(text))[0]

    with cf.ThreadPoolExecutor(a.parallel) as ex:
        return dict(ex.map(one, [by[i] for i in ids]))


def config(cfg, port, cut_gguf, cut_pack, model):
    """A copy of the live config for one cut: its GGUF and its pack, no --expert-profile (a profile is
    refused when its layer x expert count differs from the model's), and its own port and log."""
    c = json.loads(pathlib.Path(cfg).read_text())
    args = c["args"]
    for flag, value in (("--native", cut_gguf), ("--pack", cut_pack)):
        args[args.index(flag) + 1] = str(value)
    if "--expert-profile" in args:
        i = args.index("--expert-profile"); del args[i:i + 2]
    c["args"], c["port"], c["model_name"] = args, port, model
    c["log"] = str(pathlib.Path(cfg).with_name(f"log-{model}.txt"))
    path = pathlib.Path(cfg).with_name(f"cfg-{model}.json")
    path.write_text(json.dumps(c, indent=1))
    return path


def loop(a, score=None, cut=None, serve=None):
    score, cut, serve = score or globals()["score"], cut or globals()["cut"], serve or globals()["serve"]
    run = pathlib.Path(a.run); run.mkdir(parents=True, exist_ok=True)
    path = run / "state.json"

    def save():
        tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(st)); tmp.replace(path)

    src = pathlib.Path(a.gguf)
    settings = {k: getattr(a, k) for k in ("arm", "seed", "step", "allow_lost", "min_experts", "max_tokens",
                                           "temperature", "parallel", "jobs", "port", "experts", "layers", "used")}
    settings.update(coding=bench.suite_id(bench.TASKS), gguf=src.name, size=src.stat().st_size)
    if path.exists():
        st = json.loads(path.read_text())
        if st.get("settings") != settings:
            raise ValueError("settings or tasks differ. Use a new --run directory")
    else:
        url = f"http://127.0.0.1:{a.port}/v1"
        ids = [t["id"] for t in bench.TASKS if t["split"] == "search"]
        print("scoring the original model", flush=True)
        first = score(url, a.model, ids, a)
        again = score(url, a.model, [k for k, v in first.items() if v][::-1], a)   # a task must pass twice
        base = [k for k, v in first.items() if v and again.get(k, False)]
        if not base:
            raise ValueError("the original passed no search task: check the engine and --max-tokens")
        st = dict(settings=settings, base=base, keep=[list(range(a.experts))] * a.layers, step=None, done=False, log=[])
        print(f"original: {len(base)}/{len(ids)} search tasks passed twice", flush=True)
        save()

    st["step"] = st["step"] or max(1, int(a.experts * a.step))
    while not st["done"]:
        n = len(st["keep"][0]); step = min(st["step"], n - max(a.min_experts, a.used))
        if step < 1:
            st["done"] = True; save(); break
        order = ranking(a.meta, st["keep"], a.arm, a.seed)
        keep = keep_lists(order, step)
        t0, gguf = time.time(), run / f"cut-{n - step}.gguf"
        try:
            cut(a.gguf, gguf, keep, a.jobs)
            pk = pack(gguf, a.pack, run / f"pack-{n - step}", a.python)
            serve(config(a.cfg, a.port, gguf, pk, f"cut-{n - step}"), a.port, a.python, a.strata_dir)
            got = score(f"http://127.0.0.1:{a.port}/v1", f"cut-{n - step}", st["base"], a)
            lost = sorted(k for k in st["base"] if not got.get(k, False))
            good = len(lost) <= a.allow_lost
            error = None
        except Exception as exc:                                    # a crashed engine is a failed trial, not a lost run
            lost, good, error = None, False, f"{type(exc).__name__}: {exc}"
        st["log"].append(dict(what=f"{n} -> {n - step}", arm=a.arm, accepted=good, experts=n - step,
                              lost=lost, seconds=round(time.time() - t0), error=error))
        print(f"{'KEEP' if good else 'UNDO'} {n} -> {n - step}: " + ("tasks skipped" if lost is None else f"lost {len(lost)} {lost}"), flush=True)
        if good:
            st["keep"] = keep
        elif step == 1:
            st["done"] = True
        else:
            st["step"] = step // 2
        save()
        if not good and a.forget and gguf.exists():                  # only cuts this loop made
            gguf.unlink()
    return st


def report(st):
    print(f"arm {st['settings']['arm']}, original passed {len(st['base'])} search tasks")
    for e in st["log"]:
        print(f"{'KEEP' if e['accepted'] else 'UNDO'} {e['what']} ({e['arm']}): "
              + ("tasks skipped" if e["lost"] is None else f"lost {len(e['lost'])} {' '.join(e['lost'])}")
              + ("" if e["accepted"] else f" [{e['error']}]") + f", {e['seconds']}s")


def estimate(a):
    """Disk and time per cut, from the real file and the live server's logged speed."""
    reader = GGUFReader(a.gguf)
    n, used, layers = gguf_prune.counts(reader)
    expert = sum(t.data.nbytes for t in reader.tensors if gguf_prune.EXPERT.search(t.name) and LAYER.match(t.name))
    other = sum(t.data.nbytes for t in reader.tensors) - expert
    work = {}
    for t in reader.tensors:
        if gguf_prune.EXPERT.search(t.name) and LAYER.match(t.name):
            work[t.tensor_type.name] = work.get(t.tensor_type.name, 0) + t.data.nbytes // GGML_QUANT_SIZES[t.tensor_type][1]
    decode = None
    if a.log:
        m = re.findall(r"(\d+) generated in \d+ ms \(([\d.]+) tok/s\)", pathlib.Path(a.log).read_text()[-400000:])
        decode = sum(float(x[1]) for x in m) / len(m) if m else None
    print(f"{n} experts per layer, {layers} layers, {used} used per token; source {other + expert:,} bytes")
    for k in (n - int(n * a.step), n // 2, a.min_experts or 48):
        secs = sum(b / RATE.get(t, 997) for t, b in work.items()) * k / n / a.jobs
        print(f"  {k} experts: {(other + expert * k // n) / 1e9:.1f} GB per cut, {secs / 3600:.1f} h to cut at {a.jobs} jobs")
    size = (other + expert * (n - int(n * a.step)) // n) / 1e9
    free = shutil.disk_usage(a.run).free
    print(f"free on the run's disk: {free / 1e9:.0f} GB; {(free - 20e9) / 1e9 / size:.0f} cuts fit above a 20 GB floor")
    if decode:
        tasks = len([t for t in bench.TASKS if t["split"] == "search"])
        print(f"logged decode {decode:.0f} tok/s: about {tasks * a.max_tokens / decode / max(1, a.parallel) / 60:.0f} min to score the search tasks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    l = s.add_parser("loop"); l.add_argument("--run", required=True); l.add_argument("--gguf", required=True)
    l.add_argument("--pack", required=True); l.add_argument("--strata-dir", required=True); l.add_argument("--cfg", required=True)
    l.add_argument("--meta", default=""); l.add_argument("--arm", choices=("usage", "random"), default="usage")
    l.add_argument("--seed", type=int, default=0); l.add_argument("--step", type=float, default=0.125)
    l.add_argument("--allow-lost", type=int, default=14); l.add_argument("--min-experts", type=int, default=48)
    l.add_argument("--experts", type=int, default=256); l.add_argument("--layers", type=int, default=40)
    l.add_argument("--used", type=int, default=8); l.add_argument("--jobs", type=int, default=8)
    l.add_argument("--model", default="local"); l.add_argument("--port", type=int, default=8080)
    l.add_argument("--max-tokens", type=int, default=8192); l.add_argument("--temperature", type=float, default=0.0)
    l.add_argument("--parallel", type=int, default=4); l.add_argument("--timeout", type=int, default=1800)
    l.add_argument("--python", default=sys.executable); l.add_argument("--forget", action="store_true", help="delete an undone cut")
    r = s.add_parser("report"); r.add_argument("--run", required=True)
    c = s.add_parser("compare"); c.add_argument("--run", nargs=2, required=True)
    e = s.add_parser("estimate"); e.add_argument("--gguf", required=True); e.add_argument("--log")
    e.add_argument("--jobs", type=int, default=8); e.add_argument("--step", type=float, default=0.125)
    e.add_argument("--min-experts", type=int, default=48); e.add_argument("--run", default=".")
    e.add_argument("--max-tokens", type=int, default=8192); e.add_argument("--parallel", type=int, default=4)
    a = p.parse_args()
    if a.cmd == "loop":
        loop(a)
    elif a.cmd == "report":
        report(json.loads((pathlib.Path(a.run) / "state.json").read_text()))
    elif a.cmd == "compare":
        for run in a.run:
            st = json.loads((pathlib.Path(run) / "state.json").read_text())
            kept = [x for x in st["log"] if x["accepted"]]
            print(f"{run}: arm {st['settings']['arm']}, {len(kept)} accepted cuts, last {kept[-1]['experts'] if kept else st['settings']['experts']} experts, "
                  f"lost {kept[-1]['lost'] if kept else []}")
    else:
        estimate(a)