#!/bin/bash
# nf04: the first real phrase-table ablation on Swift Heretic (40 layers x 256 experts, IQ3_XXS + PLE table).
# Claude runs this with the fleet paused: it owns port 8080 and restarts the engine three times.
#
#   run_ple_ablation.sh              # ple-on, ple-off (--no-ple), ple-on again
#   run_ple_ablation.sh --dry-run    # no engine, no GPU: synthetic results through the report
#
# The live config is never edited: each arm serves a copy of it under runs/, and the last thing the
# script does is put the machine back on the untouched strata-swift-heretic.json. Model-written code
# from bench.py runs in a bwrap box with no network, no home and no other repo; the only way out is a
# unix-socket relay to the server (the pattern in /home/rhy/strata-fleet/bench/ab-sealed/).
set -uo pipefail

F=/home/rhy/strata-fleet
REPO=$F/repos/qwen4nofacts
STRATA_DIR=${STRATA_DIR:-/media/rhy/data/strata-qwen4/wt-main/terminal}
CFG=$STRATA_DIR/strata-swift-heretic.json
PY=$STRATA_DIR/.venv/bin/python
BOX=$F/bench/ab-sealed/box.sh
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
OUT=${OUT:-$REPO/runs/ple-ablation-$(date +%Y%m%d-%H%M)}
mkdir -p "$OUT"
LOG=$OUT/run.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
die() { say "FATAL: $*"; exit 1; }

# Same generation settings in every arm, so the comparisons are about the table and nothing else.
SPLIT_ARGS=(--samples 1 --temperature 0.0 --max-tokens 8192 --parallel 4 --timeout 1800)
TRIVIA_ARGS=(--parallel 4 --max-tokens 4096 --temperature 0.0 --timeout 600)
REASON_ARGS=(--seed 701 --cases 30 --max-tokens 1024 --parallel 4 --timeout 600)
URL=http://127.0.0.1:9000/v1          # inside the box; the relay puts the server on 9000

synthetic() {   # synthetic <dir>: fake arm results with the real suite fingerprints
    python3 - "$1" "$REPO" <<'PY'
import json, pathlib, random, sys
out = pathlib.Path(sys.argv[1]); rng = random.Random(7)
sys.path.insert(0, sys.argv[2])
import bench, trivia, reasoning
def tasks(split, drop):
    ts = [t for t in bench.TASKS if split in ("all", t["split"])]
    t = {x["id"]: dict(cat=x["cat"], split=x["split"], passed=rng.random() > drop, rate=1.0,
                       samples=[dict(ok=True, why="", finish="stop", text="")]) for x in ts}
    return dict(model="mock", temperature=0.0, samples=1, max_tokens=8192, suite=bench.suite_id(ts), tasks=t)
def reasoning_report(seed_drop):
    rows = reasoning.cases(701, 30)
    summ = {}
    for d in ("1", "3", "5"):
        summ[d] = dict(cases=10, both_correct=rng.randint(6, 9) - seed_drop, missing_correct=rng.randint(7, 10) - seed_drop,
                       all_three=rng.randint(5, 8) - seed_drop, false_abstentions=rng.randint(0, 3), invalid=rng.randint(0, 2))
    return dict(model="mock", suite=bench.suite_id(rows), seed=701, temperature=0.0, max_tokens=1024,
                summary=summ, results=[])
for arm, drop in (("ple-on", 0.10), ("ple-off", 0.30), ("ple-on-2", 0.10)):
    (out / f"bench-search-{arm}.json").write_text(json.dumps(tasks("search", drop)))
    (out / f"bench-holdout-{arm}.json").write_text(json.dumps(tasks("holdout", drop)))
    ans = {t["id"]: (t["accept"][0] if rng.random() > drop else ("I don't know" if rng.random() < 0.5 else "Zanzibar"))
           for t in trivia.ITEMS}
    fin = {t["id"]: "stop" for t in trivia.ITEMS}
    (out / f"trivia-{arm}.json").write_text(json.dumps(dict(model="mock", known=0, made_up=0, unsure=0, reading=0,
        verdicts={}, answers=ans, suite=bench.suite_id(trivia.ITEMS), temperature=0.0, max_tokens=4096, finish=fin)))
    (out / f"reasoning-{arm}.json").write_text(json.dumps(reasoning_report(0 if arm != "ple-off" else 3)))
    (out / f"metrics-{arm}.json").write_text(json.dumps(dict(
        arm=arm, decode_tok_s=250 if arm != "ple-off" else 290, prefill_tok_s=6000,
        vram_peak_mib=14000, ram_peak_mib=60000, wall_s=3600)))
print("synthetic results written to", out)
PY
}

if [ "$DRY" = 1 ]; then
    D=$OUT-dry; mkdir -p "$D"
    synthetic "$D" > "$D/dry.log" 2>&1 || { cat "$D/dry.log"; die "synthetic results failed"; }
    $PY "$REPO/report_ple_ablation.py" --run "$D" --out "$D/report.txt" || die "report failed"
    say "dry run ok: report at $D/report.txt"; sed -n '1,12p' "$D/report.txt"; exit 0
fi

[ -f "$CFG" ] || die "no live config at $CFG"
[ -x "$PY" ] || die "no Strata python at $PY"
[ -x "$BOX" ] || die "no box.sh at $BOX"
command -v bwrap >/dev/null || die "bwrap is missing"

stop_server() {
    pkill -f "serve/server.py --engine strata" 2>/dev/null
    pkill -f "engine/strata --serve" 2>/dev/null
    for _ in $(seq 40); do curl -fsS -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1 || return 0; sleep 1; done
    pkill -9 -f "engine/strata --serve" 2>/dev/null; sleep 2
}

serve() {   # serve <config> <arm>: start the engine on a config copy and wait until it answers
    local cfg=$1 arm=$2
    stop_server
    ( cd "$STRATA_DIR" && setsid -f env STRATA_DIR="$STRATA_DIR" "$PY" serve/server.py \
        --engine strata --config "$cfg" --port 8080 >> "$OUT/server-$arm.log" 2>&1 < /dev/null ) \
        || die "could not start the server on $cfg"
    local t=0
    for _ in $(seq 120); do
        curl -fsS -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"loaded": *true' && { say "$arm: loaded after ${t}s"; return 0; }
        sleep 5; t=$((t + 5))
    done
    tail -20 "$OUT/server-$arm.log" >> "$LOG"
    die "$arm: server not loaded after 600 s"
}

# Sample VRAM and RAM while an arm is scored, then reduce the server log to tok/s for that arm.
monitor() {  # monitor <arm>
    local arm=$1
    ( while :; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' >> "$OUT/vram-$arm.txt"
        awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {print int(t/1024) - int($2/1024)}' /proc/meminfo >> "$OUT/ram-$arm.txt"
        sleep 5
      done ) & MON=$!
}

unmonitor() { kill "$MON" 2>/dev/null; wait "$MON" 2>/dev/null; }

metrics() {  # metrics <arm> <log-start> <log-end> <seconds>
    local arm=$1 start=$2 end=$3 secs=$4
    $PY - "$OUT" "$arm" "$start" "$end" "$secs" "$STRATA_DIR/strata-swift-heretic.log" <<'PY'
import json, pathlib, re, sys
out, arm, start, end, secs = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
log = pathlib.Path(sys.argv[6])
def peak(name):
    p = out / name
    v = [int(x) for x in p.read_text().split()] if p.exists() else []
    return max(v) if v else None
dec, pre = [], []
if log.exists() and end > start:
    with log.open("rb") as f:
        f.seek(start)
        for line in f.read(end - start).decode("utf8", "replace").splitlines():
            m = re.search(r"prompt \d+ tokens = .*?\(([\d.]+) tok/s\), (\d+) generated in \d+ ms \(([\d.]+) tok/s\)", line)
            if m: pre.append(float(m.group(1))); dec.append(float(m.group(3)))
avg = lambda v: round(sum(v) / len(v), 1) if v else None
(out / f"metrics-{arm}.json").write_text(json.dumps(dict(
    arm=arm, decode_tok_s=avg(dec), prefill_tok_s=avg(pre), vram_peak_mib=peak("vram-%s.txt" % arm),
    ram_peak_mib=peak("ram-%s.txt" % arm), wall_s=secs)))
PY
}

# Run one scoring command inside the box: no network, no home, no other repo. The server is reached
# through a unix socket, so the model's own code cannot see anything outside /work.
in_box() {  # in_box <log> <command...>
    local log=$1; shift
    local sock=$OUT/sock; mkdir -p "$sock"
    python3 "$F/bench/ab-sealed/relay.py" unix2tcp "$sock/model.sock" 8080 & local relay=$!
    bwrap --unshare-all --die-with-parent --new-session --clearenv \
      --ro-bind /usr /usr --ro-bind /etc /etc --symlink usr/bin /bin --symlink usr/sbin /sbin \
      --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --ro-bind /sys /sys \
      --tmpfs /tmp --tmpfs /run --dir /home/box \
      --ro-bind "$F/bench/ab-sealed/relay.py" /home/box/relay.py \
      --bind "$REPO" /work --bind "$sock" /sock --chdir /work \
      --setenv HOME /home/box --setenv USER box --setenv LANG C.UTF-8 \
      --setenv PATH /usr/bin:/usr/sbin \
      bash -c 'python3 /home/box/relay.py tcp2unix 9000 /sock/model.sock & sleep 1; exec "$@"' _ "$@" \
      > "$log" 2>&1
    local rc=$?
    kill "$relay" 2>/dev/null
    return $rc
}

score() {   # score <arm>
    local arm=$1 logoff t0 t1 englog=$STRATA_DIR/strata-swift-heretic.log
    local rel=${OUT#"$REPO"/}                      # results are written inside /work, so use a repo-relative path
    logoff=$(stat -c %s "$englog" 2>/dev/null || echo 0)
    monitor "$arm"
    t0=$(date +%s)
    in_box "$OUT/bench-search-$arm.log" python3 bench.py run --url "$URL" --model "ple-$arm" --split search \
        --out "$rel/bench-search-$arm.json" "${SPLIT_ARGS[@]}"
    say "$arm: bench search rc=$? $(grep -c '^PASS' "$OUT/bench-search-$arm.log" 2>/dev/null) passes"
    in_box "$OUT/bench-holdout-$arm.log" python3 bench.py run --url "$URL" --model "ple-$arm" --split holdout \
        --out "$rel/bench-holdout-$arm.json" "${SPLIT_ARGS[@]}"
    say "$arm: bench holdout rc=$? $(grep -c '^PASS' "$OUT/bench-holdout-$arm.log" 2>/dev/null) passes"
    in_box "$OUT/trivia-$arm.log" python3 trivia.py run --url "$URL" --model "ple-$arm" --out "$rel/trivia-$arm.json" "${TRIVIA_ARGS[@]}"
    say "$arm: trivia rc=$? $(tail -1 "$OUT/trivia-$arm.log")"
    in_box "$OUT/reasoning-$arm.log" python3 reasoning.py --url "$URL" --model "ple-$arm" --out "$rel/reasoning-$arm.json" "${REASON_ARGS[@]}"
    say "$arm: reasoning rc=$?"
    unmonitor
    t1=$(date +%s)
    metrics "$arm" "$logoff" "$(stat -c %s "$englog" 2>/dev/null || echo 0)" "$((t1 - t0))"
    say "$arm: scored in $((t1 - t0)) s"
}

# Arm configs are copies, so the live file is untouched. --no-ple is appended to the engine args.
make_cfg() {  # make_cfg <arm> <extra engine args...>
    $PY - "$CFG" "$OUT/config-$1.json" "${@:2}" <<'PY'
import json, pathlib, sys
src, dst, extra = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3:]
c = json.loads(src.read_text())
for a in extra:
    if a not in c["args"]: c["args"].append(a)
dst.write_text(json.dumps(c, indent=1))
PY
}

restore() {  # put the machine back on the untouched live config
    say "restoring the live config: $CFG"
    stop_server
    ( cd "$STRATA_DIR" && setsid -f env STRATA_DIR="$STRATA_DIR" "$PY" serve/server.py \
        --engine strata --config "$CFG" --port 8080 >> "$OUT/server-restored.log" 2>&1 < /dev/null )
    for _ in $(seq 120); do
        curl -fsS -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"loaded": *true' && { say "live model back up"; return 0; }
        sleep 5
    done
    say "WARNING: live model did not come back up within 600 s; see $OUT/server-restored.log"
}
trap restore EXIT

make_cfg ple-on
make_cfg ple-off --no-ple
make_cfg ple-on-2

say "arm 1/3 ple-on (phrase table on)"
serve "$OUT/config-ple-on.json" ple-on
score ple-on
say "arm 2/3 ple-off (--no-ple)"
serve "$OUT/config-ple-off.json" ple-off
score ple-off
say "arm 3/3 ple-on-2 (run-to-run variation)"
serve "$OUT/config-ple-on-2.json" ple-on-2
score ple-on-2

$PY "$REPO/report_ple_ablation.py" --run "$OUT" --out "$OUT/report.txt" || die "report failed"
cat "$OUT/report.txt"
say "done: $OUT"