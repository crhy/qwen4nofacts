#!/usr/bin/env bash
# Collect routing traces from the Swift Heretic engine over the 69 search tasks and a --calib code folder.
# The engine wants the whole GPU: run with the fleet paused and the Strata server stopped.
#   collect_routing.sh --out runs/nf03 --calib /path/to/code [--max-new 2048] [--calib-pieces 64] [--dry-run]
# Holdout tasks, trivia and reasoning prompts are never touched: only bench.py's search split and --calib.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ENGINE=${ENGINE:-/media/rhy/data/strata-qwen4/wt-main/terminal/engine/strata}
PACK=${PACK:-/media/rhy/data/Models/Swift-Qwen4-Heretic/pack/swift-heretic-iq3xxs}
GGUF=${GGUF:-/media/rhy/data/Models/Swift-Qwen4-Heretic/swift-heretic-trunk40.gguf}
PLE=${PLE:-/media/rhy/data/Models/Qwen4-35B-A3B/Qwen4-35B-A3B-engram-Q8_0.gguf_file}
PROFILE=${PROFILE:-/media/rhy/data/strata-qwen4/expert-profile-40x256.bin}
OUT=${OUT:-runs/routing} MAX_NEW=2048 CALIB_MAX_NEW=64 CALIB_PIECES=64 CALIB_TOKENS=1024 DRY=0
CALIB=${CALIB:-$HERE}
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --calib) CALIB="$2"; shift 2;;
    --max-new) MAX_NEW="$2"; shift 2;;
    --calib-max-new) CALIB_MAX_NEW="$2"; shift 2;;
    --calib-pieces) CALIB_PIECES="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
[ -d "$CALIB" ] || { echo "no --calib folder: $CALIB" >&2; exit 2; }
[ -x "$ENGINE" ] || { echo "engine not executable: $ENGINE" >&2; exit 1; }
[ -d "$PACK/tokenizer" ] || { echo "no pack tokenizer: $PACK/tokenizer" >&2; exit 1; }
mkdir -p "$OUT/prompts" "$OUT/tokens" "$OUT/traces"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

python3 - "$HERE" "$OUT" <<'EOF'
import pathlib, sys
here, out = sys.argv[1], pathlib.Path(sys.argv[2])
sys.path.insert(0, here)
import bench
rows = []
for t in bench.TASKS:
    if t["split"] != "search":
        continue
    name = t["id"].replace("/", "__")
    (pathlib.Path(out) / "prompts" / (name + ".txt")).write_text(bench.prompt_for(t))
    rows.append((t["id"], t["cat"]))
pathlib.Path(out / "tasks.tsv").write_text("".join(f"{i}\t{c}\n" for i, c in rows))
print(f"{len(rows)} search tasks")
EOF

PROSE='\.md$|\.markdown$|\.rst$|\.txt$|\.html$|\.htm$|\.log$|\.csv$'
: > "$OUT/meta.jsonl"
{
  while IFS=$'\t' read -r id cat; do
    safe=${id//\//__}
    tok="$OUT/tokens/$safe.txt"; bin="$OUT/traces/$safe.bin"
    python3 "$HERE/route_rank.py" tokenize --pack "$PACK" < "$OUT/prompts/$safe.txt" > "$tok"
    n=$(tr ',' '\n' < "$tok" | wc -l)
    cmd="LD_LIBRARY_PATH=/usr/local/cuda/lib64 $ENGINE generate --pack $PACK --native $GGUF --ple-gguf $PLE --ple-io ram --kv q4_0 --max-context 262144 --expert-profile $PROFILE --expert-cache 9400 --prefill auto --gpu 0 --tokens-file $tok --dump-routing $bin --max-new $MAX_NEW --greedy"
    echo "$id prompt=$n tokens"
    if [ "$DRY" = 0 ]; then
      (cd "$(dirname "$ENGINE")/.." && "$cmd")
    else
      echo "  $cmd"
    fi
    echo "{\"task\": \"$id\", \"cat\": \"$cat\", \"dump\": \"$bin\", \"prompt_positions\": $n}" >> "$OUT/meta.jsonl"
  done < "$OUT/tasks.tsv"
  find "$CALIB" -type f ! -path '*/.git/*' ! -path '*/runs/*' ! -path '*/__pycache__/*' | grep -Ev "$PROSE" | sort | head -n "$CALIB_PIECES" | while read -r f; do
    safe=$(echo "${f/#$CALIB/}" | tr '/.' '__')
    tok="$OUT/tokens/calib__${safe}.txt"; bin="$OUT/traces/calib__${safe}.bin"
    head -c 8192 "$f" | python3 "$HERE/route_rank.py" tokenize --pack "$PACK" | tr ',' '\n' | head -n "$CALIB_TOKENS" | paste -sd, > "$tok" || true
    n=$(tr ',' '\n' < "$tok" | wc -l)
    cmd="LD_LIBRARY_PATH=/usr/local/cuda/lib64 $ENGINE generate --pack $PACK --native $GGUF --ple-gguf $PLE --ple-io ram --kv q4_0 --max-context 262144 --expert-profile $PROFILE --expert-cache 9400 --prefill auto --gpu 0 --tokens-file $tok --dump-routing $bin --max-new $CALIB_MAX_NEW --greedy"
    echo "calib$f prompt=$n tokens"
    if [ "$DRY" = 0 ]; then
      (cd "$(dirname "$ENGINE")/.." && "$cmd")
    else
      echo "  $cmd"
    fi
    echo "{\"task\": \"calib/$safe\", \"cat\": \"calib\", \"dump\": \"$bin\", \"prompt_positions\": $n}" >> "$OUT/meta.jsonl"
  done
} > "$OUT/collect.log" 2>&1
echo "wrote $OUT/meta.jsonl ($(wc -l < "$OUT/meta.jsonl") traces), log: $OUT/collect.log"
[ "$DRY" = 0 ] && echo "then: python3 route_rank.py rank --meta $OUT/meta.jsonl --out $OUT/rank.json"
exit 0