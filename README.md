# prune-bench

100 programming tasks for checking whether a model still works after weights are removed.
Every task has a precise prompt, hidden tests and a reference solution. Needs Python 3.10+, Node, gcc and GNU tools on Linux.

| Category | Tasks | What it exercises |
|---|---|---|
| algorithms | 15 | graphs, dynamic programming, searching, speed limits |
| data_structures | 10 | stateful classes with exact rules |
| parsing | 12 | text formats, small languages, escaping |
| debugging | 12 | repairing supplied broken code |
| extend_code | 8 | adding features without breaking behaviour |
| invented_rules | 10 | made-up APIs, languages and games that cannot have been memorized |
| trace | 8 | working out what code prints |
| sql, bash, javascript, c | 7, 6, 6, 6 | the same skills in other languages |

`invented_rules` and `trace` lean most on reasoning. If they hold while bash, sql or c fall, the cut probably removed
language knowledge; if they fall first, it hit reasoning.

## Use

**`run` executes model-written code and is not a security sandbox. Use a container or VM with no network access beyond the model server.**

    python3 bench.py selfcheck
    python3 bench.py run --url http://localhost:8080/v1 --model original --split search --out base.json
    python3 bench.py run --url http://localhost:8080/v1 --model cut-001 --split search --out cut-001.json
    python3 bench.py compare base.json cut-001.json     # lists tasks lost; exit code 1 if any

Any OpenAI-compatible server works, llama-server included. Set `BENCH_API_KEY` if it needs a key.
`--samples 3 --temperature 0.6` counts a task as passed only on a majority, which is steadier than one try.

## Pruning loop

1. Score the original model. Only tasks it passes can be lost.
2. Remove groups (experts, neurons, attention heads), not single weights: 35 billion separate tests would never finish.
   Rank groups by estimated importance and try the least important first.
3. After each cut, run a cheap check first, such as the change in loss on held-out code. Run this suite only on cuts that pass it.
4. If tasks are lost, undo the cut and try half of it. Otherwise keep it and continue.
5. `search` (69 tasks) guides the cuts. Run `holdout` (31 tasks) only at milestones. If search holds and holdout falls,
   the model is being fitted to the tasks, not kept capable.
6. A single lost task can be noise. Run the original twice to see how much its own results vary before setting a limit.

Zeroed weights save no memory by themselves: remove whole structures and re-export the model to make it smaller.
