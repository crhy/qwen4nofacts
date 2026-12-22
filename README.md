# qwen4nofacts

Shrink Qwen 4 35B (a mixture-of-experts model) by removing its phrase memory and least-used experts, while 100 programming
tasks check that it can still code. **Status: tools only. No real model has been scored or pruned yet.**

- `bench.py`, `tasks_*.py`: the 100 tasks and their runner
- `trivia.py`: 100 general-knowledge questions, to measure how many facts are left
- `prune.py`: the pruning search and exporter
- `test_prune.py`: checks `prune.py` on a tiny random Qwen 4 model, on CPU

## The tasks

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

Tasks are also marked `classic` (38 well-known textbook problems a model may simply recall) or `novel` (62). The run summary shows
both. For this project, `novel` is the number to trust.

Not covered: multi-file projects, long inputs, or using tools over several turns.

## Use

**`run` executes model-written code. On Linux it is cut off from the network where the system allows that (`selfcheck` tells you), but it can still read and write your files, so use a container or VM.**

    python3 bench.py selfcheck
    python3 bench.py run --url http://localhost:8080/v1 --model original --split search --out base.json
    python3 bench.py run --url http://localhost:8080/v1 --model cut-001 --split search --out cut-001.json
    python3 bench.py compare base.json cut-001.json     # lists tasks lost; exit code 1 if any

Any OpenAI-compatible server works, llama-server included. Set `BENCH_API_KEY` if it needs a key.
`--samples 3 --temperature 0.6` counts a task as passed only on a majority, which is steadier than one try.

## Trivia test

    python3 trivia.py selfcheck
    python3 trivia.py run --url http://localhost:8080/v1 --model original --out trivia-base.json

| Score | Meaning | Goal |
|---|---|---|
| known (of 100) | correct from memory | low |
| made up | wrong answer given as if true | low |
| unsure | says it does not know | high |
| reading (of 20) | uses an invented fact given in the prompt | stay high |

Low `known` with high `reading` means facts are gone and the model still works. If both fall, the model is just broken.
Pruning can lower `known` but rarely teaches a model to say "I don't know"; if `made up` rises instead, that needs training.
Programming facts are left out, because coding needs them. `prune.py` reports these scores with every holdout check and never uses
them to choose a cut.

## Pruning

Needs `torch` and `transformers` (tested with 2.16.0 and 5.27.1), and enough GPU memory for the whole model, plus about as much
system RAM for an untouched copy of the experts. Partly offloaded models are refused.

    python3 test_prune.py
    python3 prune.py search --model Qwen/Qwen4-35B-A3B --run runs/a --calib ~/some-code     # run again to resume
    python3 prune.py report --run runs/a                 # size, tasks lost and facts left after each cut
    python3 prune.py export --run runs/a --out pruned-model

1. The original model answers all 100 tasks, then the `search` tasks it passed again in another order. Only tasks passed both
   times can be lost, so chance failures are not blamed on a cut.
2. The first cut tried is the PLE table, a hashed lookup table of short token phrases kept apart from the layers that compute.
3. Then experts are ranked in each layer by how much they are used while writing correct answers, and the least used go first:
   12.5% per layer to begin with. The ranking is redone after every cut. `--calib` adds a folder of ordinary source code to the
   ranking, so experts are judged on more than these tasks. Use varied code in the languages you care about.
4. Each cut must pass a quick loss check and then the 69 `search` tasks. Tasks that broke before
   run first, and a cut is abandoned once it has lost too many. Failed cuts are undone exactly and the size is halved.
   The search stops when removing one more expert per layer fails.
5. The 31 `holdout` tasks are only reported, never used to choose a cut. If they fall while `search` holds, stop trusting the run.

Experts are removed whole, and every layer keeps the same number, so the export is an ordinary smaller model.
`--allow-lost` (default 2) sets how many tasks may be lost in total; one or two can flip by chance.
`--thinking` lets the model reason first. It is slower and needs a larger `--max-new`, such as 16384.

| Experts per layer | Parameters, without the PLE table | At about 4.5 bits |
|---|---|---|
| 256 (original) | 35.1B | 19.8 GB |
| 128 | 19.0B | 10.7 GB |
| 64 | 10.9B | 6.2 GB |
| 32 | 6.9B | 3.9 GB |
| 16 | 4.9B | 2.8 GB |
| 8 (minimum) | 3.9B | 2.2 GB |

Sizes are calculated from the default Qwen 4 MoE text config in Transformers with 8 experts per token, not from a real checkpoint.
A 4 GB card also has to hold the context, so aim for 3 GB or less.
