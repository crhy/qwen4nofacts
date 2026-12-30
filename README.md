# qwen4nofacts

Shrink **Swift Heretic** — the starting model, an uncensored fine-tune of Qwen 4 35B A3B (a mixture-of-experts model) — by testing whether its phrase table and least useful experts can be removed while preserving coding and reasoning. Measure whether closed-book recall declines and whether uncertainty increases. **Status: tools only. No real model has been scored or pruned yet.**

- `bench.py`, `tasks_*.py`: the 100 tasks and their runner
- `trivia.py`: 100 general-knowledge questions, plus 20 reading controls
- `reasoning.py`: fresh, seeded rule changes and missing-evidence controls
- `prune.py`: the pruning search and exporter
- `repair.py`: trains a pruned model on the original's own answers, to win back lost skill
- `test_prune.py`, `test_repair.py`: check both on a tiny random Qwen 4 model, on CPU

[Start on your own machine](LOCAL.md) · [Experiment plan and alternate tests](EXPERIMENTS.md) · [What was fixed and why](CHANGES.md) · [Papers behind the plan](PAPERS.md) · [What JEPA papers offer](JEPA.md) · [Offline evaluation checks](test_evaluation.py)

A lower trivia score alone cannot establish that knowledge was removed. The model could be refusing, guessing, failing to format answers or losing general ability. Report coding retention, fresh reasoning, reading, incorrect answers and abstention together.

## Starting with Swift Heretic

The starting model is **Swift Heretic**: `ukisai/Swift-Qwen4-35B-A3B`, UkisAI's fine-tune that thinks about half as much, made uncensored ("Heretic"). It won rhY's own coding comparison on speed with similar quality (issue #1), so it replaces plain Qwen4-35B-A3B as the base for this project. Everything else about it matches plain Qwen4-35B-A3B: 40 layers, 256 experts per layer, 8 used per token, and the separate phrase table (PLE) on layer 2. Differences from plain Qwen4-35B-A3B: the fine-tune (shorter thinking, different answers) and the uncensoring edit.

What is on disk on rhY's machine (bigboy, measured 2026-12-22):

- Quantized, not full precision: `/media/rhy/data/Models/Swift-Qwen4-Heretic/swift-heretic-trunk40.gguf` (15 GB, GSQ-RCO IQ3_XXS), plus the original two GGUF shards beside it.
- The phrase table is the separate file `/media/rhy/data/Models/Qwen4-35B-A3B/Qwen4-35B-A3B-engram-Q8_0.gguf_file`.
- No full-precision weights here. `prune.py` needs them and about 111 GB of GPU memory. The machine is an RTX 4070 Ti SUPER 16 GB with 85 GB RAM.
- The engine is `/media/rhy/data/strata-qwen4/wt-main` (a Strata fork); `terminal/engine/strata --help` lists `--no-ple` (answer without the phrase table), `--dump-routing` and `--expert-profile`. Config: `terminal/strata-swift-heretic.json`.

Full-precision weights are published (checked 2026-12-30, read-only): `ukisai/Swift-Qwen4-35B-A3B` (safetensors, 105.9 GiB, apache-2.0, not gated) and `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic` (safetensors, 105.8 GiB, apache-2.0, not gated). That matches the calculated ~111 GB below.

### Two tracks

**Local and free** — on this PC, on the quantized GGUF, served by llama.cpp or the Strata engine:

- Score Swift Heretic as served: `bench.py run`, `trivia.py run`, `reasoning.py` against it.
- Cut the phrase table: serve the same file with `--no-ple` and score again. The difference is the PLE cut, measurable for free.
- Rank and cut whole experts: `--dump-routing` / `--expert-profile` give the routing evidence `prune.py` computes in memory; the GGUF can then be cut with llama.cpp tools or rebuilt from the safetensors.
- What it can show: task pass rates and recall at 15 GB, the cost of dropping the phrase table, expert routing. What it cannot show: the `prune.py` search (REAP ranking, exact cuts, loss checks) and `repair.py` training, which need full-precision weights in memory.

**Paid** — one rented H200 (141 GB), full-precision weights:

- `prune.py search --model ukisai/Swift-Qwen4-35B-A3B` (or the Heretic safetensors repo), then `repair.py`. The full pipeline: PLE cut, expert cuts down to 48 per layer, repair, export.
- What it can show: the real 4 GB target model, judged on tasks solved. What it cannot show for free: nothing about the local track replaces it.

**Which local result would justify paying:** if the `--no-ple` comparison holds coding within noise (the phrase table is not carrying the coding skill) and the quantized model passes a reasonable share of the 69 search tasks, the paid run is worth it. If `--no-ple` collapses coding, the phrase table matters more than the DarkMatter write-up suggested and the cut plan changes before spending anything.

Sizes below are calculated, not measured:

| | At 16-bit |
|---|---|
| Model (35.1B parameters) | 70 GB |
| Phrase table, stored on top of that (about 20.5B) | 41 GB |
| **GPU memory to begin with** | **about 111 GB, plus working room** |
| System RAM, for the untouched copy of the experts | about 65 GB |

GPU memory can be spread over several cards, for example two of 80 GB. The search needs less once the phrase table is gone.

Every script takes the model as an argument: `prune.py search --model <hf-id-or-path>` (default `ukisai/Swift-Qwen4-35B-A3B`; a local checkpoint path works), and `bench.py` / `trivia.py` / `reasoning.py` / `repair.py collect --model <name the server serves>`. Nothing assumes a specific Qwen checkpoint.

1. `pip install torch transformers accelerate`, then run the checks: `python3 test_prune.py` and `python3 test_repair.py`
2. Collect a folder of varied source code, not from this repo, for `--calib`.
3. `python3 prune.py search --run runs/a --calib ~/some-code --min-experts 48 --allow-lost 14`
4. Look at the first lines of output before leaving it to run. They show how many tasks the original passes. If that is low, fix it
   first (try `--thinking --max-new 16384`), because only tasks the original passes are protected.
5. Follow it with `python3 prune.py report --run runs/a`, then `export` the result and [repair](#repair) it.

**Why 48 experts:** stored at about 3 bits that is roughly 3.3 GB, which leaves a little of a 4 GB card for context. At 4.5 bits it would
take 16 experts. A close relative, Qwen3.6-35B-A3B, survived a cut to 64 experts with some loss ([PAPERS.md](PAPERS.md)). Nobody has tested 48, or 3 bits on
a model cut this far.

**Why allow 14 lost tasks:** the default of 2 is for finding what can go for free, and would probably stop far above 48. Fourteen is about a
fifth of the 69 tasks, on the bet that repair wins some back.

**If it stalls above 48:** keep the experts in system RAM and the rest on the GPU, which llama.cpp supports for mixture-of-experts models. The rest is
about 1.6 GB at 4.5 bits, so even 128 experts could run beside a 4 GB card with about 16 GB of RAM, more slowly. Check that your
runtime supports Qwen 4 first.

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
| invented_rules | 10 | made-up APIs, languages and games designed to reduce recall shortcuts |
| trace | 8 | working out what code prints |
| sql, bash, javascript, c | 7, 6, 6, 6 | the same skills in other languages |

`invented_rules` and `trace` lean most on reasoning. If they hold while bash, sql or c fall, the cut probably removed
language knowledge; if they fall first, it hit reasoning.

Tasks are also marked `classic` (38 well-known textbook problems a model may simply recall) or `novel` (62). The run summary shows
both. Treat these labels as heuristics. Once published, any fixed task could enter training data.

Not covered: multi-file projects, long inputs, or using tools over several turns.

## Use

**`run` executes model-written code. On Linux it is cut off from the network where the system allows that (`selfcheck` tells you), but it can still read and write your files, so use a container or VM.**

    python3 -m unittest -v test_evaluation
    python3 bench.py selfcheck
    python3 bench.py run --url http://localhost:8080/v1 --model original --split search --out base.json
    python3 bench.py run --url http://localhost:8080/v1 --model cut-001 --split search --out cut-001.json
    python3 bench.py compare base.json cut-001.json     # lists tasks lost; exit code 1 if any

Use the same split and generation settings on both sides. The comparison shows baseline passes retained and new gains separately, including classic and novel subsets. Exit status 0 means no losses, 1 means losses, and 2 means incompatible or unreadable results. Old result pairs without a suite fingerprint produce a warning. Rerun them to verify task contents and token budgets.

Any OpenAI-compatible server works, llama-server included. Set `BENCH_API_KEY` if it needs a key.
`--samples 3 --temperature 0.6` counts a task as passed only on a majority, which is steadier than one try.

## Trivia test

    python3 trivia.py selfcheck
    python3 trivia.py run --url http://localhost:8080/v1 --model original --out trivia-base.json
    python3 trivia.py run --url http://localhost:8080/v1 --model cut-001 --out trivia-cut.json
    python3 trivia.py compare trivia-base.json trivia-cut.json

| Score | Meaning | Goal |
|---|---|---|
| known (of 100) | matched a closed-book answer | low |
| made up | answer failed the matching rules | low |
| unsure | says it does not know | high |
| reading (of 20) | uses an invented fact given in the prompt | stay high |

Compare per-question transitions. A correct answer changing to an explicit abstention is different from changing to a wrong answer. The standalone comparison separates blank and token-limited outputs as `invalid` even when the legacy headline counts include them. It requires fresh reports from this version. Match rules are approximate. Review negations, lists and ambiguous answers manually.
Pruning can lower `known` but rarely teaches a model to say "I don't know"; if `made up` rises instead, that needs training.
Programming facts are left out, because coding needs them. `prune.py` reports these scores with every holdout check and never uses
them to choose a cut.

## Fresh reasoning controls

    python3 reasoning.py --url http://localhost:8080/v1 --model original --seed 701 --out reasoning-base.json
    python3 reasoning.py --url http://localhost:8080/v1 --model cut-001 --seed 701 --out reasoning-cut.json

The default 30 cases make 90 independent requests per model. Compare reports with the same suite fingerprint, temperature and token budget. Each depth has ten cases. Look for high `both_correct` and `all_three` alongside low `false_abstentions` and `invalid`. Keep this evaluation out of calibration and use a fresh, previously unused seed for the final audit.

## Pruning

The tiny CPU checks passed with PyTorch 2.9.1+cpu and Transformers 5.27.1. Full checkpoint loading also needs `accelerate` for automatic device placement. Budget enough GPU memory for the model and system RAM for an untouched copy of the experts. Partly offloaded models are refused.

    python3 test_prune.py
    python3 prune.py search --run runs/a --calib ~/some-code     # run again to resume
    python3 prune.py report --run runs/a                 # size, tasks lost and facts left after each cut
    python3 prune.py export --run runs/a --out pruned-model

1. The original model answers all 100 tasks, then the `search` tasks it passed again in another order. Only tasks passed both
   times can be lost, so chance failures are not blamed on a cut.
2. The first cut tried is the PLE table, a hashed lookup table of short token phrases kept apart from the layers that compute.
3. Then experts are ranked in each layer while replaying search prompts and successful answers, and the lowest go first: 12.5% per
   layer to begin with. The score is [REAP](https://arxiv.org/abs/2510.13999): routing weight times output size, averaged over the
   tokens that chose the expert. `--rank usage` ranks by total routing weight instead. The ranking is redone after every cut. `--calib` adds a
   folder of ordinary source code, so experts are judged on more than these tasks. Use varied code in the languages you care about (prose such as `.md` and `.txt` is skipped); raise
   `--calib-pieces` (default 64 files) if you can afford the time.
4. Each cut must pass a quick loss check and then the 69 `search` tasks. Tasks that broke before
   run first, and a cut is abandoned once it has lost too many. Failed cuts are undone exactly and the size is halved.
   The search stops when removing one more expert per layer fails.
5. The 31 `holdout` tasks are only reported, never used to choose a cut. If they fall while `search` holds, stop trusting the run.

The run records the model name, search settings and task fingerprints. Resume with the same options. Changed settings or a legacy state require a new run directory. Existing state files can still be exported. Pin the original checkpoint locally because a model name alone cannot detect changed weights. Holdout log entries record lost and gained IDs even if the total stays flat.

Experts are removed whole, and every layer keeps the same number, so the export is an ordinary smaller model.
`--allow-lost` (default 2) sets how many tasks may be lost in total; one or two can flip by chance.
`--thinking` lets the model reason first. It is slower and needs a larger `--max-new`, such as 16384.

| Experts per layer | Parameters, without the PLE table | At about 4.5 bits | At about 3 bits |
|---|---|---|---|
| 256 (original) | 35.1B | 19.8 GB | 13.2 GB |
| 128 | 19.0B | 10.7 GB | 7.1 GB |
| 64 | 10.9B | 6.2 GB | 4.1 GB |
| 48 | 8.9B | 5.0 GB | 3.3 GB |
| 32 | 6.9B | 3.9 GB | 2.6 GB |
| 16 | 4.9B | 2.8 GB | 1.8 GB |
| 8 (minimum) | 3.9B | 2.2 GB | 1.5 GB |

Sizes are calculated from the default Qwen 4 MoE text config in Transformers with 8 experts per token, not from a real checkpoint.
Real 3-bit files usually come out larger, because some layers are kept at higher precision. A 4 GB card also has to hold the context.

A few "super experts" with extreme outputs are found before the first cut and never removed. Losing three of them broke Qwen3-30B.

## Repair

    python3 repair.py collect --url http://localhost:8080/v1 --model original --prompts prompts.jsonl --out answers.jsonl
    python3 repair.py train --model pruned-model --data answers.jsonl --out repaired-model

`prompts.jsonl` has one `{"prompt": "..."}` per line. The paper this follows used about 2,000. Serve the *original* model for `collect`.
Use programming prompts that need no general knowledge, because facts in the answers get taught back. Prompts sharing 13 words in a row
with a benchmark or trivia question are dropped.

The remaining experts stay frozen. Judge the result with the holdout tasks, a fresh `reasoning.py` seed and trivia, never by its training
loss. To cut further, run `prune.py search --model repaired-model` with a new `--run` folder. It then protects what the *repaired* model
can do, so keep comparing with the original too.
