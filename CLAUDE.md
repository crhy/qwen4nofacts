# Working on this repo

**Goal:** shrink Swift Heretic — rhY's starting model, an uncensored fine-tune of Qwen4-35B-A3B — into a coding and reasoning model that fits 4 GB of VRAM and remembers as few facts as possible. Prune
experts, check against 100 programming tasks, then repair.

**Status:** tools only. Everything has been tested on a tiny random model or a fake server. The real model has never been loaded, scored or pruned. On rhY's machine only the quantized GGUF (15 GB, IQ3_XXS) and the separate phrase-table file exist; full-precision weights are not on disk.

**Two tracks:** local and free — score the quantized GGUF and its `--no-ple` variant on this PC (LOCAL.md); paid — `prune.py` on the published full-precision safetensors (`ukisai/Swift-Qwen4-35B-A3B`, apache-2.0, not gated), then repair, on one rented H200.

**Next step:** follow [LOCAL.md](LOCAL.md) on the owner's machine, then rent one H200. Start by checking that the Strata engine serves the quantized GGUF and that `--no-ple` works.

## Read when needed

- [README.md](README.md): how everything works, sizes, commands
- [CHANGES.md](CHANGES.md): each fix and why, plus what is still open
- [PAPERS.md](PAPERS.md), [JEPA.md](JEPA.md): evidence behind the plan, and the fact-removal test that is planned but not built
- [EXPERIMENTS.md](EXPERIMENTS.md): how to run a fair comparison

## Checks to run after any change

    python3 bench.py selfcheck
    python3 trivia.py selfcheck
    python3 -m unittest test_evaluation
    python3 test_prune.py      # needs torch and transformers, about a minute
    python3 test_repair.py

## Rules

- Never use the 31 holdout tasks, trivia or `reasoning.py` to choose a cut, and never train on any of the test questions.
- Judge by tasks solved, not by loss.
- `bench.py run` and `prune.py search` execute model-written code. Use a container or VM.
- Changing a task changes the suite fingerprint, so older results can no longer be compared.
- Keep results in `runs/`, which git ignores. Do not commit model weights.
- Do not claim facts were removed because trivia fell. Say recall fell on these questions.
- Be frugal: prefer local or free models for bulk work, and ask before spending money on GPUs.

## Possible next improvements

- Faster answer generation in `prune.py`, probably the slowest part of a paid run.
- Alternating rounds of `prune.py` and `repair.py`.
- The fact-removal edit in PAPERS.md.
