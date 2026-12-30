# Start locally, rent later

The starting model is **Swift Heretic** (`ukisai/Swift-Qwen4-35B-A3B`, uncensored), already quantized on rhY's machine. Most of the pipeline can be tested on an ordinary machine for free. Only the full `prune.py` search and repair need full-precision weights and a big GPU.

| Step | Local? |
|---|---|
| Built-in checks | Yes, on CPU |
| Coding, trivia and reasoning tests on any model served by Ollama or llama.cpp | Yes |
| Scoring Swift Heretic's quantized GGUF (15 GB, IQ3_XXS) | Yes, it fits a 16 GB card with room for context |
| Collecting the original's answers for repair | Yes, if the line above works |
| Pruning or repairing the real model | No. `prune.py` needs full-precision weights and about 111 GB of GPU memory to start. |

You need Linux, or WSL on Windows, with Python 3.10+, Node and gcc. The tests run code written by the model, so use a container or VM.

## On your machine

**1. Basic checks**

    python3 bench.py selfcheck && python3 trivia.py selfcheck && python3 -m unittest test_evaluation

**2. Pruning and repair code, on a tiny random model (a minute or two)**

    pip install torch transformers accelerate
    python3 test_prune.py && python3 test_repair.py

**3. Score a small model you already have.** This tests the whole path. The address is Ollama's; llama-server normally uses port 8080.

    mkdir -p runs
    python3 bench.py run --url http://localhost:11434/v1 --model YOUR_MODEL --split search --out runs/small.json
    python3 trivia.py run --url http://localhost:11434/v1 --model YOUR_MODEL --out runs/small-trivia.json
    python3 reasoning.py --url http://localhost:11434/v1 --model YOUR_MODEL --seed 701 --out runs/small-reasoning.json

**4. The local track: score Swift Heretic's quantized GGUF, then cut the phrase table.** On rhY's machine the file is `/media/rhy/data/Models/Swift-Qwen4-Heretic/swift-heretic-trunk40.gguf` (15 GB, IQ3_XXS); the phrase table is the separate `/media/rhy/data/Models/Qwen4-35B-A3B/Qwen4-35B-A3B-engram-Q8_0.gguf_file`. Serve it with llama.cpp or the Strata engine (`/media/rhy/data/strata-qwen4/wt-main`, config `terminal/strata-swift-heretic.json`), then:

    python3 bench.py run --url http://localhost:8080/v1 --model swift-heretic --split search --out runs/heretic.json
    python3 trivia.py run --url http://localhost:8080/v1 --model swift-heretic --out runs/heretic-trivia.json
    # serve the same file with --no-ple, then score again and compare
    python3 bench.py compare runs/heretic.json runs/heretic-nople.json

This gives the PLE cut for free and shows what the quantized model already passes. Whole-expert ranking evidence comes from the engine's `--dump-routing` / `--expert-profile`. What the local track cannot show: the `prune.py` search itself and repair, which need full-precision weights in memory.

If many answers hit the token limit, raise `--max-tokens`. If Swift Heretic passes few tasks, solve that before renting.

**5. Gather what the paid run needs**

- A folder of varied source code for `--calib`, in the languages you care about, not from this repo.
- About 2,000 programming prompts that need no general knowledge, one `{"prompt": "..."}` per line, for `repair.py`.

**Which local result would justify paying:** if `--no-ple` holds coding within noise and the quantized model passes a reasonable share of the 69 search tasks, rent. If `--no-ple` collapses coding, the phrase table carries more than expected; change the plan first.

## Then rent

One H200 (141 GB) is enough. More GPUs would not help, because the search runs one cut at a time. Choose at least 100 GB of system RAM
and 250 GB of disk. Full-precision weights are public and free to download (checked 2026-12-30): `ukisai/Swift-Qwen4-35B-A3B` and
`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic`, both safetensors, about 106 GiB, apache-2.0, not gated.

| One H200, checked December 2026 | Per hour | 24 hours |
|---|---|---|
| RunPod Community Cloud | $3.59 | $86 |
| Vast.ai, typical in November | $3.85 | $92 |
| RunPod Secure Cloud (sources disagree) | $4.59–5.29 | $110–127 |

1. **Rent for 2–3 hours first, about $15.** Follow "Starting with Swift Heretic" in the [README](README.md), and write down two numbers: how many of the
   69 search tasks the original passes, and how long one cut takes.
2. **Decide from those.** The guess is 15–20 trial cuts of under one to over two hours each, so 15–50 hours. Nothing has been timed.
3. **Keep the storage** if you stop. The same command resumes the search.

A rough guess for the whole project is $300–500 over several runs, with no guarantee of a 4 GB model that codes as well as the original.
