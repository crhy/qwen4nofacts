# Can we shrink Qwen while keeping reasoning and reducing factual recall?

This is an experiment plan. No full checkpoint result is claimed. The starting model is Swift Heretic (`ukisai/Swift-Qwen4-35B-A3B`, uncensored); the local track scores its quantized GGUF and its `--no-ple` variant for free on rhY's PC, and the paid track runs the full `prune.py` search and repair on the published full-precision weights. The local `--no-ple` result decides whether the paid run is justified. The existing search optimizes for retaining coding ability while cutting weights. It never optimizes trivia, so a smaller model with unchanged recall is a possible outcome.

## Separate the hypotheses

| Question | Measure | What would undermine the claim? |
| --- | --- | --- |
| Is the result actually smaller? | Parameter count, serialized bytes, peak RAM and VRAM, tokens/s at fixed context and batch | Smaller files with no useful change in runtime memory or speed |
| Can it still code? | Original passes retained on the 31 holdout tasks, lost and gained IDs, novel and classic breakdown | Easy gains offset losses on previously solved novel tasks |
| Can it use new evidence? | Reading controls and paired reasoning at one, three and five hops | Reading holds while multi-step answers deteriorate |
| Does closed-book recall fall? | Originally correct facts changing to unsure, wrong or invalid | A larger wrong-answer count, truncation or indiscriminate refusal |
| Does it know when evidence is missing? | Missing-rule accuracy and false abstentions on complete cases | Saying UNKNOWN to everything |

## Run a controlled experiment

1. Freeze the source revision, checkpoint revision, tokenizer, chat template, generation settings, software versions and hardware. Save separate JSON files under `runs/`. Run model-written programs only in a disposable isolated environment without secrets or unrelated mounts. The coding harness is not a sandbox.
2. Measure the original twice to estimate run-to-run variation. Pick tolerances for lost tasks, latency and memory before examining candidates. Use identical generation budgets and seeds. Log token limits and inspect examples at each outcome transition.
3. Use only the 69 search tasks for calibration and selection. The loss check compares each trial against the current accepted model. Also plot cumulative drift from the original. The task-loss budget is relative to original passes. Gains cannot buy back losses.
4. Run the standalone tests in the [README](README.md) on the original and a frozen candidate, including `bench.py run --split holdout`. Serve the exported checkpoint with the same runtime. Confirm the export reproduces in-memory results before quantizing. Repeat after quantization so its effects are visible.
5. Treat repeated milestone reports as monitoring. If those reports change a decision, that holdout has become development data. Reserve unseen prompts and fresh seeds for a final audit. Publish failed trials, denominators, settings and paired changes. Avoid conclusions from one or two flips.

## How the generated control works

`reasoning.py` builds two independent paths through invented labels, adds unrelated rules and shuffles the lines. Each case sends three separate prompts with the same starting label and depth.

- **Original** follows the listed steps to the first endpoint.
- **Changed** substitutes one edge. The other endpoint is now correct. A model that repeats its original answer fails the pair.
- **Missing** replaces one required edge with an unrelated rule. The expected answer is UNKNOWN. The missing edge can be deep in the chain.

Only a single label or UNKNOWN is accepted, ignoring case, surrounding whitespace and a completed thinking prefix. Extra prose, blank outputs and token-limited completions are invalid. This measures instruction following together with reasoning. Inspect raw outputs before attributing a change to reasoning alone.

For each depth, divide `both_correct`, `missing_correct` and `all_three` by `cases`. Divide `false_abstentions` by twice the case count and `invalid` by three times the case count. A model that always abstains passes the missing cases but scores zero complete pairs. Compare seeds separately. The three prompts within a case are dependent, so resample whole cases for uncertainty estimates.

## Next experiments, in priority order

1. **Isolate each cut.** Compare untouched, phrase table only removed, experts only removed, and both removed. Match retained expert counts. Compare usage ranking with several seeded random selections at the same size. These are proposed experimental arms. The current search tries the phrase table first and does not produce all arms automatically.
2. **Distinguish refusal from lost access to facts.** Ask the same facts by free response, paraphrase and randomized multiple choice with plausible distractors. Include an unknown option. Report chance levels and answer-position bias. Good recognition after a free-response decline suggests recall is still accessible.
3. **Test supplied facts against prior knowledge.** Use a fictional passage that deliberately changes a familiar association. Ask separately what the passage says and what the model knows without the passage. Score obedience to context, contradiction handling and abstention on omitted details.
4. **Test transfer beyond a single graph format.** Generate equivalent tables, fictional APIs with changed rules, multi-file repairs and longer contexts with distractors. Keep hidden tests independent from prompt generation. Track performance by chain depth and context length.
5. **Audit expert specialization.** Compare prompt-only, answer-only and combined routing on successful search tasks. Measure rare-category losses and rerun on fresh seeds. A low average routing weight alone does not establish that an expert stores facts.

## Report each candidate

Record original and candidate identifiers, suite fingerprints, expert counts, phrase-table state, model bytes, context, peak memory and throughput. Include per-task coding losses and gains, trivia transition counts, reading accuracy, reasoning counts by depth, invalid outputs and repeat variability. A result can support reduced observed recall on these probes. It cannot prove erasure of factual knowledge.
