# What was fixed, and why

Nothing here has been tried on the real Qwen 4 yet. "Checked" means on a tiny random Qwen 4 model on CPU, or with a fake server.

## Choosing what to cut

| Change | Why |
|---|---|
| Rank experts by REAP score (weight × output size, averaged over the tokens that chose them), not total use | Total use throws away experts that are rarely called but matter when they are. On Qwen3-30B with half the experts gone, the REAP paper reports a code average of 0.541 for REAP and 0.452 for ranking by use (original 0.558). `--rank usage` keeps the old way for comparison. Checked against running each expert alone. |
| `--calib` adds ordinary source code to the ranking | Ranking only on the benchmark's own answers would keep the experts that suit these 69 tasks. |
| `--calib` skips prose files | In the REAM paper, general web text in the mix wrecked coding (numbers in [JEPA.md](JEPA.md)). A README is general text. |
| Rank from the router's real output | Recomputing the routing could differ from what the model does. |
| Try removing the phrase table first | It is a lookup table, so it is the cheapest guess at where rote phrases sit. |

## Judging a cut

| Change | Why |
|---|---|
| The original must pass a task twice, in different order, before the task counts | Batch order can flip an answer. Without this, chance failures are blamed on a cut. |
| Stop a trial once too many tasks are lost, running fragile tasks first | A hopeless cut used to run all 69 tasks before being undone. |
| Holdout reports list tasks lost and gained | An unchanged total can hide one task lost and another gained. |
| A hedged but correct trivia answer counts as known | "I'm not sure, but Paris" shows the fact is still there. |
| Changed-rule and missing-evidence tests (`reasoning.py`) | They tell reasoning apart from repeating a familiar answer or always refusing. |
| Comparisons refuse mismatched tasks or settings | Otherwise a difference could come from the settings. |
| Three unclear prompts reworded, two sizes raised, one task renamed | The prompts allowed a correct answer to fail; the sizes let slow solutions pass; the name gave the wrong idea. |
| Tasks marked `classic` or `novel` | Textbook problems can be recalled, not solved. |

## Running for days without surprises

| Change | Why |
|---|---|
| Loss is computed only on answer tokens, 256 at a time | The vocabulary is about 248,000 entries, so whole sequences could exhaust GPU memory. |
| Resuming does not reload a phrase table that was already removed | It is very large, and would take the memory the cut had saved. |
| Resuming with other settings is refused, and interrupted holdout checks are redone | Results from two setups would be mixed, or a check silently skipped. |
| Server errors are retried twice | One hiccup used to end a run. |
| Model-written code runs without network, in its own process group, where Linux allows | It is untrusted. It can still read and write your files, so use a container or VM. |
| `prune.py report` | Shows size, tasks lost and trivia for every cut. |
| Checks run on every push | Breakage shows up at once. |

## Still open

- 4 GB needs about 16 of 256 experts per layer. The REAP and REAM papers stop at removing 50%. We need about 94%, which neither supports.
- REAP used about 2 million calibration tokens for models this size. The default here is up to 64 files of 1,024 tokens plus the
  task answers, so scores for rarely chosen experts are noisy. Raise `--calib-pieces` for a real run.
- A lower trivia score shows less recall on these questions. It does not prove the facts are gone.
