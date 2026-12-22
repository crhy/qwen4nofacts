# Can JEPA help?

**Short answer: not for deciding what to delete. Possibly for repairing the model afterwards. It will not remove facts.**
The papers on expert pruning helped more, and changed `prune.py`.

JEPA trains a model to predict the *internal representation* of one view of something from another view, instead of the exact
words. For code, the two views can be a task description and its solution.

I read the method, results and limitations of the papers below, not every appendix. Lines marked **Idea** are mine and untested.

## The JEPA papers

| Paper | What it found | What limits it for us |
|---|---|---|
| [LLM-JEPA](https://arxiv.org/abs/2509.14252) | Normal training plus "predict the code's representation from the text's". Writing regexes, Llama 1B: 51.95% → 71.10%. Less overfitting. | Gains shrink on harder work: math on Qwen3-1.7B went 44.32% → 45.00%. Costs about twice the compute. No pruned or mixture-of-experts model. |
| [ER-JEPA](https://arxiv.org/abs/2609.36952) | Also replays earlier examples. Regexes at equal compute: 68.75% → 83.65%. | Tested on Llama 1B only. Matching representations almost perfectly still left wrong answers. |
| [StepJEPA](https://arxiv.org/abs/2611.40377) | Predicts one hidden state per reasoning step. At 1B, 25 points better than written-out reasoning on arithmetic longer than it trained on. | On ordinary math (GSM8K, 1B) written-out reasoning still won, 62.0% to 46.7%. Needs its own way of running the model. |
| [JEPA-Reasoner](https://arxiv.org/abs/2512.19171) | One model reasons in hidden states, a second writes the text. 51.9% on GSM8K at 0.9B, against 20.8% for its own baseline. | A new architecture trained from scratch, so it cannot reuse Qwen's weights. |

**JEPA does not make a model forget.** LLM-JEPA slightly *raised* a closed-book fact test (NQ-Open, 20.12% → 21.59%). Any facts in the
repair data will be learned, so that data must contain none.

## The pruning papers

[REAP](https://arxiv.org/abs/2510.13999) removes experts and [REAM](https://arxiv.org/abs/2604.04356) merges them. REAM's Qwen3-30B results with half the experts left, using REAP's ranking:

| Text used to rank experts | HumanEval (code) | LiveCodeBench (code) | Multiple choice |
|---|---|---|---|
| Original model | 93.3 | 48.6 | 69.7 |
| Half math, half code | 76.8 | 31.6 | 50.8 |
| Equal parts web text, math, code | 15.8 | 1.7 | 56.0 |
| Half web text, half math | 5.0 | 0.0 | 59.5 |

This is the best sign yet for this project: the ranking text decides which skills survive. Ranking on math and code kept far more
coding and lost more on multiple choice, some of which tests general knowledge. The authors think general-text experts hold the
knowledge those tests need. It is not proof: those tests also measure other things, and some coding was lost too.

What we took from it: REAP ranking is the default, and `--calib` skips prose. **Idea:** add worked math to the calibration folder.
Merging instead of deleting is worth trying if deletion stalls. REAM beat REAP slightly at 25% removed (69.8 to 68.6 overall),
but merging may also carry facts over from the deleted experts.

## Proposed experiment: repair after pruning

Run this only once pruning has produced a model that lost some coding. Same data, same compute, three seeds each:

| Arm | Training |
|---|---|
| A | None |
| B | Ordinary next-word training on task → code |
| C | B plus the LLM-JEPA loss (description predicts code) |
| D | B plus **Idea**: the pruned model predicts the original model's hidden states, which have the same width |

- **Data:** programming tasks and solutions with no general knowledge, never the 100 benchmark tasks or anything like them.
- **Watch D closely.** The original model is the teacher and knows the facts, so D could bring some back.
- **Judge** by the holdout tasks, fresh `reasoning.py` seeds and trivia. Never by the JEPA loss: ER-JEPA shows it can look perfect
  while answers are wrong.
- **Keep C or D only if** it beats B on coding or reasoning by more than the spread between seeds, and trivia does not rise.

Expect little. The large gains above are on narrow tasks, and nobody has shown JEPA repairing a pruned model. B may be enough.

StepJEPA is a later option, if the small model codes well but fails at long chains of reasoning.
