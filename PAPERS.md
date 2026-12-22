# Papers behind the plan

What each paper found, and what we did about it. I read the main results, not every appendix. REAP and REAM are covered in [JEPA.md](JEPA.md).

## The closest match: [Half the Experts, All the Code](https://arxiv.org/abs/2607.16721)

They pruned Qwen3.6-35B-A3B for coding. Like our model it has 256 experts per layer.

| Experts kept | Parameters | HumanEval+ | MBPP+ |
|---|---|---|---|
| 256 | 36.0B | 0.890 | 0.772 |
| 128 | 19.0B | 0.896 | 0.728 |
| 96 | 15.0B | 0.860 | 0.733 |
| 64 | 10.9B | 0.787 | 0.659 |
| 64, repaired | 10.9B | 0.841 | 0.685 |

- **REAP ranked best on Qwen.** At 64 experts, ranking by total use collapsed. On Gemma the order flipped, so check it on Qwen 4 too: `--rank usage`.
- **Repair is cheap.** Under three hours on one machine, with the experts frozen. → `repair.py`
- **Loss misleads.** The 64-expert model had lower code loss than the 96-expert one but solved fewer problems. → Tasks decide here, and
  loss only rules out bad cuts.
- **Go down to about 3 bits before pruning.** At 17 GB the full model at 3 bits matched or beat the pruned ones. Pruning won only below that. → The 48-expert, 3-bit target.
- **A caution:** the full model at 2 bits (13 GB) still beat every 64-expert version. Pruning this deep costs real skill, and is only worth it because 4 GB leaves no choice.

## Never remove these: [Super Experts](https://arxiv.org/abs/2507.23279)

A handful of experts produce extreme output spikes that the rest of the model depends on. Removing three from Qwen3-30B-A3B made it
repeat itself. → `prune.py` finds and protects them.

## Closest to "no facts, just reasoning": [From Memorization to Reasoning](https://arxiv.org/abs/2510.24256)

It removes the parts of the weights that matter to few examples and keeps those shared by many. No list of facts is needed.

| Skill | Left after the edit |
|---|---|
| Logic | 95–106% |
| Answering from supplied text | 93–99% |
| Recalling facts | 74–86% |
| Math | 66–74% |
| Reciting memorized text | 3–16% |

This is the pattern we want, except for math. In one example the model reasoned correctly and then got the sum wrong. For a coding model
that may be tolerable, since code can do the arithmetic. It was tested on a dense 7B model, and the authors do not claim the memories are gone for good.

**Planned test, not built:**

1. Start from the pruned and repaired model, so the two effects can be told apart.
2. Edit the shared layers in a few late blocks. The paper edited layers 23–25 of a 7B model, and the right ones here are unknown.
   Routed experts come later, since each sees too few tokens to measure well.
3. Sweep the strength. Record coding, `reasoning.py`, trivia and the reading controls each time.
4. Keep it only if trivia falls clearly while coding, reasoning and reading stay within run-to-run variation.
5. Do no repair training afterwards without rechecking trivia, because removed memories can come back.

## Also useful

| Paper | Finding | For us |
|---|---|---|
| [Translation specialists](https://arxiv.org/abs/2605.28042) | Removed 75% of experts and recovered with short training. Uneven numbers per layer helped on one model. | Later option. An ordinary Qwen 4 file needs the same number in every layer. |
| [SlimQwen](https://arxiv.org/abs/2605.08738) | Several rounds of pruning and training beat one big cut. | Alternate `prune.py` and `repair.py`. |
| [Biomedical pruning](https://arxiv.org/abs/2607.01444) | At 75% removed, usual scores held while answers got much shorter. | Read some outputs. Do not trust scores alone. |
| [TENP](https://arxiv.org/abs/2606.09885) | Shrinks weak experts instead of deleting them. | Fallback if deletion stalls. Needs custom model code. |
| [MoE to dense](https://arxiv.org/abs/2605.28207) | Turned Qwen3-30B-A3B into a 3.3B ordinary model. | Fits 4 GB easily, but took about 4 billion training tokens. |
