# LoRA dynamics, a first look (2026-12-17)

Held to three adapter starts, against lines written before the runs: [lora-dynamics-2026-12-18](../lora-dynamics-2026-12-18/README.md)
(all three leads hold; the layers are start-invariant, the head is not).

What `model_update --keep-checkpoints` and `tool/lora_dynamics.py` show on one
model, and what a comparison of two runs has to hold fixed. SmolLM-135M,
rank 8, alpha 16, every one of its 211 linear weights adapted (the LM head is
one), AdamW at a constant 1e-4, 4 x 128 tokens a step, 120 steps on Metal, a
checkpoint kept every 10. The records, the context and the teacher are those
of [ctx-function-2026-12-17](../ctx-function-2026-12-17/README.md).

**One run an arm.** The arms share one start (`--lora-seed 42`) and one record
order (`--seed 7`) and differ in the objective or the teacher's temperature
alone. (The cross-entropy arms were run twice: `--segment-mask auto` had
masked them, and no `ctx-kl` plan is ever masked. These are the unmasked ones;
the masked ones read the same to the third digit.) Two arms were run again in
another order (seed 8) and one from another start (seed 43): those pairs are
the yardstick for "the same run", not an interval.

## The arms at step 120

Norms from the checkpoints (`table.txt`). "Own objective" is the share of its
held-out loss the arm's run removed, by the runner. The other three columns
score every arm alike, in PyTorch, on the 106 held-out records (`eval.json`):
the divergence from the teacher-with-context at T = 1, which is the T = 1
arm's own objective and so favours it; the next-token loss; and how often the
student's likeliest token is the teacher's, which favours no temperature.

| arm | \|D\| | head's share of \|D\|² | layers' \|D\| | own objective | divergence | next-token loss | agreement |
|---|---|---|---|---|---|---|---|
| the base model | 0 | | 0 | | 0.445 | 4.669 | 0.614 |
| ctx-kl, T = 0.1 | 6.7 | 0.6 % | 6.7 | 71 % | 0.345 | 4.692 | 0.694 |
| ctx-kl, T = 0.5 | 7.9 | 18 % | 7.1 | 67 % | 0.229 | 4.567 | 0.711 |
| ctx-kl, T = 1 | 11.4 | 60 % | 7.2 | 62 % | 0.168 | 4.537 | 0.716 |
| ctx-kl, T = 2 | 8.8 | 59 % | 5.7 | 54 % | 0.198 | 4.556 | 0.686 |
| cross-entropy | 16.4 | 83 % | 6.7 | 10 % | 0.400 | 4.216 | 0.570 |
| ctx-kl, T = 1, order 8 | 11.5 | 58 % | 7.5 | 63 % | 0.166 | 4.539 | 0.714 |
| ctx-kl, T = 1, start 43 | 10.7 | 54 % | 7.2 | 62 % | 0.167 | 4.536 | 0.714 |
| cross-entropy, order 8 | 16.7 | 83 % | 6.9 | 10 % | 0.398 | 4.214 | 0.579 |

In every arm A moved 12 to 16 % of its length from its random start (the median
adapter), and the median effective rank is 2.3 to 3.0 of 8.

## Pairs of arms: the cosine of their updates

The layers at steps 10, 60 and 120; the head at step 120, over all its columns,
over those of the 18,502 tokens the records of either order or their
teacher named, and over the rest. The output overlap is the median adapter's, chance 0.014.

| pair | layers | head: all, named, never named | output overlap |
|---|---|---|---|
| T = 1, two orders | 0.60, 0.88, 0.92 | 0.96, 0.92, 0.98 | 0.63 |
| cross-entropy, two orders | 0.33, 0.82, 0.89 | 0.98, 0.94, 0.99 | 0.59 |
| T = 1, two starts | 0.01, 0.06, 0.13 | 0.21, 0.20, 0.21 | 0.34 |
| T = 1 and T = 0.5 | 0.92, 0.93, 0.92 | 0.67, 0.83, 0.64 | 0.81 |
| T = 1 and T = 2 | 0.75, 0.82, 0.82 | 0.91, 0.86, 0.92 | 0.55 |
| T = 1 and T = 0.1 | 0.82, 0.86, 0.83 | 0.08, 0.17, 0.02 | 0.61 |
| T = 1 and cross-entropy | 0.35, 0.41, 0.41 | 0.80, 0.74, 0.83 | 0.16 |

## Where the head's update is, and what it does

`head.txt`: the head's columns split by whether the arm's own 480 training
records ever named the token (as a label, or among the teacher's 32).

| arm | tokens named | head's \|D\|² in tokens never named | their median \|B\| entry, as a share of lr x steps |
|---|---|---|---|
| cross-entropy | 4,985 | 97.9 % | 0.90 |
| ctx-kl, T = 2 | 17,059 | 79.3 % | 0.42 |
| ctx-kl, T = 1 | 17,059 | 80.8 % | 0.56 |
| ctx-kl, T = 0.5 | 17,059 | 48.8 % | 0.07 |
| ctx-kl, T = 0.1 | 17,059 | 0.3 % | 0.00 |

`ablate.json`: the trained students with part of the head's update undone, and
two arms trained with the head left out (`--targets .w`, 210 adapters).

| | cross-entropy arm, next-token loss | ctx-kl arm (T = 1), divergence |
|---|---|---|
| the base model | 4.669 | 0.445 |
| as trained | 4.216 | 0.1684 |
| the never-named tokens' columns undone | 4.277 | 0.1692 |
| the whole head undone | 4.323 | 0.1808 |
| trained without the head | 4.306 | 0.1749 |

The layers of the cross-entropy arm and of its twin without the head end with a
cosine of 0.992.
