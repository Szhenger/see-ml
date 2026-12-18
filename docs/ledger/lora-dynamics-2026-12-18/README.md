# LoRA dynamics under three adapter starts (2026-12-18)

The leads of [lora-dynamics-2026-12-17](../lora-dynamics-2026-12-17/README.md)
about where an update goes, each from one run an arm, held to lines written
before this sweep ran and committed with its results ([protocol.md](protocol.md)).
What the updates do — the ablation ("13 % of the gain") and the PyTorch
yardstick (divergence, next-token loss, agreement) — was not run again: its
scripts are not yet in the tree. Same model, objectives, teachers and schedule:
SmolLM-135M, rank 8, alpha 16, every linear weight adapted, AdamW at a
constant 1e-4, 4 x 128 tokens a step, 120 steps on Metal, checkpoints kept
every 10. Starts: `--lora-seed` 42 (the 12-17 arms), 43 and 44; record order
`--seed 7`, and 8 for the T = 1 control of each start: 18 arms, six a start,
11 of them run today. Two cross-entropy arms first run with the default
`--segment-mask auto` (masked, unlike the 12-17 reference) were set aside
and run again with `off`. Battery, Low Power Mode on; nothing here is a
timing but the last section's ratio.

**Reproduction first.** The 12-17 T = 1 arm, run again with today's compiler
and runner, gave the same plan, the same twelve kept checkpoints and the same
loss log, byte for byte, and today's compiler gives the 12-17 cross-entropy
plan byte for byte, so the 12-17 arms stand as start 42.

**How to read an interval.** Two runs from different starts are nearly
orthogonal whatever they learned, so every cosine between arms is taken
within one start, and the interval is the mean [min, max] of the three
within-start values (n = 3): "it holds in each of three starts", not a
p-value. (Across starts, L1's three values are the three pairs of three
starts, not independent.) A head column is named by the arm's own trained
records — their labels, and its teacher's top-k there — and for a pair by
either arm's; the 12-17 table took both orders' records under the T = 1
teacher, so start 42 reads 0.185 here where it read 0.17. `analyze.py`
computes every number from the kept checkpoints with
`tool/lora_arms.py`; `analysis.txt` and `results.json` are its output;
`sweep.sh` runs every arm.

## The leads

| lead | line (protocol.md) | measured, n = 3 | verdict |
|---|---|---|---|
| L1: another start gives an almost orthogonal update, another order does not | layers' cosine across starts ≤ 0.5; across orders ≥ 0.8 | across starts 0.125 [0.124, 0.126]; across orders 0.918 [0.916, 0.920] | holds |
| L2: a colder teacher moves the LM head, not the layers | named head columns' cosine below the layers', mean gap ≥ 0.3 | T = 1 against 0.1: layers 0.822 [0.817, 0.826], named head columns 0.189 [0.185, 0.194], gap 0.634 [0.623, 0.641] | holds |
| L3: under the cross-entropy most of the update is in head columns no record named | never-named share of \|D\|² ≥ 1/2 | 0.785 [0.747, 0.815] | holds |

## The arms, over the three starts

| objective | own held-out loss closed | A drift | effective rank | \|D\| | head's share of \|D\|² |
|---|---|---|---|---|---|
| cross-entropy | 9.6 % [9.6, 9.7] | 15.9 % [15.8, 15.9] | 2.61 [2.57, 2.67] | 15.3 [13.9, 16.4] | 80 % [77, 83] |
| ctx-kl, T = 0.1 | 71.6 % [71.4, 71.7] | 13.7 % [13.5, 13.8] | 2.29 [2.27, 2.30] | 6.67 [6.63, 6.71] | 0.6 % [0.5, 0.6] |
| ctx-kl, T = 0.5 | 67.4 % [67.3, 67.5] | 14.0 % [13.8, 14.2] | 2.32 [2.29, 2.34] | 7.79 [7.70, 7.88] | 17 % [15, 18] |
| ctx-kl, T = 1 | 62.3 % [62.2, 62.4] | 14.1 % [14.1, 14.1] | 2.48 [2.44, 2.52] | 10.6 [9.6, 11.4] | 53 % [44, 60] |
| ctx-kl, T = 2 | 54.0 % [53.9, 54.2] | 11.5 % [11.5, 11.6] | 2.97 [2.93, 3.00] | 8.16 [7.45, 8.81] | 52 % [43, 59] |

Start 42's values are the 12-17 single runs; the two new starts agree with
them to within 0.3 points of the loss closed, 0.4 of A's drift and 0.1 of
the effective rank.

## What the starts add: the layers are start-invariant, the head is not

Every cosine between objectives over the layers repeats across the three
starts to within 0.015, at steps 10, 60 and 120. The head's do not: its share of |D|² at T = 1
runs from 44 to 60 %, and against T = 1 the head's cosine with T = 2 is 0.91,
0.90 and 0.75, with the cross-entropy 0.80, 0.82 and 0.56 (start 44 lowest in
both). So a comparison of objectives can rest on one start for the layers;
for the head it needs several. It is the start, not one arm: start 44's head
takes the least share in every objective (T = 1: 44 % against 54 and 60;
cross-entropy 77 against 81 and 83), and its two orders agree (0.947). No
line was set for this before the runs: it is a lead for the next sweep, not
a result.

## A learning rate per factor needs no new flag

Under AdamW, `--lora-alpha` sets B's effective learning rate against A's.
With B starting at zero, scale λs with B' = B/λ is the same model as scale s
with B; A's gradient is the same and B's λ times larger, which AdamW's
normalization removes, so B moves λ times as far a step: the LoRA+ ratio λ.
On a small LoRA layer in PyTorch (`alpha_equivalence.py`, float64, 200 steps)
the two runs' updates D differ by at most 6.7e-6 (λ = 4) and 1.1e-4 (λ = 16)
relative, where either differs from the plain run by 75 and 94 %; with weight
decay 0.01, 2.9e-4 and 2.2e-3. Not with a gradient clip (14 to 25 %: the clip
sees B's scaled gradient) or an epsilon near the gradients' size (4 to 5 % at
1e-4). SeeML's defaults (no clip, epsilon 1e-8) are in the first case. It was
checked on that PyTorch toy, not in a SeeML run. One caveat lands where the
12-17 finding lives: B's step sees epsilon / λ, so a column whose gradient is
near epsilon — the head's never-named columns — moves where a true rate ratio
would leave it; arms over λ should use `--targets .w`.

## What the kept checkpoints cost

The T = 1 arm with and without `--keep-checkpoints`, ABBA, nothing else
running: 46.07 s against 45.96 s wall (+0.25 %), the training part +0.45 %,
inside the two runs without it (1.1 % apart). A kept file is twice the
36.3 MB persistent segment (the run tracks its best state), written durably
beside each periodic checkpoint: 24 checkpoints of 60.6 MiB a run. Not worth
a cheaper scheme, and no runtime code changed in this sweep. The run's 46 s:
training steps 60 %, five evaluations of the 106 held-out records 33 %,
checkpoints under 3 %. The sweep's slowest step is now its analysis: 6 min
14 s for 18 arms (`analyze.py`, every kept file read and hashed per pair),
against 46 s a run.
