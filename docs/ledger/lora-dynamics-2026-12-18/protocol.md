# Protocol: the 2026-12-17 leads under three adapter seeds

Written 2026-12-18, before any run of this sweep. The leads are those of
[lora-dynamics-2026-12-17](../lora-dynamics-2026-12-17/README.md), where every
arm was one run.

## Setup

As on 2026-12-17: SmolLM-135M, rank 8, alpha 16, every linear weight adapted,
AdamW at a constant 1e-4, 4 x 128 tokens a step, 120 steps on Metal,
`--val-frac 0.1`, `--eval-every 30`, a checkpoint kept every 10 steps. The
objectives: cross-entropy, and ctx-kl against the teachers at T = 0.1, 0.5, 1
and 2 (the same corpora, by hash). Adapter starts: `--lora-seed` 42 (the
12-17 arms), 43 and 44; record order `--seed 7`, and 8 for the T = 1 control
of each start.

**Reproduction first.** The 12-17 arm T = 1 (seed 42, order 7) is run again
with today's binary. Its kept files must equal the 12-17 ones byte for byte;
only then are the 12-17 arms reused as seed 42 (and its `t1_init43` as seed
43, T = 1). Otherwise every arm is run again.

**Statistics.** Updates from different starts are nearly orthogonal, so every
cosine between two arms is taken within one start, and the three starts give
n = 3 values: their mean and range are reported, never a pooled cosine.
Scalars (norms, shares, the loss closed) likewise. n = 3 is stated beside
every interval; it supports "holds in each of three starts", not a p-value.

## The leads, and what refutes each

- **L1. Another start gives an almost orthogonal update; another record
  order does not.** Refuted if, at step 120, the layers' cosine between two
  starts (T = 1) exceeds 0.5 for any pair of starts, or the layers' cosine
  between the two orders of one start falls below 0.8 for any start.
- **L2. A colder teacher moves the LM head, not the layers.** Refuted if, in
  any start, the cosine of T = 1 and T = 0.1 over the head's named columns is
  not below their layers' cosine, or the mean gap (layers minus named head
  columns) is below 0.3.
- **L3. Under the cross-entropy most of the update is in head columns of
  tokens the data never named.** Refuted if the never-named columns' share of
  the cross-entropy arm's |D|² is below one half in any start.

Also reported, with no line: the share of its own objective each arm closed
(12-17: 71, 67, 62, 54 % at T = 0.1, 0.5, 1, 2), how far A moved from its start
(12 to 16 %), and the median effective rank (2.3 to 3.0).

Power: battery, Low Power Mode on. Nothing here is a timing; every number is a
function of the runs' bits.
