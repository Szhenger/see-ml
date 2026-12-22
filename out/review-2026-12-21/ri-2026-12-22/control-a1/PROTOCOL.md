# Control for A1 (RI-LOOP step 7): the 2026-12-18 sweep's three starts, with independent streams

Written 2026-12-22, before any run of it.

**Tree.** `local/ri-control`: PR #282 (001a9b7) merged with PR #287 (4a650c9), plus one local commit
(`tool/lora_dynamics.py` draws a run's step-0 A under the package's own stream rule; without it the tool
would measure A's drift from the wrong start). Never pushed.

**Inputs.** `smollm.smf` and `smollm.sds` of the 2026-12-10 benchmark; the teacher corpora
`smollm_t{0.1,0.5,1,2}.sds` of 2026-12-17; the 12-17 / 12-18 arms still on disk (sum rule).

**Steps.**

- **R, reproduction.** Arm `t1` (seed 42, order 7) compiled and run with this tree and the default rule.
  Its 12 kept files must equal the recorded arm's byte for byte. If they do not, stop: a difference in
  the sweep below could not be put down to the stream rule.
- **S, the sweep.** `sweep.sh` as recorded, with `--lora-streams independent` on every compile, into a
  fresh directory: 18 arms.
- **D, determinism.** Arm `t1` of S run a second time into another directory: the same kept files.
- **B, one state per row.** Each arm's `best_state.step` must be 120, its last kept step.
- **A, analysis.** `analyze.py` unchanged, over the new arms.

**Acceptance: the leads' own lines (protocol.md of 2026-12-18), on finite numbers only.**

- every number `analyze.py` reports is finite;
- L1 holds if the largest across-starts cosine is at most 0.5 and the smallest two-orders cosine at least 0.8;
- L2 holds if the head's named-columns cosine is below the layers' in every start and the mean gap is at
  least 0.3;
- L3 holds if the never-named share is at least one half in every start.

**What it answers.** Whether L1 to L3 hold when the three starts are independent draws, n = 3 starts, one
run per arm. How far each interval moves from the recorded one is reported, with no line: no direction
was predicted.

**Power.** Battery. Nothing here is a timing; every number is a function of the runs' bits.
