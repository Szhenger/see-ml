# The Research Instrument subproject (RI)

*Designed 2026-12-21 from the from-scratch review of main 46fd26c (`REPORT.md`, `findings/`). It assumes
PR #282 (LoRA dynamics) and PR #283 (docs bijection) merge as they stand, except where an item says it
lands in #282 first. It does not replace `docs/roadmap.md`: the milestone lines there (the iPhone run,
batched A-projections, the certification decision) keep their order. RI goes in front of the next round
of research runs.*

**Status, 2026-12-24.** Six items have been through the loop and were merged on 2026-12-23: C1
(#284), A7 (#285), B1 and half of B2 (#286), A1 as an opt-in rule (#287), A3 on the evaluation cadence
(#288) and A4 (#289). A1's control has been run. After the merge, #290 repaired main's CI and #291 fixed
the defects a second code review found in the merged code of A1, A3 and A4. No item is closed, and no
default changed. This file is the design as the review wrote it on 2026-12-21, kept with the loop's
record ([README.md](README.md)); its references to `COMPACTION-SUMMARY.md`, `REPORT.md` and
`findings/` are to the review's own files, on the branch `worktree-review-2026-12-21`.

## Aim

SeeML is used as a research instrument: LoRA training dynamics now, SFT and RL later. An instrument is
reliable when four statements hold, and scalable when the fifth does. Each is checkable.

1. **Valid.** A number a run prints means what the documents say it means.
2. **Reproducible.** A recorded result regenerates bit for bit from its manifest, on its backend.
3. **Guarded.** Every rule that protects memory or numerics has a test that fails when the rule is removed.
4. **Measured.** A timing or energy figure carries its conditions, and a failed probe never fails the run.
5. **Scalable.** The cost of a sweep grows with what changes between its runs, and no size limit hides
   below the sizes research will reach.

The review found the kernels, autodiff, arena binding and resume sound under direct attack. What it
found wrong sits in statements 1, 3 and 5, so that is where the work is.

## The partition rule

`docs/next-project/README.md` partitions by root cause: doctrinal causes go to the Python plane,
algorithmic causes get a better design inside the core. RI keeps that rule and adds the class the review
exposed — a rule with no test that can fail on it is neither doctrinal nor algorithmic, and its fix is a
test, not a product change.

| Class | Root cause | Remedy | What may change |
|---|---|---|---|
| **V** validity | the core or a tool computes something other than the documented quantity | fix inside, behind the change class below | results, deliberately |
| **G** guard | a rule exists and nothing fails without it | a witness test or a killed mutant | tests only |
| **M** measurement | a number travels without its conditions, or a probe can fail the run | Python-plane tooling with a control | tools only |
| **S** scale | cost or a limit grows with the wrong variable | counters first, then the change | nothing observable but cost |

## The development loop

One item is one pass through this loop. Every step has an output a reader can check, and the loop ends on
conditions, not on judgment.

```
RI-LOOP(item):
  1 STATE     the violated invariant in one sentence, with file:line and the triggering input.
  2 WITNESS   the smallest test that is RED on main because of it, in the suite that owns the file.
              For class G the witness is a mutant: delete the rule, the suite must go red.
              No witness, no change: an item that cannot be made red is closed as "not a defect".
  3 CLASSIFY  B0 bit-preserving   plan bytes and committed bits of every fixture unchanged
              B1 plan-moving      some command line now yields other bytes
              T  test-only        product bytes unchanged
              P  Python plane     a tool's behaviour changes
  4 CHANGE    the smallest patch that makes the invariant hold. B1 only: the validator rule first, the old
              behaviour kept reachable and named, and the rule named where a package says things in
              words (the compile report); the plan carries it in its recipe hash.
  5 GATE      a  the witness is green, and reverting the change turns it red again
              b  34 C++ suites and the Python suite under the pinned stack, 0 failures, 0 new skips
              c  B0: fixture plan digests and committed-model hashes equal before and after, at
                     SEEML_THREADS 1, 3 and 8
                 B1: the old flag reproduces the old digests; the new digests are recorded with the reason
                 T:  the mutant sweep's survivor count fell by the sites the item names
                 P:  the tool's teeth test — a deliberately wrong input it must flag — is red without the
                     change
              d  cost: the item's counter did not rise; a clock is quoted only from AC power, interleaved,
                 as a ratio with its n
  6 RECORD    the command and its output under docs/ledger/, the docs row, the roadmap line struck.
  7 CONTROL   (V and M items) the result again under a second seed or record order, with n stated.
  CLOSE when 5a–5d hold and 6 is written. Otherwise the item stays open and says which gate failed.
```

Order across items is fixed by one rule: **an item that changes what a run means goes before any item
that makes runs cheaper**, and inside a stage the item with the most recorded results resting on it goes
first.

## Stage A — validity (blocks the next research round)

| Item | Finding | Invariant | Witness, red on main | Class | Gate beyond 5a–5b |
|---|---|---|---|---|---|
| **A1** independent starts | S02-2: adapter stream keyed by `seed + index` | distinct (seed, adapter) pairs draw from distinct streams | compile one decoder at seeds S and S+1; no adapter A of one equals any adapter A of the other (today 5 of 6 do) | B1 | the sum rule stays reachable and is named in plan metadata; the Python mirror `frontier_run.seeml_lora_a` follows and its checkpoint check passes; control: the 12-18 sweep's three starts rerun with independent streams, the leads' intervals compared with the recorded ones |
| **A2** accumulation under a mask | S02-1: mean of per-micro-batch means | G folded micro-batch gradients equal the (b·G, G = 1) plan's gradient to round-off for every loss the compiler accepts with accumulation | `AccumulatedGradientsMatchTheLargeBatchGradient` with a ragged mask (today the ratio is 1.5) | B1 or docs, by decision E2 | exact form: unnormalised sums and the target count accumulate, the step program divides once; twin test against a PyTorch loop with `reduction="sum"` |
| **A3** a continued run keeps its best | S08a-1: the last step's checkpoint lacks its verdict | the steps the gate scores are a function of the run, never of where a call ends, and a checkpoint carries every verdict reached at or before its step | two legs (`--steps 6`, then `--resume --steps 6`) commit the uninterrupted 12-step run's state (today step 8 at 0.827675 against step 6 at 0.826423) | B0 for training bits | the 66-cut and 133-kill sweeps of the review rerun with 0 discrepancies; with it: loss windows sized by the horizon (S08a-5), patience one width (S08a-6), `--steps` bounded before the reserve (S08a-4), the late stop signal honoured (S08b-5) |
| **A4** parity proven on the file | S12a-1 | a parity figure bound to a file's hash is measured on that file's graph | export with one wrong graph attribute (RoPE base) injected: `--hf-parity` must refuse (today it reports 6e-5) | P | the forward runs through the written SMF; the report names what was measured |
| **A5** one state per row | PR282-1, PR282-2 | a row's numbers describe one state; a pre-registered line holds only on finite numbers | an arm whose best step is not its last; a NaN share | P, in PR #282 before it merges | each of the 18 recorded arms checked for `best_state.step == last kept step` |
| **A6** the harness checks what its rules say | S13b-1, S13b-4, roadmap `:140-142` | a reused row is this job's, and says so; the expected adapter count follows the row's own k/v shape; rows that differ in learning rate, weight decay or step count are flagged | a stale `row_00.json` under another plan; the documented torch twin on SmolLM-135M | P | job identity = hash of kind, arguments, plan hash and tool commit |
| **A7** the input contract | S01-1, S03-1 = S01-2 | a model's declared shapes are held to what the compiler will read, for a file and for an in-memory model alike | an input declared `{-1, 4, 16}`; a constant with `byte_size == 0` | B0 | no fixture's digest moves |
| **A8** the SFT mask boundary | S06-2 | a loss target is a response token, never a template byte | a response that starts in whitespace under a tokenizer with no merged-whitespace token | B1 for the affected corpora | decided before the first SFT run; recorded either way |

## Stage B — guards (a rule exists only if removing it fails a test)

| Item | Finding | Close condition |
|---|---|---|
| **B1** operand-overlap table | S07-4: 24 of 39 `Disjoint()` sites survive deletion, 20 of them real | the sweep reports 0 survivors beyond the 4 named equivalent mutants |
| **B2** load rules that guard a dereference | S07-2 emit entry; S07-3 the class-label bound over every program and both directions; no rule keeps an eval or merge write out of the persistent segment (S08a, cross-slice); no rule refuses an unknown `label_kind` (S05-4) | one test row per rule; the two missing rules written validator-first |
| **B3** one address-space rule | S07-1 | the validator admits a source ref only on the operands the compiler emits one for, and a Metal test crosses address space × opcode |
| **B4** oracle teeth | S13a-1 … -4, -8 | an optimizer write is compared on the update; the stats row per column; the final arena byte for byte; the seal and source identity checked — each with an injected wrong kernel result the oracle must flag |
| **B5** fuzz reach | S14-2, S07's fuzz holes | the fuzz builds carry UBSan; a fuzz unit executes a source-reading instruction; corpus tokens are non-zero; `imm` is mutated |
| **B6** Metal Python tests run somewhere | S14-1, roadmap `:143-145` | a named job or a pre-merge script on Apple silicon runs the six test groups, and the Linux allow-list cites it |
| **B7** the certificate | S12b-1, S12b-2 | the any-order bound enters the verdict or the schedule-independence claim is withdrawn (decision E3); the certificate hashes the bytes it executed |
| **B8** the mutation gate as a tool | the two sweeps were written by hand for this review | `tool/mutation_gate.py` runs the site list nightly and fails on a new survivor |

B8 is what makes Stage B algorithmic: an item closes when a script prints 0, not when a reviewer agrees.

## Stage C — measurement

| Item | Finding | Close condition |
|---|---|---|
| **C1** probes are best-effort | B-1 | `gpu_state._run` cannot raise on any byte sequence; the Python suite is green on this host with the registry as it is |
| **C2** conditions travel with numbers | roadmap `:119-122` | bench and frontier rows carry the power source; a baseline is not promoted from a battery run; the rows are re-taken on AC power |
| **C3** the gates' statistics | S13b-2, S13b-3, S13b-5, S14-10 | cumulative loss is bounded without an optional file; a tuned entry is confirmed by a fresh winner-against-default run; an empty sweep is refused; the bench measures the flags a package builds with |
| **C4** `price` times one region | S13a-5 | both arms time the instruction stream over pre-staged batches with one estimator |

## Stage D — scale

| Item | Finding | Counter that closes it |
|---|---|---|
| **D1** the sweep manifest | S13b-1, PR #282's per-pair re-measurement | arms × seeds from one manifest; a rerun does only the jobs whose identity changed; measurements per sweep are linear in kept steps |
| **D2** the checkpoint path | S11-1, S08a's three performance notes | parts written in bounded chunks (a 3 GiB segment saves); bytes copied and hashed per periodic checkpoint do not include an unchanged best state; a resume peaks at three images, not six |
| **D3** tiled attention backward | S09's performance notes | probabilities computed once for dK and dV — as a new flag unless proven bit-identical |
| **D4** compile and export passes | S02, S01 and S12a performance notes | one model-sized pass fewer under `--quantize-base`; one read of the file in `LoadSmf`; one tokenizer hash per export |
| **D5** corpus ingest | S06's performance notes | allocations per megabyte fall with a word cache and an ASCII path, same ids |

## Decisions that are the owner's

- **E1 — seeds.** Flip the default to independent streams and keep the sum rule behind a named flag so
  the ledger's recorded runs still regenerate (recommended), or keep the default and add the new rule as
  opt-in. Either way: say whether the "three starts" of 2026-12-18 are rerun before they are quoted.
- **E2 — accumulation under a mask.** Make it the exact effective-batch mean (recommended for SFT, where
  responses are ragged), or keep the mean of means, which is what a PyTorch `loss / G` loop computes, and
  narrow the claim in `docs/compiler.md:206` and `docs/usage.md:155`.
- **E3 — the certificate.** Bound in the verdict, or the claim withdrawn. This is the same decision as
  the roadmap's "can the CPU relaxed path be certified at all".
- **E4 — file modes.** A durable replace keeps the destination's mode, or 0644 is documented (S11-2).
- **E5 — the review's artifacts.** Decided on 2026-12-24: pushed at the owner's word, as the branch
  `worktree-review-2026-12-21` of the public repository. An automated check had blocked the first push,
  on 2026-12-21, as a possible leak of unfixed findings.
- **E6 — a call that ends off the evaluation cadence** (found while executing A3). Its closing
  evaluation scores a state the uninterrupted run never scores, so A3's invariant parts in two: keep "a
  continued run commits what the uninterrupted run commits" (today's behaviour), or carry the first
  leg's closing score so that a continued run never commits worse than its first leg.

## Done means

RI is delivered when every Stage A item is closed, the mutation sweep over the validator and the load
contract reports 0 unexplained survivors, the Python suite is green on the Apple host with its Metal
tests executed, and one sweep of three independent starts regenerates bit for bit from its manifest on a
second run. Stages C and D close item by item on their counters.

## What RI deliberately leaves out

The roughly ninety LOW findings stay in `findings/`: each has a trigger and an invariant, and each can
enter the loop as its own item. The Metal and CPU speed work on the roadmap is not RI's; D3 is the one
kernel change, and it is there because dense kept checkpoints and long sequences are what dynamics runs
do.
