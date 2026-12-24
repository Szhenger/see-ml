# Roadmap — what is next

A roadmap is a promise about order: which problem comes first, and why. This
one is short on purpose. What SeeML does today is in the other documents;
how it got here, project by project — operator fusion, the memory machinery,
transformer coverage, the Metal backend, and the phases code comments still
cite by name ("Project 5", "2a", "Phase 1b") — is frozen verbatim in
[ledger/roadmap-history-to-2026-12.md](ledger/roadmap-history-to-2026-12.md).
Terms are defined in the [README glossary](../README.md#glossary).

## Ground rules for every change

These rules are normative: other documents and the code cite them, and a
change that breaks one is a bug even if every test passes.

- **ABI evolution goes through version negotiation** (`source/plan/schema.h`).
  A runtime reads every plan version from `kSeeuOldestReadable` to
  `kSeeuVersion`. An additive change — a field carved from zeros, zero
  meaning "absent" — bumps `kSeeuVersion` only. Anything an old runtime
  would *silently misread* must be gated by a version bump, so its range
  check rejects the plan loudly; a field that changes meaning raises
  `kSeeuOldestReadable` ([formats.md](formats.md)).
- **New SIR rewrites are passes under the verify gate.** They run under a
  `PassManager`, which re-verifies the graph after every pass and names the
  pass that broke it, and `DeadCodeElimination` sweeps what they orphan.
- **New instruction semantics are proved by the validator first.**
  `runtime/verifier/plan_validator.cc` must bound every operand of a new
  opcode or flag, operand-overlap discipline included, before `Execute()`
  may dispatch it blindly.
- **Bitwise determinism is a contract.** A change must preserve each
  element's expression order exactly, or arrive as a new opcode or flag the
  old path never emits. Determinism is per backend: each backend reproduces
  its own bits at any thread count, CPU and GPU agree at tolerance, and the
  backend is named wherever results are compared ([runtime.md](runtime.md)).
- **No certificate, no relaxed plan.** An instruction that may round or sum
  differently from the reference carries an opt-in permission
  (`kFlagRelaxed`), and a plan with one is packaged only beside a numerics
  certificate `tool/certify_numerics.py` granted on the plan's own operands.
  The packer re-derives the verdict from the certificate's evidence, and a
  device binary runs only the relaxed plan it was built for. Nothing is
  keyed: this guards against accident, not an adversary
  ([formats.md](formats.md)).
- **A fix starts from its witness.** A test that is red on main because of
  the defect, green with the change, and red again when the change is
  reverted; for a guard rule, a mutant that only the new test kills. A check
  main also passes is a regression gate, not evidence. The loop that applies
  this rule, its gates and its record are in
  [ledger/ri-2026-12-22](ledger/ri-2026-12-22/README.md).
- **A merge waits for its own run.** A pull request merges after CI has
  finished green on its last commit, a commit that merges main into the
  branch included: a conflict's resolution is new code.

## Where the time goes

What should we build next? Profile first, then decide. On Qwen2.5-0.5B
(`seeml-plan-probe --profile`, an Apple M5), the shares of in-kernel time
are:

| Plan | Frozen-base GEMMs | Head (K or N = vocab) | Rank-8 adapter GEMMs | AdamW step | Rest |
|---|---:|---:|---:|---:|---:|
| CPU exact | 66.1 % | 23.8 % | 4.4 % | < 1 % | ~5 % |
| CPU relaxed (Accelerate) | 54.1 % | 19.8 % | 11.2 % | < 2 % | ~14 % |
| Metal exact | 33.4 % | 14.1 % | 26.0 % | 6.7 % | ~20 % |
| Metal relaxed | 22.9 % | 9.7 % | 31.9 % | 8.7 % | ~27 % |

Two caveats travel with the table. The probe runs each LoRA site's two
products unfused, so the adapter share is an upper bound for the package.
And profiling adds a synchronization per kernel, which inflates small
dispatches: the Metal adapter and optimizer shares are upper bounds, and the
items that lean on them are hypotheses to test, not measured wins. The CPU
shares are reliable. The current ratios against PyTorch and MLX are in
[benchmarks.md](benchmarks.md).

## Open work

### The milestone's two open acceptance lines (v1.0.0.A)

- **A run on an iPhone and iPad (F6).** Train SmolLM-135M on a current
  iPhone and iPad and report tokens per second, joules per token, peak
  memory, the gate's result and the committed model's hash. No device or
  iOS SDK has been available, so nothing about a phone is measured; the
  adapter-only package and the energy meter are ready for it.
- **Batched A-projections (F7 step 2).** Emit a block's A-projections
  together and let the Metal backend pair the adjacent skinny GEMMs at
  dispatch, keeping every column's sum in the same lane order so no bit
  moves. On the relaxed Metal plan the adapter products are the largest
  family, so this is the lever for half precision against MLX (0.77–0.80×
  today, timed on uncertified plans through the probe). Re-profile the
  fused package first to size what is left; the backward low-rank fold was
  measured at 2 % or less and dropped, so do not repeat it.

### Masked context distillation (SFT-shaped data): the design

Distilling a context — a system prompt, a manual — into the answers of a
chat corpus needs `ctx-kl` over the response positions alone; today a loss
mask is refused under `ctx-kl` and a soft corpus carries none. The pieces
are mostly there:

- **The mask is already staged.** `Dataset::FillBatch` writes
  `kSdsIgnoreLabel` (-1) at every masked position of the label slot in the
  same pass that copies the teacher block, whatever the label kind, so a
  masked soft corpus stages its mask in the block's first N words with no
  new slot layout.
- **The corpus.** SDS v4 refuses the mask flag beside the soft flag; the
  record would be the ids, the mask (padded to 4 bytes) and the teacher
  block, in that order, in `Dataset::LoadFromFile`, `SdsTailViolation`, the
  writers and both readers.
- **The kernels.** 59 and 60 skip a row whose label is negative and average
  over the rest (1/(N_unmasked T) in the backward, the eval tail the same),
  on the CPU, Metal and the oracle, with conformance rows. An unmasked plan
  has no negative label, so its bits cannot move.
- **The plan.** The masked-loss flag beside label kind 3 stamps v29, so a
  runtime without the skip refuses the plan rather than train on the
  prompts; the executor contract's masked-flag rules then admit a lone
  `ctx-kl` (no cross-entropy) and `xent+ctx-kl` with the masked
  cross-entropy.
- **The teacher pass** takes a masked token corpus (`--sds`, the compiler's
  `corpus.sds` from a `.jsonl` of prompt / response) and keeps its mask.

Open, and the owner's: the teacher reads the context once, before a packed
window, so a later conversation in the window is conditioned on the earlier
ones and the context is far away. A segment-aware teacher (the context
before each conversation, the student's segment mask on) is the faithful
form; one conversation per window is the first.

### Closing the gap to PyTorch and MLX

- **Find out whether the CPU relaxed path can be certified at all.** The
  Accelerate route takes the CPU step from 0.27–0.38× of compiled PyTorch
  CPU to about parity, but only for a certified plan, and SmolLM-135M's
  relaxed plan was refused at the default 20 certification steps on the
  docs corpus: its relaxed-GEMM error (8.15e-3) crossed a tolerance (2⁻⁷)
  that is also its ceiling, while 2 steps pass. Measured on 2026-12-11
  with every instance logged, the error does not grow with steps: every
  other step's maximum lies in 4.4–6.8e-3, and one instance in 8,380 (an
  input-gradient product at step 6, 8.147e-3) decided the refusal. On that one seed
  and corpus the verdict behaves like a draw from a heavy tail, so more
  steps can only lower the odds of a grant; seed and corpus dependence are
  untested.
  Two more facts bear on it. The tolerance's documented basis was off by
  two: bf16's unit roundoff is 2⁻⁸, not 2⁻⁹, so 2⁻⁷ is two roundings, not
  four. And the CPU route that needs the certificate rounds nothing — the
  certifier prices the Metal kernels' bf16 rounding for every backend.
  Decide whether the tolerance, its error measure (a maximum over every
  instance) or a backend-scoped contract must change — a design decision
  before any speed work. Use an f32 or int8 base: a bf16 base stays on the
  portable kernels.
- **Exact CPU: matrix-unit kernels, or say so.** Ninety percent of the
  exact CPU step is frozen-base and head GEMMs on the portable kernels.
  Only kernels on the CPU's matrix units (SME on the M5 measured here)
  would close the gap; without them the exact CPU path stays near 0.3–0.4×
  by construction, and tiling will not change that.
- **One AdamW dispatch on Metal (a hypothesis).** The optimizer is 7–9 % of
  profiled Metal kernel time in 338 dispatches per step. One batched
  dispatch over the adapter tensors, which are small and same-shaped per
  family, would remove most of it; elementwise add and multiply are
  another 8 % or so. With the batched A-projections, this is what would
  carry the exact Metal step past parity with compiled PyTorch MPS on Qwen.
- **The vocabulary-wide head.** At K or N = 151,936 the forward logits and
  the input-gradient product take 10–24 % on every plan. Time the relaxed
  Metal head against MLX's on the same shape before designing anything.
- **Measurement hygiene before any of the above is claimed.** Every current
  number was taken on battery in Low Power Mode: re-take the rows on AC
  power. Give `seeml-plan-probe` a fused mode, so its profile describes the
  package that ships.

### The 2026-12-21 review's open items

The review's subproject
([ledger/ri-2026-12-22/SUBPROJECT.md](ledger/ri-2026-12-22/SUBPROJECT.md))
gives each item a close condition. Six went through its loop and merged: C1,
A7, B1 with half of B2, A1 as an opt-in rule, A3 on the evaluation cadence,
and A4. None is closed yet: what each still lacks against its close condition
is in the ledger entry's table
([ledger/ri-2026-12-22](ledger/ri-2026-12-22/README.md)). Next, in its
order:

- **The stream-rule default (E1).** `--lora-streams independent` gives each
  (seed, adapter) pair its own stream, and the 2026-12-18 leads hold under
  it (n = 3 starts). A flip also has to move:
  - the tools' default with no package (`twin_streams`);
  - the `streams="sum"` defaults of `seeml_stream_key` and `seeml_lora_a`;
  - the recipe comment that calls the line "off the default".

  And a recipe file without a `lora_streams` line must still read as `sum`,
  or every stored recipe compiles to another plan.
- **Four more decisions:**
  - E2: accumulation under a mask, either the exact effective-batch mean or
    the mean of means with the claim narrowed;
  - E3: the certificate's any-order bound enters the verdict, or the
    schedule-independence claim is withdrawn;
  - E4: a durable replace keeps the destination's mode, or 0644 is
    documented;
  - E6: a call that ends between evaluations either keeps "a continued run
    commits what the uninterrupted run commits", or carries the first call's
    closing score.
- **The file forward's memory.** `--hf-parity`'s forward of the written file
  keeps every activation live, so its memory grows with depth. A counter
  first, then the fix.
- **A5, one state per row.** In `tool/lora_arms.py`, a row's numbers describe
  one state, and a pre-registered line holds only on finite numbers.
- **A6, the harness checks what its rules say.** A reused row is this job's
  and says so; the expected adapter count follows the row's own k/v shape;
  rows that differ in learning rate, weight decay or step count are flagged
  (the frontier-parity loose end below).
- **B2's two missing load rules,** after a check against plans of older
  versions; then B3 to B8, C2 to C4 and D1 to D5 as the subproject lists them.
- **The controls of A3 and A4.** Also the roughly ninety LOW findings, which
  are on the review's branch.

### Loose ends from the review's fixes

- **Every staged write through one sidecar rule.** The runtime's durable
  writes use a unique, exclusively created sidecar; three build-host writers
  still stage in a fixed `<path>.tmp` — `SaveSmf`
  (`compiler/frontend/egressor/model_writer.cc`),
  `tool/seeml_update_compile.cc` and `tool/seeml_bench.cc` — where two
  concurrent runs can clobber each other.
- **One statement of the header enum rule.** The plan header's schedule and
  optimizer enums are checked in `runtime/loader/contract.cc`, outside the
  shared `PlanHeaderViolation` (`source/contract/plan_contract.h`) that
  holds the rest of the header contract; one place is harder to forget.
- **Metal grid bounds from one expression.** The dispatcher's grids are now
  bounded by a single expression; the other Metal grid sites still restate
  the 32-bit bound by hand. They are correct today, and that is the kind of
  rule that drifts.
- **Frontier parity that checks what its rules say.** `tool/frontier_run.py`
  flags rows that differ in records, tokens per step or adapter scale,
  but not rows that differ in learning rate, weight decay or step count.
- **Metal-dependent Python tests in CI.** The full Python suite runs only
  on Linux runners, where its Metal tests skip; the macOS job runs two of
  its files.
- **Three design decisions, not fixes.** `--attention auto` decides on the
  step-0 lower bound and can refuse a job tiled attention would fit; the
  Metal clip sums squares in f32 and refuses a finite gradient norm above
  about 1.8e19 that the CPU clips; and the Win32 branches exist but never
  compile, on a platform the tree does not support. Changing the first two
  moves plans or bits, and the third is build them or delete them — each
  needs a decision first.
