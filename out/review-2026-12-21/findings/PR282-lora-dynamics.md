# PR282-lora-dynamics — review of an UNMERGED diff

**Scope: the diff of the open pull request #282 (`origin/claude/lora-dynamics` at 001a9b7 against
`origin/main` at 46fd26c, 34 files, +3602 / −32). None of this is on main.** Read with `git diff
origin/main...origin/claude/lora-dynamics` and `git show origin/claude/lora-dynamics:<path>`; the branch was
not checked out. PR-side copies and per-file diffs: `out/review-2026-12-21/scratch/PR282/{pr,diff}/`.

The review was time-boxed. The two tools and their two test files were read in full; the runtime was read as
the diff plus the functions the new code depends on (see Coverage). No HIGH was found. The PR adds NO pruning
or deletion: `--keep-checkpoints` keeps every periodic checkpoint, so "delete the only valid checkpoint" and
"crash between write and prune" do not arise; the risk is overwriting, which `HoldKeptToRun` guards.

## Findings

### PR282-1 — MEDIUM — `tool/lora_arms.py:191-193` (`arm_row`); `runtime/host/update_main.cc:1146-1149`
**Claim.** An arm's `closed` is the runner's COMMITTED state's loss — under `--eval-every N > 0` the best
evaluated state (`update_main.cc:1146`: "validation_loss[1] above is the committed (best) state's") — while
every other number of the row (`norm`, `layers_norm`, `head_share`, `unnamed_share`, `a_drift`, `rank`) is
measured at the LAST kept step. The report carries `best_state.step` and `last_loss`; the tool reads neither.
**Trigger.** The sweep's own command (`sweep.sh`: `--eval-every 30 --steps 120 --force`): an arm whose
held-out loss is lower at step 90 than at step 120 prints step-120 norms beside a step-90 loss in a row
labelled `step: 120`. Also a `--resume` without `--keep-checkpoints` (PR282-4): the kept trajectory ends at
the kill, the report at the end.
**Why tests miss it.** `lora_arms_test.py` trains every arm with `--eval-every 0` (best = last), and
`test_an_arms_numbers_are_the_dense_matrices` recomputes `closed` from the same two report fields.
**Evidence.** READ (the code path is certain). Whether any of the 18 recorded arms committed a step other
than 120 was not checked (needs the runs' reports, which are not in the tree).
**Invariant.** One row describes one state: refuse or label an arm whose `best_state.step` is not the kept
step measured (or compute `closed` from `last_loss`).

### PR282-2 — MEDIUM (a gate that cannot fail on a defect class) — `docs/ledger/lora-dynamics-2026-12-18/analyze.py:99-109`
**Claim.** Each lead's `refuted` is a disjunction of `<`, `>`, `>=` comparisons, all False for NaN, so a NaN
cosine or share prints `holds`.
**Trigger.** NaN in `l1_across`, `l1_orders`, `layers_01`, `head_named` or `unnamed`. `lora_arms.pair_row`
(`:218-220`) yields NaN without an exception (0/0 under NumPy) when either run's layer norm is zero at the
step; `np.nansum` there also drops a NaN cosine silently.
**Why tests miss it.** No test covers `analyze.py`; no arms test has a zero-norm or NaN arm.
**Evidence.** REPRODUCED for the predicates: `scratch/PR282/repro/kept_and_nan.py` prints `L1 refuted with
NaN first: False`, `L2 refuted with NaN: False`, `L3 refuted with NaN first: False`. The recorded values in
`analysis.txt` are all finite, so no recorded verdict is wrong.
**Invariant.** A pre-registered line holds only on finite numbers: `holds = all finite and every condition
met`.

### PR282-3 — LOW — `runtime/storage/checkpoint.cc` (`KeptStep`, `KeptCheckpointSteps`, `KeptCheckpointPath`); `tool/lora_dynamics.py:83-94` (`kept_steps`)
**Claim.** A kept name is parsed to a number and the name rebuilt from the number, so a name that does not
round-trip is examined under another name, and the two planes disagree on what is kept.
**Trigger.** `run.step-007` beside `run`: C++ `KeptStep("007")` = 7, `HoldKeptToRun` peeks `run.step-7`
(absent) and refuses the run naming a file that does not exist. Python: `run.step-7` and `run.step-007` both
map to step 7 and one shadows the other; a step above 2^64 is kept by Python and skipped by C++
(`from_chars` overflow).
**Why tests miss it.** `storage_test.cc` and `test_the_kept_steps_are_numbers` use canonical names and
non-numbers only.
**Evidence.** Python side REPRODUCED (`repro/kept_and_nan.py`: `{7: 'run.step-007', 99999999999999999999999:
…}` with `run.step-7` present); C++ side READ.
**Invariant.** A kept copy's name is exactly `KeptCheckpointPath(path, step)`, in both planes.

### PR282-4 — LOW — `runtime/dispatcher/update_engine.cc:676` (`HoldKeptToRun`)
**Claim.** "The files kept at one path are one run's" is enforced only for a run that itself passes
`--keep-checkpoints` (`if (!options.keep_checkpoints) return {};`).
**Trigger.** Run 1 with the flag (kept 10..120). Run 2, another `--seed`, same `--checkpoint FILE`, without
the flag: accepted; it replaces `FILE` and `FILE.json` (the report `lora_arms.py` reads by default) and
leaves run 1's kept files, so the tool pairs run 1's trajectory with run 2's `closed`. Likewise a `--resume`
without the flag leaves a trajectory that ends early with no word.
**Why tests miss it.** Every test of the rule sets `keep_checkpoints` on the second run.
**Evidence.** READ.
**Invariant.** Hold any run that checkpoints where kept copies stand, or say the rule covers keeping runs
only (docs/usage.md states it without that limit).

### PR282-5 — LOW — `runtime/dispatcher/update_engine.cc:704-708` (`HoldKeptToRun`)
**Claim.** Past the start, a kept copy is taken for "the one this run would write" on plan hash, binding and
horizon alone; under a stretched (non-constant) schedule two trajectories can share all three.
**Trigger.** Cosine plan. Fresh `--steps 60`, killed at 30; `--resume --steps 90` (horizon 120) keeps
40..120. Then `cp FILE.step-20 FILE`, remove `FILE.step-30` as the refusal asks, `--resume --steps 100`
(horizon 120 again, from step 20): the copies at 40..120 pass the check though they are another trajectory's;
if the new run is killed, or uses a longer `--checkpoint-every`, the old ones it did not rewrite stay among
its own. `lora_dynamics.Run` accepts the mix (it compares the binding, not the horizon or history).
**Why tests miss it.** The engine test stretches once, from one start.
**Evidence.** READ (logic); not reproduced. Needs in-place branching, which docs/usage.md advises against.
**Invariant.** A copy past the start that this run did not write is refused, or is rewritten before the run
is reported as keeping its trajectory.

### PR282-6 — LOW — `tool/lora_arms.py:149-158` (`named_tokens`)
**Claim.** A token is "named" by every label of a trained record: the corpus's loss mask is not read.
**Trigger.** A masked corpus (`frontier_exec.Corpus.masked`, a prompt/response `.jsonl`): the prompts' tokens
count as named though no loss term names them, so `unnamed_share` is understated and the named/unnamed
cosines are over the wrong columns. (Under `ctx-kl` the hard labels are counted too, as the docstring says;
whether a ctx-kl-only objective uses them was not checked.)
**Why tests miss it.** Both test corpora are unmasked.
**Evidence.** READ (`corpus.mask` is never referenced in `lora_arms.py`).
**Invariant.** Named = tokens that enter the arm's objective at its trained records.

## Checked and found sound

- **Write order and resume.** The kept copy is written before the checkpoint a resume reads; a kill between
  the two leaves a copy past the start that `HoldKeptToRun` admits and the resumed run rewrites. The horizon
  `HoldKeptToRun` predicts equals what `DecideStepsAndHorizon` decides in every case traced: fresh, resume of
  the remainder, resume with `--steps`, `--resume` with no file, a second `Train` of one engine,
  `horizon_steps` given (`explicit_steps` is `steps != 0` in both). `ParentDirectory("run")` is `"."`, so a
  relative path is guarded.
- **Metrics.** `singular_values` (QR cores), `distance` (`[A−A', A'][B; B−B']`), `inner` (`Σ (AᵀA')∘(BB'ᵀ)`),
  `column_inner` (`s·s'·b_cᵀAᵀA'b'_c`), `overlap` and its chance level `max(r)/dim` are algebraically right;
  the scale enters each product once. The effective rank is on energy σ² (documented), not the σ-based
  Roy–Vetterli one, so it is not comparable to numbers quoted under that definition.
- **Format.** `read_seeml_adapters` holds magic, version (v6 only), plan hash and size; the tool adds the
  payload hash and the step. The header hash is not verified in Python, but every damaged header field the
  tools use ends in a refusal.
- **Statistics.** n = 3 is stated beside every interval; mean [min, max], no variance estimator and no
  p-value is claimed; the three across-start values are said to be dependent pairs; the lines were written
  before the runs; arms within a start share `--lora-seed` and `--seed 7`, with an order control per start.
  The LoRA+ claim (λ·alpha ≡ ratio λ under Adam with B₀ = 0) follows by hand (A's gradient equal, B's scaled,
  the normalization removes it) and its limits (decay, clip, epsilon) are stated; it was run on a PyTorch
  toy only, as said. Not verified: that SeeML's defaults are "no clip, epsilon 1e-8".

## Performance (algorithmic)

- `tool/lora_arms.py:177` (`arm_row`) and `:204` (`pair_row`) call `lora_dynamics.measure` over EVERY kept
  step and adapter to use one step (arm) or `len(steps)` (pair); `measure` reads each kept file twice
  (`read_seeml_adapters`, then `verify_payload` hashing the whole payload), and `head_columns` reads the last
  file again. `analyze.py`: 18 arm rows and 18 pairs over 12 kept files each — its README records 6 min 14 s
  against 46 s a run. Expected win: measure only the steps asked for and cache `(run, step) → adapters`,
  about 12× fewer reads for arm rows and 4× for pairs. Measure by counting `open()` calls on kept files.

## Tests that cannot fail / coverage holes

- `analyze.py` (the pre-registered verdicts) has no test, and passes on NaN (PR282-2).
- `lora_arms_test.py`: every arm `--eval-every 0`, unmasked, `grad_accum` 1 — it cannot fail on PR282-1,
  PR282-6, or a wrong `per_step` under gradient accumulation (`batch // seq_len * grad_accum`, not checked
  here either).
- No test runs `model_update` with `--keep-checkpoints` and `--resume` together; the engine test covers the
  engine API, the CLI tests cover a refused fresh run and a refused `--checkpoint FILE.step-N`.
- `test_the_last_update_is_what_the_runner_merged`: `atol = 2^-23·(max|W| + 4)` against updates only required
  to exceed 1e-5 — it catches order, offset and scale-family errors, not a scale off by a few percent.
- Not a hole: both Python suites skip without the built tools, but CI's all-suites job (on main,
  `.github/workflows/ci.yml`) fails on a skip reason outside its allow-list, and theirs is not among the
  lines read.

## Coverage

| File (PR side) | Read |
|---|---|
| `tool/lora_dynamics.py` | FULL |
| `tool/lora_arms.py` | FULL |
| `test/tool/lora_dynamics_test.py` | FULL |
| `test/tool/lora_arms_test.py` | FULL |
| `runtime/dispatcher/update_engine.cc` | PARTIAL: the whole diff; lines 618-765 in full (`Train`, `ResumeIfAsked`, `HoldKeptToRun`, `DecideStepsAndHorizon`); `RunSteps`, `TrainImpl`, `ResumeFromCheckpoint`, `SaveCheckpoint`, `LoadCheckpoint` as diff hunks only |
| `runtime/dispatcher/update_engine.h` | PARTIAL: diff hunks |
| `runtime/host/update_main.cc` | PARTIAL: diff hunks; the `Train` call and the report writer by grep |
| `runtime/storage/checkpoint.cc` | PARTIAL: the four added functions in full; `PeekCheckpointRecord` not read |
| `runtime/storage/checkpoint.h` | PARTIAL: diff hunks |
| `source/recipe/run_flags.h` | PARTIAL: diff hunks (the added rule in full) |
| `test/runtime/dispatcher/update_engine_test.cc` | PARTIAL: the added test in full |
| `test/runtime/storage/storage_test.cc` | PARTIAL: the added test in full |
| `test/source/recipe/recipe_test.cc` | PARTIAL: diff hunks |
| `test/tool/frontier_exec_test.py` | PARTIAL: the added test read, not analysed (ctx-kl rest floor, outside the focus) |
| `test/tool/frontier_run_test.py` | PARTIAL: diff hunks |
| `docs/usage.md`, `docs/benchmarks.md`, `docs/roadmap.md`, `tool/README.md`, `test/README.md`, `docs/ledger/README.md` | diff hunks in full |
| `docs/ledger/lora-dynamics-2026-12-18/`: `README.md`, `protocol.md`, `sweep.sh`, `analyze.py`, `alpha_equivalence.py`, `alpha_equivalence.txt`, `analysis.txt` | FULL (files this PR adds: part of the slice) |
| `docs/ledger/lora-dynamics-2026-12-18/results.json` | NOT READ |
| `docs/ledger/lora-dynamics-2026-12-17/README.md` | FULL |
| `docs/ledger/lora-dynamics-2026-12-17/`: `ablate.json`, `eval.json`, `head.txt`, `table.txt` | NOT READ |

Context read on main (unchanged by the PR): `tool/frontier_run.py` `read_seeml_adapters` (334-396) and
`seeml_order`; `tool/seeml/formats.py` SEKP constants and layouts; `source/platform/durable.h`
`ParentDirectory`, `ListDirectory`; `.github/workflows/ci.yml` 496-552. No pre-existing ledger, review notes
or commit messages were read. Totals: 34 files — 4 FULL product/test files, 11 PARTIAL, 14 docs/ledger files
read (diff or full), 5 data files NOT READ.
