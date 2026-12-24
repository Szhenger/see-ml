# SeeML — from-scratch code review, 2026-12-21

Tree: `origin/main` at 46fd26c (2026-12-18), in the worktree `review-2026-12-21`. Open pull requests at
the time: #282 (LoRA dynamics, ready) and #283 (docs bijection, draft); no open issues.
Per-slice findings with triggers, reproduction commands and coverage tables: `findings/<SLICE>.md`.
Reproduction sources and logs: `scratch/<SLICE>/` (local, not committed).

## Verdict

No HIGH finding: no reviewer found wrong results, memory unsafety or data loss reachable from a supported
command line on a compiler-emitted plan. The numerical core held under direct attack (see "What held").
The defects cluster in three places, none of them the kernels:

1. **What a research claim rests on** — how starts are seeded, what accumulation means under a mask, which
   state a continued run commits, and what the comparison harness and the differential oracle can fail on.
2. **Rules that no test can fail on** — 20 of the validator's 35 real operand-overlap rules, the
   emit-table bound, the class-label bound, two CI gates.
3. **Scale edges** — a single `write(2)` above 2 GiB, a best-state copy and hash at every checkpoint, six
   images of the trainable state at resume.

Counts as the reviewers reported them: 0 HIGH, 27 MEDIUM, 91 LOW over 17 slices and the PR #282 diff,
plus one MEDIUM the baseline run itself produced. After my own check of every MEDIUM (below): one is
downgraded to LOW, two are one root cause, one is already on the roadmap. Coverage, diffed mechanically
against the manifests (`coverage_diff.py`, `COVERAGE.md`): 202 of 205 product files read in full; of 98
test and test-support files, 38 in full, 23 in part, 37 not read.

## Method

1. Fresh worktree at 46fd26c; `SEEML_BENCH=1 SEEML_ACCELERATE=1 sh build/build.sh` (exit 0).
2. Baseline: 34 C++ suites, 747 tests, 0 failures. Python tool tests under the project venv
   (CPython 3.14.7, NumPy 2.5.3, torch 2.14.0): 427 tests, 8 errors, all one defect (B-1). Under the
   system interpreter (no NumPy): 415 tests, 218 skipped, 7 errors, the same defect.
3. `slice.py` assigns 312 of the 857 tracked files to 18 manifests (`slices/*.txt`: 17 slices and
   `REF-docs`, the contract) and excludes 545. Excluded and why: `out/`, `docs/ledger/` (records, 21
   experiment scripts among them), `docs/next-project/` (issue bodies), `test/fuzz/seeds/` (binary
   seeds), READMEs, dot-files, `LICENSE`, `STYLE.md`, an empty root file `md`, and `pyproject.toml`,
   `tool/requirements.txt` and `tool/requirements-pinned.txt` (the ruff/mypy configuration and the pinned
   stack the gates use; not reviewed). `SPECIFICATION.md` and `docs/*.md` were the contract every slice
   was held to.
4. One independent reviewer for each of the 17 slices and one for the PR #282 diff, each given
   `BRIEF.md` only: no earlier report, no memory, no commit messages. Product files read in full; test
   files sampled to answer "what defect could these tests not fail on".
5. I checked every MEDIUM at its cited lines and re-ran the reproductions named below.
6. I searched the 77 files of the seven earlier review reports (2026-10-22 … 2026-12-08) for each
   MEDIUM, with a control pattern that must hit. Seven were known before and are still open; the rest
   are new ("Reconciliation" below). A first search on 2026-12-21 reported no hits at all: it searched
   nothing, because the shell passed the file list as one word, and its conclusion was wrong.

Limits, stated once: the host ran on battery all day (38 % → 15 %), so nothing here is a timing; the
first launch of the reviewers hit the account's usage limit before any had written a line, and the
resumed passes for the eleven slices S01, S04–S06, S08b, S11, S12a, S12b, S13a, S13b, S14 and the PR
#282 diff (twelve reviews) were time-boxed to about a quarter of an hour each; test files are mostly
sampled, not read (the coverage table says which).

## What held (attacked, no finding)

- **CPU kernels.** Every GEMM form against an f64 reference: 3.1 M checks over 266 shapes × tiles ×
  K-tiles × thread counts, bit-identical across geometry and threads. LayerNorm, masked attention and
  masked cross-entropy by finite differences; RoPE; AdamW; the dispatch of all 60 opcodes (S09).
- **Resume.** A run stopped at each of 66 cuts over six decoder plans, and killed at 133 points over nine
  gate settings, then resumed with no step count, ended on the uninterrupted run's persistent segment,
  best step and gate — 0 discrepancies, on the CPU and on Metal. Periodic evaluation changed no training
  bit (S08a).
- **Autodiff and the fusers.** Every VJP rule's wiring against the lowering and the CPU dispatch; the
  norm, activation and loss backward formulas derived by hand; the fusers' move-a-read preconditions; the
  rematerializer's ordering; the schedule (no off-by-one); DCE's use counts (S02).
- **Arena binding and lowering.** A property fuzz of the transient scan over 60,000 random programs
  found 0 overlaps among 19.6 M simultaneously live pairs, and a `<=` mutant of the expiry rule is caught;
  all 60 opcodes' operand slots agree with `instruction.h`; plan bytes are identical at 1 and 7 threads
  over six compile variants (S03).
- **Validator vs kernels.** For every opcode the validator's extents cover what the CPU kernels walk,
  remainders included; data-dependent indices are pinned by the staged-slot rules (S07).
- **Metal.** The backend is synchronous by construction (no CPU read while a buffer is in flight); every
  kernel guards its ragged edge; 32-bit index products are bounded or widened. On the M5: the low-rank
  fold is bit-identical to the unfused stream in 288 of 288 configurations; the GEMM family agrees with
  the CPU within tolerance in 176 shape and alignment configurations, and cached, tiled and relaxed
  attention in 112 odd-geometry ones (S10).
- **Storage.** No crash point at which a reader accepts a torn checkpoint; the `.sds` header overflow and
  exact-fill checks; the shuffle and epoch replay (S11).
- **Formats and export.** The committed `abi.json` is byte-for-byte what `seeml_abi.cc` prints and
  `formats.py` agrees; an independent interpreter of the written SMF's own op list matches an independent
  HF forward to 2.7e-6 over llama/qwen2, GQA/MHA, tied/untied heads (S12a). The SMF reader on hostile and
  truncated files (S01).
- **Build.** The 34 suites are registered identically in CMake and `build.sh`, no orphan test file, no
  floating-point flag differs between the two builds (S14).

## MEDIUM findings, each with my check

Class: **V** validity of a result · **G** a guard no test can fail on · **M** measurement · **S** scale.
"Mine" is what I did beyond reading the reviewer's text.

| ID | Where | Defect, in one sentence | Evidence | Mine | Class |
|---|---|---|---|---|---|
| S02-2 | `compiler/analysis/algebra/lora_grafter.cc:167`, `compiler/backend/assembly/plan_assembly.cc:20-52` | The per-adapter init stream is keyed by `seed + adapter_index`, so `--lora-seed 43` gives adapter *i* the byte-identical A that seed 42 gave adapter *i*+1: consecutive seeds are not independent starts. | reproduced | read both sites; re-ran `seed_shift` (5 of 6 adapters byte-identical); the recorded 12-18 sweep on PR #282 used `--lora-seed` 42, 43, 44 (`sweep.sh:28`) | V |
| S02-1 | `compiler/analysis/optimization/schedule.h:38-43`, `runtime/executor/loss.cc:240-257` | Under the masked cross-entropy, `--grad-accum G` gives a mean of per-micro-batch means, not the documented mean over the effective batch; a micro-batch with few target rows is over-weighted. | reproduced | read both; re-ran `masked_accum` (ratio 1.5 on labels {0,−1 \| 1,2}) | V |
| S08a-1 | `runtime/dispatcher/update_engine.cc:909, 923-931, 943-956, 761` | A call's last step is skipped by the periodic evaluation and its checkpoint is written before the bracketing one, so a resumed run never scores the state it starts from and can commit a worse state than the first leg already committed. | reproduced through `seeml-model-update` | read the four sites; read `R1b.log` (leg 1 commits 0.826423, leg 2 commits 0.827675) | V |
| S12a-1 | `tool/export_model.py:1180-1208` | `--hf-parity` measures a NumPy forward over in-memory arrays, yet `logits_parity_checked` is bound to the SMF's hash and copied into plan metadata; a graph-emission defect cannot fail it. | read | read the function: nothing opens the written file | V |
| PR282-1 | `tool/lora_arms.py:191-193` (PR branch) | A row's `closed` is the committed (best) state's loss while every other number is the last kept step's; nothing checks they are one state. | read | read on `origin/claude/lora-dynamics`; no recorded arm is affected: each of the 18 committed its last kept step (checked 2026-12-22, `ri-2026-12-22/control-a1/b-one-state.txt`) | V |
| S13b-1 | `tool/frontier_run.py:1587-1591` | `matrix` takes any existing `row_NN.json` in the output directory as row NN's result, silently. | reproduced | read the loop | V |
| S13b-4 | `tool/frontier_run.py:1533-1539` | The adapter-count rule ignores a torch row's `expand_kv_heads`, so the documented torch twin is refused on grouped-attention models (fails closed). | reproduced | read the rule | V |
| S01-1 | `compiler/frontend/topology/sema.cc:463-483` | Sema reads the input's last dim only; an input declared `{-1, 4, 16}` or `{7, 16}` compiles as 16 features per row. | reproduced with `seeml-update-compile` | read; read the two compile logs | V |
| S03-1 = S01-2 | `compiler/frontend/topology/sema.cc:492`, `compiler/backend/allocation/arena_binder.cc:275-290` | An in-memory tensor with `byte_size == 0` (or dims that disagree with its payload) passes sema; with `quantize_base` a small model compiles to a valid plan whose int8 weights are its scale bytes. C++ API only: a file always carries the size. | reproduced | read both sites | V |
| S07-1 | `runtime/executor/metal_backend.mm:2553-2568` vs `:1756-1761`, `runtime/verifier/plan_validator.cc:111-134` | The validator admits a source-model ref on a cached-attention operand; the Metal encoder for those opcodes sets the rodata bit only, so the GPU reads the arena at that offset — out of bounds when the offset exceeds the arena. Needs a crafted, re-sealed plan: the compiler never emits one. | reproduced on the M5 (in-bounds variant) | read `BindRef`, `EncodeAttentionGemm`'s `set`, `RBASE` | G |
| S07-2 | `runtime/loader/contract.cc:437-442` | The emit-entry bounds rule guards an unchecked dereference in `RunMerge` and `CommitToModel`, and no test fails when it is deleted. | mutation: five suites pass | read; no test names the rule; read the five mutant logs | G |
| S07-3 | `runtime/loader/plan_loader.cc:245-266` | The class-label bound (`NarrowestSoftmax`) can lose the backward softmax widths, or the merge and step programs, and all 34 suites still pass; the kernels index with the raw label, so a wrong bound is an out-of-bounds write. | mutation: two mutants survive | read the reviewer's account; mutants not re-run | G |
| S07-4 (LOW) | `runtime/verifier/plan_validator.cc`, the `Disjoint()` sites | Deleting the operand-overlap proof one site at a time: 24 of 39 sites survive every suite; 4 of those are equivalent (one operand), 20 are real. In bounds, so the reviewer rates it LOW. | mutation sweep | read `disjoint_sweep.log`; not re-run | G |
| S13a-1 | `tool/frontier_exec.py:3514-3532` | The differential oracle bounds an optimizer write by `atol + rtol·max\|p\|`, not by the update: an AdamW step that drops weight decay agrees. | reproduced | read; with rtol 1e-5 and max\|p\| ≈ 1 the bound is 1.01e-5 and the whole decay term at lr 1e-4, λ 0.01 is 1e-6 | G |
| S13a-2 | `tool/frontier_exec.py:2932-2939` | The tiled-attention stats row (max, 1/denominator, δ, start) is compared as one extent at one scale; zeroing δ agrees at S = 512. | reproduced | shares the comparison code read above | G |
| S13a-3 | `tool/frontier_exec.py:3452-3472, 3583` | The probe's final arena is never compared with the trace replay: a stray write inside another instruction's extent is adopted as the next step's state. | reproduced with a stand-in probe | read `outside` (the allowed set is the union over the section) | G |
| S13a-4 | `tool/frontier_exec.py:435-477, 3043-3045` | The Python reader checks neither the plan seal nor `source_model_hash`: `run` and `price` execute what the probe refuses. | seal reproduced | grep: `plan_hash` is only echoed into the report | G |
| S12b-1 | `tool/certify_numerics.py:905-966` | The grant reads `observed_rel` on one modelled summation order; the any-order bound is recorded and printed, never judged, against the docstring's claim of schedule independence. | read | grep: `bound_rel` is written and printed only | G |
| S12b-2 | `tool/certify_numerics.py:712, 823, 829` | The certificate hashes the plan and corpus files after the runs, not the bytes it measured (narrow: a recompile into the same directory during `certify`). | read | grep of the call sites | G |
| PR282-2 | `docs/ledger/lora-dynamics-2026-12-18/analyze.py:99-109` (PR branch) | Every `refuted` predicate is false on NaN, so a NaN prints "holds". The recorded values are finite. | reproduced | read | G |
| S14-2 | `CMakeLists.txt:39-43`, `ci.yml:365`, `nightly.yml:313` | The fuzz builds are ASan only: undefined behaviour reached by a fuzz-generated input is not a finding. | read | read all three | G |
| S14-1 | `ci.yml:195-205, 531-563` | The Metal-gated Python tests run in no CI job. | read | not re-read; it is `docs/roadmap.md:143-145` (roadmap) | G |
| B-1 | `tool/seeml/gpu_state.py:141-146` | `_run` decodes `ioreg -l` output strictly and catches only `OSError` / `SubprocessError`; a non-UTF-8 byte in the registry raises through `GpuStateMeter.stop()` after the measured run has finished, and the row is lost. | reproduced twice by the baseline; intermittent | mine: 8 test errors at 12:10; the same command decoded cleanly at 15:50 | M |
| S13b-2 | `tool/bench_compare.py:376-400, 631-696` | A red that reads green the next night is promoted over: a 10–13 % regression with a few percent of noise is absorbed with exit 0, bounded only by an optional epoch file. | reproduced by simulation | read `judge`; simulation not re-run | M |
| S13b-3 | `tool/autotune.py:202-212` | The winner is the best of 17 noisy arms with no confirmation run. Speed only: every arm is bit-identical. | simulated (the noise model is the reviewer's assumption) | read `choose` | M |
| S11-1 | `source/platform/durable.h:120-129` | The POSIX `WriteSome` hands `write(2)` the whole part; macOS refuses more than INT_MAX bytes, so a checkpoint save fails once the persistent segment reaches 2 GiB. Loud. | reproduced | read: the Win32 branch caps at 1 GiB, the POSIX one does not | S |
| S11-2 | `source/platform/durable.h:102-106` | Every durable replace installs a new 0644 file: a model or checkpoint set to 0600 is world-readable after the next commit or save. | read | read; no `fchmod` / `fstat` in either file; `file_mode_test.py` pins something else | V |

### Reconciliation with earlier reviews

| Finding | Earlier record | Status |
|---|---|---|
| S12a-1 parity not measured on the file | review 2026-11-25, item 5 (MEDIUM): "compares `transformers` to a NumPy restatement, not to the compiled plan"; restated in the 2026-12-08 notes | known, half fixed (the threshold landed), still open |
| S01-1 input rank | review 2026-12-08, compiler-frontend B4 (LOW), same lines, same inputs | known, never entered a fix loop |
| S03-1 = S01-2 in-memory size and dims | review 2026-12-08, compiler-frontend B5 (LOW); the trace stopped at the pack size | known; the wrong-plan consequence is new |
| S13b-1 stale matrix row | review 2026-12-08, tools-py-frontier B15 (LOW, by reading) | known; now reproduced |
| S12b-1 bound not in the verdict | review 2026-12-08 notes: "recorded, not enforced" | known as a fact; the grant flipping with `--lanes` is new |
| S13b-2 bench gate absorbs a slow regression | review 2026-12-08, tools-py-packaging: eight nights of −9 % all promote without an epoch | known, documented hole |
| S14-1 Metal Python tests in no CI job | 2026-12-08 fix log, `docs/roadmap.md:143-145` | known, on the roadmap |
| S02-2 seed derivation | review 2026-10-22 describes `seed + adapter_index`, and `test/tool/frontier_run_test.py` has pinned "the next seed's adapter 0 is this seed's adapter 1" since 2026-12-01; nobody drew the consequence for multi-seed studies | the mechanism known, the finding new |
| S02-1, S08a-1, S07-1, S07-2, S07-3, S07-4, S13a-1 … -4, S13b-3, S13b-4, S12b-2, S14-2, S11-1, S11-2, PR282-1, PR282-2, B-1 | no record found | new |

No earlier recorded decision takes any of the known ones off the table.

Downgraded by my check — **S06-1** (the Unicode tables come from the generating Python's Unicode 16.0.0,
not from the reference): on the pinned stack the reference agrees. `tokenizers` 0.23.2 splits
`"\U00031350's"` and `"\U00010D4A's"` as the core does (`[letter]['s]`). What remains is a gate hole: the
parity corpus's newest code point is Unicode 10, so a different wheel could disagree unseen. LOW.

## LOW findings worth knowing before a research run

- **S06-2** `source/tokenizer/text_ingest.cc:401-440` — the prompt/response mask is cut by pre-token
  piece, not by token: with a response that starts in whitespace the template's newline becomes a loss
  target. Reproduced. It matters for SFT.
- **S09-1** `runtime/executor/attention.cc:554, 581` — masked tiled attention is not bit-identical to the
  masked cached family: an underflowing product leaves −0 where the cached kernel has +0. Reproduced; it
  contradicts the comment at `:370-378`.
- **S09-4** `runtime/executor/optimizer.cc:89-100`, `attention.cc:422-423` — two bit-identity claims rely
  on a statement boundary stopping FMA contraction; GCC's C++ default contracts across statements and no
  CI leg is g++ on aarch64. Plausible, not run.
- **S08b-5** `runtime/host/update_main.cc` — a stop signal after the last step-boundary poll is dropped:
  the run commits and exits 0.
- **S08a-4 / S08b-3** — `--steps 2^62 --loss-log` ends in an uncaught `std::length_error` (exit 134).
- **S08a-6 / S08b-1** — `--patience 4294967297` behaves as 1 (u64 narrowed to u32).
- **S10-5** `runtime/executor/metal_backend.mm` — three kernel fallbacks on allocation failure change a
  run's bits without a diagnostic.
- **S04-2** — `--allow-zero-lr` with a nonzero floor changes the recipe hash and the plan hash of the same
  program. **S05-3** — `RecipeHash` omits β₁, β₂, ε (configs built in code only).
- **S13b-7** `tool/frontier_run.py:369` — the Python checkpoint reader ignores `payload_hash` and
  `header_hash`.
- **S14-3** `ci.yml:207-264` — the determinism job diffs nothing across widths, and the "same bits" tests
  set the width themselves, which outranks `SEEML_THREADS`. **S14-10** — the nightly bench gate measures
  `-O3 -DNDEBUG`; packages build `-O2` with assertions.

## Performance, algorithmic (nothing timed)

| Where | What is redundant | How to measure |
|---|---|---|
| `runtime/dispatcher/update_engine.cc:1513-1514` | each periodic checkpoint copies and re-hashes the whole best state although it has not changed | bytes copied and hashed per checkpoint |
| `update_engine.cc:649-656, 1415` | a resume holds up to six images of the persistent segment at its peak | peak RSS of a resume against a fresh run |
| `update_engine.cc:932-945` | a patience-stopped run scores its last state twice | evaluation passes against `report.evaluations` |
| `runtime/executor/attention.cc` (tiled backward) | dK and dV recompute the same probabilities; single-chain f64 dots | kernel counters, then an interleaved A/B on AC power |
| `runtime/loader/plan_loader.cc:110-135` | load-time validation walks the programs about nine times | `DescribeInstruction` calls per load |
| `compiler/analysis/statistics/quantization.cc:66-93` | `--quantize-base` sweeps every eligible weight again for max\|w\| that ingress already recorded | the compile report's phase time |
| `compiler/frontend/ingressor/model_reader.cc:411-413` | `LoadSmf` passes over the file's bytes twice | bytes read per load |
| `tool/export_model.py:957, 1024, 1229` | the tokenizer section is hashed up to four times in pure Python | hash calls per export |
| `source/tokenizer/byte_level_bpe.cc` | per-piece allocations, no word cache, no ASCII fast path | allocations per megabyte of corpus |
| `source/parallel/parallel_for.cc:135` | every job wakes the whole pool | wakeups per small job |
| `tool/lora_arms.py` (PR branch) | every kept step is re-measured per arm and per pair | measurements per sweep |
| `runtime/executor/metal_backend.mm:302-313, 1637, 1194-1208` | split-K workspace is unbounded in M×N; a relaxed int8 GEMM with a per-tensor scale runs exact; a heap key per `Execute` | workspace bytes; `relaxed_executions()`; allocations per step |

## Still open in this review

- Not reproduced by me: S13b's two simulations, S13a-2 and S13a-3. S07's mutants and overlap sweep were
  re-run on 2026-12-22, after the guard tests of PR #286 were added (35 of 39 sites and every load-rule
  mutant killed); their "before" numbers were the reviewer's until the gate was run from the record's
  folder against 46fd26c the same day (`ri-2026-12-22/b-mutation-gate-before-46fd26c.log`: 24 of 39 sites
  and all four load-rule mutants survive).
- Not checked by anyone: the Metal norms, losses, RoPE and optimizer kernels against the CPU (S10's
  differential covered the GEMM family and attention); the Accelerate branches by execution; 37 test
  files (`COVERAGE.md`). Whether any of the 18 recorded 12-18 arms committed a state other than its last
  step (PR282-1) was open here and was checked on 2026-12-22 by the A1 control: none did
  (`ri-2026-12-22/control-a1/RESULTS.md`, step B).
- The reviewers' own second-reader calls timed out, so each findings file has had one reader besides me.
