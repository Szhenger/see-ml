# S13a-frontier-exec — tool/frontier_exec.py and its test

Scope note. The slice brief describes a loss-curve / energy comparator. This file is something else: an
interpreter of the `.seeu` instruction set (NumPy / PyTorch / MLX) with three commands — `diff` (lockstep,
per-instruction comparison against `seeml-plan-probe --trace`), `run` (a whole update, fed as the device
feeds it) and `price` (step time of the frontier backends beside the probe's `--time`). Focus items that do
not exist in this file and were therefore not reviewed: energy, confidence intervals, paired statistics,
sweep resume, loss-curve zip/truncation (those belong to `tool/frontier_run.py`, not in this slice).
Reviewed instead: the diff's thresholds and what it can and cannot fail on, the mirrors of the engine
(schedule, feeder, split, evaluation, optimizer formulas), what `price` times on each arm, subprocess
handling, and the report fields with their one consumer (`tool/certify_numerics.py check_observed`).

Reproductions: `out/review-2026-12-21/scratch/S13a-frontier-exec/repro.py`, pure Python (no probe, no build):
`.venv/bin/python -B out/review-2026-12-21/scratch/S13a-frontier-exec/repro.py "$PWD"`. Output lines are
quoted as `[n]` below. The time box ended the review before every test range was read (see Coverage).

## Findings

### S13a-frontier-exec-1 — MEDIUM — the diff judges an optimizer step's write against max|p| (and a fixed 1e-7 floor), so an error in the update below that cannot fail
- tool/frontier_exec.py:3514-3532 (`scale = max|ref|`, `bound = atol + rtol * scale`), defaults 3917-3918
  (`rtol 1e-5`, `atol 1e-7`); the writes are `_adamw` 2465-2468, `_sgd` 2455, `_adamw8` 2626.
- Claim: the tolerance is applied to the wrong quantity for opcodes 17/18/58. Both arms start the
  instruction from the same C++ bytes, so what is under test is the UPDATE `p_new - p_old` (size ~lr), but
  the bound is relative to the parameter tensor. Any defect whose effect on the update is below
  `1e-7 + 1e-5 * max|p|` agrees; any tensor whose own scale is below 1e-7 is not compared at all.
- Trigger (REPRODUCED): AdamW, lr 1e-4, weight_decay 0.01, 256 parameters with max|p| 1.005, g ~ 1e-4.
  A step that drops the decay term entirely: `[1] update 1.01e-04, dropped-decay error 1.07e-06, failures
  0, worst_ratio 0.106`. The second moment the same step stores, replaced by zeros: `[1b] max v 9.61e-11,
  stored v := 0, failures 0` — and line 3578-3583 then adopts that state for the next step on both arms.
- Why tests miss it: the only optimizer mutation is AdamW's eps (test/tool/frontier_exec_test.py:1893-1909);
  no test drops or flips the decay term, and the matrix test asserts only `worst_ratio < 1` (1647).
- Evidence: REPRODUCED.
- Invariant: an optimizer write is compared on the update (`got - before` against `ref - before`) at the
  update's own scale, and the absolute floor never exceeds the compared tensor's scale.

### S13a-frontier-exec-2 — MEDIUM — the tiled-attention stats row is one extent of four unrelated units; delta and 1/denominator are held to the row-max / start column's scale
- tool/frontier_exec.py:2932-2939 (`_stats_row`: max, 1/den, delta, start interleaved in one [N*4] write),
  compared at 3514-3516 with one `scale = max|ref|` over all four columns.
- Claim: with a segment-masked plan (v26) the start column reaches S, so `delta` (a gradient quantity) and
  `1/den` (<= 1) are compared at ~1e-5*S. In lockstep the next instruction (dK, 2964) reads the C++ stats
  row on BOTH arms (3578-3579), so a dQ kernel that computes its own output right but stores a wrong
  delta — or a forward that stores a wrong 1/den — is guarded by this comparison alone.
- Trigger (REPRODUCED): 64 rows, S = 512, delta ~ 1e-3: `[2] stats row, delta := 0: failures 0`;
  `[2] stats row, 1/den *= 1.004: failures 0`.
- Why tests miss it: no teeth test mutates a stats column (grep: the teeth tests cover opcodes 22, 18, the
  ctx-kl pair and an integer output only).
- Evidence: REPRODUCED (Differ level).
- Invariant: columns of different units are judged per column, each at its own scale.

### S13a-frontier-exec-3 — MEDIUM — nothing holds the C++ arena image to the trace: a byte changed inside the union of the section's declared extents, after its own instruction was traced, is adopted silently
- tool/frontier_exec.py:3452-3472 (`outside` allows every byte of every traced extent of the SECTION),
  3560-3583 (`both`: the final `image` is adopted at 3583, never compared with the replayed arena).
- Claim: N33's check is per section, not per instruction. A kernel of instruction j that writes into
  instruction i's output extent (i < j — a persistent adapter or moment written earlier in the step) passes
  `outside`, is in nobody's later trace, and becomes the next step's starting state on both arms.
- Trigger (REPRODUCED): two fills; the stand-in probe returns the reference's own trace and an arena-out
  whose first float (instruction 0's extent) is 99.0 instead of the traced 2.5:
  `numpy agrees with the C++ cpu backend on 2 extent(s)`, `[3] cmd_diff exit 0`.
- Why tests miss it: DifferTest (2257-2281) covers a byte outside EVERY extent only.
- Evidence: REPRODUCED (through `cmd_diff` with `fx.Probe` replaced).
- Invariant: after the replay, the oracle's arena (before + every traced write, in order) equals the
  probe's `--arena-out` byte for byte.

### S13a-frontier-exec-4 — MEDIUM — the reference runs what the device and the probe refuse: the plan seal is never checked and `--source` is never held to `source_model_hash`
- tool/frontier_exec.py:435-477 (`Plan.__init__`; `plan_hash` is only echoed at 3609), 3043-3045
  (`Executor` reads `--source` with no identity check). The probe checks both:
  tool/seeml_plan_probe.cc:459-461 and 774-776.
- Claim: `run` and the frontier arm of `price` execute a plan altered after sealing and train on any long
  enough file given as `--source`, against the class docstring (428-430: "nor run a plan the device would
  refuse"). `diff` is protected only because the probe refuses first.
- Trigger (REPRODUCED for the seal): `[4] plan_hash 0xdeadbeef accepted`; the file contains neither a
  self-hash computation nor the name `source_model_hash`. Scenario: a rodata bit flip in a frozen weight,
  or another model's `.smf`, gives a `run` loss curve with no refusal.
- Why tests miss it: stated in the helper (test/tool/frontier_exec_test.py:58-59, "the Python reader does
  not seal").
- Evidence: REPRODUCED (seal) / READ (source).
- Invariant: one identity rule on both planes.

### S13a-frontier-exec-5 — LOW/MEDIUM — `price` times different regions on its two arms and reports them as one ratio
- Frontier arm, tool/frontier_exec.py:3707-3729: the timed loop is `train_step` (3099-3110) = feeder
  (`corpus.batch`; for the default SyntheticCorpus a fresh RNG draw of the whole batch, 1392-1416) +
  staging + every instruction + a loss readback per micro-batch (3107) + `mem.sync()`. Several opcodes
  round-trip through the host inside it: `_stats_starts` `.tolist()` plus an S x S mask upload per tiled
  backward (2861-2869, 2950), `_segment_starts` (2763-2778), `_attn_fwd_seg` (2781-2800), ctx-kl
  `_soft_dense` + `to_numpy(q)` (2333-2345), `_adamw8` (2609-2631).
- C++ arm, 3783-3797 with seeml_plan_probe.cc:545-591: the instruction stream alone, N executions over ONE
  staged arena. The probe's banner (seeml_plan_probe.cc:42-43) says that "is also all the Python side
  times"; it is not.
- The estimators differ and are not reported alike: frontier = median of `repeats` (3) lo/hi slopes;
  C++ = median of N single executions passed as `cell(plan, ms, [ms])` (3804), so `step_ms_min ==
  step_ms_max == step_ms` although the probe printed its min and max. `--threads` reaches the C++ arm only
  (3781); torch keeps its own thread count.
- Consequence: `speedup_vs_cpp_cpu` (3812-3814) is biased against the frontier, by an amount that grows
  with the batch's byte size and the host-side opcodes above.
- Why tests miss it: the price test asserts positivity of the fields only (2241-2255).
- Evidence: READ (no timing run: battery).
- Invariant: both arms time the same region (the stream over pre-staged batches) with one estimator.

### S13a-frontier-exec-6 — LOW — `price` accepts `--source` and `--relaxed` and applies neither
- tool/frontier_exec.py:3713, 3778, 3781 against the parser at 3892-3908, 3934.
- Trigger: `price adapter_only.seeu --source model.smf` (v21) raises "the plan reads the source model: pass
  --source model.smf" — a PlanError, not ImportError, so the command exits 1 before any report; with
  `--relaxed` the frontier arm prices the exact reference without saying so.
- Evidence: READ.

### S13a-frontier-exec-7 — LOW — `peak_rss_bytes` is the process's lifetime high-water mark, attributed per backend
- tool/frontier_exec.py:3702-3704, 3770: with the default `--backends torch,mlx` the mlx entry is >= the
  torch entry whatever MLX used. Evidence: READ.

### S13a-frontier-exec-8 — LOW — the +-1 level allowance on 8-bit moment codes is unbounded in the tool's verdict
- tool/frontier_exec.py:3397-3426: `worst > 1` is the only failure; `codes_off_by_one` is counted and
  never judged, so `diff` exits 0 on a quantizer one level off on every code. The fixture matrix test
  bounds it at 1 % (test/tool/frontier_exec_test.py:1654-1657); a `diff` run outside that test does not.
- Evidence: READ.

### S13a-frontier-exec-9 — LOW — unvalidated arguments and failure paths
- `diff --steps 0` (3913, 3586): REPRODUCED `[9a] agrees ... on 0 extent(s) over 0 step(s)`, exit 0.
- `diff --atol 0` (3522): REPRODUCED `[9b] ZeroDivisionError` on a fill of zeros — a traceback, exit 1
  (the documented "disagreement" code) and no report.
- `price --repeats 0` (3716-3729, 3696-3699): UnboundLocalError / IndexError instead of exit 2.
- `run --val-fraction 1.5` (984-986, 1210-1215): accepted and clamped where Dataset::SplitValidation
  refuses (runtime/pipeline/dataset.cc:746-748); a one-record corpus yields an empty validation set.
- `run`: a non-finite loss raises (3681-3682) before `write_report` (3689) — the curve so far is lost and
  an earlier run's report stays at `--report`.
- `price`: any probe failure, a crash included, becomes `available: false` and exit 0 (3798-3801).
- `Probe._call` (3350): no timeout; a hung Metal probe hangs the caller.
- Evidence: READ except where marked.

Checked and found consistent with the C++ (READ): AdamW, AdamW8 and SGD expressions — epsilon outside the
square root, decay through lr, bias correction, the update from the pre-quantization moments
(runtime/executor/optimizer.cc:93-214 against 2452-2468, 2604-2631); the clip factor (optimizer.cc:62-70);
`effective_lr` against UpdateEngine::EffectiveLr (update_engine.cc:406-427) in operation order; the
feeder's shuffle, wrap and reshuffle (dataset.cc:591-743 against 1217-1263); the evaluation's ragged /
masked row weighting (update_engine.cc:509-602 against 3229-3261). `--cpp-backend metal` cannot fall back
to the CPU (backend.cc:34-40); the probe renames outputs into place and exits non-zero otherwise
(seeml_plan_probe.cc:817-825), so no stale trace or arena is read after exit 0; the `--time` JSON fields
the Python reads exist under those names (576-589).

## Performance (algorithmic)
- tool/frontier_exec.py:3560-3583 with 3452-3472: every section of every step copies the arena about five
  times (`export`, the arena.in file, the probe's arena.out, the read back, `adopt`) and `outside` adds an
  arena-sized bool array and three arena-sized temporaries (`a != b`, `~allowed`, the `&`). At the 8.6 GB
  arena the probe's own comment names (seeml_plan_probe.cc:721-724) that is > 40 GB of traffic a section.
  Win: one mmap'd image shared with the probe, or compare only the traced extents plus a hash of the
  rest. Measure: peak RSS and wall of `diff` on a large-arena plan (/usr/bin/time -l).
- tool/frontier_exec.py:2861-2869, 2950: each tiled backward (three per attention layer) pulls the
  [B*H*S, 4] stats row to the host as a Python list and uploads a fresh [B, H, S, S] f32 mask, also for an
  unmasked plan whose starts are all zero — O(B*H*S^2) host bytes per instruction, inside `price`'s timed
  loop on MPS / MLX. Win: `x.causal(s)` when every start is zero, a cached mask otherwise. Measure: count
  host round trips per step (wrap `to_numpy` / `host`).
- tool/frontier_exec.py:2763-2800: Python loops over B*S positions per instruction (document starts and
  the segment mask); vectorizable with a cumulative maximum.

## Tests that cannot fail / coverage holes
- `test_cosine_schedule_matches_the_engine` (560-571) never calls the engine: four hand-computed points,
  the cosine only at its midpoint. The engine is reached only through the emitted-package test (2173-2227,
  not read).
- The trace record's own `index` and `opcode` are read and discarded (tool/frontier_exec.py:3480); only
  the write offsets must line up.
- The diff's C++ arm is the unfused, per-instruction-flushed stream (seeml_plan_probe.cc:57-58, 666-671);
  the engine runs whole ranges (runtime/dispatcher/update_engine.cc:383-397). No mode compares a ranged
  (fused) execution's final arena with the traced one, so the Metal low-rank fold is outside the oracle.
- `test_run_trains_and_price_reports` (2228-2256) holds `price` to positive numbers only.
- The whole differential tier is `skipUnless(HAVE_CPP)` (1598) and the NumPy tier `skipIf(np is None)`:
  the CI step at .github/workflows/ci.yml:526 runs after the build; whether a skip there fails the job
  (the comment at 517-519 says a list exists) was not verified.

## Coverage
| File | Read |
|---|---|
| tool/frontier_exec.py | FULL (1-3960) |
| test/tool/frontier_exec_test.py | PARTIAL: 1-130, 560-571, 1638-1664, 1893-1912, 2228-2256 in full; every class/def name and the lines matching weight_decay / outside / codes_off_by_one / atol by grep; the rest NOT READ |
| tool/seeml_plan_probe.cc (C++ arm, not in slice) | FULL |
| tool/certify_numerics.py (not in slice) | 1200-1349 |
| runtime/dispatcher/update_engine.cc (not in slice) | 340-605 |
| runtime/pipeline/dataset.cc (not in slice) | 585-809 |
| runtime/executor/optimizer.cc, backend.cc (not in slice) | 60-219; FULL |
