# S08b-host-profiler — findings (review 2026-12-21, tree 46fd26c)

Scope: `runtime/host/update_main.cc` (the runner CLI), `runtime/profiler/*`, `tool/seeml/energy.py`,
`tool/seeml/gpu_state.py`, their tests. The engine (`runtime/dispatcher/update_engine.cc`), the gate
(`runtime/gating/gate.*`) and `source/recipe/run_flags.h` were read where the runner's claims depend on them.

**No HIGH and no MEDIUM finding.** Nothing found that commits a wrong model, corrupts a checkpoint or
touches the source model from supported use. The nine findings are LOW: narrow inputs, or numbers and
messages that misstate what ran. Six are reproduced on the built runner by one script:

    sh out/review-2026-12-21/scratch/S08b-host-profiler/repro.sh     (from the worktree root)

It compiles the golden MLP into the scratch folder, runs `build/seeml-model-update` (read only) and
writes every output there. The review was time-boxed by the coordinator; see Coverage for what that
left unread.

## Findings

### S08b-1 — LOW — `--patience` above 2^32 is truncated to 32 bits where the gate counts it
- `runtime/host/update_main.cc:518-521` parses `--patience` as an unbounded u64 into
  `TrainOptions::patience` (u64). `runtime/dispatcher/update_engine.cc:913` passes it to
  `GateState::Observe(..., uint32_t patience)` (`runtime/gating/gate.h:49`, `gate.cc:28-36`): an implicit
  u64 -> u32 narrowing. The two other readers compare in 64 bits (`update_engine.cc:805-806`, `:1368`).
- Input: `--patience 4294967297 --eval-every 1` (2^32 + 1 -> 1). `--patience 4294967296` -> 0, "never".
- REPRODUCED (repro.sh, runs a-d): with patience 4294967297 the run stops at step 4, "out of patience",
  and commits the best state of step 3 (validation loss 1.395237) — byte for byte the `--patience 1` run —
  where patience 3 and no patience commit step 5 (1.373657). The report says
  `"patience": 4294967297, "stopped_by_patience": true`.
- Why tests miss it: no test passes a patience above a handful.
- Invariant: a flag's value is the same number at every site that reads it, or the runner bounds it
  (the compiler bounds every recipe integer; the runner bounds only `--threads`).

### S08b-2 — LOW — `--eval-every 18446744073709551615` is silently "auto"
- `update_main.cc:516-520`: an explicit count is parsed into the u64 whose all-ones value is the in-band
  sentinel `TrainOptions::kEvalEveryAuto` (`update_engine.h:112`); the engine resolves it to
  `max(1, horizon / 10)` (`update_engine.cc:1010-1014`). `RunFlags.eval_every_given` is true meanwhile,
  so the usage rules see an explicit count and the engine sees auto.
- REPRODUCED (repro.sh, run h): `--eval-every 18446744073709551615 --steps 40` reports
  `"eval_every": 4` and 9 periodic evaluations, and commits the best state rather than the last.
- Invariant: an explicit count is never read as the sentinel (refuse 2^64 - 1, or carry "auto" apart).

### S08b-3 — LOW — the runner's `--steps` has no bound; with `--loss-log` a huge one aborts the process
- The compiler holds `--steps` to [1, 2^40] (docs/usage.md:169); the runner takes any u64
  (`update_main.cc:494`). `update_engine.cc:796` does `report->loss_curve.reserve(steps)`; above
  `vector<float>::max_size()` that throws, and `main` has no handler.
- REPRODUCED (repro.sh, run e): `--steps 4611686018427387904 --loss-log e.csv` ends with
  `libc++abi: terminating due to uncaught exception of type std::length_error: vector`, exit status 134 —
  outside the documented table 0-5 (docs/usage.md:360-369), after the plan, model and corpus loaded.
- Why tests miss it: runner tests use small step counts; only `--threads` has out-of-range cases.
- Invariant: a command line the run cannot honour is exit 2; both planes bound the same flag alike.

### S08b-4 — LOW — `--report`'s `lifecycle.evaluations` is wrong for a stopped run and for a resumed run
- `update_main.cc:1175-1176` writes `report->evaluations + (has_validation ? 2 : 0)` beside `eval_s`.
  A stopped run makes no closing evaluation (`update_engine.cc:1037`): one fewer ran than stated. A
  resumed run makes no opening evaluation (`update_engine.cc:725-734`) but one or two re-measuring passes
  (`RemeasureGate`, `:1423-1433`) and a third when the checkpoint carried no best state (`:764-769`);
  `eval_s` includes them all. `TrainReport::resume_evaluations` holds that count and the runner never
  reads it.
- Scenario: stop a tracked run with SIGTERM and resume it. The stopped report states N+2 evaluations for
  N+1; the resumed one states M+2 where M+3 ran (source and best re-measured, then the close).
  `eval_s / evaluations`, the gate's cost per pass, is off by that ratio.
- Why tests miss it: `runner_stop_test.py:129-135` reads `verdict`, `committed`, `steps` and
  `validation_loss` only.
- Evidence: READ. Invariant: a count printed beside a time counts what the time covers.

### S08b-5 — LOW — a stop signal after the last step-boundary poll is dropped: the update commits
- The engine polls `should_stop` only at the top of each step (`update_engine.cc:829`); the runner never
  reads `g_stop_requested` after `Train` returns (`update_main.cc:1355-1395`). The handler stays
  installed, so the first SIGINT/SIGTERM during the last step, the closing evaluation, the merge or the
  commit sets a flag nobody reads.
- REPRODUCED (repro.sh, run s): the loss log is a FIFO, which holds the runner between training and the
  commit; SIGTERM sent there. The log has no "stopped by signal" line, the report says
  `"verdict": "accepted", "committed": true`, and `--out` is written. (The exit was 4, not 0, because the
  interrupted `open` of the FIFO failed — an artifact of the harness, not part of the finding.)
- Consequence: Ctrl-C during a long closing validation pass still writes `--out` (with `--out` equal to
  `--model`, replaces the source) and exits 0. usage.md:369 promises 5 only "at a step boundary", so this
  is the edge of the contract rather than a breach of its letter; a second signal kills (SA_RESETHAND),
  and the commit is atomic.
- Why tests miss it: `runner_stop_test.py` signals mid-run only ("it only refuses a run that finished
  first", `:9-10`).
- Invariant: a stop request is honoured (5) or reported as having arrived too late.

### S08b-6 — LOW — `g_stop_signal` is a plain `int` written in the handler; "a second signal kills" holds per signal only
- `update_main.cc:85-90`: a handler may touch only lock-free atomics and `volatile sig_atomic_t`;
  `g_stop_signal` is neither. SA_RESETHAND (`:100`) resets only the delivered signal's disposition, so
  SIGINT followed by SIGTERM runs the handler a second time: its write races the main thread's read at
  `:934` (the wrong signal number printed, at worst), and — against the comment at `:79-80` — that second
  signal does not kill a run stuck in a long step or evaluation; a third does.
- Scenario: Ctrl-C, then a supervisor's SIGTERM, while one step or evaluation runs for minutes.
- Evidence: READ. Invariant: the handler stores to atomics only; the escalation is the one stated.

### S08b-7 — LOW — an empty value is accepted for every path flag and means "flag absent"
- `ArgsOk` (`update_main.cc:267`) refuses a value that starts with '-' but passes an empty one; the
  readers then treat empty as unset: `--report ""` (`:504`, `:1074`), `--loss-log ""` (`:486`, `:986`),
  `--checkpoint ""` (`:585`), `--plan ""` (`:572-576`), `--peak-gflops ""` (`:508-509`).
- REPRODUCED (repro.sh, runs f and g): `--report "" --checkpoint "" --loss-log ""` exits 0 with none of
  the three written. `--out ""` trains the whole run, then fails `commit: DurableIO: atomic rename to ''
  failed`, exit 1, leaving an empty `.lock` in the working directory.
- Scenario: a wrapper passes `--report "$REPORT" --checkpoint "$CKPT"` with the variables unset: exit 0
  and no report, and a SIGTERM keeps nothing ("no --checkpoint, so nothing resumable was kept", though
  the flag was given). The doc comment at `:224-229` states the opposite rule; the one at `:254-257`
  covers empty SLOTS, not an empty value a flag consumed.
- Invariant: a value flag's value is non-empty, or the command line is refused (2).

### S08b-8 — LOW — `gpu_state.describe` raises on an available reading with no `Pk` active state
- `tool/seeml/gpu_state.py:302` formats `reading['mean_active_state']` with `:.1f`; it is `None` when
  the reading is available but `summarize` found no active state (the GPU in OFF/IDLE/DOWN for the whole
  window) or an active state not named `Pk` (`:89-95`). `stop()` marks such a reading available (`:281`)
  and gives the wrong reason — "no GPU frequency table ... covering the states seen" (`:282-284`) — when
  there was no active state at all. `merge()` passes the `None` through.
- REPRODUCED (repro.sh, last block): `describe` of `summarize([("OFF",100),("IDLE",50)], None)` and of
  `merge([... summarize([("TURBO",5)], None) ...])` both raise
  `TypeError: unsupported format string passed to NoneType.__format__`.
- Caller: `tool/frontier_run.py:457-466` (`note_gpu_state`), for every GPU row, after the row's report
  is written: the row survives, the process ends with a traceback and a non-zero status.
- Why tests miss it: `gpu_state_test.py:66-69` builds exactly this reading (`TURBO`) and never hands it
  to `describe`.
- Invariant: the module's "never raises" holds for every reading its own `stop()` / `merge()` returns.
- (Not re-derived here: `_run` letting a `UnicodeDecodeError` from `ioreg` escape — recorded by the
  coordinator.)

### S08b-9 — LOW — on Metal the predicted step and utilization fall back to the CPU's peak
- `update_main.cc:1381-1383` switches to the GPU's peak only when the compile stated one
  (`kSeemlGpuPeakGflops > 0`); otherwise a Metal run keeps `kSeemlPeakGflops`, the CPU target's
  (`:443`, `:507`), and `runtime_screen.cc:47-58` prints `predicted step` and `utilization` against it.
  usage.md:358 says a Metal run takes those rows from `--gpu-peak-gflops`.
- Scenario: compile with `--peak-gflops 1000` and no `--gpu-peak-gflops`, run `--backend metal`: the
  screen shows a GPU run's utilization of the CPU's peak, unlabelled.
- Evidence: READ (not run: needs a Metal run and a package compiled with a peak). Possibly an intended
  fallback; the row does not say which device its denominator is.

## Checked and found sound

- Numeric parsing: digits only for integers; NaN, inf, hex floats, whitespace and signs refused; a
  repeated flag, an unknown one and a value that is another flag are exit 2 (`:230-296`, `:494-502`).
- Exit codes: every return of `main`, `HoldFlagsToPlan`, `LoadPlanAndModel`, `SplitValidation`,
  `RefuseForeignResume` and `Conclude` matches usage.md's table, S08b-3's abort aside.
- Loss-log rows after a resume: `first_step + i + 1` over this call's curve (`:994-997`, `:1368-1369`)
  agrees with the engine (one loss per optimizer step executed by the call) and with usage.md:342.
- Stop: the checkpoint is written at the boundary before any bracketing evaluation, skipped when the
  step's periodic one holds the state; `stop_checkpointed` is claimed only for a file that holds it.
- Energy meter: the unit table (nJ, uJ, µJ, mJ, J), NULL samples / deltas / names / units, non-positive
  deltas skipped, `tokens > 0` and `steps > 0 && step_seconds > 0` guards — no division by zero on a
  zero-step run. `header.batch` counts rows, which are tokens for a token model, so the per-token divisor
  is right.
- Runtime screen: the three formulas (predicted ms, GFLOP/s, utilization) and every key and kind set in
  `FillRuntimeScreen` / `FillEnergyRows` against `kRuntimeRows` (`source/statistics/screens.h:354-439`).
- `ScanPhases` (`step_timings.h:41-59`) names all five loss-forward opcodes and all six clip / step
  opcodes of `source/plan/instruction.h`.
- The raw-text feeder sets both fields of `IngestOptions`; there is no third for the compiler to differ on.

## Performance (algorithmic)

- `runtime/profiler/runtime_screen.cc:21-22`: `MeasurePlanWork` decodes (copies) the train and step
  instruction arrays out of the plan again; the engine already holds both. Once per run — a few MB of
  transient copy on a large plan. Measure: peak RSS around the call. Negligible.
- `runtime/host/update_main.cc:373-378` (`LoadRawText`): the corpus is read into a `vector<uint8_t>`,
  then copied into a `std::string` — one avoidable full copy, 2x the text at its peak. Measure: peak RSS
  on a multi-GB `.txt`.
- Nothing in the slice sits inside the step: built without `SEEML_STEP_TIMING` the profiler hooks are
  the bare calls (`step_timings.h:98-100`, `:114-116`), and the energy meter samples twice per run.

## Tests that cannot fail / coverage holes

- Flag parsing: `test/system/runner_disk_mode.sh` covers an unknown flag, a repeat and `--resume` without
  `--checkpoint`; `runner_stop_test.py:268-276` covers `--threads` 0, x and 5000. No test gives any other
  numeric flag an out-of-range, overflowing or empty value: S08b-1, -2, -3 and -7 are outside what runs.
- Signals: `runner_stop_test.py` signals after the first or second step line. A signal before the first
  step, in the last step or the closing evaluation (S08b-5), and a second signal (S08b-6) are never sent.
- Exit 4: a grep of `test/` for an assertion of exit 4 on a built runner found none
  (`test/compiler/backend/native_emitter_test.cc:584` defers to the CI e2e job, which I did not read).
- `runner_stop_test.py:254-267`: the energy assertions accept either branch. On a CPU run they pin only
  `energy_meter.startswith("unavailable: ")`; the GPU arithmetic (joules ÷ tokens) is asserted as "> 0",
  and only where a Metal device read a counter.
- `energy_test.py:24-39` and `gpu_state_test.py:108-120` assert the shape of whatever the host returns;
  without IOReport they assert nothing about the reading path. Neither unit table (`energy.py:40`,
  `energy_meter.h:99-109`) is tested with a synthetic row: a wrong scale (uJ read as mJ) passes every test.
- `test/system/update_system_test.cc` drives the engine in-process and never runs `update_main.cc`.

## Coverage

| File | Read |
|---|---|
| `runtime/host/no_embedded_plan.cc` | FULL |
| `runtime/host/update_main.cc` | FULL (1-1396) |
| `runtime/profiler/energy_meter.h` | FULL |
| `runtime/profiler/kernel_profile.h` | FULL |
| `runtime/profiler/runtime_screen.cc` | FULL |
| `runtime/profiler/runtime_screen.h` | FULL |
| `runtime/profiler/step_timings.h` | FULL |
| `tool/seeml/energy.py` | FULL |
| `tool/seeml/gpu_state.py` | FULL |
| `test/tool/runner_stop_test.py` | FULL |
| `test/tool/energy_test.py` | FULL |
| `test/tool/gpu_state_test.py` | FULL |
| `test/system/update_system_test.cc` | PARTIAL — the 39 test names only (a grep); no test body read |

Read outside the slice, to hold the runner to its claims: `update_engine.h` (full), `update_engine.cc`
340-470, 611-1050 and 1260-1565, `gate.h` / `gate.cc`, `run_flags.h`, `recipe.h` 190-250, `checkpoint.h`,
`screen.h`, `screens.h` 340-449, `plan_work.h`, `durable.h` 150-371, `durable_io.cc` 1-175,
`test/system/runner_disk_mode.sh`, docs/usage.md (full), docs/runtime.md 180-253, SPECIFICATION §5, §11.

Not done, by the time box: the bodies of `update_system_test.cc`; a Metal run for S08b-9; the other
runner suites (`runner_text_test.py`, `ctx_kl_run_test.py`, the CI e2e job) were not opened, so the
coverage holes above are stated for this slice's tests plus `runner_disk_mode.sh` only.
