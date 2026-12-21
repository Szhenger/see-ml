# S08a-engine — runtime/dispatcher/update_engine.{h,cc}

Tree 46fd26c. Both product files read in full. Read besides the slice, as far as the engine's state
machine depends on them: runtime/gating/gate.{h,cc}, runtime/pipeline/batch_pipeline.{h,cc},
runtime/pipeline/dataset.h and dataset.cc:585-745 (FillBatch, EnableShuffle, RestoreServingPos,
SkipServed, Reshuffle), runtime/storage/checkpoint.cc, runtime/executor/backend.h,
cpu_backend.cc:600-662, update_kernels.h:228-282, runtime/loader/plan_loader.cc:389-426
(AllocateArena), runtime/loader/contract.cc:270-450, runtime/host/update_main.cc:484-532, 590-612,
640-760, 885-960, 1215-1396 (how the runner parses its flags and drives Train),
source/recipe/run_flags.h, docs/runtime.md, docs/usage.md:300-370, and SPECIFICATION.md by grep
(§10 runtime map, §11 on-device contract: "bitwise-identical resume", "Exit codes are the
orchestration API").

Scratch, all under out/review-2026-12-21/scratch/S08a-engine/ (README.txt there lists it):
`repro.cc` (cases R1 R1b R2 R3 R4 R6 R7 R8), `sweep.cc`, `killsweep.cc`, `mkfiles.cc`,
`build_repro.sh <name>` (compiles one file and links it against build/*.o, read-only), the logs named
below, and `runner/` (inputs and logs of the runs through the built `build/seeml-model-update`).
From the worktree root: `sh out/review-2026-12-21/scratch/S08a-engine/build_repro.sh repro`, then
`out/review-2026-12-21/scratch/S08a-engine/repro out/review-2026-12-21/scratch/S08a-engine R1`
(first argument: where checkpoints are written; second: one case).

Counts: 0 HIGH, 1 MEDIUM, 6 LOW. The slice's central claim — a run stopped or killed and resumed with
no step count ends on the uninterrupted run's bits and gate — held under every input tried (see
"What held").

## Findings

### S08a-engine-1 — MEDIUM — the checkpoint of a call's last step never learns that step's score: a continued run forgets the best state the first leg found (and committed)
- runtime/dispatcher/update_engine.cc:909 (`s + 1 < start + steps`), :923-931 (the periodic checkpoint),
  :943-956 (CloseValidation), :761 (OpenValidation takes no snapshot when the gate already has a best).
- Claim: the periodic evaluation of a step on the cadence is skipped when the step is the CALL's last,
  on the word that the bracketing evaluation scores it; but that step's periodic checkpoint is written
  inside the loop, before the bracketing evaluation, so the file carries the last state with the gate as
  of the PREVIOUS evaluation — not the last step's score, not the best snapshot CloseValidation takes
  from it, not its stale count. A resume starts at the next step, finds `gate_.has_best` and never
  scores the state it starts from. The run's best state is then chosen over a set that excludes the
  very state the first leg ended on.
- Trigger, through the built runner (runner/runner.log; commands in scratch README.txt): a constant-
  schedule plan of the suite's overfit fixture, `build/seeml-model-update … --eval-every 2 --steps 6
  --checkpoint c --checkpoint-every 2`, then the same line with `--resume`.
  Leg 1: "best state at step 6 (validation loss 0.826423)", accepted, committed.
  Leg 2: "step 8 validation loss 0.827675 (best 0.827675 at step 8)" — the gate came back holding step
  4's 0.849566 — then "best state at step 8 (validation loss 0.827675)", accepted, committed.
  One `--steps 12` run: best state at step 6, 0.826423. The continuation ships a state worse than one
  the run had already evaluated and committed. Needs two things: the leg's last step is its best (the
  usual shape when one decides to train further), and it falls on a checkpoint step
  (`--checkpoint-every` divides `--steps`); the evaluation cadence does not matter. Nothing in the
  runner refuses or alters a `--resume --steps N` of a finished run (update_main.cc:590-612, 640-745,
  897-917 read for it).
- Trigger, API (R1): `Train(d, 6, {horizon_steps = 12, eval_every = 2, checkpoint_every = 2})` then
  `Train(d, 0, {resume = true})`, against the uninterrupted `Train(d, 12)`. Cut at 2, 4, 8 or 10 the
  two-leg run commits the uninterrupted run's state (best_step 6); cut at 6 it commits best_step 8,
  0.827674508 against 0.826422691, a different persistent segment. This is the use update_engine.h:85
  names ("train the first k steps of a longer schedule deliberately") under :77-80 ("bit-identical to
  an uninterrupted one") and SPECIFICATION.md:521-522 ("bitwise-identical resume"): the trained bits
  are, the committed state is not. By the same skip the patience count is one evaluation short (READ,
  not run).
- Why tests miss it: every resume-vs-uninterrupted test cuts with `should_stop` (that path writes its
  checkpoint after the last periodic evaluation and skips the bracket) or saves by hand after Train;
  UpdateEngineBest.PeriodicEvaluationChangesNoTrainingBits uses the in-loop last-step checkpoint only
  as "the last state, saved before the restore". No test resumes a completed call's last-step
  checkpoint with tracking on (`horizon_steps` appears only in the refusal test,
  update_engine_test.cc:2394-2399).
- Evidence: REPRODUCED — through the runner (runner/runner.log) and at the API (repro.cc R1, R1b;
  R1.log, R1b.log).
- Invariant: the steps the gate scores are a function of the run (global step, eval_every), never of
  where a call ends, and a checkpoint carries every verdict reached at or before its step. (Score the
  last step inside the loop before its checkpoint and let the bracket reuse it, or rewrite the
  checkpoint after CloseValidation.) A second Train call in one process is right: the gate in memory
  has the bracket's snapshot.

### S08a-engine-2 — LOW — a Train that fails after a successful resume leaves the engine and the feeder at the checkpoint
- runtime/dispatcher/update_engine.cc:998-1002 (ResumeIfAsked, then DecideStepsAndHorizon), :1022-1024.
- Claim: only refusals raised inside `ResumeFromCheckpoint` are rolled back (:657-667). A failure after
  it — `DecideStepsAndHorizon`'s horizon and warmup refusals (:698, :710), `OpenValidation`'s
  evaluation — returns with the persistent segment, `step_`, `horizon_`, the gate, the windows and the
  dataset cursor already at the checkpoint, although :646-648 says "the refusal is the call's only
  effect".
- Trigger (R2): cosine plan with warmup 4, checkpoint at step 1, `Train(d, 3, {resume = true})` →
  "the run's horizon (4 steps) does not exceed the plan's compiled warmup"; afterwards `engine.step()`
  is 1 (was 0), `horizon()` 4 (was the plan's 1000), the segment changed, the feeder cursor 4 (was 0).
  The runner exits 1 on the error, so only an in-process caller sees it.
- Why tests miss it: UpdateEngineLr.AHorizonInsideTheCompiledWarmupIsRefused checks the message only;
  UpdateEngineCheckpointInput.AStrictResumeRefusesAndLeavesTheFile covers refusals inside
  ResumeFromCheckpoint.
- Evidence: REPRODUCED — repro.cc R2; R2.log.
- Invariant: a Train that returns an error before its first step leaves engine and feeder as it found
  them.

### S08a-engine-3 — LOW — a failed evaluation restores the serving position under a live feeder, whose destructor then overwrites it
- runtime/dispatcher/update_engine.cc:536-539 (with runtime/pipeline/batch_pipeline.cc:21-38).
- Claim: on the error return inside the evaluation loop, `data.RestoreServingPos(entry_pos)` runs while
  the `BatchPipeline feeder` declared at :532 is alive — its thread may be inside `Dataset::FillBatch`
  staging the next batch (unsynchronised writes to `cursor_`, `epoch_`, `order_`: a data race) — and the
  `return` then destroys the feeder, whose destructor joins and runs
  `if (full_) data_.RestoreServingPos(stage_start_)`, overwriting the position just restored. The dataset
  is left "after the batches consumed". The success path (:597) restores after the feeder's scope and is
  right; at one thread there is no feeder thread and the error path is right too.
- Trigger: any `Execute(eval_program_)` failure at more than one thread. The CPU backend cannot fail an
  eval program (its only refusals are optimizer instructions, cpu_backend.cc:603-658); on Metal a
  `Flush` that refuses a command buffer does. `Evaluate(train_set)` between two Train calls then
  continues training from a shifted batch sequence. (The same rule — the engine thread touches a
  dataset only while no feeder is live on it — is what `TrainOptions::validation == &data` with
  `eval_every > 0` breaks: the periodic evaluation rewinds the dataset the training feeder is staging
  from. Nothing refuses it; no product caller passes one set as both. READ.)
- Why tests miss it: no dispatcher test makes an eval execution fail or reads SaveServingPos after an
  evaluation (0 hits for SaveServingPos / RestoreServingPos in both test files).
- Evidence: REPRODUCED at the pipeline level with the engine's own call order — repro.cc R4: cursor 2
  at entry, 4 after (10 threads); 2 after with SEEML_THREADS=1 (R4.log, R4-threads1.log). Through the
  engine it is READ: it needs a GPU that fails.
- Invariant: every exit of EvaluateMetricsImpl leaves `data.SaveServingPos()` as at entry, at any
  thread count.

### S08a-engine-4 — LOW — `--loss-log` with a very large step count aborts the runner (exit 134)
- runtime/dispatcher/update_engine.cc:796.
- Claim: `report->loss_curve.reserve(steps)` reserves the REQUESTED step count (4 bytes each) before a
  step runs; `std::length_error` / `std::bad_alloc` leave `Train` (std::expected everywhere else), and
  the runner's `main` has no handler.
- Trigger, through the built runner (runner/runner-flags.log): `build/seeml-model-update …
  --steps 4611686018427387904 --loss-log huge.csv` → "libc++abi: terminating due to uncaught exception
  of type std::length_error: vector", exit 134 — outside the exit codes SPECIFICATION.md:522-526 calls
  "the orchestration API" (1 failed, 2 bad arguments). At the API (R3): 2^62 steps → length_error,
  2^46 → std::bad_alloc, both with a `should_stop` that would have ended the run at step 2. `--steps`
  is parsed with no upper bound (update_main.cc:494; run_flags.h:49 bounds it against the warmup only);
  a huge `--steps` meant to be ended by SIGINT or patience is the case.
- Why tests miss it: every recorded-curve test asks for at most 400 steps.
- Evidence: REPRODUCED — runner/runner-flags.log; repro.cc R3, R3.log.
- Invariant: no allocation proportional to a caller-supplied count before the count is bounded.

### S08a-engine-5 — LOW — gate.h and the docs say the loss windows are a fifth of the RUN; the engine sizes them by the first call
- runtime/dispatcher/update_engine.cc:795 (`windows_.Start(steps)`; its comment at :787-794 says "sized
  by its own step count"), against runtime/gating/gate.h:57-61 ("a fifth of the run … decided when the
  run starts and kept across a resume") and docs/runtime.md:77 ("a fifth of the run each").
- Claim: the two statements part when a run's first call is shorter than its horizon: the engine knows
  the horizon by then (DecideStepsAndHorizon ran) and still sizes the windows by the call. The
  checkpoint carries that size through every later leg.
- Trigger (R6, no validation set): `Train(d, 5, {horizon_steps = 40, checkpoint_every = 5})` then
  `Train(d, 0, {resume = true})`. The persistent segment equals the uninterrupted `Train(d, 40)`'s, but
  the gate weighs single steps (window 1): first/last means 0.825815678 / 2.76274623e-05 against the
  uninterrupted run's 0.542692721 / 0.000236403474 (window 8). The verdict agreed here; a
  `--min-improvement` margin or a noisy first step can flip it. API only: the runner has no horizon
  flag, and its fresh run's step count is its horizon.
- Why tests miss it: no test trains with `horizon_steps` above the step count and then reads the
  windows.
- Evidence: REPRODUCED — repro.cc R6; R6.log.
- Invariant: what the gate weighs is a function of the run, not of how the run is cut into calls
  (size the windows from the decided horizon), or gate.h and runtime.md say "of the first call".

### S08a-engine-6 — LOW — a patience above 2^32 is truncated on its way to the gate
- runtime/dispatcher/update_engine.cc:913-914 passes `options.patience` (uint64_t,
  update_engine.h:114) to `GateState::Observe(..., uint32_t patience)` (runtime/gating/gate.h:49-51);
  the checks at :805-806 and :1368 compare the full 64 bits.
- Trigger, through the built runner (runner/runner-flags.log): `--steps 24 --eval-every 1
  --patience 4294967297` ends "over 8 steps … stopped: out of patience", line for line the output of
  `--patience 1`. At the API (R7) the report still states patience 4294967297, and 4294967296 never
  stops (as 0). The flag is parsed with no upper bound (update_main.cc:521).
- Why tests miss it: every patience test uses a single-digit count; the build has no -Wconversion.
- Evidence: REPRODUCED — runner/runner-flags.log; repro.cc R7, R7.log.
- Invariant: one width for patience from flag to gate, or a refused flag.

### S08a-engine-7 — LOW — a backend switched between two Train calls writes checkpoints no backend can resume
- runtime/dispatcher/update_engine.cc:105-134 (SelectBackend resets neither `gate_` nor `binding_` and
  refuses nothing once a run has begun), :1005 (the next Train stamps the new backend into the
  binding), :725-734 (and reuses the first backend's source score and best loss), :1494.
- Claim: the comment at :1314-1318 holds that "a run that changes backend midway is neither backend's
  uninterrupted run" and the resume path refuses it by name; in one process nothing does. The second
  call's checkpoints are labelled with the new backend and carry the old backend's loss bits.
- Trigger (R8): `Train` 6 steps on the CPU with a validation set, `SelectBackend(kMetal)`, `Train` 4
  more with a checkpoint path. The checkpoint says metal and holds the CPU's source loss (bits
  3f770f5e). A resume on Metal is refused — "states a source-model validation loss of 0.965078235
  (bits 3f770f5e) but it measures 0.965078175 (bits 3f770f5d) … [backend metal]" — and a resume on the
  CPU is refused by the backend field. In the same process the gate weighs a Metal final loss against
  a CPU baseline. API only: the runner selects its backend once, before the load.
- Why tests miss it: the SelectBackend tests switch before any step or compare whole runs per backend;
  none trains, switches and trains again.
- Evidence: REPRODUCED — repro.cc R8; R8.log.
- Invariant: the backend a checkpoint names is the one that measured its stored losses: refuse
  SelectBackend once `step_ > 0` (or the gate holds a score), or reset and re-measure the gate.

### What held (checked, no finding)
- Resume bit-identity, the slice's main claim. `sweep.cc`: six token-decoder plans (constant and
  cosine+warmup schedules, G = 1/2/3, per-tensor and global clip, int8 moments, SGD, tiled attention
  with rematerialization), a ragged validation set, shuffled training across epoch boundaries: periodic
  evaluation changed no training bit (loss curve and last state), and a run stopped at each of 11 steps
  and resumed with no step count ended on the uninterrupted run's persistent segment, best step, gate
  losses and loss windows — 0 discrepancies on the CPU (sweep-cpu.log) and on Metal (sweep-metal.log).
  `killsweep.cc`: a run killed after any periodic checkpoint (the file copied as it stood) and resumed
  cold, over nine settings of eval cadence (0, 1, 2, 3, 4, auto), patience, checkpoint cadence,
  accumulation, schedule and the no-validation gate: 133 kill points, 0 discrepancies, CPU and Metal
  (killsweep-cpu.log, killsweep-metal.log), the run's own last-step checkpoint included.
- What a checkpoint must carry and does: the persistent segment (adapters, moments, accumulators —
  zero at every checkpoint, since the step program zeroes them and checkpoints follow it), `step_`
  (AdamW's timestep and the 8-bit dither's key), `horizon_` (the schedule is a pure function of header,
  step, horizon), the gate (source score, best state and scores, stale count), the loss windows, the
  run binding. The feeder position is recomputed, absolutely, from step × batch × G
  (dataset.cc:719-733). The plan has no RNG-consuming opcode. Not carried, by design: eval_every,
  patience, checkpoint_every (the resumed command line's).
- Schedule indexing: 1-based step; warmup ends at base on step W; the horizon's last step sits on the
  floor; as docs/runtime.md:53-63 states it.
- Checkpoint bounds against engine state: window ≤ 20 and the best payload's size are held by
  checkpoint.cc before the engine indexes `LossWindows::last` or copies the best state; the arena is
  written only after every check; `best_step == step_` implies the arena holds the best state on every
  path that sets it, which is what SaveCheckpoint's single-payload case relies on.
- Backend on resume: another backend is refused before anything is re-measured; SelectBackend binds
  the new backend before replacing the old; clearing relaxed bits is one-way as documented.
- Error paths: a failed Train leaves `step_` advanced and the arena possibly half-stepped with no
  latch (the comment at :863-866 is the only statement of it). The runner exits 1 and its last
  checkpoint predates the failed step, so no supported flow resumes from such a state.
- Global clip: no engine code computes a norm; the engine's part is the order (G train executions,
  then the step program once), exercised by the sweep's global-clip case.

## Performance (algorithmic)

- runtime/dispatcher/update_engine.cc:1513-1514 — `record.best_payload = gate_.best_state` copies the
  whole best state (persistent_size bytes, one allocation) into the record at every checkpoint whose
  step is not the best step, only for SaveCheckpointRecord to gather-write it and re-hash it
  (checkpoint.cc:249) although it has not changed since its snapshot; checkpoint.cc:268-271 states the
  write "costs no extra allocation or copy of the (potentially large) state". Pass a span and keep the
  hash with the snapshot. Win: one allocation, one memcpy and one hash pass over persistent_size per
  periodic checkpoint. Measure: bytes copied and hashed per checkpoint, or checkpoint wall time at a
  large persistent segment with `--checkpoint-every 1`.
- runtime/dispatcher/update_engine.cc:932-935 with :945 — a run stopped by patience has just scored its
  last state in the periodic evaluation; CloseValidation scores the identical state again (the runner
  log above shows it: 8 steps, 8 periodic evaluations, then the bracket on step 8). Win: one full
  validation pass per patience-stopped run. Measure: passes run against `report.evaluations + 2`, or
  `report.eval_seconds`.
- runtime/dispatcher/update_engine.cc:649-656 and :1415 with checkpoint.cc:299 — a resume holds, at its
  peak, the arena's segment, `held_segment`, `held_gate.best_state`, the loader's `payload` temporary,
  the record's best payload and RemeasureGate's `held`: up to six images of the persistent segment.
  One-off, but it is the update's memory peak on a plan with a large trainable set. Measure: peak RSS
  of a resume against a fresh run.
- The step loop itself (RunSteps :828-936, ExecuteRange :365-402) allocates nothing per step: the
  feeder's two staging buffers are sized once, error strings are built only on failure, `EffectiveLr`
  is one cosine per range, and the per-row eval tail is O(1) per row unless a probability is below the
  floor. The staged-to-slot copy in NextBatch is the price of staging during the step. Nothing to
  report there.

## Tests that cannot fail / coverage holes

- The gate state of a completed call's in-loop last-step checkpoint (finding 1) is asserted nowhere: a
  defect in what that file's gate carries passes both suites.
- No fixture can make a backend fail an eval or merge program (no ExecutorBackend fake in either file;
  "failed at instruction" / "failed to complete" are asserted nowhere under test/). Unexecuted, or
  executed with no assertion on the state left behind: ExecuteRange's Flush failure (:398-400),
  EvaluateMetricsImpl's error return (:536-539, finding 3), RemeasureGate's restore-on-error
  (:1425-1428, :1434-1437), the error returns of OpenValidation / CloseValidation, and ResumeIfAsked's
  rollback when the refusal is an evaluation error.
- The engine's own non-finite-loss abort (:891-894): no test under test/ asserts its message
  ("became non-finite", "aborting the update": 0 hits). The one poison test
  (test/system/update_system_test.cc:1485-1510) compiles with clip_norm 1.0 and accepts "not finite"
  OR "non-finite", so the kernel's clip refusal satisfies it; deleting the loss guard would very likely
  fail nothing (PLAUSIBLE: checked by grep, not by removing the guard).
- The state after a refused Train is asserted only for refusals raised inside ResumeFromCheckpoint
  (finding 2).
- The Metal halves skip silently where no device exists (update_engine_test.cc:1159, :1559-1560
  `continue`): on such a host those branches pass without running and the suite says nothing.
- UpdateEngineBest.PeriodicEvaluationChangesNoTrainingBits and the engine suite's resume tests run one
  MLP on the CPU. The decoder / accumulation / clip / Metal cases are not in this suite (a token-decoder
  resume is in test/system/update_system_test.cc:1001-1046, a runner stop-and-resume on both backends
  in test/tool/runner_stop_test.py); the sweeps above ran them and found nothing.
- Not a test hole but a missing load rule, for the S07 reviewer (cross-slice; evidence READ — a grep
  of contract.cc, plan_validator.cc, plan_loader.cc and source/contract/plan_contract.h for
  `persistent_size`, no forged plan was run): the engine evaluates between steps on "the eval program
  writes transients only, and the train program writes every transient it reads" (:903-904, and
  RemeasureGate's premise at :1403-1411). Load refuses optimizer-step opcodes in the eval and merge
  programs (runtime/loader/contract.cc:298-310, whose comment says "on the word"); no rule keeps any
  other eval or merge write out of the persistent segment (`persistent_size` is consulted only at
  contract.cc:316 and plan_contract.h:115, 216-223). A plan that breaks it would have every periodic
  evaluation move the training state.

## Coverage

| File | Read |
|---|---|
| runtime/dispatcher/update_engine.h | FULL (1-558) |
| runtime/dispatcher/update_engine.cc | FULL (1-1565) |
| test/runtime/dispatcher/update_engine_test.cc | PARTIAL — sampled: 1-135, 582-626, 852-870, 1150-1220, 1474-1483, 1546-1566, 2246-2300, 2440-2543, 2875-2925; the index of all TEST names; targeted greps for each suspicion above |
| test/runtime/dispatcher/engine_test.cc | NOT READ beyond the index of TEST names and targeted greps (it holds the loader / contract / relaxed-permit suites; one Train-boundary test at :852) |
