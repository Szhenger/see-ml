# S04-driver — findings (review 2026-12-21, tree 46fd26c)

Slice: compiler/driver/{update_compiler,contract,statistics}.{cc,h}, tool/seeml_update_compile.cc, their tests
and golden screens. The review was time-boxed: every PRODUCT file was read in full; of the tests only
cli_exit_codes_test.py was read in full, the rest were grepped for specific suspicions (see Coverage).

Reference files read to hold the slice against (not part of it): source/recipe/recipe.h, recipe_file.h,
source/plan/config.h, source/plan/schema.h:120-453, source/contract/{plan_contract,bounds,split}.h,
compiler/frontend/tokenization/corpus_ingress.{h,cc}, compiler/frontend/topology/sema.h and sema.cc:440-838,
compiler/analysis/optimization/schedule.{h,cc}, compiler/analysis/statistics/precision.{h,cc},
runtime/loader/{contract.h,contract.cc,plan_loader.cc}.

Reproductions ran the tree's own build (build/seeml-update-compile, built from this commit) on
test/fixtures/golden/mlp.smf, every output under out/review-2026-12-21/scratch/S04-driver/ (`<name>.err`,
`<name>.report.json`, `pkg_<name>/`).

## Findings

No HIGH and no MEDIUM. Five LOW. No input was found that the driver compiles into a plan the device's load
contract refuses, and no memory-unsafe or wrong-result path was found in the slice.

### S04-driver-1 — LOW — flag contradictions held only by the driver exit 1 after the model is read, not 2 before
- Where: tool/seeml_update_compile.cc:90-95 (the banner: "2 a bad command line (… a recipe field outside its
  bound … or flags that contradict each other), refused before any model is read") and :494-587 (ParseArgs:
  recipe::Apply is the only cross-field check before LoadModels). The rules live in
  compiler/driver/update_compiler.cc:300 (a distillation loss with no teacher), :313-341 (the --adapter-only
  contradictions), :544-549 (--masked-loss with a loss that is not xent), :604-612 (--segment-mask on with a
  ctx-kl loss) and compiler/analysis/optimization/schedule.cc:31 (a zero cosine floor without allow_zero_lr);
  source/recipe/recipe.h:473-557 (Apply's cross-field rules) states none of them.
- Claim: each of these is decided by the command line alone, yet is refused only inside
  UpdateCompiler::Compile — after LoadSmfMany has read and hashed the model and ReadExportReport has run — and
  main() maps every compile refusal to exit 1, the code the contract gives to failed work.
- Triggering input, each REPRODUCED with exit 1 and an `UpdateCompiler:` message:
  `--min-lr-factor 0`; `--loss kl` (no --teacher); `--adapter-only --quantize-base`;
  `--adapter-only --precision certified-bf16`; `--adapter-only --validation-scores plan`;
  `--masked-loss --loss mse`. Controls: `--quantize-base --bf16-base` and `--gemm-tiles 6,8` exit 2.
- Why tests miss it: test/tool/cli_exit_codes_test.py:64-79 lists only contradictions that Apply or
  RefuseLeftovers hold; its exit-1 list (:86-94) is unreadable inputs only.
- Evidence: REPRODUCED — `build/seeml-update-compile --source test/fixtures/golden/mlp.smf --out <scratch>/pkg
  <flags>`; stderr in scratch/S04-driver/{minlr0,kl_noteacher,ao_q8,ao_bf16,ao_plan,masked_mse}.err.
- Invariant: a refusal that is a function of the command line alone is exit 2 and precedes any input read (or
  the banner names the contradictions that are the compile's and exit 1).

### S04-driver-2 — LOW — a permission the compile did not use still moves the recipe hash and the plan hash
- Where: compiler/driver/update_compiler.cc:1905-1928 (the resolved recipe: "Two requests that resolve to the
  same plan share a hash; a plan's bytes depend on what it is, not on how it was asked for") with
  source/recipe/recipe.h:657 (`allow_zero_lr` printed as given) and :536-539 (the knob is refused only under
  the constant schedule).
- Claim: `--allow-zero-lr` with a nonzero floor changes nothing the plan runs, is accepted silently, and is
  not resolved away, so the same program gets another recipe hash, and — through the metadata section — another
  plan hash (the identity checkpoints bind to).
- Triggering input: `--allow-zero-lr` against no flag at all. REPRODUCED: recipe_hash be7898c0365d960c vs
  17980f0fb3d8a2b5, plan_hash c510e2c3f421484a vs c2a07ca74dac9c62, the first 2000 bytes after the header
  byte-identical. Control: `--validation-scores plan` on the same f32 plan IS resolved (both hashes equal).
- Why tests miss it: update_compiler_test.cc names allow_zero_lr once (:952), in a zero-floor case; no test
  compares the hashes of a request with and without the unused permission.
- Evidence: REPRODUCED — scratch/S04-driver/{base,azl,valplan}.report.json.
- Invariant: the resolved recipe writes allow_zero_lr only when min_lr_factor is 0 (or Apply refuses the
  knob when the floor is nonzero, as it refuses the cosine knobs under `const`).

### S04-driver-3 — LOW — the ledger's "rematerialize" line can never say "nothing recomputed"
- Where: compiler/driver/update_compiler.cc:1872-1873 (`{"rematerialize", …, "nothing recomputed", remat_on}`)
  against :1840-1843 ("a pass that rewrote nothing says so … `did` is that pass's own count").
- Claim: the line exists only when the pass ran, which is exactly when remat_on is true, so `did` is always
  true and the idle text is dead; a forced rematerialization that recomputes nothing writes the reason of a
  rewrite into the plan's metadata. Every other row keys on its pass's count.
- Triggering input: `--remat on` on mlp.smf. REPRODUCED: the analysis screen says "rematerialization: on,
  0 value(s) recomputed, 0 B saved" and the ledger row of the same report says "rematerialize … why: same
  opcode over the same operands".
- Why tests miss it: no test under test/ names "nothing recomputed" (grep).
- Evidence: REPRODUCED — scratch/S04-driver/remat_on.report.json.
- Invariant: `did` for rematerialize is `remat.recomputed_values > 0`.

### S04-driver-4 — LOW — the corpus rows of the frontend screen are zero for grad_accum_steps = 0 (library path)
- Where: compiler/driver/update_compiler.cc:431 (`static_cast<uint64_t>(batch) * config_.grad_accum_steps`)
  against :1052 (`accum = std::max<uint32_t>(1, config_.grad_accum_steps)`) and source/recipe/recipe.h:571-575
  ("0 and 1 both mean one micro-batch").
- Claim: a config built in code with grad_accum_steps = 0 — admitted by ConfigViolation and compiled as one
  micro-batch — hands IngestCorpus rows_per_step = 0, so corpus_ingress.cc:96-114 reports batches_per_epoch 0
  and epochs_covered 0 for a plan that steps through the corpus normally.
- Triggering input: UpdateConfig{.grad_accum_steps = 0, .data_path = any .sds}. The CLI cannot reach it
  (grad_accum is held to [1, 65536]).
- Why tests miss it: no test under test/compiler/driver sets grad_accum_steps = 0 (grep).
- Evidence: READ. (The same rows at grad_accum 2 with a split were checked by hand and are right: 5 records,
  batch 4, 2 held out → 0.375 batches per epoch, 26.67 epochs over 10 steps; scratch/…/data.report.json.)
- Invariant: every consumer of the accumulation count reads the resolved `accum`, as the header does.

### S04-driver-5 — LOW — a teacher handed to a loss that takes none is swept and reported, not refused (library path)
- Where: compiler/driver/update_compiler.cc:369-371 (the teacher's weights swept whenever one is given),
  :683-684 (`top.has_teacher = teacher != nullptr`, the frontend screen's teacher_ops row) against :405-413
  (topology and the graph use the teacher only when the loss wants one) and update_compiler.h:189 ("`teacher`
  may be null; it is required for kKLDistill / kXEntPlusKL").
- Claim: Compile(source, &teacher) under xent or mse compiles a plan with no teacher in it while the frontend
  screen states the teacher's op count, and a non-finite teacher weight refuses a compile that never reads the
  teacher; the recipe path refuses the same pair by name (recipe.h:507-513).
- Triggering input: UpdateConfig{.loss = kSoftmaxXEnt} with a non-null teacher. The CLI cannot reach it.
- Why tests miss it: screens_test.cc:300 checks only that the row is absent without a teacher.
- Evidence: READ.
- Invariant: the driver refuses (or ignores entirely, screen included) a teacher the loss does not take.

### Checked and found consistent
- The compile-side contract against the device's: VerifyGeneratedPlan runs PlanHeaderViolation,
  PlanMetadataViolation and DecodePlan — the device's own load, which is VerifyPlanContract, the executor
  contract, the relaxed permit, CheckSoftmaxWidths, ScanSoftTeacher and VocabBound — on every emitted plan;
  the feeder's geometry half is the shared CorpusGeometryViolation, run again in FillHeader. The value half is
  restated in HoldToModel: its token-id bound (student table, an in-plan teacher's table, the head under label
  kinds 1 and 3) names the same tables and widths as the device's min(vocab_bound, narrowest softmax, ctx-kl
  classes) for xent, kl, xent+kl, ctx-kl and xent+ctx-kl. No rule was found on one side only. Not read:
  the bodies of Dataset::ValidateClassLabels / ValidateSoftLabels (runtime/pipeline/dataset.cc).
- Numeric flag parsing (ParseU64Strict, ParseF64Strict, CheckValue, the recipe file's IsJsonNumber): negative,
  signed, hex, whitespace, non-finite, overflowing and underflowing texts are all refused by reading; `-0` is
  one zero. Duplicate flags, a flag in a value slot, and --help / --version in a value slot behave as the
  banner says. The argv bound (255) covers `taken_[256]`.
- Header and screen arithmetic: version stamping (v26 / v27 / v28), the split words set only under a drawn
  split, io + transient + persistent = arena, predicted_step_ms = FLOP / (GFLOP/s × 1e6), train_share.

## Performance (algorithmic)

- compiler/driver/statistics.cc:373-386 — FillBackend calls DetectHostArch() and
  update_rt::DescribeMetalDevice() on every Compile() that names no --target-host;
  runtime/executor/metal_backend.mm:2751-2754 creates a Metal device (MTLCreateSystemDefaultDevice) each call.
  A library user or a test suite that compiles hundreds of plans pays a GPU-framework device creation per
  compile for one screen row. Expected win: one device query per process (cache the description). Measure:
  wall time of seeml_update_compiler_test with the row computed once, on AC power.
- compiler/driver/update_compiler.cc:1299-1316 — under `--remat auto` (the default) the block and the merge
  block are walked into two vectors and plan_bound is computed before the test at :1322 that discards it when
  no memory budget is configured (the default): one O(ops) walk and two allocations per compile for nothing.
  Expected win: small, linear in ops; measure with the report's pass timings around "bind-arena".
- compiler/driver/update_compiler.cc:1661-1671 — ReportDebug scans every ParamInit for every trainable and
  builds `std::string(p->id()) + ".grad_acc"` inside the inner loop: O(P²) string constructions (P = two per
  adapter). Expected win: negligible below a few thousand adapter sites; one map from id to accumulator makes
  it linear. Measure: a profile of a compile with thousands of sites.
- compiler/driver/update_compiler.cc:1775-1794 — the five largest tensors are found by copying every bound
  value's name into a vector and sorting all of it. Expected win: O(V) with a five-element selection and no
  name copies until the end; measure as above.

## Tests that cannot fail / coverage holes

- test/tool/cli_exit_codes_test.py: the exit-2 cases are all parse-level; no case is a contradiction the driver
  holds, so S04-driver-1 passes the suite. For a refusal it asserts only that stderr is non-empty (:55-56),
  and the exit-1 cases (:86-94) never check which refusal spoke: a model that fails for an unrelated reason
  passes.
- Driver refusals whose message no file under test/ names (grep for the message's distinctive words; a test
  that asserts only `!compiled` would not show): "the selected loss requires a teacher model"
  (update_compiler.cc:300), three of the adapter-only refusals (:319 narrow base, :325 relaxed precision, :335
  a teacher), "token models must declare a seq_len" (:396), the ctx-kl refusal of a masked corpus (:484), the
  soft_k bound (:529), the FillHeader backstop "would be refused by the device" (:1604), and the Attributed
  wrapper's "unattributed diagnostic escaped a subsystem" (:62) — driver_test.cc tests WellFormedDiagnostic on
  literals (:36-51), not that Compile wraps an unattributed error.
- compiler/driver/contract.cc:183 and :192 are lower bounds only (merge ≥ one instruction per adapter, step ≥
  four per adapter): a step program that steps some trainable twice and another never passes them. No such
  plan was found; the checks would not catch one.
- Not assessed: how screens_test.cc holds the golden screens (volatile rows, regeneration); the files were not
  read.

## Coverage

| File | Read |
|---|---|
| compiler/driver/contract.cc | FULL |
| compiler/driver/contract.h | FULL |
| compiler/driver/statistics.cc | FULL |
| compiler/driver/statistics.h | FULL |
| compiler/driver/update_compiler.cc | FULL |
| compiler/driver/update_compiler.h | FULL |
| tool/seeml_update_compile.cc | FULL |
| test/tool/cli_exit_codes_test.py | FULL |
| test/compiler/driver/driver_test.cc | PARTIAL (grep only: lines 36-51, test count) |
| test/compiler/driver/screens_test.cc | PARTIAL (grep only: lines 194-200, 262-263, 300-303, 352-393) |
| test/compiler/driver/update_compiler_test.cc | PARTIAL (grep only: refusal messages, recipe_hash and allow_zero_lr lines) |
| test/fixtures/golden/screens/dec_wide.txt | NOT READ |
| test/fixtures/golden/screens/mlp.txt | NOT READ |
| test/fixtures/golden/screens/mlp_int8_accumulating.txt | NOT READ |
| test/tool/driver_shape_test.py | NOT READ |
| test/tool/function_length_test.py | NOT READ |
