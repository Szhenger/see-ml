# S02-analysis — compiler/analysis (autodiff, rematerializer, fusers, LoRA graft/merge, RoPE table, segment mask, optimizer/schedule, attention tiling, precision, quantization, DCE, pass manager)

Tree: 46fd26c. Every product file of the slice and its three test files were read in full. To judge the
passes against what consumes them, this context was read beyond the slice:
compiler/frontend/representation/{value,operation,block,type}.{h,cc} (full),
compiler/backend/selection/instruction_lowering.cc (full), compiler/backend/allocation/arena_binder.cc:24-135
and 225-250, compiler/backend/assembly/plan_assembly.cc:1-80, compiler/driver/update_compiler.cc:540-566 and
846-1525, runtime/executor/update_kernels.h (full), runtime/executor/{normalization,activation}.cc (full),
runtime/executor/loss.cc:211-335, runtime/executor/elementwise.cc:119-150, runtime/executor/cpu_backend.cc
(the GEMM arm and every backward / optimizer dispatch arm), runtime/verifier/plan_validator.cc:296-386,
runtime/dispatcher/update_engine.cc:404-430, runtime/loader/plan_loader.cc:137-206,
compiler/frontend/topology/sema.cc:26-110, source/recipe/recipe.h:296-330 and 562-590,
docs/compiler.md:160-235. The slice's three test binaries were run from build/ (24 + 9 + 8 tests pass).

Counts: 0 HIGH, 2 MEDIUM, 1 LOW.

## Findings

### S02-analysis-1 — MEDIUM — the accumulation seed 1/G does not give "the mean over the effective batch" under the masked cross-entropy

- Where: compiler/analysis/optimization/schedule.h:38-43 (`AccumulationSeed`), compiler/analysis/calculus/autodiff.h:22-25
  and autodiff.cc:341-357 (the masked rule hands the seed to `sc_low.softmax_xent_masked_grad`), with
  runtime/executor/loss.cc:240-257 (`scale = seed / T`, T = the micro-batch's own target rows). The claim is
  repeated in docs/compiler.md:206 ("G folded gradients sum to the mean over b·G") and docs/usage.md:155.
- Claim: with `--grad-accum G` and a masked corpus (labels −1 on prompt positions; the driver turns the
  masked loss on whenever the corpus is masked, update_compiler.cc:544, and nothing refuses accumulation
  with it) each micro-batch is normalised by ITS OWN target count T_i and then by 1/G, so the step consumes
  (1/G)·Σ_i (1/T_i)·Σ_rows — a mean of per-micro-batch means. That equals the mean over the effective
  batch's target rows only when every T_i is equal. A row in a micro-batch with few targets is over-weighted
  by (ΣT_i/G)/T_i; a micro-batch with no target row still takes its 1/G share (the step shrinks). The eval
  side does the other thing: "a masked-loss plan is always scored over its target rows" (docs/runtime.md:75).
- Trigger: b = 2, G = 2, 3 classes, labels {0, −1 | 1, 2} (one target row in micro-batch 0, two in
  micro-batch 1). The lone row's gradient is 1.5× the (b = 4, G = 1) plan's, the other rows' 0.75×. With
  prompt/response SFT (ragged T_i) the ratio is unbounded: G = 8, seven micro-batches of 500 targets and one
  of 1 → that one row weighs 437× what the documented mean gives it.
- Evidence: REPRODUCED at the kernel (the two facts that compose — seed = 1/G in autodiff, scale = seed/T
  in the kernel — are READ): `out/review-2026-12-21/scratch/S02-analysis/masked_accum.cc`, built with
  `c++ -std=c++23 -O1 -I. out/review-2026-12-21/scratch/S02-analysis/masked_accum.cc build/rt_loss.o build/parallel_for.o`;
  output "largest micro/big ratio: 1.5000 (1.0 = the documented equivalence)".
- Why tests miss it: test/system/update_system_test.cc:301 `AccumulatedGradientsMatchTheLargeBatchGradient`
  uses dense labels (`i % out_dim`) and the plain cross-entropy; no test sets `masked_loss` together with
  `grad_accum_steps > 1` (the masked configs are at :1715 and :1795, the accumulating ones at :315, :1072,
  :1293).
- Invariant: G folded micro-batch gradients equal the (b·G, G = 1) plan's gradient to round-off for every
  loss the compiler accepts with accumulation — or the masked loss + accumulation pair is stated to be a
  mean of means (what a PyTorch-style `loss / G` loop also computes) and the equivalence claim is narrowed
  to the unmasked losses.

### S02-analysis-2 — MEDIUM — `--lora-seed S+1` re-uses `--lora-seed S`'s adapter matrices, shifted by one site: consecutive seeds are not independent starts

- Where: compiler/analysis/algebra/lora_grafter.cc:167 (`a_op->setAttribute("seed", spec.seed + adapter_index)`),
  consumed by compiler/backend/assembly/plan_assembly.cc:20-52 (`CounterRandn(p.seed, j)`: element j of A is
  a pure function of that one number and j). The rule is mirrored in tool/frontier_run.py:306-333
  ("the counter (seed + index) + GOLDEN * (2 j + 1)").
- Claim: the per-adapter stream is keyed by the SUM seed + index, so (S+1, i) and (S, i+1) are the same
  stream. A plan compiled with `--lora-seed 43` gives adapter i exactly the A that `--lora-seed 42` gave
  adapter i+1 (same normal draws; byte-identical when [K, r] match — every q/k/v/o site of a decoder — and
  the same draws rescaled by 1/sqrt(K) otherwise). N−1 of N adapters of the second run are not new draws.
- Trigger: any multi-seed study with consecutive seeds (42/43/44, 0/1/2 — the usual way to take "n starts"):
  the starts share all but |ΔS| of their adapter initialisations, displaced by ΔS sites, so the spread
  across such runs is not the spread across independent initialisations.
- Evidence: REPRODUCED — `out/review-2026-12-21/scratch/S02-analysis/seed_shift.cc` (LoraGrafter over six
  equal-shape sites at seeds 42 and 43, the persistent layout as BindArena derives it, then the product's
  own `SeedPersistentImage`), built with `c++ -std=c++23 -O1 -I. -DSEEML_SOURCE_DIR='"'$PWD'"' …/seed_shift.cc
  build/{sir_type,sir_value,sir_operation,sir_block,lora_grafter,logger,plan_assembly,arena_binder,parallel_for}.o`:
  "5 of 6 adapters of the seed-43 run start from a matrix of the seed-42 run", each pair BYTE-IDENTICAL.
- Why tests miss it: test/compiler/analysis/update_passes_test.cc:153-156 asserts the derivation itself
  (seed 7 → adapter 0 gets 7, adapter 1 gets 8) as "seeds diverge"; no test compares two seeds' images.
- Invariant: distinct (seed, adapter) pairs draw from distinct streams — the per-adapter key must be an
  injective mix of the two (e.g. a splitmix of the seed combined with the index), not their sum. The Python
  mirror (tool/frontier_run.py `seeml_lora_a`) and its checkpoint check must move with it.

### S02-analysis-3 — LOW — a LoRA scale of +0 lowers as "alpha unset" (1.0) for training and as 0 for the merge

- Where: compiler/analysis/algebra/lora_grafter.cc:202 (`if (scale != 1.0f) setAttribute("alpha", scale)`),
  autodiff.cc:80-95 (copied to both adjoint products), merge_builder.cc:58 (`gemm_acc` alpha = scale), with
  compiler/backend/selection/instruction_lowering.cc:178-186 (`ins.imm = F32Bits(alpha)`, and
  source/plan/instruction.h:670 reads imm 0 as 1.0).
- Claim: nothing in the slice refuses `spec_.Scale() == 0.0f`. The training, backward and eval GEMMs then
  carry imm 0 = alpha 1.0, while the merge's accumulating GEMM carries alpha 0 in in[3] (the validator
  admits any finite value there): the plan trains and gates C + 1·(X@A)@B and commits Δ = 0.
- Trigger: a config built in code with `lora.alpha = 1e-45f`, rank ≥ 2 (alpha / r rounds to +0). The driver's
  rule is `lora.alpha > 0` (update_compiler.cc:280) and `ConfigViolation` holds no alpha bound; the recipe /
  command line cannot reach it (recipe.h:319-321 refuses a subnormal text), so this is the library path only.
- Evidence: READ. Tests miss it: no test compiles a subnormal alpha.
- Invariant: the scale that reaches the grafter is a normal nonzero float (refuse otherwise), since imm 0
  is the encoding of "no alpha".

### Checked and found sound (so the next reader need not redo it)

- Every VJP rule's wiring (operand order, attributes carried) against the lowering and the CPU dispatch:
  matmul (alpha on both adjoint products), add, add_bias/reduce_rows, relu/gelu/silu, mul, layer_norm,
  rms_norm, rope (+table), attention cached (dv, dp, softmax_rows_grad, dq, dk) and tiled (dq before dk, the
  stats row), scale, softmax_xent, masked, mse, kl_distill, ctx_kl. The kernels' formulas for both norms
  (with eps inside the cached rstd), the three activations and the xent / mse / KL backwards were derived by
  hand and agree. Fan-out (x+x, x*x, x@x, a tied adapter's two sites) sums correctly.
- Secondary results (`.probs`, `.rstd`, `.mean`) cannot be consumed by a model op (ValueResolver binds
  result 0 only), so the sweep's `GradOf(result(0))` test (autodiff.cc:496) drops nothing reachable, and no
  operand that needs a gradient is silently skipped in a parser-built graph (trainables are LoRA A/B only,
  update_compiler.cc:1030-1033). Two trainables can share one gradient value only through a hand-built
  `add(p1, p2)`; LoRA parameters are reached through matmuls, whose adjoints are fresh values.
- The relaxed bit on an addend-form frozen GEMM (precision.cc:9-13 flags it): the CPU (cpu_backend.cc:326-357)
  and Metal (metal_backend.mm:1674) relaxed paths both take the addend; alpha never rides a relaxed GEMM.
- Epilogue fusion on narrow weights: bias refused for int8 only, activation for none — matches the
  validator's per-opcode flag masks (plan_validator.cc:327-334) and the kernels (GemmNNBF16 takes bias+act,
  GemmNNQ8 act only). The orphans a fuser leaves in the block until DCE cannot be re-matched by a later
  fuser (use counts and operand counts exclude them).
- The fusers' move-a-read rules: addend (no in-place op strictly between GEMM and add, addend_fuser.cc:84),
  chain (no `sc_mem.param` operand, none rewritten in place, chain_fuser.cc:109-118). The arena binder never
  places a result on an operand of the same op (arena_binder.cc:101-103, strict `<`), so a folded GEMM's
  output cannot overlap its inputs and a fused map's stages cannot overwrite a later stage's operand. No
  chain or fold can straddle the forward / backward boundary (a forward value's sole reader is never a
  backward stage op), so the eval program — the primal prefix — lowers the same fused shapes.
- Rematerializer: every non-primal reader lies after the last primal op, copies are non-primal readers (a
  producer's copy lands before its consumer's), and the only in-place writer ahead of a copy is
  `attn_dq_tiled` (the stats row), which no recomputable op reads. That last point is by enumeration: the
  pass moves reads later and does not consult effects.h, whose header names only three passes that must.
  The midpoint positions (rematerializer.cc:159) cannot mis-order a real model: a nest deeper than ~45
  copies in one slot is needed, and residual adds over a GEMM branch are declined (cost ≥ gain).
- Schedule: `VerifySchedule` (warmup < budget, floor in [0, 1], a zero floor asked for twice) agrees with the
  runtime's `EffectiveLr` (1-indexed step; step = warmup runs at the full rate, step = horizon at the
  floor) and with the run-flag and engine refusals; no off-by-one found.
- Optimizer emission (sorted by id; every fold before any step; global clip: all norms, all scales, the
  steps, then the zero) agrees with the driver's grad/step split predicate; effects.h's operand masks agree
  with the kernels (the fused clip never writes g).
- DCE's private use counts match the IR's multiset use-lists (one entry per operand slot).
- Derived value ids (`.lora_*`, `.d<N>`, `.grad_acc<N>`, `.remat`, `segment_starts`, `grad_sqnorm`,
  `rope_table.*`) are refused as model names by sema, so no pass can collide with a model's own id; odd
  RoPE head widths are refused there too.
- Unordered containers in the slice are looked up, never iterated into the program (the optimizer sorts the
  gradient map by id); the quantization sweep's chunk indices stay below kMaxParallelChunks by construction.

## Performance (algorithmic)

- compiler/analysis/statistics/quantization.cc:66-93 — `SelectQuantizedWeights` sweeps every eligible frozen
  weight again for max|w| and finiteness, although the ingress sweep (`SweepWeights`,
  compiler/frontend/ingressor/model_reader.h:52-73) has already proven every element finite and recorded
  each tensor's min and max, from which max|w| = max(−min, max) is the same float. Under `--quantize-base`
  that is one more memory-bound pass over the whole base model (≈540 MB for a 135 M-parameter model), ahead
  of the binder's per-column scale pass and the pack. Expected win: one of the model-sized passes of the
  compile; measure with the compile report's `merge-and-review` phase time on a `--quantize-base` compile.
- compiler/analysis/calculus/autodiff.cc:37-51 with addend_fuser.cc:17-26 — the fan-out sum onto a residual
  stream's adjoint whose second operand is a norm backward (`add(d, rms_norm_grad(...))`, one per residual
  branch, two per decoder block) is no GEMM, so it stays a standalone kAddEW: an activation-sized read of
  two tensors and write of a third per branch per step. The E10 fold removed exactly this pass for the
  LoRA sums; a norm-backward with an addend would remove these. Expected win: 2·L activation-sized passes
  and dispatches per step (60 on a 30-layer decoder) — small beside the GEMMs; measure by the kAddEW count
  and share in a plan dump / seeml-plan-probe before deciding it is worth an opcode form.
- compiler/analysis/calculus/autodiff.cc:327-428 with :37-51 — under a composite loss (`xent+kl`,
  `xent+ctx-kl`; update_compiler.cc:902-916) each loss rule emits its own [N, C] dlogits and the fan-out
  rule then adds them: two logits-sized transients plus the sum, and one extra logits-sized pass per step,
  where one buffer written by the first backward and accumulated into by the second would do. Neither
  operand is a GEMM and the sum has no elementwise neighbour, so no fuser touches it. At 512 tokens × a
  49,152-class head a logits tensor is ~100 MB: expected win ≈ two such transients off the backward's peak
  and one 100 MB read-read-write per step. Measure: the report's arena size for `--loss xent+ctx-kl`
  against `--loss ctx-kl`, and the kAddEW whose out[0] is N·C in a plan dump.
- compiler/analysis/calculus/rematerializer.cc:145-158 — per recomputed op, a linear `find_if` over the block
  for the anchor and then `insertOpsAfter` (a second linear search plus a vector insert that shifts the
  tail): O(ops × recomputed). Likewise epilogue_fuser.cc:25-32 (`OpPrecedes` per candidate bias) and
  lora_grafter.cc:217 (`insertOpsAfter` per site). Compile-time only, thousands of ops: negligible today;
  a position index would make each linear. Measure with the per-pass `ms` the PassManager already records.

## Tests that cannot fail / coverage holes

The three slice test files were read in full; other suites were checked by grep for the named configuration.

- test/compiler/analysis/update_passes_test.cc:153-156 pins `seed + adapter_index` as the intended rule
  (S02-analysis-2): it would fail on the fix, not on the defect.
- No test combines `masked_loss` with `grad_accum_steps > 1` (S02-analysis-1).
- The slice's own autodiff tests assert STRUCTURE only (op counts; `AccumulatesFanOutGradients`, :321-359,
  passes if any result id contains ".grad_acc" — the sum's operands are never looked at). A wrong rule is
  caught only by test/system/update_system_test.cc's finite-difference family. That family has no tied
  weight: the one numeric test over `MakeTiedMlp` (:1865-1883) compares the addend-fused plan with the
  unfused one, and both would share an error in the shared adapter's gradient sum (the fan-out add of two
  parameter gradients). `TiedWeightMaterializesOnce` (driver test :200) is structural.
- `GemmEpilogueFuser.NeverRewiresProtectedValues` (update_passes_test.cc:650-661) asserts only that the
  activation op is not in `fused_away` and that the block verifies; it never checks that the consumer still
  reads `z`. A fuser that rewired a protected value's readers onto C while keeping its op passes.
- No unit test of GemmAddendFuser, Rematerializer, RopeTableHoister, SegmentMasker, AssignRelaxedPrecision
  or VerifySchedule in the slice's files; ElementwiseChainFuser has one (the in-place-rewrite refusal).
  Their legality rules are exercised end to end only ("…ChangesNoTrainingBits",
  "RematerializationChangesNoBits", the driver's schedule and relaxed-bit tests), i.e. on the shapes the
  fixture models produce: the addend fuser's refusals (an in-place op between GEMM and add; a narrow
  weight; a protected GEMM result), the chain fuser's caps (four stages, two other operands, two
  immediates, `run_is_right`) and the rematerializer's decline rule have no test that isolates them.
- OptimizerSynthesizer unit tests cover AdamW / SGD emission only; accumulation, the three clip forms and
  int8 moments are covered by driver tests (the split, the global clip's order), not here.
- test/compiler/analysis/statistics_test.cc has no case for the teacher exclusion (`t::`), for a
  `sc_low.matmul_nt` reader, or for a weight absent from `weight_sources`: a review that selected teacher
  weights would pass this file (not found elsewhere by name-grep; not chased further).

## Coverage

| File | Read |
|---|---|
| compiler/analysis/algebra/addend_fuser.cc, .h | FULL |
| compiler/analysis/algebra/chain_fuser.cc, .h | FULL |
| compiler/analysis/algebra/epilogue_fuser.cc, .h | FULL |
| compiler/analysis/algebra/lora_grafter.cc, .h | FULL |
| compiler/analysis/algebra/merge_builder.cc, .h | FULL |
| compiler/analysis/algebra/rope_table.cc, .h | FULL |
| compiler/analysis/algebra/segment_mask.cc, .h | FULL |
| compiler/analysis/calculus/autodiff.cc, .h | FULL |
| compiler/analysis/calculus/rematerializer.cc, .h | FULL |
| compiler/analysis/effects.h | FULL |
| compiler/analysis/optimization/optimizer.cc, .h | FULL |
| compiler/analysis/optimization/schedule.cc, .h | FULL |
| compiler/analysis/pass_manager.cc, .h | FULL |
| compiler/analysis/statistics/attention_tiling.cc, .h | FULL |
| compiler/analysis/statistics/precision.cc, .h | FULL |
| compiler/analysis/statistics/quantization.cc, .h | FULL |
| compiler/analysis/topology/dce.cc, .h | FULL |
| compiler/analysis/update_passes.h | FULL |
| test/compiler/analysis/pass_manager_test.cc | FULL |
| test/compiler/analysis/statistics_test.cc | FULL |
| test/compiler/analysis/update_passes_test.cc | FULL |

Totals: 37 of 37 files FULL (34 product, 3 test), 0 PARTIAL, 0 NOT READ. Tests outside the slice
(update_system_test.cc, update_compiler_test.cc, kernels_test.cc) were sampled by grep and short excerpts only.

Not verified (said so rather than implied): the Metal kernels behind the rules (only the CPU reference was
compared); the end-to-end form of S02-analysis-1 (reproduced at the kernel, composed by reading); a
finite-difference check of a tied adapter's gradient (derived by reading, not run).
