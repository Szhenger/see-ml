# S02-analysis — compiler/analysis (autodiff, rematerializer, fusers, LoRA graft/merge, RoPE table, segment mask, optimizer/schedule, attention tiling, precision, quantization, DCE, pass manager)

Status: IN PROGRESS (checkpoint 2 — all product files and the three slice test files read in full; the
gradient rules, the fusers' preconditions and the schedule have been checked against the lowering, the CPU
dispatch and the kernels they depend on; a few probes and the test-hole greps are still open).

Tree: 46fd26c. Context read beyond the slice, to judge the passes against what consumes them:
compiler/frontend/representation/{value,operation,block,type}.{h,cc} (full),
compiler/backend/selection/instruction_lowering.cc (full), compiler/backend/allocation/arena_binder.cc:24-135,
compiler/driver/update_compiler.cc:846-1525, runtime/executor/update_kernels.h (full),
runtime/executor/{normalization,activation}.cc (full), runtime/executor/loss.cc:211-335,
runtime/executor/cpu_backend.cc:312-420 and its dispatch arms, runtime/verifier/plan_validator.cc:296-386,
runtime/dispatcher/update_engine.cc:404-430, runtime/loader/plan_loader.cc:137-206,
compiler/frontend/topology/sema.cc:26-110, docs/compiler.md:160-235.

## Findings

### S02-analysis-1 — MEDIUM — the accumulation seed 1/G does not give "the mean over the effective batch" under the masked cross-entropy

- Where: compiler/analysis/optimization/schedule.h:38-43 (`AccumulationSeed`), compiler/analysis/calculus/autodiff.h:22-25
  and autodiff.cc:341-357 (the masked rule hands the seed to `sc_low.softmax_xent_masked_grad`), with
  runtime/executor/loss.cc:240-257 (`scale = seed / T`, T = the micro-batch's own target rows). The claim is
  repeated in docs/compiler.md:206 ("G folded gradients sum to the mean over b·G") and docs/usage.md:155.
- Claim: with `--grad-accum G` and a masked corpus (labels −1 on prompt positions; the driver turns the
  masked loss on whenever the corpus is masked, update_compiler.cc:544, and does not refuse accumulation)
  each micro-batch is normalised by ITS OWN target count T_i and then by 1/G, so the step consumes
  (1/G)·Σ_i (1/T_i)·Σ_rows — a mean of per-micro-batch means. That equals the mean over the effective
  batch's target rows only when every T_i is equal. A row in a micro-batch with few targets is over-weighted
  by (ΣT_i/G)/T_i; a micro-batch with no target row still takes its 1/G share (the step shrinks).
- Trigger: b = 2, G = 2, 3 classes, labels {0, −1 | 1, 2} (one target row in micro-batch 0, two in
  micro-batch 1). The lone row's gradient is 1.5× the (b = 4, G = 1) plan's, the other rows' 0.75×. With
  prompt/response SFT (short responses, ragged T_i) the ratio is unbounded: G = 8, seven micro-batches of
  500 targets and one of 1 → that one row weighs 437× what the documented mean gives it.
- Evidence: REPRODUCED at the kernel (the two facts that compose — seed = 1/G in autodiff, scale = seed/T
  in the kernel — are READ): `out/review-2026-12-21/scratch/S02-analysis/masked_accum.cc`, built with
  `c++ -std=c++23 -O1 -I. …/masked_accum.cc build/rt_loss.o build/parallel_for.o`; output
  "largest micro/big ratio: 1.5000 (1.0 = the documented equivalence)".
- Why tests miss it: test/system/update_system_test.cc:301 `AccumulatedGradientsMatchTheLargeBatchGradient`
  uses dense labels (`i % out_dim`), the plain cross-entropy; no test combines `masked_loss` with
  `grad_accum_steps > 1`.
- Invariant: G folded micro-batch gradients equal the (b·G, G = 1) plan's gradient to round-off for every
  loss the compiler accepts with accumulation — or the masked loss + accumulation pair is documented as a
  mean of means (what PyTorch-style `loss / G` loops also compute) and the equivalence claim is narrowed to
  the unmasked losses.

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
  own `SeedPersistentImage`), linked against build/{sir_*,lora_grafter,logger,plan_assembly,arena_binder,
  parallel_for}.o: "5 of 6 adapters of the seed-43 run start from a matrix of the seed-42 run", each pair
  BYTE-IDENTICAL.
- Why tests miss it: test/compiler/analysis/update_passes_test.cc:153-156 asserts the derivation itself
  (seed 7 → adapter 0 gets 7, adapter 1 gets 8) as "seeds diverge"; no test compares two seeds' images.
- Invariant: distinct (seed, adapter) pairs draw from distinct streams — the per-adapter key must be an
  injective mix of the two (e.g. a splitmix of the seed combined with the index), not their sum. The Python
  mirror (tool/frontier_run.py `seeml_lora_a`) and its checkpoint check must move with it.

(IN PROGRESS — further findings, if any, are appended below.)

### Checked and found sound (so the next reader need not redo it)

- Every VJP rule's wiring (operand order, attributes carried) against the lowering and the CPU dispatch:
  matmul (alpha on both adjoint products), add, add_bias/reduce_rows, relu/gelu/silu, mul, layer_norm,
  rms_norm, rope (+table), attention cached (dv, dp, softmax_rows_grad, dq, dk) and tiled (dq before dk, the
  stats row), scale, softmax_xent, masked, mse, kl_distill, ctx_kl. The kernels' formulas for both norms,
  the three activations and the xent / mse / KL backwards were derived by hand and agree.
- Secondary results (`.probs`, `.rstd`, `.mean`) cannot be consumed by a model op (ValueResolver binds
  result 0 only), so the sweep's `GradOf(result(0))` test (autodiff.cc:496) drops nothing reachable; the
  rule that an operand needing a gradient is never silently skipped holds for parser-built graphs
  (trainables are LoRA A/B only, update_compiler.cc:1030-1033).
- The relaxed bit on an addend-form frozen GEMM (precision.cc:9-13 flags it): the CPU (cpu_backend.cc:326-357)
  and Metal (metal_backend.mm:1674) relaxed paths both take the addend; alpha never rides a relaxed GEMM.
- Epilogue fusion on narrow weights: bias refused for int8 only, activation for none — matches the
  validator's per-opcode flag masks (plan_validator.cc:327-334) and the kernels (GemmNNBF16 takes bias+act,
  GemmNNQ8 act only).
- The fusers' move-a-read rules: addend (no in-place op strictly between GEMM and add, addend_fuser.cc:84),
  chain (no `sc_mem.param` operand, none rewritten in place, chain_fuser.cc:109-118); the arena binder never
  aliases a result onto an operand of the same op (arena_binder.cc:101-103, strict `<`), so a folded GEMM's
  output cannot overlap its inputs and a fused map's stages cannot overwrite a later stage's operand.
- Rematerializer: the only in-place writer ahead of a copy is `attn_dq_tiled` (the stats row), which no
  recomputable op reads; copies are non-primal readers, so a producer's copy lands before its consumer's.
- Schedule: `VerifySchedule` (warmup < budget, floor in [0, 1], zero floor asked twice) is consistent with
  the runtime's `EffectiveLr` (1-indexed step; step = warmup runs at the full rate, step = horizon at the
  floor); no off-by-one found.
- Optimizer emission order (sorted by id; folds before any step; global clip: all norms, then all scales,
  then the steps, then the zero) and the grad/step split predicate in the driver agree.
- DCE's private use counts match the IR's multiset use-lists (one entry per operand slot).
- Derived value ids (`.lora_*`, `.d<N>`, `.grad_acc<N>`, `.remat`, `segment_starts`, `grad_sqnorm`,
  `rope_table.*`) are refused as model names by sema, so no pass can collide with a model's own id.

## Performance (algorithmic)

IN PROGRESS.

- compiler/analysis/statistics/quantization.cc:66-93 — `SelectQuantizedWeights` sweeps every eligible frozen
  weight again for max|w| and finiteness, although the ingress sweep (`SweepWeights`,
  compiler/frontend/ingressor/model_reader.h:52-73) has already proven every element finite and recorded
  each tensor's min and max, from which max|w| = max(−min, max) is the same float. Under `--quantize-base`
  that is one more memory-bound pass over the whole base model (≈540 MB for a 135 M-parameter model), before
  the binder's per-column scale pass and the pack. Expected win: one of the model-sized passes of the
  compile; measure with the compile report's `merge-and-review` phase time on a `--quantize-base` compile.
- compiler/analysis/calculus/rematerializer.cc:145-158 — per recomputed op, a linear `find_if` over the block
  for the anchor and then `insertOpsAfter` (a second linear search plus a vector insert that shifts the
  tail): O(ops × recomputed). Compile-time only (hundreds of recomputes × thousands of ops); a position
  index or one batched splice would make it linear. Low value.
- compiler/analysis/algebra/epilogue_fuser.cc:25-32 — `OpPrecedes` is a linear scan per candidate bias, and
  lora_grafter.cc:217 an `insertOpsAfter` per site: O(ops × sites). Compile-time only. Low value.

## Tests that cannot fail / coverage holes

IN PROGRESS. Established so far (the three slice test files read in full; other suites grepped by name):

- The slice's own unit tests assert STRUCTURE only. test/compiler/analysis/update_passes_test.cc's
  TrainableAutodiff tests count ops and check an id contains ".grad_acc"; none evaluates a gradient. What
  catches a wrong rule is test/system/update_system_test.cc's finite-difference family (MLP, MSE,
  distillation, new operators, transformer, token decoder, ctx-kl, tiled, segment-masked) — outside the
  slice, and none with `masked_loss` + accumulation (S02-analysis-1).
- No unit test of GemmAddendFuser, Rematerializer, RopeTableHoister, SegmentMasker,
  AssignRelaxedPrecision or VerifySchedule in the slice's files; ElementwiseChainFuser has one (the
  in-place-rewrite refusal). Their legality rules are exercised only end to end ("…ChangesNoTrainingBits",
  "RematerializationChangesNoBits" in update_system_test.cc, driver tests for the schedule and the relaxed
  bit), i.e. on the shapes real models produce.
- OptimizerSynthesizer unit tests cover AdamW/SGD emission only — not accumulation, clip (fused, unfused,
  global) or int8 moments (driver tests cover the split and the global clip's order).

## Coverage

| File | Read |
|---|---|
| compiler/analysis/algebra/addend_fuser.{cc,h} | FULL |
| compiler/analysis/algebra/chain_fuser.{cc,h} | FULL |
| compiler/analysis/algebra/epilogue_fuser.{cc,h} | FULL |
| compiler/analysis/algebra/lora_grafter.{cc,h} | FULL |
| compiler/analysis/algebra/merge_builder.{cc,h} | FULL |
| compiler/analysis/algebra/rope_table.{cc,h} | FULL |
| compiler/analysis/algebra/segment_mask.{cc,h} | FULL |
| compiler/analysis/calculus/autodiff.{cc,h} | FULL |
| compiler/analysis/calculus/rematerializer.{cc,h} | FULL |
| compiler/analysis/effects.h | FULL |
| compiler/analysis/optimization/optimizer.{cc,h} | FULL |
| compiler/analysis/optimization/schedule.{cc,h} | FULL |
| compiler/analysis/pass_manager.{cc,h} | FULL |
| compiler/analysis/statistics/attention_tiling.{cc,h} | FULL |
| compiler/analysis/statistics/precision.{cc,h} | FULL |
| compiler/analysis/statistics/quantization.{cc,h} | FULL |
| compiler/analysis/topology/dce.{cc,h} | FULL |
| compiler/analysis/update_passes.h | FULL |
| test/compiler/analysis/pass_manager_test.cc | FULL |
| test/compiler/analysis/statistics_test.cc | FULL |
| test/compiler/analysis/update_passes_test.cc | FULL |
