# S10-metal — findings

Tree 46fd26c. All six product files read in full (`metal_backend.{h,mm}`, the stub, `metal_gemm.{h,mm}`,
`metal_kernels.h`); the validator's operand proofs (`plan_validator.cc` 286-347, 462-946) and the engine's backend
call sites (`update_engine.cc` 59-152, 245-402) were read to hold the seam to them. Tests: sampled (see Coverage).

**Verdict: no HIGH and no MEDIUM finding. Six LOW findings, all on failure paths or on inputs the compiler does not
emit.** What was checked and how:

- Every MSL kernel's index arithmetic: each 32-bit product is either bounded by `DimsFit32` (and the dispatch grid
  with it) or formed in `ulong` (`batch_off`, `(ulong)r * cols`, the embedding table, the split-K workspace); the
  validator refuses zero-length operands, so no kernel divides by a zero dimension and no grid is empty.
- Ragged edges: every tile/staged kernel zero-fills what it stages past M/N/K and guards its stores; vector loads are
  taken only inside an operand row (`gk + 4 <= K`, `gc + 4 <= cols`, `c0 + 16 <= d`) and only under the host's
  alignment flags; threadgroup arrays were sized against every index expression (GEMM_SMEM 2560, lr_t 512,
  lr_b4 256, tile 256/512, ATT 2048×3, ctx-kl 8×257).
- CPU/GPU synchronisation: one serial encoder, `commit` + `waitUntilCompleted` only in `Flush`; nothing of the GPU
  runs while CPU code does. A CPU-resident instruction runs ahead of pending GPU work only when its validator
  extents share no byte with pending writes, and its writes none with pending reads (`HazardWithPending`): complete
  for the reordering it licenses. The engine flushes every range before it reads the arena; the feeder writes the
  I/O slots only between ranges.
- Fusion: `PlanLowRank`'s legality (C' aliases no base operand, nothing between writes a base operand or touches C)
  and the store-drop rule were re-derived; `OverwritesWhatItWrites` lists every read-modify-write extent the
  validator describes as one write (kGemmAccNN, kAccumulate, kClipNorm, kSqNormAccum, kClipGlobal, the three
  optimizer steps, kAttnDQTiled's stats column).
- Math flags: both libraries compile with `MTLMathModeSafe` + precise functions (pre-15: `fastMathEnabled = NO`),
  so the Neumaier/TwoSum/Kahan sums (no multiplies in them) survive; bf16 widening is exact, `to_bf16_rne` is
  round-to-nearest-even with NaN quieting.
- Kernel cache: one `KernelSet` a process keyed on the device; the source is a function of compile-time constants
  only (`MetalKernelConstants`), so nothing that changes the source is missing from the key.
- Reproductions on the host GPU (Apple M5, Metal 4 library present), scratch linked read-only against `build/*.o`:
  - `fold_ranks` — fused vs `SEEML_METAL_UNFUSED_LOWRANK=1`, ranks 1..16 × 6 base forms (plain, bias+GELU, addend,
    alpha, q8 scalar, q8 column scales) × 3 geometries: **0 of 288 differ** in C' or C.
  - `gemm_diff` — CPU vs Metal, 88 shapes weighted to ragged skinny groups × aligned/unaligned × 16 opcode/epilogue
    variants: **0 of 176 configurations out of tolerance** (2e-4 rel + 2e-4 floor).
  - `attn_diff` — CPU vs Metal, 56 geometries (odd d, d % 4 != 0, S from 1 to 260) × aligned/unaligned, the cached
    family, the tiled exact family and the tiled relaxed family: every output within 1e-4 rel + 1e-5 except the
    masked half of the dP cache, which differs by design (below).
  Commands: `cd out/review-2026-12-21/scratch/S10-metal && ./fold_ranks && ./gemm_diff && ./attn_diff`
  (build lines: `c++ -std=c++23 -O1 -pthread -I. -c X.cc -o X.o` from the tree root, then link with the objects in
  `libs.txt` plus `-framework Metal -framework Foundation -framework IOKit -framework CoreFoundation -framework
  Accelerate`). Outputs: `fold_ranks.out`, `gemm_diff.out`, `attn_diff.out`.

## Findings

### S10-metal-1 — LOW (READ) a failed `BindSource` leaves the backend half-bound
- `runtime/executor/metal_backend.mm:1146-1191`. `cpu_->BindSource(data, bytes)` is committed first (1150), then
  `source_on_cpu_ = false; source_bytes_ = bytes;`; if both buffer creations fail (1176-1188) the function returns an
  error with `source_buf_` still the OLD buffer. The engine (`update_engine.cc:88-91`) then drops the candidate
  mapping, so the CPU sub-backend holds a pointer into unmapped memory while the GPU keeps reading the previous model.
- Trigger: `newBufferWithBytes` failing for a multi-GB source after the zero-copy wrap was declined; then any
  CPU-resident source reader dereferences the unmapped pointer, and `device()` reports the new size over the old data.
- Tests miss it: no test fails a buffer allocation. Invariant: a refused bind leaves the previous binding intact on
  BOTH sub-backends (what backend.h promises for `Bind`).

### S10-metal-2 — LOW (READ) a failed `Execute` leaves an open encoder; a failed buffer leaves the refusal flag
- `runtime/dispatcher/update_engine.cc:385-391` calls `EndRange()` without `Flush()` when Execute fails;
  `MetalBackend::EnsureEncoder` (metal_backend.mm:1244-1245) returns early when `enc_` exists. Dispatches encoded
  before the failing instruction stay uncommitted and run in front of whatever is executed next, or at the next
  Bind / destructor Flush, against whatever the arena then holds.
- `Flush` (2707-2709) returns on a non-Completed status BEFORE reading and clearing the clip refusal flag
  (2728-2737): a flag raised in the failed buffer is reported against the next one.
- Trigger: an `EnsureScratch` allocation failure or `EnsureEncoder` failure in the middle of a range, then any
  further use of the engine. Tests miss it: no test continues after a failed range. Invariant: after a failed range
  nothing of it is pending and no flag of it survives.

### S10-metal-3 — LOW (READ) the store-drop proof stops at the program's end
- `metal_backend.mm:1527-1558`. `drop_c` is set when no instruction AFTER j in the same program reads C. Nothing
  proves that the program's next execution (instructions 0..i-1) or another program does not read C first; the
  validator has no written-before-read rule, so a validator-accepted plan that carries C across executions computes
  different values on CPU and on fused Metal. Compiler-emitted plans write every transient before reading it, so
  this is an asymmetry of planes, not a wrong result of supported use.
- Tests miss it: `CheckLowRankFoldAt` runs each program once. Invariant: a dropped store is dead on every path the
  validator admits, or the validator refuses the path.

### S10-metal-4 — LOW (READ) fusion plans are cached by program address and length
- `metal_backend.mm:1419-1420`: `fusion_plans_[program.data()]`, reused when `role.size() == program.size()`.
  `extents_` is deliberately keyed by instruction bytes (comment at 566-568) but the fusion plan is not. Safe in the
  engine (plans dropped at Bind; programs replaced only at Load; `KeepRelaxedInScope` mutates flags before any
  planning) and in `seeml-plan-probe` (one program a backend); a caller that runs two different programs of equal
  length from the same storage without a Bind in between gets the first program's roles and `drop_c`: the
  instruction at a once-deferred index is skipped and the one at its partner's index is encoded as a low-rank
  epilogue, whatever the two now are.
- Invariant: a cached plan is used only for the instruction bytes it was planned from.

### S10-metal-5 — LOW (READ) three silent kernel fallbacks on allocation failure change the bits of a run
- `metal_backend.mm:1356-1362` (split-K workspace → unsplit), `1683-1686` (bf16 scratch → the exact kernels),
  `1716-1719` (relaxed slab workspace → unsplit). Each picks a different summation order (or arithmetic) for that
  instruction with no diagnostic; `splitk_ws_bytes_` is reset to 0, so the next product retries and may split again.
  Under memory pressure the same instruction can run split in one step and unsplit in the next.
- This contradicts "bitwise run-to-run on the same device" (metal_backend.mm:61-62, docs/runtime.md) on exactly the
  runs where it cannot be observed; results stay within tolerance. Invariant: which kernel an instruction takes is a
  function of the plan and the device, or the fallback is reported.

### S10-metal-6 — LOW (READ) the "completed without executing" guard does not count relaxed dispatches
- `metal_backend.mm:2713-2714` refuses a buffer only when `cb_dispatches_ > 0`; `EncodeRelaxedGemm` (1691-1740)
  issues its two or three dispatches without incrementing it (the exact paths do, 1271 and 1367). A command buffer
  made only of relaxed GEMMs — every relaxed GEMM under `SEEML_METAL_PROFILE=1`, which flushes per instruction —
  skips the F5 guard, and `SEEML_METAL_SPANS` undercounts. Invariant: every dispatch a buffer carries is counted.

## Performance (algorithmic)

- **Per-tensor optimizer dispatches.** `metal_backend.mm:1765-1780, 2142-2236`: a clipped step is three dispatches a
  tensor (`k_clip_partials`, a one-thread `k_clip_finish`, the step); under the global clip five
  (`k_clip_partials` + `k_sqnorm_finish` in the train program, then `k_clip_global_scale` — the same scalar
  recomputed for every tensor — `k_clip_apply`, the step). A plan with T adapter tensors issues 3T-5T dispatches a
  step, most over a few thousand elements. One table-driven dispatch per phase (offsets and counts in a buffer) would
  make it O(1) dispatches. Measure: `SEEML_METAL_SPANS=1` dispatch count per buffer against the optimizer range's
  GPU span, before and after, on a plan with ≥ 100 adapter tensors.
- **The bf16 conversion is repeated for a shared activation.** `metal_backend.mm:1679-1698`: every relaxed GEMM
  first rounds its A [M, K] into the one scratch, also when the previous relaxed GEMM read the same A (q/k/v
  projections; gate/up). Remembering the last converted extent (offset, M, K, lda, conversion flags) and
  invalidating it on a recorded write that overlaps it removes 3 of the 7 conversions of a decoder block (each a
  pass over M×K floats). Measure: `SEEML_METAL_PROFILE=1`, the `k_to_bf16` rows.
- **A relaxed int8 GEMM with a per-tensor scale never runs relaxed.** `metal_backend.mm:1637` declines any
  `f[0] != 1`, which for q8 without `kFlagQ8ColScale` is the dequant scale (1881), although `gemm_relaxed`
  multiplies by `p.f[0]` (metal_kernels.h:3139) and `k_gemm_rx_fin` likewise. Such a plan runs every base product on
  the exact tiles. Measure: `relaxed_executions()` on a certified per-tensor-scale q8 plan (expected 0 today).
- **Blocked tiled attention re-stages K four times.** `metal_kernels.h:1973-2028`: the forward stages every K block
  for the max, again for the sum, and again in each of the two 32-column halves (with V), recomputing each q·k dot
  four times; dQ three times. Carrying a running max (online softmax) folds the first two passes; measure with the
  profile's `k_attn_fwd_tiled_blk` row at S ≥ 1024.
- `metal_backend.mm:1194-1208` `ExtentsOf`: a 64-byte `std::string` key is heap-allocated and hashed for every
  Execute; an index into a per-program extents vector (the program span is already known in `BeginRange`) removes it.
  Measure: allocations per step.
- `metal_backend.mm:302-313` `SplitsFor`: only the long-K term is held to 128 MiB (documented in docs/runtime.md);
  the ordinary term can allocate 16 × M×N×4 bytes of uncounted private memory for a large output with K ≥ 8192.

## Tests that cannot fail / coverage holes

- **`seeml_metal_gemm_test` gates nothing that ships.** `runtime/executor/metal_gemm.{h,mm}` (`MetalGemmRunner`) is
  linked into the runtime but referenced only by `test/runtime/executor/metal_gemm_test.cc`, which feeds it
  `test/support/metal_gemm_source.cc` — kernels the header itself says nothing ships. No defect in
  `metal_kernels.h` or `metal_backend.mm` can fail it. (The harness also compiles with `options:nil`, fast math on,
  and narrows m/n/k to u32 unchecked — harmless only because nothing else uses it.)
- **The fold's bit-identity is tested at rank 8 and 4 only** (`CheckLowRankFoldAt`, `R = 8`; the training test uses
  rank 4) and with a plain f32 or per-tensor q8 base. `PlanLowRank` admits ranks up to 16, and from 9 the unfused
  rank-r GEMM runs on the MMA tile kernel while the fused epilogue is a serial-k loop: identity there rests on the
  device's `simdgroup_multiply_accumulate` order, not on shared code. It holds on the M5 (`fold_ranks`: 288 of 288
  identical, bases with bias/activation/addend/alpha/column scales included); nothing would notice a GPU where it
  does not.
- **Ragged staged groups are not in the GEMM shape list.** `GemmShapesMatchCpuOnEveryKernelPath`'s skinny shapes all
  have the long dimension a multiple of 8 (512, 576, 4200), so the `live == false` simdgroups of `_rows_tg`,
  `_rows_tgb`, `_colsg_tg` are reached only through attention. `gemm_diff` covered them (M or N in 3..21, not
  multiples of 8): clean.
- **Tiled attention is tested at d ∈ {16, 48, 64, 96} with aligned operands**; the scalar paths (`row_dot`,
  `stage_rows`, `row_axpy64` without flag 1) run only for d % 4 != 0 or an unaligned operand. `attn_diff` covered
  them: clean.
- **No failure path of the backend is exercised**: allocation failure (scratch, split-K workspace, bf16 scratch,
  source buffer), a non-Completed command buffer, the "completed without executing" refusal, a failed `Bind` after
  the self-test. S10-metal-1, -2, -5 and -6 all live there.
- Observation for anyone comparing arenas across backends: the CPU stores zeros above the diagonal of the dP cache
  (`attention.cc:254-261`), Metal stores the full dO·Vᵀ product (the batched NT GEMM). dS is identical because P is
  exactly 0 there; a byte comparison of dP is not meaningful.

## Coverage

| File | Status |
|---|---|
| runtime/executor/metal_backend.h | FULL |
| runtime/executor/metal_backend.mm | FULL |
| runtime/executor/metal_backend_stub.cc | FULL |
| runtime/executor/metal_gemm.h | FULL |
| runtime/executor/metal_gemm.mm | FULL |
| runtime/executor/metal_kernels.h | FULL |
| test/runtime/executor/metal_backend_test.cc | PARTIAL — lines 50-272, 2445-2660 read; the 38 test names and greps of 511-840, 1063-1075, 3498-3562 for shapes, ranks, tolerances, assertions; the rest NOT READ |
| test/runtime/executor/metal_gemm_test.cc | NOT READ (grep of TEST / EXPECT lines only) |
| test/support/metal_gemm_source.cc | NOT READ (grep only) |
| test/support/metal_gemm_source.h | FULL (24 lines) |
