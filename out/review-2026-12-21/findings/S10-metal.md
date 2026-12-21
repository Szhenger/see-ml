# S10-metal — findings (IN PROGRESS: attention differential + test-hole greps still running)

Tree 46fd26c. All six product files read in full. Tests: sampled by grep and three excerpts
(`metal_backend_test.cc` 60-232, 2445-2660) — see Coverage.

Scratch (all under `out/review-2026-12-21/scratch/S10-metal/`, linked read-only against `build/*.o`):
- `fold_ranks.cc` → `fold_ranks.out`: the low-rank fold vs the unfused control, ranks 1..16 × 6 base forms × 3
  geometries on the Apple M5: **0 of 288 configurations differ** (the bit-identity claim holds on this device).

## Findings

No HIGH or MEDIUM finding so far. The backend is synchronous by construction (one encoder, `commit` +
`waitUntilCompleted` in `Flush`, no CPU code runs while a buffer is in flight), every kernel guards its ragged edges,
and the 32-bit index products are bounded by `DimsFit32` or widened to `ulong` in the kernels.

### S10-metal-1 — LOW (READ) a failed `BindSource` leaves the backend half-bound
- `runtime/executor/metal_backend.mm:1146-1191`. `cpu_->BindSource(data, bytes)` is committed first, then
  `source_on_cpu_ = false; source_bytes_ = bytes;`; if both buffer creations fail (1183-1188) the function returns an
  error with `source_buf_` still the OLD buffer. The engine (`update_engine.cc:88-91`) then drops the candidate
  mapping, so the CPU sub-backend holds a pointer into unmapped memory while the GPU keeps reading the previous model.
- Trigger: `newBufferWithBytes` failing for a multi-GB source after the zero-copy wrap was declined (a read-only
  mapping); then any CPU-resident source reader dereferences the unmapped pointer.
- Tests miss it: no test fails a buffer allocation. Invariant: a refused bind leaves the previous binding intact on
  BOTH sub-backends (what backend.h promises for `Bind`).

### S10-metal-2 — LOW (READ) an `Execute` error leaves an open encoder that the next range appends to
- `runtime/dispatcher/update_engine.cc:385-391` calls `EndRange()` without `Flush()` on an Execute error;
  `MetalBackend::EnsureEncoder` (metal_backend.mm:1244-1245) returns early when `enc_` exists. Dispatches encoded
  before the failing instruction stay uncommitted and run in front of whatever is executed next (or at the next
  Bind / destructor Flush, against whatever the arena then holds).
- Related: `Flush` (2707-2709) returns on a non-Completed status BEFORE reading/clearing the clip refusal flag
  (2728-2737), so a raised flag survives into the next command buffer and is reported against it.
- Trigger: `EnsureScratch` allocation failure, or an encode-time refusal (`kClipThresholdRefusal`), in the middle of
  a range, followed by any further use of the engine. Invariant: after a failed range nothing of it is pending.

### S10-metal-3 — LOW (READ) the store-drop proof stops at the program's end
- `metal_backend.mm:1527-1558`. `drop_c` is set when no instruction AFTER j in the same program reads C. Nothing
  proves that the next execution of the program (instructions 0..i-1) or another program does not read C first; the
  validator has no "written before read" rule, so a validator-accepted plan can differ between CPU and fused Metal.
  Compiler-emitted plans write every transient before reading it, so this is an asymmetry of planes, not a
  reachable wrong result. `OverwritesWhatItWrites` was checked against every read-modify-write extent in
  `plan_validator.cc` (kGemmAccNN, kAccumulate, kClipNorm, kSqNormAccum, kClipGlobal, the three optimizer steps,
  kAttnDQTiled's stats): complete.

### S10-metal-4 — LOW (READ) fusion plans are cached by program address and length
- `metal_backend.mm:1419-1420`: `fusion_plans_[program.data()]`, reused when `role.size() == program.size()`.
  `extents_` is deliberately keyed by instruction bytes (comment at 566-568) but the fusion plan is not. Safe in the
  engine (plans dropped at Bind; programs replaced only at Load; `KeepRelaxedInScope` mutates flags right after a
  Bind) and in `seeml-plan-probe` (one program a backend); a caller that runs two different programs of equal length
  from the same storage without a Bind in between gets the first program's roles and `drop_c`.

## Performance (algorithmic)

- `metal_backend.mm:302-313` `SplitsFor`: only the long-K term (`longs`) is bounded by `kGemmSplitWsBytesMax`; the
  ordinary term is capped at 16 splits whatever M×N is, so a product with K ≥ 8192 and a large output allocates up to
  16 × M×N×4 bytes of private workspace (not counted by the working-set check at Bind). Measure: `splitk_ws_bytes_`
  per plan against 128 MiB.
- `metal_backend.mm:1637` `EncodeRelaxedGemm` declines any GEMM with `f[0] != 1`, which includes every int8 GEMM
  with a per-tensor dequant scale (`a.f[0] = BitsToF32(ins.in[3])`, 1881) although `gemm_relaxed` multiplies by
  `p.f[0]` (metal_kernels.h:3139). A relaxed q8 plan without `kFlagQ8ColScale` therefore runs every base product on
  the exact tiles. Measure: `relaxed_executions()` on such a plan (expected 0 today).
- `metal_backend.mm:1194-1208` `ExtentsOf`: a 64-byte `std::string` key is built (heap allocation) and hashed for
  every Execute; a per-program index → extents vector would remove it. Measure: allocations per step.

## Tests that cannot fail / coverage holes

IN PROGRESS.

## Coverage

| File | Status |
|---|---|
| runtime/executor/metal_backend.h | FULL |
| runtime/executor/metal_backend.mm | FULL |
| runtime/executor/metal_backend_stub.cc | FULL |
| runtime/executor/metal_gemm.h | FULL |
| runtime/executor/metal_gemm.mm | FULL |
| runtime/executor/metal_kernels.h | FULL |
| test/runtime/executor/metal_backend_test.cc | PARTIAL (60-232, 2445-2660 read; rest by grep) |
| test/runtime/executor/metal_gemm_test.cc | NOT READ (grep only) |
| test/support/metal_gemm_source.cc | NOT READ (grep only) |
| test/support/metal_gemm_source.h | NOT READ (grep only) |
