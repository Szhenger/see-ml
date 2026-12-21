# S03-backend — findings (IN PROGRESS — checkpoint 2)

Tree: review-2026-12-21 at 46fd26c. Slice: compiler/backend (arena binder, host arch, kernel policy
table, plan assembly, native emitter, instruction lowering) and their three tests.

STATUS: all twelve PRODUCT files read in full; `source/plan/instruction.h` in full as the reference; the
producers of what the backend consumes (driver stages, autodiff, optimizer synthesis, the three fusers,
rematerializer, quantization review, attention tiling, merge builder) read to settle reachability.
Tests: grep only so far. Nothing REPRODUCED yet.

## Findings

### S03-backend-1 — LOW — a GEMM alpha of +0.0 lowers to the "absent" encoding and runs as 1.0
`compiler/backend/selection/instruction_lowering.cc:178-186` (and `:253-255`, the addend form).
The lowering writes `imm = F32Bits(alpha)` whenever `alpha != 1.0f`; `F32Bits(+0.0f)` is 0, and the ISA
defines `imm == 0` as alpha 1.0 (`source/plan/instruction.h:670`, `GemmAlphaOf`). The merge program
carries the same scale as kGemmAccNN's `in[3]` bits, where 0.0 means 0.0, so train and merge disagree.
- Trigger: a LoRA scale that underflows to zero. `ValidateConfig` holds `lora.alpha > 0` and finite
  (`compiler/driver/update_compiler.cc:279`) but not `alpha / r`: alpha = 1e-45 (the smallest denormal),
  rank 2 gives `Scale()` = +0.0f; `lora_grafter.cc:202` sets the attribute (`scale != 1.0f`), the lowering
  emits imm 0, the device trains with scale 1.0 and merges with scale 0.
- Why tests miss it: `lowering_test.cc:176-188` checks alpha 2.0 only.
- Evidence: READ (the three lines above; not run — the input is contrived, hence LOW).
- Invariant: an alpha the ISA cannot encode (0, non-finite) is refused at lowering, as the narrow-weight
  alpha is at `:180`.

### Candidates withdrawn after the reachability check
- eps == 0 → default (was C2): SMF defines `attr2 == 0` as the default epsilon and the reader refuses a
  non-positive one (`compiler/frontend/ingressor/model_reader.cc:391`); the parser sets the attribute only
  for nonzero bits (`compiler/frontend/computation/parser.cc:91`, `:126`). Not expressible.
- Tiled attention backward packs 16-bit fields unchecked (was C3): `AttentionTiling` refuses any field
  above 0xFFFF before it sets "tiled" (`compiler/analysis/statistics/attention_tiling.cc:44-49`), and the
  backward ops inherit heads / seq / shape from the forward op. Sound; the lowering itself has no check.

### Still open — IN PROGRESS
- C4 `plan_assembly.cc:118` (`pad_to` truncates when `at < size`): no reachable input found so far.
- C5 `plan_assembly.cc:20-33` (libm `log` / `cos` in the persistent image vs the "no implementation-defined
  numeric" claim): the doc claim to hold it to is still to be looked up.
- C6 `arena_binder.cc:275`, `:290` size a rodata pack by `SmfTensor::byte_size` alone, and sema admits an
  in-memory tensor with `byte_size == 0` and a non-empty payload (`compiler/frontend/topology/sema.cc:492`):
  every weight then packs to zero bytes at one offset. Library path only; likely LOW.

### Checked and found sound (no finding)
- `LinearScanTransients` (`arena_binder.cc:28-120`): strict `free_after < iv.start` expiry, first-fit over
  a start-sorted, pairwise-disjoint `active`; same-tick results disjoint; zero-byte values harmless (and
  none exists: scalars are `Shape{}` = volume 1). Every in-place mutator names the value it rewrites as
  an operand (`compiler/analysis/effects.h:38-49`), so the interval covers it.
- Programs sharing the arena: eval = primal snapshot against the train binding; fusion precedes binding
  and never reorders a non-storage op; rematerialization re-scans and re-binds merge above the new mark;
  accumulators and the global-clip sum are persistent `sc_mem.param`; merge deltas are pinned above the
  train high-water mark.
- All 60 opcodes' operand slots and packed words against `instruction.h:70-299`, and the SIR operand order
  of every producer (autodiff `compiler/analysis/calculus/autodiff.cc`, optimizer, merge builder, RoPE
  table, segment mask, the fusers): they agree. Attribute variant types (float vs double, int64) agree
  at every setter, so no `getAttrAs` falls back to a default silently.
- Narrow weights: eligibility is "only ever operand 1 of matmul / matmul_nt"
  (`compiler/analysis/statistics/quantization.cc:28-38`); the addend fuser and the epilogue fuser both
  keep a narrow weight out of an f32 slot (`addend_fuser.cc:75`, `epilogue_fuser.cc:65`).
- Plan bytes: `PlanHeader`, `EmitEntry`, `UpdateInstruction` are packed with size asserts — no padding
  bytes reach the blob; no unordered-container iteration order reaches an offset.
- Kernel policy: the compiler's rule (both tiles nonzero, K % 4 == 0) is at least as strict as the
  device's header contract (`source/contract/plan_contract.h:73-78`); the tuner reads the host key from
  the bench's own output, so the two planes cannot format it differently.
- Native emitter: the 74 vendored sources are include-closed (scripted check over every `#include "..."`
  of the vendored files and the runner) and every vendored `.cc` is compiled and linked by build.sh; the
  peak markers sit in `constexpr double` initializers; the build.sh scope token matches
  `tool/certify_numerics.py:140`.

## Performance (algorithmic) — IN PROGRESS

## Tests that cannot fail / coverage holes — IN PROGRESS
- `test/compiler/backend/lowering_test.cc` asserts slots for ONE opcode family (matmul → kGemmNN / Q8 /
  alpha). No other opcode's slot order is pinned by a unit test in this slice; `BindArena`,
  `RebindTransients`, `PackRodata`, `ColumnScales`, and all of plan assembly have no direct test (grep:
  no test names them) and are exercised only through whole compiles.
- No test asserts the binder's defining property (no two values live at once share bytes) on a real
  program; the four scan tests use a three-op relu chain.

## Coverage — IN PROGRESS

| File | Read |
|---|---|
| compiler/backend/allocation/arena_binder.cc | FULL |
| compiler/backend/allocation/arena_binder.h | FULL |
| compiler/backend/architecture/host_arch.cc | FULL |
| compiler/backend/architecture/host_arch.h | FULL |
| compiler/backend/architecture/kernel_policy_table.cc | FULL |
| compiler/backend/architecture/kernel_policy_table.h | FULL |
| compiler/backend/assembly/plan_assembly.cc | FULL |
| compiler/backend/assembly/plan_assembly.h | FULL |
| compiler/backend/packaging/native_emitter.cc | FULL |
| compiler/backend/packaging/native_emitter.h | FULL |
| compiler/backend/selection/instruction_lowering.cc | FULL |
| compiler/backend/selection/instruction_lowering.h | FULL |
| test/compiler/backend/architecture_test.cc | NOT READ (grep pending) |
| test/compiler/backend/lowering_test.cc | PARTIAL (grep of every TEST, mnemonic and assertion line) |
| test/compiler/backend/native_emitter_test.cc | NOT READ (grep pending) |
