# S03-backend — findings

Tree: review-2026-12-21 at 46fd26c. Slice: compiler/backend (arena binder, host arch, kernel policy
table, plan assembly, native emitter, instruction lowering) and their three tests.

Verdict: no HIGH. One MEDIUM and three LOW, all on edges; the core of the slice — the transient scan,
the per-opcode lowering, the plan layout, the emitted package — held up under reading, a property fuzz
and a determinism run. Scratch files are under `out/review-2026-12-21/scratch/S03-backend/`.

## Findings

### S03-backend-1 — MEDIUM — an in-memory tensor with `byte_size == 0` and a payload packs to zero bytes; with `quantize_base` a small matmul-only model compiles to a VALID plan whose int8 weights are its own scale bytes
- Where: `compiler/backend/allocation/arena_binder.cc:275` and `:290` (pack size and element count from
  `SmfTensor::byte_size` alone), `:130` (`ColumnScales`), `:156` (`PackRodata`);
  `compiler/backend/assembly/plan_assembly.cc:67` (emit entry). The door that lets it in is outside the
  slice: `compiler/frontend/topology/sema.cc:492` holds `byte_size == data.size()` only when
  `byte_size != 0`, while its comment says the two numbers "are held equal here".
- Trigger (library path; a file's tensors always carry the size): build an `SmfModel` in memory and
  leave `byte_size` at its default 0 on the constant tensors.
  - f32 base: every weight packs to 0 bytes at one rodata offset, `rodata_size` = 0, and the compile
    ends in `UpdateCompiler: backend contract: the emitted plan fails the device's load:
    PlanValidator: instruction operand out of bounds` — loud, but it blames the backend for a model
    defect. (`quantize_base` on a model with f32 biases ends the same way, at the bias.)
  - `quantize_base` on a matmul-only model (`MakeTiedMlp(4)`): the compile SUCCEEDS. The int8 pack has
    zero levels and only the column scales, so the plan's whole rodata is `00 00 80 3f` x4 (four 1.0f
    scales, 16 B; the correct plan has 32 B: 16 levels + 4 scales) and the q8 GEMM reads those bytes as
    its 4x4 int8 weight. The device's load contract accepts it.
- Why tests miss it: every fixture builder sets `byte_size = data.size()` (`test/support/models.cc:72`,
  `:92`, …); no test compiles a tensor that leaves it 0.
- Evidence: REPRODUCED — `scratch/S03-backend/repro/repro.cc` (cases B and C), linked against the
  tree's objects; output in `repro/repro.out`.
- Invariant: the backend sizes a weight by the bytes it will read (`data.size()`), or the frontend
  refuses a constant whose declared size is not its payload's — zero included.

### S03-backend-2 — LOW — a GEMM alpha of +0.0 lowers to the "absent" encoding and runs as 1.0, while the merge program carries 0.0
- Where: `compiler/backend/selection/instruction_lowering.cc:178-186` (and `:253-255`, the addend form):
  `imm = F32Bits(alpha)` whenever `alpha != 1.0f`; `F32Bits(+0.0f)` is 0, which the ISA defines as alpha
  1.0 (`source/plan/instruction.h:670`). kGemmAccNN's alpha rides `in[3]`, where 0 bits mean 0.0
  (`instruction_lowering.cc:224`).
- Trigger (library path; the CLI refuses a subnormal `--lora-alpha`): `config.lora.alpha = 1e-45f`,
  rank 2. `ValidateConfig` holds `lora.alpha > 0` (`compiler/driver/update_compiler.cc:279`), not
  `alpha / r`, which underflows to +0. The plan compiles and passes the device's load contract. The six
  train GEMMs that carry the scale (per adapter the forward product and its two adjoints —
  `imm 0x40800000` in the same compile at alpha 8) carry `imm 0x00000000`, alpha 1, and both merge
  instructions carry alpha bits 0: the device trains W + 1.0·A·B and commits W + 0·A·B.
- Why tests miss it: `test/compiler/backend/lowering_test.cc:176-188` lowers alpha 2.0 only.
- Evidence: REPRODUCED — `scratch/S03-backend/repro/repro.cc` (cases A0 and A), `repro/repro.out`.
- Invariant: an alpha the `imm` word cannot encode (zero, non-finite) is a refusal at lowering, as the
  narrow-weight alpha is at `:180`; or the scale is held nonzero where alpha is.

### S03-backend-3 — LOW — the persistent image goes through libm, against the header's own claim and `docs/usage.md`
- Where: `compiler/backend/assembly/plan_assembly.cc:28-32` (`std::log`, `std::cos`, `std::sqrt` per
  randn element); `compiler/backend/assembly/plan_assembly.h:49-51` says the counter-based generator
  "removes the last implementation-defined numeric in the plan"; `docs/usage.md:182` says "identical
  inputs give identical plans on every host". `SPECIFICATION.md:340` says the opposite — "plans, whose
  persist-init bytes depend on the host's libm".
- Scenario: the same model and recipe compiled on glibc and on Apple's libm can differ in an adapter-A
  element whose double result sits within one ulp of an f32 rounding boundary; the plan's seal then
  differs, and a checkpoint or numerics certificate bound to one plan does not open the other. Rare per
  element (my estimate: about 2^-29 times the rate at which two libms disagree in the last double bit),
  which would explain why nothing has tripped on it.
- Why tests miss it: plans are never byte-compared across hosts (the spec says so).
- Evidence: READ.
- Invariant: one statement of what a plan's bytes depend on; if "every host" is meant, the image needs
  correctly rounded or table-driven log / cos.

### S03-backend-4 — LOW — on Linux the physical-core count stops at the first CPU without a topology directory
- Where: `compiler/backend/architecture/host_arch.cc:84-94`: the loop `break`s at the first `cpuN` whose
  `topology/core_id` does not open.
- Scenario: a 16-core host with cpu1 offline (hot-unplugged CPUs lose their `topology/` entries) counts
  1 core; the host key says `cores=1`, the measured table entry for `cores=16` is not found, and the
  compile takes the default tiles with a note. The same holds in a container that masks part of sysfs
  (the fallback is then `_SC_NPROCESSORS_ONLN`, logical processors, under a field named physical).
  Throughput only: every tiling computes the same bits.
- Why tests miss it: `architecture_test.cc:90` probes the live host twice.
- Evidence: PLAUSIBLE — needs a Linux host: `echo 0 > /sys/devices/system/cpu/cpu1/online`, then compare
  `host_key` in `seeml-bench`'s output before and after.
- Invariant: the key's core count is a property of the machine, not of which CPUs are online in a row.

### Checked and found sound
- `LinearScanTransients` (`arena_binder.cc:28-120`). Read: strict `free_after < iv.start` expiry, so an
  op's operand never shares bytes with its result; first-fit over a start-sorted, pairwise-disjoint
  `active`; pinned values first. REPRODUCED by property fuzz: `scratch/S03-backend/fuzz/scan_fuzz.cc`
  builds random SIR programs (0–3 operands, 0–3 results per op, sizes from 0 B to 64 KiB, I8 and F32,
  scalars, storage ops, pinned sets, the driver's same-map aliasing of `already_bound` and `refs_out`)
  and checks that no two values live at once share a byte, every offset is 64-aligned and at or above
  `base`, and the returned mark covers all: 60,000 programs, 19.6 M live pairs, 0 violations, while
  7.2 M dead pairs did reuse bytes. The check is live: a scratch copy of the binder with `<=` expiry
  yields 32,980 violations in 2,000 programs.
- In-place writers: each names the value it rewrites as an operand (`compiler/analysis/effects.h:38-49`),
  so the interval covers the write; the tiled dQ pass is emitted whenever dK is
  (`compiler/analysis/calculus/autodiff.cc:284-288`).
- Programs sharing the arena: eval is the primal snapshot against the train binding, a subsequence of
  the train stream in block order (fusers remove what they fold from the snapshot and move only storage
  declarations; RoPE table and segment starts are placed before the snapshot); rematerialization
  re-scans the transients and re-pins the merge deltas above the new mark
  (`update_compiler.cc:1351-1352`); accumulators and the global-clip sum are persistent `sc_mem.param`
  (`compiler/analysis/optimization/optimizer.cc:33`, `:51`), so a grad program run G times cannot
  clobber them.
- Staged slots: the IO slots are the block arguments' own byte sizes, which equal the header's
  `input_floats * 4` and `label_bytes` in every loss kind, ctx-kl's `batch * (2 + 2k)` words included
  (`update_compiler.cc:846-853`, `:1547-1553`).
- Widths: offsets, sizes and counts are u64 throughout; dim pairs go through `Pack32`; the one 16-bit
  packing without a check in the lowering (`instruction_lowering.cc:442`) is bounded by AttentionTiling
  before any op is tiled (`compiler/analysis/statistics/attention_tiling.cc:44-49`).
- Lowering against the ISA: all 60 opcodes' operand slots and packed words in
  `instruction_lowering.cc` agree with `source/plan/instruction.h:70-299`, and with the SIR operand order
  of every producer (autodiff, optimizer, merge builder, RoPE table, segment mask, the three fusers).
  Every attribute is set and read as the same variant alternative, so no `getAttrAs` falls back
  silently. A normalization eps of 0 cannot reach `NormEpsImm`: SMF defines `attr2 == 0` as the default
  and the reader refuses a non-positive one (`compiler/frontend/ingressor/model_reader.cc:391`).
- Narrow weights: eligibility is "only ever operand 1 of matmul / matmul_nt"
  (`compiler/analysis/statistics/quantization.cc:28-38`), and the epilogue and addend fusers keep a
  narrow weight out of every f32 slot (`epilogue_fuser.cc:65`, `addend_fuser.cc:75`).
- Plan bytes: `PlanHeader`, `EmitEntry` and `UpdateInstruction` are packed with size asserts; no
  unordered-container order reaches an offset; `AssemblePlan`'s sections are monotone for every layout
  `LayOutPlan` produces (its `pad_to` would truncate, not fail, on an out-of-order offset —
  `plan_assembly.cc:118` — but the driver cannot produce one). REPRODUCED on the golden MLP: plan
  SHA-256 identical at `SEEML_THREADS=1` and `7` for the default, `--quantize-base`, `--bf16-base`,
  `--remat on`, `--grad-accum 2 --clip-mode global --clip-norm 1.0` and `--moments int8` compiles (tiny
  tensors: this exercises the paths, not multi-chunk splits).
- Kernel policy: the compiler's rule (both tiles nonzero, K % 4 == 0) is at least as strict as the
  device's (`source/contract/plan_contract.h:73-78`), and the NN core clamps any accepted pair to its
  panel (`runtime/executor/kernel_policy.h:151-156`). The tuner takes the host key from the bench's own
  output, so the two planes cannot format it differently. Without `--kernel-policy` or `--gemm-tiles`
  the header's tiles are zero on every host.
- Native emitter: the 74 vendored sources are include-closed (scripted over every `#include "…"` of
  the vendored files and the runner) and every vendored `.cc` is compiled and linked by build.sh; no
  caller-supplied string is written into build.sh or the runner (two numbers only); the plan file and
  the decimal TU are the plan's bytes; the build.sh scope token is `tool/certify_numerics.py:140`'s.

## Performance (algorithmic)

- `compiler/backend/allocation/arena_binder.cc:136-147` — `ColumnScales` keeps `chunks x cols` floats
  of partial maxima, zero-filled, then reduces them. With `grain = max(1, 65536 / cols)` and up to 256
  chunks, a wide weight makes the scratch a large fraction of the weight itself: [896, 151936] gives
  224 x 151,936 floats = 136 MB beside a 544 MB weight; rows <= 256 with cols > 32,768 gives scratch
  equal to the whole weight. Max needs no per-chunk partial for determinism: chunk over column ranges
  (each chunk owns its `scales[j]`) and the scratch and the reduction pass disappear. Measure: peak RSS
  and the `bind-arena` phase of a `--quantize-base` compile of a model with an untied head.
- `compiler/analysis/statistics/quantization.cc:66-102` with `arena_binder.cc:128`, `:173` — an
  int8-selected weight is swept four times at compile (the ingest's finite check, the review's
  per-tensor max, the binder's per-column max, the pack). Since v17 no plan consumes the per-tensor
  scale: the lowering overwrites it with the column-scale ref (`instruction_lowering.cc:211-216`) and
  the pack divides by column scales (`arena_binder.cc:168`). The tensor max is the max of the column
  maxima, so one sweep can serve both. Win: one memory-bound pass per quantized weight. Measure: the
  `merge-and-review` phase with `--quantize-base`.
- `compiler/backend/assembly/plan_assembly.cc:148` — a narrow pack's bytes are zero-filled by
  `resize` and then all overwritten by `PackRodata`: one extra write pass over the int8 / bf16 rodata.
  Win: small (a memset); measure in the `assemble` phase.

## Tests that cannot fail / coverage holes

- `test/compiler/backend/lowering_test.cc` pins operand slots for the matmul family only (kGemmNN, the
  per-tensor Q8 scale, alpha). The other ~55 opcode arms have no unit assertion in this slice; a
  swapped slot in one is caught only where a system test runs that opcode numerically.
- `lowering_test.cc:164-173` (`QuantizedWeightsLowerToQ8WithTheirScale`) asserts the per-tensor form,
  which no compile emits: `BindArena` gives every quantized weight a column-scale ref. The arm compiles
  do take (`kFlagQ8ColScale`, `instruction_lowering.cc:211-216`) is not asserted in this slice's tests.
- `BindArena`, `RebindTransients`, `PackRodata`, `ColumnScales`, `SeedPersistentImage`, `LayOutPlan`,
  `AssemblePlan`, `BuildEmitTable` and `SealPlan` are named by no test (grep over `test/`); they run
  only inside whole compiles.
- The four scan tests use one three-op relu chain of equal sizes: unequal sizes (first-fit gaps),
  multi-result ops, same-tick births and zero-byte values are not exercised, and no test asserts the
  binder's defining property on a program. `scratch/S03-backend/fuzz/scan_fuzz.cc` does and is small
  enough to adopt.
- `test/compiler/backend/architecture_test.cc:78` — `EXPECT_EQ(HostKey(arch), HostKey(arch))` compares
  a value with itself.
- `test/compiler/backend/native_emitter_test.cc:330` — the symbol assertions of the disk-mode test are
  skipped silently where `nm` is missing.
- Nothing compiles a tensor with `byte_size == 0` (finding 1) or a scale that lowers to `imm == 0`
  (finding 2).

For other slices: `docs/compiler.md:354` says "59-opcode ISA", `:285` says 61, and
`source/plan/instruction.h` enumerates 0–60.

## Coverage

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
| test/compiler/backend/architecture_test.cc | PARTIAL (grep: every TEST name and every DetectHostArch / HostKey line; ran, 11 pass) |
| test/compiler/backend/lowering_test.cc | PARTIAL (grep: every TEST, mnemonic and assertion line; ran, 9 pass) |
| test/compiler/backend/native_emitter_test.cc | PARTIAL (grep: every TEST and skip; lines 300–348 and 546–578 read; not run) |

Product files: 12 of 12 FULL. Test files: 0 FULL, 3 PARTIAL. Read outside the slice to settle
reachability: `source/plan/instruction.h` and `source/plan/schema.h:240-452` in full;
`compiler/driver/update_compiler.cc:223-360` and `:800-2014`; `compiler/analysis/` autodiff,
rematerializer, optimizer, quantization, attention tiling, precision, merge builder, the three fusers
and `effects.h` in full; the SIR headers; `source/parallel/parallel_for.h`.
