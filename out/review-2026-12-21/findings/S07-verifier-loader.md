# S07-verifier-loader — findings (IN PROGRESS — checkpoint 3)

Tree: 46fd26c. All PRODUCT files of the slice are read in full; the kernel cross-check (CPU complete, Metal
by grep of the argument packing) is done; test files sampled. Remaining before final: a second pass over a
few leads (marked IN PROGRESS below) and the final verification.

## Findings

### S07-verifier-loader-1 — MEDIUM — REPRODUCED — a source ref the validator admits on a cached-attention operand is read from the ARENA by the Metal backend
- Where: runtime/verifier/plan_validator.cc:111-134 (`RefOkW` admits a source ref on ANY read operand when
  `allow_source`) and :818-881 (kAttnFwd / kAttnFwdSeg / kAttnDP / kAttnDV / kAttnDQ / kAttnDK read operands
  go through plain `RefOk`), against runtime/executor/metal_backend.mm:2553-2568 (`EncodeAttentionGemm`'s
  `set()` copies `RefOffset(r)` and sets the rodata bit only — never `1u << (8 + slot)`, which every other
  encoder sets through `BindRef`, :1756-1761) and runtime/executor/metal_kernels.h:70 (RBASE resolves to the
  arena when neither space bit is set).
- Claim: for the six cached-attention opcodes the validator and the Metal encoder disagree on which address
  space a source ref names; the loader's "after this, Execute() dispatches blindly" (docs/runtime.md:34,
  plan_validator.h:14-16) does not hold on Metal.
- Trigger: a v17+ plan whose eval program (from v21: any program) carries
  `kAttnFwd{in[0] = MakeSourceRef(X), in[1..3], out[0] arena, out[1] = B<<32|S, out[2] = H<<32|d}` with
  `X + B*S*H*d*4` inside the bound source model. The loader accepts it (ScanSourceReads counts the extent,
  BindSourceModel checks the file covers it); the CPU backend reads `source_ + X` (cpu_backend.cc:283);
  Metal, with the source model on the GPU (`source_on_cpu_` false, the normal case), reads `arena_buf_ + X`:
  silently another tensor when X < arena size, an out-of-bounds GPU read of the arena buffer when
  X >= arena size (X may be anything below 2^48 that the source file covers — e.g. a 64 KiB arena and a
  1 GiB model).
- Reproduction (in-bounds variant, so the repro itself is safe):
  `out/review-2026-12-21/scratch/S07-verifier-loader/attn_source_metal.cc` (build line in its header; links
  build/*.o read-only). Output on this host (Apple M5):
  `validator (v28, allow_source): ACCEPTED … cpu, q = source ref 0: 1 2 3 4 3.0937 4.0937 … /
  cpu, q = ARENA ref 0 (the decoy): 1 2 3 4 5 6 7 8 / metal, q = source ref 0: 1 2 3 4 5 6 7 8 /
  metal output matches the ARENA decoy: YES`.
- Reach: needs a crafted, re-sealed plan (the seal is unkeyed) — a compiled plan never places an activation
  in the source file — plus the Metal backend and a bound source model. That is the hostile-plan case the
  load path is documented to cover, hence MEDIUM rather than LOW; not HIGH because no compiled plan meets it.
  Same omission, relaxed plans only (needs the certified/measurement permit): the relaxed GEMM's addend,
  metal_backend.mm:1674-1677 (rodata bit only).
- Why tests miss it: the only Metal test with a source ref puts it on a GEMM weight
  (test/runtime/executor/metal_backend_test.cc:2356); verifier_test's operand table
  (test/runtime/verifier/verifier_test.cc:1410-1790) proves extents per opcode but never crosses
  address space x backend; the fuzz harness executes on the CPU backend only and no fuzz unit ever executes
  a source-reading instruction (see coverage holes).
- Invariant: every address space the validator admits for an operand is resolved identically by every
  backend's encoder — or the validator admits a source ref only on the operands the compiler emits one for
  (GEMM B, the embedding table, the norm / bias vectors) and refuses it elsewhere.

### S07-verifier-loader-2 — MEDIUM — REPRODUCED (mutation) — the emit-entry bounds rule is a memory-safety rule no test can fail on
- Where: runtime/loader/contract.cc:437-442 (`RangeOk(e.arena_offset, e.byte_size, header.arena_size)` and
  the 4-byte alignment of both). The engine dereferences `arena_ + e.arena_offset` for `byte_size / 4`
  floats in RunMerge (runtime/dispatcher/update_engine.cc:1146-1152) and CommitToModel (:1241-1246) with no
  check of its own.
- Reproduction: `out/review-2026-12-21/scratch/S07-verifier-loader/mut/contract_m2.cc` is contract.cc with
  that loop deleted; relinked through `mut/link.sh` (build/*.o read-only), `seeml_verifier_test`,
  `seeml_engine_test`, `seeml_update_engine_test`, `seeml_update_system_test` and `seeml_fuzz_replay_test`
  all still pass (`mut/*.m2.log`; the mutant's binary no longer holds the string "emit entry outside the
  arena"). No test in test/ names an EmitEntry field or either message (grep).
- Why it matters: with the rule broken, a plan whose emit entry points past the arena reads out of bounds
  in RunMerge and adds whatever it read into the model file at commit. The plan-aware mutator edits
  instructions only, so the executing fuzzer reaches the emit table only through libFuzzer's byte-level
  edits (24 bytes per entry in a blob of tens of kilobytes to megabytes), and only a sanitizer build could
  notice.
- Invariant: every load-contract rule that guards a dereference has a test that fails when the rule is
  removed (one row per rule, as the operand table does for the validator's bounds).

IN PROGRESS: the same mutation sweep over the validator's aliasing proof (`return Disjoint();`), one site at
a time — first result: dropped for the whole normalization family (plan_validator.cc:594, 603, 611, 620),
all five suites pass (`mut/plan_validator_m1.cc`, `mut/*.m1.log`). Full per-site list pending
(`mut/disjoint_sweep.py`).
- L9 AccelerateGemm casts M/N/K to `int` (cpu_backend.cc:54-57) — relaxed + permit only, needs an arena
  above 8 GiB.

## What I checked and found sound

- Validator operand table vs CPU dispatch (cpu_backend.cc:321-787) and the CPU kernels' loop bounds
  (gemm.cc in the parts that index operands or size buffers: 76-189, 343-529, 567-771, 838-967;
  attention.cc 103-589; loss.cc 60-405; optimizer.cc 147-237; elementwise.cc 28-197; normalization.cc by
  its indexing lines): for every opcode the ref slot, the word/half each dimension is read from, read/write
  and element size agree, and no kernel walks past the extent the validator proved. Remainders (K % 4,
  K % 8 lane tails, the short last moment block, odd rows/columns of a tile) stay inside M, N, K, count.
- Scratch sized from plan dims: the NN panel is a fixed stack array and `FitToPanel` (kernel_policy.h:151)
  clamps any nonzero header tile into it (header tiles: zero selects the default, `gemm_tile_k % 4` is
  proven, so fit.k >= 4 and fit.n >= 1 — no zero stride, no overflow); the NT K-tiled buffers, GemmNTQ8's
  scaled rows and attention's ChunkScratch are vectors sized from the same validated dims; ctx-kl's
  `SortedIds` holds kCtxKlMaxK ids and the validator bounds k by it (plan_validator.cc:236).
- Ref decoding: validator, CpuBackend::ReadPtr, the engine's ReadPtr and Metal's BindRef all test the rodata
  bit first and mask both space bits, so a ref with bits 62 and 63 set (not kNullRef) is rodata everywhere;
  a write through a rodata or a source ref is refused (plan_validator.cc:113-118).
- `InstructionExtents::ranges[8]`: at most 6 are recorded by any opcode.
- Unchecked products at plan_validator.cc:896-898, 913, 933 are covered by the AttnGeometryOk chain / the
  16-bit packed fields; Disjoint()'s sums cannot wrap.
- Data-dependent indexing (softmax labels, embedding tokens, ctx-kl teacher ids, segment starts, the tiled
  stats start): the kernels index blindly (loss.cc:202-219, 174, 374; elementwise.cc:156) and the bindings
  hold — SoftmaxLabelsAreStaged / SoftTeacherBlockIsStaged / EmbeddingTokensAreStaged pin the operand to the
  staged slot and N to the batch (contract.cc:132-220), StagedSlotsUnwritten forbids program writes, the
  header contract keeps the slots apart and above the persistent segment (plan_contract.h:179-235), every
  staging site sits behind VerifyFeederContract (update_engine.cc:479, 993-996), and the Dataset owns its
  bytes (vectors, no mmap). A feature-row plan with label_kind 3 cannot be fed (a soft corpus is always a
  token corpus; CorpusGeometryViolation refuses) and an unknown label_kind cannot be fed at all. Starts are
  clamped in the CPU kernels (attention.cc:209-212, 463-466) and in the Metal ones; the stats start is
  clamped by AttnStatsStart / seg_start_f.
- Eval tail (plan_loader.cc:138-206 -> update_engine.cc:1044-1120): a/b/logits are arena or rodata refs
  (source refs demote the tail to kWeighted), the engine's ReadPtr resolves rodata, and every read is
  bounded by batch x width inside the instruction's proven extents.
- Unbound / short source model: Evaluate, Train and RunMerge each refuse when their programs read the
  source and none is bound (update_engine.cc:474, 983, 1124); BindSourceModel refuses a file shorter than
  `source_required` (update_engine.cc:84).
- Loader arithmetic: section sizes overflow-checked before any multiply (plan_contract.h:41-67), metadata
  offsets cannot wrap (metadata.h:207-221), AllocateArena bounds the size before rounding
  (plan_loader.cc:399-417). A truncated file fails at the size, magic, seal or section checks.
- The seal and the relaxed permit are unkeyed 64-bit hashes; docs/formats.md:48-59 says so ("accidents, not
  adversaries"), so that is the documented contract, not a finding.
- gate.cc: NaN losses fall on the refusing side (`loss < best_loss` false; TrainReport::improved() false);
  a checkpoint's window is validated to [1, kMax] before `last[count % window]` (checkpoint.cc:106) and its
  best payload to the persistent size (checkpoint.cc:155, 308).

## Performance (algorithmic)

- runtime/loader/plan_loader.cc:110-135 `ScanSourceReads` runs DescribeInstruction over all four programs a
  second time (VerifyProgram already produced every extent, contract.cc:355), and five more linear scans of
  the programs follow (CheckSoftmaxWidths, ScanSoftTeacher, ScanEvalTail, NarrowestSoftmax, VocabBound) plus
  three in PlanMetadataViolation (two QuantizedInstructions passes and RelaxedInstructions, each a memcpy
  per instruction). One pass collecting all of it would roughly halve load-time validation work; measure
  with instruction-count x DescribeInstruction calls (a counter), not a clock. Load-time only, small.
- runtime/loader/contract.cc:262-267 `LiveSegmentStarts::Step` runs `std::erase_if` over the live ranges for
  every written extent of every instruction: O(instructions x writes x live). `live_` holds one range per
  attention layer between retirements, so it is linear in practice; noted, not worth changing.

## Tests that cannot fail / coverage holes

IN PROGRESS (to be completed in the final pass).
- Fuzz harness (test/fuzz/binary_formats.cc): accepted plans ARE executed (one Train step, one Evaluate,
  one RunMerge; CI's gate greps COVERED_FUNC for ExecuteOnce / ExecuteRange), but
  1. only on the CPU backend (`UpdateEngine engine;` at :417, never SelectBackend) — no Metal encoder ever
     sees a mutated instruction;
  2. no fuzz unit executes a source-reading instruction: the plan arms pass `source_model = nullptr`
     (:707, :715), so a plan whose programs read the source is refused by Evaluate/Train/RunMerge as a
     whole, and the compile arms (which do bind the model) compile at the default f32 base, whose eval
     program has no source ref. The third address space is validated but never dispatched under a sanitizer;
  3. the synthesized corpus is all zeros (:278, :300-309; teacher ids 0..k-1), so every data-dependent
     index a kernel forms is 0 (or < k): an off-by-one in a vocabulary / class bound cannot crash;
  4. execution is skipped without a signal past the caps (:330-361: arena > 64 MiB, > 4096 instructions,
     accumulation > 8, FLOPs, no corpus fits) — `plans_accepted` still counts;
  5. ASan sees an overrun only past the allocation: the arena is rounded up to 16 KiB
     (plan_loader.cc:415-417), so a bounds rule wrong by less than the rounding slack at the arena's end is
     invisible to the executing fuzzer, as is a rodata overrun that stays inside the plan blob.
- Plan-aware mutator (test/fuzz/plan_mutate.h): one field of one instruction per edit; `imm` is never
  chosen (:100-104 pick in[], out[], flags, opcode — the comment at :98 says "the immediate"), so the
  norm-eps / GEMM-alpha rules get no plan-aware edit; "the arena's end" (:121-124) has no rodata-end or
  source-end twin; header fields and any consistent two-field edit (an instruction's N with header.batch, a
  kAttnFwdSeg with its kSegmentStarts) are left to libFuzzer's byte mutator.

## Coverage

| File | Status |
|---|---|
| runtime/verifier/plan_validator.h | FULL |
| runtime/verifier/plan_validator.cc | FULL |
| runtime/loader/plan_loader.h | FULL |
| runtime/loader/plan_loader.cc | FULL |
| runtime/loader/contract.h | FULL |
| runtime/loader/contract.cc | FULL |
| runtime/gating/gate.h | FULL |
| runtime/gating/gate.cc | FULL |
| runtime/diagnostics/diagnostic.h | FULL |
| runtime/diagnostics/executing/error.h | FULL |
| runtime/diagnostics/validating/error.h | FULL |
| test/fuzz/plan_mutate.h | FULL |
| test/fuzz/fuzz_reach.h | FULL |
| test/fuzz/binary_formats.cc | PARTIAL (120-436, 660-761; the rest by grep) |
| test/fuzz/fuzz_replay_test.cc | PARTIAL (60-130; test names and assertions by grep) |
| test/fuzz/make_seeds.py | PARTIAL (function list and the plan-seed table by grep) |
| test/runtime/verifier/verifier_test.cc | PARTIAL (1396-1525; test names and source-ref cases by grep) |
| test/tool/fuzz_seeds_test.py | PARTIAL (assertions by grep) |

Reference read (not in the slice): source/plan/instruction.h, schema.h, metadata.h,
source/contract/plan_contract.h, bounds.h, runtime/executor/cpu_backend.cc, update_kernels.h,
kernel_policy.h — in full; gemm.cc, attention.cc, loss.cc, optimizer.cc, elementwise.cc,
runtime/dispatcher/update_engine.cc, runtime/executor/metal_backend.mm, metal_kernels.h,
runtime/pipeline/dataset.{h,cc}, runtime/storage/checkpoint.cc — the parts cited above.
