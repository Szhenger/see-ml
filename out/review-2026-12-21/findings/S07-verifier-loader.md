# S07-verifier-loader — findings

Tree: 46fd26c. Scope: runtime/verifier, runtime/loader, runtime/gating, the runtime diagnostics headers, the
verifier tests and the fuzz harness sources. Every PRODUCT file of the slice was read in full; the kernels
and the engine were read as reference where the validator's proof meets them (CPU: every operand-indexing
path; Metal: the argument packing and the address-space resolution, not the kernel bodies — S10's).

Totals: 0 HIGH, 3 MEDIUM, 2 LOW. One product defect (S07-1, reproduced on the GPU); the other MEDIUMs are
load-contract rules that guard a dereference and that no test can fail on (reproduced by mutation). I did
not find a plan-field assignment that passes validation and drives a CPU kernel out of bounds.

All reproductions live in `out/review-2026-12-21/scratch/S07-verifier-loader/` and link the existing
`build/*.o` read-only; nothing was written into build/.

## Findings

### S07-verifier-loader-1 — MEDIUM — REPRODUCED — a source ref the validator admits on a cached-attention operand is read from the ARENA by the Metal backend
- Where: runtime/verifier/plan_validator.cc:111-134 (`RefOkW` admits a source ref on ANY read operand when
  `allow_source`) and :818-881 (the read operands of kAttnFwd / kAttnFwdSeg / kAttnDP / kAttnDV / kAttnDQ /
  kAttnDK go through plain `RefOk`), against runtime/executor/metal_backend.mm:2553-2568
  (`EncodeAttentionGemm`'s `set()` copies `RefOffset(r)` and sets the rodata bit only — never
  `1u << (8 + slot)`, which every other encoder sets through `BindRef`, :1756-1761) and
  runtime/executor/metal_kernels.h:70 (RBASE resolves to the arena when neither space bit is set).
- Claim: for the six cached-attention opcodes the validator and the Metal encoder disagree on which address
  space a source ref names, so "after this, Execute() dispatches blindly" (docs/runtime.md:34,
  SPECIFICATION.md:252-256, plan_validator.h:14-16) does not hold on Metal.
- Trigger: a v17+ plan whose eval program (from v21: any program) carries
  `kAttnFwd{in[0] = MakeSourceRef(X), in[1..3] and out[0] arena, out[1] = B<<32|S, out[2] = H<<32|d}` with
  `X + B*S*H*d*4` inside the bound source model. The loader accepts it (the validator, every rule of
  VerifyExecutorContract; ScanSourceReads counts the extent and BindSourceModel checks the file covers it).
  The CPU backend reads `source_ + X` (cpu_backend.cc:283). Metal, with the source model on the GPU
  (`source_on_cpu_` false, the normal case), reads `arena_buf_ + X`: silently another tensor when
  X < arena size, an out-of-bounds GPU read of the arena buffer when X >= arena size (X is anything below
  2^48 the source file covers — e.g. a 64 KiB arena and a 1 GiB model).
- Reproduction (the in-bounds variant, so the repro itself is safe): `attn_source_metal.cc` (build line in
  its header), output in `attn_source_metal.log`, on this host (Apple M5):
  `validator (v28, allow_source): ACCEPTED` / `VerifyExecutorContract (eval program): ACCEPTED` /
  `cpu, q = source ref 0: 1 2 3 4 3.0937 4.0937 …` / `cpu, q = ARENA ref 0 (the decoy): 1 2 3 4 5 6 7 8` /
  `metal, q = source ref 0: 1 2 3 4 5 6 7 8` / `metal output matches the ARENA decoy: YES`.
  The out-of-bounds variant is READ (same code path, X >= arena size), not executed.
- Reach: the Metal backend is opt-in (`--backend metal|auto`, runtime/host/update_main.cc:552-558) and a
  source model must be bound. A crafted plan needs only a renewed seal (unkeyed) — the hostile-plan case
  the load path is documented to cover (docs/runtime.md:30). A compiled plan reaches it only if a frozen
  tensor is itself an attention operand: `--adapter-only` binds EVERY frozen weight to a source ref
  (compiler/backend/allocation/arena_binder.cc:268-272) and sema admits a constant tensor as an Attention
  input (compiler/frontend/topology/sema.cc:432-447, 600-614) — PLAUSIBLE, not built (check: an SMF whose
  Attention K is a constant, compiled `--adapter-only`, run on both backends). No LLM decoder in the tree
  has that shape, hence MEDIUM, not HIGH.
  Same omission, relaxed plans only: the relaxed GEMM's addend, metal_backend.mm:1674-1677.
- Why tests miss it: the only Metal test with a source ref puts it on a GEMM weight
  (test/runtime/executor/metal_backend_test.cc:2356); verifier_test's operand table
  (test/runtime/verifier/verifier_test.cc:1410-1790) proves extents per opcode but never crosses address
  space x backend; the fuzz harness executes on the CPU backend only and no fuzz unit ever executes a
  source-reading instruction (coverage holes, below).
- Invariant: every address space the validator admits for an operand is resolved identically by every
  backend's encoder — or the validator admits a source ref only on the operands the compiler emits one for
  and refuses it elsewhere.

### S07-verifier-loader-2 — MEDIUM — REPRODUCED (mutation) — the emit-entry bounds rule guards a dereference and no test can fail on it
- Where: runtime/loader/contract.cc:434-442 (`RangeOk(e.arena_offset, e.byte_size, header.arena_size)` and
  the 4-byte alignment of both). The engine dereferences `arena_ + e.arena_offset` for `byte_size / 4`
  floats in RunMerge (runtime/dispatcher/update_engine.cc:1146-1152) and in CommitToModel (:1235-1246, where
  the floats read are ADDED into the model file) with no check of its own on the arena side.
- Reproduction: `mut/contract_m2.cc` is contract.cc with that loop deleted. Relinked through `mut/link.sh`,
  all 34 C++ suites in build/ pass (`mut/all_suites.log`: "M2_emit_rule_removed … SURVIVES ALL"; the
  mutant binary no longer holds the string "emit entry outside the arena"). No file under test/ names an
  EmitEntry field or either message; the Python dual-loader test (test/tool/frontier_exec_test.py:1666-1702)
  alters header fields and one instruction word, never an emit entry.
- Why the fuzzer does not stand in: the plan-aware mutator edits instructions only (plan_mutate.h:48-62),
  so the emit table is reached only by libFuzzer's byte-level edits (24 bytes per entry in a blob of tens
  of kilobytes to megabytes), and only a sanitizer build would notice the read.
- Invariant: every load-contract rule that guards a dereference has a test that fails when the rule is
  removed (one row per rule, as the operand table does for the validator's bounds).

### S07-verifier-loader-3 — MEDIUM — REPRODUCED (mutation) — the class-label bound can lose the backward softmax widths, or the merge and step programs, and no test fails
- Where: runtime/loader/plan_loader.cc:245-266 (`NarrowestSoftmax`: the bound VerifyFeederContract holds
  every staged label to). CheckSoftmaxWidths (:81-103) makes the FORWARD widths agree, so what this function
  adds is exactly (a) the backward opcodes' widths and (b) a softmax that sits only in the merge or step
  program. The kernels index with the raw label: `dlogits[n * C + labels[n]] -= scale`
  (runtime/executor/loss.cc:219, :254) — an out-of-bounds WRITE when the bound is the wrong width.
- Reproduction: `mut/loader_mutants.py` — M4 (the filter keeps the two forward opcodes only) and M5 (the
  walk covers train and eval only) each pass all 34 C++ suites (`mut/all_suites.log`). Triggering inputs the
  suites lack: a plan with kSoftmaxXEntFwd C = 10 and kSoftmaxXEntBwd C = 5 fed labels in [5, 10); a
  label_kind 1 feature plan whose only softmax is in the step program fed any label >= C.
- Why the fuzzer cannot see it either: its synthesized corpus is all zeros (test/fuzz/binary_formats.cc:278,
  :300-309; teacher ids 0..k-1), so every label, token and teacher id a kernel indexes with is 0 (or < k).
  A wrong bound of any kind never forms an out-of-range index under the sanitizer.
- Invariant: the bound is the minimum over every softmax opcode of every program, and a test stages a label
  between two widths to prove it. (The token bound's twin IS held: M6, the widest table instead of the
  narrowest, is killed by seeml_engine_test.)

### S07-verifier-loader-4 — LOW — REPRODUCED (mutation) — the validator's aliasing proof is untested for 29 opcodes
- Where: runtime/verifier/plan_validator.cc, the `return Disjoint();` of each case. The rule
  (:144-171): every kernel holds its pointers SEEML_RESTRICT, so a written range overlapping another operand
  is undefined behaviour; kCopy is a memcpy.
- Reproduction: `mut/disjoint_sweep.py` replaces one `return Disjoint();` by `return {};` at a time and runs
  the verifier, engine-contract, update-engine, system and fuzz-replay suites: 24 of 39 sites survive
  (`mut/disjoint_sweep.log`); 4 of those are equivalent (kNop, kFill, kClipNorm, kRopeTable have at most one
  operand), leaving 20 real ones — lines 538 (kAddBias), 551 (kReluFwd / kGeluFwd / kSiluFwd / kScale /
  kCopy), 556 (kReduceRows), 594, 603, 611, 620 (LayerNorm and RMSNorm, both directions), 637, 644 (the
  four softmax cross-entropy opcodes), 649, 654 (MSE), 662, 669 (KL), 712 (kClipGlobal), 777 (kRopeFwd /
  kRopeBwd), 848 (kAttnFwdSeg), 864 (kAttnDV), 872 (kSoftmaxRowsBwd), 881 (kAttnDQ / kAttnDK), 903
  (kAttnFwdTiled). All 24 dropped together still pass all 34 C++ suites (`mut/all_suites.log`,
  "disjoint_all"). Controls: a wrong-dimension extent (the tiled stats checked at td) and the removed
  alignment check are both killed by seeml_verifier_test (`mut/validator_gates.log`, G5, G6).
- Why: the operand table test moves each operand to the end of its space, into rodata and into the arena
  (verifier_test.cc:1734-1769) but never onto another operand; the aliasing tests name AddEW, the GEMM bias
  and addend, the optimizer steps, FusedMap, ctx-kl, the tiled family and a few more by hand.
- LOW, not MEDIUM: the consequence class is restrict-UB / wrong numbers from a crafted plan, with every
  access still in bounds.
- Invariant: for every row of the operand table, each written operand laid over each other operand of the
  same space is refused.

### S07-verifier-loader-5 — LOW — PLAUSIBLE — the CPU's relaxed SGEMM path narrows M, N, K to `int` with no fit check
- Where: runtime/executor/cpu_backend.cc:54-57, :134-137, :154-157 (`static_cast<int>(M)` …), reached from
  :326-335, :349-357, :377-386, :396-405 under kFlagRelaxed in a SEEML_ACCELERATE build. The Metal backend
  proves the same narrowing first (`DimsFit32`, metal_backend.mm:686-807) and falls back to the CPU; the
  CPU has no such step, and the validator bounds dims by the arena only.
- Input: a relaxed kGemmNN with M = 2^32 + 8, N = K = 1 (A and C of 16 GiB each, so only a host with more
  than 32 GiB admits the arena, plan_loader.cc:409-414) under a certified or measurement permit: SGEMM
  computes 8 rows; with a bias, activation or addend the epilogue (:59-78) then walks all M rows of C over
  rows SGEMM never wrote. In bounds, wrong results. Check: run that instruction through CreateCpuBackend
  in a SEEML_ACCELERATE build on such a host. Owned by S09; recorded here because the validator is where
  the dimension could be refused.

## What I checked and found sound

- Validator vs CPU dispatch (cpu_backend.cc:321-787) and the CPU kernels' loop bounds (gemm.cc 76-189,
  343-529, 567-771, 838-967; attention.cc 103-589; loss.cc 60-405; optimizer.cc 147-237; elementwise.cc
  28-197; normalization.cc's indexing): for all 61 opcodes the ref slot, the word or half each dimension is
  read from, read/write and element size agree, and no kernel walks past the extent the validator proved.
  Remainders (K % 4, the K % 8 lane tails, odd rows and columns of a tile, the short last 8-bit moment
  block) stay inside M, N, K, count.
- Scratch sized from plan dims: the NN panel is a fixed stack array and `FitToPanel` (kernel_policy.h:151)
  clamps any nonzero header tile into it (zero selects the default; `gemm_tile_k % 4` is proven, so
  fit.k >= 4 and fit.n >= 1 — no zero stride, no divide by zero); the NT K-tiled buffers, GemmNTQ8's scaled
  rows and attention's ChunkScratch are vectors sized from the same validated dims; ctx-kl's `SortedIds`
  holds kCtxKlMaxK ids and the validator bounds k by it (plan_validator.cc:236).
- Ref decoding: the validator, CpuBackend::ReadPtr, the engine's ReadPtr and Metal's BindRef all test the
  rodata bit first and mask both space bits, so a ref with bits 62 and 63 set (not kNullRef) is rodata
  everywhere; a write through a rodata or a source ref is refused (plan_validator.cc:113-118).
- `InstructionExtents::ranges[8]`: at most 6 are recorded by any opcode. The unchecked products at
  plan_validator.cc:896-898, 913, 933 and contract.cc:273, :312 repeat products the validator already
  proved; Disjoint()'s sums cannot wrap.
- Data-dependent indexing (softmax labels, embedding tokens, ctx-kl teacher ids, segment starts, the tiled
  stats start): the kernels index blindly (loss.cc:202-219, 174, 374; elementwise.cc:156) and the bindings
  hold — the operand is pinned to the staged slot and N to the batch (contract.cc:132-220), no program
  writes a staged slot, the header contract keeps the slots apart and above the persistent segment
  (plan_contract.h:179-235), both staging sites sit behind VerifyFeederContract (update_engine.cc:479,
  993-996), and the Dataset owns its bytes (vectors, no mapping). A feature-row plan with label_kind 3
  cannot be fed (a soft corpus is always a token corpus) and an unknown label_kind cannot be fed at all.
  Starts are clamped in the CPU kernels (attention.cc:209-212, 463-466) and the Metal ones; the stats start
  by AttnStatsStart / seg_start_f.
- Eval tail (plan_loader.cc:138-206 -> update_engine.cc:1044-1120): a / b / logits are arena or rodata refs
  (a source ref demotes the tail to kWeighted), the engine's ReadPtr resolves rodata, and every read is
  bounded by batch x width inside the instruction's proven extents.
- Source model: Evaluate, Train and RunMerge each refuse when their programs read the source and none is
  bound (update_engine.cc:474, 983, 1124); BindSourceModel refuses a file shorter than `source_required`
  (:84). Metal re-validates at dispatch and refuses on failure (metal_backend.mm:2604-2608).
- Loader arithmetic and truncated files: section sizes are overflow-checked before any multiply
  (plan_contract.h:41-67), metadata offsets cannot wrap (metadata.h:207-221), AllocateArena bounds the size
  before rounding (plan_loader.cc:399-417); a short file fails at the size, magic, version, seal or section
  checks, in that order. Re-reads after validation: the header and the four programs are copies; the rodata
  (the int8 column scales the contract proved positive) is re-read from the borrowed or copy-on-write plan
  each step, and RunMerge re-checks the seal (update_engine.cc:1133) — values only, never an index.
- The seal and the relaxed permit are unkeyed 64-bit hashes; docs/formats.md:48-59 says so ("accidents, not
  adversaries"), so that is the documented contract.
- gate.cc: a NaN loss falls on the refusing side (`loss < best_loss` is false; TrainReport::improved() is
  false); a checkpoint's window is held to [1, kMax] before `last[count % window]` (checkpoint.cc:106) and
  its best payload to the persistent size (checkpoint.cc:155, :308); the engine never calls Observe or
  RestoreBest without a best state (update_engine.cc:761-771).
- Other single-rule mutants that ARE killed (seeml_engine_test): the token bound taking the widest table
  (M6), forward softmax widths disagreeing (M8), the label slot writable (M9), 8-bit moment scales outside
  the persistent segment (M10), column scales unchecked (M11), the token bound ignoring the softmax (M12).

## Performance (algorithmic)

- runtime/loader/plan_loader.cc:110-135 `ScanSourceReads` runs DescribeInstruction over all four programs a
  second time (VerifyProgram already produced every extent, contract.cc:355), and five more linear scans of
  the programs follow (CheckSoftmaxWidths, ScanSoftTeacher, ScanEvalTail, NarrowestSoftmax, VocabBound) plus
  three in PlanMetadataViolation (metadata.h:154-187, 268-279: a memcpy per instruction per pass). One pass
  that collects all of it would about halve the validation work of a load. Measure by counting
  DescribeInstruction calls per load, not with a clock. Load-time only; small beside the seal hash.
- runtime/executor/metal_backend.mm:1195-1207 `ExtentsOf` (S10's file, this slice's proof at dispatch):
  every Execute builds a 64-byte std::string key and hashes it to find extents the loader already proved
  per instruction index. An extents vector parallel to the program (filled in BeginRange, which already
  receives the span) removes one allocation-free but non-trivial hash per dispatch per step. Measure by
  dispatch count x lookups; the win is CPU-side encode time on programs of thousands of instructions.
- runtime/loader/contract.cc:262-267: `std::erase_if` over the live starts for every written extent of
  every instruction — O(instructions x writes x live), linear in practice (one live range per masked
  attention layer). Noted only.

## Tests that cannot fail / coverage holes

Beyond S07-2, -3 and -4 (mutation-proven above):

- Fuzz harness (test/fuzz/binary_formats.cc). It DOES execute accepted plans — one Train step, one
  Evaluate, one RunMerge (:326-397) — and CI's gate greps COVERED_FUNC for ExecuteOnce and ExecuteRange
  (.github/workflows/ci.yml:381-412, pipefail in force, crash-* / timeout-* / oom-* uploaded on failure), so
  a crash is not lost there. What it cannot reach:
  1. any backend but the CPU (`UpdateEngine engine;` :417, never SelectBackend) — S07-1's class;
  2. any source-reading instruction: the plan arms pass `source_model = nullptr` (:707, :715), so a plan
     whose programs read the source is refused whole by Evaluate / Train / RunMerge, and the compile arms
     (which bind the model) compile at the default f32 base, whose programs carry no source ref. The third
     address space is validated and never dispatched under a sanitizer;
  3. any nonzero data-dependent index (the all-zero corpus; S07-3);
  4. plans past the caps (:330-361: arena > 64 MiB, > 4096 instructions, accumulation > 8, the FLOP and
     touch caps, no corpus that fits) — skipped without a signal while `plans_accepted` still counts; every
     32-bit-narrowing shape lives past the arena cap;
  5. an overrun smaller than the allocation's slack: the arena is rounded up to 16 KiB
     (plan_loader.cc:415-417), so a bounds rule wrong by less than that at the arena's end is invisible to
     ASan, as is a rodata overrun that stays inside the plan blob;
  6. CommitToModel (never called), so the emit table's file side is never fuzzed.
- Plan-aware mutator (test/fuzz/plan_mutate.h): one field of one instruction per edit. `imm` is never
  chosen (:100-104 pick in[], out[], flags or the opcode, though :98 says "the immediate"), so the
  norm-epsilon and GEMM-alpha rules get no plan-aware edit; "the arena's end" (:121-124) has no rodata-end
  or source-end twin; header fields, emit entries and any consistent two-field edit (an instruction's N
  with header.batch, a kAttnFwdSeg with its kSegmentStarts) are left to libFuzzer's byte mutator.
- fuzz_replay_test.cc: "refused or run, never crash" (:714-800, :853-890) asserts only that the harness
  returns and that the reach counters move; outside a sanitizer build an out-of-bounds access inside mapped
  memory passes.
- Validator rules that survive deletion in the five nearest suites (`mut/validator_gates.log`): the
  kRopeTable opcode gate below v12 (plan_validator.cc:455-459), the masked cross-entropy opcode gate below
  v22 (:409-415), the fused clip word below v12 (:263-266), the RoPE table operand below v12 (:768-771).
  kSeeuKernelBatchVersion appears in no test; the Python suite checks its own decoder's copy of the v12
  rule (test/tool/frontier_exec_test.py:505). Corruption-detection rules, no memory at stake.
- plan_loader.cc:292-295 "token plan carries no embedding": deleted (M7), all 34 C++ suites pass. No memory
  at stake (nothing indexes with tokens in such a plan).
- Not run against the mutants: the Python tool suites (they drive the device through
  build/seeml-plan-probe). By grep none names an emit entry, alters a backward softmax's width, or overlaps
  two operands, so I do not expect them to kill M2, M4, M5 or the aliasing mutants — unverified.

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
| test/tool/fuzz_seeds_test.py | FULL (84 lines) |
| test/fuzz/binary_formats.cc | PARTIAL (120-436, 660-761; the rest by grep) |
| test/fuzz/fuzz_replay_test.cc | PARTIAL (60-130, 700-800; test names and assertions by grep) |
| test/fuzz/make_seeds.py | PARTIAL (function list and the plan-seed table 374-382, by grep) |
| test/runtime/verifier/verifier_test.cc | PARTIAL (480-524, 941-955, 1396-1790; test names, version constants and source-ref cases by grep) |

11 product files FULL; 7 test / harness files: 3 FULL, 4 PARTIAL; none NOT READ.

Reference read outside the slice — in full: source/plan/instruction.h, schema.h, metadata.h,
source/contract/plan_contract.h, bounds.h, runtime/executor/cpu_backend.cc, update_kernels.h,
kernel_policy.h, backend.h (30-221). In the parts cited: gemm.cc, attention.cc, loss.cc, optimizer.cc,
elementwise.cc, normalization.cc, runtime/dispatcher/update_engine.cc, runtime/executor/metal_backend.mm,
metal_kernels.h, runtime/pipeline/dataset.{h,cc}, runtime/storage/checkpoint.cc, docs/runtime.md 26-52,
docs/formats.md 37-59, SPECIFICATION.md 232-290, 426-462.
