#ifndef SEEML_SOURCE_PLAN_SCHEMA_H_
#define SEEML_SOURCE_PLAN_SCHEMA_H_

#include <bit>
#include <cstdint>

#include "source/plan/instruction.h"

// =============================================================================
// schema/ discipline of the plan ABI: the .seeu container — identity
// (magic, version), the master PlanHeader that addresses every section, and
// the emit table that maps trained deltas back into the source model file.
// The byte format is documented in docs/formats.md.
// =============================================================================

namespace seeml::update {

inline constexpr uint32_t kSeeuMagic = 0x55454553;  // "SEEU" little-endian
// v2: eval program section, plan/model integrity hashes, LR schedule fields,
// int8-quantized rodata opcodes. v1 plans are not accepted by the v2 runtime
// (they lack the integrity contract); recompile the plan.
// v3: source_model_hash is computed with ContentHash64 (the parallel model
// identity hash, source/identity/hash.h) instead of plain Fnv1a64. Older
// plans are rejected by the version gate; recompile the plan.
// v4: plan_hash is computed with PlanSelfHash (the chunked parallel form of
// the same fold, hash field zeroed) instead of a serial Fnv1a64 pass over
// the whole blob. Older plans are rejected by the version gate; recompile.
// v5: UpdateInstruction::flags carries fused GEMM epilogues (instruction.h).
// A pre-v5 runtime ignores flags entirely and would silently skip the fused
// bias/activation — exactly the misread the version gate exists to reject —
// so plans that may set flags must declare v5. From v5 on the validator
// rejects unknown flag bits, keeping every future flag loud.
// v6: the transformer opcode family (RMSNorm, RoPE, causal attention and
// its backward primitives — instruction.h). Additive: no existing field
// changes meaning, so the readable floor stays. The validator rejects the
// new opcodes in any pre-v6 plan — no pre-v6 compiler emits them, so their
// appearance there is corruption, not a feature.
// v7: token-native input. Two fields carved from reserved (zero = the
// pre-v7 behavior, so the floor stays): input_kind (0 = f32 feature rows,
// 1 = i32 token ids) and seq_len (rows per sequence; the feeder serves
// batch/seq_len token records per step). One new opcode, kEmbedFwd, gated
// exactly like the v6 family.
// v8: the distillation loss carries its scale. The high 32 bits of the
// kKLDistill{Fwd,Bwd} temperature word hold the f32 bits of a loss scale
// the compiler sets to T^2 (Hinton et al.'s convention, so the soft-target
// gradient stays commensurate with a hard-label term as T varies). Additive:
// pre-v8 plans have a zero high word, which the runtime reads as 1.0 — the
// unscaled divergence they were compiled for, bit-for-bit. A pre-v8 runtime
// would silently drop the scale, which is why plans that carry it declare
// v8 (and are rejected by older runtimes as newer than they can prove).
// v9: gradient accumulation (roadmap 2a). Three fields carved from zeros:
// grad_accum_steps (pad4; 0 or 1 = the pre-v9 one-batch step), and the
// step program's offset/count (reserved[0..1]). When grad_accum_steps > 1
// the train section holds the GRAD program (forward + backward + one
// kAccumulate per parameter into a persistent accumulator) and the step
// section holds the optimizer program (clip on the accumulator, the step
// on it, kFill it to zero); the runtime runs G grad executions per
// optimizer step. One new opcode, kAccumulate, gated like the v6 family.
// Additive: a v9 plan with G = 1 has an empty step section and the very
// same monolithic train program a v8 compiler emitted.
// v10: bf16 frozen weights (roadmap 2c). Two opcodes, kGemmNNBF16 and
// kGemmNTBF16, whose B operand is bfloat16 rodata widened exactly to f32
// inside the kernel — half the bytes of f32 with f32's exponent range and
// 8 bits of mantissa (the q8 path stays for 4x). Compute is unchanged f32.
// Additive: no field changes; the opcodes are gated like the v6 family.
// v11: the CPU GEMM tile geometry is a plan property. Two u32 fields carved
// from the header's two pad words: gemm_tile_k (pad2) and gemm_tile_n
// (pad3). The compiler decides them — from a measured, host-keyed
// kernel-policy table (tool/autotune.py) or the kernel defaults — and the
// CPU backend runs its blocked GEMM cores with them; zero selects the
// runtime's compiled-in default (the pre-v11 behavior, so the floor
// stays). Bits never depend on the geometry (kernel_policy.h); the
// validator proves the K tile a multiple of the 4-wide unroll, the only
// contract the kernels have. A pre-v11 runtime would ignore the fields and
// run its defaults — a throughput difference, never a misread — but the
// version gate rejects v11 plans there regardless, as always for a newer
// format.
// v12: the bitwise-safe kernel batch (E3). One opcode, kRopeTable, plus an
// optional third operand on kRopeFwd/kRopeBwd naming its result; and an
// optional clip threshold in out[1] of kSgdStep/kAdamWStep that folds the
// preceding kClipNorm into the step. Additive, in instruction words that
// were kNullRef / zero in every earlier plan, so the header is unchanged
// and the floor stays; the validator rejects all three below v12. Results
// are bit-identical to the v11 programs they replace.
// v13: kFusedMap (E4, roadmap Phase 1b) — a chain of elementwise
// instructions as one. Additive, one opcode, rejected below v13;
// bit-identical to the sequence it replaces.
// v14: the GEMM addend (E10) — kFlagGemmAddend on the f32 GEMMs (kGemmNN,
// kGemmNT, kGemmTN), C = D + A@B with D in the free in[3]. Additive, one
// flag bit, rejected below v14; bit-identical to the GEMM + kAddEW pair it
// replaces.
// v15: tiled attention (E11) — kAttnFwdTiled / kAttnDQTiled / kAttnDKTiled
// / kAttnDVTiled, four opcodes that keep O(B·H·S) attention state instead
// of the O(B·H·S²) probability cache. Additive, rejected below v15;
// bit-identical to the cached family they stand in for.
// v16: the normalization epsilon (P7, #96) — the instruction's former pad
// word is `imm`, and kLayerNormFwd / kRmsNormFwd carry the epsilon's f32
// bits in it (0 = 1e-5, what every earlier plan meant). Additive: a
// nonzero imm anywhere else, or below v16, is corruption.
// v17: score what ships (E12, #95) — a third address space for tensor refs,
// the source model file (kSourceBit), admitted in the eval program only:
// under --quantize-base / --bf16-base the eval program reads the student's
// frozen weights as the f32 the commit patches, not as the plan's narrow
// copies, so every gate and best-state evaluation scores the function that
// ships. The q8 GEMMs also take a per-output-column scale vector (a rodata
// ref in in[3] where the per-tensor scale bits were). Rejected below v17.
// v18: relaxed arithmetic (F2 #130 / F4 #132) — kFlagRelaxed on the six
// frozen-weight GEMMs (f32, int8, bf16 weights; NN and NT), in the train
// and step programs only: the backend may run the product on a certified
// relaxed kernel (Metal tensor ops over bf16-rounded activations and the
// exact stored weight; Accelerate on the CPU) or on the exact kernel.
// Additive, one flag bit, rejected below v18 and in the eval program; the
// old path never emits it, and a package carries it only beside a numerics
// certificate. No header change: no spare word remains (see below).
// v19: the GEMM alpha (F7 #138) — kGemmNN / kGemmNT / kGemmTN carry a
// scalar alpha's f32 bits in `imm` (0 = 1.0, what every earlier plan
// meant): C = alpha * A @ B [+ D]. The LoRA lowering's two rank-r kScale
// instructions per site per step ride their GEMMs instead. Additive, no
// header change; a nonzero imm on the three f32 GEMMs below v19, beside
// kFlagRelaxed, or on the int8 / bf16 forms is corruption; the CPU's v19
// program computes the v18 program's bits for every alpha.
// v20: relaxed tiled attention (F3 #131) — kFlagRelaxed also on the four
// tiled attention opcodes (47-50), in the train and step programs only:
// the backend may run them on a relaxed kernel (Metal: the blocked passes'
// products on simdgroup_matrix tiles, a different f32 summation order) or
// on the exact one. Additive, one more opcode set for the same bit,
// rejected below v20 and in the eval program; the CPU always runs the
// exact family, and a package carries the bit only beside a numerics
// certificate that priced the attn.*.tiled sites. No header change.
// v21: the adapter-only plan (F6 #134) — source refs (bit 62) are admitted
// in every program, not the eval program alone: the compiler's
// --adapter-only binds every frozen weight (the embedding table too) to its
// f32 payload in the model file the plan is bound to by hash, and the plan
// carries no rodata — instructions, the adapters' initial image and the
// emit table, at adapter scale. Reads only, as before; the validator still
// refuses a source ref as a destination, the header's I/O slots refuse
// one, and BindSourceModel checks the file covers every program's extent.
// No header change; rejected below v21 outside the eval program.
// v22: the data contract (S2 #148 / S3 #149) — the header grows from 280
// to 320 bytes, into the padding every plan since G1b-2 has carried before
// its first 64-aligned section (no section offset moves): the tokenizer
// identity the corpus must match (`tokenizer_hash`, the ContentHash64 of
// the SMF tokenizer section; 0 = unbound), the canonical corpus's hash as
// provenance (`corpus_hash`, enforced only when `kDataFlagCorpusPinned`),
// the held-out split as a function the device recomputes — `split_seed`,
// the fraction's f32 bits (`val_frac_bits`) and the hash over the sorted
// held-out record indices (`val_split_hash`) under `kDataFlagSplit` — and
// `data_flags`, where `kDataFlagMaskedLoss` says the labels carry -1 for
// positions the loss ignores (the masked cross-entropy opcodes). Every
// field is zero below v22, which the load contract proves; a v21 runtime
// never reads them, and a v22 runtime reads a v21 plan's zero padding as
// "feature absent". The readable floor stays at v4.
// v24 (#190): the global-norm clip — kSqNormAccum and kClipGlobal, two
// opcodes the validator refuses below v24. No header field and no section
// changes; a plan that does not clip globally is the v23 plan with its
// version word raised.
// v25 (#191): the attention segment mask — kSegmentStarts and kAttnFwdSeg,
// refused below v25; no header field and no section changes.
// v26 (#191, step 2): the segment mask on the tiled attention family —
// kAttnFwdTiledSeg, refused below v26. The stats row's fourth float, a pad
// until now, is the row's document start (0 from an unmasked forward), and
// the tiled backward opcodes 48-50 honor it: a v26 runtime given a plan
// without the mask reads zeros there and computes the v25 bits. No header
// field and no section changes.
// v27 (S5 #192): 8-bit AdamW moments — kAdamW8Step, refused below v27, and
// the ledger's third arithmetic, kLedgerQuantized (source/plan/
// metadata.h). No header field and no section changes. A plan that does
// not carry the opcode is written at v26 (kSeeuPreInt8MomentsVersion), byte
// for byte the plan the v26 compiler wrote: the compiler stamps the oldest
// version whose vocabulary a plan uses, from this one on, so a v26 runtime
// keeps running every plan that does not opt into the narrower state.
// v28 (context distillation): the ctx-kl pair (opcodes 59/60), refused
// below v28, and label_kind 3 — the label slot holds the sparse teacher
// block after the labels. No header field and no section changes; the
// compiler stamps 28 only on a plan that carries the pair.
inline constexpr uint32_t kSeeuVersion = 28;
inline constexpr uint32_t kSeeuGlobalClipVersion = 24;
inline constexpr uint32_t kSeeuSegmentMaskVersion = 25;
inline constexpr uint32_t kSeeuTiledSegmentMaskVersion = 26;
inline constexpr uint32_t kSeeuInt8MomentsVersion = 27;
inline constexpr uint32_t kSeeuPreInt8MomentsVersion = 26;
// v28: context distillation — the ctx-kl loss pair (opcodes 59/60) over the
// sparse teacher block staged in the label slot (label_kind 3). A plan
// without the pair keeps its v26/v27 stamp, byte for byte.
inline constexpr uint32_t kSeeuCtxKlVersion = 28;

// The version that grew the header with the data contract.
inline constexpr uint32_t kSeeuDataContractVersion = 22;
// PlanHeader::data_flags bits.
// labels carry -1 = ignore
inline constexpr uint32_t kDataFlagMaskedLoss = 1u << 0;
// corpus_hash is enforced
inline constexpr uint32_t kDataFlagCorpusPinned = 1u << 1;
// a compiled held-out split
inline constexpr uint32_t kDataFlagSplit = 1u << 2;
// v23 (S4 #150 / S5 #151 / S6 #152): the plan carries a metadata section —
// the identity manifest's remaining words and the reduction-order ledger —
// at the first 64-aligned byte after the emit table (source/plan/
// metadata.h). The header stays 320 bytes and no section moves; a plan
// without the flag is read as every plan before v23 was.
inline constexpr uint32_t kDataFlagMetadata = 1u << 3;
inline constexpr uint32_t kSeeuMetadataVersion = 23;
inline constexpr uint32_t kDataFlagsMask = kDataFlagMaskedLoss |
                                           kDataFlagCorpusPinned |
                                           kDataFlagSplit | kDataFlagMetadata;

// The version that admitted source refs in every program (adapter-only).
inline constexpr uint32_t kSeeuSourceWeightsVersion = 21;

// The version that admitted kFlagRelaxed on the tiled attention opcodes.
inline constexpr uint32_t kSeeuRelaxedAttentionVersion = 20;

// The version that gave the f32 GEMMs' imm word meaning as alpha.
inline constexpr uint32_t kSeeuGemmAlphaVersion = 19;

// The version that admitted kFlagRelaxed.
inline constexpr uint32_t kSeeuRelaxedVersion = 18;

// The version that introduced source refs and per-column int8 scales.
inline constexpr uint32_t kSeeuShippedEvalVersion = 17;

// The version that gave the instruction's imm word meaning.
inline constexpr uint32_t kSeeuNormEpsVersion = 16;

// The version that introduced the tiled attention family.
inline constexpr uint32_t kSeeuTiledAttentionVersion = 15;

// The version that introduced kFlagGemmAddend.
inline constexpr uint32_t kSeeuGemmAddendVersion = 14;

// The version that introduced kFusedMap.
inline constexpr uint32_t kSeeuFusedMapVersion = 13;

// The version that introduced kRopeTable, the RoPE table operand and the
// fused clip word on the optimizer steps.
inline constexpr uint32_t kSeeuKernelBatchVersion = 12;

// The version that made the GEMM tile fields meaningful: below it they are
// pad words and must be zero.
inline constexpr uint32_t kSeeuGemmTilesVersion = 11;

// The capacity, in f32 elements, of the packed B panel the CPU NN core
// copies each (K tile x N tile) of B into: the runtime's default, and the
// number the compiler's analytic tiling model (SuggestGemmTiling) is
// derived against — one constant for both planes, so the model cannot
// describe a kernel the runtime does not have (that was #90). A package
// may shrink the runtime's panel (-DSEEML_GEMM_PANEL_FLOATS); the header's
// tiles are then clamped to it, which changes traversal, never bits.
inline constexpr uint64_t kDefaultGemmPanelFloats = 8192;  // 32 KiB

// The version that introduced the bf16 GEMM opcodes.
inline constexpr uint32_t kSeeuBf16Version = 10;

// The version that introduced gradient accumulation and kAccumulate.
inline constexpr uint32_t kSeeuGradAccumVersion = 9;

// The most micro-batches one optimizer step may accumulate (#223): the
// header's grad_accum_steps above it is refused at load (the shared header
// contract), and the recipe's grad_accum field holds the same maximum, so
// the compiler refuses what the device would. The engine runs that many
// passes of the train program inside one step, and a stop is polled only at
// step boundaries: unbounded, one flipped bit made a step of 2^30 passes.
// No setting in the tree accumulates more than 4; 2^16 is four orders of
// magnitude of headroom over that, and 2^14 times fewer passes per step
// than the flip the fuzzer found. The ABI manifest publishes it.
inline constexpr uint32_t kMaxGradAccumSteps = 65536;

// Section alignment. Every section starts 64-byte aligned (one cache line);
// rodata additionally starts on a 16 KiB boundary and the blob is padded to
// a 16 KiB multiple, so a page-aligned embedded plan (the .incbin stub)
// lets a GPU backend wrap the frozen weights as a zero-copy shared buffer.
// Alignment is a layout property the header's explicit offsets already
// describe — an older runtime reads such a plan unchanged — so it needs no
// version bump.
inline constexpr uint64_t kSeeuRodataAlignment = 16384;

// What the load contract proves of the rodata section's offset (CR2 #143
// N05): every rodata ref is relative to it, so a misaligned section puts a
// 4-aligned ref's data misaligned in memory, and 16 bytes is what every
// kernel's vector path may assume at most. Weaker than the emitter's
// 16 KiB above: a plan the compiler did not lay out needs only this. The
// ABI manifest publishes it, so the Python plane's reader holds the same.
inline constexpr uint64_t kSeeuRodataOffsetAlignment = 16;

// The version that introduced the distillation loss scale: plans below it
// must carry a zero high word on the KL temperature operand, and are
// validated to.
inline constexpr uint32_t kSeeuKlScaleVersion = 8;

// The version that introduced the transformer opcodes: plans below it must
// not carry them, and are validated to.
inline constexpr uint32_t kSeeuTransformerVersion = 6;

// The version that introduced token-native input and kEmbedFwd.
inline constexpr uint32_t kSeeuTokenVersion = 7;

// The version that introduced instruction flags: plans below it must carry
// flags == 0 on every instruction, and are validated to.
inline constexpr uint32_t kSeeuFlagsVersion = 5;

// Version negotiation policy. The runtime accepts every version in
// [kSeeuOldestReadable, kSeeuVersion], not just the version it was built
// at — a fleet's deployed runtimes must not be stranded by every format
// bump. The two constants move under different rules:
//   - An ADDITIVE change — new fields carved out of `reserved`, with zero
//     meaning "feature absent" — bumps kSeeuVersion only. Older plans keep
//     loading; their zeroed fields select the pre-change behavior.
//   - A SEMANTIC break — a field changes meaning or layout, as v3 did to
//     source_model_hash — raises kSeeuOldestReadable to the breaking
//     version, because misreading an old plan is worse than rejecting it.
// v1..v3 are below the floor: v1 lacks the integrity contract entirely, a
// v2 source_model_hash would mis-verify under v3's hash, and a v3 plan_hash
// (serial Fnv1a64) can never match the v4 PlanSelfHash the loader verifies
// unconditionally — admitting v3 would misreport every genuine v3 plan as
// corrupt instead of unsupported. Newer plans than the runtime are always
// rejected — forward compatibility cannot be proven from an unknown format.
inline constexpr uint32_t kSeeuOldestReadable = 4;
static_assert(kSeeuOldestReadable <= kSeeuVersion,
              "the readable floor cannot exceed the current version");

// The plan is serialized by memcpy of host integers/structs; the documented
// on-disk contract is little-endian. Big-endian hosts need byte-swapping I/O.
static_assert(std::endian::native == std::endian::little,
              ".seeu plan serialization assumes a little-endian host.");

#pragma pack(push, 1)

/// Master header at byte 0 of a .seeu plan.
struct PlanHeader {
  uint32_t magic = kSeeuMagic;
  uint32_t version = kSeeuVersion;

  // Runtime memory contract (known before the device commits to the update).
  uint64_t arena_size = 0;       // total mutable arena bytes to allocate
  uint64_t persistent_size = 0;  // prefix of the arena that is checkpointed
                                 // (LoRA params + optimizer state)

  // I/O slots inside the arena, filled by the data feeder each step.
  uint64_t input_ref = kNullRef;
  uint64_t input_floats = 0;  // batch * input_dim
  uint64_t label_ref = kNullRef;
  uint64_t label_bytes = 0;  // bytes copied per batch
  uint32_t label_kind = 0;  // 0 = none, 1 = class indices (i32), 2 = dense f32,
                            // 3 = class labels + sparse teacher block (v28)
  uint32_t optimizer_kind = 1;  // OptimizerKind; any other word is refused

  uint64_t loss_ref = kNullRef;  // scalar loss slot (read after each step)

  // Program sections (absolute file offsets inside the plan blob).
  uint64_t train_instr_offset = 0;
  uint64_t train_instr_count = 0;
  uint64_t merge_instr_offset = 0;
  uint64_t merge_instr_count = 0;
  uint64_t rodata_offset = 0;  // frozen source (+teacher) weights
  uint64_t rodata_size = 0;
  // The initial image the loader copies to the arena's first bytes (the
  // rest starts zeroed). The compiler writes persistent_size bytes; the
  // load contract holds the image inside the plan and no larger than the
  // persistent segment, so no byte of it reaches a staged slot.
  uint64_t persist_init_offset = 0;
  uint64_t persist_init_size = 0;
  uint64_t emit_table_offset = 0;  // EmitEntry[emit_count]
  uint64_t emit_count = 0;

  // Optimizer hyperparameters (single parameter group).
  float lr = 1e-3f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float weight_decay = 0.01f;
  // --- v11: the K tile of the CPU blocked GEMM (0 = the runtime default).
  uint32_t gemm_tile_k = 0;

  uint64_t batch = 0;
  uint64_t default_steps = 0;

  // --- v2: evaluation program (forward + loss only, no parameter mutation).
  // Used for held-out validation gating; shares the training arena binding.
  uint64_t eval_instr_offset = 0;
  uint64_t eval_instr_count = 0;

  // --- v2: integrity binding (source/identity/hash.h).
  // ContentHash64 (v3) of the source .smf file this plan was compiled from;
  // CommitToModel refuses to patch a file whose bytes hash differently.
  // 0 = unbound (the model was built in memory, not loaded from a file).
  uint64_t source_model_hash = 0;
  // Hash of the entire plan blob with this field zeroed; verified on load.
  // Also the identity that checkpoints bind to.
  uint64_t plan_hash = 0;

  // --- v2: LR schedule (applied by the runtime on top of `lr`).
  uint32_t lr_schedule = 0;  // LrSchedule; any other word is refused
  // --- v11: the N tile of the CPU blocked GEMM (0 = the runtime default).
  uint32_t gemm_tile_n = 0;
  uint64_t warmup_steps = 0;
  float min_lr_factor = 0.0f;
  // Per-tensor gradient clip threshold baked into the instruction stream;
  // recorded here for introspection (seeu-dump). 0 = no clipping.
  float clip_norm = 0.0f;

  // --- v7: token-native input (both zero = pre-v7 f32-feature behavior).
  // input_kind 1 means the input slot holds i32 token ids; seq_len is the
  // rows-per-sequence the feeder contract and the attention geometry agree
  // on (nonzero exactly when input_kind == 1 or the model is sequential).
  uint32_t input_kind = 0;
  // --- v9: micro-steps per optimizer step (0 or 1 = none; then the step
  // section below is empty and the train section is one whole step).
  uint32_t grad_accum_steps = 0;
  uint64_t seq_len = 0;

  // --- v9: the optimizer (step) program, present iff grad_accum_steps > 1.
  uint64_t step_instr_offset = 0;
  uint64_t step_instr_count = 0;

  // --- v22: the data contract (S2 #148 / S3 #149); all zero below v22.
  uint64_t tokenizer_hash = 0;  // the SMF tokenizer section's hash; 0 = unbound
  uint64_t corpus_hash = 0;  // the canonical corpus compiled over (provenance)
  uint64_t split_seed = 0;   // the held-out partition's seed
  uint64_t val_split_hash = 0;  // hash over the sorted held-out record indices
  uint32_t val_frac_bits = 0;   // f32 bits of the held-out fraction
  uint32_t data_flags = 0;      // kDataFlag*
};

/// Maps a trained weight delta in the arena to the byte range it updates
/// inside the source model file. Commit applies W'[i] = W[i] + delta[i]
/// elementwise over the f32 range — the file's pristine weights are the
/// base, so a quantized plan never bakes its quantization error into the
/// committed model.
struct EmitEntry {
  uint64_t smf_data_offset = 0;  // absolute offset of W inside the source .smf
  uint64_t byte_size = 0;        // f32 byte length of the weight
  uint64_t arena_offset = 0;  // where delta = (α/r)·A@B lives after RunMerge()
};

#pragma pack(pop)

// The header layout is the compiler↔runtime ABI. Additive version bumps
// carve new fields out of `reserved` or pad words and MUST NOT change the
// offset of any existing field — v7/v9 carved reserved[4] into input_kind /
// grad_accum_steps / seq_len / step_instr_offset+count and v11 carved the
// two pad words into the GEMM tiles. v22 grew the header from 280 to 320
// bytes: the first section of every plan starts at AlignUp(header, 64) =
// 320, so the forty bytes were zero padding in every earlier plan, which
// is exactly what a v22 reader takes them for. The next growth past 320
// moves every section and is a layout change, not an additive one.
// Compiler-enforce it rather than argue it.
static_assert(sizeof(PlanHeader) == 320,
              "PlanHeader layout is part of the ABI.");
static_assert(sizeof(EmitEntry) == 24, "EmitEntry layout is part of the ABI.");

}  // namespace seeml::update

#endif  // SEEML_SOURCE_PLAN_SCHEMA_H_
