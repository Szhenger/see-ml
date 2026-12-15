// =============================================================================
// seeml-abi — prints the ABI manifest: every constant, enum value and packed
// layout of the four byte formats the two planes exchange (P6, #86).
//
//   seeml-abi            > tool/seeml/abi.json
//
// The Python plane reads and writes SMF, SDS, SEEU and SEKP; until this
// tool, each of those contracts was two hand-maintained copies and a
// developer remembering to edit both. The manifest is emitted FROM the C++
// definitions — sizeof, offsetof, the enumerators themselves — committed as
// tool/seeml/abi.json, and checked twice: a Python test asserts that
// tool/seeml/formats.py agrees with it field for field, and CI regenerates
// it and fails on a diff. So a format change that forgets the other plane
// cannot merge. No arguments; deterministic output (no host facts).
// =============================================================================

#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>

#include "runtime/storage/checkpoint_format.h"
#include "runtime/pipeline/dataset.h"
#include "source/contract/plan_contract.h"
#include "source/identity/version.h"
#include "source/language/model_format.h"
#include "source/plan/opcode_names.h"
#include "source/plan/metadata.h"
#include "source/plan/update_types.h"
#include "source/recipe/recipe.h"
#include "source/statistics/screens.h"
#include "source/tokenizer/tokenizer_format.h"
#include "tool/probe_trace.h"

namespace {

namespace up = seeml::update;
namespace rt = seeml::update_rt;

bool g_first = true;
void Field(const char* name, size_t offset, size_t size) {
  std::printf("%s\n        {\"name\": \"%s\", \"offset\": %zu, \"size\": %zu}",
              g_first ? "" : ",", name, offset, size);
  g_first = false;
}

#define SEEML_FIELD(T, f) Field(#f, offsetof(T, f), sizeof(T::f))

// Every field of a packed struct, and — the point — a proof that the list
// is complete: the fields' sizes must add up to the struct's.
// (Field lists, several to a line.)
// clang-format off
#define PLAN_HEADER_FIELDS(X)                                                  \
  X(magic) X(version) X(arena_size) X(persistent_size) X(input_ref)           \
  X(input_floats) X(label_ref) X(label_bytes) X(label_kind) X(optimizer_kind) \
  X(loss_ref) X(train_instr_offset) X(train_instr_count)                      \
  X(merge_instr_offset) X(merge_instr_count) X(rodata_offset) X(rodata_size)  \
  X(persist_init_offset) X(persist_init_size) X(emit_table_offset)            \
  X(emit_count) X(lr) X(beta1) X(beta2) X(eps) X(weight_decay)                \
  X(gemm_tile_k) X(batch) X(default_steps) X(eval_instr_offset)               \
  X(eval_instr_count) X(source_model_hash) X(plan_hash) X(lr_schedule)        \
  X(gemm_tile_n) X(warmup_steps) X(min_lr_factor) X(clip_norm) X(input_kind)  \
  X(grad_accum_steps) X(seq_len) X(step_instr_offset) X(step_instr_count)     \
  X(tokenizer_hash) X(corpus_hash) X(split_seed) X(val_split_hash)            \
  X(val_frac_bits) X(data_flags)
#define INSTRUCTION_FIELDS(X) X(opcode) X(flags) X(imm) X(in) X(out)
#define EMIT_ENTRY_FIELDS(X) X(smf_data_offset) X(byte_size) X(arena_offset)
#define PLAN_METADATA_FIELDS(X)                                              \
  X(magic) X(format) X(bytes) X(recipe_hash) X(export_report_hash)           \
  X(export_flags) X(logits_parity_max_delta) X(tokenizer_parity_ids)         \
  X(ledger_count) X(reserved0) X(reserved1)
#define LEDGER_ENTRY_FIELDS(X) X(pass) X(arithmetic) X(instructions) X(why)
#define CKPT_FIELDS(X) \
  X(magic) X(version) X(plan_hash) X(step) X(persistent_size) X(payload_hash)
// clang-format on

#define SIZE_OF(T, f) +sizeof(T::f)
#define SIZE_OF_PlanHeader(f) SIZE_OF(up::PlanHeader, f)
#define SIZE_OF_UpdateInstruction(f) SIZE_OF(up::UpdateInstruction, f)
#define SIZE_OF_EmitEntry(f) SIZE_OF(up::EmitEntry, f)
#define SIZE_OF_CkptHeader(f) SIZE_OF(rt::CkptHeader, f)
#define SIZE_OF_PlanMetadata(f) SIZE_OF(up::PlanMetadata, f)
#define SIZE_OF_LedgerEntry(f) SIZE_OF(up::LedgerEntry, f)
static_assert(0 PLAN_METADATA_FIELDS(SIZE_OF_PlanMetadata) ==
                  sizeof(up::PlanMetadata),
              "PlanMetadata: the manifest's field list is incomplete");
static_assert(0 LEDGER_ENTRY_FIELDS(SIZE_OF_LedgerEntry) ==
                  sizeof(up::LedgerEntry),
              "LedgerEntry: the manifest's field list is incomplete");
static_assert(0 PLAN_HEADER_FIELDS(SIZE_OF_PlanHeader) ==
                  sizeof(up::PlanHeader),
              "PlanHeader: the manifest's field list is missing a field");
static_assert(0 INSTRUCTION_FIELDS(SIZE_OF_UpdateInstruction) ==
                  sizeof(up::UpdateInstruction),
              "UpdateInstruction: the manifest's field list is incomplete");
static_assert(0 EMIT_ENTRY_FIELDS(SIZE_OF_EmitEntry) == sizeof(up::EmitEntry),
              "EmitEntry: the manifest's field list is incomplete");
static_assert(0 CKPT_FIELDS(SIZE_OF_CkptHeader) == sizeof(rt::CkptHeader),
              "CkptHeader: the manifest's field list is incomplete");

template <typename Emit>
void Struct(const char* name, size_t size, Emit&& emit, bool last = false) {
  std::printf("      \"%s\": {\"size\": %zu, \"fields\": [", name, size);
  g_first = true;
  emit();
  std::printf("\n      ]}%s\n", last ? "" : ",");
}

struct Named {
  const char* name;
  unsigned value;
};

void Enum(const char* key, const Named* values, size_t count, bool last) {
  std::printf("    \"%s\": {", key);
  for (size_t i = 0; i < count; ++i)
    std::printf("%s\"%s\": %u", i ? ", " : "", values[i].name, values[i].value);
  std::printf("}%s\n", last ? "" : ",");
}

/// "smf", "sds" and "smtk": the model, corpus and tokenizer containers.
void PrintContainers() {
  using K = up::SmfOpKind;
  const Named smf_ops[] = {
      {"matmul", unsigned(K::kMatMul)},
      {"add_bias", unsigned(K::kAddBias)},
      {"relu", unsigned(K::kRelu)},
      {"gelu", unsigned(K::kGelu)},
      {"silu", unsigned(K::kSilu)},
      {"mul", unsigned(K::kMul)},
      {"layer_norm", unsigned(K::kLayerNorm)},
      {"add", unsigned(K::kAdd)},
      {"rms_norm", unsigned(K::kRmsNorm)},
      {"rope", unsigned(K::kRope)},
      {"attention", unsigned(K::kAttention)},
      {"embedding", unsigned(K::kEmbedding)},
  };
  static_assert(sizeof(smf_ops) / sizeof(smf_ops[0]) == up::kSmfOpKindMax + 1,
                "an SMF op kind is missing from the manifest");
  std::printf(
      "  \"smf\": {\n    \"magic\": %u, \"version\": %u, "
      "\"min_version\": %u, \"default_rope_base\": %g,\n",
      up::kSmfMagic, up::kSmfVersion, up::kSmfMinVersion,
      static_cast<double>(up::kSmfDefaultRopeBase));
  Enum("op_kinds", smf_ops, sizeof(smf_ops) / sizeof(smf_ops[0]), true);
  // SDS v4 (context distillation) appends the soft-label flag and the
  // largest k a record's teacher block may carry.
  std::printf(
      "  },\n  \"sds\": {\"magic\": %u, \"version\": %u, "
      "\"min_version\": %u, \"header_bytes\": %llu, "
      "\"header_bytes_v3\": %llu, \"flag_masked\": %u, "
      "\"label_kind_max\": %u, \"flag_soft_labels\": %u, "
      "\"soft_k_max\": %u},\n",
      rt::kSdsMagic, rt::kSdsVersion, rt::kSdsMinVersion,
      static_cast<unsigned long long>(rt::kSdsHeaderBytes),
      static_cast<unsigned long long>(rt::kSdsHeaderBytesV3),
      rt::kSdsFlagMasked, rt::kSdsLabelKindMax, rt::kSdsFlagSoftLabels,
      rt::kSdsSoftKMax);
  // The SMF tokenizer section (S2 #148): the one byte layout the Python
  // plane writes and the core reads, so its head is held to the header by
  // the same seam as the containers.
  namespace tk = seeml::tokenizer;
  std::printf(
      "  \"smtk\": {\"magic\": %u, \"version\": %u, "
      "\"head_bytes\": %llu, \"kinds\": {\"byte_level_bpe\": %u}, "
      "\"pre_tokenizers\": {\"gpt2\": %u, \"digits_then_gpt2\": %u}, "
      "\"flags\": {\"add_prefix_space\": %u, \"nfc\": %u}},\n",
      tk::kSmtkMagic, tk::kSmtkVersion,
      static_cast<unsigned long long>(tk::kSmtkHeadBytes),
      static_cast<unsigned>(tk::TokenizerKind::kByteLevelBpe),
      static_cast<unsigned>(tk::PreTokenizer::kGpt2),
      static_cast<unsigned>(tk::PreTokenizer::kDigitsThenGpt2),
      tk::kSmtkFlagAddPrefixSpace, tk::kSmtkFlagNfc);
}

/// "seeu": the plan — its header constants, instruction flags, opcodes,
/// on-disk structs, data-contract flags and metadata section.
void PrintSeeu() {
  using F = up::FusedStage;
  const Named fused[] = {
      {"end", unsigned(F::kEnd)},   {"add", unsigned(F::kAdd)},
      {"mul", unsigned(F::kMul)},   {"scale", unsigned(F::kScale)},
      {"relu", unsigned(F::kRelu)}, {"gelu", unsigned(F::kGelu)},
      {"silu", unsigned(F::kSilu)}};
  std::printf(
      "  \"seeu\": {\n    \"magic\": %u, \"version\": %u, "
      "\"oldest_readable\": %u,\n    \"rodata_bit\": %d, "
      "\"source_bit\": %d, "
      "\"rodata_alignment\": %llu, \"rodata_offset_alignment\": %llu, "
      "\"gemm_panel_floats\": %llu, \"max_grad_accum_steps\": %u,\n",
      up::kSeeuMagic, up::kSeeuVersion, up::kSeeuOldestReadable,
      std::countr_zero(up::kRodataBit), std::countr_zero(up::kSourceBit),
      static_cast<unsigned long long>(up::kSeeuRodataAlignment),
      static_cast<unsigned long long>(up::kSeeuRodataOffsetAlignment),
      static_cast<unsigned long long>(up::kDefaultGemmPanelFloats),
      up::kMaxGradAccumSteps);
  std::printf(
      "    \"flags\": {\"epilogue_bias\": %u, \"epilogue_act_shift\": "
      "%u, \"epilogue_act_mask\": %u, \"gemm_addend\": %u, "
      "\"q8_col_scale\": %u, \"relaxed\": %u},\n",
      unsigned(up::kFlagEpilogueBias), unsigned(up::kFlagEpilogueActShift),
      unsigned(up::kFlagEpilogueActMask), unsigned(up::kFlagGemmAddend),
      unsigned(up::kFlagQ8ColScale), unsigned(up::kFlagRelaxed));
  // CR1 #142: the distillation temperature's bounds, as f32 bits — the
  // exact values the validator compares against, so the Python plane's
  // copy is held to them bit for bit.
  std::printf("    \"kl_temperature_bits\": {\"min\": %u, \"max\": %u},\n",
              std::bit_cast<uint32_t>(up::kKlTemperatureMin),
              std::bit_cast<uint32_t>(up::kKlTemperatureMax));
  // Context distillation (plan v28): the version the pair arrives at, the
  // label kind that names the soft teacher block and the widest top-k an
  // instruction carries — the Python plane's reader and oracle held these
  // as literals (review 2026-12-14).
  std::printf(
      "    \"ctx_kl\": {\"version\": %u, \"label_kind\": %u, "
      "\"max_k\": %llu},\n",
      up::kSeeuCtxKlVersion, up::kLabelKindSoftTeacher,
      static_cast<unsigned long long>(up::kCtxKlMaxK));
  // 8-bit moments (plan v27, #192): the block, the floor, the codes' level
  // tables as f32 bits and the dither's hash constants — what the oracle's
  // quantizer is held to.
  std::printf(
      "    \"moments\": {\"version\": %u, \"block\": %llu, "
      "\"scale_floor_bits\": %u, \"m_max_level\": %u, "
      "\"v_max_level\": %u,\n      \"level_bits\": [",
      up::kSeeuInt8MomentsVersion,
      static_cast<unsigned long long>(up::kMomentBlock),
      std::bit_cast<uint32_t>(up::kMomentScaleFloor), up::kMomentMMaxLevel,
      up::kMomentVMaxLevel);
  for (size_t i = 0; i < 8; ++i)
    std::printf("%s%u", i ? ", " : "", up::kMomentLevelBits[i]);
  std::printf("],\n      \"threshold_bits\": [");
  for (size_t i = 0; i < 8; ++i)
    std::printf("%s%u", i ? ", " : "", up::kMomentThresholdBits[i]);
  std::printf(
      "],\n      \"dither\": {\"m\": %u, \"v\": %u, \"mix\": [%u, %u], "
      "\"bits\": %u}},\n",
      up::kMomentDitherM, up::kMomentDitherV, up::kMomentMixA, up::kMomentMixB,
      up::kMomentDitherBits);
  Enum("fused_stages", fused, sizeof(fused) / sizeof(fused[0]), false);
  std::printf(
      "    \"fused_stage\": {\"kind_mask\": %u, \"arg_shift\": %u, "
      "\"arg_mask\": %u, \"run_is_right\": %u, \"max_stages\": %zu},\n",
      unsigned(up::kFusedStageKindMask), unsigned(up::kFusedStageArgShift),
      unsigned(up::kFusedStageArgMask), unsigned(up::kFusedStageRunIsRight),
      up::kFusedMapMaxStages);
  std::printf("    \"opcodes\": {");
  for (unsigned op = 0; op <= up::kOpCodeMax; ++op)
    std::printf("%s\"%s\": %u", op ? ", " : "",
                up::OpCodeName(static_cast<uint16_t>(op)), op);
  std::printf("},\n    \"structs\": {\n");
#define X(f) SEEML_FIELD(up::PlanHeader, f);
  Struct("PlanHeader", sizeof(up::PlanHeader), [] { PLAN_HEADER_FIELDS(X) });
#undef X
#define X(f) SEEML_FIELD(up::UpdateInstruction, f);
  Struct("UpdateInstruction", sizeof(up::UpdateInstruction),
         [] { INSTRUCTION_FIELDS(X) });
#undef X
#define X(f) SEEML_FIELD(up::EmitEntry, f);
  Struct("EmitEntry", sizeof(up::EmitEntry), [] { EMIT_ENTRY_FIELDS(X) });
#undef X
#define X(f) SEEML_FIELD(up::PlanMetadata, f);
  Struct("PlanMetadata", sizeof(up::PlanMetadata),
         [] { PLAN_METADATA_FIELDS(X) });
#undef X
#define X(f) SEEML_FIELD(up::LedgerEntry, f);
  Struct("LedgerEntry", sizeof(up::LedgerEntry), [] { LEDGER_ENTRY_FIELDS(X) },
         true);
#undef X
  // The data-contract flags (v22) and the metadata section (v23, S4 / S5 /
  // S6): the manifest words the header has no room for, and the ledger.
  std::printf(
      "    },\n    \"data_flags\": {\"masked_loss\": %u, "
      "\"corpus_pinned\": %u, \"split\": %u, \"metadata\": %u},\n"
      "    \"metadata\": {\"magic\": %u, \"format\": %u, "
      "\"version\": %u, \"ledger_max\": %u,\n"
      "      \"export_flags\": {\"report\": %u, "
      "\"tokenizer_parity\": %u, \"logits_parity\": %u},\n"
      "      \"arithmetic\": {\"exact\": %u, \"reordered\": %u, "
      "\"quantized\": %u}}\n"
      "  },\n",
      up::kDataFlagMaskedLoss, up::kDataFlagCorpusPinned, up::kDataFlagSplit,
      up::kDataFlagMetadata, up::kPlanMetadataMagic, up::kPlanMetadataFormat,
      up::kSeeuMetadataVersion, up::kLedgerMaxEntries, up::kExportReportPresent,
      up::kExportTokenizerParity, up::kExportLogitsParity, up::kLedgerExact,
      up::kLedgerReordered, up::kLedgerQuantized);
}

/// "sekp": the checkpoint.
void PrintSekp() {
  std::printf(
      "  \"sekp\": {\n    \"magic\": %u, \"version\": %u, "
      "\"oldest_readable\": %u,\n    \"flags\": {\"has_val_initial\": "
      "%u, \"has_accuracy\": %u, \"has_best_payload\": %u, "
      "\"has_best\": %u, \"has_binding\": %u, \"has_windows\": %u},\n"
      "    \"header_bytes\": %llu, \"window_max\": %u,\n"
      "    \"backends\": {\"unstated\": %u, \"cpu\": %u, \"metal\": %u},\n"
      "    \"structs\": {\n",
      rt::kCkptMagic, rt::kCkptVersion, rt::kCkptOldestReadable,
      rt::kCkptHasValInitial, rt::kCkptHasAccuracy, rt::kCkptHasBestPayload,
      rt::kCkptHasBest, rt::kCkptHasBinding, rt::kCkptHasWindows,
      static_cast<unsigned long long>(rt::kCkptHeaderBytes), rt::kCkptWindowMax,
      rt::kCkptBackendUnstated, rt::kCkptBackendCpu, rt::kCkptBackendMetal);
#define X(f) SEEML_FIELD(rt::CkptHeader, f);
  Struct("CkptHeader", sizeof(rt::CkptHeader), [] { CKPT_FIELDS(X) });
#undef X
  Struct("CkptHeaderV4Tail", sizeof(rt::CkptHeaderV4Tail),
         [] { SEEML_FIELD(rt::CkptHeaderV4Tail, horizon_steps); });
  // clang-format off
#define CKPT_V5_FIELDS(X)                                                  \
  X(shuffle_origin) X(train_samples) X(val_samples) X(best_step)           \
  X(best_payload_hash) X(flags) X(val_initial_loss_bits)                   \
  X(val_initial_accuracy_bits) X(best_loss_bits) X(best_accuracy_bits)     \
  X(stale_evals)
  // clang-format on
#define SIZE_OF_V5(f) +sizeof(rt::CkptHeaderV5Tail::f)
  static_assert(0 CKPT_V5_FIELDS(SIZE_OF_V5) == sizeof(rt::CkptHeaderV5Tail),
                "a CkptHeaderV5Tail field is missing from the manifest");
#undef SIZE_OF_V5
#define X(f) SEEML_FIELD(rt::CkptHeaderV5Tail, f);
  Struct("CkptHeaderV5Tail", sizeof(rt::CkptHeaderV5Tail),
         [] { CKPT_V5_FIELDS(X) });
#undef X
  // clang-format off
#define CKPT_V6_FIELDS(X)                                                  \
  X(corpus_hash) X(split_hash) X(window_count) X(first_window_sum_bits)    \
  X(backend) X(window) X(last_losses_bits) X(header_hash)
  // clang-format on
#define SIZE_OF_V6(f) +sizeof(rt::CkptHeaderV6Tail::f)
  static_assert(0 CKPT_V6_FIELDS(SIZE_OF_V6) == sizeof(rt::CkptHeaderV6Tail),
                "a CkptHeaderV6Tail field is missing from the manifest");
#undef SIZE_OF_V6
#define X(f) SEEML_FIELD(rt::CkptHeaderV6Tail, f);
  Struct("CkptHeaderV6Tail", sizeof(rt::CkptHeaderV6Tail),
         [] { CKPT_V6_FIELDS(X) }, true);
#undef X
  std::printf("    }\n  },\n");
}

/// "recipe": every recipe field, from the compiler's own table.
void PrintRecipe() {
  // The recipe schema (S4 #150): every field's name, flag, kind and bound,
  // printed from the table the compiler applies and the runner's rules are
  // written against — the published contract of a recipe file.
  std::printf("  \"recipe\": {\"lora_rank_max\": %llu, \"fields\": [",
              static_cast<unsigned long long>(up::recipe::kLoraRankMax));
  bool first_field = true;
  for (const up::recipe::Field& f : up::recipe::kFields) {
    std::printf("%s\n    {\"name\": \"%s\", \"flag\": \"%s\", \"kind\": \"%s\"",
                first_field ? "" : ",", f.name, f.flag,
                up::recipe::KindName(f.kind));
    first_field = false;
    if (f.kind == up::recipe::Kind::kUInt)
      std::printf(", \"min\": %llu, \"max\": %llu",
                  static_cast<unsigned long long>(f.umin),
                  static_cast<unsigned long long>(f.umax));
    if (f.kind == up::recipe::Kind::kFloat)
      std::printf(
          ", \"min\": %s, \"max\": %s, \"min_open\": %s, "
          "\"max_open\": %s",
          up::recipe::Number(f.fmin).c_str(),
          up::recipe::Number(f.fmax).c_str(), f.min_open ? "true" : "false",
          f.max_open ? "true" : "false");
    if (f.kind == up::recipe::Kind::kEnum)
      std::printf(", \"choices\": \"%s\"", f.choices);
    std::printf("}");
  }
  std::printf("\n  ]},\n");
}

/// "screens": every statistics screen's rows and tables — and the
/// manifest's closing brace, since the screens are its last section.
void PrintScreens() {
  // The statistics screens (S0 #146): each screen's rows and detail tables
  // — key, kind, unit and flags — printed from the very tables the console,
  // the compile report and the device's run report render, so a report key
  // and its published name and unit cannot drift apart. Labels and
  // derivations are prose and stay out of the manifest.
  std::printf("  \"screens\": {");
  bool first_screen = true;
  for (const seeml::update::ScreenSpec* screen : seeml::update::kScreens) {
    std::printf("%s\n    \"%s\": {\"rows\": [", first_screen ? "" : ",",
                screen->name);
    first_screen = false;
    for (size_t i = 0; i < screen->rows.size(); ++i) {
      const seeml::update::StatRow& row = screen->rows[i];
      std::printf(
          "%s\n      {\"key\": \"%s\", \"kind\": \"%s\", "
          "\"unit\": \"%s\", \"verbose\": %s, \"volatile\": %s, "
          "\"optional\": %s}",
          i ? "," : "", row.key, seeml::update::StatKindName(row.kind),
          row.unit, row.flags & seeml::update::kStatVerbose ? "true" : "false",
          row.flags & seeml::update::kStatVolatile ? "true" : "false",
          row.flags & seeml::update::kStatOptional ? "true" : "false");
    }
    std::printf("],\n      \"tables\": [");
    for (size_t i = 0; i < screen->tables.size(); ++i) {
      const seeml::update::StatTable& table = screen->tables[i];
      std::printf("%s{\"key\": \"%s\", \"columns\": [", i ? ", " : "",
                  table.key);
      for (size_t c = 0; c < table.columns.size(); ++c)
        std::printf(
            "%s{\"key\": \"%s\", \"kind\": \"%s\", \"unit\": \"%s\", "
            "\"volatile\": %s}",
            c ? ", " : "", table.columns[c].key,
            seeml::update::StatKindName(table.columns[c].kind),
            table.columns[c].unit,
            table.columns[c].flags & seeml::update::kStatVolatile ? "true"
                                                                  : "false");
      std::printf("]}");
    }
    std::printf("]}");
  }
  std::printf("\n  }\n}\n");
}

}  // namespace

int main(int argc, char**) {
  if (argc != 1) {
    std::fprintf(stderr, "seeml-abi: takes no arguments\n");
    return 2;
  }
  std::printf("{\n  \"schema\": 1,\n  \"generator\": \"tool/seeml_abi.cc\",\n");
  PrintContainers();
  PrintSeeu();
  PrintSekp();
  std::printf("  \"probe_trace\": {\"magic\": %u, \"version\": %u},\n",
              seeml::tool::kProbeTraceMagic, seeml::tool::kProbeTraceVersion);
  PrintRecipe();
  PrintScreens();
  return std::ferror(stdout) ? 1 : 0;
}
