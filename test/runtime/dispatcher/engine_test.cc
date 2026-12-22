// =============================================================================
// Engine tests: the subsystem usage contracts the engine enforces at each
// boundary (plan / executor / feeder), the diagnostics contract at the
// engine's Train boundary, and the runtime unit registry.
// =============================================================================

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <span>
#include <string>

#include "compiler/driver/update_compiler.h"
#include "runtime/loader/contract.h"
#include "source/contract/plan_contract.h"
#include "runtime/dispatcher/update_engine.h"
#include "source/identity/hash.h"
#include "source/plan/update_types.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"
#include "test/support/scoped_temp_dir.h"

namespace {

using namespace seeml::update_rt;
namespace up = seeml::update;
using seeml::testing::BaseConfig;
using seeml::testing::MakeClassificationData;
using seeml::testing::MakeMlp;

constexpr int64_t kInDim = 6;
constexpr int64_t kHidden = 10;
constexpr int64_t kOutDim = 3;
constexpr int64_t kBatch = 4;

up::PlanHeader HeaderOf(const up::CompiledUpdate& compiled) {
  up::PlanHeader h;
  std::memcpy(&h, compiled.plan.data(), sizeof(h));
  return h;
}

// =============================================================================
// The diagnostics contract
// =============================================================================

TEST(EngineContract, RecognizesEveryRegisteredUnit) {
  EXPECT_TRUE(WellFormedDiagnostic("Dataset: bad magic in 'c.sds'"));
  EXPECT_TRUE(WellFormedDiagnostic("PlanValidator: unknown opcode 9"));
  EXPECT_TRUE(WellFormedDiagnostic("UpdateEngine: no plan loaded"));
  EXPECT_TRUE(WellFormedDiagnostic("DurableIO: cannot write '/x'"));
  EXPECT_TRUE(WellFormedDiagnostic("Checkpoint: payload is corrupt"));
}

TEST(EngineContract, RejectsUnattributableDiagnostics) {
  EXPECT_FALSE(WellFormedDiagnostic("something went wrong"));
  EXPECT_FALSE(WellFormedDiagnostic("Frobnicator: unknown unit"));
  EXPECT_FALSE(WellFormedDiagnostic("Dataset"));
  EXPECT_FALSE(WellFormedDiagnostic("Dataset: "));
  EXPECT_FALSE(WellFormedDiagnostic(""));
}

// =============================================================================
// The plan boundary
// =============================================================================

TEST(EngineContract, PlanContractAcceptsACompiledPlanAndCatchesCorruption) {
  up::SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 1);
  ASSERT_OK_AND_ASSIGN(up::CompiledUpdate compiled,
                       up::UpdateCompiler(BaseConfig(kBatch)).Compile(model));
  const up::PlanHeader good = HeaderOf(compiled);
  EXPECT_TRUE(VerifyPlanContract(good, compiled.plan.size()).has_value());

  up::PlanHeader oversized = good;
  oversized.persistent_size = oversized.arena_size + 1;
  const auto r_seg = VerifyPlanContract(oversized, compiled.plan.size());
  ASSERT_FALSE(r_seg.has_value());
  EXPECT_TRUE(WellFormedDiagnostic(r_seg.error()));
  EXPECT_NE(r_seg.error().find("persistent segment exceeds arena"),
            std::string::npos);

  up::PlanHeader escaped = good;
  escaped.train_instr_offset = compiled.plan.size();
  EXPECT_FALSE(VerifyPlanContract(escaped, compiled.plan.size()).has_value());
}

TEST(EngineContract, HeaderHyperparametersAreFiniteAndInRange) {
  // CR1 #142: the step kernels consume the header's floats blindly, so the
  // load refuses any that is not finite and within the range the compiler
  // accepts — by field name.
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.batch = 4;
  header.input_floats = 16;
  header.arena_size = 4096;
  header.input_ref = up::MakeArenaRef(0);
  header.loss_ref = up::MakeArenaRef(256);
  constexpr uint64_t kPlanSize = 65536;
  ASSERT_OK(VerifyPlanContract(header, kPlanSize));
  const float nan = std::bit_cast<float>(0x7FC00000u);
  struct Case {
    const char* name;
    void (*set)(up::PlanHeader&, float);
    std::vector<float> bad;
    std::vector<float> good;
  };
  const Case cases[] = {
      {"lr",
       [](up::PlanHeader& h, float v) { h.lr = v; },
       {0.0f, -1e-3f, nan, INFINITY},
       {1e-3f, 1.0f}},
      {"beta1",
       [](up::PlanHeader& h, float v) { h.beta1 = v; },
       {1.0f, -0.1f, nan},
       {0.0f, 0.9f}},
      {"beta2",
       [](up::PlanHeader& h, float v) { h.beta2 = v; },
       {1.0f, 1.5f, nan},
       {0.999f}},
      {"eps",
       [](up::PlanHeader& h, float v) { h.eps = v; },
       {0.0f, -1e-8f, nan},
       {1e-8f}},
      {"weight_decay",
       [](up::PlanHeader& h, float v) { h.weight_decay = v; },
       {-0.01f, nan, INFINITY},
       {0.0f, 0.01f}},
      {"clip_norm",
       [](up::PlanHeader& h, float v) { h.clip_norm = v; },
       {-1.0f, nan, INFINITY},
       {0.0f, 1.0f}},
      {"min_lr_factor",
       [](up::PlanHeader& h, float v) { h.min_lr_factor = v; },
       {-0.1f, 1.5f, nan},
       {0.0f, 1.0f}},
  };
  for (const Case& c : cases) {
    for (const float v : c.bad) {
      up::PlanHeader h = header;
      c.set(h, v);
      EXPECT_ERROR_CONTAINS(VerifyPlanContract(h, kPlanSize), c.name);
    }
    for (const float v : c.good) {
      up::PlanHeader h = header;
      c.set(h, v);
      EXPECT_OK(VerifyPlanContract(h, kPlanSize));
    }
  }
}

// =============================================================================
// The executor boundary
// =============================================================================

TEST(EngineContract, ExecutorContractSpeaksAsThePlanValidator) {
  up::UpdateInstruction bogus{};
  bogus.opcode = 0xFFFF;
  up::PlanHeader header{};
  header.arena_size = 1024;

  const auto r =
      VerifyExecutorContract(std::span(&bogus, 1), {}, {}, {}, {}, {}, header);
  ASSERT_FALSE(r.has_value());
  EXPECT_TRUE(WellFormedDiagnostic(r.error()));
  EXPECT_EQ(r.error().find("PlanValidator: "), 0u);
}

TEST(EngineContract, ExecutorContractHoldsEveryEmitEntryInsideTheArena) {
  // RunMerge and CommitToModel read arena + arena_offset for byte_size / 4
  // floats with no check of their own: this rule is their bounds proof.
  // Until 2026-12-22 no test named it, and deleting it failed nothing
  // (review 2026-12-21, S07-2).
  up::PlanHeader header{};
  header.arena_size = 1024;
  const auto verdict = [&](uint64_t arena_offset, uint64_t byte_size) {
    const up::EmitEntry entry{.smf_data_offset = 0,
                              .byte_size = byte_size,
                              .arena_offset = arena_offset};
    return VerifyExecutorContract({}, {}, {}, {}, std::span(&entry, 1), {},
                                  header);
  };
  EXPECT_OK(verdict(0, 1024));  // the whole arena
  EXPECT_OK(verdict(1016, 8));  // flush against its end
  EXPECT_ERROR_CONTAINS(verdict(1016, 12), "emit entry outside the arena");
  EXPECT_ERROR_CONTAINS(verdict(1024, 4), "emit entry outside the arena");
  // The sum of offset and size wraps: the rule must not form it.
  EXPECT_ERROR_CONTAINS(verdict(UINT64_MAX - 3, 8),
                        "emit entry outside the arena");
  EXPECT_ERROR_CONTAINS(verdict(2, 8), "emit entry misaligned");
  EXPECT_ERROR_CONTAINS(verdict(8, 6), "emit entry misaligned");
}

// =============================================================================
// The feeder boundary
// =============================================================================

TEST(EngineContract, PlanContractTiesTheStepSectionToAccumulation) {
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.batch = 4;
  header.input_floats = 16;
  header.arena_size = 4096;
  header.input_ref = up::MakeArenaRef(0);
  header.loss_ref = up::MakeArenaRef(256);
  constexpr uint64_t kPlanSize = 65536;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  // Accumulation without a step program: nothing would ever step.
  header.grad_accum_steps = 4;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "step program presence");
  // A step program without accumulation: it would never run.
  header.grad_accum_steps = 1;
  header.step_instr_offset = 1024;
  header.step_instr_count = 2;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "step program presence");
  // Both present: accepted; the section must lie inside the blob.
  header.grad_accum_steps = 4;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  header.step_instr_offset = kPlanSize - 64;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize), "out of bounds");
  // #223: the count is bounded — one step runs it in passes of the train
  // program, and a stop waits for the step's end.
  header.step_instr_offset = 1024;
  header.grad_accum_steps = up::kMaxGradAccumSteps;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  header.grad_accum_steps = up::kMaxGradAccumSteps + 1;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "plan grad_accum_steps 65537 exceeds the bound of "
                        "65536");
  header.grad_accum_steps = 4;
  // A pre-v9 plan cannot carry the fields at all.
  header.step_instr_offset = 1024;
  header.version = up::kSeeuGradAccumVersion - 1;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "gradient-accumulation fields");
}

TEST(EngineContract, PlanContractKeepsTheStagedSlotsApart) {
  // Review 2026-12-14: the input, label and loss slots were each proven in
  // bounds and never apart. Each is trusted for what the feeder proved
  // about the values it stages there, and the feeder writes the inputs,
  // then the labels: an input slot laid over a soft teacher block (v28)
  // holds probability bits where the embedding gather reads token ids — an
  // unchecked index into the table — or token ids where the ctx-kl pair
  // reads teacher ids. Pairwise disjoint, or refused at the header.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.batch = 4;
  header.arena_size = 4096;
  header.input_floats = 4;  // [0, 16)
  header.input_ref = up::MakeArenaRef(0);
  header.label_kind = 1;
  header.label_ref = up::MakeArenaRef(16);  // [16, 32)
  header.label_bytes = 16;
  header.loss_ref = up::MakeArenaRef(32);  // [32, 36)
  constexpr uint64_t kPlanSize = 65536;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  struct Case {
    uint64_t input, label, loss;
    const char* says;
  };
  const Case cases[] = {
      {8, 16, 32, "plan input and label slots overlap"},
      {28, 16, 32, "plan input and label slots overlap"},
      {0, 12, 32, "plan input and label slots overlap"},
      {16, 16, 32, "plan input and label slots overlap"},
      {0, 16, 12, "plan input and loss slots overlap"},
      {0, 16, 0, "plan input and loss slots overlap"},
      {0, 16, 16, "plan label and loss slots overlap"},
      {0, 16, 28, "plan label and loss slots overlap"},
  };
  for (const Case& c : cases) {
    up::PlanHeader h = header;
    h.input_ref = up::MakeArenaRef(c.input);
    h.label_ref = up::MakeArenaRef(c.label);
    h.loss_ref = up::MakeArenaRef(c.loss);
    EXPECT_ERROR_CONTAINS(VerifyPlanContract(h, kPlanSize), c.says);
  }
  // Slots that only touch are apart — the header above is three of them,
  // end to start — and so are slots with a gap between them; a plan that
  // stages no labels has no label slot to keep apart (its label words are
  // not read).
  up::PlanHeader gapped = header;
  gapped.loss_ref = up::MakeArenaRef(36);
  EXPECT_OK(VerifyPlanContract(gapped, kPlanSize));
  up::PlanHeader unlabeled = header;
  unlabeled.label_kind = 0;
  unlabeled.label_ref = up::MakeArenaRef(0);
  EXPECT_OK(VerifyPlanContract(unlabeled, kPlanSize));
  // The soft teacher block, N = 4 rows at k = 2 — labels [16, 32), ids
  // [32, 64), probabilities [64, 96), rest [96, 112) — and the review's
  // plan: the input slot moved onto the probabilities.
  up::PlanHeader soft = header;
  soft.label_kind = up::kLabelKindSoftTeacher;
  soft.label_bytes = 4 * (8 + 8 * 2);
  soft.loss_ref = up::MakeArenaRef(112);
  EXPECT_OK(VerifyPlanContract(soft, kPlanSize));
  soft.input_ref = up::MakeArenaRef(64);
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(soft, kPlanSize),
                        "plan input and label slots overlap");
}

TEST(EngineContract, PlanContractKeepsTheStagedSlotsTheFeedersAlone) {
  // Review 2026-12-15: an instruction that indexes with a staged slot's
  // values is bound to the slot by ref and to the batch by row count, and
  // no program writes the slot — but the merge program runs with nothing
  // staged. A persistent image laid over the label slot (the loader copies
  // it over the arena's prefix, held only to the arena's size) put bytes of
  // the plan file where the softmax backward reads labels: an
  // out-of-bounds write from a plan that passed every range check. So: the
  // image initializes the persistent segment and no more, the staged slots
  // lie above that segment (a checkpoint restores it), a token plan's
  // input slot holds one id per batch row, and a class label slot one
  // label per batch row. Unstaged, a slot is then the loader's zeros.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.batch = 4;
  header.arena_size = 4096;
  header.persistent_size = 64;  // [0, 64)
  header.persist_init_size = 64;
  header.input_kind = 1;
  header.seq_len = 2;
  header.input_floats = 4;  // [64, 80)
  header.input_ref = up::MakeArenaRef(64);
  header.label_kind = 1;
  header.label_ref = up::MakeArenaRef(80);  // [80, 96)
  header.label_bytes = 16;
  header.loss_ref = up::MakeArenaRef(96);
  constexpr uint64_t kPlanSize = 65536;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  struct Case {
    const char* says;
    void (*edit)(up::PlanHeader&);
  };
  const Case cases[] = {
      {"plan persistent image exceeds the persistent segment",
       [](up::PlanHeader& h) { h.persist_init_size = 80; }},
      {"plan persistent image exceeds the persistent segment",
       [](up::PlanHeader& h) { h.persistent_size = 48; }},
      {"plan input slot lies in the persistent segment",
       [](up::PlanHeader& h) {
    h.persistent_size = 80, h.persist_init_size = 0;
  }},
      {"plan input slot lies in the persistent segment",
       [](up::PlanHeader& h) {
    h.persistent_size = 68, h.persist_init_size = 0;
  }},
      {"plan label slot lies in the persistent segment",
       [](up::PlanHeader& h) { h.label_ref = up::MakeArenaRef(32); }},
      {"token plan input slot does not hold one id per batch row",
       [](up::PlanHeader& h) { h.input_floats = 3; }},
      {"token plan input slot does not hold one id per batch row",
       [](up::PlanHeader& h) {
    h.input_floats = 5;
    h.label_ref = up::MakeArenaRef(84);
    h.loss_ref = up::MakeArenaRef(100);
  }},
      {"plan label slot does not hold one class id per batch row",
       [](up::PlanHeader& h) { h.label_bytes = 12; }},
      {"plan label slot does not hold one class id per batch row",
       [](up::PlanHeader& h) {
    h.label_bytes = 20;
    h.loss_ref = up::MakeArenaRef(100);
  }},
  };
  for (const Case& c : cases) {
    up::PlanHeader h = header;
    c.edit(h);
    EXPECT_ERROR_CONTAINS(VerifyPlanContract(h, kPlanSize), c.says);
  }
  // What the rules leave alone: a label slot nothing stages, feature rows
  // of any width, dense labels of any width.
  up::PlanHeader unlabeled = header;
  unlabeled.label_kind = 0;
  unlabeled.label_ref = up::MakeArenaRef(32);
  EXPECT_OK(VerifyPlanContract(unlabeled, kPlanSize));
  up::PlanHeader features = header;
  features.input_kind = 0;
  features.seq_len = 0;
  features.input_floats = 8;
  features.label_ref = up::MakeArenaRef(96);
  features.loss_ref = up::MakeArenaRef(112);
  EXPECT_OK(VerifyPlanContract(features, kPlanSize));
  up::PlanHeader dense = header;
  dense.label_kind = 2;
  dense.label_bytes = 32;
  dense.loss_ref = up::MakeArenaRef(112);
  EXPECT_OK(VerifyPlanContract(dense, kPlanSize));
}

TEST(EngineContract, PlanContractProvesTheGemmTileFields) {
  // v11: the tiles are a throughput knob the kernels accept only with the
  // K tile on the 4-wide unroll; zero is the runtime default; below v11
  // the words are padding and must be zero.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.batch = 4;
  header.input_floats = 16;
  header.arena_size = 4096;
  header.input_ref = up::MakeArenaRef(0);
  header.loss_ref = up::MakeArenaRef(256);
  constexpr uint64_t kPlanSize = 65536;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  header.gemm_tile_k = 128;
  header.gemm_tile_n = 512;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  header.gemm_tile_k = 6;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize), "4-wide unroll");
  header.gemm_tile_k = 0;  // one default, one set: fine
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  header.version = up::kSeeuGemmTilesVersion - 1;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "GEMM tile fields below v11");
  header.gemm_tile_n = 0;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
}

TEST(EngineContract, PlanContractProvesTheDataContractWords) {
  // v22 (S2 #148 / S3 #149): the forty bytes past the v21 header are the
  // data contract — zero below v22, no unknown flag, a split only with a
  // fraction in (0, 1) and split fields only under the flag, a pin only
  // with its hash.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.batch = 4;
  header.input_floats = 16;
  header.arena_size = 4096;
  header.input_ref = up::MakeArenaRef(0);
  header.loss_ref = up::MakeArenaRef(256);
  constexpr uint64_t kPlanSize = 65536;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  header.tokenizer_hash = 0x1234;
  header.corpus_hash = 0x5678;
  header.data_flags = up::kDataFlagCorpusPinned | up::kDataFlagSplit;
  header.split_seed = 7;
  header.val_frac_bits = std::bit_cast<uint32_t>(0.1f);
  header.val_split_hash = 99;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
  header.version = up::kSeeuDataContractVersion - 1;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "data-contract fields below v22");
  header.version = up::kSeeuVersion;
  header.data_flags |= 1u << 7;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize), "unknown bits");
  header.data_flags = up::kDataFlagCorpusPinned | up::kDataFlagSplit;
  header.val_frac_bits = std::bit_cast<uint32_t>(1.0f);
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "val_frac is not a finite value in its range");
  header.val_frac_bits = std::bit_cast<uint32_t>(0.1f);
  header.data_flags = up::kDataFlagCorpusPinned;  // split fields, no flag
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "split fields without the split flag");
  header.split_seed = 0;
  header.val_frac_bits = 0;
  header.val_split_hash = 0;
  header.corpus_hash = 0;
  EXPECT_ERROR_CONTAINS(VerifyPlanContract(header, kPlanSize),
                        "pins a corpus without its hash");
  header.data_flags = 0;
  EXPECT_OK(VerifyPlanContract(header, kPlanSize));
}

TEST(EngineContract, FeederContractBindsTheTokenizerAndTheMask) {
  // A plan bound to a tokenizer runs only on a corpus encoded by it; a
  // masked corpus needs a plan that takes the mask, and the reverse.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.input_kind = 1;
  header.seq_len = 4;
  header.batch = 8;
  header.input_floats = 8;
  header.label_kind = 1;
  header.label_bytes = 32;
  up::CorpusShape corpus{1, 4, 1, 16, 0, false};
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
  // A corpus that names no tokenizer makes no claim; one that names
  // another is refused; the same one passes.
  header.tokenizer_hash = 0xABCD;
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
  corpus.tokenizer_hash = 0x1234;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "another tokenizer");
  corpus.tokenizer_hash = 0xABCD;
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
  corpus.masked = true;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "carries a loss mask");
  header.data_flags = up::kDataFlagMaskedLoss;
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
  corpus.masked = false;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "loss mask the dataset does not carry");
  // The corpus pin: enforced only under the flag, then exactly.
  header.data_flags = 0;
  header.corpus_hash = 0x77;
  corpus.corpus_hash = 0x78;
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
  header.data_flags = up::kDataFlagCorpusPinned;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "pinned to another corpus");
  corpus.corpus_hash = 0x77;
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
  // The compiled split: the fed set must carry the plan's split hash.
  header.data_flags = up::kDataFlagSplit;
  header.val_split_hash = 0x99;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "not split as the plan compiled it");
  corpus.split_hash = 0x99;
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
  header.data_flags = 0;
  corpus.split_hash = 0x98;
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
}

TEST(EngineContract, FeederContractBindsTheSoftTeacherBlock) {
  // SDS v4 (context distillation): a label_kind 3 plan stages each row's
  // label and the teacher's k ids, k probabilities and rest mass —
  // batch x (8 + 8k) bytes, k the corpus's — and a soft-labelled corpus
  // runs on such a plan alone.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.input_kind = 1;
  header.seq_len = 4;
  header.batch = 8;
  header.input_floats = 8;
  header.label_kind = up::kLabelKindSoftTeacher;
  header.label_bytes = 8 * (8 + 8 * 3);
  up::CorpusShape corpus{1, 4, 1, 16, 0, false};
  corpus.soft_k = 3;
  corpus.soft_temperature_bits = std::bit_cast<uint32_t>(2.0f);
  EXPECT_FALSE(up::CorpusGeometryViolation(header, corpus).has_value());
  // The corpus's k is not the slot's, either way; the slot off by a word.
  for (const uint32_t k : {2u, 4u}) {
    corpus.soft_k = k;
    EXPECT_STR_CONTAINS(
        up::CorpusGeometryViolation(header, corpus).value_or(""),
        "teacher keeps k = " + std::to_string(k) + " ids per position");
  }
  corpus.soft_k = 3;
  header.label_bytes += 4;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "not batch x (8 + 8k) bytes");
  header.label_bytes = 8 * (8 + 8 * 3);
  // A plain corpus on the teacher plan; the soft corpus on a plain token
  // plan, with labels or without.
  corpus.soft_k = 0;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "(label_kind 3), but the dataset carries none");
  corpus.soft_k = 3;
  header.label_kind = 1;
  header.label_bytes = 32;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "carries a teacher's soft labels, but the compiled plan "
                      "does not train against them");
  header.label_kind = 0;
  header.label_bytes = 0;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "carries a teacher's soft labels");
  // A teacher plan with no rows: the slot rule multiplies, never divides,
  // so a zero batch is a refusal, not a division by zero.
  header.label_kind = up::kLabelKindSoftTeacher;
  header.batch = 0;
  header.input_floats = 0;
  header.label_bytes = 8;
  EXPECT_STR_CONTAINS(up::CorpusGeometryViolation(header, corpus).value_or(""),
                      "not batch x (8 + 8k) bytes");
}

/// A soft-labelled token corpus for the feeder's value half: two records
/// of seq 2 over `tokens` (ids 1..3 by default), k teacher ids per position
/// from `ids` (cycled), a quarter each, the rest what is left.
std::expected<Dataset, std::string> SoftFeederCorpus(
    uint32_t k, std::vector<int32_t> ids, float temperature,
    float rest_each = 0.25f, std::vector<int32_t> tokens = {1, 2, 3, 3, 2, 1}) {
  constexpr uint64_t kRecords = 2, kSeq = 2;
  SoftLabels soft;
  soft.k = k;
  soft.temperature_bits = std::bit_cast<uint32_t>(temperature);
  const float each = (1.0f - rest_each) / static_cast<float>(k);
  for (uint64_t p = 0; p < kRecords * kSeq; ++p) {
    for (uint32_t j = 0; j < k; ++j) {
      soft.ids.push_back(ids[(p * k + j) % ids.size()]);
      soft.probs.push_back(each);
    }
    soft.rest.push_back(rest_each);
  }
  return Dataset::FromTokens(std::move(tokens), kRecords, kSeq, {}, 0,
                             std::move(soft));
}

TEST(EngineContract, FeederContractHoldsTheSoftLabelsToThePlan) {
  // The value half of the soft rules (docs/formats.md): the temperature
  // the plan trains at, every teacher id below the ctx-kl loss's class
  // count C and below the vocabulary — an id EQUAL to C refused — and,
  // when the teacher kept every class (k == C), no rest mass.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.input_kind = 1;
  header.seq_len = 2;
  header.batch = 4;
  header.input_floats = 4;
  header.label_kind = up::kLabelKindSoftTeacher;
  header.label_bytes = 4 * (8 + 8 * 2);
  const uint32_t two = std::bit_cast<uint32_t>(2.0f);
  constexpr uint64_t kC = 6;
  // Ids 0..5: every one below C = 6.
  ASSERT_OK_AND_ASSIGN(Dataset fits,
                       SoftFeederCorpus(2, {0, 5, 1, 4, 2, 3}, 2.0f));
  EXPECT_OK(VerifyFeederContract(header, fits, 0, 0, kC, two));
  EXPECT_OK(VerifyFeederContract(header, fits, kC, kC, kC, two));
  // Another temperature, by name.
  const auto hot = VerifyFeederContract(header, fits, 0, 0, kC,
                                        std::bit_cast<uint32_t>(1.5f));
  ASSERT_FALSE(hot.has_value());
  EXPECT_TRUE(WellFormedDiagnostic(hot.error()));
  EXPECT_STR_CONTAINS(hot.error(),
                      "the corpus was distilled at temperature 2 and the plan "
                      "trains at 1.5");
  // An id equal to C: outside the ctx-kl loss's classes. The same corpus
  // under C + 1 passes — and then the vocabulary bounds it, or the
  // softmax a cross-entropy beside it has.
  ASSERT_OK_AND_ASSIGN(Dataset at_c,
                       SoftFeederCorpus(2, {0, 1, 2, 6, 3, 4}, 2.0f));
  EXPECT_ERROR_CONTAINS(VerifyFeederContract(header, at_c, 0, 0, kC, two),
                        "teacher id 6 at record 0, position 1 outside [0, 6)");
  EXPECT_OK(VerifyFeederContract(header, at_c, 0, 0, kC + 1, two));
  EXPECT_ERROR_CONTAINS(
      VerifyFeederContract(header, at_c, 0, /*vocab_bound=*/kC, kC + 1, two),
      "outside [0, 6)");
  EXPECT_ERROR_CONTAINS(
      VerifyFeederContract(header, at_c, /*num_classes=*/kC, 0, kC + 1, two),
      "outside [0, 6)");
  // A token id the head has no class for, though the table holds it (the
  // compiler's rule, HoldToModel; review 2026-12-16): the next-token labels
  // index the head as the teacher's ids do, so with no softmax in the plan
  // C bounds the tokens too — a token EQUAL to C refused under a 50-row
  // table, every teacher id below C, and the same corpus served at C + 1.
  ASSERT_OK_AND_ASSIGN(Dataset token_at_c,
                       SoftFeederCorpus(2, {0, 1, 2}, 2.0f));
  EXPECT_ERROR_CONTAINS(
      VerifyFeederContract(header, token_at_c, 0, /*vocab_bound=*/50, 3, two),
      "token id 3 at position 2 outside [0, 3)");
  EXPECT_OK(VerifyFeederContract(header, token_at_c, 0, 50, 4, two));
  // k == C: the teacher kept every class, so every rest must be exactly 0
  // (over tokens below C = 2, which bounds them as well).
  const std::vector<int32_t> below_two = {0, 1, 1, 0, 1, 0};
  ASSERT_OK_AND_ASSIGN(Dataset all_kept,
                       SoftFeederCorpus(2, {0, 1}, 2.0f, 0.0f, below_two));
  EXPECT_OK(VerifyFeederContract(header, all_kept, 0, 0, 2, two));
  ASSERT_OK_AND_ASSIGN(Dataset leaks,
                       SoftFeederCorpus(2, {0, 1}, 2.0f, 0.25f, below_two));
  EXPECT_ERROR_CONTAINS(VerifyFeederContract(header, leaks, 0, 0, 2, two),
                        "the teacher kept all 2 classes, which leaves no rest "
                        "mass, but record 0, position 0 carries 0.25");
  EXPECT_OK(VerifyFeederContract(header, leaks, 0, 0, 3, two));
  // No ctx-kl loss in the plan (soft_classes 0, or no temperature): a
  // soft corpus is refused, not served unbounded.
  EXPECT_ERROR_CONTAINS(VerifyFeederContract(header, fits, 0, 0, 0, 0),
                        "no context-distillation loss (ctx-kl)");
  EXPECT_ERROR_CONTAINS(VerifyFeederContract(header, fits, kC, kC, kC, 0),
                        "no context-distillation loss (ctx-kl)");
  // The geometry half still runs first: the wrong k for the slot.
  header.label_bytes = 4 * (8 + 8 * 3);
  EXPECT_ERROR_CONTAINS(VerifyFeederContract(header, fits, 0, 0, kC, two),
                        "teacher keeps k = 2 ids per position");
}

TEST(EngineContract, ExecutorContractBindsEmbeddingTokensToTheStagedSlot) {
  // Regression: kEmbedFwd gathers table[tokens[t]] — a data-dependent
  // offset. Its token operand MUST be the staged input slot (like the
  // softmax labels), or a range-valid hostile plan gathers with arena
  // bytes read as indices.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.input_kind = 1;
  header.batch = 4;
  header.arena_size = 4096;
  header.rodata_size = 1024;
  header.input_ref = up::MakeArenaRef(0);
  const std::vector<uint8_t> rodata(header.rodata_size);  // the table's bytes
  up::UpdateInstruction emb{};
  emb.opcode = static_cast<uint16_t>(up::OpCode::kEmbedFwd);
  emb.in[0] = up::MakeArenaRef(0);   // the staged input slot
  emb.in[1] = up::MakeRodataRef(0);  // table [8, 4]
  emb.in[2] = up::MakeArenaRef(256);
  emb.out[0] = 4;
  emb.out[1] = (uint64_t{8} << 32) | 4;
  std::vector<up::UpdateInstruction> train = {emb};
  EXPECT_OK(VerifyExecutorContract(train, {}, {}, {}, {}, rodata, header));
  // Tokens read from anywhere but the staged slot: rejected.
  train[0].in[0] = up::MakeArenaRef(512);
  EXPECT_ERROR_CONTAINS(
      VerifyExecutorContract(train, {}, {}, {}, {}, rodata, header),
      "staged input slot");
  // Embedding in a plan that does not declare token input: rejected.
  train[0].in[0] = up::MakeArenaRef(0);
  header.input_kind = 0;
  EXPECT_ERROR_CONTAINS(
      VerifyExecutorContract(train, {}, {}, {}, {}, rodata, header),
      "without token input");
}

TEST(EngineContract, SegmentStartsAreBoundToTheirSegmentStartsInstruction) {
  // Review 2026-11-16 D1: kAttnFwdSeg uses each start as a loop bound. Its
  // starts operand must be a range a kSegmentStarts of the same program
  // wrote, with nothing written over it since.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.arena_size = 8192;
  header.rodata_size = 0;
  const uint64_t B = 1, S = 4, H = 1, d = 2;
  up::UpdateInstruction seg{};
  seg.opcode = static_cast<uint16_t>(up::OpCode::kSegmentStarts);
  seg.in[0] = up::MakeArenaRef(0);   // tokens: 4 i32
  seg.in[1] = up::MakeArenaRef(64);  // starts: 4 i32
  seg.out[0] = (B << 32) | S;
  seg.out[1] = 7;
  up::UpdateInstruction fwd{};
  fwd.opcode = static_cast<uint16_t>(up::OpCode::kAttnFwdSeg);
  fwd.in[0] = up::MakeArenaRef(128);
  fwd.in[1] = up::MakeArenaRef(192);
  fwd.in[2] = up::MakeArenaRef(256);
  fwd.in[3] = up::MakeArenaRef(320);
  fwd.out[0] = up::MakeArenaRef(384);  // P: 16 floats
  fwd.out[1] = up::PackAttnGeometry(B, S, H, d);
  fwd.out[2] = up::MakeArenaRef(64);
  const std::vector<uint8_t> rodata;
  auto verify = [&](std::vector<up::UpdateInstruction> train,
                    std::vector<up::UpdateInstruction> eval = {}) {
    return VerifyExecutorContract(train, {}, eval, {}, {}, rodata, header);
  };
  EXPECT_OK(verify({seg, fwd}));
  EXPECT_OK(verify({seg, fwd, fwd}));  // read twice, written once
  // Starts nobody wrote, read before they are written, or read in another
  // program than the one that wrote them: refused.
  up::UpdateInstruction elsewhere = fwd;
  elsewhere.out[2] = up::MakeArenaRef(512);
  EXPECT_ERROR_CONTAINS(verify({seg, elsewhere}), "segment-masked attention");
  EXPECT_ERROR_CONTAINS(verify({fwd, seg}), "segment-masked attention");
  EXPECT_ERROR_CONTAINS(verify({seg}, {fwd}), "segment-masked attention");
  // A write over the starts in between (here: a fill of the range) retires
  // them; a second kSegmentStarts re-establishes them.
  up::UpdateInstruction fill{};
  fill.opcode = static_cast<uint16_t>(up::OpCode::kFill);
  fill.in[0] = up::MakeArenaRef(64);
  fill.in[1] = 0x40000000u;  // 2.0f: a start of 1073741824 as i32 bits
  fill.out[0] = 4;
  EXPECT_ERROR_CONTAINS(verify({seg, fill, fwd}), "segment-masked attention");
  EXPECT_OK(verify({seg, fill, seg, fwd}));
  // The masked tiled forward (#191 step 2, plan v26) reads its starts the
  // same way and is held to the same rule, case for case.
  up::UpdateInstruction tiled = fwd;
  tiled.opcode = static_cast<uint16_t>(up::OpCode::kAttnFwdTiledSeg);
  EXPECT_OK(verify({seg, tiled}));
  up::UpdateInstruction tiled_elsewhere = tiled;
  tiled_elsewhere.out[2] = up::MakeArenaRef(512);
  EXPECT_ERROR_CONTAINS(verify({seg, tiled_elsewhere}),
                        "segment-masked attention");
  EXPECT_ERROR_CONTAINS(verify({tiled, seg}), "segment-masked attention");
  EXPECT_ERROR_CONTAINS(verify({seg}, {tiled}), "segment-masked attention");
  EXPECT_ERROR_CONTAINS(verify({seg, fill, tiled}), "segment-masked attention");
  EXPECT_OK(verify({seg, fill, seg, tiled}));
  // Review 2026-11-25: the forward covers every position its starts were
  // written for. A batch field that wrapped in its 16 bits leaves each
  // word in bounds and the forward over a fraction of the batch.
  up::UpdateInstruction wide = seg;
  wide.out[0] = (uint64_t{3} << 32) | S;  // 12 starts; the forward says 4
  EXPECT_ERROR_CONTAINS(verify({wide, fwd}), "covers 4 positions");
  EXPECT_ERROR_CONTAINS(verify({wide, tiled}), "covers 4 positions");
  // The same count in another layout is not the same starts: 2 sequences
  // of 2 mark document boundaries a forward over 1 sequence of 4 would
  // read as its own.
  up::UpdateInstruction reshaped = seg;
  reshaped.out[0] = (uint64_t{2} << 32) | 2;
  EXPECT_ERROR_CONTAINS(verify({reshaped, fwd}), "(1 sequences of 4)");
  EXPECT_ERROR_CONTAINS(verify({reshaped, tiled}), "(1 sequences of 4)");
}

TEST(EngineContract, EightBitMomentsArePersistentStateOfTheTrainingPrograms) {
  // #192: the codes and scales of a kAdamW8Step are optimizer state — the
  // persistent prefix — and the step is the update: in the train or step
  // program, never eval or merge. Each refusal is one mutation of the
  // accepted plan.
  namespace up = seeml::update;
  up::PlanHeader header{};
  header.version = up::kSeeuVersion;
  header.arena_size = 8192;
  header.persistent_size = 4096;
  header.rodata_size = 0;
  up::UpdateInstruction step{};
  step.opcode = static_cast<uint16_t>(up::OpCode::kAdamW8Step);
  step.in[0] = up::MakeArenaRef(0);     // p: 300 floats
  step.in[1] = up::MakeArenaRef(6144);  // g: transient
  step.in[2] = up::MakeArenaRef(1216);  // m codes: 300 bytes
  step.in[3] = up::MakeArenaRef(1536);  // v codes: 300 bytes
  step.out[0] = 300;
  step.out[2] = up::MakeArenaRef(1856);  // scales: 2 blocks x 2
  const std::vector<uint8_t> rodata;
  auto verify = [&](std::vector<up::UpdateInstruction> train,
                    std::vector<up::UpdateInstruction> merge = {},
                    std::vector<up::UpdateInstruction> eval = {},
                    std::vector<up::UpdateInstruction> step_program = {}) {
    return VerifyExecutorContract(train, merge, eval, step_program, {}, rodata,
                                  header);
  };
  EXPECT_OK(verify({step}));
  EXPECT_OK(verify({}, {}, {}, {step}));  // the step program of an accumulation
  EXPECT_ERROR_CONTAINS(verify({}, {}, {step}),
                        "an 8-bit moment step outside the train / step");
  EXPECT_ERROR_CONTAINS(verify({}, {step}),
                        "an 8-bit moment step outside the train / step");
  // The f32 steps are the update as well, and are held to the same two
  // programs: an eval or merge program that steps moves the adapters while
  // they are scored or merged.
  up::UpdateInstruction sgd{};
  sgd.opcode = static_cast<uint16_t>(up::OpCode::kSgdStep);
  sgd.in[0] = up::MakeArenaRef(0);     // p: 300 floats
  sgd.in[1] = up::MakeArenaRef(6144);  // g: transient
  sgd.out[0] = 300;
  up::UpdateInstruction adamw = sgd;
  adamw.opcode = static_cast<uint16_t>(up::OpCode::kAdamWStep);
  adamw.in[2] = up::MakeArenaRef(1216);  // m: 300 floats
  adamw.in[3] = up::MakeArenaRef(2432);  // v: 300 floats
  for (const up::UpdateInstruction& f32_step : {sgd, adamw}) {
    EXPECT_OK(verify({f32_step}));
    EXPECT_OK(verify({}, {}, {}, {f32_step}));
    EXPECT_ERROR_CONTAINS(verify({}, {}, {f32_step}),
                          "an optimizer step outside the train / step");
    EXPECT_ERROR_CONTAINS(verify({}, {f32_step}),
                          "an optimizer step outside the train / step");
  }
  for (int slot = 0; slot < 3; ++slot) {
    up::UpdateInstruction transient = step;
    uint64_t& ref = slot == 0   ? transient.in[2]
                    : slot == 1 ? transient.in[3]
                                : transient.out[2];
    ref = up::MakeArenaRef(slot == 2 ? 4092 : 4000);  // straddles the end
    EXPECT_ERROR_CONTAINS(verify({transient}),
                          "codes or scales lie outside the persistent segment");
  }
}

TEST(EngineContract, FeederContractMatchesCorpusToPlanGeometry) {
  up::SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 2);
  ASSERT_OK_AND_ASSIGN(up::CompiledUpdate compiled,
                       up::UpdateCompiler(BaseConfig(kBatch)).Compile(model));
  const up::PlanHeader header = HeaderOf(compiled);

  ASSERT_OK_AND_ASSIGN(Dataset fits, MakeClassificationData(32, kInDim, 3));
  EXPECT_TRUE(VerifyFeederContract(header, fits, kOutDim, 0).has_value());

  ASSERT_OK_AND_ASSIGN(Dataset wrong_width,
                       MakeClassificationData(32, kInDim + 1, 3));
  const auto r = VerifyFeederContract(header, wrong_width, kOutDim, 0);
  ASSERT_FALSE(r.has_value());
  EXPECT_TRUE(WellFormedDiagnostic(r.error()));
  EXPECT_NE(r.error().find("input width does not match"), std::string::npos);
}

// =============================================================================
// The engine end to end
// =============================================================================

TEST(Engine, ErrorsCrossingTheTrainBoundaryAreWellFormed) {
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(16, kInDim, 5));
  UpdateEngine engine;  // no plan loaded
  const auto r = engine.Train(data, 1);
  ASSERT_FALSE(r.has_value());
  EXPECT_TRUE(WellFormedDiagnostic(r.error()));
  EXPECT_EQ(r.error(), "UpdateEngine: no plan loaded");
}

// =============================================================================
// CR2 (#143): the coverage table — every program x every check, as refusals.
// A check missing from a program is a failing row here, not a review finding
// (F07 was one: the step program sat outside the width scans).
// =============================================================================

constexpr size_t kPlanHashAt = offsetof(up::PlanHeader, plan_hash);
constexpr int kPrograms = 4;  // train, merge, eval, step
const char* const kProgramName[kPrograms] = {"train", "merge", "eval", "step"};

// A compiled plan opened for surgery: the header as a struct, the programs
// addressable, and Seal() recomputing the self-hash the loader verifies.
struct OpenPlan {
  std::vector<uint8_t> bytes;
  up::PlanHeader h{};
  explicit OpenPlan(const std::vector<uint8_t>& plan) : bytes(plan) {
    std::memcpy(&h, bytes.data(), sizeof(h));
  }
  uint64_t Offset(int program) const {
    return program == 0   ? h.train_instr_offset
           : program == 1 ? h.merge_instr_offset
           : program == 2 ? h.eval_instr_offset
                          : h.step_instr_offset;
  }
  uint64_t Count(int program) const {
    return program == 0   ? h.train_instr_count
           : program == 1 ? h.merge_instr_count
           : program == 2 ? h.eval_instr_count
                          : h.step_instr_count;
  }
  void Replace(int program, size_t index, const up::UpdateInstruction& ins) {
    std::memcpy(bytes.data() + Offset(program) + index * sizeof(ins), &ins,
                sizeof(ins));
  }
  std::vector<uint8_t> Sealed() {
    std::memcpy(bytes.data(), &h, sizeof(h));
    const uint64_t hash =
        up::PlanSelfHash(bytes.data(), bytes.size(), kPlanHashAt);
    std::memcpy(bytes.data() + kPlanHashAt, &hash, sizeof(hash));
    return bytes;
  }
  // An arena range of `bytes` at the arena's tail that touches no staged slot.
  uint64_t Scratch(uint64_t bytes, uint64_t slot) const {
    const uint64_t off = (h.arena_size - bytes - 64 * slot) & ~uint64_t{15};
    auto overlaps = [&](uint64_t ref, uint64_t ref_bytes) {
      const uint64_t s = up::RefOffset(ref);
      return ref != up::kNullRef && off < s + ref_bytes && s < off + bytes;
    };
    if (overlaps(h.input_ref, h.input_floats * sizeof(float)) ||
        overlaps(h.label_ref, h.label_bytes) || overlaps(h.loss_ref, 4))
      return UINT64_MAX;
    return off;
  }
};

// Both fixtures accumulate gradients: the step program exists only then
// (without accumulation the optimizer lives in the train program), and
// the table's step rows need somewhere to plant their instruction.
up::UpdateConfig AccumulatingConfig(int64_t batch) {
  up::UpdateConfig c = BaseConfig(batch);
  c.grad_accum_steps = 2;
  return c;
}
std::vector<uint8_t> MlpPlan() {
  up::SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 1);
  auto compiled = up::UpdateCompiler(AccumulatingConfig(kBatch)).Compile(model);
  return compiled ? compiled->plan : std::vector<uint8_t>{};
}
constexpr int64_t kTokVocab = 16, kTokDim = 8, kTokSeq = 8, kTokBatch = 16;
std::vector<uint8_t> TokenPlan() {
  up::SmfModel model = seeml::testing::MakeTinyTokenDecoder(
      kTokVocab, kTokDim, /*heads=*/2, kTokSeq, /*ffn=*/16, 41);
  auto compiled =
      up::UpdateCompiler(AccumulatingConfig(kTokBatch)).Compile(model);
  return compiled ? compiled->plan : std::vector<uint8_t>{};
}
TrainOptions QuietOptions() {
  TrainOptions o;
  o.log_every = 0;
  return o;
}

TEST(CoverageTable, TheClassWidthScanCoversEveryProgram) {
  // F07: a softmax of width 1 planted in any program disagrees with the
  // plan's width, and the load refuses it — before, the merge and step
  // programs were outside both the agreement check and the scan that
  // bounds the staged labels, so a step-program softmax's rows could be
  // indexed past by labels another program's width admitted.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  for (int p = 0; p < kPrograms; ++p) {
    OpenPlan open(plan);
    ASSERT_TRUE(open.Count(p) > 0);
    const uint64_t logits = open.Scratch(kBatch * 4, 0);
    const uint64_t loss = open.Scratch(16, 1);
    const uint64_t probs = open.Scratch(kBatch * 4, 2);
    ASSERT_TRUE(logits != UINT64_MAX && loss != UINT64_MAX &&
                probs != UINT64_MAX);
    up::UpdateInstruction sm{};
    sm.opcode = static_cast<uint16_t>(up::OpCode::kSoftmaxXEntFwd);
    sm.in[0] = up::MakeArenaRef(logits);
    sm.in[1] = open.h.label_ref;
    sm.in[2] = up::MakeArenaRef(loss);
    sm.in[3] = up::MakeArenaRef(probs);
    sm.out[0] = open.h.batch;
    sm.out[1] = 1;  // narrower than the plan's 3 classes
    open.Replace(p, 0, sm);
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    const auto loaded = engine.LoadFromMemory(edited.data(), edited.size());
    std::printf("  [ %-5s ] class width: %s\n", kProgramName[p],
                loaded.has_value() ? "NOT checked" : loaded.error().c_str());
    ASSERT_FALSE(loaded.has_value());
    EXPECT_STR_CONTAINS(loaded.error(), "class widths");
  }
}

TEST(CoverageTable, TheLabelBoundCoversBackwardWidthsInEveryProgram) {
  // The forward widths are held equal across programs (the test above), so
  // what the label bound adds is the BACKWARD opcodes' widths, and a
  // softmax that sits in the merge or the step program alone. The kernels
  // index a row with the raw label (dlogits[n * C + label] -= scale), so a
  // bound that misses one of them is an out-of-bounds write. Until
  // 2026-12-22 the bound could ignore the backward opcodes, or scan the
  // train and eval programs only, and no suite failed (review 2026-12-21,
  // S07-3). The fixture's labels are 0 and 1; the planted backward softmax
  // has one class.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  for (int p = 0; p < kPrograms; ++p) {
    OpenPlan open(plan);
    ASSERT_TRUE(open.Count(p) > 0);
    const uint64_t probs = open.Scratch(kBatch * 4 * sizeof(float), 0);
    const uint64_t seed = open.Scratch(16, 1);
    const uint64_t dlogits = open.Scratch(kBatch * 4 * sizeof(float), 2);
    ASSERT_TRUE(probs != UINT64_MAX && seed != UINT64_MAX &&
                dlogits != UINT64_MAX);
    up::UpdateInstruction bwd{};
    bwd.opcode = static_cast<uint16_t>(up::OpCode::kSoftmaxXEntBwd);
    bwd.in[0] = up::MakeArenaRef(probs);
    bwd.in[1] = open.h.label_ref;
    bwd.in[2] = up::MakeArenaRef(seed);
    bwd.in[3] = up::MakeArenaRef(dlogits);
    bwd.out[0] = open.h.batch;
    bwd.out[1] = 1;  // narrower than the plan's 3 classes
    open.Replace(p, 0, bwd);
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    // Backward widths are not an agreement rule: the plan loads.
    ASSERT_OK(engine.LoadFromMemory(edited.data(), edited.size()));
    ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(32, kInDim, 3));
    const auto r = engine.Train(data, 1, QuietOptions());
    std::printf("  [ %-5s ] label bound: %s\n", kProgramName[p],
                r.has_value() ? "NOT narrowed" : r.error().c_str());
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), "outside [0, 1)");
  }
}

TEST(CoverageTable, TheMaskedLossFlagAndTheMaskedOpcodesAgree) {
  // S3 #149: the masked cross-entropy appears exactly when the header
  // carries kDataFlagMaskedLoss — a masked opcode without the flag, a
  // plain one under it, and the flag with no masked opcode are refused,
  // in every program.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  for (int p = 0; p < kPrograms; ++p) {
    OpenPlan open(plan);
    ASSERT_TRUE(open.Count(p) > 0);
    const uint64_t logits = open.Scratch(kBatch * 3 * 4, 0);
    const uint64_t loss = open.Scratch(16, 1);
    const uint64_t probs = open.Scratch(kBatch * 3 * 4, 2);
    ASSERT_TRUE(logits != UINT64_MAX && loss != UINT64_MAX &&
                probs != UINT64_MAX);
    up::UpdateInstruction sm{};
    sm.opcode = static_cast<uint16_t>(up::OpCode::kSoftmaxXEntMaskedFwd);
    sm.in[0] = up::MakeArenaRef(logits);
    sm.in[1] = open.h.label_ref;
    sm.in[2] = up::MakeArenaRef(loss);
    sm.in[3] = up::MakeArenaRef(probs);
    sm.out[0] = open.h.batch;
    sm.out[1] = 3;
    open.Replace(p, 0, sm);
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    const auto loaded = engine.LoadFromMemory(edited.data(), edited.size());
    ASSERT_FALSE(loaded.has_value());
    EXPECT_STR_CONTAINS(loaded.error(), "without the masked-loss flag");
  }
  {
    // The flag alone: the plain cross-entropy the plan carries is refused.
    OpenPlan open(plan);
    open.h.data_flags |= up::kDataFlagMaskedLoss;
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    const auto loaded = engine.LoadFromMemory(edited.data(), edited.size());
    ASSERT_FALSE(loaded.has_value());
    EXPECT_STR_CONTAINS(loaded.error(), "carries the masked-loss flag");
  }
  {
    // A masked plan the compiler built loads with the flag. A mask marks
    // the positions of a token record, so the plan is a token plan: the
    // driver refuses --masked-loss on a feature model (no corpus could
    // feed it — the loader refuses a masked feature SDS).
    up::SmfModel model = seeml::testing::MakeTinyTokenDecoder(
        kTokVocab, kTokDim, /*heads=*/2, kTokSeq, /*ffn=*/16, 41);
    up::UpdateConfig cfg = AccumulatingConfig(kTokBatch);
    cfg.masked_loss = true;
    auto compiled = up::UpdateCompiler(cfg).Compile(model);
    ASSERT_OK(compiled);
    UpdateEngine engine;
    ASSERT_OK(
        engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size()));
    EXPECT_NE(engine.header().data_flags & up::kDataFlagMaskedLoss, 0u);
    up::UpdateConfig feature_cfg = AccumulatingConfig(kBatch);
    feature_cfg.masked_loss = true;
    EXPECT_ERROR_CONTAINS(up::UpdateCompiler(feature_cfg)
                              .Compile(MakeMlp(kInDim, kHidden, kOutDim, 1)),
                          "token models alone");
  }
}

TEST(CoverageTable, TheMetadataSectionIsProvenBeforeItIsRead) {
  // Plan v23: the loader holds the metadata section to the plan it sits in
  // (PlanMetadataViolation) — every rule, by mutation of a compiled plan.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  const OpenPlan base(plan);
  ASSERT_TRUE((base.h.data_flags & up::kDataFlagMetadata) != 0);
  const uint64_t off = up::PlanMetadataOffset(base.h);
  auto load = [](OpenPlan& open) {
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    return engine.LoadFromMemory(edited.data(), edited.size());
  };
  {
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
    EXPECT_TRUE(engine.metadata().present);
    EXPECT_NE(engine.metadata().meta.recipe_hash, 0u);
    EXPECT_TRUE(!engine.metadata().ledger.empty());
  }
  struct Edit {
    uint64_t at;  // byte offset inside the section
    uint8_t value;
    const char* says;
  };
  const uint64_t entry0 = sizeof(up::PlanMetadata);
  const Edit edits[] = {
      {offsetof(up::PlanMetadata, magic), 0x00, "bad magic"},
      {offsetof(up::PlanMetadata, format), 0x09,
       "unsupported plan metadata format"},
      {offsetof(up::PlanMetadata, bytes), 0x01,
       "size disagrees with its ledger"},
      {offsetof(up::PlanMetadata, ledger_count), 0x7F, "ledger is too long"},
      {offsetof(up::PlanMetadata, reserved0), 0x01,
       "reserved plan metadata words"},
      {offsetof(up::PlanMetadata, reserved1), 0x01,
       "reserved plan metadata words"},
      {offsetof(up::PlanMetadata, export_flags), 0x08, "unknown bits"},
      {offsetof(up::PlanMetadata, export_flags), 0x02, "without a report"},
      {offsetof(up::PlanMetadata, export_flags), 0x01, "without its hash"},
      {offsetof(up::PlanMetadata, export_report_hash), 0x01,
       "without a report"},
      {offsetof(up::PlanMetadata, tokenizer_parity_ids), 0x01,
       "parity ids without the parity flag"},
      {offsetof(up::PlanMetadata, logits_parity_max_delta) + 2, 0x80,
       "logits-parity figure"},
      {entry0 + 0, 0x00, "not NUL-padded text"},  // an empty name
      {entry0 + 31, 'x', "not NUL-padded text"},  // no terminator
      {entry0 + 1, 0x07, "not NUL-padded text"},  // a control byte
      {entry0 + offsetof(up::LedgerEntry, arithmetic), 0x02,
       "unknown arithmetic"},
      {entry0 + offsetof(up::LedgerEntry, instructions), 0x01,
       "an exact ledger entry counts changed instructions"},
      {entry0 + offsetof(up::LedgerEntry, arithmetic), 0x01,
       "a reordered ledger entry changes no instruction"},
  };
  for (const Edit& e : edits) {
    OpenPlan open(plan);
    open.bytes[off + e.at] = e.value;
    const auto loaded = load(open);
    ASSERT_FALSE(loaded.has_value());
    EXPECT_STR_CONTAINS(loaded.error(), e.says);
  }
  {
    // The ledger against the programs: an instruction flagged relaxed that
    // no ledger line accounts for.
    OpenPlan open(plan);
    up::UpdateInstruction ins;
    std::memcpy(&ins, open.bytes.data() + open.Offset(0), sizeof(ins));
    ins.flags |= up::kFlagRelaxed;
    open.Replace(0, 0, ins);
    const auto loaded = load(open);
    ASSERT_FALSE(loaded.has_value());
    EXPECT_STR_CONTAINS(loaded.error(),
                        "the ledger accounts for 0 instruction(s)");
  }
  {
    // The flag below its version; and a plan without the flag is read as
    // every plan before v23 was (the section's bytes are then padding).
    OpenPlan old(plan);
    old.h.version = up::kSeeuMetadataVersion - 1;
    const auto refused = load(old);
    ASSERT_FALSE(refused.has_value());
    EXPECT_STR_CONTAINS(refused.error(), "metadata section below v23");
    OpenPlan bare(plan);
    bare.h.data_flags &= ~up::kDataFlagMetadata;
    const std::vector<uint8_t> edited = bare.Sealed();
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(edited.data(), edited.size()));
    EXPECT_FALSE(engine.metadata().present);
  }
  {
    // A section that would run past the blob.
    OpenPlan open(plan);
    open.bytes.resize(off + 32);
    open.h.data_flags |= up::kDataFlagMetadata;
    const auto loaded = load(open);
    ASSERT_FALSE(loaded.has_value());
  }
}

TEST(CoverageTable, TheVocabularyScanCoversEveryProgram) {
  // F07's twin for token plans: an embedding gather over a one-row table
  // planted in each program must bound every staged token id.
  const std::vector<uint8_t> plan = TokenPlan();
  ASSERT_FALSE(plan.empty());
  for (int p = 0; p < kPrograms; ++p) {
    OpenPlan open(plan);
    ASSERT_TRUE(open.Count(p) > 0);
    ASSERT_TRUE(open.h.rodata_size >= uint64_t{kTokDim} * sizeof(float));
    const uint64_t out =
        open.Scratch(uint64_t{kTokBatch} * kTokDim * sizeof(float), 0);
    ASSERT_TRUE(out != UINT64_MAX);
    up::UpdateInstruction emb{};
    emb.opcode = static_cast<uint16_t>(up::OpCode::kEmbedFwd);
    emb.in[0] = open.h.input_ref;
    emb.in[1] = up::MakeRodataRef(0);
    emb.in[2] = up::MakeArenaRef(out);
    emb.out[0] = open.h.batch;
    emb.out[1] = (uint64_t{1} << 32) | uint64_t{kTokDim};  // V = 1
    open.Replace(p, 0, emb);
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(edited.data(), edited.size()));
    ASSERT_OK_AND_ASSIGN(Dataset data, seeml::testing::MakeTokenCorpus(
                                           10, kTokSeq, kTokVocab, 43));
    const auto r = engine.Train(data, 1, QuietOptions());
    std::printf("  [ %-5s ] vocabulary: %s\n", kProgramName[p],
                r.has_value() ? "NOT scanned" : "refused");
    EXPECT_FALSE(r.has_value());
  }
}

TEST(CoverageTable, NoProgramWritesTheStagedSlots) {
  // N03: the feeder's proofs hold only while the staged input and label
  // slots stay the feeder's; a write to either from any program is refused
  // at load.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  for (int p = 0; p < kPrograms; ++p) {
    for (int slot = 0; slot < 2; ++slot) {
      OpenPlan open(plan);
      ASSERT_TRUE(open.Count(p) > 0);
      const uint64_t count =
          slot == 0 ? open.h.input_floats : open.h.label_bytes / sizeof(float);
      const uint64_t src = open.Scratch(count * sizeof(float), 0);
      ASSERT_TRUE(src != UINT64_MAX);
      up::UpdateInstruction add{};
      add.opcode = static_cast<uint16_t>(up::OpCode::kAddEW);
      add.in[0] = up::MakeArenaRef(src);
      add.in[1] = up::MakeArenaRef(src);
      add.in[2] = slot == 0 ? open.h.input_ref : open.h.label_ref;
      add.out[0] = count;
      open.Replace(p, 0, add);
      const std::vector<uint8_t> edited = open.Sealed();
      UpdateEngine engine;
      const auto r = engine.LoadFromMemory(edited.data(), edited.size());
      std::printf("  [ %-5s ] %s slot write: %s\n", kProgramName[p],
                  slot ? "label" : "input",
                  r.has_value() ? "ACCEPTED" : "refused");
      ASSERT_FALSE(r.has_value());
      EXPECT_STR_CONTAINS(
          r.error(), slot == 0 ? "staged input slot" : "staged label slot");
    }
  }
}

TEST(CoverageTable, NoProgramWritesThroughASourceRef) {
  // The validator's rule, per program: a source ref is read-only everywhere.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  for (int p = 0; p < kPrograms; ++p) {
    OpenPlan open(plan);
    ASSERT_TRUE(open.Count(p) > 0);
    const uint64_t src = open.Scratch(64, 0);
    ASSERT_TRUE(src != UINT64_MAX);
    up::UpdateInstruction add{};
    add.opcode = static_cast<uint16_t>(up::OpCode::kAddEW);
    add.in[0] = up::MakeArenaRef(src);
    add.in[1] = up::MakeArenaRef(src);
    add.in[2] = up::MakeSourceRef(0);
    add.out[0] = 16;
    open.Replace(p, 0, add);
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    const auto r = engine.LoadFromMemory(edited.data(), edited.size());
    std::printf("  [ %-5s ] write through a source ref: %s\n", kProgramName[p],
                r.has_value() ? "ACCEPTED" : "refused");
    EXPECT_FALSE(r.has_value());
  }
}

TEST(CoverageTable, TheHeaderSlotsAndTheRodataSectionAreProven) {
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  {
    // N04: a header slot carrying the source bit would bypass the feeder's
    // validated labels.
    OpenPlan open(plan);
    open.h.label_ref = up::MakeSourceRef(up::RefOffset(open.h.label_ref));
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    EXPECT_ERROR(engine.LoadFromMemory(edited.data(), edited.size()));
  }
  {
    OpenPlan open(plan);
    open.h.input_ref = up::MakeRodataRef(0);
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    EXPECT_ERROR(engine.LoadFromMemory(edited.data(), edited.size()));
  }
  {
    // N05: the rodata section's own offset, which every rodata ref is
    // relative to.
    OpenPlan open(plan);
    ASSERT_TRUE(open.h.rodata_size > 0);
    open.h.rodata_offset += 4;
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    const auto r = engine.LoadFromMemory(edited.data(), edited.size());
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), "rodata section");
  }
}

TEST(CoverageTable, TheFeederRefusesTheWrongCorpus) {
  // Label kind, label width and the token bound — the dataset side of the
  // table, one row each against the plans above.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset dense,
                       seeml::testing::MakeRegressionData(64, kInDim, 3, 7));
  EXPECT_ERROR(engine.Train(dense, 1, QuietOptions()));  // label kind
  ASSERT_OK_AND_ASSIGN(Dataset tokens, seeml::testing::MakeTokenCorpus(
                                           10, kTokSeq, kTokVocab, 43));
  EXPECT_ERROR(engine.Train(tokens, 1, QuietOptions()));  // input kind
  const std::vector<uint8_t> token_plan = TokenPlan();
  ASSERT_FALSE(token_plan.empty());
  UpdateEngine token_engine;
  ASSERT_OK(token_engine.LoadFromMemory(token_plan.data(), token_plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset wide, seeml::testing::MakeTokenCorpus(
                                         10, kTokSeq, 2 * kTokVocab, 43));
  EXPECT_ERROR(token_engine.Train(wide, 1, QuietOptions()));  // token bound
}

TEST(CoverageTable, QuantizedColumnScalesAreFinitePositive) {
  // F33: the column scales a q8 GEMM reads from rodata are multiplied in
  // blindly; a NaN or a zero among them is refused at load, by index. A
  // 2x2x2 q8 GEMM planted as train[0]: A and C in scratch, B (4 int8) at
  // rodata 16, its two column scales at rodata 0.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_TRUE(!plan.empty());
  OpenPlan open(plan);
  ASSERT_TRUE(open.h.rodata_size >= 64);
  const uint64_t a = open.Scratch(64, 0), c = open.Scratch(64, 1);
  ASSERT_TRUE(a != UINT64_MAX && c != UINT64_MAX);
  up::UpdateInstruction g{};
  g.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNQ8);
  g.flags = up::kFlagQ8ColScale;
  g.in[0] = up::MakeArenaRef(a);
  g.in[1] = up::MakeRodataRef(16);
  g.in[2] = up::MakeArenaRef(c);
  g.in[3] = up::MakeRodataRef(0);
  g.out[0] = 2;
  g.out[1] = 2;
  g.out[2] = 2;
  open.Replace(0, 0, g);
  auto load_with = [&](float s0, float s1) {
    OpenPlan o = open;
    const float scales[2] = {s0, s1};
    std::memcpy(o.bytes.data() + o.h.rodata_offset, scales, sizeof(scales));
    const std::vector<uint8_t> sealed = o.Sealed();
    UpdateEngine engine;
    return engine.LoadFromMemory(sealed.data(), sealed.size());
  };
  const float nan = std::bit_cast<float>(0x7FC00000u);
  ASSERT_OK(load_with(1.0f, 0.5f));
  EXPECT_ERROR_CONTAINS(load_with(1.0f, nan), "column scale 1");
  EXPECT_ERROR_CONTAINS(load_with(0.0f, 1.0f), "column scale 0");
  EXPECT_ERROR_CONTAINS(load_with(INFINITY, 1.0f), "column scale 0");
}

TEST(CoverageTable, AnArenaBeyondTheHostsMemoryIsRefusedBeforeAllocation) {
  // The executing fuzzer's first catch (CR3 #144 F22): a header asking for
  // an arena of exabytes passed every contract (the arena size is bounded
  // against overflow alone) and reached aligned_alloc. Refused by name,
  // against the host's memory, before the allocation.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_TRUE(!plan.empty());
  OpenPlan open(plan);
  open.h.arena_size = uint64_t{1} << 62;
  const std::vector<uint8_t> sealed = open.Sealed();
  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(sealed.data(), sealed.size()),
                        "exceeds this host's memory");
}

// --- The relaxed permit (F2 #206) --------------------------------------------
// A relaxed plan ran on a device with no certificate anywhere: the validator
// admits kFlagRelaxed on the plan version alone, and the certificate was
// checked only where a package is built. The binding is now in the binary —
// the seal of the one plan the build checked a granted certificate for — and
// every load holds a relaxed plan to it.

std::vector<uint8_t> MlpPlanAt(up::Precision precision) {
  up::SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 1);
  up::UpdateConfig config = BaseConfig(kBatch);
  config.precision = precision;
  auto compiled = up::UpdateCompiler(config).Compile(model);
  return compiled ? compiled->plan : std::vector<uint8_t>{};
}

uint64_t RelaxedIn(const std::vector<uint8_t>& plan) {
  const OpenPlan open(plan);
  uint64_t n = 0;
  for (int p = 0; p < kPrograms; ++p)
    for (uint64_t i = 0; i < open.Count(p); ++i) {
      up::UpdateInstruction ins;
      std::memcpy(&ins, plan.data() + open.Offset(p) + i * sizeof(ins),
                  sizeof(ins));
      n += (ins.flags & up::kFlagRelaxed) != 0;
    }
  return n;
}

constexpr const char* kNoCertificate =
    "relaxed instruction(s) and this package was built with no numerics "
    "certificate for it";
constexpr const char* kAnotherPlan =
    "relaxed instruction(s) and this package was built with a certificate "
    "for another plan";

// --- Context distillation (plan v28): the soft teacher block's contract -------

constexpr uint64_t kSoftK = 3;
constexpr float kSoftT = 2.0f;
std::vector<uint8_t> CtxKlPlan(up::LossKind loss = up::LossKind::kCtxKl) {
  up::SmfModel model = seeml::testing::MakeTinyTokenDecoder(
      kTokVocab, kTokDim, /*heads=*/2, kTokSeq, /*ffn=*/16, 41);
  up::UpdateConfig c = AccumulatingConfig(kTokBatch);
  c.loss = loss;
  c.soft_k = kSoftK;
  c.temperature = kSoftT;
  auto compiled = up::UpdateCompiler(c).Compile(model);
  return compiled ? compiled->plan : std::vector<uint8_t>{};
}
/// The index of `program`'s first instruction of `op`, or SIZE_MAX.
size_t FindOp(const OpenPlan& open, int program, up::OpCode op) {
  for (size_t i = 0; i < open.Count(program); ++i) {
    up::UpdateInstruction ins;
    std::memcpy(&ins,
                open.bytes.data() + open.Offset(program) + i * sizeof(ins),
                sizeof(ins));
    if (ins.opcode == static_cast<uint16_t>(op)) return i;
  }
  return SIZE_MAX;
}
up::UpdateInstruction InstructionAt(const OpenPlan& open, int program,
                                    size_t index) {
  up::UpdateInstruction ins;
  std::memcpy(&ins,
              open.bytes.data() + open.Offset(program) + index * sizeof(ins),
              sizeof(ins));
  return ins;
}
std::string LoadError(OpenPlan& open) {
  const std::vector<uint8_t> edited = open.Sealed();
  UpdateEngine engine;
  const auto loaded = engine.LoadFromMemory(edited.data(), edited.size());
  return loaded.has_value() ? std::string("loaded") : loaded.error();
}

TEST(CoverageTable, ACtxKlPlanLoadsWithItsSoftBoundsAndEvalTail) {
  // The compiled pair loads; the loader recovers the class count that bounds
  // the soft ids and the temperature the corpus must have been distilled at
  // and names the eval program's lone ctx-kl its tail (docs/runtime.md). A
  // composite stays weighted, as xent + kl is.
  const std::vector<uint8_t> plan = CtxKlPlan();
  ASSERT_FALSE(plan.empty());
  ASSERT_OK_AND_ASSIGN(DecodedPlan d, DecodePlan(plan.data(), plan.size()));
  EXPECT_EQ(d.header.version, up::kSeeuCtxKlVersion);
  EXPECT_EQ(d.header.label_kind, up::kLabelKindSoftTeacher);
  EXPECT_EQ(d.soft_classes, uint64_t{kTokVocab});
  EXPECT_EQ(d.soft_temperature_bits, std::bit_cast<uint32_t>(kSoftT));
  EXPECT_EQ(d.eval_tail.kind, EvalTail::kCtxKl);
  EXPECT_EQ(d.eval_tail.b, d.header.label_ref);
  EXPECT_EQ(d.eval_tail.width, uint64_t{kTokVocab});
  EXPECT_EQ(d.eval_tail.soft_k, kSoftK);
  EXPECT_EQ(d.eval_tail.loss_scale, kSoftT * kSoftT);
  // A ragged batch's rows are rescored from the logits at the forward's
  // temperature: the tail names the forward's in[0] and T.
  {
    OpenPlan open(plan);
    const size_t at = FindOp(open, 2, up::OpCode::kCtxKlFwd);
    ASSERT_TRUE(at != SIZE_MAX);
    const up::UpdateInstruction fwd = InstructionAt(open, 2, at);
    EXPECT_EQ(d.eval_tail.logits, fwd.in[0]);
    EXPECT_EQ(d.eval_tail.a, fwd.in[3]);
  }
  EXPECT_EQ(d.eval_tail.temperature, kSoftT);
  EXPECT_EQ(d.num_classes, 0u);  // no softmax: the soft ids are bounded alone
  // The tail is the forward's only when the forward is the program's last
  // instruction: a row is rescored from the logits it read and the q it
  // wrote, and an instruction after it could have reused either range.
  // The same forward one place earlier, a nop after it: weighted.
  {
    OpenPlan open(plan);
    const size_t n = open.Count(2);
    ASSERT_TRUE(n >= 2);
    ASSERT_EQ(FindOp(open, 2, up::OpCode::kCtxKlFwd), n - 1);
    open.Replace(2, n - 2, InstructionAt(open, 2, n - 1));
    open.Replace(2, n - 1, up::UpdateInstruction{});
    const std::vector<uint8_t> edited = open.Sealed();
    ASSERT_OK_AND_ASSIGN(DecodedPlan moved,
                         DecodePlan(edited.data(), edited.size()));
    EXPECT_EQ(moved.eval_tail.kind, EvalTail::kWeighted);
  }
  const std::vector<uint8_t> composite =
      CtxKlPlan(up::LossKind::kXEntPlusCtxKl);
  ASSERT_FALSE(composite.empty());
  ASSERT_OK_AND_ASSIGN(DecodedPlan dc,
                       DecodePlan(composite.data(), composite.size()));
  EXPECT_EQ(dc.eval_tail.kind, EvalTail::kWeighted);
  EXPECT_EQ(dc.num_classes, uint64_t{kTokVocab});
  EXPECT_EQ(dc.soft_classes, uint64_t{kTokVocab});
  // A plan without the pair has neither bound.
  const std::vector<uint8_t> token = TokenPlan();
  ASSERT_OK_AND_ASSIGN(DecodedPlan plain,
                       DecodePlan(token.data(), token.size()));
  EXPECT_EQ(plain.soft_classes, 0u);
  EXPECT_EQ(plain.soft_temperature_bits, 0u);
}

TEST(CoverageTable, NoProgramWritesTheSoftTeacherBlock) {
  // N03 for label_kind 3 (review 2026-12-14): the soft teacher block is the
  // label slot whole — the ids, the probabilities and the rest mass past
  // its first 4 N bytes are the feeder's as the labels are, and the ctx-kl
  // pair indexes with them. A write of one float into the block's last
  // word is refused at load, from each program that has an instruction to
  // replace. (The row above writes an MLP plan's 4 N label bytes only.)
  const std::vector<uint8_t> soft = CtxKlPlan();
  ASSERT_FALSE(soft.empty());
  int programs = 0;
  for (int p = 0; p < kPrograms; ++p) {
    OpenPlan open(soft);
    if (open.Count(p) == 0) continue;
    ++programs;
    ASSERT_TRUE(open.h.label_bytes > 4 * open.h.batch);
    const uint64_t src = open.Scratch(sizeof(float), 0);
    ASSERT_TRUE(src != UINT64_MAX);
    up::UpdateInstruction add{};
    add.opcode = static_cast<uint16_t>(up::OpCode::kAddEW);
    add.in[0] = up::MakeArenaRef(src);
    add.in[1] = up::MakeArenaRef(src);
    add.in[2] = up::MakeArenaRef(up::RefOffset(open.h.label_ref) +
                                 open.h.label_bytes - sizeof(float));
    add.out[0] = 1;
    open.Replace(p, 0, add);
    const std::string why = LoadError(open);
    std::printf("  [ %-5s ] teacher block write: %s\n", kProgramName[p],
                why.c_str());
    EXPECT_STR_CONTAINS(why, "staged label slot");
  }
  EXPECT_EQ(programs, kPrograms);  // the fixture carries all four
}

TEST(CoverageTable, NoByteOfAPlanOrCheckpointPreloadsAStagedSlot) {
  // The header rules of EngineContract.PlanContractKeepsTheStagedSlotsThe
  // FeedersAlone, on a compiled plan (review 2026-12-15). The compiler's
  // layout is what the rules require: the image is the persistent
  // segment's, and the staged slots lie above the segment. A header that
  // declares the image, or the segment a checkpoint restores, to reach the
  // teacher block is refused at load — the block's ids index the logits in
  // the merge program too, which runs with nothing staged.
  const std::vector<uint8_t> soft = CtxKlPlan();
  ASSERT_FALSE(soft.empty());
  {
    OpenPlan open(soft);
    ASSERT_TRUE(open.h.persist_init_size <= open.h.persistent_size);
    ASSERT_TRUE(up::RefOffset(open.h.input_ref) >= open.h.persistent_size);
    ASSERT_TRUE(up::RefOffset(open.h.label_ref) >= open.h.persistent_size);
    EXPECT_STR_CONTAINS(LoadError(open), "loaded");
  }
  {
    OpenPlan open(soft);
    open.h.persist_init_size = open.h.persistent_size + sizeof(float);
    const std::string why = LoadError(open);
    std::printf("  image past the segment: %s\n", why.c_str());
    EXPECT_STR_CONTAINS(why, "persistent image exceeds the persistent segment");
  }
  {
    OpenPlan open(soft);
    open.h.persistent_size =
        up::RefOffset(open.h.label_ref) + open.h.label_bytes;
    // The compiler lays the input slot below the labels, so a segment that
    // reaches the labels has passed the input slot: the input rule answers
    // (the label rule alone is held by the hand-built header above).
    const std::string why = LoadError(open);
    std::printf("  segment over the slots: %s\n", why.c_str());
    EXPECT_STR_CONTAINS(why, "plan input slot lies in the persistent segment");
  }
}

TEST(CoverageTable, TheSoftTeacherBlockIsTheStagedLabelSlot) {
  // SoftTeacherBlockIsStaged: a ctx-kl reads the soft ids as raw
  // indices, so — in every program — its soft operand is the label slot,
  // the plan declares label_kind 3, its rows are the batch, and the slot
  // holds the block of exactly its k.
  const std::vector<uint8_t> token = TokenPlan();
  const std::vector<uint8_t> ctx = CtxKlPlan();
  ASSERT_FALSE(token.empty());
  ASSERT_FALSE(ctx.empty());
  // The pair planted in a plan of class labels, in each program.
  OpenPlan source(ctx);
  const size_t at = FindOp(source, 0, up::OpCode::kCtxKlFwd);
  ASSERT_TRUE(at != SIZE_MAX);
  for (int p = 0; p < kPrograms; ++p) {
    OpenPlan open(token);
    ASSERT_TRUE(open.Count(p) > 0);
    // The operands past the arena's old end, apart from everything else.
    const uint64_t rows = uint64_t{kTokBatch} * kTokVocab * 4;
    const uint64_t logits = (open.h.arena_size + 63) & ~uint64_t{63};
    const uint64_t loss = logits + rows, q = loss + 64;
    open.h.arena_size = q + rows;
    up::UpdateInstruction ins = InstructionAt(source, 0, at);
    ins.in[0] = up::MakeArenaRef(logits);
    ins.in[1] = open.h.label_ref;
    ins.in[2] = up::MakeArenaRef(loss);
    ins.in[3] = up::MakeArenaRef(q);
    // The label slot holds 4 bytes a row: k = 1 covers 16 bytes a row, so
    // the soft extent runs past the slot but inside the arena.
    ins.out[2] = 1;
    open.h.version = up::kSeeuCtxKlVersion;
    open.Replace(p, 0, ins);
    const std::string why = LoadError(open);
    std::printf("  [ %-5s ] ctx-kl over class labels: %s\n", kProgramName[p],
                why.c_str());
    EXPECT_STR_CONTAINS(why, "without the soft teacher block");
  }
  // The compiled plan, each binding broken in its train program.
  const auto broken = [&](auto mutate, const char* needle) {
    OpenPlan open(ctx);
    for (const up::OpCode op : {up::OpCode::kCtxKlFwd, up::OpCode::kCtxKlBwd}) {
      const size_t i = FindOp(open, 0, op);
      ASSERT_TRUE(i != SIZE_MAX);
      up::UpdateInstruction ins = InstructionAt(open, 0, i);
      mutate(ins, open);
      open.Replace(0, i, ins);
      EXPECT_STR_CONTAINS(LoadError(open), needle);
      open = OpenPlan(ctx);
    }
  };
  using I = up::UpdateInstruction;
  // Another arena range the size of the slot — past the arena's old end,
  // where nothing else lives: not the staged slot.
  broken([](I& i, OpenPlan& o) {
    const uint64_t fresh = (o.h.arena_size + 63) & ~uint64_t{63};
    o.h.arena_size = fresh + o.h.label_bytes;
    i.in[1] = up::MakeArenaRef(fresh);
  }, "not the plan's staged label slot");
  broken([](I& i, OpenPlan&) {
    i.out[0] = (up::HighWord(i.out[0]) / 2) << 32 | up::LowWord(i.out[0]);
  }, "row count disagrees with the plan batch");
  broken([](I& i, OpenPlan&) { i.out[2] = kSoftK - 1; },
         "does not hold the soft teacher block");
  // The header's label kind, or its slot's width, against the pair.
  // (Class labels with their own slot width: the header is then a class
  // label plan's, and what refuses it is the pair.)
  OpenPlan kind(ctx);
  kind.h.label_kind = 1;
  kind.h.label_bytes = 4 * kind.h.batch;
  EXPECT_STR_CONTAINS(LoadError(kind), "without the soft teacher block");
  OpenPlan width(ctx);
  width.h.label_bytes -= 4;
  EXPECT_STR_CONTAINS(LoadError(width), "does not hold the soft teacher block");
  // A soft-teacher plan whose train (or eval) program lost its ctx-kl.
  for (const int p : {0, 2}) {
    OpenPlan open(ctx);
    for (const up::OpCode op : {up::OpCode::kCtxKlFwd, up::OpCode::kCtxKlBwd}) {
      const size_t i = FindOp(open, p, op);
      if (i != SIZE_MAX) open.Replace(p, i, up::UpdateInstruction{});
    }
    EXPECT_STR_CONTAINS(LoadError(open),
                        "train and eval programs do not both carry a ctx_kl");
  }
}

TEST(CoverageTable, EveryCtxKlInstructionAgreesOnItsClassesAndTemperature) {
  // One class count bounds the soft ids and one temperature binds
  // the corpus, so the loader refuses a plan whose ctx-kl instructions name
  // two of either.
  const std::vector<uint8_t> ctx = CtxKlPlan();
  ASSERT_FALSE(ctx.empty());
  const auto f32 = [](float f) { return uint64_t{std::bit_cast<uint32_t>(f)}; };
  {
    OpenPlan open(ctx);
    const size_t i = FindOp(open, 0, up::OpCode::kCtxKlBwd);
    ASSERT_TRUE(i != SIZE_MAX);
    up::UpdateInstruction ins = InstructionAt(open, 0, i);
    ins.out[1] = (f32(kSoftT * kSoftT) << 32) | f32(1.0f);
    open.Replace(0, i, ins);
    EXPECT_STR_CONTAINS(LoadError(open), "temperatures disagree");
  }
  {
    OpenPlan open(ctx);
    const size_t i = FindOp(open, 0, up::OpCode::kCtxKlBwd);
    up::UpdateInstruction ins = InstructionAt(open, 0, i);
    ins.out[0] = up::PackWords(up::HighWord(ins.out[0]), kTokVocab / 2);
    open.Replace(0, i, ins);
    EXPECT_STR_CONTAINS(LoadError(open), "class counts disagree");
  }
}

TEST(RelaxedPermit, ARelaxedPlanLoadsOnlyUnderItsCertifiedSeal) {
  const std::vector<uint8_t> relaxed = MlpPlanAt(up::Precision::kCertifiedBf16);
  ASSERT_FALSE(relaxed.empty());
  const uint64_t count = RelaxedIn(relaxed);
  ASSERT_GT(count, 0u);
  const uint64_t seal = OpenPlan(relaxed).h.plan_hash;
  ASSERT_NE(seal, 0u);
  const std::string counted =
      "the plan carries " + std::to_string(count) + " relaxed instruction(s)";

  // No permit — the default of every load, and of a runner built without
  // SEEML_CERTIFIED_PLAN_HASH (CertifiedPlan(0)).
  {
    UpdateEngine engine;
    const auto refused = engine.LoadFromMemory(relaxed.data(), relaxed.size());
    ASSERT_FALSE(refused.has_value());
    EXPECT_STR_CONTAINS(refused.error(), kNoCertificate);
    EXPECT_STR_CONTAINS(refused.error(), counted);
    EXPECT_TRUE(WellFormedDiagnostic(refused.error()));
    EXPECT_ERROR_CONTAINS(
        engine.LoadFromMemory(relaxed.data(), relaxed.size(),
                              RelaxedPlanPermit::CertifiedPlan(0)),
        kNoCertificate);
  }
  // A certificate for another plan: any other seal, one bit away included.
  for (const uint64_t other : {seal ^ 1, seal ^ (uint64_t{1} << 63), ~seal}) {
    UpdateEngine engine;
    EXPECT_ERROR_CONTAINS(
        engine.LoadFromMemory(relaxed.data(), relaxed.size(),
                              RelaxedPlanPermit::CertifiedPlan(other)),
        kAnotherPlan);
  }
  // Its own seal: the plan loads and trains.
  {
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(relaxed.data(), relaxed.size(),
                                    RelaxedPlanPermit::CertifiedPlan(seal)));
    ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(32, kInDim, 7));
    ASSERT_OK(engine.Train(data, 2, QuietOptions()));
  }
  // The measurement permission — named, and not a certificate.
  {
    UpdateEngine engine;
    ASSERT_OK(
        engine.LoadFromMemory(relaxed.data(), relaxed.size(),
                              RelaxedPlanPermit::UncertifiedForMeasurement()));
  }
  // The same plan re-sealed after an edit is another plan: the seal the
  // binary carries no longer names it.
  {
    OpenPlan open(relaxed);
    open.h.default_steps += 1;
    const std::vector<uint8_t> edited = open.Sealed();
    ASSERT_NE(OpenPlan(edited).h.plan_hash, seal);
    UpdateEngine engine;
    EXPECT_ERROR_CONTAINS(
        engine.LoadFromMemory(edited.data(), edited.size(),
                              RelaxedPlanPermit::CertifiedPlan(seal)),
        kAnotherPlan);
  }
}

TEST(RelaxedPermit, ACpuScopedPermitAdmitsThePlanAndDeclinesNothingOnTheCpu) {
  // RelaxedPlanPermit::Scope::kCpuOnly (certify_numerics.py --scope cpu):
  // the seal rule is unchanged — the plan loads under its own seal only —
  // and on the CPU, the backend the certificate priced, nothing is
  // declined. (Metal declines every relaxed instruction:
  // metal_backend_test's ACpuScopedCertificateRunsThePlanExactOnMetal.)
  using Scope = RelaxedPlanPermit::Scope;
  const std::vector<uint8_t> relaxed = MlpPlanAt(up::Precision::kCertifiedBf16);
  ASSERT_FALSE(relaxed.empty());
  const uint64_t seal = OpenPlan(relaxed).h.plan_hash;
  static_assert(!RelaxedPlanPermit::CertifiedPlan(1).cpu_only());
  static_assert(
      RelaxedPlanPermit::CertifiedPlan(1, Scope::kCpuOnly).cpu_only());
  static_assert(!RelaxedPlanPermit::UncertifiedForMeasurement().cpu_only());
  {
    UpdateEngine engine;
    EXPECT_ERROR_CONTAINS(
        engine.LoadFromMemory(
            relaxed.data(), relaxed.size(),
            RelaxedPlanPermit::CertifiedPlan(seal ^ 1, Scope::kCpuOnly)),
        kAnotherPlan);
  }
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(
      relaxed.data(), relaxed.size(),
      RelaxedPlanPermit::CertifiedPlan(seal, Scope::kCpuOnly)));
  EXPECT_EQ(engine.relaxed_declined(), 0u);
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(32, kInDim, 7));
  ASSERT_OK(engine.Train(data, 2, QuietOptions()));
}

TEST(RelaxedPermit, EveryLoadRouteHoldsTheRule) {
  // Embedded (LoadFromMemory), disk mode and --plan (LoadFromFileMapped),
  // and the tools' buffered read (LoadFromFile): one rule.
  const std::vector<uint8_t> relaxed = MlpPlanAt(up::Precision::kCertifiedBf16);
  ASSERT_FALSE(relaxed.empty());
  const uint64_t seal = OpenPlan(relaxed).h.plan_hash;
  seeml::testing::ScopedTempDir dir;
  const std::string path = dir.File("update_plan.seeu");
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(relaxed.data()),
            static_cast<std::streamsize>(relaxed.size()));
    ASSERT_TRUE(f.good());
  }
  const RelaxedPlanPermit own = RelaxedPlanPermit::CertifiedPlan(seal);
  const RelaxedPlanPermit other = RelaxedPlanPermit::CertifiedPlan(seal + 1);
  {
    UpdateEngine engine;
    EXPECT_ERROR_CONTAINS(engine.LoadFromFileMapped(path), kNoCertificate);
    EXPECT_ERROR_CONTAINS(engine.LoadFromFileMapped(path, other), kAnotherPlan);
    ASSERT_OK(engine.LoadFromFileMapped(path, own));
  }
  {
    UpdateEngine engine;
    EXPECT_ERROR_CONTAINS(engine.LoadFromFile(path), kNoCertificate);
    EXPECT_ERROR_CONTAINS(engine.LoadFromFile(path, other), kAnotherPlan);
    ASSERT_OK(engine.LoadFromFile(path, own));
  }
  {
    // A refused relaxed plan leaves the plan already loaded in place: the
    // exact package given a relaxed --plan keeps nothing of it.
    const std::vector<uint8_t> exact = MlpPlanAt(up::Precision::kF32);
    ASSERT_FALSE(exact.empty());
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(exact.data(), exact.size()));
    const uint64_t loaded = engine.header().plan_hash;
    EXPECT_ERROR_CONTAINS(engine.LoadFromFileMapped(path), kNoCertificate);
    EXPECT_EQ(engine.header().plan_hash, loaded);
    EXPECT_EQ(engine.plan_size(), exact.size());
  }
}

TEST(RelaxedPermit, AnExactPlanLoadsUnderEveryPermit) {
  const std::vector<uint8_t> exact = MlpPlanAt(up::Precision::kF32);
  ASSERT_FALSE(exact.empty());
  ASSERT_EQ(RelaxedIn(exact), 0u);
  const uint64_t seal = OpenPlan(exact).h.plan_hash;
  for (const RelaxedPlanPermit permit :
       {RelaxedPlanPermit{}, RelaxedPlanPermit::CertifiedPlan(seal),
        RelaxedPlanPermit::CertifiedPlan(seal ^ 1),
        RelaxedPlanPermit::UncertifiedForMeasurement()}) {
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(exact.data(), exact.size(), permit));
  }
}

TEST(RelaxedPermit, TheRuleCountsEveryProgram) {
  // The executor contract already refuses the bit outside the train and
  // step programs; the permit rule does not lean on it. One flagged
  // instruction in any of the four programs needs the permit.
  up::PlanHeader h{};
  h.plan_hash = 0x1234;
  up::UpdateInstruction flagged{};
  flagged.flags = up::kFlagRelaxed;
  const up::UpdateInstruction plain{};
  for (int p = 0; p < kPrograms; ++p) {
    std::vector<up::UpdateInstruction> programs[kPrograms];
    for (auto& program : programs) program.push_back(plain);
    programs[p].push_back(flagged);
    auto verify = [&](RelaxedPlanPermit permit) {
      return VerifyRelaxedPermit(h, programs[0], programs[1], programs[2],
                                 programs[3], permit);
    };
    EXPECT_ERROR_CONTAINS(verify({}), "the plan carries 1 relaxed");
    EXPECT_ERROR_CONTAINS(verify(RelaxedPlanPermit::CertifiedPlan(0x1235)),
                          kAnotherPlan);
    ASSERT_OK(verify(RelaxedPlanPermit::CertifiedPlan(0x1234)));
    ASSERT_OK(verify(RelaxedPlanPermit::UncertifiedForMeasurement()));
  }
  // A zero seal certifies nothing, even for a plan whose seal is zero.
  h.plan_hash = 0;
  std::vector<up::UpdateInstruction> train{flagged};
  EXPECT_ERROR_CONTAINS(
      VerifyRelaxedPermit(h, train, {}, {}, {},
                          RelaxedPlanPermit::CertifiedPlan(0)),
      kNoCertificate);
}

}  // namespace
