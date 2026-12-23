// =============================================================================
// UpdateEngine tests: plan ingestion hardening (corrupt headers, out-of-bounds
// instructions), dataset/plan contract validation at Train() time, checkpoint
// round-trips, and the merge-before-commit protocol.
// =============================================================================

#include <bit>
#include <chrono>
#include <cstddef>
#include <expected>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include "compiler/driver/update_compiler.h"
#include "source/plan/update_types.h"
#include "runtime/pipeline/dataset.h"
#include "runtime/storage/checkpoint.h"
#include "runtime/storage/checkpoint_format.h"
#include "runtime/storage/durable_io.h"
#include "runtime/dispatcher/update_engine.h"
#include "runtime/executor/kernel_policy.h"
#include "runtime/loader/plan_loader.h"
#include "runtime/profiler/energy_meter.h"
#include "runtime/profiler/runtime_screen.h"
#include "source/statistics/screens.h"
#include "source/identity/hash.h"
#include "source/parallel/parallel_for.h"
#include "compiler/frontend/ingressor/export_report.h"
#include "compiler/frontend/ingressor/model_reader.h"
#include "compiler/frontend/egressor/model_writer.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"
#include "test/support/scoped_temp_dir.h"

namespace {

using namespace seeml::update;
using seeml::update_rt::Dataset;
using seeml::update_rt::TrainOptions;
using seeml::update_rt::UpdateEngine;
using seeml::testing::BaseConfig;
using seeml::testing::MakeClassificationData;
using seeml::testing::MakeMlp;
using seeml::testing::ScopedTempDir;

constexpr int64_t kInDim = 6;
constexpr int64_t kBatch = 4;

/// Compiles the standard test MLP into a plan blob.
std::vector<uint8_t> CompilePlan(UpdateConfig config, uint64_t seed = 1) {
  SmfModel model = MakeMlp(kInDim, 10, 3, seed);
  auto compiled = UpdateCompiler(config).Compile(model);
  if (!compiled) return {};
  return compiled->plan;
}

PlanHeader HeaderOf(const std::vector<uint8_t>& plan) {
  PlanHeader h;
  std::memcpy(&h, plan.data(), sizeof(h));
  return h;
}

/// Recomputes the plan's integrity hash after a deliberate mutation, so a
/// test reaches the specific validator it targets instead of tripping the
/// corruption gate. (The gate itself is covered by RejectsCorruptedBlob.)
void ResealPlan(std::vector<uint8_t>& plan) {
  constexpr size_t kHashAt = offsetof(PlanHeader, plan_hash);
  const uint64_t h = PlanSelfHash(plan.data(), plan.size(), kHashAt);
  std::memcpy(plan.data() + kHashAt, &h, sizeof(h));
}

void PutHeader(std::vector<uint8_t>& plan, const PlanHeader& h) {
  std::memcpy(plan.data(), &h, sizeof(h));
  ResealPlan(plan);
}

TrainOptions Quiet() {
  TrainOptions options;
  options.log_every = 0;
  return options;
}

TEST(UpdateEngineLoad, AcceptsCompiledPlan) {
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  EXPECT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  EXPECT_EQ(engine.step(), 0u);
  EXPECT_EQ(engine.header().magic, kSeeuMagic);
  EXPECT_EQ(engine.header().batch, static_cast<uint64_t>(kBatch));
}

TEST(UpdateEngineLoad, HeaderGemmTilesReachTheBackendAndNeverChangeBits) {
  // The compiler's kernel policy (v11) rides in the header; the engine
  // hands it to the backend after Bind, and a trained arena is bit for bit
  // the arena the defaults produce — the property that lets a measured
  // table (tool/autotune.py) pick any geometry the kernels accept.
  UpdateConfig tuned = BaseConfig(kBatch);
  tuned.gemm_tile_k = 8;
  tuned.gemm_tile_n = 4;  // tiny tiles: every boundary the 10-wide MLP has
  const std::vector<uint8_t> plan_default = CompilePlan(BaseConfig(kBatch));
  const std::vector<uint8_t> plan_tuned = CompilePlan(tuned);
  ASSERT_FALSE(plan_default.empty());
  ASSERT_FALSE(plan_tuned.empty());
  EXPECT_EQ(HeaderOf(plan_default).gemm_tile_k, 0u);
  EXPECT_EQ(HeaderOf(plan_tuned).gemm_tile_k, 8u);
  EXPECT_EQ(HeaderOf(plan_tuned).gemm_tile_n, 4u);
  EXPECT_EQ(HeaderOf(plan_tuned).version, kSeeuPreInt8MomentsVersion);

  // Two datasets: a Dataset carries its shuffle position across Train
  // calls, so sharing one would feed the second engine different batches.
  auto data_default = MakeClassificationData(64, kInDim, 5);
  auto data_tuned = MakeClassificationData(64, kInDim, 5);
  ASSERT_TRUE(data_default.has_value() && data_tuned.has_value());
  UpdateEngine by_default, by_tuned;
  EXPECT_OK(
      by_default.LoadFromMemory(plan_default.data(), plan_default.size()));
  EXPECT_OK(by_tuned.LoadFromMemory(plan_tuned.data(), plan_tuned.size()));
  EXPECT_EQ(by_default.gemm_tiles().k,
            seeml::update_rt::kernels::kDefaultGemmTiles.k);
  EXPECT_EQ(by_tuned.gemm_tiles().k, 8u);
  EXPECT_EQ(by_tuned.gemm_tiles().n, 4u);
  EXPECT_OK(by_default.Train(*data_default, 12, Quiet()));
  EXPECT_OK(by_tuned.Train(*data_tuned, 12, Quiet()));
  ASSERT_EQ(by_default.header().arena_size, by_tuned.header().arena_size);
  EXPECT_EQ(std::memcmp(by_default.arena(), by_tuned.arena(),
                        by_default.header().arena_size),
            0);

  // The compiler refuses a K tile off the unroll before any plan exists.
  UpdateConfig bad = BaseConfig(kBatch);
  bad.gemm_tile_k = 6;
  EXPECT_TRUE(CompilePlan(bad).empty());
  // And the runtime refuses one smuggled into a sealed plan.
  std::vector<uint8_t> forged = plan_tuned;
  PlanHeader h = HeaderOf(forged);
  h.gemm_tile_k = 6;
  PutHeader(forged, h);
  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(forged.data(), forged.size()),
                        "4-wide unroll");
}

TEST(UpdateEngineLoad, RejectsTruncatedHeader) {
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(plan.data(), 16),
                        "smaller than its header");
}

TEST(UpdateEngineLoad, RejectsBadMagicAndVersion) {
  std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());

  {
    std::vector<uint8_t> bad = plan;
    PlanHeader h = HeaderOf(bad);
    h.magic = 0xDEADBEEF;
    PutHeader(bad, h);
    UpdateEngine engine;
    EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(bad.data(), bad.size()),
                          "bad plan magic");
  }
  {
    // A plan from a future runtime: readable-range rejection, and the
    // message names the negotiated range so the operator knows which side
    // to upgrade.
    std::vector<uint8_t> bad = plan;
    PlanHeader h = HeaderOf(bad);
    h.version = kSeeuVersion + 1;
    PutHeader(bad, h);
    UpdateEngine engine;
    EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(bad.data(), bad.size()),
                          "unsupported plan version");
    const auto r = engine.LoadFromMemory(bad.data(), bad.size());
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), "v" + std::to_string(kSeeuOldestReadable) +
                                       "..v" + std::to_string(kSeeuVersion));
  }
  {
    // A plan below the semantic-compatibility floor (v2's source_model_hash
    // would mis-verify under the current hash): rejected, never misread.
    std::vector<uint8_t> bad = plan;
    PlanHeader h = HeaderOf(bad);
    h.version = kSeeuOldestReadable - 1;
    PutHeader(bad, h);
    UpdateEngine engine;
    EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(bad.data(), bad.size()),
                          "unsupported plan version");
  }
}

TEST(UpdateEngineLoad, RejectsSectionOutOfBounds) {
  std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  PlanHeader h = HeaderOf(plan);
  h.train_instr_offset = plan.size();  // count > 0 pushes past the end
  PutHeader(plan, h);
  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(plan.data(), plan.size()),
                        "section out of bounds");
}

TEST(UpdateEngineLoad, RejectsPersistentSegmentExceedingArena) {
  std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  PlanHeader h = HeaderOf(plan);
  h.persistent_size = h.arena_size + 1;
  PutHeader(plan, h);
  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(plan.data(), plan.size()),
                        "persistent segment exceeds arena");
}

TEST(UpdateEngineLoad, RejectsCorruptedBlob) {
  std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  // One flipped bit anywhere in the blob — deliberately NOT resealed.
  plan[plan.size() / 2] ^= 0x40;
  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(plan.data(), plan.size()),
                        "hash mismatch");
}

TEST(UpdateEngineLoad, RejectsUnknownOpcode) {
  std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  const PlanHeader h = HeaderOf(plan);
  UpdateInstruction ins;
  std::memcpy(&ins, plan.data() + h.train_instr_offset, sizeof(ins));
  ins.opcode = 999;
  std::memcpy(plan.data() + h.train_instr_offset, &ins, sizeof(ins));
  ResealPlan(plan);

  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(plan.data(), plan.size()),
                        "unknown opcode");
}

TEST(UpdateEngineLoad, RejectsOperandOutsideItsAddressSpace) {
  std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  const PlanHeader h = HeaderOf(plan);
  UpdateInstruction ins;
  std::memcpy(&ins, plan.data() + h.train_instr_offset, sizeof(ins));
  ins.in[0] = MakeArenaRef(h.arena_size + (1ULL << 32));  // far outside
  std::memcpy(plan.data() + h.train_instr_offset, &ins, sizeof(ins));
  ResealPlan(plan);

  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(plan.data(), plan.size()),
                        "out of bounds");
}

// #223: one optimizer step runs grad_accum_steps passes of the train
// program and a stop is polled only between steps, so the header's count is
// bounded — a compiled accumulating plan resealed with one more than the
// bound is refused at load, naming the field and the bound; at the bound it
// loads. (The fuzzer's 2 -> 2^30 + 2 flip loaded and ran for days.)
TEST(UpdateEngineLoad, RejectsAccumulationAboveTheBound) {
  UpdateConfig config = BaseConfig(kBatch);
  config.grad_accum_steps = 2;
  std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());
  PlanHeader h = HeaderOf(plan);
  ASSERT_EQ(h.grad_accum_steps, 2u);

  h.grad_accum_steps = seeml::update::kMaxGradAccumSteps;
  PutHeader(plan, h);
  UpdateEngine at_bound;
  EXPECT_OK(at_bound.LoadFromMemory(plan.data(), plan.size()));

  for (const uint32_t over : {seeml::update::kMaxGradAccumSteps + 1,
                              uint32_t{2} + (uint32_t{1} << 30), UINT32_MAX}) {
    h.grad_accum_steps = over;
    PutHeader(plan, h);
    UpdateEngine engine;
    const auto r = engine.LoadFromMemory(plan.data(), plan.size());
    EXPECT_ERROR_CONTAINS(r, "plan grad_accum_steps " + std::to_string(over) +
                                 " exceeds the bound of 65536");
  }
}

TEST(UpdateEngineLoad, RejectsClassLabelPlanWithoutSoftmax) {
  // label_kind == 1 promises the raw dataset labels are validated against a
  // softmax class width; a plan claiming class labels while carrying no
  // softmax would leave them indexing kernels unvalidated. Regression: the
  // check must run against the candidate plan being loaded — a previous
  // implementation scanned the engine's (still empty) member programs and
  // the previous plan's header, so on a fresh engine it never fired.
  UpdateConfig config = BaseConfig(kBatch);
  config.loss = LossKind::kMse;
  std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());
  PlanHeader h = HeaderOf(plan);
  ASSERT_EQ(h.label_kind, 2u);
  h.label_kind = 1;  // lie: class labels, but no softmax in any program
  h.label_bytes = kBatch * sizeof(int32_t);
  PutHeader(plan, h);

  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(engine.LoadFromMemory(plan.data(), plan.size()),
                        "carries no softmax");
}

TEST(UpdateEngineLoad, BindsSoftmaxLabelsToTheStagedSlot) {
  // The softmax pair indexes probability rows with raw i32 labels — safe
  // only because the feeder contract validates exactly the label slot's
  // `batch` staged entries. A plan pointing a softmax's label operand
  // anywhere else, or claiming more rows than the staged batch, or
  // claiming no class labels at all, would turn unvalidated bytes into
  // indices (an OOB write through the backward kernel) — it must never
  // reach dispatch.
  const std::vector<uint8_t> pristine = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(pristine.empty());
  const PlanHeader h = HeaderOf(pristine);

  // Locate the train program's softmax forward.
  uint64_t at = 0;
  UpdateInstruction ins;
  for (uint64_t i = 0; i < h.train_instr_count; ++i) {
    std::memcpy(&ins, pristine.data() + h.train_instr_offset + i * sizeof(ins),
                sizeof(ins));
    if (ins.opcode == static_cast<uint16_t>(OpCode::kSoftmaxXEntFwd)) {
      at = h.train_instr_offset + i * sizeof(ins);
      break;
    }
  }
  ASSERT_NE(at, 0u);

  auto patched = [&](auto&& mutate) {
    std::vector<uint8_t> plan = pristine;
    UpdateInstruction m = ins;
    mutate(m);
    std::memcpy(plan.data() + at, &m, sizeof(m));
    ResealPlan(plan);
    UpdateEngine engine;
    return engine.LoadFromMemory(plan.data(), plan.size());
  };

  EXPECT_ERROR_CONTAINS(
      patched([&](UpdateInstruction& m) { m.in[1] = h.input_ref; }),
      "not the plan's staged label slot");
  EXPECT_ERROR_CONTAINS(
      patched([&](UpdateInstruction& m) { m.out[0] = h.batch / 2; }),
      "row count disagrees");

  std::vector<uint8_t> no_labels = pristine;
  PlanHeader lied = h;
  lied.label_kind = 0;
  PutHeader(no_labels, lied);
  UpdateEngine engine;
  EXPECT_ERROR_CONTAINS(
      engine.LoadFromMemory(no_labels.data(), no_labels.size()),
      "without class labels");
}

TEST(UpdateEngineLoad, LoadFromFileMatchesLoadFromMemory) {
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  const std::string path = dir.File("plan.seeu");
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(plan.data()),
            static_cast<std::streamsize>(plan.size()));
  }

  UpdateEngine from_file, from_memory;
  ASSERT_OK(from_file.LoadFromFile(path));
  ASSERT_OK(from_memory.LoadFromMemory(plan.data(), plan.size()));
  EXPECT_EQ(from_file.header().arena_size, from_memory.header().arena_size);

  // Both engines start from the same persistent image.
  EXPECT_EQ(std::memcmp(from_file.arena(), from_memory.arena(),
                        from_file.header().persistent_size),
            0);

  EXPECT_ERROR_CONTAINS(from_file.LoadFromFile(dir.File("missing.seeu")),
                        "cannot open");
}

TEST(UpdateEngineLoad, MappedPlanIsTheEmbeddedPlanAndFailsClosed) {
  // The disk-resident package mode (#158): the plan file beside the binary
  // is mapped, not copied — page-aligned like the .incbin embedding, so
  // the frozen weights can be wrapped zero-copy — and validated exactly as
  // the embedded form is. A file that is absent, not a plan, corrupt or
  // truncated is refused and leaves the loaded plan untouched.
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  auto write = [&](const std::string& path, const std::vector<uint8_t>& b) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()),
            static_cast<std::streamsize>(b.size()));
  };
  const std::string path = dir.File("update_plan.seeu");
  write(path, plan);

  UpdateEngine mapped, embedded;
  ASSERT_OK(mapped.LoadFromFileMapped(path));
  ASSERT_OK(embedded.LoadFromMemory(plan.data(), plan.size()));
  EXPECT_EQ(mapped.plan_size(), plan.size());
  EXPECT_TRUE(mapped.plan_data() != nullptr);
  const auto page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(mapped.plan_data()) % page, 0u);
  EXPECT_EQ(std::memcmp(mapped.plan_data(), plan.data(), plan.size()), 0);
  EXPECT_EQ(mapped.header().plan_hash, embedded.header().plan_hash);
  EXPECT_EQ(std::memcmp(mapped.arena(), embedded.arena(),
                        mapped.header().persistent_size),
            0);
  // Same bits from either source.
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(32, kInDim, 1));
  ASSERT_OK_AND_ASSIGN(const auto r1, mapped.Train(data, 3, Quiet()));
  ASSERT_OK_AND_ASSIGN(Dataset again, MakeClassificationData(32, kInDim, 1));
  ASSERT_OK_AND_ASSIGN(const auto r2, embedded.Train(again, 3, Quiet()));
  EXPECT_EQ(r1.final_avg_loss, r2.final_avg_loss);

  // Fails closed, and a refusal leaves the loaded plan usable.
  EXPECT_ERROR_CONTAINS(mapped.LoadFromFileMapped(dir.File("absent.seeu")),
                        "cannot open the update plan");
  std::vector<uint8_t> corrupt = plan;
  corrupt[corrupt.size() / 2] ^= 0x5a;
  write(dir.File("corrupt.seeu"), corrupt);
  EXPECT_ERROR_CONTAINS(mapped.LoadFromFileMapped(dir.File("corrupt.seeu")),
                        "plan hash mismatch");
  write(dir.File("model.smf"), std::vector<uint8_t>(4096, 0x41));
  EXPECT_ERROR_CONTAINS(mapped.LoadFromFileMapped(dir.File("model.smf")),
                        "bad plan magic");
  write(dir.File("short.seeu"),
        std::vector<uint8_t>(plan.begin(), plan.begin() + 16));
  EXPECT_ERROR_CONTAINS(mapped.LoadFromFileMapped(dir.File("short.seeu")),
                        "smaller than its header");
  write(dir.File("empty.seeu"), {});
  EXPECT_ERROR_CONTAINS(mapped.LoadFromFileMapped(dir.File("empty.seeu")),
                        "cannot size");
  EXPECT_ERROR_CONTAINS(mapped.LoadFromFileMapped(dir.path().string()),
                        "cannot size");
  EXPECT_EQ(mapped.plan_size(), plan.size());
  EXPECT_EQ(std::memcmp(mapped.plan_data(), plan.data(), plan.size()), 0);
  ASSERT_OK_AND_ASSIGN(Dataset more, MakeClassificationData(32, kInDim, 1));
  EXPECT_OK(mapped.Train(more, 1, Quiet()));
  // The file itself was never written through the private mapping.
  {
    const std::vector<uint8_t> file =
        seeml::update_rt::ReadFileBytes(path).value();
    EXPECT_EQ(file.size(), plan.size());
    size_t first_diff = 0;
    while (first_diff < std::min(file.size(), plan.size()) &&
           file[first_diff] == plan[first_diff])
      ++first_diff;
    EXPECT_EQ(first_diff, plan.size());
  }

  // A later load from memory or from a heap read supersedes the mapping,
  // and a mapping supersedes them — every order leaves one plan loaded.
  ASSERT_OK(mapped.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK(mapped.LoadFromFileMapped(path));
  ASSERT_OK(mapped.LoadFromFile(path));
  ASSERT_OK(mapped.LoadFromFileMapped(path));
  EXPECT_EQ(mapped.plan_size(), plan.size());
}

TEST(UpdateEngineTrain, ValidatesDatasetAgainstPlan) {
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  // Wrong input width.
  ASSERT_OK_AND_ASSIGN(Dataset wrong_width,
                       MakeClassificationData(32, kInDim + 1, 1));
  EXPECT_ERROR_CONTAINS(engine.Train(wrong_width, 5, Quiet()), "input width");

  // Wrong label kind (unlabeled data on a cross-entropy plan).
  ASSERT_OK_AND_ASSIGN(Dataset unlabeled,
                       seeml::testing::MakeUnlabeledData(32, kInDim, 2));
  EXPECT_ERROR_CONTAINS(engine.Train(unlabeled, 5, Quiet()), "label kind");

  // Class label out of range for the plan's softmax width (3 classes).
  std::vector<uint8_t> labels(kBatch * sizeof(int32_t), 0);
  reinterpret_cast<int32_t*>(labels.data())[1] = 7;
  ASSERT_OK_AND_ASSIGN(
      Dataset bad_labels,
      Dataset::FromMemory(std::vector<float>(kBatch * kInDim, 0.5f),
                          std::move(labels), kBatch, kInDim, 1, 0));
  EXPECT_ERROR_CONTAINS(engine.Train(bad_labels, 5, Quiet()), "outside [0, 3)");
}

TEST(UpdateEngineTrain, UsesDefaultStepsWhenZeroRequested) {
  UpdateConfig config = BaseConfig(kBatch);
  config.default_steps = 5;
  const std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 3));
  ASSERT_OK_AND_ASSIGN(auto report, engine.Train(data, 0, Quiet()));
  EXPECT_EQ(report.steps, 5u);
  EXPECT_EQ(engine.step(), 5u);
}

TEST(UpdateEngineTrain, RejectsZeroStepsWithoutDefault) {
  // The compiler refuses a zero budget (E8), so no current plan has one;
  // the runtime guard is for the plans that predate that, reproduced here
  // by patching the header.
  std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  PlanHeader h = HeaderOf(plan);
  h.default_steps = 0;
  PutHeader(plan, h);
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 4));
  EXPECT_ERROR_CONTAINS(engine.Train(data, 0, Quiet()), "no steps requested");
}

TEST(UpdateEngineTrain, ExecuteTrainOnceInvalidatesAnEarlierMerge) {
  // Every parameter-mutating path must stale out previously materialized
  // deltas — including this probe hook, which was the one gap: commit
  // after RunMerge -> ExecuteTrainOnce would patch the model with deltas
  // that no longer match the adapters.
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK(engine.RunMerge());
  engine.ExecuteTrainOnce();
  EXPECT_ERROR_CONTAINS(engine.CommitToModel("unused.smf", "unused.out"),
                        "RunMerge() must precede");
}

TEST(UpdateEngineTrain, ExecuteTrainOnceBumpsStepFromZero) {
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  EXPECT_EQ(engine.step(), 0u);

  seeml::testing::FillSlots(engine, std::vector<float>(kBatch * kInDim, 0.1f),
                            {0, 1, 2, 1});
  engine.ExecuteTrainOnce();  // AdamW bias correction is 1-indexed
  EXPECT_EQ(engine.step(), 1u);
  EXPECT_GT(engine.LossValue(), 0.0f);
}

TEST(UpdateEngineCheckpoint, RoundTripRestoresPersistentState) {
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 5));

  ASSERT_OK(engine.Train(data, 3, Quiet()));
  EXPECT_EQ(engine.step(), 3u);
  const std::string path = dir.File("ckpt.bin");
  ASSERT_OK(engine.SaveCheckpoint(path));
  std::vector<uint8_t> saved(engine.header().persistent_size);
  std::memcpy(saved.data(), engine.arena(), saved.size());

  // Diverge, then restore.
  ASSERT_OK(engine.Train(data, 4, Quiet()));
  EXPECT_EQ(engine.step(), 7u);
  ASSERT_OK(engine.LoadCheckpoint(path));
  EXPECT_EQ(engine.step(), 3u);
  EXPECT_EQ(std::memcmp(engine.arena(), saved.data(), saved.size()), 0);
}

TEST(UpdateEngineCheckpoint, ResumedRunMatchesUninterruptedRunBitwise) {
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());

  // The uninterrupted twin: 6 steps over a shuffled feeder.
  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset d1, MakeClassificationData(10, kInDim, 5));
  d1.EnableShuffle(42);
  ASSERT_OK(straight.Train(d1, 6, Quiet()));

  // The interrupted twin: 3 steps, checkpoint, process death — then a cold
  // resume (fresh engine, freshly loaded feeder) for 3 more. With 10
  // samples the feeder crosses an epoch boundary mid-way, so the resumed
  // serving position must replay a reshuffle, not just a cursor.
  const std::string ck = dir.File("ck.bin");
  {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
    ASSERT_OK_AND_ASSIGN(Dataset d2, MakeClassificationData(10, kInDim, 5));
    d2.EnableShuffle(42);
    ASSERT_OK(first.Train(d2, 3, Quiet()));
    ASSERT_OK(first.SaveCheckpoint(ck));
  }
  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset d3, MakeClassificationData(10, kInDim, 5));
  d3.EnableShuffle(42);
  TrainOptions opt = Quiet();
  opt.checkpoint_path = ck;
  opt.resume = true;
  ASSERT_OK(resumed.Train(d3, 3, opt));
  // Both engines must actually have trained to step 6 — otherwise the byte
  // comparison below could pass vacuously on two equally-early states.
  EXPECT_EQ(straight.step(), 6u);
  EXPECT_EQ(resumed.step(), 6u);

  // "Power cuts are ordinary": the resumed run and the uninterrupted run
  // must be the same run, bit for bit.
  EXPECT_EQ(std::memcmp(straight.arena(), resumed.arena(),
                        straight.header().persistent_size),
            0);
}

TEST(UpdateEngineCheckpoint, RejectsIncompatibleCheckpoint) {
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  EXPECT_ERROR_CONTAINS(engine.LoadCheckpoint(dir.File("missing.bin")),
                        "no checkpoint");

  // A checkpoint from any other plan must be refused — here one with a
  // different persistent layout (rank 2 instead of 4). The plan-hash
  // binding catches it before layout is even considered.
  UpdateConfig other_config = BaseConfig(kBatch);
  other_config.lora.rank = 2;
  const std::vector<uint8_t> other_plan = CompilePlan(other_config);
  ASSERT_FALSE(other_plan.empty());
  UpdateEngine other;
  ASSERT_OK(other.LoadFromMemory(other_plan.data(), other_plan.size()));
  const std::string path = dir.File("other.bin");
  ASSERT_OK(other.SaveCheckpoint(path));

  EXPECT_ERROR_CONTAINS(engine.LoadCheckpoint(path), "different plan");

  // Same persistent layout, different plan bytes (another LoRA seed): still
  // a foreign checkpoint, still refused.
  UpdateConfig same_layout = BaseConfig(kBatch);
  same_layout.lora.seed = 1234;
  const std::vector<uint8_t> twin_plan = CompilePlan(same_layout);
  ASSERT_FALSE(twin_plan.empty());
  UpdateEngine twin;
  ASSERT_OK(twin.LoadFromMemory(twin_plan.data(), twin_plan.size()));
  const std::string twin_path = dir.File("twin.bin");
  ASSERT_OK(twin.SaveCheckpoint(twin_path));
  EXPECT_ERROR_CONTAINS(engine.LoadCheckpoint(twin_path), "different plan");
}

TEST(UpdateEngineCheckpoint, RejectsCorruptedPayload) {
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  const std::string path = dir.File("ckpt.bin");
  engine.SetStep(41);
  ASSERT_OK(engine.SaveCheckpoint(path));
  ASSERT_OK(engine.LoadCheckpoint(path));
  EXPECT_EQ(engine.step(), 41u);

  // Flip the last payload byte on disk: the payload hash must catch it.
  {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    f.seekg(-1, std::ios::end);
    char c;
    f.get(c);
    f.seekp(-1, std::ios::end);
    f.put(static_cast<char>(c ^ 0x11));
  }
  EXPECT_ERROR_CONTAINS(engine.LoadCheckpoint(path), "corrupt");
}

TEST(UpdateEngineCommit, RequiresMergeFirst) {
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  EXPECT_ERROR_CONTAINS(
      engine.CommitToModel(dir.File("src.smf"), dir.File("out.smf")),
      "RunMerge() must precede");
}

TEST(UpdateEngineCommit, RejectsOutOfSyncModelFile) {
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK(engine.RunMerge());

  // The emit table's byte ranges cannot fit inside this 3-byte impostor.
  // (An in-memory model carries no content hash, so the range check is the
  // active defense here; the hash binding is covered below.)
  const std::string tiny = dir.File("tiny.smf");
  std::ofstream(tiny, std::ios::binary) << "smf";
  EXPECT_ERROR_CONTAINS(engine.CommitToModel(tiny, dir.File("out.smf")),
                        "out of sync");
}

TEST(UpdateEngineCommit, RejectsModelFileThePlanWasNotCompiledFrom) {
  ScopedTempDir dir;
  SmfModel model = MakeMlp(kInDim, 10, 3, 1);
  SmfModel other = MakeMlp(kInDim, 10, 3, 99);  // same shapes, other bytes
  const std::string right = dir.File("right.smf");
  const std::string wrong = dir.File("wrong.smf");
  ASSERT_OK(SaveSmf(right, model));
  ASSERT_OK(SaveSmf(wrong, other));

  // Compile from the loaded file so the plan is hash-bound to it.
  ASSERT_OK_AND_ASSIGN(SmfModel saved, LoadSmf(right));
  auto compiled = UpdateCompiler(BaseConfig(kBatch)).Compile(saved);
  ASSERT_OK(compiled);
  UpdateEngine engine;
  ASSERT_OK(
      engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size()));
  ASSERT_OK(engine.RunMerge());

  // Every offset stays in range for the impostor — only the hash binding
  // stands between the plan and silent corruption of the wrong model.
  EXPECT_ERROR_CONTAINS(engine.CommitToModel(wrong, dir.File("never.smf")),
                        "source_model_hash");
  EXPECT_OK(engine.CommitToModel(right, dir.File("ok.smf")));
}

TEST(UpdateEngineCommit, TheCommittedModelCarriesItsOwnReport) {
  // S4 #150: the committed model keeps the source's tokenizer section, so it
  // is an imported checkpoint to the next compile — the engine writes the
  // report that describes the bytes it committed, carrying the tokenizer
  // parity the plan recorded and no logits parity.
  ScopedTempDir dir;
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, 8, 16, 41);
  {
    // The SMTK head alone: magic, version 1, kind 1, pre-tokenizer 1, flags
    // 0, vocab 16, 0 merges, 0 special, -1 x 4, no template.
    auto u32 = [&](uint32_t x) {
      for (int i = 0; i < 4; ++i)
        model.tokenizer.push_back((x >> (8 * i)) & 0xFF);
    };
    for (uint32_t x : {0x4B544D53u, 1u, 1u, 1u, 0u, 16u, 0u, 0u, 0xFFFFFFFFu,
                       0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u})
      u32(x);
  }
  const std::string src = dir.File("src.smf");
  ASSERT_OK(SaveSmf(src, model));
  ASSERT_OK_AND_ASSIGN(SmfModel saved, LoadSmf(src));
  UpdateConfig config = BaseConfig(16);
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(saved),
                        "no exporter report was verified");
  config.export_report.present = true;
  config.export_report.report_hash = 0x1234;
  config.export_report.tokenizer_parity = true;
  config.export_report.tokenizer_parity_ids = 77;
  config.export_report.logits_parity = true;
  config.export_report.logits_parity_max_delta = 1e-4f;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(saved));
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(compiled.plan.data(), compiled.plan.size()));
  ASSERT_OK(engine.RunMerge());
  const std::string out = dir.File("out.smf");
  ASSERT_OK(engine.CommitToModel(src, out));
  ASSERT_OK_AND_ASSIGN(SmfModel committed, LoadSmf(out));
  ASSERT_TRUE(NeedsExportReport(committed));
  EXPECT_ERROR_CONTAINS(ReadExportReport(out, committed), "no exporter report");
  ASSERT_OK(engine.WriteCommittedModelReport(out));
  ASSERT_OK_AND_ASSIGN(ExportReport report, ReadExportReport(out, committed));
  EXPECT_TRUE(report.present);
  EXPECT_TRUE(report.tokenizer_parity);
  EXPECT_EQ(report.tokenizer_parity_ids, 77u);
  // the weights are no longer the checkpoint's
  EXPECT_FALSE(report.logits_parity);
  // ... and the next fine-tune compiles from it.
  config.export_report = report;
  EXPECT_OK(UpdateCompiler(config).Compile(committed));
  // A model with no section gets no report.
  SmfModel plain = MakeMlp(kInDim, 10, 3, 1);
  const std::string plain_src = dir.File("plain.smf");
  ASSERT_OK(SaveSmf(plain_src, plain));
  ASSERT_OK_AND_ASSIGN(SmfModel plain_saved, LoadSmf(plain_src));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate plain_compiled,
                       UpdateCompiler(BaseConfig(kBatch)).Compile(plain_saved));
  UpdateEngine plain_engine;
  ASSERT_OK(plain_engine.LoadFromMemory(plain_compiled.plan.data(),
                                        plain_compiled.plan.size()));
  ASSERT_OK(plain_engine.RunMerge());
  const std::string plain_out = dir.File("plain_out.smf");
  ASSERT_OK(plain_engine.CommitToModel(plain_src, plain_out));
  ASSERT_OK(plain_engine.WriteCommittedModelReport(plain_out));
  EXPECT_FALSE(std::ifstream(plain_out + ".export.json").good());
}

TEST(UpdateEngineCommit, VerifySourceModelFailsFastOnTheWrongFile) {
  ScopedTempDir dir;
  SmfModel model = MakeMlp(kInDim, 10, 3, 1);
  SmfModel other = MakeMlp(kInDim, 10, 3, 99);  // same shapes, other bytes
  const std::string right = dir.File("right.smf");
  const std::string wrong = dir.File("wrong.smf");
  ASSERT_OK(SaveSmf(right, model));
  ASSERT_OK(SaveSmf(wrong, other));

  ASSERT_OK_AND_ASSIGN(SmfModel saved, LoadSmf(right));
  auto compiled = UpdateCompiler(BaseConfig(kBatch)).Compile(saved);
  ASSERT_OK(compiled);
  UpdateEngine engine;
  ASSERT_OK(
      engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size()));

  // No train, no merge: the pre-flight check must work straight after load —
  // its whole purpose is refusing before any training cycles are spent.
  EXPECT_ERROR_CONTAINS(engine.VerifySourceModel(wrong), "source_model_hash");
  EXPECT_OK(engine.VerifySourceModel(right));
}

TEST(UpdateEngineCommit, EvaluateBetweenMergeAndCommitDoesNotCorruptDeltas) {
  // Train -> RunMerge -> Evaluate -> CommitToModel is the natural
  // "validate after merging" sequence. The merge's delta buffers must live
  // above the train/eval transients — if they shared offsets, the eval
  // forward pass here would overwrite every delta and commit would patch
  // activation bytes into the model as weight deltas.
  ScopedTempDir dir;
  SmfModel model = MakeMlp(kInDim, 10, 3, 1);
  const std::string src = dir.File("src.smf");
  ASSERT_OK(SaveSmf(src, model));
  ASSERT_OK_AND_ASSIGN(SmfModel saved, LoadSmf(src));
  auto compiled = UpdateCompiler(BaseConfig(kBatch)).Compile(saved);
  ASSERT_OK(compiled);

  auto commit = [&](bool eval_between,
                    const std::string& out) -> std::vector<uint8_t> {
    UpdateEngine engine;
    if (!engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size()))
      return {};
    // Fresh-but-identical corpus per run: training is deterministic, so
    // both engines reach the same adapters.
    auto data = MakeClassificationData(64, kInDim, 6);
    if (!data) return {};
    if (!engine.Train(*data, 20, Quiet())) return {};
    if (!engine.RunMerge()) return {};
    if (eval_between && !engine.Evaluate(*data)) return {};
    if (!engine.CommitToModel(src, out)) return {};
    std::ifstream f(out, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),
                                std::istreambuf_iterator<char>());
  };

  const std::vector<uint8_t> plain = commit(false, dir.File("plain.smf"));
  const std::vector<uint8_t> evald = commit(true, dir.File("evald.smf"));
  ASSERT_FALSE(plain.empty());
  ASSERT_FALSE(evald.empty());
  EXPECT_TRUE(plain == evald);
}

TEST(UpdateEngineCommit, TrainingAfterMergeStalesTheDeltas) {
  // A step executed after RunMerge changes the adapters; the materialized
  // deltas no longer describe them, so commit must demand a re-merge.
  ScopedTempDir dir;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 6));
  ASSERT_OK(engine.RunMerge());
  ASSERT_OK(engine.Train(data, 5, Quiet()));
  EXPECT_ERROR_CONTAINS(
      engine.CommitToModel(dir.File("src.smf"), dir.File("out.smf")),
      "RunMerge() must precede");
}

TEST(UpdateEngineValidate, EvaluateRunsWithoutMutatingState) {
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 6));
  ASSERT_OK_AND_ASSIGN(float before, engine.Evaluate(data));
  EXPECT_GT(before, 0.0f);
  // Deterministic and side-effect free: the persistent state is untouched,
  // so a repeat evaluation returns the identical loss.
  ASSERT_OK_AND_ASSIGN(float again, engine.Evaluate(data));
  EXPECT_EQ(before, again);
  EXPECT_EQ(engine.step(), 0u);  // no training step consumed
}

TEST(UpdateEngineValidate, ValidationDrivesTheRegressionGate) {
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.lr = 5e-3f;
  const std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(320, kInDim, 7));
  ASSERT_OK_AND_ASSIGN(Dataset val, data.SplitValidation(0.2));
  data.EnableShuffle(3);

  TrainOptions options = Quiet();
  options.validation = &val;
  ASSERT_OK_AND_ASSIGN(auto report, engine.Train(data, 300, options));
  EXPECT_TRUE(report.has_validation);
  EXPECT_LT(report.val_final_loss, report.val_initial_loss);
  EXPECT_TRUE(report.improved());
}

TEST(UpdateEngineValidate, EvaluateMetricsReportsExactAccuracy) {
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  // Ten identical rows at batch 4: three eval batches, the last padded with
  // two wrapped duplicates. The labels are NOT uniform — rows 0-1 carry the
  // class every row argmaxes to (hits), rows 2-9 another (misses) — so the
  // exact accuracy is 2 / 10, and a duplicate leaking into the count moves
  // it to 4 / 12 or 2 / 12 whichever rows wrap (CR3 #144 F28: with uniform
  // labels hits and rows stayed in proportion, so the old identity held with
  // or without the leak).
  constexpr uint64_t kN = 10, kClasses = 3;
  const std::vector<float> one_input = {0.3f, -0.1f, 0.7f, 0.2f, -0.5f, 0.4f};
  std::vector<float> inputs;
  for (uint64_t i = 0; i < kN; ++i)
    inputs.insert(inputs.end(), one_input.begin(), one_input.end());
  auto accuracy_with = [&](const std::vector<int32_t>& labels)
      -> std::expected<float, std::string> {
    std::vector<uint8_t> label_bytes(kN * sizeof(int32_t));
    std::memcpy(label_bytes.data(), labels.data(), label_bytes.size());
    auto data = Dataset::FromMemory(inputs, std::move(label_bytes), kN, kInDim,
                                    /*label_kind=*/1, /*label_dim=*/0);
    if (!data) return std::unexpected(data.error());
    auto m = engine.EvaluateMetrics(*data);
    if (!m) return std::unexpected(m.error());
    if (!m->has_accuracy) return std::unexpected("no accuracy");
    return m->accuracy;
  };
  // The class every row argmaxes to: the labelling with accuracy 1.
  int64_t ku = -1;
  for (uint64_t k = 0; k < kClasses && ku < 0; ++k) {
    ASSERT_OK_AND_ASSIGN(float acc, accuracy_with(std::vector<int32_t>(
                                        kN, static_cast<int32_t>(k))));
    EXPECT_TRUE(acc == 0.0f || acc == 1.0f);
    if (acc == 1.0f) ku = static_cast<int64_t>(k);
  }
  ASSERT_TRUE(ku >= 0);
  std::vector<int32_t> labels(kN, static_cast<int32_t>((ku + 1) % kClasses));
  labels[0] = labels[1] = static_cast<int32_t>(ku);
  ASSERT_OK_AND_ASSIGN(float acc, accuracy_with(labels));
  EXPECT_EQ(acc, 2.0f / 10.0f);
}

TEST(UpdateEngineValidate, TrainReportCarriesValidationAccuracy) {
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.lr = 5e-3f;
  const std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(320, kInDim, 7));
  ASSERT_OK_AND_ASSIGN(Dataset val, data.SplitValidation(0.2));
  data.EnableShuffle(3);

  TrainOptions options = Quiet();
  options.validation = &val;
  ASSERT_OK_AND_ASSIGN(auto report, engine.Train(data, 100, options));
  EXPECT_TRUE(report.has_val_accuracy);
  EXPECT_GE(report.val_initial_accuracy, 0.0f);
  EXPECT_LE(report.val_initial_accuracy, 1.0f);
  EXPECT_GE(report.val_final_accuracy, 0.0f);
  EXPECT_LE(report.val_final_accuracy, 1.0f);
}

TEST(UpdateEngineTrain, ShouldStopInterruptsAndLossCurveRecords) {
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 8));

  TrainOptions options = Quiet();
  options.record_loss_curve = true;
  uint64_t polled = 0;
  options.should_stop = [&polled]() { return ++polled > 25; };
  ASSERT_OK_AND_ASSIGN(auto report, engine.Train(data, 400, options));
  EXPECT_TRUE(report.stopped_early);
  EXPECT_EQ(report.steps, 25u);
  EXPECT_EQ(report.loss_curve.size(), 25u);
  // The end loss is the run's own last window (20 of the 400 requested
  // steps' fifth), over the 25 it ran: never the start loss copied over
  // because the requested run's last window was not reached.
  double last = 0.0;
  for (size_t i = 5; i < 25; ++i) last += report.loss_curve[i];
  EXPECT_EQ(report.final_avg_loss, static_cast<float>(last / 20.0));
  EXPECT_TRUE(report.final_avg_loss != report.initial_avg_loss);
}

// #202 item 3: the energy rows. A GPU run reads the GPU domain over the
// tokens trained (steps x rows per optimizer step); a cpu run never gets a
// number — the CPU counter reaches an unprivileged reader in bursts, and the
// GPU's moves with the display, not the update (seeml-bench's rule). No
// domain, no number: energy_meter says why.
TEST(RuntimeScreenEnergy, OnlyAGpuRunGetsANumberOverTheTokensTrained) {
  auto text = [](const seeml::update::Screen& s, const char* key) {
    const auto* v = s.Get(key);
    return v && std::holds_alternative<std::string>(*v)
               ? std::get<std::string>(*v)
               : std::string("<unset>");
  };
  auto real = [](const seeml::update::Screen& s, const char* key) {
    const auto* v = s.Get(key);
    return v && std::holds_alternative<double>(*v) ? std::get<double>(*v)
                                                   : -1.0;
  };
  seeml::update_rt::EnergyReading both;
  both.available = true;
  both.joules = {{"CPU Energy", 1.5}, {"GPU Energy", 9.0}};

  seeml::update::Screen g(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillEnergyRows(g, /*gpu_backend=*/true, 12, both);
  EXPECT_EQ(text(g, "energy_meter"), "IOReport GPU Energy");
  EXPECT_EQ(real(g, "energy_joules"), 9.0);
  EXPECT_EQ(real(g, "energy_per_token"), 9.0 / 12.0);

  // A cpu run: no number, even with the CPU counter showing joules.
  seeml::update::Screen c(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillEnergyRows(c, /*gpu_backend=*/false, 12, both);
  EXPECT_TRUE(text(c, "energy_meter").starts_with("unavailable: a cpu run"));
  EXPECT_EQ(c.Get("energy_joules"), nullptr);
  EXPECT_EQ(c.Get("energy_per_token"), nullptr);

  seeml::update_rt::EnergyReading cpu_only;
  cpu_only.available = true;
  cpu_only.joules = {{"CPU Energy", 1.5}};
  seeml::update::Screen q(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillEnergyRows(q, /*gpu_backend=*/true, 12, cpu_only);
  EXPECT_EQ(text(q, "energy_meter"),
            "unavailable: the GPU Energy counter did not move for this reader");
  EXPECT_EQ(q.Get("energy_joules"), nullptr);
  EXPECT_EQ(q.Get("energy_per_token"), nullptr);

  // No meter to read: the meter's own reason on either backend — a host
  // without one is not told macOS's CPU-counter rule.
  seeml::update_rt::EnergyReading none;
  none.reason = "libIOReport not found";
  for (const bool gpu_backend : {true, false}) {
    seeml::update::Screen n(seeml::update::kRuntimeScreen);
    seeml::update_rt::FillEnergyRows(n, gpu_backend, 12, none);
    EXPECT_EQ(text(n, "energy_meter"), "unavailable: libIOReport not found");
    EXPECT_EQ(n.Get("energy_joules"), nullptr);
    EXPECT_EQ(n.Get("energy_per_token"), nullptr);
  }
  // A meter that read the interval and saw nothing move: a cpu run is told
  // the rule all the same (its number was never the counters' to give), a
  // GPU run the meter's reason.
  seeml::update_rt::EnergyReading silent;
  silent.metered = true;
  silent.reason = "no Energy Model counter moved for this process";
  seeml::update::Screen sc(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillEnergyRows(sc, /*gpu_backend=*/false, 12, silent);
  EXPECT_TRUE(text(sc, "energy_meter").starts_with("unavailable: a cpu run"));
  seeml::update::Screen sg(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillEnergyRows(sg, /*gpu_backend=*/true, 12, silent);
  EXPECT_EQ(text(sg, "energy_meter"),
            "unavailable: no Energy Model counter moved for this process");
  // A reading that carries no reason still says something.
  seeml::update::Screen e(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillEnergyRows(e, /*gpu_backend=*/false, 12,
                                   seeml::update_rt::EnergyReading{});
  EXPECT_EQ(text(e, "energy_meter"), "unavailable: the meter gave no reading");

  // A GPU run that trained no token: the joules, and no quotient.
  seeml::update::Screen z(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillEnergyRows(z, /*gpu_backend=*/true, 0, both);
  EXPECT_EQ(real(z, "energy_joules"), 9.0);
  EXPECT_EQ(z.Get("energy_per_token"), nullptr);
}

// A reading says whether there was a meter to read: never before a Start(),
// and after one wherever the meter opened and took its first sample — the
// line between "no meter here" and "a meter whose counters stood still".
TEST(RuntimeScreenEnergy, AReadingIsMeteredWhereAMeterReadTheInterval) {
  seeml::update_rt::EnergyMeter meter;
  const seeml::update_rt::EnergyReading unstarted = meter.Stop();
  EXPECT_FALSE(unstarted.metered);
  EXPECT_FALSE(unstarted.available);
  EXPECT_FALSE(unstarted.reason.empty());

  meter.Start();
  const seeml::update_rt::EnergyReading read = meter.Stop();
  EXPECT_TRUE(read.available || !read.reason.empty());
  if (!meter.available()) EXPECT_FALSE(read.metered);  // off Apple, no library
  // An open meter whose Start() sampled has metered the interval (IOReport
  // declining that first sample reads as never started).
  EXPECT_TRUE(read.metered || !meter.available() ||
              read.reason == "meter not started");
}

// The tokens trained: optimizer steps x the rows of one — the compiled batch
// x the accumulation, where 0 and 1 both mean none.
TEST(RuntimeScreenEnergy, TheTokensAreStepsTimesTheRowsOfAnOptimizerStep) {
  PlanHeader header;
  header.batch = 4;
  EXPECT_EQ(seeml::update_rt::TokensTrained(header, 5), 20u);
  header.grad_accum_steps = 1;
  EXPECT_EQ(seeml::update_rt::TokensTrained(header, 5), 20u);
  header.grad_accum_steps = 3;
  EXPECT_EQ(seeml::update_rt::TokensTrained(header, 5), 60u);
  EXPECT_EQ(seeml::update_rt::TokensTrained(header, 0), 0u);
}

// FillRuntimeScreen passes the run's own facts: the cpu backend, and no
// energy rows at all without a reading (the compile's own screen).
TEST(RuntimeScreenEnergy, TheScreenPassesTheRunsBackendAndTokens) {
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(32, kInDim, 8));
  ASSERT_OK_AND_ASSIGN(auto report, engine.Train(data, 3, Quiet()));
  ASSERT_EQ(std::string(engine.backend_name()), "cpu");
  // The divisor the screen hands the energy rows, from this run's own plan
  // and report (a cpu run shows no quotient to read it from).
  EXPECT_EQ(seeml::update_rt::TokensTrained(engine.header(), report.steps),
            static_cast<uint64_t>(3 * kBatch));
  seeml::update_rt::EnergyReading both;
  both.available = true;
  both.joules = {{"CPU Energy", 1.5}, {"GPU Energy", 9.0}};
  seeml::update::Screen s(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillRuntimeScreen(s, engine, report, 0.0, "accepted",
                                      std::nullopt, &both);
  EXPECT_EQ(s.Get("energy_joules"), nullptr);
  EXPECT_EQ(s.Get("energy_per_token"), nullptr);
  const auto* meter = s.Get("energy_meter");
  ASSERT_TRUE(meter != nullptr);
  EXPECT_TRUE(
      std::get<std::string>(*meter).starts_with("unavailable: a cpu run"));
  seeml::update::Screen c(seeml::update::kRuntimeScreen);
  seeml::update_rt::FillRuntimeScreen(c, engine, report, 0.0, "accepted",
                                      std::nullopt);
  EXPECT_EQ(c.Get("energy_meter"), nullptr);

  // Where a Metal device exists, the same run's screen on the GPU backend
  // (re-bound, nothing run on it): the GPU domain over this run's tokens.
  if (engine.SelectBackend(seeml::update_rt::BackendKind::kMetal)) {
    seeml::update::Screen m(seeml::update::kRuntimeScreen);
    seeml::update_rt::FillRuntimeScreen(m, engine, report, 0.0, "accepted",
                                        std::nullopt, &both);
    const auto* joules = m.Get("energy_joules");
    const auto* per_token = m.Get("energy_per_token");
    ASSERT_TRUE(joules != nullptr && per_token != nullptr);
    EXPECT_EQ(std::get<double>(*joules), 9.0);
    EXPECT_EQ(std::get<double>(*per_token), 9.0 / (3.0 * kBatch));
  }
}

TEST(UpdateEngineAccumulation, StepsCountOptimizerStepsAndConsumeGBatches) {
  // A G = 3 plan: Train(5) is five optimizer steps over fifteen
  // micro-batches; the loss curve has five entries (each the mean of three
  // micro-batch losses); the persistent moments moved; and a resume after
  // three optimizer steps replays the feeder past 3 x 3 x batch rows so
  // the resumed run is bit-identical to the uninterrupted one.
  UpdateConfig config = BaseConfig(kBatch);
  config.grad_accum_steps = 3;
  const std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());

  auto data_at = [&](uint64_t seed) -> Dataset {
    auto d = MakeClassificationData(26, kInDim, seed);
    if (!d) std::abort();  // the fixture is seeded and cannot fail
    d->EnableShuffle(5);
    return std::move(*d);
  };
  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  EXPECT_EQ(straight.grad_accum_steps(), 3u);
  Dataset d1 = data_at(8);
  TrainOptions opts = Quiet();
  opts.record_loss_curve = true;
  ASSERT_OK_AND_ASSIGN(auto report, straight.Train(d1, 6, opts));
  EXPECT_EQ(report.steps, 6u);
  EXPECT_EQ(straight.step(), 6u);
  EXPECT_EQ(report.loss_curve.size(), 6u);
  const std::vector<uint8_t> straight_bytes(
      straight.arena(), straight.arena() + straight.header().persistent_size);

  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("accum.ckpt");
  UpdateEngine first;
  ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = data_at(8);
  ASSERT_OK(first.Train(d2, 3, Quiet()));
  ASSERT_OK(first.SaveCheckpoint(ckpt));
  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  Dataset d3 = data_at(8);
  TrainOptions ropt = Quiet();
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;
  ASSERT_OK(resumed.Train(d3, 3, ropt));
  EXPECT_EQ(resumed.step(), 6u);
  const std::vector<uint8_t> resumed_bytes(
      resumed.arena(), resumed.arena() + resumed.header().persistent_size);
  EXPECT_TRUE(straight_bytes == resumed_bytes);
}

TEST(UpdateEngineAccumulation, SgdWithClipTrainsAndImproves) {
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.kind = OptimizerKind::kSgd;
  config.optimizer.clip_norm = 0.5f;
  config.optimizer.lr = 5e-2f;
  config.grad_accum_steps = 2;
  const std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  auto data = MakeClassificationData(40, kInDim, 6);
  ASSERT_OK(data);
  data->EnableShuffle(2);
  TrainOptions options = Quiet();
  options.record_loss_curve = true;
  ASSERT_OK_AND_ASSIGN(auto report, engine.Train(*data, 30, options));
  EXPECT_EQ(report.steps, 30u);
  EXPECT_EQ(report.loss_curve.size(), 30u);
  EXPECT_LT(report.final_avg_loss, report.initial_avg_loss);
}

TEST(UpdateEngineAccumulation, IsBitwiseInvariantAcrossThreadCounts) {
  UpdateConfig config = BaseConfig(kBatch);
  config.grad_accum_steps = 2;
  const std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());
  auto run = [&](size_t threads, std::vector<float>* curve,
                 std::vector<uint8_t>* persistent) {
    seeml::update::SetParallelThreadCount(threads);
    UpdateEngine engine;
    EXPECT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
    auto data = MakeClassificationData(30, kInDim, 5);
    EXPECT_OK(data);
    data->EnableShuffle(3);
    TrainOptions options = Quiet();
    options.record_loss_curve = true;
    auto report = engine.Train(*data, 10, options);
    EXPECT_OK(report);
    if (!report) return;
    *curve = report->loss_curve;
    persistent->assign(engine.arena(),
                       engine.arena() + engine.header().persistent_size);
  };
  std::vector<float> c1, c4;
  std::vector<uint8_t> p1, p4;
  run(1, &c1, &p1);
  run(4, &c4, &p4);
  seeml::update::SetParallelThreadCount(0);
  ASSERT_EQ(c1.size(), 10u);
  EXPECT_TRUE(c1 == c4);
  EXPECT_TRUE(p1 == p4);
}

TEST(UpdateEngineGate, ImprovedByAndAccuracyHeld) {
  seeml::update_rt::TrainReport r;
  r.has_validation = true;
  r.val_initial_loss = 2.0f;
  r.val_final_loss = 1.9f;  // a 5% fall
  EXPECT_TRUE(r.improved());
  EXPECT_TRUE(r.ImprovedBy(0.0f));   // zero margin == improved()
  EXPECT_TRUE(r.ImprovedBy(0.05f));  // exactly at the margin
  EXPECT_FALSE(r.ImprovedBy(0.06f));
  r.val_final_loss = 1.9999999f;  // a calibration-only drift
  EXPECT_TRUE(r.ImprovedBy(0.0f));
  EXPECT_FALSE(r.ImprovedBy(0.01f));
  r.val_final_loss = 2.0f;  // no strict fall: fails at every margin
  EXPECT_FALSE(r.ImprovedBy(0.0f));
  EXPECT_FALSE(r.ImprovedBy(0.5f));
  // Without a split the training windows carry the gate.
  seeml::update_rt::TrainReport t;
  t.initial_avg_loss = 1.0f;
  t.final_avg_loss = 0.5f;
  EXPECT_TRUE(t.ImprovedBy(0.5f));
  EXPECT_FALSE(t.ImprovedBy(0.51f));
  // Accuracy: vacuous without a measurement, strict "did not drop" with one.
  EXPECT_TRUE(r.AccuracyHeld());
  r.has_val_accuracy = true;
  r.val_initial_accuracy = 0.40f;
  r.val_final_accuracy = 0.40f;
  EXPECT_TRUE(r.AccuracyHeld());
  r.val_final_accuracy = 0.39f;
  EXPECT_FALSE(r.AccuracyHeld());
}

TEST(UpdateEngineBackend, KindsParseAndNameRoundTrip) {
  using seeml::update_rt::BackendKind;
  using seeml::update_rt::BackendKindName;
  using seeml::update_rt::ParseBackendKind;
  for (BackendKind k :
       {BackendKind::kCpu, BackendKind::kMetal, BackendKind::kAuto}) {
    auto parsed = ParseBackendKind(BackendKindName(k));
    ASSERT_TRUE(parsed.has_value());
    EXPECT_EQ(static_cast<int>(*parsed), static_cast<int>(k));
  }
  EXPECT_FALSE(ParseBackendKind("gpu").has_value());
  EXPECT_FALSE(ParseBackendKind("CPU").has_value());
  EXPECT_FALSE(ParseBackendKind("").has_value());
}

TEST(UpdateEngineBackend, ExplicitCpuSelectionIsTheDefaultBitForBit) {
  // The seam is zero-cost on the reference path: an engine that never
  // called SelectBackend and one that selected cpu explicitly (before and
  // after the load) train to identical bits.
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  auto run = [&](int mode, std::vector<float>* curve,
                 std::vector<uint8_t>* persistent) {
    UpdateEngine engine;
    if (mode == 1)
      EXPECT_OK(engine.SelectBackend(seeml::update_rt::BackendKind::kCpu));
    EXPECT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
    if (mode == 2)
      EXPECT_OK(engine.SelectBackend(seeml::update_rt::BackendKind::kCpu));
    EXPECT_EQ(std::string(engine.backend_name()), "cpu");
    EXPECT_TRUE(engine.backend_note().empty());
    auto data = MakeClassificationData(30, kInDim, 5);
    EXPECT_OK(data);
    data->EnableShuffle(3);
    TrainOptions options = Quiet();
    options.record_loss_curve = true;
    auto report = engine.Train(*data, 12, options);
    EXPECT_OK(report);
    if (!report) return;
    *curve = report->loss_curve;
    persistent->assign(engine.arena(),
                       engine.arena() + engine.header().persistent_size);
  };
  std::vector<float> c0, c1, c2;
  std::vector<uint8_t> p0, p1, p2;
  run(0, &c0, &p0);
  run(1, &c1, &p1);
  run(2, &c2, &p2);
  ASSERT_EQ(c0.size(), 12u);
  EXPECT_TRUE(c0 == c1);
  EXPECT_TRUE(c0 == c2);
  EXPECT_TRUE(p0 == p1);
  EXPECT_TRUE(p0 == p2);
}

TEST(UpdateEngineBackend, AutoNeverFailsAndMetalFailsLoudlyWhenAbsent) {
  using seeml::update_rt::BackendKind;
  UpdateEngine engine;
  EXPECT_OK(engine.SelectBackend(BackendKind::kAuto));
  const bool on_metal = std::string(engine.backend_name()) == "metal";
  // auto resolves to a concrete backend and explains a fallback.
  EXPECT_TRUE(on_metal || !engine.backend_note().empty());
  UpdateEngine strict;
  auto r = strict.SelectBackend(BackendKind::kMetal);
  if (on_metal) {
    EXPECT_OK(r);
  } else {
    EXPECT_ERROR(r);
    EXPECT_EQ(std::string(strict.backend_name()), "cpu");  // unchanged
  }
}

TEST(UpdateEngineTrain, TrainingIsBitwiseInvariantAcrossThreadCounts) {
  // The whole update — batch pipeline, parallel kernels, ordered loss
  // reductions — must compute identical BITS at any pool width: with one
  // thread the feeder and every kernel run inline, with four the feeder
  // overlaps compute and the kernels fan out, and nothing may change.
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());

  auto run = [&](size_t threads, std::vector<float>* curve,
                 std::vector<uint8_t>* persistent) {
    seeml::update::SetParallelThreadCount(threads);
    UpdateEngine engine;
    EXPECT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
    auto data = MakeClassificationData(30, kInDim, 5);
    EXPECT_OK(data);
    data->EnableShuffle(3);  // batches cross epoch boundaries mid-run
    TrainOptions options = Quiet();
    options.record_loss_curve = true;
    auto report = engine.Train(*data, 25, options);
    EXPECT_OK(report);
    if (!report) return;
    *curve = report->loss_curve;
    persistent->assign(engine.arena(),
                       engine.arena() + engine.header().persistent_size);
  };

  std::vector<float> curve_serial, curve_wide;
  std::vector<uint8_t> persist_serial, persist_wide;
  run(1, &curve_serial, &persist_serial);
  run(4, &curve_wide, &persist_wide);
  seeml::update::SetParallelThreadCount(0);

  ASSERT_EQ(curve_serial.size(), 25u);
  ASSERT_EQ(curve_wide.size(), 25u);
  EXPECT_EQ(std::memcmp(curve_serial.data(), curve_wide.data(),
                        curve_serial.size() * sizeof(float)),
            0);
  ASSERT_FALSE(persist_serial.empty());
  EXPECT_TRUE(persist_serial == persist_wide);
}

TEST(UpdateEngineMerge, RejectsNonFiniteMergeDeltas) {
  // The training loop's loss guard reads the loss written BEFORE each
  // step's backward + optimizer, so a gradient that overflows on the final
  // executed step can poison the adapters unseen; RunMerge is the last
  // line between a NaN delta and the committed model file.
  UpdateConfig config = BaseConfig(kBatch);
  SmfModel model = MakeMlp(kInDim, 10, 3, 1);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(model));
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(compiled.plan.data(), compiled.plan.size()));

  // Sanity: clean adapters merge fine.
  ASSERT_OK(engine.RunMerge());

  // Poison one element of the first adapter's A. B is zeros at step 0, and
  // NaN * 0 is NaN, so the materialized delta carries the poison.
  ASSERT_FALSE(compiled.adapters.empty());
  seeml::testing::WriteArenaF32(engine, compiled.adapters[0].a_ref, 0,
                                std::numeric_limits<float>::quiet_NaN());
  EXPECT_ERROR_CONTAINS(engine.RunMerge(), "non-finite");
}

TEST(UpdateEngineLr, CosineWithWarmupBoundaryBehavior) {
  // EffectiveLr scales every optimizer step and previously had no test at
  // all: pin the warmup ramp, the warmup boundary, the cosine floor at the
  // horizon, and the clamp past it.
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.lr = 0.1f;
  config.optimizer.lr_schedule = LrSchedule::kCosineWithWarmup;
  config.optimizer.warmup_steps = 10;
  config.optimizer.min_lr_factor = 0.1f;
  config.default_steps = 100;
  const std::vector<uint8_t> plan = CompilePlan(config);
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));

  engine.SetStep(1);  // linear warmup: base * step / warmup
  EXPECT_NEAR(engine.EffectiveLr(), 0.1f * 1.0f / 10.0f, 1e-7);
  engine.SetStep(10);  // warmup boundary: exactly base
  EXPECT_NEAR(engine.EffectiveLr(), 0.1f, 1e-7);
  engine.SetStep(30);  // cosine decays monotonically between base and floor
  const float mid_early = engine.EffectiveLr();
  engine.SetStep(80);
  const float mid_late = engine.EffectiveLr();
  EXPECT_TRUE(mid_early > mid_late);
  EXPECT_TRUE(mid_early < 0.1f);
  EXPECT_TRUE(mid_late > 0.1f * 0.1f);
  engine.SetStep(100);  // horizon: the floor
  EXPECT_NEAR(engine.EffectiveLr(), 0.1f * 0.1f, 1e-6);
  engine.SetStep(1000);  // past the horizon: clamped at the floor
  EXPECT_NEAR(engine.EffectiveLr(), 0.1f * 0.1f, 1e-6);
}

// --- The run's horizon (E8, #91) ----------------------------------------------

/// A cosine plan with a 1000-step compiled budget and the default floor.
std::vector<uint8_t> CosinePlan(uint64_t warmup = 0) {
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.lr = 0.1f;
  config.optimizer.lr_schedule = LrSchedule::kCosineWithWarmup;
  config.optimizer.warmup_steps = warmup;
  config.default_steps = 1000;
  return CompilePlan(config);
}

TEST(UpdateEngineEval, AWrappedFinalBatchReportsTheRealSamplesMean) {
  // G13 (#97): a validation set smaller than a batch wraps; the reported
  // loss is the mean over its REAL samples, not over a batch dominated by
  // duplicates. Each sample alone (a one-sample set wraps to a batch of
  // copies of itself, so its batch mean IS its loss) is the oracle.
  // Cross-entropy and MSE — the row-separable losses — are exact.
  for (const LossKind loss : {LossKind::kSoftmaxXEnt, LossKind::kMse}) {
    UpdateConfig config = BaseConfig(32);
    config.loss = loss;
    SmfModel model = MakeMlp(kInDim, 10, 3, 5);
    auto compiled = UpdateCompiler(config).Compile(model);
    ASSERT_TRUE(compiled.has_value());
    UpdateEngine engine;
    ASSERT_OK(
        engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size()));
    std::mt19937_64 rng(77);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const uint64_t n = 5;
    std::vector<float> x(n * kInDim);
    for (auto& v : x) v = dist(rng);
    std::vector<uint8_t> labels;
    if (loss == LossKind::kSoftmaxXEnt) {
      labels.resize(n * sizeof(int32_t));
      auto* lab = reinterpret_cast<int32_t*>(labels.data());
      for (uint64_t i = 0; i < n; ++i) lab[i] = static_cast<int32_t>(i % 3);
    } else {
      std::vector<float> t(n * 3);
      for (auto& v : t) v = dist(rng);
      labels.assign(reinterpret_cast<const uint8_t*>(t.data()),
                    reinterpret_cast<const uint8_t*>(t.data() + t.size()));
    }
    const uint32_t kind = loss == LossKind::kSoftmaxXEnt ? 1 : 2;
    const uint64_t label_dim = loss == LossKind::kSoftmaxXEnt ? 0 : 3;
    const uint64_t label_row = labels.size() / n;
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
      std::vector<float> xi(x.begin() + i * kInDim,
                            x.begin() + (i + 1) * kInDim);
      std::vector<uint8_t> li(labels.begin() + i * label_row,
                              labels.begin() + (i + 1) * label_row);
      ASSERT_OK_AND_ASSIGN(Dataset one,
                           Dataset::FromMemory(std::move(xi), std::move(li), 1,
                                               kInDim, kind, label_dim));
      ASSERT_OK_AND_ASSIGN(float alone, engine.Evaluate(one));
      sum += alone;
    }
    ASSERT_OK_AND_ASSIGN(
        Dataset five,
        Dataset::FromMemory(std::vector<float>(x), std::vector<uint8_t>(labels),
                            n, kInDim, kind, label_dim));
    ASSERT_OK_AND_ASSIGN(float got, engine.Evaluate(five));
    EXPECT_NEAR(got, sum / n, 2e-6 * (1.0 + std::fabs(sum / n)));
  }
}

TEST(UpdateEngineEval, ARealRowBelowTheProbabilityFloorKeepsItsOwnLoss) {
  // Review 2026-11-25: the gate's validation loss over a set that is not
  // whole batches (and over every masked plan) is RealRowLoss, the engine's
  // per-row tail — which read -log(max(p, 1e-12)) as the kernels did, so a
  // confidently wrong row scored 27.63. The tail now reads the row's
  // logits, as the kernel does. Inputs scaled until labels' probabilities
  // underflow; each sample alone (a batch of copies of itself: the kernel's
  // mean) is the oracle for the five together (the tail). On the CPU, and
  // on Metal where there is a device: the tail reads the logits out of the
  // arena after a GPU program.
  using seeml::update_rt::BackendKind;
  for (const BackendKind backend : {BackendKind::kCpu, BackendKind::kMetal}) {
    UpdateConfig config = BaseConfig(32);
    SmfModel model = MakeMlp(kInDim, 10, 3, 5);
    auto compiled = UpdateCompiler(config).Compile(model);
    ASSERT_TRUE(compiled.has_value());
    UpdateEngine engine;
    ASSERT_OK(
        engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size()));
    if (backend == BackendKind::kMetal && !engine.SelectBackend(backend))
      continue;  // no Metal device: the CPU pass above is the test
    std::mt19937_64 rng(77);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const uint64_t n = 5;
    std::vector<float> x(n * kInDim);
    for (auto& v : x) v = 400.0f * dist(rng);
    std::vector<uint8_t> labels(n * sizeof(int32_t));
    auto* lab = reinterpret_cast<int32_t*>(labels.data());
    for (uint64_t i = 0; i < n; ++i) lab[i] = static_cast<int32_t>(i % 3);
    double sum = 0.0, worst = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
      std::vector<float> xi(x.begin() + i * kInDim,
                            x.begin() + (i + 1) * kInDim);
      std::vector<uint8_t> li(labels.begin() + i * sizeof(int32_t),
                              labels.begin() + (i + 1) * sizeof(int32_t));
      ASSERT_OK_AND_ASSIGN(
          Dataset one,
          Dataset::FromMemory(std::move(xi), std::move(li), 1, kInDim, 1, 0));
      ASSERT_OK_AND_ASSIGN(float alone, engine.Evaluate(one));
      sum += alone;
      worst = std::max(worst, static_cast<double>(alone));
    }
    // The regime is the one under test: a row past the old ceiling.
    EXPECT_GT(worst, 40.0);
    ASSERT_OK_AND_ASSIGN(
        Dataset five,
        Dataset::FromMemory(std::vector<float>(x), std::vector<uint8_t>(labels),
                            n, kInDim, 1, 0));
    ASSERT_OK_AND_ASSIGN(float got, engine.Evaluate(five));
    EXPECT_NEAR(got, sum / n, 1e-5 * (1.0 + std::fabs(sum / n)));
  }
}

// --- Context distillation (plan v28): a soft corpus through the engine -------

constexpr int64_t kCtxSeq = 4;

/// Token records of kCtxSeq + 1 ids below `vocab` and, per position, a
/// teacher's top-k, probabilities and rest mass (MakeSoftTeacher's) at
/// temperature `T`: the raw arrays an SDS v4 corpus holds, so any selection
/// of records — repeats included — is a Dataset of its own.
struct SoftRecords {
  int64_t vocab = 0;
  uint32_t k = 0;
  float T = 0.0f;
  std::vector<int32_t> tokens;  // records x (kCtxSeq + 1)
  std::vector<int32_t> ids;     // records x kCtxSeq x k
  std::vector<float> probs;     // records x kCtxSeq x k
  std::vector<float> rest;      // records x kCtxSeq
  std::expected<Dataset, std::string> Pick(
      const std::vector<uint64_t>& which) const {
    const size_t row = kCtxSeq + 1, pos = kCtxSeq;
    std::vector<int32_t> t;
    seeml::update_rt::SoftLabels soft;
    soft.k = k;
    soft.temperature_bits = std::bit_cast<uint32_t>(T);
    for (const uint64_t r : which) {
      t.insert(t.end(), tokens.begin() + r * row,
               tokens.begin() + (r + 1) * row);
      soft.ids.insert(soft.ids.end(), ids.begin() + r * pos * k,
                      ids.begin() + (r + 1) * pos * k);
      soft.probs.insert(soft.probs.end(), probs.begin() + r * pos * k,
                        probs.begin() + (r + 1) * pos * k);
      soft.rest.insert(soft.rest.end(), rest.begin() + r * pos,
                       rest.begin() + (r + 1) * pos);
    }
    return Dataset::FromTokens(std::move(t), which.size(), kCtxSeq, {}, 0,
                               std::move(soft));
  }
  std::vector<uint64_t> All() const {
    std::vector<uint64_t> all(tokens.size() / (kCtxSeq + 1));
    for (uint64_t i = 0; i < all.size(); ++i) all[i] = i;
    return all;
  }
};
SoftRecords MakeSoftRecords(uint64_t records, int64_t vocab, uint32_t k,
                            float T, uint64_t seed) {
  SoftRecords s{vocab, k, T, {}, {}, {}, {}};
  std::mt19937_64 rng(seed);
  s.tokens.resize(records * (kCtxSeq + 1));
  for (int32_t& t : s.tokens)
    t = static_cast<int32_t>(rng() % static_cast<uint64_t>(vocab));
  const seeml::testing::SoftTeacherBlock b = seeml::testing::MakeSoftTeacher(
      records * kCtxSeq, static_cast<uint64_t>(vocab), k, seed + 1);
  s.ids = b.ids;
  s.probs = b.probs;
  s.rest = b.rest;
  return s;
}

std::vector<uint8_t> CompileCtxKl(const SmfModel& model, int64_t batch,
                                  uint32_t k, float T) {
  UpdateConfig c = BaseConfig(batch);
  c.loss = LossKind::kCtxKl;
  c.soft_k = k;  // the compile seam: no corpus
  c.temperature = T;
  auto compiled = UpdateCompiler(c).Compile(model);
  return compiled ? compiled->plan : std::vector<uint8_t>{};
}

/// The eval program's ctx-kl forward, read off the plan: its in[0] is the
/// logits the engine's arena holds after an evaluation, its in[3] the q.
UpdateInstruction EvalCtxKlForward(const std::vector<uint8_t>& plan) {
  const PlanHeader h = HeaderOf(plan);
  for (uint64_t i = 0; i < h.eval_instr_count; ++i) {
    UpdateInstruction ins;
    std::memcpy(&ins, plan.data() + h.eval_instr_offset + i * sizeof(ins),
                sizeof(ins));
    if (ins.opcode == static_cast<uint16_t>(OpCode::kCtxKlFwd)) return ins;
  }
  return {};
}

/// The objective's bracket for one row (docs/compiler.md), in f64 from the
/// f32 logits — written
/// here, apart from the kernels: x = z / T, the log-sum-exp, log q_j =
/// x_j - lse and q_R summed over the complement.
double ReferenceBracket(const float* z, size_t C, const int32_t* ids,
                        const float* probs, float r, uint32_t k, float T) {
  std::vector<double> x(C);
  double max = -INFINITY;
  for (size_t c = 0; c < C; ++c)
    max = std::max(max, x[c] = static_cast<double>(z[c]) / T);
  double sum = 0.0;
  for (size_t c = 0; c < C; ++c) sum += std::exp(x[c] - max);
  const double lse = max + std::log(sum);
  std::vector<bool> in_k(C, false);
  double bracket = 0.0;
  for (uint32_t j = 0; j < k; ++j) {
    in_k[static_cast<size_t>(ids[j])] = true;
    const double p = probs[j];
    if (p > 0.0)
      bracket += p * (std::log(p) - (x[static_cast<size_t>(ids[j])] - lse));
  }
  if (r > 0.0f) {
    double q_rest = 0.0;
    for (size_t c = 0; c < C; ++c)
      if (!in_k[c]) q_rest += std::exp(x[c] - lse);
    bracket += r * (std::log(static_cast<double>(r)) - std::log(q_rest));
  }
  return bracket;
}

TEST(UpdateEngineEval, ACtxKlPlanTrainsThenScoresARaggedHeldOutSetExactly) {
  // The kCtxKl tail, end to end. A ctx-kl plan trains on
  // an SDS v4 corpus, then scores a held-out set of three records at two
  // records a batch — the final batch wraps — and the reported loss is the
  // mean over the REAL rows alone. The oracle is written here: each
  // record evaluated as a whole batch of its own copies (the forward, no
  // tail), its logits read out of the arena, its rows' brackets summed in
  // f64 apart from the kernels.
  const int64_t vocab = 13, batch = 2 * kCtxSeq;
  const uint32_t k = 3;
  const float T = 2.0f;
  const SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, kCtxSeq, 12, 61);
  const std::vector<uint8_t> plan = CompileCtxKl(model, batch, k, T);
  ASSERT_FALSE(plan.empty());
  ASSERT_OK_AND_ASSIGN(seeml::update_rt::DecodedPlan d,
                       seeml::update_rt::DecodePlan(plan.data(), plan.size()));
  ASSERT_EQ(d.eval_tail.kind, seeml::update_rt::EvalTail::kCtxKl);
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  const SoftRecords train = MakeSoftRecords(10, vocab, k, T, 62);
  ASSERT_OK_AND_ASSIGN(Dataset train_ds, train.Pick(train.All()));
  train_ds.EnableShuffle(3);
  ASSERT_OK(engine.Train(train_ds, 6, Quiet()));
  const SoftRecords held = MakeSoftRecords(3, vocab, k, T, 63);
  ASSERT_OK_AND_ASSIGN(Dataset held_ds, held.Pick(held.All()));
  ASSERT_NE(held_ds.num_samples() % (batch / kCtxSeq), 0u);  // ragged
  ASSERT_OK_AND_ASSIGN(float got, engine.Evaluate(held_ds));

  const UpdateInstruction fwd = EvalCtxKlForward(plan);
  ASSERT_EQ(fwd.opcode, static_cast<uint16_t>(OpCode::kCtxKlFwd));
  const size_t C = static_cast<size_t>(vocab);
  double sum = 0.0;
  for (uint64_t i = 0; i < 3; ++i) {
    ASSERT_OK_AND_ASSIGN(Dataset copies, held.Pick({i, i}));
    ASSERT_OK_AND_ASSIGN(float forward, engine.Evaluate(copies));
    const auto* logits =
        reinterpret_cast<const float*>(engine.arena() + RefOffset(fwd.in[0]));
    double record = 0.0;
    for (int64_t s = 0; s < kCtxSeq; ++s) {
      const size_t at = static_cast<size_t>(i * kCtxSeq + s);
      record +=
          ReferenceBracket(logits + s * C, C, held.ids.data() + at * k,
                           held.probs.data() + at * k, held.rest[at], k, T);
    }
    // The arena's logits are this record's: their brackets are what the
    // forward itself reported for its copies.
    const double mean = T * T * record / kCtxSeq;
    EXPECT_NEAR(forward, mean, 1e-5 * std::max(1.0, mean));
    sum += record;
  }
  const double want = T * T * sum / (3 * kCtxSeq);
  EXPECT_NEAR(got, want, 2e-6 * std::max(1.0, want));
}

TEST(UpdateEngineEval, TheMixedObjectiveCountsNextTokenAccuracy) {
  // A teacher's block stands beside the labels (label_kind 3), and
  // xent+ctx-kl keeps the class softmax in its eval program: its accuracy is
  // the share of the REAL rows (the set is ragged) whose likeliest class is
  // the next token, counted here from the logits in the arena. A lone
  // ctx-kl plan stages the same labels and scores no class: it has none.
  const int64_t vocab = 13, batch = 2 * kCtxSeq;
  const uint32_t k = 3;
  const float T = 2.0f;
  const size_t C = static_cast<size_t>(vocab), width = kCtxSeq + 1;
  const SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, kCtxSeq, 12, 71);
  SoftRecords held = MakeSoftRecords(3, vocab, k, T, 72);
  for (const bool mixed : {false, true}) {
    UpdateConfig c = BaseConfig(batch);
    c.loss = mixed ? LossKind::kXEntPlusCtxKl : LossKind::kCtxKl;
    c.soft_k = k;
    c.temperature = T;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                         UpdateCompiler(c).Compile(model));
    UpdateEngine engine;
    ASSERT_OK(
        engine.LoadFromMemory(compiled.plan.data(), compiled.plan.size()));
    EXPECT_EQ(engine.MeasuresAccuracy(), mixed);
    const UpdateInstruction fwd = EvalCtxKlForward(compiled.plan);
    ASSERT_EQ(fwd.opcode, static_cast<uint16_t>(OpCode::kCtxKlFwd));
    // A record's last token is a label and no input: the first two records
    // are given the one the model expects, the third another.
    size_t hits = 0;
    for (size_t i = 0; i < 3; ++i) {
      ASSERT_OK_AND_ASSIGN(Dataset copies, held.Pick({i, i}));
      ASSERT_OK(engine.Evaluate(copies));
      const auto* logits =
          reinterpret_cast<const float*>(engine.arena() + RefOffset(fwd.in[0]));
      for (int64_t s = 0; s < kCtxSeq; ++s) {
        const float* z = logits + s * C;
        const auto likeliest =
            static_cast<int32_t>(std::max_element(z, z + C) - z);
        int32_t& next = held.tokens[i * width + static_cast<size_t>(s) + 1];
        if (s + 1 == kCtxSeq)
          next =
              i < 2 ? likeliest : (likeliest + 1) % static_cast<int32_t>(vocab);
        hits += next == likeliest;
      }
    }
    ASSERT_GE(hits, size_t{2});
    ASSERT_LT(hits, size_t{12});
    ASSERT_OK_AND_ASSIGN(Dataset all, held.Pick(held.All()));
    ASSERT_OK_AND_ASSIGN(auto metrics, engine.EvaluateMetrics(all));
    EXPECT_EQ(metrics.has_accuracy, mixed);
    if (mixed) EXPECT_NEAR(metrics.accuracy, hits / 12.0, 1e-6);
  }
}

TEST(UpdateEngineEval, ACtxKlTailScoresATopKIdTheStudentRuledOutFromItsLogits) {
  // The tail scores from the logits, through the engine: at T = 0.05, with
  // the head's weights
  // scaled so each row's logits span far more than 104 T, every row's
  // teacher puts mass on the two classes the student ranks lowest — whose
  // f32 q is exactly 0 — and the rest on the others, the argmax among
  // them (q_R is about 1). One record alone (the final batch wraps: the
  // tail) must score what its copies score as a whole batch (the forward)
  // — finite; a tail reading log of the stored q scored +inf.
  const int64_t vocab = 13, batch = 2 * kCtxSeq;
  const uint32_t k = 2;
  const float T = 0.05f;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, kCtxSeq, 12, 64);
  for (seeml::update::SmfTensor& t : model.tensors)
    if (t.name == "wh") {
      std::vector<float> w(t.data.size() / sizeof(float));
      std::memcpy(w.data(), t.data.data(), t.data.size());
      for (float& v : w) v *= 8.0f;
      std::memcpy(t.data.data(), w.data(), t.data.size());
    }
  const std::vector<uint8_t> plan = CompileCtxKl(model, batch, k, T);
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  SoftRecords one = MakeSoftRecords(1, vocab, k, T, 65);
  // The probe: the logits do not depend on the teacher.
  ASSERT_OK_AND_ASSIGN(Dataset probe, one.Pick({0, 0}));
  ASSERT_OK(engine.Evaluate(probe));
  const UpdateInstruction fwd = EvalCtxKlForward(plan);
  ASSERT_EQ(fwd.opcode, static_cast<uint16_t>(OpCode::kCtxKlFwd));
  const size_t C = static_cast<size_t>(vocab);
  {
    const auto* logits =
        reinterpret_cast<const float*>(engine.arena() + RefOffset(fwd.in[0]));
    for (int64_t s = 0; s < kCtxSeq; ++s) {
      std::vector<int32_t> order(C);
      for (size_t c = 0; c < C; ++c) order[c] = static_cast<int32_t>(c);
      const float* z = logits + s * C;
      std::sort(order.begin(), order.end(),
                [&](int32_t a, int32_t b) { return z[a] < z[b]; });
      // Equal probabilities: canonical order is ascending id.
      const int32_t lo = std::min(order[0], order[1]);
      const int32_t hi = std::max(order[0], order[1]);
      one.ids[s * k] = lo;
      one.ids[s * k + 1] = hi;
      one.probs[s * k] = 0.25f;
      one.probs[s * k + 1] = 0.25f;
      one.rest[s] = 0.5f;
    }
  }
  ASSERT_OK_AND_ASSIGN(Dataset copies, one.Pick({0, 0}));
  ASSERT_OK_AND_ASSIGN(float forward, engine.Evaluate(copies));
  ASSERT_OK_AND_ASSIGN(Dataset alone, one.Pick({0}));
  ASSERT_OK_AND_ASSIGN(float tail, engine.Evaluate(alone));
  // The regime: every real row's top-k q underflowed to 0 in f32.
  const auto* q =
      reinterpret_cast<const float*>(engine.arena() + RefOffset(fwd.in[3]));
  for (int64_t s = 0; s < kCtxSeq; ++s)
    for (uint32_t j = 0; j < k; ++j)
      ASSERT_EQ(q[s * C + static_cast<size_t>(one.ids[s * k + j])], 0.0f);
  ASSERT_TRUE(std::isfinite(forward));
  EXPECT_TRUE(std::isfinite(tail));
  EXPECT_NEAR(tail, forward, 1e-6 * std::max(1.0f, std::fabs(forward)));
}

TEST(UpdateEngineTrain, ACtxKlPlanRefusesATokenItsHeadHasNoClassFor) {
  // The compiler's rule on the device (review 2026-12-16). A ctx-kl plan
  // has no softmax, so its head's class count C bounded the teacher's ids
  // alone, and a token id between C and the table's rows trained where the
  // compiler (HoldToModel) refuses the corpus. A 50-row table and a
  // 10-class head, every teacher id below 10: a token 42 is refused at
  // Train, and the same records with it lowered to 9 train.
  const int64_t rows = 50, classes = 10, batch = 2 * kCtxSeq;
  const uint32_t k = 3;
  const float T = 2.0f;
  const SmfModel model = seeml::testing::MakeTinyTokenDecoder(
      rows, 8, 2, kCtxSeq, 12, 61, /*head=*/classes);
  const std::vector<uint8_t> plan = CompileCtxKl(model, batch, k, T);
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  SoftRecords recs = MakeSoftRecords(4, classes, k, T, 62);
  recs.tokens[1] = 42;
  ASSERT_OK_AND_ASSIGN(Dataset past_c, recs.Pick(recs.All()));
  EXPECT_ERROR_CONTAINS(engine.Train(past_c, 1, Quiet()),
                        "token id 42 at position 1 outside [0, 10)");
  recs.tokens[1] = 9;
  ASSERT_OK_AND_ASSIGN(Dataset below_c, recs.Pick(recs.All()));
  EXPECT_OK(engine.Train(below_c, 1, Quiet()));
}

TEST(UpdateEngineTrain, ACtxKlPlanIsBitwiseInvariantAcrossThreadCounts) {
  // The ctx-kl plan at SEEML_THREADS 1, 3 and the default: the same loss
  // curve, the same persistent bytes and the same held-out score over a
  // ragged set (the kCtxKl tail). A 257-class head over 64 rows splits the
  // pair's rows into several chunks, so the forward's chunk partials and
  // the backward's row fan-out are both exercised.
  const int64_t vocab = 257, batch = 16 * kCtxSeq;
  const uint32_t k = 3;
  const float T = 1.5f;
  ASSERT_GT(ParallelChunkCount(static_cast<size_t>(batch),
                               seeml::update_rt::kernels::RowGrain(
                                   static_cast<size_t>(vocab),
                                   seeml::update_rt::kernels::kGrainMath)),
            1u);
  const SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, kCtxSeq, 12, 66);
  const std::vector<uint8_t> plan = CompileCtxKl(model, batch, k, T);
  ASSERT_FALSE(plan.empty());
  const SoftRecords train = MakeSoftRecords(40, vocab, k, T, 67);
  const SoftRecords held = MakeSoftRecords(5, vocab, k, T, 68);
  struct Run {
    std::vector<float> curve;
    std::vector<uint8_t> persistent;
    float held_loss = 0.0f;
  };
  // EXPECT_OK may return from the lambda: it fills `out` instead.
  const auto run = [&](size_t threads, Run* out) {
    SetParallelThreadCount(threads);
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
    auto data = train.Pick(train.All());
    ASSERT_OK(data);
    data->EnableShuffle(3);
    TrainOptions options = Quiet();
    options.record_loss_curve = true;
    auto report = engine.Train(*data, 4, options);
    ASSERT_OK(report);
    out->curve = report->loss_curve;
    out->persistent.assign(engine.arena(),
                           engine.arena() + engine.header().persistent_size);
    auto held_ds = held.Pick(held.All());
    ASSERT_OK(held_ds);
    auto loss = engine.Evaluate(*held_ds);
    ASSERT_OK(loss);
    out->held_loss = *loss;
  };
  Run one, three, wide;
  run(1, &one);
  run(3, &three);
  run(0, &wide);
  SetParallelThreadCount(0);
  ASSERT_EQ(one.curve.size(), 4u);
  EXPECT_TRUE(std::isfinite(one.held_loss) && one.held_loss > 0.0f);
  for (const Run* r : {&three, &wide}) {
    ASSERT_EQ(r->curve.size(), one.curve.size());
    EXPECT_EQ(std::memcmp(r->curve.data(), one.curve.data(),
                          one.curve.size() * sizeof(float)),
              0);
    EXPECT_TRUE(r->persistent == one.persistent);
    EXPECT_EQ(std::bit_cast<uint32_t>(r->held_loss),
              std::bit_cast<uint32_t>(one.held_loss));
  }
}

TEST(UpdateEngineTrain, ARestBucketF32CannotHoldTrainsAtAnyThreadCount) {
  // The regime a cold temperature reaches, through the engine: the teacher
  // keeps the student's own three likeliest classes and puts 5/8 of its
  // mass on the rest, whose share of the student at T = 0.002 is far below
  // what f32 holds. Such a row used to score +inf, which the engine refuses.
  // It trains, finite; the held mass is 2^-81 in the arena; a ragged
  // held-out set's tail scores a record as its copies' forward does; and
  // the curve, the persistent bytes and the score are those of one thread.
  const int64_t vocab = 257, records = 16, batch = records * kCtxSeq;
  const uint32_t k = 3;
  const float T = 0.002f;
  const size_t C = static_cast<size_t>(vocab);
  const SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, kCtxSeq, 12, 69);
  const std::vector<uint8_t> plan = CompileCtxKl(model, batch, k, T);
  ASSERT_FALSE(plan.empty());
  const UpdateInstruction fwd = EvalCtxKlForward(plan);
  ASSERT_EQ(fwd.opcode, static_cast<uint16_t>(OpCode::kCtxKlFwd));
  SoftRecords soft = MakeSoftRecords(records, vocab, k, T, 70);
  {
    // The logits of the 16 records, one batch: the teacher does not move
    // them.
    UpdateEngine probe;
    ASSERT_OK(probe.LoadFromMemory(plan.data(), plan.size()));
    ASSERT_OK_AND_ASSIGN(Dataset all, soft.Pick(soft.All()));
    ASSERT_OK(probe.Evaluate(all));
    const auto* logits =
        reinterpret_cast<const float*>(probe.arena() + RefOffset(fwd.in[0]));
    for (size_t row = 0; row < static_cast<size_t>(batch); ++row) {
      const float* z = logits + row * C;
      std::vector<int32_t> order(C);
      for (size_t c = 0; c < C; ++c) order[c] = static_cast<int32_t>(c);
      std::partial_sort(order.begin(), order.begin() + k, order.end(),
                        [&](int32_t a, int32_t b) { return z[a] > z[b]; });
      std::sort(order.begin(), order.begin() + k);  // canonical: equal p
      for (uint32_t j = 0; j < k; ++j) {
        soft.ids[row * k + j] = order[j];
        soft.probs[row * k + j] = 0.125f;
      }
      soft.rest[row] = 0.625f;
    }
  }
  // Rows of the arena's q whose rest classes hold the stand-in mass.
  const auto held_rows = [&](UpdateEngine& engine) {
    const auto* q =
        reinterpret_cast<const float*>(engine.arena() + RefOffset(fwd.in[3]));
    size_t rows = 0;
    for (size_t row = 0; row < static_cast<size_t>(batch); ++row) {
      const int32_t* ids = soft.ids.data() + row * k;
      double rest = 0.0;
      for (size_t c = 0; c < C; ++c)
        if (std::find(ids, ids + k, static_cast<int32_t>(c)) == ids + k)
          rest += q[row * C + c];
      rows += std::fabs(rest / 0x1p-81 - 1.0) < 1e-5;
    }
    return rows;
  };
  struct Run {
    std::vector<float> curve;
    std::vector<uint8_t> persistent;
    float held_loss = 0.0f, forward = 0.0f, tail = 0.0f;
    size_t held = 0;
  };
  const auto run = [&](size_t threads, Run* out) {
    SetParallelThreadCount(threads);
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
    auto data = soft.Pick(soft.All());
    ASSERT_OK(data);
    TrainOptions options = Quiet();
    options.record_loss_curve = true;
    auto report = engine.Train(*data, 4, options);
    ASSERT_OK(report);
    out->curve = report->loss_curve;
    out->persistent.assign(engine.arena(),
                           engine.arena() + engine.header().persistent_size);
    auto all = engine.Evaluate(*data);
    ASSERT_OK(all);
    out->held_loss = *all;
    out->held = held_rows(engine);
    auto copies = soft.Pick(std::vector<uint64_t>(records, 5));
    ASSERT_OK(copies);
    auto forward = engine.Evaluate(*copies);
    ASSERT_OK(forward);
    out->forward = *forward;
    auto alone = soft.Pick({5});
    ASSERT_OK(alone);
    auto tail = engine.Evaluate(*alone);
    ASSERT_OK(tail);
    out->tail = *tail;
  };
  Run one, three, wide;
  run(1, &one);
  run(3, &three);
  run(0, &wide);
  SetParallelThreadCount(0);
  ASSERT_EQ(one.curve.size(), 4u);
  for (float loss : one.curve) EXPECT_TRUE(std::isfinite(loss) && loss > 0.0f);
  EXPECT_TRUE(std::isfinite(one.held_loss) && one.held_loss > 0.0f);
  EXPECT_GT(one.held, static_cast<size_t>(batch) / 2);
  EXPECT_NEAR(one.tail, one.forward, 1e-6f * one.forward);
  for (const Run* r : {&three, &wide}) {
    ASSERT_EQ(r->curve.size(), one.curve.size());
    EXPECT_EQ(std::memcmp(r->curve.data(), one.curve.data(),
                          one.curve.size() * sizeof(float)),
              0);
    EXPECT_TRUE(r->persistent == one.persistent);
    EXPECT_EQ(std::bit_cast<uint32_t>(r->held_loss),
              std::bit_cast<uint32_t>(one.held_loss));
    EXPECT_EQ(std::bit_cast<uint32_t>(r->tail),
              std::bit_cast<uint32_t>(one.tail));
  }
}

/// `plan` with operand `in[slot]` of its eval program's `opcode`
/// instruction re-pointed at `ref`, bound to a source model of hash
/// `source_hash`, and resealed: the loader's own rules decide it.
std::vector<uint8_t> WithEvalOperand(std::vector<uint8_t> plan, OpCode opcode,
                                     size_t slot, uint64_t ref,
                                     uint64_t source_hash) {
  PlanHeader h = HeaderOf(plan);
  for (uint64_t i = 0; i < h.eval_instr_count; ++i) {
    uint8_t* at =
        plan.data() + h.eval_instr_offset + i * sizeof(UpdateInstruction);
    UpdateInstruction ins;
    std::memcpy(&ins, at, sizeof(ins));
    if (ins.opcode != static_cast<uint16_t>(opcode)) continue;
    ins.in[slot] = ref;
    std::memcpy(at, &ins, sizeof(ins));
  }
  h.source_model_hash = source_hash;
  PutHeader(plan, h);
  return plan;
}

TEST(UpdateEngineEval, ATailOperandInTheSourceModelIsNotReadByTheEngine) {
  // The eval program may read the source model (v17), and the kernels
  // resolve such a ref against the bound file. The engine's per-row tail
  // reads its operands through the arena and rodata alone, so a loss whose
  // operand is a source ref must not be named a tail: its final batch is
  // weighted, from the loss slot the kernel wrote.
  using seeml::update_rt::DecodePlan;
  using seeml::update_rt::EvalTail;
  const uint64_t classes = 3;
  const uint64_t off = 64;  // of the logits in the source file
  std::vector<uint8_t> source(off + kBatch * classes * sizeof(float));
  // Every row's logits are [300, 0, 0]: label 1 costs 300 exactly, in the
  // kernel's mean and in any weighting of it.
  for (uint64_t r = 0; r < kBatch; ++r) {
    const float top = 300.0f;
    std::memcpy(source.data() + off + r * classes * sizeof(float), &top,
                sizeof(top));
  }
  const uint64_t source_hash = ContentHash64(source.data(), source.size());

  UpdateConfig config = BaseConfig(kBatch);
  SmfModel model = MakeMlp(kInDim, 10, classes, 1);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate xent,
                       UpdateCompiler(config).Compile(model));
  ASSERT_OK_AND_ASSIGN(auto plain,
                       DecodePlan(xent.plan.data(), xent.plan.size()));
  ASSERT_EQ(plain.eval_tail.kind, EvalTail::kXent);
  ASSERT_NE(plain.eval_tail.logits, kNullRef);
  const std::vector<uint8_t> crafted = WithEvalOperand(
      xent.plan, OpCode::kSoftmaxXEntFwd, 0, MakeSourceRef(off), source_hash);
  ASSERT_OK_AND_ASSIGN(auto decoded,
                       DecodePlan(crafted.data(), crafted.size()));
  ASSERT_EQ(decoded.source_required, source.size());
  ASSERT_EQ(decoded.eval_tail.kind, EvalTail::kWeighted);

  // End to end over a set that is not whole batches — the pass that
  // consults the tail: the loss is the kernel's, read from the loss slot.
  ScopedTempDir tmp;
  const std::string path = tmp.File("source.bin");
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(source.data()),
             static_cast<std::streamsize>(source.size()));
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(crafted.data(), crafted.size()));
  ASSERT_OK(engine.BindSourceModel(path));
  const uint64_t n = kBatch + 2;
  std::vector<uint8_t> labels(n * sizeof(int32_t));
  for (uint64_t i = 0; i < n; ++i) {
    const int32_t one = 1;
    std::memcpy(labels.data() + i * sizeof(one), &one, sizeof(one));
  }
  ASSERT_OK_AND_ASSIGN(Dataset ragged,
                       Dataset::FromMemory(std::vector<float>(n * kInDim, 0.5f),
                                           std::move(labels), n, kInDim, 1, 0));
  ASSERT_OK_AND_ASSIGN(float loss, engine.Evaluate(ragged));
  EXPECT_EQ(loss, 300.0f);

  // The MSE tail reads its prediction and its target: either in the source
  // model leaves the tail unnamed.
  config.loss = LossKind::kMse;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate mse,
                       UpdateCompiler(config).Compile(model));
  ASSERT_OK_AND_ASSIGN(auto plain_mse,
                       DecodePlan(mse.plan.data(), mse.plan.size()));
  ASSERT_EQ(plain_mse.eval_tail.kind, EvalTail::kMse);
  for (const size_t slot : {size_t{0}, size_t{1}}) {
    const std::vector<uint8_t> crafted_mse = WithEvalOperand(
        mse.plan, OpCode::kMseFwd, slot, MakeSourceRef(off), source_hash);
    ASSERT_OK_AND_ASSIGN(auto decoded_mse,
                         DecodePlan(crafted_mse.data(), crafted_mse.size()));
    EXPECT_EQ(decoded_mse.eval_tail.kind, EvalTail::kWeighted);
  }
}

TEST(UpdateEngineEval, AnAdapterOnlyPlanKeepsItsExactTail) {
  // An adapter-only plan (v21) reads its frozen weights from the source
  // model in every program; the loss's own operands are values the eval
  // program computes, in the arena, so its tail is the exact one.
  using seeml::update_rt::DecodePlan;
  using seeml::update_rt::EvalTail;
  const int64_t batch = 16;
  ScopedTempDir tmp;
  const std::string path = tmp.File("model.smf");
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, 4, 16, 41);
  ASSERT_OK(SaveSmf(path, model));
  ASSERT_OK_AND_ASSIGN(SmfModel saved, LoadSmf(path));
  UpdateConfig config = BaseConfig(batch);
  config.adapter_only = true;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(saved));
  ASSERT_OK_AND_ASSIGN(auto decoded,
                       DecodePlan(compiled.plan.data(), compiled.plan.size()));
  EXPECT_GT(decoded.source_required, 0u);
  EXPECT_NE(decoded.eval_tail.kind, EvalTail::kWeighted);
  EXPECT_NE(decoded.eval_tail.logits, kNullRef);
  EXPECT_FALSE(IsSourceRef(decoded.eval_tail.logits));
  EXPECT_FALSE(IsSourceRef(decoded.eval_tail.a));
}

TEST(UpdateEngineLr, PastTheHorizonTheRateStaysAtTheDefaultFloor) {
  // G13 (#97): the default floor (0.1 since E8) holds after the horizon —
  // a step past it neither restarts the cosine nor falls to zero.
  const std::vector<uint8_t> plan = CosinePlan();
  ASSERT_FALSE(plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  const uint64_t budget = engine.header().default_steps;
  EXPECT_EQ(engine.header().min_lr_factor, 0.1f);
  for (const uint64_t step : {budget, budget + 1, 2 * budget + 7}) {
    engine.SetStep(step);
    EXPECT_NEAR(engine.EffectiveLr(), 0.1f * 0.1f, 1e-7);
  }
}

TEST(UpdateEngineLr, TheHorizonIsTheRunNotTheCompiledBudget) {
  // The same 1000-step plan, run for 20 steps and for 60: each anneals
  // over ITS OWN length and reaches the floor on its last step. Before E8
  // the 20-step run ended at ~99.9% of the base rate (never annealed), and
  // a run longer than the budget idled at the floor for the excess.
  const std::vector<uint8_t> plan = CosinePlan();
  ASSERT_FALSE(plan.empty());
  EXPECT_EQ(HeaderOf(plan).min_lr_factor, 0.1f);  // the default floor
  for (const uint64_t steps : {uint64_t{20}, uint64_t{60}}) {
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
    ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 3));
    ASSERT_OK(engine.Train(data, steps, Quiet()));
    EXPECT_EQ(engine.horizon(), steps);
    EXPECT_EQ(engine.step(), steps);
    EXPECT_NEAR(engine.EffectiveLr(), 0.1f * 0.1f, 1e-7);  // at the floor
    engine.SetStep(steps / 2);  // and genuinely mid-anneal half way
    EXPECT_NEAR(engine.EffectiveLr(), 0.1f * (0.1f + 0.9f * 0.5f), 1e-6);
    engine.SetStep(1);
    EXPECT_TRUE(engine.EffectiveLr() > 0.09f);
  }
  // No run yet: the hook falls back to the compiled budget, as before.
  UpdateEngine idle;
  ASSERT_OK(idle.LoadFromMemory(plan.data(), plan.size()));
  EXPECT_EQ(idle.horizon(), 1000u);
  idle.SetStep(5000);  // past the horizon with the DEFAULT floor: 0.1, not 0
  EXPECT_NEAR(idle.EffectiveLr(), 0.1f * 0.1f, 1e-7);
}

TEST(UpdateEngineLr, AHorizonInsideTheCompiledWarmupIsRefused) {
  // S4 #150, review N20, held where the run's start is known: a fresh run,
  // a resume whose step + steps still ends on the ramp, and a run that
  // asked to resume a checkpoint that does not load (so starts fresh) are
  // all refused; a horizon one step past the warmup trains.
  const std::vector<uint8_t> plan = CosinePlan(/*warmup=*/4);
  ASSERT_FALSE(plan.empty());
  auto data_at = [&]() -> Dataset {
    auto d = MakeClassificationData(64, kInDim, 9);
    if (!d) std::abort();
    d->EnableShuffle(5);
    return std::move(*d);
  };
  {
    UpdateEngine fresh;
    ASSERT_OK(fresh.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = data_at();
    EXPECT_ERROR_CONTAINS(fresh.Train(d, 4, Quiet()),
                          "the run's horizon (4 steps) does not exceed the "
                          "plan's compiled warmup (4 steps)");
    EXPECT_EQ(fresh.step(), 0u);  // refused before a step ran
    ASSERT_OK(fresh.Train(d, 5, Quiet()));
  }
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("warmup.ckpt");
  {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = data_at();
    TrainOptions interrupted = Quiet();
    interrupted.checkpoint_path = ckpt;
    interrupted.checkpoint_every = 1;
    uint64_t polls = 0;
    interrupted.should_stop = [&] { return polls++ == 1; };
    ASSERT_OK_AND_ASSIGN(auto cut, first.Train(d, 30, interrupted));
    EXPECT_EQ(first.step(), 1u);
  }
  TrainOptions ropt = Quiet();
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;
  {
    // A real resume at step 1: 1 + 3 = 4 still ends on the ramp.
    UpdateEngine resumed;
    ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = data_at();
    EXPECT_ERROR_CONTAINS(resumed.Train(d, 3, ropt),
                          "the run's horizon (4 steps) does not exceed");
  }
  {
    // 1 + 4 = 5 clears it; and with no count the checkpoint's horizon holds.
    UpdateEngine resumed;
    ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = data_at();
    ASSERT_OK(resumed.Train(d, 4, ropt));
    EXPECT_EQ(resumed.horizon(), 5u);
  }
  {
    // A resume of a checkpoint path with no file there starts fresh, and the
    // fresh run's 2-step horizon is refused all the same. (A file that is
    // there and does not load is refused outright — CR4 #221's strict
    // resume, UpdateEngineCheckpointInput.)
    TrainOptions bopt = Quiet();
    bopt.checkpoint_path = tmp.File("absent.ckpt");
    bopt.resume = true;
    UpdateEngine engine;
    ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = data_at();
    EXPECT_ERROR_CONTAINS(engine.Train(d, 2, bopt),
                          "the run's horizon (2 steps) does not exceed");
  }
}

TEST(UpdateEngineLr, ResumeTrainsTheRemainderOnTheSameSchedule) {
  // An update interrupted at step 12 of 30 and resumed with NO step count
  // trains exactly 18 more, anneals to the floor at step 30, and commits
  // the same bits as the uninterrupted run. Before E8 the resume ran a
  // whole extra default budget — 1000 steps — all of it past the horizon.
  const std::vector<uint8_t> plan = CosinePlan(/*warmup=*/4);
  ASSERT_FALSE(plan.empty());
  auto data_at = [&]() -> Dataset {
    auto d = MakeClassificationData(64, kInDim, 9);
    if (!d) std::abort();
    d->EnableShuffle(5);
    return std::move(*d);
  };
  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  Dataset d1 = data_at();
  TrainOptions record = Quiet();
  record.record_loss_curve = true;
  ASSERT_OK_AND_ASSIGN(auto whole, straight.Train(d1, 30, record));
  const std::vector<uint8_t> want(
      straight.arena(), straight.arena() + straight.header().persistent_size);

  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("horizon.ckpt");
  UpdateEngine first;
  ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = data_at();
  TrainOptions interrupted = Quiet();
  interrupted.checkpoint_path = ckpt;
  interrupted.checkpoint_every = 1;
  uint64_t polls = 0;
  interrupted.should_stop = [&] { return polls++ == 12; };  // "power cut"
  ASSERT_OK_AND_ASSIGN(auto cut, first.Train(d2, 30, interrupted));
  EXPECT_TRUE(cut.stopped_early);
  EXPECT_EQ(first.step(), 12u);

  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  Dataset d3 = data_at();
  TrainOptions ropt = Quiet();
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;
  ropt.record_loss_curve = true;
  ASSERT_OK_AND_ASSIGN(auto rest, resumed.Train(d3, /*steps=*/0, ropt));
  EXPECT_EQ(rest.steps, 18u);  // the remainder, not a new budget
  EXPECT_EQ(resumed.step(), 30u);
  EXPECT_EQ(resumed.horizon(), 30u);  // restored from the checkpoint
  EXPECT_NEAR(resumed.EffectiveLr(), 0.1f * 0.1f, 1e-7);
  ASSERT_EQ(rest.loss_curve.size(), 18u);
  for (size_t i = 0; i < 18; ++i)
    EXPECT_EQ(rest.loss_curve[i], whole.loss_curve[12 + i]);
  const std::vector<uint8_t> got(
      resumed.arena(), resumed.arena() + resumed.header().persistent_size);
  EXPECT_TRUE(want == got);

  // A finished run resumed again has nothing left: zero steps, no error.
  ASSERT_OK(resumed.SaveCheckpoint(ckpt));
  UpdateEngine done;
  ASSERT_OK(done.LoadFromMemory(plan.data(), plan.size()));
  Dataset d4 = data_at();
  ASSERT_OK_AND_ASSIGN(auto nothing, done.Train(d4, 0, ropt));
  EXPECT_EQ(nothing.steps, 0u);
  EXPECT_EQ(done.step(), 30u);

  // An explicit count on resume stretches the schedule to cover it...
  UpdateEngine more;
  ASSERT_OK(more.LoadFromMemory(plan.data(), plan.size()));
  Dataset d5 = data_at();
  ASSERT_OK(more.Train(d5, 10, ropt));
  EXPECT_EQ(more.step(), 40u);
  EXPECT_EQ(more.horizon(), 40u);
  // ... and an explicit horizon trains the head of a longer schedule.
  UpdateEngine head;
  ASSERT_OK(head.LoadFromMemory(plan.data(), plan.size()));
  Dataset d6 = data_at();
  TrainOptions hopt = Quiet();
  hopt.horizon_steps = 30;
  hopt.record_loss_curve = true;
  ASSERT_OK_AND_ASSIGN(auto early, head.Train(d6, 12, hopt));
  for (size_t i = 0; i < 12; ++i)
    EXPECT_EQ(early.loss_curve[i], whole.loss_curve[i]);
  hopt.horizon_steps = 5;  // a horizon that ends before the run does
  UpdateEngine bad;
  ASSERT_OK(bad.LoadFromMemory(plan.data(), plan.size()));
  Dataset d7 = data_at();
  EXPECT_ERROR_CONTAINS(bad.Train(d7, 12, hopt), "ends before the run");
}

TEST(UpdateEngineLr, OlderCheckpointsAreRefusedByVersion) {
  // A pre-v6 checkpoint cannot carry the header hash, the corpus and split
  // binding or the train-loss windows (CR4 #221): it is refused, naming
  // both versions, and the arena is untouched — never silently restarted
  // over. Reproduced by rewriting a v6 file: drop the tails, set the
  // version word back to 3.
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string v4 = tmp.File("v4.ckpt"), v3 = tmp.File("v3.ckpt");
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 3));
  ASSERT_OK(engine.Train(data, 4, Quiet()));
  ASSERT_OK(engine.SaveCheckpoint(v4));
  std::ifstream in(v4, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  const uint32_t version3 = 3;
  std::memcpy(bytes.data() + 4, &version3, sizeof(version3));
  bytes.erase(bytes.begin() + 40,
              bytes.begin() +
                  static_cast<ptrdiff_t>(seeml::update_rt::kCkptHeaderBytes));
  std::ofstream(v3, std::ios::binary)
      .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  UpdateEngine old;
  ASSERT_OK(old.LoadFromMemory(plan.data(), plan.size()));
  const std::vector<uint8_t> before(old.arena(),
                                    old.arena() + old.header().persistent_size);
  const auto r = old.LoadCheckpoint(v3);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "format v3; this runtime reads v6");
  EXPECT_STR_CONTAINS(r.error(), "refused, not restarted over");
  EXPECT_EQ(old.step(), 0u);
  EXPECT_TRUE(std::equal(before.begin(), before.end(), old.arena()));
}

// =============================================================================
// The best evaluated state (E9, #92)
// =============================================================================

namespace best_state {

std::vector<uint8_t> Persistent(UpdateEngine& e) {
  return std::vector<uint8_t>(e.arena(),
                              e.arena() + e.header().persistent_size);
}

/// A classification set drawn PORTABLY: mt19937_64's raw output is fixed by
/// the standard, and the floats are derived from it here by plain
/// arithmetic — std::normal_distribution is implementation-defined, and
/// gave libstdc++ and libc++ different corpora (and so different training
/// curves) for one seed. Every sample shares one rule, w_true from `rule`.
Dataset PortableSet(uint64_t n, uint64_t sample_seed, uint64_t rule) {
  auto unit = [](std::mt19937_64& g) {  // [-1, 1), exact in f32
    return static_cast<float>(
        static_cast<double>(g() >> 40) / static_cast<double>(1ull << 23) - 1.0);
  };
  std::mt19937_64 wr(rule), xr(sample_seed);
  std::vector<float> w(kInDim), x(n * kInDim);
  for (float& v : w) v = unit(wr);
  std::vector<uint8_t> labels(n * sizeof(int32_t));
  auto* lab = reinterpret_cast<int32_t*>(labels.data());
  for (uint64_t i = 0; i < n; ++i) {
    float dot = 0.0f;
    for (int64_t c = 0; c < kInDim; ++c) {
      x[i * kInDim + c] = unit(xr);
      const float prod = x[i * kInDim + c] * w[c];
      dot += prod;
    }
    lab[i] = dot > 0.0f ? 1 : 0;
  }
  auto d = Dataset::FromMemory(std::move(x), std::move(labels), n, kInDim,
                               /*label_kind=*/1, /*label_dim=*/0);
  if (!d) std::abort();
  return std::move(*d);
}

/// A tiny training set and a held-out set drawn from one rule, at a
/// learning rate where the held-out loss dips and then climbs — the
/// small-corpus shape the issue describes.
Dataset TrainSet() {
  Dataset d = PortableSet(8, 101, 7);
  d.EnableShuffle(3);
  return d;
}
Dataset ValSet() { return PortableSet(96, 202, 7); }
std::vector<uint8_t> OverfitPlan() {
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.lr = 0.02f;
  return CompilePlan(config, 4);
}

}  // namespace best_state

TEST(UpdateEngineBest, PeriodicEvaluationChangesNoTrainingBits) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("last.ckpt");

  UpdateEngine plain;
  ASSERT_OK(plain.LoadFromMemory(plan.data(), plan.size()));
  Dataset d1 = TrainSet(), v1 = ValSet();
  TrainOptions popt = Quiet();
  popt.validation = &v1;
  popt.record_loss_curve = true;
  ASSERT_OK_AND_ASSIGN(auto untracked, plain.Train(d1, 24, popt));
  EXPECT_FALSE(untracked.best_tracked);
  const std::vector<uint8_t> last = Persistent(plain);

  UpdateEngine tracked;
  ASSERT_OK(tracked.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet(), v2 = ValSet();
  TrainOptions topt = Quiet();
  topt.validation = &v2;
  topt.record_loss_curve = true;
  topt.eval_every = 3;
  topt.checkpoint_path = ckpt;
  topt.checkpoint_every = 24;  // the last state, saved before the restore
  ASSERT_OK_AND_ASSIGN(auto best, tracked.Train(d2, 24, topt));
  EXPECT_TRUE(best.best_tracked);
  EXPECT_EQ(best.eval_every, 3u);
  EXPECT_EQ(best.evaluations, 7u);  // steps 3..21; 24 is the bracket
  ASSERT_EQ(best.loss_curve.size(), untracked.loss_curve.size());
  for (size_t i = 0; i < best.loss_curve.size(); ++i)
    EXPECT_EQ(best.loss_curve[i], untracked.loss_curve[i]);
  EXPECT_EQ(best.val_initial_loss, untracked.val_initial_loss);
  EXPECT_EQ(best.val_last_loss, untracked.val_final_loss);
  // The endpoint the tracked run reached is the untracked run's, byte for
  // byte: the checkpoint written at step 24 holds it.
  UpdateEngine peek;
  ASSERT_OK(peek.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK(peek.LoadCheckpoint(ckpt));
  EXPECT_TRUE(Persistent(peek) == last);
}

TEST(UpdateEngineBest, CommitsTheBestEvaluatedStateNotTheLast) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  const uint64_t steps = 11;

  // The oracle: the held-out loss of every state from step 0 on, from an
  // untracked run stepped one at a time (each Train call evaluates its
  // endpoint).
  std::vector<float> curve;
  {
    UpdateEngine e;
    ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = TrainSet(), v = ValSet();
    TrainOptions o = Quiet();
    o.validation = &v;
    for (uint64_t s = 0; s < steps; ++s) {
      ASSERT_OK_AND_ASSIGN(auto r, e.Train(d, 1, o));
      if (s == 0) curve.push_back(r.val_initial_loss);
      curve.push_back(r.val_final_loss);
    }
  }
  size_t best_step = 0;
  for (size_t i = 1; i < curve.size(); ++i)
    if (curve[i] < curve[best_step]) best_step = i;
  // The scenario the issue describes: the endpoint is past the minimum,
  // yet still below step 0 — the old gate committed it.
  ASSERT_GT(best_step, 0u);
  ASSERT_LT(best_step, steps);
  ASSERT_LT(curve[best_step], curve.back());
  ASSERT_LT(curve.back(), curve[0]);

  UpdateEngine tracked;
  ASSERT_OK(tracked.LoadFromMemory(plan.data(), plan.size()));
  Dataset d = TrainSet(), v = ValSet();
  TrainOptions o = Quiet();
  o.validation = &v;
  o.eval_every = 1;
  ASSERT_OK_AND_ASSIGN(auto report, tracked.Train(d, steps, o));
  EXPECT_EQ(report.steps, steps);
  EXPECT_EQ(report.best_step, best_step);
  EXPECT_EQ(report.val_final_loss, curve[best_step]);
  EXPECT_EQ(report.val_last_loss, curve.back());
  EXPECT_TRUE(report.improved());
  EXPECT_LT(report.val_final_loss, report.val_last_loss);

  // What the arena holds is the state of step best_step, bit for bit: a
  // fresh run of exactly that many steps produces it.
  UpdateEngine fresh;
  ASSERT_OK(fresh.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet();
  ASSERT_OK(fresh.Train(d2, best_step, Quiet()));
  EXPECT_TRUE(Persistent(tracked) == Persistent(fresh));
  // And the step counter still says where the run ended.
  EXPECT_EQ(tracked.step(), steps);
}

TEST(UpdateEngineBest,
     ARunCutOnTheCadenceCommitsWhatTheUninterruptedRunCommits) {
  // Review 2026-12-21 (S08a-1). A call's last step was left to the
  // bracketing evaluation, which runs after that step's checkpoint is on
  // disk: the file carried the gate as of the evaluation before, and a run
  // continued from it never learned the score of the state it starts from.
  // Cut where that state is the run's best, the continuation could not hold
  // a later state to it and committed a worse one. A cut on the evaluation
  // cadence must not show: each one commits the uninterrupted run's state.
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  constexpr uint64_t kSteps = 12, kEvery = 2;

  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  Dataset d1 = TrainSet(), v1 = ValSet();
  TrainOptions o = Quiet();
  o.validation = &v1;
  o.eval_every = kEvery;
  ASSERT_OK_AND_ASSIGN(const auto whole, straight.Train(d1, kSteps, o));
  // The fixture's point: the best state is one a cut can land on, and not
  // the last — so a cut there has later, worse states to mistake for it.
  ASSERT_TRUE(whole.best_step >= kEvery && whole.best_step < kSteps);
  ASSERT_EQ(whole.best_step % kEvery, uint64_t{0});
  const std::vector<uint8_t> want = Persistent(straight);

  for (uint64_t cut = kEvery; cut < kSteps; cut += kEvery) {
    const std::string ckpt = tmp.File("cut" + std::to_string(cut) + ".ckpt");
    {
      UpdateEngine first;
      ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
      Dataset d2 = TrainSet(), v2 = ValSet();
      TrainOptions leg1 = o;
      leg1.validation = &v2;
      leg1.horizon_steps = kSteps;  // the first `cut` steps of the 12
      leg1.checkpoint_path = ckpt;
      leg1.checkpoint_every = kEvery;
      ASSERT_OK(first.Train(d2, cut, leg1));
    }
    UpdateEngine resumed;
    ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
    Dataset d3 = TrainSet(), v3 = ValSet();
    TrainOptions leg2 = o;
    leg2.validation = &v3;
    leg2.checkpoint_path = ckpt;
    leg2.resume = true;
    ASSERT_OK_AND_ASSIGN(const auto rest, resumed.Train(d3, 0, leg2));
    std::printf("  cut at %2llu: best step %llu, validation loss %.9g\n",
                static_cast<unsigned long long>(cut),
                static_cast<unsigned long long>(rest.best_step),
                static_cast<double>(rest.val_final_loss));
    EXPECT_EQ(rest.best_step, whole.best_step);
    EXPECT_EQ(rest.val_final_loss, whole.val_final_loss);
    EXPECT_TRUE(Persistent(resumed) == want);
  }
}

TEST(UpdateEngineBest, ARunTrainedFurtherNeverCommitsWorseThanItsFirstLeg) {
  // The runner's flow for training on: `--steps 6`, then `--resume --steps
  // 6` for six more. The first leg commits the best state it evaluated; the
  // second starts from the first's last state with the first's verdicts,
  // so what it commits scores no worse. Before, the second leg had not
  // heard of step 6's score and committed step 8's over it.
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  TrainOptions o = Quiet();
  o.eval_every = 2;
  o.checkpoint_path = tmp.File("further.ckpt");
  o.checkpoint_every = 2;

  seeml::update_rt::TrainReport head;
  std::vector<uint8_t> first_commit;
  {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = TrainSet(), v = ValSet();
    TrainOptions leg1 = o;
    leg1.validation = &v;
    ASSERT_OK_AND_ASSIGN(head, first.Train(d, 6, leg1));
    first_commit = Persistent(first);
  }
  // The fixture's point: the first leg's best is its last step.
  ASSERT_EQ(head.best_step, uint64_t{6});

  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  Dataset d = TrainSet(), v = ValSet();
  TrainOptions leg2 = o;
  leg2.validation = &v;
  leg2.resume = true;
  ASSERT_OK_AND_ASSIGN(const auto rest, resumed.Train(d, 6, leg2));
  EXPECT_EQ(rest.resumed_step, uint64_t{6});
  EXPECT_LE(rest.val_final_loss, head.val_final_loss);
  if (rest.val_final_loss == head.val_final_loss) {
    EXPECT_EQ(rest.best_step, head.best_step);
    EXPECT_TRUE(Persistent(resumed) == first_commit);
  }
}

TEST(UpdateEngineBest, ResumeKeepsTheSourceModelScoreAndTheBest) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("best.ckpt");

  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  Dataset d1 = TrainSet(), v1 = ValSet();
  TrainOptions o = Quiet();
  o.validation = &v1;
  o.eval_every = 2;
  ASSERT_OK_AND_ASSIGN(auto whole, straight.Train(d1, 11, o));
  // The best comes after the interruption below, at an even step: a
  // resume that keyed the cadence on its own step count (evaluating at 5,
  // 7, 9 instead of 4, 6, 8, 10) would keep a different best (#124 CI).
  ASSERT_GT(whole.best_step, 3u);
  const std::vector<uint8_t> want = Persistent(straight);

  UpdateEngine first;
  ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet(), v2 = ValSet();
  TrainOptions cut = o;
  cut.validation = &v2;
  cut.checkpoint_path = ckpt;
  cut.checkpoint_every = 1;
  uint64_t polls = 0;
  cut.should_stop = [&] { return polls++ == 3; };
  ASSERT_OK_AND_ASSIGN(auto head, first.Train(d2, 11, cut));
  EXPECT_TRUE(head.stopped_early);
  EXPECT_EQ(first.step(), 3u);

  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  Dataset d3 = TrainSet(), v3 = ValSet();
  TrainOptions ropt = o;
  ropt.validation = &v3;
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;
  ASSERT_OK_AND_ASSIGN(auto rest, resumed.Train(d3, 0, ropt));
  EXPECT_EQ(rest.steps, 8u);
  // The gate's "before" is still the source model's score, not the
  // resumed adapter's; the best and the committed bytes are the whole
  // run's.
  EXPECT_EQ(rest.val_initial_loss, whole.val_initial_loss);
  EXPECT_EQ(rest.best_step, whole.best_step);
  EXPECT_EQ(rest.val_final_loss, whole.val_final_loss);
  EXPECT_EQ(rest.val_last_loss, whole.val_last_loss);
  EXPECT_TRUE(Persistent(resumed) == want);
}

TEST(UpdateEngineBest, AResumedStartIsScoredAsItselfNotAsTheSource) {
  // The first run evaluates but does not track (eval_every 0), so its
  // checkpoint carries the source model's score and no best state. It is
  // interrupted at step 7 — this corpus's best — and the resume tracks.
  // Every later state is worse than step 7 yet better than the source, so
  // a resume that labelled its starting segment with the SOURCE score
  // would let step 8 displace it (ultrareview on #125). The start must be
  // scored as itself, and what the run reports must be what it holds.
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("untracked.ckpt");
  UpdateEngine first;
  ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
  Dataset d1 = TrainSet(), v1 = ValSet();
  TrainOptions cut = Quiet();
  cut.validation = &v1;
  cut.checkpoint_path = ckpt;
  cut.checkpoint_every = 1;
  uint64_t polls = 0;
  cut.should_stop = [&] { return polls++ == 7; };
  ASSERT_OK_AND_ASSIGN(auto head, first.Train(d1, 11, cut));
  ASSERT_TRUE(head.stopped_early);
  ASSERT_FALSE(head.best_tracked);
  ASSERT_EQ(first.step(), 7u);

  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet(), v2 = ValSet();
  TrainOptions ropt = Quiet();
  ropt.validation = &v2;
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;
  ropt.eval_every = 1;
  ASSERT_OK_AND_ASSIGN(auto rest, resumed.Train(d2, 0, ropt));
  EXPECT_EQ(rest.steps, 4u);
  EXPECT_EQ(rest.val_initial_loss, head.val_initial_loss);  // the source's
  EXPECT_EQ(rest.best_step, 7u);
  EXPECT_LT(rest.val_final_loss, rest.val_last_loss);
  // The reported score is the held state's score.
  Dataset v3 = ValSet();
  ASSERT_OK_AND_ASSIGN(float held, resumed.Evaluate(v3));
  EXPECT_EQ(held, rest.val_final_loss);
  // And the held state is step 7's, byte for byte.
  UpdateEngine fresh;
  ASSERT_OK(fresh.LoadFromMemory(plan.data(), plan.size()));
  Dataset d3 = TrainSet();
  ASSERT_OK(fresh.Train(d3, 7, Quiet()));
  EXPECT_TRUE(Persistent(resumed) == Persistent(fresh));
}

TEST(UpdateEngineBest, TheReportCountsWhatItsCheckpointsCost) {
  // CR4 #145: the storage role's screen line — the run's periodic
  // checkpoints, and the bytes and fsyncs they cost. Without a validation
  // set no best-state copy rides along, so every checkpoint is the same
  // file and the total is the count times the file the last one left.
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("cost.ckpt");
  UpdateEngine e;
  ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
  Dataset d = TrainSet();
  TrainOptions o = Quiet();
  o.checkpoint_path = ckpt;
  o.checkpoint_every = 4;
  ASSERT_OK_AND_ASSIGN(seeml::update_rt::TrainReport report, e.Train(d, 8, o));
  EXPECT_EQ(report.checkpoints, uint64_t{2});
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> file,
                       seeml::update_rt::ReadFileBytes(ckpt));
  EXPECT_EQ(report.checkpoint_bytes, 2 * uint64_t{file.size()});
  EXPECT_GE(report.checkpoint_fsyncs, uint64_t{2});
  EXPECT_LE(report.checkpoint_fsyncs, uint64_t{4});
  // A run that saves none reports none.
  UpdateEngine quiet;
  ASSERT_OK(quiet.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet();
  ASSERT_OK_AND_ASSIGN(seeml::update_rt::TrainReport none,
                       quiet.Train(d2, 8, Quiet()));
  EXPECT_EQ(none.checkpoints, uint64_t{0});
  EXPECT_EQ(none.checkpoint_bytes, uint64_t{0});
}

TEST(UpdateEngineBest, KeptCheckpointsAreTheRunsTrajectory) {
  // keep_checkpoints: the run leaves the state of every period on disk, each
  // file a checkpoint like any other. The run is the one that keeps none,
  // bit for bit; the last kept file is the checkpoint itself; and a resume
  // from a kept one in mid-run ends on the same bytes.
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  // EXPECT_OK may return from the lambda: it fills `out` instead.
  const auto run = [&](const TrainOptions& options,
                       seeml::update_rt::TrainReport* report,
                       std::vector<uint8_t>* out) {
    UpdateEngine e;
    ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = TrainSet();
    auto r = e.Train(d, options.resume ? 0 : 8, options);
    ASSERT_OK(r);
    *report = *r;
    out->assign(e.arena(), e.arena() + e.header().persistent_size);
  };
  seeml::update_rt::TrainReport report;
  std::vector<uint8_t> plain, kept, resumed;
  TrainOptions o = Quiet();
  o.checkpoint_path = tmp.File("plain.ckpt");
  o.checkpoint_every = 2;
  run(o, &report, &plain);
  EXPECT_EQ(report.checkpoints, uint64_t{4});
  EXPECT_FALSE(
      seeml::update_rt::CheckpointExists(o.checkpoint_path + ".step-2"));
  o.checkpoint_path = tmp.File("kept.ckpt");
  o.keep_checkpoints = true;
  run(o, &report, &kept);
  EXPECT_EQ(report.checkpoints, uint64_t{8});  // two files a period
  ASSERT_FALSE(plain.empty());
  EXPECT_TRUE(kept == plain);
  for (uint64_t step = 2; step <= 8; step += 2) {
    const std::string file =
        o.checkpoint_path + ".step-" + std::to_string(step);
    ASSERT_OK_AND_ASSIGN(seeml::update_rt::CheckpointRecord record,
                         seeml::update_rt::PeekCheckpointRecord(file));
    EXPECT_EQ(record.step, step);
  }
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> last,
                       seeml::update_rt::ReadFileBytes(o.checkpoint_path));
  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> copy,
      seeml::update_rt::ReadFileBytes(o.checkpoint_path + ".step-8"));
  EXPECT_TRUE(last == copy);
  TrainOptions from = Quiet();
  from.checkpoint_path = o.checkpoint_path + ".step-4";
  from.resume = true;
  run(from, &report, &resumed);
  EXPECT_EQ(report.steps, uint64_t{4});
  EXPECT_TRUE(resumed == plain);
  // A second fresh run is refused where these stand, and leaves them as
  // they were; the run itself, resumed, goes on among its own.
  UpdateEngine again;
  ASSERT_OK(again.LoadFromMemory(plan.data(), plan.size()));
  Dataset same = TrainSet();
  EXPECT_ERROR_CONTAINS(again.Train(same, 8, o), "of an earlier run");
  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> untouched,
      seeml::update_rt::ReadFileBytes(o.checkpoint_path + ".step-8"));
  EXPECT_TRUE(untouched == copy);
  TrainOptions further = o;
  further.resume = true;
  ASSERT_OK(again.Train(same, 2, further));
  EXPECT_TRUE(seeml::update_rt::KeptCheckpointSteps(o.checkpoint_path) ==
              (std::vector<uint64_t>{2, 4, 6, 8, 10}));
  // So does a further Train of one engine, which goes on from its own step
  // (over the same data; over another corpus it is another run).
  UpdateEngine twice;
  ASSERT_OK(twice.LoadFromMemory(plan.data(), plan.size()));
  Dataset served = TrainSet();
  TrainOptions in_process = o;
  in_process.checkpoint_path = tmp.File("twice.ckpt");
  ASSERT_OK(twice.Train(served, 4, in_process));
  ASSERT_OK(twice.Train(served, 2, in_process));
  EXPECT_TRUE(
      seeml::update_rt::KeptCheckpointSteps(in_process.checkpoint_path) ==
      (std::vector<uint64_t>{2, 4, 6}));
  Dataset reshuffled = TrainSet();
  reshuffled.EnableShuffle(99);
  EXPECT_ERROR_CONTAINS(twice.Train(reshuffled, 2, in_process),
                        "of an earlier run");
  // A kill between a period's two writes leaves one copy ahead of the
  // checkpoint, or ahead of none in the first period. A resume that finishes
  // the run goes on and writes the same bytes again; a stretched schedule
  // would leave the copies past its start beside its own, and another run's
  // files are refused wherever they stand. A refusal touches no file and
  // leaves the engine as it was.
  const std::string run_kept = tmp.File("kept.ckpt");
  const auto bytes_of = [](const std::string& file) {
    auto bytes = seeml::update_rt::ReadFileBytes(file);
    return bytes ? *bytes : std::vector<uint8_t>{};
  };
  const auto stage = [&](const std::string& to, uint64_t main,
                         std::initializer_list<uint64_t> steps) {
    namespace fs = std::filesystem;
    if (main != 0)
      fs::copy_file(run_kept + ".step-" + std::to_string(main), to);
    for (uint64_t step : steps)
      fs::copy_file(run_kept + ".step-" + std::to_string(step),
                    to + ".step-" + std::to_string(step));
  };
  const auto resume_at = [&](const std::string& path, uint64_t steps,
                             uint64_t seed = 3) {  // 3: TrainSet's
    UpdateEngine e;
    if (auto r = e.LoadFromMemory(plan.data(), plan.size()); !r)
      return std::expected<uint64_t, std::string>(std::unexpected(r.error()));
    Dataset d = PortableSet(8, 101, 7);
    d.EnableShuffle(seed);
    const std::vector<uint8_t> before(e.arena(),
                                      e.arena() + e.header().persistent_size);
    TrainOptions options = Quiet();
    options.checkpoint_path = path;
    options.checkpoint_every = 2;
    options.keep_checkpoints = true;
    options.resume = true;
    auto r = e.Train(d, steps, options);
    if (!r) {
      // An EXPECT may return from the lambda: the error carries the verdict.
      const bool untouched =
          e.step() == 0 && std::equal(before.begin(), before.end(), e.arena());
      return std::expected<uint64_t, std::string>(std::unexpected(
          untouched ? r.error() : "the refusal changed the engine"));
    }
    return std::expected<uint64_t, std::string>(r->steps);
  };
  stage(tmp.File("mid"), 4, {2, 4, 6});
  EXPECT_ERROR_CONTAINS(resume_at(tmp.File("mid"), 2), "of an earlier run");
  EXPECT_TRUE(bytes_of(tmp.File("mid.step-6")) ==
              bytes_of(run_kept + ".step-6"));
  ASSERT_OK_AND_ASSIGN(uint64_t finished, resume_at(tmp.File("mid"), 0));
  EXPECT_EQ(finished, uint64_t{4});
  for (const char* step : {".step-6", ".step-8"})
    EXPECT_TRUE(bytes_of(tmp.File("mid") + step) == bytes_of(run_kept + step));
  stage(tmp.File("first"), 0, {2});
  EXPECT_ERROR_CONTAINS(resume_at(tmp.File("first"), 4), "of an earlier run");
  ASSERT_OK_AND_ASSIGN(uint64_t whole, resume_at(tmp.File("first"), 8));
  EXPECT_EQ(whole, uint64_t{8});
  for (const char* step : {".step-2", ".step-8"})
    EXPECT_TRUE(bytes_of(tmp.File("first") + step) ==
                bytes_of(run_kept + step));
  stage(tmp.File("foreign"), 0, {2});
  EXPECT_ERROR_CONTAINS(resume_at(tmp.File("foreign"), 8, 99),
                        "of an earlier run");
  // The kept copy lands before the checkpoint a resume starts from: where
  // the second write fails (here a directory is in its place), the copy of
  // that step is already there, and no resume can pass a step it lacks.
  UpdateEngine cut;
  ASSERT_OK(cut.LoadFromMemory(plan.data(), plan.size()));
  Dataset d = TrainSet();
  o.checkpoint_path = tmp.File("blocked.ckpt");
  ASSERT_TRUE(std::filesystem::create_directory(o.checkpoint_path));
  EXPECT_FALSE(cut.Train(d, 8, o).has_value());
  ASSERT_OK_AND_ASSIGN(
      seeml::update_rt::CheckpointRecord landed,
      seeml::update_rt::PeekCheckpointRecord(o.checkpoint_path + ".step-2"));
  EXPECT_EQ(landed.step, uint64_t{2});
  EXPECT_FALSE(
      seeml::update_rt::CheckpointExists(o.checkpoint_path + ".step-4"));
}

TEST(UpdateEngineBest, ResumeRefusesADifferentSeedOrSplit) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("bound.ckpt");
  {
    UpdateEngine e;
    ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = TrainSet(), v = ValSet();
    TrainOptions o = Quiet();
    o.validation = &v;
    o.checkpoint_path = ckpt;
    o.checkpoint_every = 4;
    ASSERT_OK(e.Train(d, 8, o));
  }
  TrainOptions ropt = Quiet();
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;

  // Another shuffle seed.
  UpdateEngine seed;
  ASSERT_OK(seed.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset d1, MakeClassificationData(8, kInDim, 21));
  d1.EnableShuffle(4);
  Dataset v1 = ValSet();
  ropt.validation = &v1;
  EXPECT_ERROR_CONTAINS(seed.Train(d1, 0, ropt), "resume refused");

  // Another split: a validation set of a different size.
  UpdateEngine split;
  ASSERT_OK(split.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet();
  ASSERT_OK_AND_ASSIGN(Dataset v2, MakeClassificationData(40, kInDim, 21));
  ropt.validation = &v2;
  EXPECT_ERROR_CONTAINS(split.Train(d2, 0, ropt), "resume refused");

  // No validation set at all, where the run had one.
  UpdateEngine none;
  ASSERT_OK(none.LoadFromMemory(plan.data(), plan.size()));
  Dataset d3 = TrainSet();
  ropt.validation = nullptr;
  EXPECT_ERROR_CONTAINS(none.Train(d3, 0, ropt), "resume refused");

  // The driver's pre-check reads the same binding without touching state.
  ASSERT_OK_AND_ASSIGN(auto peek, seeml::update_rt::PeekCheckpointRecord(ckpt));
  EXPECT_TRUE(peek.has_binding);
  EXPECT_EQ(peek.train_samples, 8u);
  EXPECT_EQ(peek.val_samples, 96u);
  EXPECT_EQ(peek.shuffle_origin, TrainSet().shuffle_origin());
  EXPECT_NE(peek.shuffle_origin, d1.shuffle_origin());

  // The first run's seed and split resume.
  UpdateEngine ok;
  ASSERT_OK(ok.LoadFromMemory(plan.data(), plan.size()));
  Dataset d4 = TrainSet(), v4 = ValSet();
  ropt.validation = &v4;
  ASSERT_OK(ok.Train(d4, 0, ropt));
}

TEST(UpdateEngineBest, PatienceStopsARunThatStoppedImproving) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  UpdateEngine e;
  ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
  Dataset d = TrainSet(), v = ValSet();
  TrainOptions o = Quiet();
  o.validation = &v;
  o.eval_every = 1;
  o.patience = 3;
  ASSERT_OK_AND_ASSIGN(auto report, e.Train(d, 200, o));
  EXPECT_TRUE(report.stopped_by_patience);
  EXPECT_FALSE(report.stopped_early);
  EXPECT_LT(report.steps, 200u);
  EXPECT_EQ(report.patience, 3u);
  // Three evaluations past the best, none better: the run ends three
  // steps after the best state, which is what it holds.
  EXPECT_EQ(report.steps, report.best_step + 3);
  UpdateEngine fresh;
  ASSERT_OK(fresh.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet();
  ASSERT_OK(fresh.Train(d2, report.best_step, Quiet()));
  EXPECT_TRUE(Persistent(e) == Persistent(fresh));
}

// N12 (2026-11-16 review, D4): the checkpoint of the evaluation that spent
// the patience is written before the run stops, so it carries the spent
// patience. A process killed right after that write resumes from it, and
// must stop where the uninterrupted run stopped — not train on to its next
// evaluation, where it could adopt a best state that run never saw.
TEST(UpdateEngineBest, AResumeWithSpentPatienceStopsWhereTheRunStopped) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("patience.ckpt");

  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  Dataset d1 = TrainSet(), v1 = ValSet();
  TrainOptions o = Quiet();
  o.validation = &v1;
  o.eval_every = 1;
  o.patience = 3;
  o.checkpoint_path = ckpt;
  o.checkpoint_every = 1;
  ASSERT_OK_AND_ASSIGN(auto whole, straight.Train(d1, 200, o));
  ASSERT_TRUE(whole.stopped_by_patience);
  ASSERT_LT(whole.steps, 200u);
  const std::vector<uint8_t> want = Persistent(straight);

  // The last checkpoint is the stopping step's: the state a kill right
  // after its write leaves behind.
  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet(), v2 = ValSet();
  TrainOptions ropt = o;
  ropt.validation = &v2;
  ropt.checkpoint_every = 0;
  ropt.resume = true;
  ASSERT_OK_AND_ASSIGN(auto rest, resumed.Train(d2, 0, ropt));
  EXPECT_EQ(rest.steps, 0u);
  EXPECT_TRUE(rest.stopped_by_patience);
  EXPECT_EQ(resumed.step(), whole.steps);
  EXPECT_EQ(rest.best_step, whole.best_step);
  EXPECT_EQ(rest.val_final_loss, whole.val_final_loss);
  EXPECT_EQ(rest.val_last_loss, whole.val_last_loss);
  EXPECT_TRUE(Persistent(resumed) == want);
}

// Review 2026-12-21 (S08a-1), the patience half. A first leg that ENDS on
// the evaluation that spends the patience used to leave that evaluation to
// the bracket, which counts no staleness: its checkpoint said the patience
// was not spent, and a continuation trained on to its next evaluation,
// where it could adopt a best state the uninterrupted run never saw. The
// leg's last step is observed inside the loop now, so its checkpoint carries
// the spent patience and the continuation trains nothing — the uninterrupted
// run's end. The leg's own report still says it ran the steps it was asked.
TEST(UpdateEngineBest,
     ALegEndingOnTheEvaluationThatSpendsThePatienceLeavesItSpent) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("spent.ckpt");
  constexpr uint64_t kHorizon = 200;

  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  Dataset d1 = TrainSet(), v1 = ValSet();
  TrainOptions o = Quiet();
  o.validation = &v1;
  o.eval_every = 1;
  o.patience = 3;
  ASSERT_OK_AND_ASSIGN(auto whole, straight.Train(d1, kHorizon, o));
  ASSERT_TRUE(whole.stopped_by_patience);
  ASSERT_LT(whole.steps, kHorizon);
  const std::vector<uint8_t> want = Persistent(straight);

  // The first leg: exactly the steps the uninterrupted run took, of the
  // same 200-step run.
  {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
    Dataset d2 = TrainSet(), v2 = ValSet();
    TrainOptions leg1 = o;
    leg1.validation = &v2;
    leg1.horizon_steps = kHorizon;
    leg1.checkpoint_path = ckpt;
    leg1.checkpoint_every = 1;
    ASSERT_OK_AND_ASSIGN(auto head, first.Train(d2, whole.steps, leg1));
    EXPECT_EQ(head.steps, whole.steps);
    EXPECT_FALSE(head.stopped_by_patience);
    EXPECT_EQ(head.best_step, whole.best_step);
    EXPECT_TRUE(Persistent(first) == want);
  }

  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  Dataset d3 = TrainSet(), v3 = ValSet();
  TrainOptions leg2 = o;
  leg2.validation = &v3;
  leg2.checkpoint_path = ckpt;
  leg2.resume = true;
  ASSERT_OK_AND_ASSIGN(auto rest, resumed.Train(d3, 0, leg2));
  EXPECT_EQ(rest.steps, 0u);
  EXPECT_TRUE(rest.stopped_by_patience);
  EXPECT_EQ(resumed.step(), whole.steps);
  EXPECT_EQ(rest.best_step, whole.best_step);
  EXPECT_EQ(rest.val_final_loss, whole.val_final_loss);
  EXPECT_TRUE(Persistent(resumed) == want);
}

// #202 item 1: a stop (the host's SIGINT/SIGTERM) leaves a checkpoint of the
// state it stopped at — written inside the loop, before the bracketing
// evaluation could snapshot or restore a best — so the resume finishes the
// run the uninterrupted one ran. The stop lands on an odd step: no periodic
// evaluation (every 2) and no periodic checkpoint (none requested) covers
// it, so the stop's own checkpoint is the only one there is.
TEST(UpdateEngineBest, AStopLeavesACheckpointTheResumeFinishesFrom) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("stop.ckpt");

  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  Dataset d1 = TrainSet(), v1 = ValSet();
  TrainOptions o = Quiet();
  o.validation = &v1;
  o.eval_every = 2;
  ASSERT_OK_AND_ASSIGN(auto whole, straight.Train(d1, 12, o));
  const std::vector<uint8_t> want = Persistent(straight);

  UpdateEngine first;
  ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet(), v2 = ValSet();
  TrainOptions cut = o;
  cut.validation = &v2;
  cut.checkpoint_path = ckpt;
  cut.checkpoint_every = 0;
  uint64_t polls = 0;
  cut.should_stop = [&] { return polls++ == 5; };
  ASSERT_OK_AND_ASSIGN(auto head, first.Train(d2, 12, cut));
  EXPECT_TRUE(head.stopped_early);
  EXPECT_EQ(head.steps, 5u);
  EXPECT_EQ(head.checkpoints, 1u);  // the stop's own
  EXPECT_GT(head.checkpoint_bytes, 0u);
  ASSERT_TRUE(std::filesystem::exists(ckpt));

  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  Dataset d3 = TrainSet(), v3 = ValSet();
  TrainOptions ropt = o;
  ropt.validation = &v3;
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;
  ASSERT_OK_AND_ASSIGN(auto rest, resumed.Train(d3, 0, ropt));
  EXPECT_EQ(rest.steps, 7u);
  EXPECT_EQ(rest.val_initial_loss, whole.val_initial_loss);
  EXPECT_EQ(rest.best_step, whole.best_step);
  EXPECT_EQ(rest.val_final_loss, whole.val_final_loss);
  EXPECT_EQ(rest.val_last_loss, whole.val_last_loss);
  EXPECT_TRUE(Persistent(resumed) == want);
}

// A stop that lands on a periodic checkpoint's step writes no second one.
TEST(UpdateEngineBest, AStopOnACheckpointStepWritesNoSecond) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  UpdateEngine e;
  ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
  Dataset d = TrainSet();
  TrainOptions o = Quiet();
  o.checkpoint_path = tmp.File("stop.ckpt");
  o.checkpoint_every = 2;
  uint64_t polls = 0;
  o.should_stop = [&] { return polls++ == 4; };
  ASSERT_OK_AND_ASSIGN(auto r, e.Train(d, 12, o));
  EXPECT_TRUE(r.stopped_early);
  EXPECT_EQ(r.steps, 4u);
  EXPECT_EQ(r.checkpoints, 2u);  // steps 2 and 4, nothing extra at the stop
}

TEST(UpdateEngineBest, AutoEvaluatesEveryTenthOfTheRun) {
  using namespace best_state;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  UpdateEngine e;
  ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
  Dataset d = TrainSet(), v = ValSet();
  TrainOptions o = Quiet();
  o.validation = &v;
  o.eval_every = TrainOptions::kEvalEveryAuto;
  ASSERT_OK_AND_ASSIGN(auto report, e.Train(d, 25, o));
  EXPECT_EQ(report.eval_every, 2u);    // 25 / 10
  EXPECT_EQ(report.evaluations, 12u);  // steps 2..24
  // Without a validation set there is nothing to evaluate: no tracking.
  UpdateEngine bare;
  ASSERT_OK(bare.LoadFromMemory(plan.data(), plan.size()));
  Dataset d2 = TrainSet();
  o.validation = nullptr;
  ASSERT_OK_AND_ASSIGN(auto none, bare.Train(d2, 25, o));
  EXPECT_FALSE(none.best_tracked);
  EXPECT_EQ(none.eval_every, 0u);
}

TEST(UpdateEngineTrain, StepSecondsTimeTheStepsAlone) {
  // S0 #146: the runtime screen's measured step is step_seconds ÷ steps —
  // the steps themselves, not the evaluations around and between them.
  auto plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_TRUE(!plan.empty());
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(plan.data(), plan.size()));
  ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(64, kInDim, 7));
  ASSERT_OK_AND_ASSIGN(Dataset val, MakeClassificationData(32, kInDim, 8));
  TrainOptions options = Quiet();
  options.validation = &val;
  options.eval_every = 2;
  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_OK_AND_ASSIGN(auto report, engine.Train(data, 10, options));
  const double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  EXPECT_EQ(report.steps, 10u);
  EXPECT_TRUE(report.step_seconds > 0.0);
  EXPECT_TRUE(report.eval_seconds > 0.0);
  EXPECT_TRUE(report.step_seconds + report.eval_seconds <= wall);
}

// =============================================================================
// The checkpoint is an input (CR4 #221): the header hashed and bounded, the
// run's corpus bound, the gate's losses re-measured, the train-loss windows
// carried, and --resume strict.
// =============================================================================

namespace ckpt_input {

using seeml::update_rt::CkptHeader;
using seeml::update_rt::CkptHeaderV4Tail;
using seeml::update_rt::CkptHeaderV5Tail;
using seeml::update_rt::CkptHeaderV6Tail;
using seeml::update_rt::kCkptHeaderBytes;

constexpr size_t kV5At = sizeof(CkptHeader) + sizeof(CkptHeaderV4Tail);
constexpr size_t kV6At = kV5At + sizeof(CkptHeaderV5Tail);
constexpr size_t kStepAt = offsetof(CkptHeader, step);
constexpr size_t kVersionAt = offsetof(CkptHeader, version);
constexpr size_t kValInitialAt =
    kV5At + offsetof(CkptHeaderV5Tail, val_initial_loss_bits);
constexpr size_t kBestLossAt =
    kV5At + offsetof(CkptHeaderV5Tail, best_loss_bits);
constexpr size_t kHeaderHashAt =
    kV6At + offsetof(CkptHeaderV6Tail, header_hash);

std::vector<uint8_t> ReadAll(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
}

void WriteAll(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream(path, std::ios::binary | std::ios::trunc)
      .write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
}

/// Recomputes the header's integrity hash after a deliberate rewrite: a
/// forgery the hash cannot see, so what refuses it is a bound or the
/// re-measurement (the hash is integrity, not authenticity — no key).
void Reseal(std::vector<uint8_t>& raw) {
  std::memset(raw.data() + kHeaderHashAt, 0, 8);
  const uint64_t h = ContentHash64(raw.data(), kCkptHeaderBytes);
  std::memcpy(raw.data() + kHeaderHashAt, &h, 8);
}

template <class T>
std::vector<uint8_t> Forged(std::vector<uint8_t> raw, size_t at, T value) {
  std::memcpy(raw.data() + at, &value, sizeof(value));
  Reseal(raw);
  return raw;
}

size_t FilesIn(const std::string& dir) {
  size_t n = 0;
  for (auto it = std::filesystem::directory_iterator(dir);
       it != std::filesystem::directory_iterator(); ++it)
    ++n;
  return n;
}

Dataset Shuffled(uint64_t content_hash = 0) {
  auto d = MakeClassificationData(64, kInDim, 9);
  if (!d) std::abort();
  if (content_hash) d->set_content_hash(content_hash);
  d->EnableShuffle(5);
  return std::move(*d);
}

}  // namespace ckpt_input

TEST(UpdateEngineCheckpointInput, AForgedGateLossIsRemeasuredAndRefused) {
  // Reproduction 1 of #221: one forged float in the header flipped the gate.
  // Resealed, the hash cannot see it — the re-measurement does: the source
  // model's loss and the best state's are scored again, through the path a
  // fresh run's first evaluation takes, and must be the stored bits.
  using namespace best_state;
  using namespace ckpt_input;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("gate.ckpt");
  TrainOptions o = Quiet();
  o.eval_every = 2;
  {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = TrainSet(), v = ValSet();
    TrainOptions cut = o;
    cut.validation = &v;
    cut.checkpoint_path = ckpt;
    cut.checkpoint_every = 1;
    uint64_t polls = 0;
    cut.should_stop = [&] { return polls++ == 3; };
    ASSERT_OK(first.Train(d, 11, cut));
  }
  const std::vector<uint8_t> honest = ReadAll(ckpt);
  bool untouched = false;
  auto resume = [&](const std::vector<uint8_t>& file)
      -> std::expected<seeml::update_rt::TrainReport, std::string> {
    untouched = false;
    WriteAll(ckpt, file);
    UpdateEngine e;
    if (auto r = e.LoadFromMemory(plan.data(), plan.size()); !r)
      return std::unexpected(r.error());
    const std::vector<uint8_t> before = Persistent(e);
    Dataset d = TrainSet(), v = ValSet();
    TrainOptions ropt = o;
    ropt.validation = &v;
    ropt.checkpoint_path = ckpt;
    ropt.checkpoint_every = 1;
    ropt.resume = true;
    auto r = e.Train(d, 0, ropt);
    // A refusal is the call's only effect: the engine and the file are as
    // they were.
    if (!r)
      untouched =
          e.step() == 0 && Persistent(e) == before && ReadAll(ckpt) == file;
    return r;
  };
  const auto forged_source = resume(Forged(honest, kValInitialAt, 1.0e6f));
  ASSERT_FALSE(forged_source.has_value());
  EXPECT_TRUE(untouched);
  EXPECT_STR_CONTAINS(forged_source.error(), "field 'val_initial_loss'");
  EXPECT_STR_CONTAINS(forged_source.error(), "re-measured");
  const auto forged_best = resume(Forged(honest, kBestLossAt, 1.0e-6f));
  ASSERT_FALSE(forged_best.has_value());
  EXPECT_TRUE(untouched);
  EXPECT_STR_CONTAINS(forged_best.error(), "field 'best_loss'");
  // The honest file resumes, re-measuring both — no tolerance needed: the
  // bits are the stored ones.
  ASSERT_OK_AND_ASSIGN(auto rest, resume(honest));
  EXPECT_EQ(rest.resumed_step, 3u);
  EXPECT_EQ(rest.resume_evaluations, 2u);
}

TEST(UpdateEngineCheckpointInput, AChangedStepIsRefusedByItsBounds) {
  // Reproduction 1 of #221, the step: a changed step loaded silently and
  // trained at the wrong feeder position and schedule. Unsealed, the
  // header hash refuses it; resealed, the bounds the other fields set do.
  using namespace best_state;
  using namespace ckpt_input;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("step.ckpt");
  {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = TrainSet(), v = ValSet();
    TrainOptions cut = Quiet();
    cut.validation = &v;
    cut.eval_every = 2;
    cut.checkpoint_path = ckpt;
    cut.checkpoint_every = 1;
    uint64_t polls = 0;
    cut.should_stop = [&] { return polls++ == 3; };
    ASSERT_OK(first.Train(d, 11, cut));
  }
  const std::vector<uint8_t> honest = ReadAll(ckpt);
  auto refused = [&](const std::vector<uint8_t>& file) {
    WriteAll(ckpt, file);
    UpdateEngine e;
    if (!e.LoadFromMemory(plan.data(), plan.size())) return std::string();
    Dataset d = TrainSet(), v = ValSet();
    TrainOptions ropt = Quiet();
    ropt.validation = &v;
    ropt.eval_every = 2;
    ropt.checkpoint_path = ckpt;
    ropt.resume = true;
    auto r = e.Train(d, 0, ropt);
    if (ReadAll(ckpt) != file) return std::string("the file changed");
    return r ? std::string("resumed") : r.error();
  };
  std::vector<uint8_t> unsealed = honest;
  unsealed[kStepAt] ^= 0x01;
  EXPECT_STR_CONTAINS(refused(unsealed), "integrity hash");
  // Step 2: the best state (step 2) has a payload of its own, which a best
  // at the main payload's step never carries. Step 1: earlier than the best.
  EXPECT_STR_CONTAINS(refused(Forged(honest, kStepAt, uint64_t{2})),
                      "field 'best_step'");
  EXPECT_STR_CONTAINS(refused(Forged(honest, kStepAt, uint64_t{1})),
                      "field 'best_step'");
  // Past the run's horizon (11).
  EXPECT_STR_CONTAINS(refused(Forged(honest, kStepAt, uint64_t{12})),
                      "field 'step'");
}

TEST(UpdateEngineCheckpointInput, AnotherCorpusIsRefusedByName) {
  // Reproduction 2 of #221: corpus B with corpus A's record count resumed
  // A's checkpoint. Without a validation split nothing is re-measured, so
  // the corpus hash is the only thing that can tell them apart.
  using namespace ckpt_input;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("corpus.ckpt");
  {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
    Dataset a = Shuffled(0xA);
    TrainOptions cut = Quiet();
    cut.checkpoint_path = ckpt;
    cut.checkpoint_every = 1;
    uint64_t polls = 0;
    cut.should_stop = [&] { return polls++ == 4; };
    ASSERT_OK(first.Train(a, 20, cut));
  }
  const std::vector<uint8_t> file = ReadAll(ckpt);
  TrainOptions ropt = Quiet();
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;
  UpdateEngine e;
  ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
  Dataset b = Shuffled(0xB);
  EXPECT_ERROR_CONTAINS(e.Train(b, 0, ropt), "field 'corpus_hash'");
  EXPECT_EQ(e.step(), 0u);
  EXPECT_TRUE(ReadAll(ckpt) == file);
  Dataset a = Shuffled(0xA);
  ASSERT_OK_AND_ASSIGN(auto rest, e.Train(a, 0, ropt));
  EXPECT_EQ(rest.steps, 16u);
}

TEST(UpdateEngineCheckpointInput,
     WithoutASplitAResumeReachesTheWholeRunsVerdict) {
  // Reproduction 3 of #221: the train-loss windows were per call, so a
  // resume from the final checkpoint gated on "0 steps" and one from step
  // 190 of 200 on the last ten steps alone. The windows are the run's and
  // ride in every checkpoint: from ANY stop — inside the first window, in
  // the middle, inside the last, and the final checkpoint itself — the
  // resume's verdict and committed bytes are the uninterrupted run's.
  using namespace ckpt_input;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  constexpr uint64_t kSteps = 30;  // windows of 6
  UpdateEngine straight;
  ASSERT_OK(straight.LoadFromMemory(plan.data(), plan.size()));
  Dataset d0 = Shuffled();
  ASSERT_OK_AND_ASSIGN(auto whole, straight.Train(d0, kSteps, Quiet()));
  const std::vector<uint8_t> want(
      straight.arena(), straight.arena() + straight.header().persistent_size);
  // Not vacuous: the run's two windows differ, so a resume that gated on
  // the wrong window would disagree. (Whether 30 steps inside the default
  // warmup IMPROVE the loss is the platform's libm's to say — on Linux
  // they did not; the property here is agreement, either way.)
  ASSERT_NE(std::bit_cast<uint32_t>(whole.initial_avg_loss),
            std::bit_cast<uint32_t>(whole.final_avg_loss));
  for (const uint64_t stop : {uint64_t{1}, uint64_t{4}, uint64_t{15},
                              uint64_t{27}, uint64_t{29}, kSteps}) {
    ScopedTempDir tmp;
    const std::string ckpt = tmp.File("w.ckpt");
    {
      UpdateEngine first;
      ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
      Dataset d = Shuffled();
      TrainOptions cut = Quiet();
      cut.checkpoint_path = ckpt;
      cut.checkpoint_every = 1;
      uint64_t polls = 0;
      cut.should_stop = [&] { return polls++ == stop; };
      ASSERT_OK(first.Train(d, kSteps, cut));
      ASSERT_EQ(first.step(), stop);
    }
    UpdateEngine resumed;
    ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = Shuffled();
    TrainOptions ropt = Quiet();
    ropt.checkpoint_path = ckpt;
    ropt.resume = true;
    ASSERT_OK_AND_ASSIGN(auto rest, resumed.Train(d, 0, ropt));
    EXPECT_EQ(rest.steps + stop, kSteps);
    EXPECT_EQ(std::bit_cast<uint32_t>(rest.initial_avg_loss),
              std::bit_cast<uint32_t>(whole.initial_avg_loss));
    EXPECT_EQ(std::bit_cast<uint32_t>(rest.final_avg_loss),
              std::bit_cast<uint32_t>(whole.final_avg_loss));
    for (const float margin : {0.0f, 0.1f, 0.5f, 0.9f})
      EXPECT_EQ(rest.ImprovedBy(margin), whole.ImprovedBy(margin));
    EXPECT_TRUE(std::equal(want.begin(), want.end(), resumed.arena()));
  }
}

TEST(UpdateEngineCheckpointInput, AStrictResumeRefusesAndLeavesTheFile) {
  // #221 item 4: a truncated, bit-flipped, foreign-plan or older-version
  // checkpoint under --resume was "no checkpoint resumed" and a fresh
  // full-budget run that then overwrote it. Each is now a refusal naming
  // its reason; the file is byte for byte what it was, no sidecar appears,
  // and the engine has not moved. (No file at all is still a fresh run.)
  using namespace ckpt_input;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  const std::vector<uint8_t> other_plan = CompilePlan(BaseConfig(kBatch), 2);
  ASSERT_FALSE(plan.empty());
  ASSERT_FALSE(other_plan.empty());
  ScopedTempDir tmp;
  const std::string good = tmp.File("good.ckpt");
  const std::string foreign = tmp.File("foreign.ckpt");
  for (const auto* p : {&plan, &other_plan}) {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(p->data(), p->size()));
    Dataset d = Shuffled();
    TrainOptions cut = Quiet();
    cut.checkpoint_path = p == &plan ? good : foreign;
    cut.checkpoint_every = 1;
    uint64_t polls = 0;
    cut.should_stop = [&] { return polls++ == 6; };
    ASSERT_OK(first.Train(d, 20, cut));
  }
  const std::vector<uint8_t> raw = ReadAll(good);
  // A whole checkpoint is past its header; said first, so the edits below
  // index a non-empty file (GCC's -Warray-bounds cannot see it otherwise).
  ASSERT_TRUE(raw.size() > kCkptHeaderBytes);
  const size_t last = raw.size() - 1;
  const std::vector<uint8_t> truncated(
      raw.begin(), raw.begin() + static_cast<ptrdiff_t>(last));
  std::vector<uint8_t> payload_flip = raw;
  payload_flip[last] ^= 0x01;
  // The step's low bit: 6 -> 7, inside the horizon and past every window
  // count — a corruption only the header hash can see.
  std::vector<uint8_t> header_flip = raw;
  header_flip[kStepAt] ^= 0x01;
  // A v5 file: the version word back, the v6 tail gone.
  std::vector<uint8_t> v5 = raw;
  const uint32_t five = 5;
  std::memcpy(v5.data() + kVersionAt, &five, sizeof(five));
  v5.erase(v5.begin() + static_cast<ptrdiff_t>(kV6At),
           v5.begin() + static_cast<ptrdiff_t>(kCkptHeaderBytes));
  struct Case {
    std::vector<uint8_t> bytes;
    std::vector<const char*> says;
  };
  const Case cases[] = {
      {truncated, {"truncated checkpoint"}},
      {payload_flip, {"payload is corrupt"}},
      {header_flip, {"integrity hash"}},
      {ReadAll(foreign), {"different plan"}},
      {v5, {"format v5", "reads v6"}},
  };
  for (const Case& c : cases) {
    const std::string path = tmp.File("case.ckpt");
    WriteAll(path, c.bytes);
    const size_t files = FilesIn(tmp.path());
    UpdateEngine e;
    ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = Shuffled();
    TrainOptions ropt = Quiet();
    ropt.checkpoint_path = path;
    ropt.checkpoint_every = 1;
    ropt.resume = true;
    const auto r = e.Train(d, 0, ropt);
    ASSERT_FALSE(r.has_value());
    for (const char* says : c.says) EXPECT_STR_CONTAINS(r.error(), says);
    EXPECT_EQ(e.step(), 0u);
    EXPECT_TRUE(ReadAll(path) == c.bytes);
    EXPECT_EQ(FilesIn(tmp.path()), files);
  }
  // No file there: nothing to resume, a fresh run.
  UpdateEngine fresh;
  ASSERT_OK(fresh.LoadFromMemory(plan.data(), plan.size()));
  Dataset d = Shuffled();
  TrainOptions ropt = Quiet();
  ropt.checkpoint_path = tmp.File("absent.ckpt");
  ropt.resume = true;
  ASSERT_OK_AND_ASSIGN(auto run, fresh.Train(d, 20, ropt));
  EXPECT_EQ(run.resumed_step, 0u);
  EXPECT_EQ(run.steps, 20u);
}

TEST(UpdateEngineCheckpointInput,
     TheRemeasurementLeavesTheSegmentBitIdentical) {
  // The re-measurement sets the persistent segment aside, scores the plan's
  // initial image and the best payload in the arena, and puts the restored
  // segment back. Resumed from the FINAL checkpoint of a tracked run with
  // nothing left to train and no best-state restore after (eval_every 0),
  // the segment the call ends with is the checkpoint's main payload, byte
  // for byte — after both passes ran.
  using namespace best_state;
  using namespace ckpt_input;
  const std::vector<uint8_t> plan = OverfitPlan();
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("final.ckpt");
  {
    UpdateEngine first;
    ASSERT_OK(first.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = TrainSet(), v = ValSet();
    TrainOptions o = Quiet();
    o.validation = &v;
    o.eval_every = 2;
    o.checkpoint_path = ckpt;
    o.checkpoint_every = 1;
    ASSERT_OK_AND_ASSIGN(auto whole, first.Train(d, 11, o));
    ASSERT_NE(whole.best_step, 11u);  // the best is a payload of its own
  }
  const std::vector<uint8_t> raw = ReadAll(ckpt);
  UpdateEngine resumed;
  ASSERT_OK(resumed.LoadFromMemory(plan.data(), plan.size()));
  const size_t bytes = resumed.header().persistent_size;
  ASSERT_GE(raw.size(), kCkptHeaderBytes + 2 * bytes);
  Dataset d = TrainSet(), v = ValSet();
  TrainOptions ropt = Quiet();
  ropt.validation = &v;
  ropt.eval_every = 0;
  ropt.checkpoint_path = ckpt;
  ropt.resume = true;
  ASSERT_OK_AND_ASSIGN(auto rest, resumed.Train(d, 0, ropt));
  EXPECT_EQ(rest.steps, 0u);
  EXPECT_EQ(rest.resume_evaluations, 2u);
  EXPECT_TRUE(std::equal(raw.begin() + kCkptHeaderBytes,
                         raw.begin() + kCkptHeaderBytes + bytes,
                         resumed.arena()));
  EXPECT_TRUE(ReadAll(ckpt) == raw);
}

TEST(UpdateEngineCheckpointInput, AStopClaimsACheckpointOnlyWhenOneWasWritten) {
  // #221 item 5: a stop before the first step said "'x.ck' holds step 0;
  // rerun with --resume" with no file written. The report now says whether
  // the file holds the state the run stopped at; the runner's stop line
  // reads it.
  using namespace ckpt_input;
  const std::vector<uint8_t> plan = CompilePlan(BaseConfig(kBatch));
  ASSERT_FALSE(plan.empty());
  ScopedTempDir tmp;
  const std::string ckpt = tmp.File("stop.ckpt");
  for (const uint64_t stop : {uint64_t{0}, uint64_t{3}}) {
    UpdateEngine e;
    ASSERT_OK(e.LoadFromMemory(plan.data(), plan.size()));
    Dataset d = Shuffled();
    TrainOptions o = Quiet();
    o.checkpoint_path = ckpt;
    uint64_t polls = 0;
    o.should_stop = [&] { return polls++ == stop; };
    ASSERT_OK_AND_ASSIGN(auto cut, e.Train(d, 20, o));
    EXPECT_TRUE(cut.stopped_early);
    EXPECT_EQ(cut.stop_checkpointed, stop > 0);
    EXPECT_EQ(std::filesystem::exists(ckpt), stop > 0);
  }
}

}  // namespace
