// =============================================================================
// pipeline/batch_pipeline unit tests: the pipelining efficiency mechanism must
// be invisible to training — the staged batch sequence is exactly the serial
// FillBatch sequence (shuffled or not, across epoch wraparound), labels are
// optional, and the feeder thread joins on early exits.
// =============================================================================

#include <cstdint>
#include <cstring>
#include <vector>

#include "runtime/pipeline/batch_pipeline.h"
#include "runtime/pipeline/dataset.h"
#include "test/framework/seetest.h"

namespace {

using namespace seeml::update_rt;

constexpr uint64_t kSamples = 10;
constexpr int64_t kDim = 3;
constexpr uint64_t kBatch = 4;
constexpr uint64_t kInputFloats = kBatch * kDim;
constexpr uint64_t kLabelBytes = kBatch * sizeof(int32_t);

/// Sample i is [i*3, i*3+1, i*3+2] with class label i — every byte of a
/// staged batch identifies exactly which sample it came from.
Dataset MakeCorpus() {
  std::vector<float> inputs(kSamples * kDim);
  std::vector<uint8_t> labels(kSamples * sizeof(int32_t));
  auto* lab = reinterpret_cast<int32_t*>(labels.data());
  for (uint64_t i = 0; i < kSamples; ++i) {
    for (int64_t d = 0; d < kDim; ++d)
      inputs[i * kDim + d] = static_cast<float>(i * kDim + d);
    lab[i] = static_cast<int32_t>(i);
  }
  auto ds = Dataset::FromMemory(std::move(inputs), std::move(labels), kSamples,
                                kDim, /*label_kind=*/1,
                                /*label_dim=*/0);
  if (!ds) std::abort();
  return std::move(*ds);
}

TEST(BatchPipeline, StagesExactlyTheSerialSequence) {
  Dataset serial = MakeCorpus();
  Dataset piped = MakeCorpus();

  BatchPipeline pipeline(piped, kBatch, kInputFloats, kLabelBytes);
  std::vector<float> want_x(kInputFloats), got_x(kInputFloats);
  std::vector<uint8_t> want_l(kLabelBytes), got_l(kLabelBytes);

  // Seven batches of four over ten samples: crosses the wraparound twice.
  for (int step = 0; step < 7; ++step) {
    serial.FillBatch(kBatch, want_x.data(), want_l.data());
    pipeline.NextBatch(got_x.data(), got_l.data());
    EXPECT_TRUE(want_x == got_x);
    EXPECT_TRUE(want_l == got_l);
  }
}

TEST(BatchPipeline, TeardownLeavesTheSerialCursor) {
  // The feeder stays one staged batch ahead; at teardown that batch must be
  // un-consumed, or the dataset position after the pipeline dies would
  // depend on how the join raced the staging thread — and the next consumer
  // of the same dataset (the regression gate's post-training evaluation, a
  // resumed run) would serve a scheduling-dependent sequence. Shuffled, so
  // the staged batch crosses an epoch boundary and the restore must also
  // replay the permutation, not just the cursor.
  Dataset serial = MakeCorpus();
  Dataset piped = MakeCorpus();
  serial.EnableShuffle(7);
  piped.EnableShuffle(7);

  std::vector<float> want_x(kInputFloats), got_x(kInputFloats);
  std::vector<uint8_t> want_l(kLabelBytes), got_l(kLabelBytes);
  {
    BatchPipeline pipeline(piped, kBatch, kInputFloats, kLabelBytes);
    // Two batches of four over ten samples: the staged third batch crosses
    // the first epoch wrap.
    for (int step = 0; step < 2; ++step) {
      serial.FillBatch(kBatch, want_x.data(), want_l.data());
      pipeline.NextBatch(got_x.data(), got_l.data());
    }
  }
  // After teardown, both datasets must serve identical continuations.
  for (int step = 0; step < 5; ++step) {
    serial.FillBatch(kBatch, want_x.data(), want_l.data());
    piped.FillBatch(kBatch, got_x.data(), got_l.data());
    EXPECT_TRUE(want_x == got_x);
    EXPECT_TRUE(want_l == got_l);
  }
}

TEST(BatchPipeline, StagesExactlyTheSerialShuffledSequence) {
  Dataset serial = MakeCorpus();
  Dataset piped = MakeCorpus();
  serial.EnableShuffle(42);
  piped.EnableShuffle(42);

  BatchPipeline pipeline(piped, kBatch, kInputFloats, kLabelBytes);
  std::vector<float> want_x(kInputFloats), got_x(kInputFloats);
  std::vector<uint8_t> want_l(kLabelBytes), got_l(kLabelBytes);

  // Enough batches to trigger the per-epoch reshuffle inside the feeder.
  for (int step = 0; step < 9; ++step) {
    serial.FillBatch(kBatch, want_x.data(), want_l.data());
    pipeline.NextBatch(got_x.data(), got_l.data());
    EXPECT_TRUE(want_x == got_x);
    EXPECT_TRUE(want_l == got_l);
  }
}

TEST(BatchPipeline, ServesUnlabeledCorpora) {
  std::vector<float> inputs(kSamples * kDim, 1.5f);
  auto ds = Dataset::FromMemory(std::move(inputs), {}, kSamples, kDim,
                                /*label_kind=*/0, /*label_dim=*/0);
  ASSERT_TRUE(ds.has_value());

  BatchPipeline pipeline(*ds, kBatch, kInputFloats, /*label_bytes=*/0);
  std::vector<float> x(kInputFloats, 0.0f);
  pipeline.NextBatch(x.data(), /*label_slot=*/nullptr);
  for (float v : x) EXPECT_NEAR(v, 1.5f, 0.0f);
}

TEST(BatchPipeline, StagesTheTeacherBlockAsTheSerialFillDoes) {
  // SDS v4 (label_kind 3): the pipeline hands FillBatch the slot's size on
  // both paths — staged and direct — so a soft-labelled corpus stages its
  // teacher block through the feeder exactly as the serial fill does.
  // Five records of two positions, k = 3; a batch is two records.
  constexpr uint64_t kRecords = 5, kSeq = 2, kRows = 2 * kSeq;
  constexpr uint32_t kK = 3;
  constexpr uint64_t kSlot = kRows * (8 + 8 * kK);
  auto corpus = [&] {
    std::vector<int32_t> tokens;
    SoftLabels soft;
    soft.k = kK;
    soft.temperature_bits = 0x3F800000u;  // 1.0f
    for (uint64_t r = 0; r < kRecords; ++r) {
      for (uint64_t j = 0; j <= kSeq; ++j)
        tokens.push_back(static_cast<int32_t>(10 * r + j));
      for (uint64_t s = 0; s < kSeq; ++s) {
        for (uint64_t j = 0; j < kK; ++j) {
          soft.ids.push_back(static_cast<int32_t>(100 * r + 10 * s + j));
          soft.probs.push_back(0.25f);
        }
        soft.rest.push_back(0.25f);
      }
    }
    auto ds = Dataset::FromTokens(std::move(tokens), kRecords, kSeq, {}, 0,
                                  std::move(soft));
    if (!ds) std::abort();
    return std::move(*ds);
  };
  Dataset serial = corpus();
  Dataset piped = corpus();
  BatchPipeline pipeline(piped, kRows, kRows, kSlot);
  std::vector<float> want_x(kRows), got_x(kRows);
  std::vector<uint8_t> want_l(kSlot), got_l(kSlot, 0);
  for (int step = 0; step < 7; ++step) {  // wraps the five records twice
    serial.FillBatch(kRows, want_x.data(), want_l.data(), kSlot);
    pipeline.NextBatch(got_x.data(), got_l.data());
    EXPECT_TRUE(want_x == got_x);
    EXPECT_TRUE(want_l == got_l);
    // Not two empty blocks: the first teacher id of the batch is there.
    int32_t first_id = 0;
    std::memcpy(&first_id, got_l.data() + 4 * kRows, sizeof(first_id));
    int32_t first_token = 0;
    std::memcpy(&first_token, got_x.data(), sizeof(first_token));
    EXPECT_EQ(first_id, 10 * first_token);
  }
}

TEST(BatchPipeline, JoinsTheFeederOnEarlyExit) {
  // The destructor must join the staging thread even when the consumer
  // abandons the run mid-stream (the engine's error paths do exactly this).
  Dataset data = MakeCorpus();
  {
    BatchPipeline pipeline(data, kBatch, kInputFloats, kLabelBytes);
    std::vector<float> x(kInputFloats);
    std::vector<uint8_t> l(kLabelBytes);
    pipeline.NextBatch(x.data(), l.data());
    // Dropped with a staged batch in flight.
  }
  // Reaching here without a hang or crash is the assertion; the dataset is
  // usable again, single-threaded.
  std::vector<float> x(kInputFloats);
  std::vector<uint8_t> l(kLabelBytes);
  data.FillBatch(kBatch, x.data(), l.data());
}

}  // namespace
