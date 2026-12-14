// =============================================================================
// SDS dataset tests: in-memory construction, batch feeding with wraparound,
// class-label validation, file round-trips, and rejection of malformed files
// — and SDS v4's soft labels: their rules, their round trip, the block
// FillBatch stages, and the copiers that carry it.
// =============================================================================

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "runtime/pipeline/dataset.h"
#include "source/identity/hash.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"
#include "test/support/scoped_temp_dir.h"

namespace {

using seeml::update_rt::Dataset;
using seeml::testing::AsBytes;
using seeml::testing::ScopedTempDir;

std::vector<uint8_t> ClassLabels(const std::vector<int32_t>& labels) {
  std::vector<uint8_t> bytes(labels.size() * sizeof(int32_t));
  std::memcpy(bytes.data(), labels.data(), bytes.size());
  return bytes;
}

/// A 3-sample, input_dim=2 dataset with class labels {0, 1, 2}.
std::expected<Dataset, std::string> TinyClassDataset() {
  return Dataset::FromMemory({0, 1, 10, 11, 20, 21}, ClassLabels({0, 1, 2}),
                             /*num_samples=*/3, /*input_dim=*/2,
                             /*label_kind=*/1, /*label_dim=*/0);
}

void WriteBytes(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(bytes.data()),
          static_cast<std::streamsize>(bytes.size()));
}

/// Hand-writes an SDS header (+ optional payload) for corruption tests.
std::vector<uint8_t> SdsHeader(uint32_t magic, uint32_t version,
                               uint64_t num_samples, uint64_t input_dim,
                               uint32_t label_kind, uint64_t label_dim) {
  std::vector<uint8_t> b;
  auto put = [&](const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    b.insert(b.end(), p, p + n);
  };
  const uint32_t pad = 0;
  put(&magic, 4);
  put(&version, 4);
  put(&num_samples, 8);
  put(&input_dim, 8);
  put(&label_kind, 4);
  put(&pad, 4);
  put(&label_dim, 8);
  return b;
}

TEST(Dataset, FromMemoryValidatesBufferSizes) {
  EXPECT_OK(TinyClassDataset());

  // Zero samples.
  EXPECT_ERROR_CONTAINS(Dataset::FromMemory({}, {}, 0, 2, 0, 0),
                        "zero samples");
  // Input buffer too small for num_samples * input_dim.
  EXPECT_ERROR_CONTAINS(
      Dataset::FromMemory({1, 2, 3}, ClassLabels({0, 1}), 2, 2, 1, 0),
      "input buffer size mismatch");
  // Label buffer disagrees with label_kind.
  EXPECT_ERROR_CONTAINS(
      Dataset::FromMemory({1, 2, 3, 4}, ClassLabels({0}), 2, 2, 1, 0),
      "label buffer size mismatch");
}

TEST(Dataset, LabelBytesPerSample) {
  ASSERT_OK_AND_ASSIGN(Dataset none,
                       Dataset::FromMemory({1, 2}, {}, 2, 1, 0, 0));
  EXPECT_EQ(none.label_bytes_per_sample(), 0u);

  ASSERT_OK_AND_ASSIGN(Dataset klass, TinyClassDataset());
  EXPECT_EQ(klass.label_bytes_per_sample(), sizeof(int32_t));

  ASSERT_OK_AND_ASSIGN(
      Dataset dense,
      Dataset::FromMemory({1, 2}, AsBytes({5, 6, 7, 8, 9, 10}), 2, 1, 2, 3));
  EXPECT_EQ(dense.label_bytes_per_sample(), 3 * sizeof(float));
}

TEST(Dataset, FillBatchIsSequentialWithWraparound) {
  ASSERT_OK_AND_ASSIGN(Dataset data, TinyClassDataset());
  std::vector<float> inputs(2 * 2);
  std::vector<int32_t> labels(2);

  data.FillBatch(2, inputs.data(), reinterpret_cast<uint8_t*>(labels.data()));
  EXPECT_NEAR(inputs[0], 0.0f, 0.0);
  EXPECT_NEAR(inputs[2], 10.0f, 0.0);
  EXPECT_EQ(labels[0], 0);
  EXPECT_EQ(labels[1], 1);

  // Second batch wraps: samples 2, then 0 again.
  data.FillBatch(2, inputs.data(), reinterpret_cast<uint8_t*>(labels.data()));
  EXPECT_NEAR(inputs[0], 20.0f, 0.0);
  EXPECT_NEAR(inputs[2], 0.0f, 0.0);
  EXPECT_EQ(labels[0], 2);
  EXPECT_EQ(labels[1], 0);
}

TEST(Dataset, FillBatchToleratesNullLabelSlot) {
  ASSERT_OK_AND_ASSIGN(Dataset data,
                       Dataset::FromMemory({1, 2, 3}, {}, 3, 1, 0, 0));
  std::vector<float> inputs(2);
  data.FillBatch(2, inputs.data(), nullptr);  // kind 0: no labels to copy
  EXPECT_NEAR(inputs[0], 1.0f, 0.0);
  EXPECT_NEAR(inputs[1], 2.0f, 0.0);
}

TEST(Dataset, LabelVerdictIsCachedAndStaysExact) {
  // One scan answers every later bound (E5, #84): tighter, looser, and —
  // after a split hands the offending tail to another dataset — re-proven
  // rather than remembered.
  ASSERT_OK_AND_ASSIGN(
      Dataset data,
      Dataset::FromMemory({1, 2, 3, 4, 5, 6, 7, 8},
                          ClassLabels({0, 1, 0, 1, 0, 1, 0, 9}), 8, 1, 1, 0));
  EXPECT_OK(data.ValidateClassLabels(10));
  EXPECT_OK(data.ValidateClassLabels(10));  // answered from the cache
  EXPECT_OK(data.ValidateClassLabels(64));
  EXPECT_ERROR_CONTAINS(data.ValidateClassLabels(9),
                        "class label 9 at sample 7 outside [0, 9)");
  EXPECT_ERROR_CONTAINS(data.ValidateClassLabels(2), "at sample 7");

  ASSERT_OK_AND_ASSIGN(Dataset val, data.SplitValidation(0.125));  // {9}
  EXPECT_OK(data.ValidateClassLabels(2));  // the 9 left with the tail
  EXPECT_ERROR_CONTAINS(val.ValidateClassLabels(2), "class label 9");
  EXPECT_OK(val.ValidateClassLabels(10));
}

TEST(Dataset, ValidateClassLabels) {
  ASSERT_OK_AND_ASSIGN(Dataset data, TinyClassDataset());  // labels {0, 1, 2}
  EXPECT_OK(data.ValidateClassLabels(3));
  EXPECT_ERROR_CONTAINS(data.ValidateClassLabels(2), "outside [0, 2)");
  // num_classes == 0 disables the check.
  EXPECT_OK(data.ValidateClassLabels(0));

  ASSERT_OK_AND_ASSIGN(
      Dataset negative,
      Dataset::FromMemory({1, 2}, ClassLabels({-1, 0}), 2, 1, 1, 0));
  EXPECT_ERROR(negative.ValidateClassLabels(4));

  // Non-class label kinds are exempt.
  ASSERT_OK_AND_ASSIGN(Dataset none,
                       Dataset::FromMemory({1, 2}, {}, 2, 1, 0, 0));
  EXPECT_OK(none.ValidateClassLabels(1));
}

TEST(Dataset, FileRoundTripClassLabels) {
  ScopedTempDir dir;
  ASSERT_OK_AND_ASSIGN(Dataset data, TinyClassDataset());
  const std::string path = dir.File("data.sds");
  ASSERT_OK(data.SaveToFile(path));

  ASSERT_OK_AND_ASSIGN(Dataset loaded, Dataset::LoadFromFile(path));
  EXPECT_EQ(loaded.num_samples(), 3u);
  EXPECT_EQ(loaded.input_dim(), 2u);
  EXPECT_EQ(loaded.label_kind(), 1u);
  // A feature-row file has an identity too: the corpus a v22 plan compiled
  // over an MLP is pinned to it (the hash used to be the token branch's).
  EXPECT_NE(loaded.content_hash(), 0u);

  // Batches served from the loaded copy are identical to the original's.
  std::vector<float> want_in(6), got_in(6);
  std::vector<int32_t> want_lab(3), got_lab(3);
  data.FillBatch(3, want_in.data(),
                 reinterpret_cast<uint8_t*>(want_lab.data()));
  loaded.FillBatch(3, got_in.data(),
                   reinterpret_cast<uint8_t*>(got_lab.data()));
  EXPECT_TRUE(want_in == got_in);
  EXPECT_TRUE(want_lab == got_lab);
}

TEST(Dataset, FileRoundTripDenseLabels) {
  ScopedTempDir dir;
  ASSERT_OK_AND_ASSIGN(
      Dataset data, Dataset::FromMemory(
                        {1, 2}, AsBytes({0.5f, 1.5f, 2.5f, 3.5f}), 2, 1, 2, 2));
  const std::string path = dir.File("dense.sds");
  ASSERT_OK(data.SaveToFile(path));

  ASSERT_OK_AND_ASSIGN(Dataset loaded, Dataset::LoadFromFile(path));
  EXPECT_EQ(loaded.label_kind(), 2u);
  EXPECT_EQ(loaded.label_bytes_per_sample(), 2 * sizeof(float));

  std::vector<float> in(2);
  std::vector<float> lab(4);
  loaded.FillBatch(2, in.data(), reinterpret_cast<uint8_t*>(lab.data()));
  EXPECT_NEAR(lab[0], 0.5f, 0.0);
  EXPECT_NEAR(lab[3], 3.5f, 0.0);
}

TEST(Dataset, LoadRejectsMalformedFiles) {
  ScopedTempDir dir;
  const std::string path = dir.File("bad.sds");

  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(dir.File("missing.sds")),
                        "cannot open");

  WriteBytes(path, {'N', 'O', 'P', 'E'});
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "bad magic");

  WriteBytes(path, SdsHeader(seeml::update_rt::kSdsMagic, 9, 1, 1, 0, 0));
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "unsupported version");

  // Magic + version but the header stops there.
  std::vector<uint8_t> truncated =
      SdsHeader(seeml::update_rt::kSdsMagic, 1, 1, 1, 0, 0);
  truncated.resize(12);
  WriteBytes(path, truncated);
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "truncated header");

  WriteBytes(path, SdsHeader(seeml::update_rt::kSdsMagic, 1, 0, 1, 0, 0));
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "empty dataset");

  WriteBytes(path, SdsHeader(seeml::update_rt::kSdsMagic, 1, 1, 1, 3, 0));
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "unknown label kind");

  WriteBytes(path, SdsHeader(seeml::update_rt::kSdsMagic, 1, 1, 1, 2, 0));
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "label dim out of range");

  // Header claims a million samples; no payload follows. The loader must
  // reject before allocating.
  WriteBytes(path,
             SdsHeader(seeml::update_rt::kSdsMagic, 1, 1'000'000, 16, 0, 0));
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "exceeds file size");
}

// =============================================================================
// Shuffling and validation splits
// =============================================================================

/// 64 samples whose first feature is the sample index (an id marker) and
/// whose class label is index % 2 — lets tests verify permutation coverage
/// and that labels travel with their sample.
std::expected<Dataset, std::string> MarkerDataset() {
  const uint64_t n = 64;
  const int64_t in_dim = 4;
  std::vector<float> inputs(n * in_dim);
  std::vector<int32_t> labels(n);
  for (uint64_t i = 0; i < n; ++i) {
    labels[i] = static_cast<int32_t>(i % 2);
    for (int64_t d = 0; d < in_dim; ++d)
      inputs[i * in_dim + d] = static_cast<float>(i);
  }
  return Dataset::FromMemory(std::move(inputs), ClassLabels(labels), n, in_dim,
                             /*label_kind=*/1, /*label_dim=*/0);
}

TEST(DatasetShuffle, IsSeededDeterministicAndCoversEachEpoch) {
  ASSERT_OK_AND_ASSIGN(Dataset a, MarkerDataset());
  ASSERT_OK_AND_ASSIGN(Dataset b, MarkerDataset());
  a.EnableShuffle(9);
  b.EnableShuffle(9);

  const int64_t in_dim = 4;
  std::vector<float> xa(8 * in_dim), xb(8 * in_dim);
  std::vector<int32_t> la(8), lb(8);
  std::vector<int> seen(64, 0);
  bool any_permuted = false;
  for (int batch = 0; batch < 8; ++batch) {
    a.FillBatch(8, xa.data(), reinterpret_cast<uint8_t*>(la.data()));
    b.FillBatch(8, xb.data(), reinterpret_cast<uint8_t*>(lb.data()));
    // Same seed => identical batch sequences.
    EXPECT_TRUE(xa == xb);
    for (int i = 0; i < 8; ++i) {
      const auto id = static_cast<uint64_t>(xa[i * in_dim]);
      ASSERT_LT(id, 64u);
      ++seen[id];
      if (id != static_cast<uint64_t>(batch * 8 + i)) any_permuted = true;
      // Labels must travel with their sample.
      EXPECT_EQ(la[i], static_cast<int32_t>(id % 2));
    }
  }
  // One epoch is a permutation, not sampling with replacement.
  for (int c : seen) EXPECT_EQ(c, 1);
  EXPECT_TRUE(any_permuted);

  // Epoch 2 re-shuffles, still deterministically.
  a.FillBatch(8, xa.data(), reinterpret_cast<uint8_t*>(la.data()));
  b.FillBatch(8, xb.data(), reinterpret_cast<uint8_t*>(lb.data()));
  EXPECT_TRUE(xa == xb);
}

TEST(DatasetTokens, DerivedLabelsAreTheShiftedView) {
  // Two records of seq 3 over ids 0..7: inputs are tokens[0..3), labels
  // are tokens[1..4) — derived at serving time, never stored.
  ASSERT_OK_AND_ASSIGN(Dataset d,
                       Dataset::FromTokens({0, 1, 2, 3, 4, 5, 6, 7}, 2, 3));
  EXPECT_EQ(d.input_kind(), 1u);
  EXPECT_EQ(d.label_kind(), 1u);
  std::vector<int32_t> in(6), lab(6);
  d.FillBatch(6, reinterpret_cast<float*>(in.data()),
              reinterpret_cast<uint8_t*>(lab.data()));
  EXPECT_TRUE(in == (std::vector<int32_t>{0, 1, 2, 4, 5, 6}));
  EXPECT_TRUE(lab == (std::vector<int32_t>{1, 2, 3, 5, 6, 7}));
  // Every token doubles as an embedding index and a label: the bound
  // covers the whole stream.
  EXPECT_OK(d.ValidateClassLabels(8));
  EXPECT_ERROR_CONTAINS(d.ValidateClassLabels(7), "outside");
}

TEST(DatasetTokens, RoundTripsSplitsAndShufflesWholeRecords) {
  ASSERT_OK_AND_ASSIGN(Dataset d,
                       seeml::testing::MakeTokenCorpus(8, 4, 16, 77));
  ScopedTempDir dir;
  const std::string path = dir.File("tokens.sds");
  ASSERT_OK(d.SaveToFile(path));
  ASSERT_OK_AND_ASSIGN(Dataset loaded, Dataset::LoadFromFile(path));
  EXPECT_EQ(loaded.input_kind(), 1u);
  EXPECT_EQ(loaded.num_samples(), 8u);
  EXPECT_EQ(loaded.input_dim(), 4u);

  // Split holds out whole tail records.
  ASSERT_OK_AND_ASSIGN(Dataset val, loaded.SplitValidation(0.25));
  EXPECT_EQ(val.num_samples(), 2u);
  EXPECT_EQ(loaded.num_samples(), 6u);

  // Shuffled serving still emits contiguous records: each 4-row group's
  // labels must be that group's shifted inputs (the successor property of
  // the corpus makes any cross-record mixing visible immediately).
  loaded.EnableShuffle(5);
  std::vector<int32_t> in(24), lab(24);
  loaded.FillBatch(24, reinterpret_cast<float*>(in.data()),
                   reinterpret_cast<uint8_t*>(lab.data()));
  for (int r = 0; r < 6; ++r)
    for (int i = 0; i < 3; ++i) EXPECT_EQ(lab[r * 4 + i], in[r * 4 + i + 1]);
}

TEST(DatasetTokens, LoadRecordsTheFileHashAndTheTargetPositions) {
  // The corpus identity a v22 plan pins: ContentHash64 of the file, set by
  // LoadFromFile (0 for a dataset built in memory); and the positions the
  // loss counts, all of them unmasked, the mask's ones masked.
  seeml::testing::ScopedTempDir dir;
  const std::string path = dir.File("c.sds");
  std::vector<int32_t> ids(3 * 5, 2);
  auto ds = seeml::update_rt::Dataset::FromTokens(ids, 3, 4);
  ASSERT_OK(ds);
  EXPECT_EQ(ds->content_hash(), 0u);
  EXPECT_EQ(ds->target_positions(), 12u);
  ASSERT_OK(ds->SaveToFile(path));
  std::ifstream f(path, std::ios::binary);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
  auto loaded = seeml::update_rt::Dataset::LoadFromFile(path);
  ASSERT_OK(loaded);
  EXPECT_EQ(loaded->content_hash(),
            seeml::update::ContentHash64(bytes.data(), bytes.size()));
  EXPECT_NE(loaded->content_hash(), 0u);
  std::vector<uint8_t> mask = {1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1};
  auto masked = seeml::update_rt::Dataset::FromTokens(ids, 3, 4, mask, 5);
  ASSERT_OK(masked);
  EXPECT_EQ(masked->target_positions(), 7u);
}

TEST(DatasetTokens, V3CarriesTheTokenizerHashAndTheLossMask) {
  // SDS v3 (S2 #148 / S3 #149): the tokenizer identity and a per-position
  // mask round-trip; a masked position stages the ignore label; the split
  // moves mask rows with their records; the label entropy counts targets.
  std::vector<int32_t> tokens;
  for (int32_t r = 0; r < 4; ++r)
    for (int32_t j = 0; j <= 4; ++j) tokens.push_back(r * 5 + j);
  // Record r masks out its first r positions (record 0 keeps all four).
  std::vector<uint8_t> mask(16, 1);
  for (int r = 0; r < 4; ++r)
    for (int j = 0; j < r; ++j) mask[r * 4 + j] = 0;
  ASSERT_OK_AND_ASSIGN(Dataset d,
                       Dataset::FromTokens(tokens, 4, 4, mask, 0x1234ABCDu));
  EXPECT_TRUE(d.masked());
  EXPECT_EQ(d.tokenizer_hash(), 0x1234ABCDu);
  ScopedTempDir dir;
  const std::string path = dir.File("masked.sds");
  ASSERT_OK(d.SaveToFile(path));
  ASSERT_OK_AND_ASSIGN(Dataset loaded, Dataset::LoadFromFile(path));
  EXPECT_TRUE(loaded.masked());
  EXPECT_EQ(loaded.tokenizer_hash(), 0x1234ABCDu);
  std::vector<int32_t> in(16), lab(16);
  loaded.FillBatch(16, reinterpret_cast<float*>(in.data()),
                   reinterpret_cast<uint8_t*>(lab.data()));
  for (int r = 0; r < 4; ++r)
    for (int j = 0; j < 4; ++j)
      EXPECT_EQ(lab[r * 4 + j], j < r ? seeml::update_rt::kSdsIgnoreLabel
                                      : tokens[r * 5 + j + 1]);
  // 4 + 3 + 2 + 1 = 10 target positions, all distinct ids: ln 10 nats.
  ASSERT_TRUE(loaded.LabelEntropyNats().has_value());
  EXPECT_NEAR(*loaded.LabelEntropyNats(), std::log(10.0), 1e-9);
  ASSERT_OK_AND_ASSIGN(Dataset val, loaded.SplitValidation(0.5));
  EXPECT_TRUE(val.masked());
  EXPECT_EQ(val.tokenizer_hash(), 0x1234ABCDu);
  // Both halves are the one file a pinned plan names: the engine validates
  // the validation set too, and the runner's default split is this one.
  EXPECT_EQ(val.content_hash(), loaded.content_hash());
  EXPECT_NE(val.content_hash(), 0u);
  std::vector<int32_t> vin(8), vlab(8);
  val.FillBatch(8, reinterpret_cast<float*>(vin.data()),
                reinterpret_cast<uint8_t*>(vlab.data()));
  // record 2's first two positions
  EXPECT_EQ(vlab[0], seeml::update_rt::kSdsIgnoreLabel);
  EXPECT_EQ(vlab[1], seeml::update_rt::kSdsIgnoreLabel);
  EXPECT_EQ(vlab[2], tokens[2 * 5 + 3]);
  // A plain token corpus saved without a hash or a mask stays v2.
  ASSERT_OK_AND_ASSIGN(Dataset plain, Dataset::FromTokens(tokens, 4, 4));
  const std::string plain_path = dir.File("plain.sds");
  ASSERT_OK(plain.SaveToFile(plain_path));
  std::ifstream f(plain_path, std::ios::binary);
  uint32_t words[2] = {0, 0};
  f.read(reinterpret_cast<char*>(words), sizeof(words));
  EXPECT_EQ(words[1], 2u);
}

TEST(DatasetTokens, TheMaskRulesAndTheExactFillAreRefused) {
  std::vector<int32_t> tokens(2 * 5, 3);
  std::vector<uint8_t> two(8, 1);
  two[1] = 2;
  EXPECT_ERROR_CONTAINS(Dataset::FromTokens(tokens, 2, 4, two), "not 0 or 1");
  std::vector<uint8_t> none(8, 1);
  for (int j = 0; j < 4; ++j) none[4 + j] = 0;
  EXPECT_ERROR_CONTAINS(Dataset::FromTokens(tokens, 2, 4, none),
                        "record 1 carries no target position");
  EXPECT_ERROR_CONTAINS(
      Dataset::FromTokens(tokens, 2, 4, std::vector<uint8_t>(7, 1)),
      "mask buffer size mismatch");
  // F19: trailing bytes after the sample section are refused, not read
  // around; a v3 header with an unknown flag, or a reserved word set, too.
  ASSERT_OK_AND_ASSIGN(Dataset d, Dataset::FromTokens(tokens, 2, 4));
  ScopedTempDir dir;
  const std::string path = dir.File("t.sds");
  ASSERT_OK(d.SaveToFile(path));
  {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    const char extra = 0;
    f.write(&extra, 1);
  }
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "1 trailing byte(s)");
  std::vector<uint8_t> mask(8, 1);
  ASSERT_OK_AND_ASSIGN(Dataset masked, Dataset::FromTokens(tokens, 2, 4, mask));
  ASSERT_OK(masked.SaveToFile(path));
  {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    const uint32_t flags = seeml::update_rt::kSdsFlagMasked | 2u;
    f.seekp(48);  // the v3 flags word
    f.write(reinterpret_cast<const char*>(&flags), 4);
  }
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), "unknown SDS flags");
  ASSERT_OK(masked.SaveToFile(path));
  {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    const uint32_t reserved = 1;
    f.seekp(52);  // the v3 reserved word
    f.write(reinterpret_cast<const char*>(&reserved), 4);
  }
  EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path),
                        "reserved SDS header words");
}

TEST(DatasetShuffle, RestoreReplaysAcrossMultipleEpochs) {
  // RestoreServingPos promises an EXACT rewind even after the permutation
  // has been redrawn several times: the replay reconstructs the snapshot's
  // epoch from the shuffle origin. The single-epoch case is exercised by
  // the batch pipeline's teardown; this pins the deep-replay path.
  ASSERT_OK_AND_ASSIGN(Dataset data, MarkerDataset());
  data.EnableShuffle(17);
  const int64_t in_dim = 4;
  std::vector<float> x(8 * in_dim);
  std::vector<int32_t> l(8);
  auto* lbytes = reinterpret_cast<uint8_t*>(l.data());

  data.FillBatch(8, x.data(), lbytes);  // land mid-epoch-0
  const Dataset::ServingPos snap = data.SaveServingPos();

  // Consume 24 more batches: 64 samples at 8/batch = 8 batches per epoch,
  // so this crosses two reshuffle boundaries past the snapshot's epoch.
  std::vector<std::vector<float>> want;
  for (int i = 0; i < 24; ++i) {
    data.FillBatch(8, x.data(), lbytes);
    want.push_back(x);
  }

  data.RestoreServingPos(snap);
  for (int i = 0; i < 24; ++i) {
    data.FillBatch(8, x.data(), lbytes);
    EXPECT_TRUE(x == want[static_cast<size_t>(i)]);
  }
}

TEST(DatasetSplit, HoldsOutTheTailDeterministically) {
  ASSERT_OK_AND_ASSIGN(Dataset data, MarkerDataset());
  ASSERT_OK_AND_ASSIGN(Dataset val, data.SplitValidation(0.25));
  EXPECT_EQ(data.num_samples(), 48u);
  EXPECT_EQ(val.num_samples(), 16u);

  // The held-out set is exactly the tail, in order.
  std::vector<float> x(4);
  std::vector<int32_t> l(1);
  val.FillBatch(1, x.data(), reinterpret_cast<uint8_t*>(l.data()));
  EXPECT_EQ(static_cast<uint64_t>(x[0]), 48u);
}

TEST(DatasetSplit, HoldsOutTheNamedRecords) {
  // The compiled split (S3 #149): the records at the given indices move to
  // the validation set, both halves keep the corpus order and carry the
  // split hash; the index list is held to its contract.
  ASSERT_OK_AND_ASSIGN(Dataset data, MarkerDataset());
  const std::vector<uint64_t> held = {0, 5, 63};
  ASSERT_OK_AND_ASSIGN(Dataset val, data.SplitHeldOut(held, 0xABCD));
  EXPECT_EQ(data.num_samples(), 61u);
  EXPECT_EQ(val.num_samples(), 3u);
  EXPECT_EQ(data.split_hash(), 0xABCDu);
  EXPECT_EQ(val.split_hash(), 0xABCDu);
  std::vector<float> x(12);
  std::vector<int32_t> l(3);
  val.FillBatch(3, x.data(), reinterpret_cast<uint8_t*>(l.data()));
  EXPECT_EQ(static_cast<uint64_t>(x[0]), 0u);
  EXPECT_EQ(static_cast<uint64_t>(x[4]), 5u);
  EXPECT_EQ(static_cast<uint64_t>(x[8]), 63u);
  data.FillBatch(2, x.data(), reinterpret_cast<uint8_t*>(l.data()));
  EXPECT_EQ(static_cast<uint64_t>(x[0]), 1u);
  EXPECT_EQ(static_cast<uint64_t>(x[4]), 2u);
  ASSERT_OK_AND_ASSIGN(Dataset again, MarkerDataset());
  EXPECT_ERROR_CONTAINS(again.SplitHeldOut({5, 0}, 1), "sorted and distinct");
  EXPECT_ERROR_CONTAINS(again.SplitHeldOut({0, 64}, 1), "past the corpus");
  EXPECT_ERROR_CONTAINS(again.SplitHeldOut({}, 1), "at least one record");
  std::vector<uint64_t> all(64);
  for (uint64_t i = 0; i < 64; ++i) all[i] = i;
  EXPECT_ERROR_CONTAINS(again.SplitHeldOut(all, 1), "at least one record");
  again.EnableShuffle(3);
  EXPECT_ERROR_CONTAINS(again.SplitHeldOut({1}, 1), "before enabling shuffle");

  // A masked token corpus: the records and their mask rows move together,
  // in corpus order, the kept ones compacted in place.
  std::vector<int32_t> tokens;
  for (int32_t r = 0; r < 4; ++r)
    for (int32_t j = 0; j <= 4; ++j) tokens.push_back(r * 5 + j);
  std::vector<uint8_t> mask(16, 1);
  for (int r = 0; r < 4; ++r)
    // record r masks its first r
    for (int j = 0; j < r; ++j) mask[r * 4 + j] = 0;
  ASSERT_OK_AND_ASSIGN(Dataset masked,
                       Dataset::FromTokens(tokens, 4, 4, mask, 9));
  ASSERT_OK_AND_ASSIGN(Dataset held_out, masked.SplitHeldOut({0, 2}, 0x55));
  EXPECT_EQ(masked.num_samples(), 2u);
  EXPECT_EQ(held_out.num_samples(), 2u);
  EXPECT_TRUE(masked.masked());
  EXPECT_TRUE(held_out.masked());
  EXPECT_EQ(masked.target_positions(), 3u + 1u);    // records 1 (3) and 3 (1)
  EXPECT_EQ(held_out.target_positions(), 4u + 2u);  // records 0 (4) and 2 (2)
  std::vector<int32_t> in(8), lab(8);
  masked.FillBatch(8, reinterpret_cast<float*>(in.data()),
                   reinterpret_cast<uint8_t*>(lab.data()));
  for (int j = 0; j < 4; ++j) {
    EXPECT_EQ(in[j], tokens[1 * 5 + j]);
    EXPECT_EQ(in[4 + j], tokens[3 * 5 + j]);
  }
  // record 1 masks position 0
  EXPECT_EQ(lab[0], seeml::update_rt::kSdsIgnoreLabel);
  EXPECT_EQ(lab[1], tokens[1 * 5 + 2]);
  // record 3 masks 0..2
  EXPECT_EQ(lab[4 + 2], seeml::update_rt::kSdsIgnoreLabel);
  EXPECT_EQ(lab[4 + 3], tokens[3 * 5 + 4]);
  held_out.FillBatch(8, reinterpret_cast<float*>(in.data()),
                     reinterpret_cast<uint8_t*>(lab.data()));
  for (int j = 0; j < 4; ++j) {
    EXPECT_EQ(in[j], tokens[0 * 5 + j]);
    EXPECT_EQ(in[4 + j], tokens[2 * 5 + j]);
  }
  EXPECT_EQ(lab[0], tokens[0 * 5 + 1]);
  // record 2 masks 0..1
  EXPECT_EQ(lab[4 + 1], seeml::update_rt::kSdsIgnoreLabel);
  EXPECT_EQ(lab[4 + 2], tokens[2 * 5 + 3]);
}

TEST(DatasetSplit, HeldOutTwinsAreByteIdenticalRecordsOnTheTrainingSide) {
  // #222: a held-out record counts when a record left in training equals
  // it byte for byte — ids and mask, or features and labels.
  // Records: 0 = A, 1 = B, 2 = A, 3 = C, 4 = B with another mask.
  const std::vector<int32_t> a = {1, 2, 3}, b = {4, 5, 6}, c = {7, 8, 9};
  std::vector<int32_t> tokens;
  for (const auto* r : {&a, &b, &a, &c, &b})
    tokens.insert(tokens.end(), r->begin(), r->end());
  ASSERT_OK_AND_ASSIGN(Dataset plain, Dataset::FromTokens(tokens, 5, 2));
  EXPECT_EQ(plain.HeldOutTwins({0}), 1u);     // A, and A at 2 trains
  EXPECT_EQ(plain.HeldOutTwins({0, 2}), 0u);  // both A held: no twin left
  EXPECT_EQ(plain.HeldOutTwins({3}), 0u);     // C is alone
  EXPECT_EQ(plain.HeldOutTwins({1, 2}), 2u);  // B (4 trains), A (0 trains)
  std::vector<uint8_t> mask = {1, 1, 1, 1, 1, 1, 1, 1, 0, 1};
  ASSERT_OK_AND_ASSIGN(Dataset masked, Dataset::FromTokens(tokens, 5, 2, mask));
  EXPECT_EQ(masked.HeldOutTwins({1}), 0u);  // B's twin differs in its mask
  EXPECT_EQ(masked.HeldOutTwins({0}), 1u);
  // Feature rows: equal features with another label are not twins.
  std::vector<float> x = {0.5f, 1.0f, 0.5f, 1.0f, 0.5f, 1.0f};
  std::vector<uint8_t> labels(3 * sizeof(int32_t), 0);
  labels[2 * sizeof(int32_t)] = 1;  // row 2's class is 1, rows 0 and 1: 0
  ASSERT_OK_AND_ASSIGN(Dataset rows,
                       Dataset::FromMemory(x, labels, 3, 2, 1, 0));
  EXPECT_EQ(rows.HeldOutTwins({0}), 1u);
  EXPECT_EQ(rows.HeldOutTwins({2}), 0u);
  EXPECT_EQ(rows.HeldOutTwins({0, 1}), 0u);
}

TEST(DatasetSplit, RejectsDegenerateRequests) {
  ASSERT_OK_AND_ASSIGN(Dataset data, MarkerDataset());
  EXPECT_ERROR_CONTAINS(data.SplitValidation(0.0), "fraction");
  EXPECT_ERROR_CONTAINS(data.SplitValidation(1.0), "fraction");

  // Splitting after shuffling would leak training samples into the held-out
  // set (the permutation has already mixed the tail): refused.
  data.EnableShuffle(1);
  EXPECT_ERROR_CONTAINS(data.SplitValidation(0.25), "before enabling shuffle");
}

TEST(Dataset, TheLabelEntropyIsAnInputBlindPredictorsLoss) {
  // S0 #146: the runtime screen's "input-blind loss" — the entropy, in nats,
  // of the labels the corpus serves; nothing without class labels.
  ASSERT_OK_AND_ASSIGN(
      Dataset two,
      Dataset::FromMemory({0, 0, 0, 0}, ClassLabels({0, 0, 1, 1}), 4, 1, 1, 0));
  const std::optional<double> h_two = two.LabelEntropyNats();
  ASSERT_TRUE(h_two.has_value());
  EXPECT_NEAR(*h_two, std::log(2.0), 1e-12);
  ASSERT_OK_AND_ASSIGN(
      Dataset one,
      Dataset::FromMemory({0, 0}, ClassLabels({3, 3}), 2, 1, 1, 0));
  const double h_one = one.LabelEntropyNats().value_or(-1.0);
  EXPECT_EQ(h_one, 0.0);
  // A label range too wide for the dense table counts the same way.
  ASSERT_OK_AND_ASSIGN(
      Dataset wide,
      Dataset::FromMemory({0, 0, 0, 0}, ClassLabels({-7, 1 << 30, -7, 1 << 30}),
                          4, 1, 1, 0));
  EXPECT_NEAR(wide.LabelEntropyNats().value_or(-1.0), std::log(2.0), 1e-12);
  // A token corpus's labels are each record's next tokens: positions 1..seq
  // of every (seq + 1)-id record. Here the first ids (7, 7) are inputs only,
  // and the labels {1, 2, 1, 2} carry ln 2.
  ASSERT_OK_AND_ASSIGN(Dataset tokens,
                       Dataset::FromTokens({7, 1, 2, 7, 1, 2}, 2, 2));
  const double h_tokens = tokens.LabelEntropyNats().value_or(-1.0);
  EXPECT_NEAR(h_tokens, std::log(2.0), 1e-12);
  ASSERT_OK_AND_ASSIGN(Dataset dense,
                       Dataset::FromMemory({1, 2}, {}, 2, 1, 0, 0));
  EXPECT_FALSE(dense.LabelEntropyNats().has_value());
}

// =============================================================================
// SDS v4: a teacher's soft labels (context distillation)
// =============================================================================

using seeml::update_rt::SoftLabels;

constexpr uint32_t kTwoBits = 0x40000000u;  // 2.0f: the teacher's temperature

// The soft fixture, value by value: record r's ids are r*10 + j; position
// s's teacher ids 100r + 10s + j; its probabilities 1/2, then x/128,
// x/256, ... (x = r*seq + s + 1), and the rest what they leave — dyadic,
// so each position sums to exactly 1, and non-increasing, as writers emit.
int32_t TokenAt(uint64_t r, uint64_t j) {
  return static_cast<int32_t>(r * 10 + j);
}
int32_t TeacherId(uint64_t r, uint64_t s, uint64_t j) {
  return static_cast<int32_t>(100 * r + 10 * s + j);
}
float TeacherProb(uint64_t r, uint64_t s, uint64_t j, uint64_t seq) {
  if (j == 0) return 0.5f;
  return std::ldexp(static_cast<float>(r * seq + s + 1),
                    -6 - static_cast<int>(j));
}

std::vector<int32_t> SoftTokens(uint64_t records, uint64_t seq) {
  std::vector<int32_t> tokens;
  for (uint64_t r = 0; r < records; ++r)
    for (uint64_t j = 0; j <= seq; ++j) tokens.push_back(TokenAt(r, j));
  return tokens;
}

SoftLabels SoftFixture(uint64_t records, uint64_t seq, uint32_t k) {
  SoftLabels soft;
  soft.k = k;
  soft.temperature_bits = kTwoBits;
  for (uint64_t r = 0; r < records; ++r)
    for (uint64_t s = 0; s < seq; ++s) {
      float left = 1.0f;
      for (uint64_t j = 0; j < k; ++j) {
        soft.ids.push_back(TeacherId(r, s, j));
        soft.probs.push_back(TeacherProb(r, s, j, seq));
        left -= soft.probs.back();
      }
      soft.rest.push_back(left);
    }
  return soft;
}

std::expected<Dataset, std::string> SoftCorpus(uint64_t records, uint64_t seq,
                                               uint32_t k,
                                               uint64_t tokenizer_hash = 0) {
  return Dataset::FromTokens(SoftTokens(records, seq), records, seq, {},
                             tokenizer_hash, SoftFixture(records, seq, k));
}

/// `soft` over SoftTokens, written as given by the format's one writer —
/// which validates nothing, so a fault survives to the reader.
std::vector<uint8_t> SoftFileBytes(uint64_t records, uint64_t seq,
                                   const SoftLabels& soft) {
  const std::vector<int32_t> tokens = SoftTokens(records, seq);
  std::vector<uint8_t> out;
  seeml::update::WriteSdsTokenCorpus(
      [&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
  }, records, seq, /*tokenizer_hash=*/0, /*masked=*/false, tokens.data(),
      nullptr,
      {soft.k, soft.temperature_bits, soft.ids.data(), soft.probs.data(),
       soft.rest.data()});
  return out;
}

std::vector<uint8_t> ReadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

template <typename T>
T ValueAt(const std::vector<uint8_t>& bytes, uint64_t at) {
  T v;
  std::memcpy(&v, bytes.data() + at, sizeof(v));
  return v;
}

template <typename T>
void PokeAt(std::vector<uint8_t>& bytes, uint64_t at, T v) {
  std::memcpy(bytes.data() + at, &v, sizeof(v));
}

TEST(DatasetSoft, AV4CorpusRoundTripsByteForByte) {
  // Write -> load -> save: the same bytes. The header is v4 with the
  // soft-label flag, k and the temperature's bits in the tail's two words;
  // each record is its ids, then the teacher's ids, probabilities and rest,
  // position-major.
  constexpr uint64_t kRecords = 3, kSeq = 3;
  constexpr uint32_t kK = 2;
  ASSERT_OK_AND_ASSIGN(Dataset d, SoftCorpus(kRecords, kSeq, kK, 0xC0FFEE));
  EXPECT_TRUE(d.soft_labels());
  EXPECT_EQ(d.soft_k(), kK);
  EXPECT_EQ(d.soft_temperature_bits(), kTwoBits);
  EXPECT_FALSE(d.masked());
  ScopedTempDir dir;
  const std::string path = dir.File("soft.sds");
  ASSERT_OK(d.SaveToFile(path));
  const std::vector<uint8_t> written = ReadFile(path);
  const uint64_t record =
      4 * (kSeq + 1) + seeml::update::SdsSoftBytes(kSeq, kK);
  ASSERT_EQ(written.size(), 64 + kRecords * record);
  EXPECT_EQ(ValueAt<uint32_t>(written, 4), 4u);
  EXPECT_EQ(ValueAt<uint64_t>(written, 40), uint64_t{0xC0FFEE});
  EXPECT_EQ(ValueAt<uint32_t>(written, 48),
            seeml::update_rt::kSdsFlagSoftLabels);
  EXPECT_EQ(ValueAt<uint32_t>(written, 52), kK);
  EXPECT_EQ(ValueAt<uint64_t>(written, 56), uint64_t{kTwoBits});
  for (uint64_t r = 0; r < kRecords; ++r) {
    const uint64_t at = 64 + r * record, block = at + 4 * (kSeq + 1);
    for (uint64_t j = 0; j <= kSeq; ++j)
      EXPECT_EQ(ValueAt<int32_t>(written, at + 4 * j), TokenAt(r, j));
    for (uint64_t s = 0; s < kSeq; ++s) {
      float left = 1.0f;
      for (uint64_t j = 0; j < kK; ++j) {
        const uint64_t slot = 4 * (s * kK + j);
        EXPECT_EQ(ValueAt<int32_t>(written, block + slot), TeacherId(r, s, j));
        EXPECT_EQ(ValueAt<float>(written, block + 4 * kSeq * kK + slot),
                  TeacherProb(r, s, j, kSeq));
        left -= TeacherProb(r, s, j, kSeq);
      }
      EXPECT_EQ(ValueAt<float>(written, block + 8 * kSeq * kK + 4 * s), left);
    }
  }
  ASSERT_OK_AND_ASSIGN(Dataset loaded, Dataset::LoadFromFile(path));
  EXPECT_EQ(loaded.soft_k(), kK);
  EXPECT_EQ(loaded.soft_temperature_bits(), kTwoBits);
  EXPECT_EQ(loaded.tokenizer_hash(), uint64_t{0xC0FFEE});
  EXPECT_EQ(loaded.content_hash(),
            seeml::update::ContentHash64(written.data(), written.size()));
  const std::string again = dir.File("again.sds");
  ASSERT_OK(loaded.SaveToFile(again));
  EXPECT_TRUE(ReadFile(again) == written);
}

TEST(DatasetSoft, FillBatchStagesTheTeacherBlockAsStructureOfArrays) {
  // A label slot of N * (8 + 8k) bytes (label_kind 3) receives, over the
  // batch's N rows: i32 labels[N], i32 ids[N*k], f32 probs[N*k], f32
  // rest[N]. Two records of three positions: row n = r*3 + s.
  constexpr uint64_t kSeq = 3, kN = 2 * kSeq;
  constexpr uint32_t kK = 2;
  ASSERT_OK_AND_ASSIGN(Dataset d, SoftCorpus(3, kSeq, kK));
  std::vector<int32_t> in(kN);
  std::vector<uint8_t> slot(kN * (8 + 8 * kK), 0xAB);
  auto check = [&](uint64_t row0, uint64_t r) {
    for (uint64_t s = 0; s < kSeq; ++s) {
      const uint64_t n = row0 + s;
      EXPECT_EQ(in[n], TokenAt(r, s));
      EXPECT_EQ(ValueAt<int32_t>(slot, 4 * n), TokenAt(r, s + 1));
      float left = 1.0f;
      for (uint64_t j = 0; j < kK; ++j) {
        const uint64_t nj = n * kK + j;
        EXPECT_EQ(ValueAt<int32_t>(slot, 4 * kN + 4 * nj), TeacherId(r, s, j));
        EXPECT_EQ(ValueAt<float>(slot, 4 * kN + 4 * kN * kK + 4 * nj),
                  TeacherProb(r, s, j, kSeq));
        left -= TeacherProb(r, s, j, kSeq);
      }
      EXPECT_EQ(ValueAt<float>(slot, 4 * kN + 8 * kN * kK + 4 * n), left);
    }
  };
  d.FillBatch(kN, reinterpret_cast<float*>(in.data()), slot.data(),
              slot.size());
  check(0, 0);
  check(kSeq, 1);
  // The next batch wraps: record 2, then record 0 again.
  d.FillBatch(kN, reinterpret_cast<float*>(in.data()), slot.data(),
              slot.size());
  check(0, 2);
  check(kSeq, 0);
  // Shuffled serving moves each record's block with its ids.
  d.EnableShuffle(3);
  for (int batch = 0; batch < 3; ++batch) {
    d.FillBatch(kN, reinterpret_cast<float*>(in.data()), slot.data(),
                slot.size());
    check(0, static_cast<uint64_t>(in[0] / 10));
    check(kSeq, static_cast<uint64_t>(in[kSeq] / 10));
  }
  // A slot of any other size receives the labels alone, as before: the
  // bytes after them are not touched.
  d.Rewind();
  std::vector<uint8_t> plain(kN * 4 + 8, 0xCD);
  d.FillBatch(kN, reinterpret_cast<float*>(in.data()), plain.data(), kN * 4);
  for (uint64_t n = 0; n < kN; ++n)
    EXPECT_EQ(ValueAt<int32_t>(plain, 4 * n), in[n] + 1);
  for (uint64_t b = kN * 4; b < plain.size(); ++b) EXPECT_EQ(plain[b], 0xCD);
  d.FillBatch(kN, reinterpret_cast<float*>(in.data()), plain.data());
  for (uint64_t b = kN * 4; b < plain.size(); ++b) EXPECT_EQ(plain[b], 0xCD);
}

TEST(DatasetSoft, EveryValueRuleIsRefusedByRecordAndPosition) {
  // SDS v4's per-position rules, refused in memory (FromTokens) and on
  // disk (LoadFromFile) with one message naming record and position. Each
  // fixture breaks one rule: the needle is that rule's own words.
  constexpr uint64_t kRecords = 3, kSeq = 3;
  constexpr uint32_t kK = 2;
  ScopedTempDir dir;
  const std::string path = dir.File("fault.sds");
  auto refused = [&](const std::string& needle, auto&& fault) {
    SoftLabels soft = SoftFixture(kRecords, kSeq, kK);
    fault(soft);
    WriteBytes(path, SoftFileBytes(kRecords, kSeq, soft));
    EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), needle);
    EXPECT_ERROR_CONTAINS(
        Dataset::FromTokens(SoftTokens(kRecords, kSeq), kRecords, kSeq, {}, 0,
                            std::move(soft)),
        needle);
  };
  auto at = [&](uint64_t r, uint64_t s, uint64_t j = 0) {
    return static_cast<size_t>((r * kSeq + s) * kK + j);
  };
  refused("record 1, position 2: teacher id -3 is negative",
          [&](SoftLabels& s) { s.ids[at(1, 2, 1)] = -3; });
  refused("record 1, position 0: teacher id 100 appears twice",
          [&](SoftLabels& s) { s.ids[at(1, 0, 1)] = s.ids[at(1, 0, 0)]; });
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  refused("record 2, position 1: teacher probability nan (slot 0)",
          [&](SoftLabels& s) { s.probs[at(2, 1, 0)] = nan; });
  refused("record 0, position 0: teacher probability inf (slot 1)",
          [&](SoftLabels& s) { s.probs[at(0, 0, 1)] = inf; });
  refused("record 0, position 2: teacher probability 1.5 (slot 0)",
          [&](SoftLabels& s) { s.probs[at(0, 2, 0)] = 1.5f; });
  refused("record 2, position 2: teacher probability -0.25 (slot 1)",
          [&](SoftLabels& s) { s.probs[at(2, 2, 1)] = -0.25f; });
  refused("record 1, position 1: rest mass nan is not in [0, 1]",
          [&](SoftLabels& s) { s.rest[1 * kSeq + 1] = nan; });
  refused("record 0, position 0: rest mass -0.125 is not in [0, 1]",
          [&](SoftLabels& s) { s.rest[0] = -0.125f; });
  refused("record 2, position 0: rest mass 1.5 is not in [0, 1]",
          [&](SoftLabels& s) { s.rest[2 * kSeq] = 1.5f; });
  // The sum: within (k + 2) * 2^-22 = 2^-20 of 1 (k = 2). The rest at
  // record 0, position 1 is 62/128; one more 2^-25 past the bound fails.
  const float rest01 = 62.0f / 128.0f;
  refused(
      "record 0, position 1: the teacher's probabilities and rest mass "
      "sum to 1.0000009834766388, not 1",
      [&](SoftLabels& s) {
    s.rest[1] = rest01 + std::ldexp(1.0f, -20) + std::ldexp(1.0f, -25);
  });
  refused(
      "record 0, position 1: the teacher's probabilities and rest mass "
      "sum to 0.99999901652336121, not 1",
      [&](SoftLabels& s) {
    s.rest[1] = rest01 - std::ldexp(1.0f, -20) - std::ldexp(1.0f, -25);
  });
}

TEST(DatasetSoft, TheSumToleranceIsInclusiveAndTheFixtureIsWhole) {
  // The other side of the rules above: the fixture loads on both paths,
  // and a sum exactly (k + 2) * 2^-22 from 1, either way, is accepted.
  constexpr uint64_t kRecords = 3, kSeq = 3;
  ScopedTempDir dir;
  const std::string path = dir.File("edge.sds");
  for (const float off :
       {0.0f, std::ldexp(1.0f, -20), -std::ldexp(1.0f, -20)}) {
    SoftLabels soft = SoftFixture(kRecords, kSeq, 2);
    ASSERT_EQ(soft.rest[1], 62.0f / 128.0f);
    soft.rest[1] += off;
    WriteBytes(path, SoftFileBytes(kRecords, kSeq, soft));
    EXPECT_OK(Dataset::LoadFromFile(path));
    EXPECT_OK(Dataset::FromTokens(SoftTokens(kRecords, kSeq), kRecords, kSeq,
                                  {}, 0, std::move(soft)));
  }
}

TEST(DatasetSoft, EveryHeaderRuleIsRefused) {
  // The v4 tail and the corpus kind: k in [1, 256], the temperature's bits
  // finite and in [1e-3, 1e3] with the word's high half zero, the
  // soft-label flag required and never beside the mask, soft labels on
  // token records alone; v3 keeps the words zero and the flag unknown; the
  // records fill the file exactly. Poked into a whole file's bytes.
  constexpr uint64_t kRecords = 3, kSeq = 3;
  ScopedTempDir dir;
  const std::string path = dir.File("header.sds");
  const std::vector<uint8_t> whole =
      SoftFileBytes(kRecords, kSeq, SoftFixture(kRecords, kSeq, 2));
  WriteBytes(path, whole);
  ASSERT_OK(Dataset::LoadFromFile(path));
  auto refused = [&](const std::string& needle, auto&& poke) {
    std::vector<uint8_t> bytes = whole;
    poke(bytes);
    WriteBytes(path, bytes);
    EXPECT_ERROR_CONTAINS(Dataset::LoadFromFile(path), needle);
  };
  const auto bits = [](float t) { return std::bit_cast<uint32_t>(t); };
  for (const uint32_t k : {0u, 257u})
    refused("soft_k is outside [1, 256]",
            [&](auto& b) { PokeAt<uint32_t>(b, 52, k); });
  for (const float t :
       {0.0f, 9e-4f, 1001.0f, -2.0f, std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()})
    refused("temperature is not a finite value in [1e-3, 1e3]",
            [&](auto& b) { PokeAt<uint64_t>(b, 56, bits(t)); });
  refused("high half of the soft temperature word", [&](auto& b) {
    PokeAt<uint64_t>(b, 56, (uint64_t{1} << 32) | kTwoBits);
  });
  refused("must carry the soft-label flag",
          [&](auto& b) { PokeAt<uint32_t>(b, 48, 0); });
  refused("unknown SDS flags",
          [&](auto& b) { PokeAt<uint32_t>(b, 48, (1u << 1) | (1u << 2)); });
  refused("a soft-labelled corpus carries no loss mask (not yet)",
          [&](auto& b) { PokeAt<uint32_t>(b, 48, 3); });
  refused("soft labels need token records",
          [&](auto& b) { PokeAt<uint32_t>(b, 28, 0); });
  // v3 knows neither the flag nor a meaning for the words.
  refused("unknown SDS flags", [&](auto& b) {
    PokeAt<uint32_t>(b, 4, 3);
    PokeAt<uint32_t>(b, 52, 0);
    PokeAt<uint64_t>(b, 56, 0);
  });
  refused("reserved SDS header words are not zero", [&](auto& b) {
    PokeAt<uint32_t>(b, 4, 3);
    PokeAt<uint32_t>(b, 48, 0);
  });
  // The exact fill: a trailing byte, a missing one.
  refused("1 trailing byte(s)", [&](auto& b) { b.push_back(0); });
  refused("sample section exceeds file size", [&](auto& b) { b.pop_back(); });
  // The temperature's range is inclusive at both ends.
  for (const float t : {1e-3f, 1e3f}) {
    std::vector<uint8_t> edge = whole;
    PokeAt<uint64_t>(edge, 56, bits(t));
    WriteBytes(path, edge);
    EXPECT_OK(Dataset::LoadFromFile(path));
  }
  // In memory: the same header rules, the size, the mask, a stray block.
  auto from = [&](SoftLabels soft, std::vector<uint8_t> mask = {}) {
    return Dataset::FromTokens(SoftTokens(kRecords, kSeq), kRecords, kSeq,
                               std::move(mask), 0, std::move(soft));
  };
  SoftLabels soft = SoftFixture(kRecords, kSeq, 2);
  soft.k = 257;
  EXPECT_ERROR_CONTAINS(from(soft), "soft_k is outside [1, 256]");
  soft = SoftFixture(kRecords, kSeq, 2);
  soft.temperature_bits = bits(0.0f);
  EXPECT_ERROR_CONTAINS(from(soft), "temperature is not a finite value");
  // One extra element in each array: a reader that skipped a size check
  // would read only what it expects, so the refusal is all that can fail.
  soft = SoftFixture(kRecords, kSeq, 2);
  soft.ids.push_back(7);
  EXPECT_ERROR_CONTAINS(from(soft), "soft label buffer size mismatch");
  soft = SoftFixture(kRecords, kSeq, 2);
  soft.probs.push_back(0.0f);
  EXPECT_ERROR_CONTAINS(from(soft), "soft label buffer size mismatch");
  soft = SoftFixture(kRecords, kSeq, 2);
  soft.rest.push_back(0.0f);
  EXPECT_ERROR_CONTAINS(from(soft), "soft label buffer size mismatch");
  EXPECT_ERROR_CONTAINS(
      from(SoftFixture(kRecords, kSeq, 2), std::vector<uint8_t>(9, 1)),
      "a soft-labelled corpus carries no loss mask (not yet)");
  soft = SoftFixture(kRecords, kSeq, 2);
  soft.k = 0;
  EXPECT_ERROR_CONTAINS(from(soft), "soft label arrays without a soft_k");
}

TEST(DatasetSoft, KsRangeIsInclusiveAtBothEnds) {
  // k = 1 and k = kSdsSoftKMax (256) are corpora, in memory and on disk:
  // one record of one position, every id distinct, the mass split evenly
  // and nothing left over.
  ScopedTempDir dir;
  const std::string path = dir.File("k.sds");
  for (const uint32_t k : {1u, seeml::update_rt::kSdsSoftKMax}) {
    SoftLabels soft;
    soft.k = k;
    soft.temperature_bits = kTwoBits;
    for (uint32_t j = 0; j < k; ++j) {
      soft.ids.push_back(static_cast<int32_t>(j));
      soft.probs.push_back(1.0f / static_cast<float>(k));  // 2^-8 at 256
    }
    soft.rest.push_back(0.0f);
    WriteBytes(path, SoftFileBytes(1, 1, soft));
    auto loaded = Dataset::LoadFromFile(path);
    ASSERT_OK(loaded);
    EXPECT_EQ(loaded->soft_k(), k);
    auto built = Dataset::FromTokens(SoftTokens(1, 1), 1, 1, {}, 0, soft);
    ASSERT_OK(built);
    EXPECT_EQ(built->soft_k(), k);
  }
}

TEST(DatasetSoft, TheCopiersCarryTheBlock) {
  // Both splits move each record's teacher block with its ids; either half
  // saves as v4 again. Twins compare the ids alone (a teacher block is a
  // function of them).
  constexpr uint64_t kSeq = 3;
  constexpr uint32_t kK = 2;
  const uint64_t slot_bytes = kSeq * (8 + 8 * kK);
  auto served = [&](Dataset& d, uint64_t r) {
    // One record's rows, checked against record r of the fixture.
    std::vector<int32_t> in(kSeq);
    std::vector<uint8_t> slot(slot_bytes);
    d.FillBatch(kSeq, reinterpret_cast<float*>(in.data()), slot.data(),
                slot.size());
    for (uint64_t s = 0; s < kSeq; ++s) {
      EXPECT_EQ(in[s], TokenAt(r, s));
      for (uint64_t j = 0; j < kK; ++j) {
        const uint64_t sj = s * kK + j;
        EXPECT_EQ(ValueAt<int32_t>(slot, 4 * kSeq + 4 * sj),
                  TeacherId(r, s, j));
        EXPECT_EQ(ValueAt<float>(slot, 4 * kSeq + 4 * kSeq * kK + 4 * sj),
                  TeacherProb(r, s, j, kSeq));
      }
    }
  };
  ASSERT_OK_AND_ASSIGN(Dataset tail_split, SoftCorpus(3, kSeq, kK));
  ASSERT_OK_AND_ASSIGN(Dataset tail, tail_split.SplitValidation(0.34));
  EXPECT_EQ(tail.num_samples(), 1u);
  EXPECT_EQ(tail.soft_k(), kK);
  EXPECT_EQ(tail.soft_temperature_bits(), kTwoBits);
  served(tail, 2);
  served(tail_split, 0);
  served(tail_split, 1);

  ASSERT_OK_AND_ASSIGN(Dataset named_split, SoftCorpus(4, kSeq, kK));
  ASSERT_OK_AND_ASSIGN(Dataset held, named_split.SplitHeldOut({0, 2}, 0x5));
  EXPECT_EQ(held.soft_k(), kK);
  EXPECT_EQ(held.soft_temperature_bits(), kTwoBits);
  served(held, 0);
  served(held, 2);
  served(named_split, 1);
  served(named_split, 3);
  ScopedTempDir dir;
  const std::string path = dir.File("held.sds");
  ASSERT_OK(held.SaveToFile(path));
  ASSERT_OK_AND_ASSIGN(Dataset reloaded, Dataset::LoadFromFile(path));
  EXPECT_EQ(reloaded.soft_k(), kK);
  served(reloaded, 0);
  served(reloaded, 2);

  // Records 0 and 2 share their ids, not their teacher blocks: twins.
  std::vector<int32_t> tokens = SoftTokens(3, kSeq);
  for (uint64_t j = 0; j <= kSeq; ++j)
    tokens[2 * (kSeq + 1) + j] = TokenAt(0, j);
  ASSERT_OK_AND_ASSIGN(
      Dataset twins,
      Dataset::FromTokens(tokens, 3, kSeq, {}, 0, SoftFixture(3, kSeq, kK)));
  EXPECT_EQ(twins.HeldOutTwins({2}), 1u);
  EXPECT_EQ(twins.HeldOutTwins({1}), 0u);
}

TEST(DatasetSoft, ValidateSoftLabelsBoundsTheIdsAndTheRestExactly) {
  // The feeder contract's value half (VerifyFeederContract): every teacher
  // id below the bound, and with rest_is_zero every rest exactly 0. The
  // verdict is cached, and re-proven after a split.
  ASSERT_OK_AND_ASSIGN(Dataset d, SoftCorpus(3, 3, 2));  // ids up to 221
  EXPECT_OK(d.ValidateSoftLabels(222, false));
  EXPECT_OK(d.ValidateSoftLabels(0, false));  // no bound
  EXPECT_ERROR_CONTAINS(
      d.ValidateSoftLabels(221, false),
      "teacher id 221 at record 2, position 2 outside [0, 221)");
  EXPECT_ERROR_CONTAINS(
      d.ValidateSoftLabels(100, false),
      "teacher id 100 at record 1, position 0 outside [0, 100)");
  EXPECT_ERROR_CONTAINS(
      d.ValidateSoftLabels(0, true),
      "the teacher kept all 2 classes, which leaves no rest mass, but record "
      "0, position 0 carries 0.4921875");
  ASSERT_OK_AND_ASSIGN(Dataset tail, d.SplitValidation(0.34));  // record 2
  EXPECT_OK(d.ValidateSoftLabels(200, false));
  EXPECT_ERROR_CONTAINS(tail.ValidateSoftLabels(200, false), "teacher id 200");
  // A teacher that kept every class leaves exactly 0.
  SoftLabels all = SoftFixture(1, 2, 2);
  for (uint64_t s = 0; s < 2; ++s) {
    all.probs[s * 2 + 1] = 0.5f;
    all.rest[s] = 0.0f;
  }
  ASSERT_OK_AND_ASSIGN(Dataset full,
                       Dataset::FromTokens(SoftTokens(1, 2), 1, 2, {}, 0, all));
  EXPECT_OK(full.ValidateSoftLabels(0, true));
  // Without soft labels there is nothing to bound.
  ASSERT_OK_AND_ASSIGN(Dataset plain,
                       Dataset::FromTokens(SoftTokens(1, 2), 1, 2));
  EXPECT_OK(plain.ValidateSoftLabels(1, true));
  EXPECT_FALSE(plain.soft_labels());
  EXPECT_EQ(plain.soft_k(), 0u);
  EXPECT_EQ(plain.soft_temperature_bits(), 0u);
}

TEST(DatasetFormats, EarlierVersionsLoadAndSaveByteIdentical) {
  // v1 (class and dense feature rows), v2 (token records), v3 (a masked
  // corpus) and v4: the fuzz seeds, written by test/fuzz/make_seeds.py from
  // integers — another writer than this one — load and save back to the
  // very bytes. And v3's two other forms written here: an unmasked token
  // corpus naming its tokenizer, and feature rows naming one.
  ScopedTempDir dir;
  const std::string in = dir.File("in.sds"), out = dir.File("out.sds");
  auto round_trip = [&](const std::vector<uint8_t>& bytes, const char* what) {
    WriteBytes(in, bytes);
    auto loaded = Dataset::LoadFromFile(in);
    if (!loaded) {
      ADD_FAILURE(std::string(what) + ": " + loaded.error());
      return;
    }
    if (auto ok = loaded->SaveToFile(out); !ok) {
      ADD_FAILURE(std::string(what) + ": " + ok.error());
      return;
    }
    if (ReadFile(out) != bytes)
      ADD_FAILURE(std::string(what) + ": bytes moved");
  };
  const std::string seeds = seeml::testing::RepoRoot() + "/test/fuzz/seeds/";
  for (const char* seed : {"sds-class", "sds-dense", "sds-tokens", "sds-masked",
                           "sds-segments", "sds-soft"}) {
    std::vector<uint8_t> bytes = ReadFile(seeds + seed);
    ASSERT_GT(bytes.size(), size_t{40});
    bytes.erase(bytes.begin());  // the fuzz harness's arm selector
    round_trip(bytes, seed);
  }
  EXPECT_EQ(ValueAt<uint32_t>(ReadFile(seeds + "sds-class"), 5), 1u);
  EXPECT_EQ(ValueAt<uint32_t>(ReadFile(seeds + "sds-tokens"), 5), 2u);
  EXPECT_EQ(ValueAt<uint32_t>(ReadFile(seeds + "sds-masked"), 5), 3u);
  EXPECT_EQ(ValueAt<uint32_t>(ReadFile(seeds + "sds-soft"), 5), 4u);
  ASSERT_OK_AND_ASSIGN(Dataset named,
                       Dataset::FromTokens(SoftTokens(2, 3), 2, 3, {}, 0xFEED));
  ASSERT_OK(named.SaveToFile(out));
  const std::vector<uint8_t> named_bytes = ReadFile(out);
  EXPECT_EQ(ValueAt<uint32_t>(named_bytes, 4), 3u);
  round_trip(named_bytes, "v3 tokens with a tokenizer");
  ASSERT_OK_AND_ASSIGN(Dataset rows, TinyClassDataset());
  rows.set_tokenizer_hash(0xBEEF);
  ASSERT_OK(rows.SaveToFile(out));
  const std::vector<uint8_t> rows_bytes = ReadFile(out);
  EXPECT_EQ(ValueAt<uint32_t>(rows_bytes, 4), 3u);
  round_trip(rows_bytes, "v3 feature rows with a tokenizer");
}

}  // namespace
