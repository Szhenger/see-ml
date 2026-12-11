#ifndef SEEML_RUNTIME_PIPELINE_DATASET_H_
#define SEEML_RUNTIME_PIPELINE_DATASET_H_

#include <bit>
#include <cstdint>
#include <expected>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

#include "source/language/dataset_format.h"

// =============================================================================
// SDS — SeeML Dataset format: fixed-shape samples for the AOT training loop.
//
// The on-disk layout (versions 1 to 4: the 40-byte header, the v3 tail —
// tokenizer identity, flags, two words that v4 reads as the soft labels'
// k and temperature — and the two record kinds, token records carrying a
// per-position loss mask under the v3 flag or a teacher's sparse
// next-token block under v4's) is stated once, in
// source/language/dataset_format.h, which this header includes; the
// Dataset reads it, writes it and serves it.
//
// Batches are served sequentially with wraparound, or — with EnableShuffle —
// through a seeded permutation that is re-drawn every epoch. Both modes are
// deterministic and allocation-free per batch, matching the closed-world
// execution contract (the permutation buffer is allocated once, up front).
// =============================================================================

namespace seeml::update_rt {

// The on-disk constants are the format's own statement
// (source/language/dataset_format.h), shared with the compiler's data
// path; the names stay available here for the runtime and its tests.
using seeml::update::kSdsFlagMasked;
using seeml::update::kSdsFlagSoftLabels;
using seeml::update::kSdsHeaderBytes;
using seeml::update::kSdsHeaderBytesV3;
using seeml::update::kSdsIgnoreLabel;
using seeml::update::kSdsLabelKindMax;
using seeml::update::kSdsMagic;
using seeml::update::kSdsMinVersion;
using seeml::update::kSdsSoftKMax;
using seeml::update::kSdsSoftVersion;
using seeml::update::kSdsVersion;
using seeml::update::SdsFlagsMask;
using seeml::update::SdsHeaderBytes;
using seeml::update::SdsMaskBytes;
using seeml::update::SdsSoftBytes;

/// SDS v4 (context distillation): a token corpus's soft labels as
/// Dataset::FromTokens takes them — per position `k` distinct teacher ids,
/// their probabilities and the rest mass, record-major then position-major
/// (ids[(r * seq + s) * k + j], rest[r * seq + s]), and the f32 bits of the
/// temperature the teacher was read at. k == 0: none.
struct SoftLabels {
  uint32_t k = 0;
  uint32_t temperature_bits = 0;
  std::vector<int32_t> ids;  // records x seq x k
  std::vector<float> probs;  // records x seq x k
  std::vector<float> rest;   // records x seq
};

class Dataset {
 public:
  [[nodiscard]] static std::expected<Dataset, std::string> LoadFromFile(
      const std::string& path);

  /// In-memory construction (tests / embedded corpora). `labels` is raw label
  /// bytes laid out per-sample exactly as in the file format.
  [[nodiscard]] static std::expected<Dataset, std::string> FromMemory(
      std::vector<float> inputs, std::vector<uint8_t> labels,
      uint64_t num_samples, uint64_t input_dim, uint32_t label_kind,
      uint64_t label_dim);

  /// Token-corpus construction (input_kind 1): `tokens` holds num_records
  /// sequences of (seq + 1) non-negative i32 token ids each. Inputs are a
  /// record's tokens[0..seq); the next-token class labels are the shifted
  /// view tokens[1..seq] — derived, never stored. `soft` (SDS v4) is held
  /// to the rules LoadFromFile holds a file's block to, and never travels
  /// with a mask.
  [[nodiscard]] static std::expected<Dataset, std::string> FromTokens(
      std::vector<int32_t> tokens, uint64_t num_records, uint64_t seq,
      std::vector<uint8_t> mask = {}, uint64_t tokenizer_hash = 0,
      SoftLabels soft = {});

  uint64_t num_samples() const { return num_samples_; }
  /// SDS v3: the tokenizer the records were encoded by (0 = none named),
  /// and whether the records carry a per-position loss mask.
  uint64_t tokenizer_hash() const { return tokenizer_hash_; }
  bool masked() const { return !mask_.empty(); }
  /// SDS v4: the teacher's top-k per position (0 = no soft labels) and the
  /// f32 bits of the temperature it was read at (0 without soft labels).
  uint32_t soft_k() const { return soft_k_; }
  uint32_t soft_temperature_bits() const { return soft_temperature_bits_; }
  bool soft_labels() const { return soft_k_ != 0; }
  /// ContentHash64 of the SDS file this was loaded from (the corpus identity
  /// a v22 plan pins, kDataFlagCorpusPinned); 0 for a dataset built in memory.
  uint64_t content_hash() const { return content_hash_; }
  /// Token corpora: the positions the loss counts — every one (records x
  /// seq) for an unmasked corpus, the mask's ones for a masked one.
  uint64_t target_positions() const;
  /// Token corpora: `fn(id)` for every id the records hold, in order.
  template <class F>
  void each_token(F&& fn) const {
    for (const int32_t id : tokens_) fn(id);
  }
  void set_tokenizer_hash(uint64_t h) { tokenizer_hash_ = h; }
  /// A corpus built in memory from raw text (#202): the ContentHash64 of the
  /// canonical SDS its ingest produced — the hash LoadFromFile would take of
  /// that file, and the one a plan compiled from the same text pins.
  void set_content_hash(uint64_t h) { content_hash_ = h; }
  /// The identity of the shuffle stream: the folded seed EnableShuffle
  /// started from, 0 when serving is sequential. Two datasets with equal
  /// origins (and sizes) serve the same permutations — what a checkpoint
  /// binds a resume to (E9, #92).
  uint64_t shuffle_origin() const { return shuffle_origin_; }
  uint64_t input_dim() const { return input_dim_; }
  uint32_t label_kind() const { return label_kind_; }
  uint32_t input_kind() const { return input_kind_; }
  uint64_t label_bytes_per_sample() const;

  /// The entropy, in nats, of the class labels this dataset serves: the
  /// cross-entropy of a predictor that ignores its input and answers the
  /// labels' own frequencies — the loss an input-blind model reaches, the
  /// level a trained model's loss is read against (S0 #146). For a token
  /// corpus the labels are each record's next tokens (positions 1..seq).
  /// Nothing for a corpus without class labels.
  std::optional<double> LabelEntropyNats() const;

  /// Checks every class-index label lies in [0, num_classes) — the training
  /// kernels index rows of size num_classes with these values. No-op for
  /// non-class label kinds or num_classes == 0.
  [[nodiscard]] std::expected<void, std::string> ValidateClassLabels(
      uint64_t num_classes) const;

  /// SDS v4: every teacher id lies below `bound` (0 = no bound) and, with
  /// `rest_is_zero` — a teacher that kept every class, k == C, leaves no
  /// rest — every rest mass is exactly 0. A no-op without soft labels.
  /// Cached as ValidateClassLabels' verdict is: one scan answers every
  /// bound until a split hands records to another dataset.
  [[nodiscard]] std::expected<void, std::string> ValidateSoftLabels(
      uint64_t bound, bool rest_is_zero) const;

  /// Copies the next `batch` samples (with wraparound) into the plan's I/O
  /// slots. `label_slot` may be null when the plan takes no labels
  /// (pure distillation). For token corpora, `batch` counts token ROWS
  /// (the plan's batch): it must be a whole number of records
  /// (batch % input_dim == 0, the feeder contract's job), the input slot
  /// receives i32 token ids, and the label slot receives the derived
  /// next-token ids. `label_bytes` is the label slot's size: a soft-labelled
  /// corpus fills a slot of batch * (8 + 8k) bytes (label_kind 3) with the
  /// labels and then the teacher block, structure of arrays over the N =
  /// batch rows — i32 labels[N], i32 ids[N*k], f32 probs[N*k], f32
  /// rest[N]; a slot of any other size receives the labels alone.
  void FillBatch(uint64_t batch, float* input_slot, uint8_t* label_slot,
                 uint64_t label_bytes = 0);

  /// Restarts batch serving from the beginning of the current order (the
  /// current permutation, if shuffling). Evaluation passes rewind first so
  /// every pass consumes the identical sample multiset regardless of where
  /// earlier passes left the cursor.
  void Rewind() { cursor_ = 0; }

  /// Switches batch serving to a seeded random permutation, re-shuffled at
  /// every epoch boundary. Deterministic for a given (seed, epoch) pair.
  void EnableShuffle(uint64_t seed);

  /// Opaque serving-position snapshot: the cursor plus the permutation
  /// epoch it indexes. Trivially cheap — no permutation is copied.
  struct ServingPos {
    uint64_t cursor = 0;
    uint64_t epoch = 0;
  };
  ServingPos SaveServingPos() const { return {cursor_, epoch_}; }

  /// Restores a snapshot taken earlier on this dataset. The batch feeder
  /// un-consumes its staged-but-unserved batch at teardown with this, so
  /// the cursor always reads "exactly the batches the engine consumed" at
  /// any thread count — pipelining must never be observable in the serving
  /// sequence. When the epoch moved past the snapshot, the permutation is
  /// replayed deterministically from the shuffle seed.
  void RestoreServingPos(ServingPos pos);

  /// Advances the serving position as though `rows` batch rows had already
  /// been served — the checkpoint-resume replay (the engine passes
  /// restored_step × batch). The row-to-cursor exchange rate is the
  /// dataset's own: token corpora serve one *record* per seq_len rows,
  /// float corpora one sample per row. Token plans compile batch as a
  /// whole number of sequences, so `rows` must divide into whole records;
  /// a remainder is an error, never a silent truncation.
  [[nodiscard]] std::expected<void, std::string> SkipServed(uint64_t rows);

  /// Splits off the LAST `fraction` of samples (before any shuffling) as a
  /// held-out validation set, removing them from this dataset. Deterministic:
  /// the same file and fraction always produce the same split. At least one
  /// sample stays on each side.
  /// Splits off the records at `held` (sorted ascending, distinct, each
  /// below num_samples, at least one left on each side) as the validation
  /// set — the compiled split (S3 #149): the indices come from
  /// HeldOutIndices(num_samples, seed, frac) and `split_hash` is their
  /// SplitHash, recorded on both halves for the feeder contract. Before any
  /// shuffling.
  [[nodiscard]] std::expected<Dataset, std::string> SplitHeldOut(
      const std::vector<uint64_t>& held, uint64_t split_hash);
  uint64_t split_hash() const { return split_hash_; }

  /// Of the records at `held` (sorted ascending, distinct, each below
  /// num_samples), how many are byte-identical to a record not held — the
  /// same ids and mask, or the same features and labels (#222). What the
  /// compiler reports of a split it cannot change: a given SDS is pinned
  /// by its hash. Exact equality alone; a near-duplicate is not a twin.
  uint64_t HeldOutTwins(const std::vector<uint64_t>& held) const;

  [[nodiscard]] std::expected<Dataset, std::string> SplitValidation(
      double fraction);

  /// Serializes to the .sds file format.
  [[nodiscard]] std::expected<void, std::string> SaveToFile(
      const std::string& path) const;

 private:
  Dataset() = default;

  void Reshuffle();
  /// The mask rule shared by FromTokens and LoadFromFile: bytes 0 or 1,
  /// every record with at least one target.
  [[nodiscard]] static std::expected<void, std::string> CheckMask(
      const std::vector<uint8_t>& mask, uint64_t num_records, uint64_t seq);
  /// The soft-label rule shared by FromTokens and LoadFromFile (SDS v4),
  /// over the block this dataset holds: per position, ids non-negative and
  /// distinct, every probability and the rest mass in [0, 1], their sum
  /// within (k + 2) * 2^-22 of 1. The first offender is named by record and
  /// position. (The bound against a model's vocabulary is the feeder
  /// contract's: ValidateSoftLabels.)
  [[nodiscard]] std::expected<void, std::string> CheckSoftBlock() const;
  /// LoadFromFile's v4 records: num_samples_ records of `record_bytes`
  /// each — the ids, then the teacher block — read from `f` into the
  /// stores (tokens_ sized by the caller), then CheckSoftBlock.
  [[nodiscard]] std::expected<void, std::string> ReadSoftRecords(
      std::istream& f, uint64_t record_bytes);
  /// The soft labels' extent — the largest id, whether any rest mass is
  /// nonzero — taken once and cached for ValidateSoftLabels.
  void ScanSoftLabels() const;

  std::vector<float> inputs_;    // num_samples * input_dim (input_kind 0)
  std::vector<uint8_t> labels_;  // num_samples * label_bytes_per_sample
  // Token corpora (input_kind 1): num_samples records of (input_dim + 1)
  // ids each. A separate store — punning i32 bits through float storage
  // would risk NaN-signaling mutation on copies.
  std::vector<int32_t> tokens_;
  // SDS v3: num_samples x input_dim mask bytes (1 = a target position),
  // non-empty exactly for a masked corpus (masked() is this vector's
  // emptiness — no second bit to keep in step); the tokenizer identity the
  // records carry.
  std::vector<uint8_t> mask_;
  // SDS v4: the teacher's block, record-major then position-major — k ids
  // and k probabilities, then one rest mass, per position — non-empty
  // exactly when soft_k_ != 0.
  std::vector<int32_t> soft_ids_;  // num_samples x input_dim x soft_k
  std::vector<float> soft_probs_;  // num_samples x input_dim x soft_k
  std::vector<float> soft_rest_;   // num_samples x input_dim
  uint32_t soft_k_ = 0;
  uint32_t soft_temperature_bits_ = 0;
  uint64_t tokenizer_hash_ = 0;
  uint64_t content_hash_ = 0;
  uint64_t split_hash_ = 0;
  uint64_t num_samples_ = 0;
  uint64_t input_dim_ = 0;
  uint32_t label_kind_ = 0;
  uint32_t input_kind_ = 0;
  uint64_t label_dim_ = 0;
  uint64_t cursor_ = 0;
  // ValidateClassLabels' verdict, cached (E5, #84): the largest bound the
  // labels have been proven under, 0 = not yet scanned. The engine
  // validates on every Train and every Evaluate — up to four full-corpus
  // scans per update of data that cannot change between them (the corpus
  // is immutable once built; a split hands its tail to a NEW dataset,
  // which starts unproven, and a subset of proven labels stays proven).
  // The cache stores the exact extent, so a later call with a different
  // class count is answered correctly without a rescan either.
  mutable int64_t proven_min_label_ = 0;
  mutable int64_t proven_max_label_ = -1;
  mutable bool labels_scanned_ = false;
  // ValidateSoftLabels' extent, cached the same way: the largest teacher id
  // (the ids are non-negative by construction) and whether any rest mass is
  // nonzero; reset where labels_scanned_ is.
  mutable int64_t soft_max_id_ = -1;
  mutable bool soft_rest_nonzero_ = false;
  mutable bool soft_scanned_ = false;

  // Shuffled serving order; empty when shuffling is disabled.
  std::vector<uint64_t> order_;
  uint64_t shuffle_state_ = 0;   // splitmix64 state; 0 = shuffling off
  uint64_t shuffle_origin_ = 0;  // state EnableShuffle started from (replay)
  uint64_t epoch_ = 0;           // permutations drawn beyond the first
};

}  // namespace seeml::update_rt

#endif  // SEEML_RUNTIME_PIPELINE_DATASET_H_
