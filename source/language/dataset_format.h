#ifndef SEEML_SOURCE_LANGUAGE_DATASET_FORMAT_H_
#define SEEML_SOURCE_LANGUAGE_DATASET_FORMAT_H_

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "source/plan/instruction.h"

// =============================================================================
// SDS — SeeML Dataset format: the on-disk constants (S2 #148 moved them here
// from runtime/pipeline/dataset.h, so the compiler's data path can write a
// canonical corpus with the one statement of the format the device reads).
//
// Layout (little-endian):
//   u32 magic "SDS1"; u32 version (1, 2, 3 or 4)
//   u64 num_samples; u64 input_dim
//   u32 label_kind (0 = none, 1 = class index i32, 2 = dense f32)
//   u32 input_kind (v2: 0 = f32 feature rows, 1 = i32 token records;
//                   the word was header padding in v1, always 0)
//   u64 label_dim (dense labels only)
//   v3 appends: u64 tokenizer_hash (the SMF tokenizer section the ids came
//               from; 0 = the corpus names none); u32 flags (bit 0 = token
//               records carry a loss mask); u32 reserved (0); u64 reserved (0)
//   v4 (context distillation) is v3 with bit 1 of the flags set, which it
//               requires: token records carry the teacher's sparse
//               next-token distribution, and the reserved words name it —
//               the u32 is soft_k (in [1, kSdsSoftKMax]), the u64's low half
//               the f32 bits of the teacher's temperature (finite, within
//               [kKlTemperatureMin, kKlTemperatureMax]), its high half 0
//   records[num_samples]:
//     input_kind 0:  f32 input[input_dim], then the label (i32 class,
//                    f32[label_dim] dense, nothing for kind 0)
//     input_kind 1:  i32 tokens[input_dim + 1] and NO stored label — the
//                    record is one sequence; inputs are tokens[0..S) and
//                    the class labels are the shifted view tokens[1..S],
//                    derived at serving time (label_kind must be 1); under
//                    the mask flag, then u8 mask[S] padded to 4 bytes (1 =
//                    the next token is a loss target, 0 = the feeder stages
//                    the label kSdsIgnoreLabel the masked loss ignores;
//                    every record keeps at least one target); under the
//                    soft-label flag (v4), then i32 ids[S*k], f32 probs[S*k]
//                    (position-major: position s, slot j at s*k + j) and f32
//                    rest[S] — teacher position s predicts tokens[s + 1]:
//                    its top-k ids (distinct, non-negative), their
//                    probabilities and the mass of every other id, each in
//                    [0, 1], summing to 1 within (k + 2) * 2^-22. Not yet
//                    beside the mask: a soft-labelled corpus carries none.
//   The sample section fills the file exactly; a writer emits the lowest
//   version that carries its content.
// =============================================================================

namespace seeml::update {

inline constexpr uint32_t kSdsMagic = 0x31534453;  // "SDS1" little-endian
inline constexpr uint32_t kSdsVersion = 4;
inline constexpr uint32_t kSdsMinVersion = 1;
inline constexpr uint64_t kSdsHeaderBytes = 40;  // v1 and v2
inline constexpr uint64_t kSdsHeaderBytesV3 = 64;
inline constexpr uint32_t kSdsFlagMasked = 1u << 0;
// SDS v4 (context distillation): the records carry the teacher's sparse
// next-token distribution — per position k ids, k probabilities and the rest
// mass (i32 ids[S*k], f32 probs[S*k], f32 rest[S] after the tokens).
inline constexpr uint32_t kSdsFlagSoftLabels = 1u << 1;
inline constexpr uint32_t kSdsSoftKMax = 256;
inline constexpr uint32_t kSdsSoftVersion = 4;
inline constexpr uint64_t SdsSoftBytes(uint64_t seq, uint64_t k) {
  return 8 * seq * k + 4 * seq;
}
inline constexpr uint64_t SdsHeaderBytes(uint32_t version) {
  return version >= 3 ? kSdsHeaderBytesV3 : kSdsHeaderBytes;
}
/// The flags a header of `version` may carry: none before v3, the mask in
/// v3, and in v4 the soft labels (which it requires) and the mask.
inline constexpr uint32_t SdsFlagsMask(uint32_t version) {
  return version >= kSdsSoftVersion ? kSdsFlagMasked | kSdsFlagSoftLabels
         : version == 3             ? kSdsFlagMasked
                                    : 0u;
}
/// A teacher temperature the soft labels may name: the f32 bits of a finite
/// value within the distillation range the plan's KL words take.
inline bool SdsSoftTemperatureOk(uint32_t bits) {
  const float t = std::bit_cast<float>(bits);
  return std::isfinite(t) && t >= kKlTemperatureMin && t <= kKlTemperatureMax;
}
/// Why the tail of a v3 or v4 header (its flags and the two words after
/// them) is not one the format defines; nullptr when it is. v3 keeps both
/// words zero, so a later meaning can never be misread; v4 reads them as
/// soft_k and the temperature's bits.
inline const char* SdsTailViolation(uint32_t version, uint32_t flags,
                                    uint32_t word0, uint64_t word1) {
  if (version < kSdsSoftVersion && (word0 != 0 || word1 != 0))
    return "reserved SDS header words are not zero";
  if (flags & ~SdsFlagsMask(version)) return "unknown SDS flags";
  if (version < kSdsSoftVersion) return nullptr;
  if ((flags & kSdsFlagSoftLabels) == 0)
    return "an SDS v4 header must carry the soft-label flag";
  if (flags & kSdsFlagMasked)
    return "a soft-labelled corpus carries no loss mask (not yet)";
  if (word0 == 0 || word0 > kSdsSoftKMax) return "soft_k is outside [1, 256]";
  if ((word1 >> 32) != 0)
    return "the high half of the soft temperature word is not zero";
  if (!SdsSoftTemperatureOk(static_cast<uint32_t>(word1)))
    return "the soft labels' temperature is not a finite value in [1e-3, 1e3]";
  return nullptr;
}
static_assert(kSdsSoftKMax == 256 && kKlTemperatureMin == 1e-3f &&
                  kKlTemperatureMax == 1e3f,
              "SdsTailViolation spells the bounds");
inline constexpr uint64_t SdsMaskBytes(uint64_t seq) {
  return (seq + 3) & ~uint64_t{3};
}
// label_kind: 0 none, 1 class index (i32), 2 dense f32[label_dim].
inline constexpr uint32_t kSdsLabelKindMax = 2;
/// The staged label of a masked-out position.
inline constexpr int32_t kSdsIgnoreLabel = -1;

static_assert(std::endian::native == std::endian::little,
              "SDS serialization assumes a little-endian host.");

/// The version a token corpus is written at: v4 when it carries soft labels
/// (`soft_k` != 0), v3 when it names its tokenizer or carries a mask, else
/// the v2 bytes every earlier writer produced.
inline constexpr uint32_t SdsTokenVersion(uint64_t tokenizer_hash, bool masked,
                                          uint32_t soft_k = 0) {
  if (soft_k != 0) return kSdsSoftVersion;
  return (tokenizer_hash != 0 || masked) ? 3u : 2u;
}

/// A token corpus's soft labels as the writer takes them (SDS v4): `k` ids,
/// k probabilities and one rest mass per position, record-major then
/// position-major (ids[(r * seq + s) * k + j], rest[r * seq + s]), and the
/// f32 bits of the teacher's temperature. k == 0: none.
struct SdsSoftBlock {
  uint32_t k = 0;
  uint32_t temperature_bits = 0;
  const int32_t* ids = nullptr;  // records x seq x k
  const float* probs = nullptr;  // records x seq x k
  const float* rest = nullptr;   // records x seq
};

/// Writes a token corpus — the header, then `records` records of `seq + 1`
/// ids each from `ids` and, when `masked`, each record's `seq` mask bytes
/// (from `mask`, records x seq) padded to 4, or, with `soft.k` != 0 (never
/// beside a mask), each record's teacher block — through `put(const void*,
/// size_t)`: byte for byte the same whether `put` appends to a buffer (the
/// compiler's ingest, whose bytes the plan is pinned to) or writes a stream
/// (Dataset::SaveToFile). The one statement of the token record layout. The
/// block is written as given: a writer that canonicalized it would move the
/// bytes (and the hash) of a corpus it only saved.
template <class Put>
void WriteSdsTokenCorpus(Put&& put, uint64_t records, uint64_t seq,
                         uint64_t tokenizer_hash, bool masked,
                         const int32_t* ids, const uint8_t* mask,
                         const SdsSoftBlock& soft = {}) {
  const uint32_t version = SdsTokenVersion(tokenizer_hash, masked, soft.k);
  const uint32_t label_kind = 1, input_kind = 1;
  const uint32_t flags =
      (masked ? kSdsFlagMasked : 0) | (soft.k != 0 ? kSdsFlagSoftLabels : 0);
  // The tail's two words: zero through v3, soft_k and the temperature in v4.
  const uint32_t word0 = soft.k;
  const uint64_t word1 = soft.k != 0 ? soft.temperature_bits : 0;
  const uint64_t label_dim = 0;
  put(&kSdsMagic, 4);
  put(&version, 4);
  put(&records, 8);
  put(&seq, 8);
  put(&label_kind, 4);
  put(&input_kind, 4);
  put(&label_dim, 8);
  if (version >= 3) {
    put(&tokenizer_hash, 8);
    put(&flags, 4);
    put(&word0, 4);
    put(&word1, 8);
  }
  const uint64_t rec = seq + 1;
  if (soft.k != 0) {
    // Each record's ids, then its teacher block: ids, probs, rest.
    const uint64_t sk = seq * soft.k;
    for (uint64_t r = 0; r < records; ++r) {
      put(ids + r * rec, static_cast<size_t>(rec * sizeof(int32_t)));
      put(soft.ids + r * sk, static_cast<size_t>(sk * sizeof(int32_t)));
      put(soft.probs + r * sk, static_cast<size_t>(sk * sizeof(float)));
      put(soft.rest + r * seq, static_cast<size_t>(seq * sizeof(float)));
    }
    return;
  }
  if (!masked) {
    // One contiguous i32 block; labels are derived, never stored.
    put(ids, static_cast<size_t>(records * rec * sizeof(int32_t)));
    return;
  }
  const uint8_t pad[4] = {0, 0, 0, 0};
  const uint64_t pad_bytes = SdsMaskBytes(seq) - seq;
  for (uint64_t r = 0; r < records; ++r) {
    put(ids + r * rec, static_cast<size_t>(rec * sizeof(int32_t)));
    put(mask + r * seq, static_cast<size_t>(seq));
    if (pad_bytes != 0) put(pad, static_cast<size_t>(pad_bytes));
  }
}

}  // namespace seeml::update

#endif  // SEEML_SOURCE_LANGUAGE_DATASET_FORMAT_H_
