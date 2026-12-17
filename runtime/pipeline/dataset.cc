#include "runtime/pipeline/dataset.h"

#include "runtime/diagnostics/feeding/error.h"
#include "runtime/storage/durable_io.h"
#include "source/contract/split.h"
#include "source/identity/hash.h"
#include "source/plan/instruction.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <fstream>
#include <optional>
#include <type_traits>

namespace seeml::update_rt {

namespace {

// Overflow-checked u64 multiply for validating file-supplied sizes.
bool MulU64(uint64_t a, uint64_t b, uint64_t* out) {
  if (b != 0 && a > UINT64_MAX / b) return false;
  *out = a * b;
  return true;
}

/// A value for a diagnostic: every digit an f32 (or the f64 sum of some)
/// needs to be read back exactly.
std::string NumberText(double v) {
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}

}  // namespace

uint64_t Dataset::target_positions() const {
  if (input_kind_ != 1) return 0;
  if (mask_.empty()) return num_samples_ * input_dim_;
  uint64_t n = 0;
  for (const uint8_t m : mask_) n += m;
  return n;
}

uint64_t Dataset::label_bytes_per_sample() const {
  // Token records derive one class label per POSITION, so a record's label
  // payload is input_dim (= seq) i32s — the shifted token view.
  if (input_kind_ == 1) return input_dim_ * sizeof(int32_t);
  switch (label_kind_) {
    case 1:
      return sizeof(int32_t);
    case 2:
      return label_dim_ * sizeof(float);
    default:
      return 0;
  }
}

std::expected<Dataset, std::string> Dataset::FromTokens(
    std::vector<int32_t> tokens, uint64_t num_records, uint64_t seq,
    std::vector<uint8_t> mask, uint64_t tokenizer_hash, SoftLabels soft) {
  Dataset d;
  d.input_kind_ = 1;
  d.label_kind_ = 1;  // derived next-token class ids
  d.num_samples_ = num_records;
  d.input_dim_ = seq;
  d.tokens_ = std::move(tokens);
  d.tokenizer_hash_ = tokenizer_hash;
  if (num_records == 0) return diag::feeding::Error("zero samples");
  if (seq == 0) return diag::feeding::Error("zero input dim");
  uint64_t want = 0;
  if (seq >= UINT64_MAX || !MulU64(num_records, seq + 1, &want) ||
      d.tokens_.size() != want)
    return diag::feeding::Error("token buffer size mismatch");
  for (uint64_t i = 0; i < want; ++i)
    if (d.tokens_[i] < 0)
      return diag::feeding::Error("negative token id at position " +
                                  std::to_string(i));
  if (!mask.empty()) {
    uint64_t positions = 0;
    if (!MulU64(num_records, seq, &positions) || mask.size() != positions)
      return diag::feeding::Error("mask buffer size mismatch");
    if (auto ok = CheckMask(mask, num_records, seq); !ok)
      return std::unexpected(ok.error());
    d.mask_ = std::move(mask);
  }
  if (soft.k == 0) {
    if (soft.temperature_bits != 0 || !soft.ids.empty() ||
        !soft.probs.empty() || !soft.rest.empty())
      return diag::feeding::Error("soft label arrays without a soft_k");
    return d;
  }
  // SDS v4's header rules, as a file's tail would state this corpus: k in
  // range, the temperature finite and in range, and no mask beside it.
  const uint32_t flags = kSdsFlagSoftLabels | (d.masked() ? kSdsFlagMasked : 0);
  if (const char* why = seeml::update::SdsTailViolation(
          kSdsSoftVersion, flags, soft.k, soft.temperature_bits))
    return diag::feeding::Error(why);
  uint64_t positions = 0, slots = 0;
  if (!MulU64(num_records, seq, &positions) ||
      !MulU64(positions, soft.k, &slots) || soft.ids.size() != slots ||
      soft.probs.size() != slots || soft.rest.size() != positions)
    return diag::feeding::Error("soft label buffer size mismatch");
  d.soft_k_ = soft.k;
  d.soft_temperature_bits_ = soft.temperature_bits;
  d.soft_ids_ = std::move(soft.ids);
  d.soft_probs_ = std::move(soft.probs);
  d.soft_rest_ = std::move(soft.rest);
  if (auto ok = d.CheckSoftBlock(); !ok) return std::unexpected(ok.error());
  return d;
}

std::expected<Dataset, std::string> Dataset::FromMemory(
    std::vector<float> inputs, std::vector<uint8_t> labels,
    uint64_t num_samples, uint64_t input_dim, uint32_t label_kind,
    uint64_t label_dim) {
  Dataset d;
  d.num_samples_ = num_samples;
  d.input_dim_ = input_dim;
  d.label_kind_ = label_kind;
  d.label_dim_ = label_dim;
  d.inputs_ = std::move(inputs);
  d.labels_ = std::move(labels);
  if (num_samples == 0) return diag::feeding::Error("zero samples");
  // Same admission checks as LoadFromFile: label_bytes_per_sample()
  // multiplies label_dim unchecked, so an unvalidated dim would wrap the
  // expected-size math and admit a mis-sized label buffer.
  if (input_dim == 0) return diag::feeding::Error("zero input dim");
  if (label_kind > 2) return diag::feeding::Error("unknown label kind");
  if (label_kind == 2 &&
      (label_dim == 0 || label_dim > UINT64_MAX / sizeof(float)))
    return diag::feeding::Error("label dim out of range");
  uint64_t want_inputs = 0, want_labels = 0;
  if (!MulU64(num_samples, input_dim, &want_inputs) ||
      d.inputs_.size() != want_inputs)
    return diag::feeding::Error("input buffer size mismatch");
  if (!MulU64(num_samples, d.label_bytes_per_sample(), &want_labels) ||
      d.labels_.size() != want_labels)
    return diag::feeding::Error("label buffer size mismatch");
  return d;
}

std::expected<void, std::string> Dataset::CheckMask(
    const std::vector<uint8_t>& mask, uint64_t num_records, uint64_t seq) {
  // Every mask byte is 0 or 1, and every record keeps at least one target:
  // a record with none would divide the masked loss by zero, so the
  // ingest drops such windows (S3 #149) and the loader refuses them.
  for (uint64_t r = 0; r < num_records; ++r) {
    bool any = false;
    for (uint64_t j = 0; j < seq; ++j) {
      const uint8_t m = mask[r * seq + j];
      if (m > 1)
        return diag::feeding::Error("a loss mask byte is not 0 or 1 (record " +
                                    std::to_string(r) + ")");
      any = any || m == 1;
    }
    if (!any)
      return diag::feeding::Error("record " + std::to_string(r) +
                                  " carries no target position");
  }
  return {};
}

std::expected<void, std::string> Dataset::CheckSoftBlock() const {
  // Per position: k distinct non-negative ids (an i32 >= 0 is below 2^31),
  // each probability and the rest mass in [0, 1] — written so NaN fails
  // too — and their sum, taken in f64, within (k + 2) * 2^-22 of 1: room
  // for the f32 rounding of k + 1 stored values. Canonical order (the
  // probabilities non-increasing, ties by ascending id) is the writers'
  // promise, not a rule: determinism needs only the fixed file.
  const uint64_t k = soft_k_, seq = input_dim_;
  const double tolerance = std::ldexp(static_cast<double>(k + 2), -22);
  std::vector<int32_t> sorted(static_cast<size_t>(k));
  for (uint64_t at = 0; at < num_samples_ * seq; ++at) {
    auto where = [&] {
      return "record " + std::to_string(at / seq) + ", position " +
             std::to_string(at % seq) + ": ";
    };
    const int32_t* ids = soft_ids_.data() + at * k;
    const float* probs = soft_probs_.data() + at * k;
    double sum = 0.0;
    for (uint64_t j = 0; j < k; ++j) {
      if (ids[j] < 0)
        return diag::feeding::Error(where() + "teacher id " +
                                    std::to_string(ids[j]) + " is negative");
      if (!(probs[j] >= 0.0f && probs[j] <= 1.0f))
        return diag::feeding::Error(where() + "teacher probability " +
                                    NumberText(probs[j]) + " (slot " +
                                    std::to_string(j) + ") is not in [0, 1]");
      sum += static_cast<double>(probs[j]);
    }
    std::copy(ids, ids + k, sorted.begin());
    std::sort(sorted.begin(), sorted.end());
    if (auto twin = std::adjacent_find(sorted.begin(), sorted.end());
        twin != sorted.end())
      return diag::feeding::Error(where() + "teacher id " +
                                  std::to_string(*twin) + " appears twice");
    const float rest = soft_rest_[at];
    if (!(rest >= 0.0f && rest <= 1.0f))
      return diag::feeding::Error(where() + "rest mass " + NumberText(rest) +
                                  " is not in [0, 1]");
    sum += static_cast<double>(rest);
    if (!(std::fabs(sum - 1.0) <= tolerance))
      return diag::feeding::Error(
          where() + "the teacher's probabilities and rest mass sum to " +
          NumberText(sum) + ", not 1 (within " + NumberText(tolerance) + ")");
  }
  return {};
}

std::expected<void, std::string> Dataset::ReadSoftRecords(
    std::istream& f, uint64_t record_bytes) {
  // Deinterleaved into the dataset's stores — ids, teacher ids, teacher
  // probabilities, rest — one record at a time, then held to the v4 rules
  // (docs/formats.md).
  const uint64_t seq = input_dim_, sk = seq * soft_k_;
  const uint64_t record_ids = (seq + 1) * sizeof(int32_t);
  soft_ids_.resize(num_samples_ * sk);
  soft_probs_.resize(num_samples_ * sk);
  soft_rest_.resize(num_samples_ * seq);
  std::vector<uint8_t> rec(static_cast<size_t>(record_bytes));
  for (uint64_t r = 0; r < num_samples_; ++r) {
    if (!f.read(reinterpret_cast<char*>(rec.data()),
                static_cast<std::streamsize>(rec.size())))
      return diag::feeding::Error("truncated inputs");
    const uint8_t* at = rec.data();
    std::memcpy(tokens_.data() + r * (seq + 1), at,
                static_cast<size_t>(record_ids));
    at += record_ids;
    std::memcpy(soft_ids_.data() + r * sk, at,
                static_cast<size_t>(sk * sizeof(int32_t)));
    at += sk * sizeof(int32_t);
    std::memcpy(soft_probs_.data() + r * sk, at,
                static_cast<size_t>(sk * sizeof(float)));
    at += sk * sizeof(float);
    std::memcpy(soft_rest_.data() + r * seq, at,
                static_cast<size_t>(seq * sizeof(float)));
  }
  return CheckSoftBlock();
}

std::expected<Dataset, std::string> Dataset::LoadFromFile(
    const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return diag::feeding::Error("cannot open '" + path + "'");

  // The file size bounds every allocation below: a corrupt header cannot ask
  // for more sample data than the file actually holds.
  f.seekg(0, std::ios::end);
  const std::streamoff end_pos = f.tellg();
  if (end_pos < 0) return diag::feeding::Error("cannot stat '" + path + "'");
  const uint64_t file_size = static_cast<uint64_t>(end_pos);
  f.seekg(0);

  auto read = [&](void* dst, size_t n) {
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
    return static_cast<bool>(f);
  };
  // The corpus identity a v22 plan pins (kDataFlagCorpusPinned):
  // ContentHash64 of the whole file, for feature rows and token records
  // alike, streamed one chunk at a time by the runtime's file hasher once
  // the records are in — the file is read twice, never held twice.
  auto finish = [&](Dataset& d) -> std::expected<Dataset, std::string> {
    auto h = HashFileContent(path);
    if (!h) return diag::feeding::Error("cannot hash '" + path + "'");
    d.content_hash_ = *h;
    return std::move(d);
  };

  uint32_t magic = 0, version = 0, label_kind = 0, input_kind = 0;
  uint64_t num_samples = 0, input_dim = 0, label_dim = 0;
  if (!read(&magic, 4) || magic != kSdsMagic)
    return diag::feeding::Error("bad magic in '" + path + "'");
  if (!read(&version, 4) || version < kSdsMinVersion || version > kSdsVersion)
    return diag::feeding::Error("unsupported version");
  if (!read(&num_samples, 8) || !read(&input_dim, 8) || !read(&label_kind, 4) ||
      !read(&input_kind, 4) || !read(&label_dim, 8))
    return diag::feeding::Error("truncated header");
  // v3 (S2 #148 / S3 #149): the tokenizer identity and the flags; the two
  // words after them must be zero so a later meaning can never be misread.
  // v4 is that later meaning: the soft labels' k and temperature.
  const uint64_t header_bytes = SdsHeaderBytes(version);
  uint64_t tokenizer_hash = 0, word1 = 0;
  uint32_t flags = 0, word0 = 0;
  if (version >= 3) {
    if (!read(&tokenizer_hash, 8) || !read(&flags, 4) || !read(&word0, 4) ||
        !read(&word1, 8))
      return diag::feeding::Error("truncated header");
    if (const char* why =
            seeml::update::SdsTailViolation(version, flags, word0, word1))
      return diag::feeding::Error(why);
  }

  Dataset d;
  d.tokenizer_hash_ = tokenizer_hash;
  const bool masked = (flags & kSdsFlagMasked) != 0;  // mask_ is read below
  // A v4 header alone carries the flag (SdsTailViolation), and with it a k
  // in [1, kSdsSoftKMax]: every size below is bounded before it multiplies.
  const bool soft = (flags & kSdsFlagSoftLabels) != 0;
  d.soft_k_ = soft ? word0 : 0;
  d.soft_temperature_bits_ = soft ? static_cast<uint32_t>(word1) : 0;
  d.num_samples_ = num_samples;
  d.input_dim_ = input_dim;
  d.label_kind_ = label_kind;
  d.label_dim_ = label_dim;
  d.input_kind_ = input_kind;
  if (num_samples == 0 || input_dim == 0)
    return diag::feeding::Error("empty dataset");
  if (label_kind > kSdsLabelKindMax)
    return diag::feeding::Error("unknown label kind");
  if (label_kind == 2 &&
      (label_dim == 0 || label_dim > UINT64_MAX / sizeof(float)))
    return diag::feeding::Error("label dim out of range");
  // The input_kind word was header padding in v1 (always zero); a nonzero
  // value there is corruption, and token corpora require the derived
  // next-token label discipline.
  if (input_kind > 1 || (version < 2 && input_kind != 0))
    return diag::feeding::Error("unknown input kind");
  if (masked && input_kind != 1)
    return diag::feeding::Error("a loss mask needs token records");
  if (soft && input_kind != 1)
    return diag::feeding::Error("soft labels need token records");
  // The sample section fills the file exactly (CR2's F19): trailing bytes
  // are not a corpus the writer meant, so they are refused, not ignored.
  auto exact_fill = [&](uint64_t payload) -> std::optional<std::string> {
    if (payload > file_size - header_bytes)
      return "sample section exceeds file size";
    if (payload != file_size - header_bytes)
      return "dataset payload does not fill the file: " +
             std::to_string(file_size - header_bytes - payload) +
             " trailing byte(s)";
    return std::nullopt;
  };
  if (input_kind == 1) {
    if (label_kind != 1 || label_dim != 0)
      return diag::feeding::Error(
          "token corpora derive next-token class labels (label_kind 1, "
          "label_dim 0)");
    // Records are (seq + 1) contiguous i32 ids with no stored label, and
    // under the mask flag a u8 mask[seq] padded to 4 bytes after them, or
    // under the soft-label flag the teacher block (never both).
    const uint64_t k = d.soft_k_;
    uint64_t extra = masked ? SdsMaskBytes(input_dim) : 0;
    uint64_t record_ids = 0, payload = 0;
    if (input_dim >= UINT64_MAX ||
        !MulU64(input_dim + 1, sizeof(int32_t), &record_ids) ||
        (soft && !MulU64(input_dim, 8 * k + 4, &extra)) ||
        record_ids > UINT64_MAX - extra ||
        !MulU64(num_samples, record_ids + extra, &payload) ||
        payload > file_size - header_bytes)
      return diag::feeding::Error("sample section exceeds file size");
    if (auto why = exact_fill(payload)) return diag::feeding::Error(*why);
    if (payload > SIZE_MAX)
      return diag::feeding::Error("dataset too large for this host");
    const uint64_t record_bytes = record_ids + extra;
    d.tokens_.resize(num_samples * (input_dim + 1));
    if (soft) {
      if (auto ok = d.ReadSoftRecords(f, record_bytes); !ok)
        return std::unexpected(ok.error());
    } else if (!masked) {
      if (!read(d.tokens_.data(), static_cast<size_t>(payload)))
        return diag::feeding::Error("truncated inputs");
    } else {
      d.mask_.resize(num_samples * input_dim);
      std::vector<uint8_t> rec(static_cast<size_t>(record_bytes));
      for (uint64_t r = 0; r < num_samples; ++r) {
        if (!read(rec.data(), rec.size()))
          return diag::feeding::Error("truncated inputs");
        std::memcpy(d.tokens_.data() + r * (input_dim + 1), rec.data(),
                    static_cast<size_t>(record_ids));
        std::memcpy(d.mask_.data() + r * input_dim, rec.data() + record_ids,
                    static_cast<size_t>(input_dim));
      }
      if (auto ok = CheckMask(d.mask_, num_samples, input_dim); !ok)
        return std::unexpected(ok.error());
    }
    for (const int32_t t : d.tokens_)
      if (t < 0) return diag::feeding::Error("negative token id");
    return finish(d);
  }

  // Overflow-safe sizing, cross-checked against the actual file size before
  // any allocation.
  const uint64_t lbytes = d.label_bytes_per_sample();
  uint64_t input_bytes = 0, payload = 0;
  if (!MulU64(input_dim, sizeof(float), &input_bytes) ||
      input_bytes > UINT64_MAX - lbytes ||
      !MulU64(num_samples, input_bytes + lbytes, &payload) ||
      payload > file_size - header_bytes)
    return diag::feeding::Error("sample section exceeds file size");
  if (auto why = exact_fill(payload)) return diag::feeding::Error(*why);
  // On 32-bit hosts size_t is narrower than the u64 the checks above ran
  // in: a corpus that cannot fit the address space must be refused here,
  // not silently truncated by the resize below.
  if (payload > SIZE_MAX)
    return diag::feeding::Error("dataset too large for this host");

  d.inputs_.resize(num_samples * input_dim);
  d.labels_.resize(num_samples * lbytes);

  if (lbytes == 0) {
    // No labels: the sample section is one contiguous f32 block — read it
    // straight into place, a single bulk transfer instead of one syscall
    // per sample.
    if (!read(d.inputs_.data(), num_samples * input_bytes))
      return diag::feeding::Error("truncated inputs");
    return finish(d);
  }

  // Interleaved records: stream fixed chunks of whole records through a
  // bounded buffer and deinterleave in memory. Bulk reads amortize the
  // stream overhead; the buffer bound keeps peak memory flat no matter how
  // large the corpus is.
  const uint64_t record = input_bytes + lbytes;
  constexpr uint64_t kChunkBudget = 256 * 1024;
  const uint64_t per_chunk = record >= kChunkBudget ? 1 : kChunkBudget / record;
  std::vector<uint8_t> chunk(per_chunk * record);
  for (uint64_t i = 0; i < num_samples;) {
    const uint64_t n = std::min(per_chunk, num_samples - i);
    if (!read(chunk.data(), n * record))
      return diag::feeding::Error("truncated inputs");
    for (uint64_t s = 0; s < n; ++s) {
      const uint8_t* rec = chunk.data() + s * record;
      std::memcpy(d.inputs_.data() + (i + s) * input_dim, rec, input_bytes);
      std::memcpy(d.labels_.data() + (i + s) * lbytes, rec + input_bytes,
                  lbytes);
    }
    i += n;
  }
  return finish(d);
}

std::expected<void, std::string> Dataset::ValidateClassLabels(
    uint64_t num_classes) const {
  if (label_kind_ != 1 || num_classes == 0) return {};
  // For a token corpus every token is both an embedding index and (via
  // the shifted view) a class label, so the whole stream is bounded — the
  // caller passes the narrowest of the vocab and softmax widths.
  const int32_t* ids = input_kind_ == 1
                           ? tokens_.data()
                           : reinterpret_cast<const int32_t*>(labels_.data());
  const uint64_t count = input_kind_ == 1 ? tokens_.size() : num_samples_;

  // One scan ever: the extent of the ids answers every later question.
  if (!labels_scanned_) {
    int64_t lo = 0, hi = -1;
    for (uint64_t i = 0; i < count; ++i) {
      const int64_t v = ids[i];
      if (i == 0 || v < lo) lo = v;
      if (i == 0 || v > hi) hi = v;
    }
    proven_min_label_ = lo;
    proven_max_label_ = hi;
    labels_scanned_ = true;
  }
  if (count == 0 || (proven_min_label_ >= 0 &&
                     static_cast<uint64_t>(proven_max_label_) < num_classes))
    return {};

  // Refused: find the first offender for the diagnostic (the error path
  // may rescan; the success path never does).
  for (uint64_t i = 0; i < count; ++i)
    if (ids[i] < 0 || static_cast<uint64_t>(ids[i]) >= num_classes)
      return diag::feeding::Error(
          std::string(input_kind_ == 1 ? "token id " : "class label ") +
          std::to_string(ids[i]) +
          (input_kind_ == 1 ? " at position " : " at sample ") +
          std::to_string(i) + " outside [0, " + std::to_string(num_classes) +
          ")");
  return {};
}

void Dataset::ScanSoftLabels() const {
  if (soft_scanned_) return;
  int64_t hi = -1;
  for (const int32_t id : soft_ids_) hi = std::max<int64_t>(hi, id);
  bool rest = false;
  for (const float r : soft_rest_) rest = rest || r != 0.0f;
  soft_max_id_ = hi;
  soft_rest_nonzero_ = rest;
  soft_scanned_ = true;
}

std::expected<void, std::string> Dataset::ValidateSoftLabels(
    uint64_t bound, bool rest_is_zero) const {
  if (soft_k_ == 0) return {};
  // One scan ever, as for the class labels: the extent answers every bound.
  ScanSoftLabels();
  const bool ids_ok = bound == 0 || soft_max_id_ < 0 ||
                      static_cast<uint64_t>(soft_max_id_) < bound;
  if (ids_ok && !(rest_is_zero && soft_rest_nonzero_)) return {};
  // Refused: the first offender, by record and position (the error path
  // may rescan; the success path never does).
  const uint64_t seq = input_dim_;
  auto where = [&](uint64_t at) {
    return "record " + std::to_string(at / seq) + ", position " +
           std::to_string(at % seq);
  };
  if (!ids_ok)
    for (uint64_t i = 0; i < soft_ids_.size(); ++i)
      if (soft_ids_[i] < 0 || static_cast<uint64_t>(soft_ids_[i]) >= bound)
        return diag::feeding::Error(
            "teacher id " + std::to_string(soft_ids_[i]) + " at " +
            where(i / soft_k_) + " outside [0, " + std::to_string(bound) + ")");
  for (uint64_t i = 0; i < soft_rest_.size(); ++i)
    if (soft_rest_[i] != 0.0f)
      return diag::feeding::Error(
          "the teacher kept all " + std::to_string(soft_k_) +
          " classes, which leaves no rest mass, but " + where(i) + " carries " +
          NumberText(soft_rest_[i]));
  return {};
}

std::expected<void, std::string> Dataset::SaveToFile(
    const std::string& path) const {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return diag::feeding::Error("cannot write '" + path + "'");
  auto write = [&](const void* src, size_t n) {
    f.write(reinterpret_cast<const char*>(src),
            static_cast<std::streamsize>(n));
  };
  if (input_kind_ == 1) {
    // The format's one token-corpus writer (source/language/
    // dataset_format.h): the same bytes the compiler's ingest produces,
    // so a corpus saved here hashes as the plan pinned it.
    const seeml::update::SdsSoftBlock soft{soft_k_, soft_temperature_bits_,
                                           soft_ids_.data(), soft_probs_.data(),
                                           soft_rest_.data()};
    seeml::update::WriteSdsTokenCorpus(write, num_samples_, input_dim_,
                                       tokenizer_hash_, masked(),
                                       tokens_.data(), mask_.data(), soft);
    f.close();
    if (f.fail()) return diag::feeding::Error("short write to '" + path + "'");
    return {};
  }
  // Feature rows: the lowest version that carries the content — v1 byte
  // for byte unless the corpus names a tokenizer (then the v3 header).
  const uint32_t version = tokenizer_hash_ != 0 ? 3 : 1;
  write(&kSdsMagic, 4);
  write(&version, 4);
  write(&num_samples_, 8);
  write(&input_dim_, 8);
  write(&label_kind_, 4);
  write(&input_kind_, 4);  // header padding in v1 (always 0 there)
  write(&label_dim_, 8);
  if (version >= 3) {
    const uint32_t flags = 0;
    const uint32_t reserved0 = 0;
    const uint64_t reserved1 = 0;
    write(&tokenizer_hash_, 8);
    write(&flags, 4);
    write(&reserved0, 4);
    write(&reserved1, 8);
  }
  const uint64_t lbytes = label_bytes_per_sample();
  if (lbytes == 0) {
    // Unlabeled: the sample section is exactly the input block.
    write(inputs_.data(), num_samples_ * input_dim_ * sizeof(float));
  } else {
    // Interleave whole records through a bounded staging chunk and write in
    // bulk — the mirror of LoadFromFile's chunked reader.
    const uint64_t input_bytes = input_dim_ * sizeof(float);
    const uint64_t record = input_bytes + lbytes;
    constexpr uint64_t kChunkBudget = 256 * 1024;
    const uint64_t per_chunk =
        record >= kChunkBudget ? 1 : kChunkBudget / record;
    std::vector<uint8_t> chunk(per_chunk * record);
    for (uint64_t i = 0; i < num_samples_;) {
      const uint64_t n = std::min(per_chunk, num_samples_ - i);
      for (uint64_t s = 0; s < n; ++s) {
        uint8_t* rec = chunk.data() + s * record;
        std::memcpy(rec, inputs_.data() + (i + s) * input_dim_, input_bytes);
        std::memcpy(rec + input_bytes, labels_.data() + (i + s) * lbytes,
                    lbytes);
      }
      write(chunk.data(), n * record);
      i += n;
    }
  }
  // Close before the state check: the tail of the stream buffer is flushed
  // at close, and a failure there (disk full) after an early state check
  // would report a truncated .sds file as saved.
  f.close();
  if (f.fail()) return diag::feeding::Error("short write to '" + path + "'");
  return {};
}

void Dataset::FillBatch(uint64_t batch, float* input_slot, uint8_t* label_slot,
                        uint64_t label_bytes) {
  if (input_kind_ == 1) {
    // `batch` counts token ROWS; the feeder contract proved it a whole
    // number of records. Record r contributes tokens[0..S) as the input
    // rows and the shifted view tokens[1..S] as the derived labels. The
    // cursor/order/epoch machinery is untouched — it simply walks records.
    const uint64_t S = input_dim_;
    const uint64_t records = batch / S;
    auto* in = reinterpret_cast<int32_t*>(input_slot);
    auto* lab = reinterpret_cast<int32_t*>(label_slot);
    // The teacher block (label_kind 3), when the slot is sized for it: each
    // array spans the whole batch, so record r's S positions land at rows
    // r*S.. of every array — ids and probs S*k wide per record, rest S.
    const uint64_t sk = S * soft_k_;
    uint64_t soft_slot = 0;
    const bool soft =
        soft_k_ != 0 && label_slot != nullptr &&
        MulU64(batch, seeml::update::CtxKlSoftWords(soft_k_) * sizeof(int32_t),
               &soft_slot) &&
        soft_slot == label_bytes;
    uint8_t* const ids_at = soft ? label_slot + 4 * batch : nullptr;
    uint8_t* const probs_at = soft ? ids_at + 4 * batch * soft_k_ : nullptr;
    uint8_t* const rest_at = soft ? probs_at + 4 * batch * soft_k_ : nullptr;
    for (uint64_t r = 0; r < records; ++r) {
      const uint64_t i = order_.empty() ? cursor_ : order_[cursor_];
      const int32_t* rec = tokens_.data() + i * (S + 1);
      std::memcpy(in + r * S, rec, S * sizeof(int32_t));
      if (lab && mask_.empty()) {
        std::memcpy(lab + r * S, rec + 1, S * sizeof(int32_t));
      } else if (lab) {
        // A masked-out position stages kSdsIgnoreLabel: the masked
        // cross-entropy counts only the positions the mask names.
        const uint8_t* m = mask_.data() + i * S;
        for (uint64_t j = 0; j < S; ++j)
          lab[r * S + j] = m[j] ? rec[j + 1] : kSdsIgnoreLabel;
      }
      if (soft) {
        std::memcpy(ids_at + r * sk * sizeof(int32_t),
                    soft_ids_.data() + i * sk, sk * sizeof(int32_t));
        std::memcpy(probs_at + r * sk * sizeof(float),
                    soft_probs_.data() + i * sk, sk * sizeof(float));
        std::memcpy(rest_at + r * S * sizeof(float), soft_rest_.data() + i * S,
                    S * sizeof(float));
      }
      cursor_ = cursor_ + 1;
      if (cursor_ == num_samples_) {
        cursor_ = 0;
        if (!order_.empty()) {
          Reshuffle();  // fresh permutation every epoch
          ++epoch_;
        }
      }
    }
    return;
  }
  const uint64_t lbytes = label_bytes_per_sample();

  if (order_.empty()) {
    // Sequential serving: samples are contiguous in memory, so copy whole
    // runs (up to the wraparound point) instead of one sample at a time.
    uint64_t b = 0;
    while (b < batch) {
      const uint64_t run = std::min(batch - b, num_samples_ - cursor_);
      std::memcpy(input_slot + b * input_dim_,
                  inputs_.data() + cursor_ * input_dim_,
                  run * input_dim_ * sizeof(float));
      if (label_slot && lbytes)
        std::memcpy(label_slot + b * lbytes, labels_.data() + cursor_ * lbytes,
                    run * lbytes);
      b += run;
      cursor_ += run;
      if (cursor_ == num_samples_) cursor_ = 0;
    }
    return;
  }

  for (uint64_t b = 0; b < batch; ++b) {
    const uint64_t i = order_[cursor_];
    std::memcpy(input_slot + b * input_dim_, inputs_.data() + i * input_dim_,
                input_dim_ * sizeof(float));
    if (label_slot && lbytes)
      std::memcpy(label_slot + b * lbytes, labels_.data() + i * lbytes, lbytes);
    cursor_ = cursor_ + 1;
    if (cursor_ == num_samples_) {
      cursor_ = 0;
      Reshuffle();  // fresh permutation every epoch
      ++epoch_;
    }
  }
}

// The shuffle's generator is splitmix64 — tiny, deterministic, and
// high-quality enough for shuffling, with no <random> (and its per-platform
// distribution differences) in the device runtime: the permutation must be
// reproducible everywhere. It is the one statement in source/contract/split.h
// that the compiled held-out split (S3 #149) also draws from, in its own
// seed domain.
using seeml::update::SplitMix64Next;

void Dataset::EnableShuffle(uint64_t seed) {
  // Fold the seed through one splitmix step so seed 0 is a valid choice
  // (shuffle_state_ == 0 means "shuffling off").
  shuffle_state_ = seed;
  shuffle_state_ = SplitMix64Next(&shuffle_state_) | 1ULL;
  shuffle_origin_ = shuffle_state_;
  epoch_ = 0;
  order_.resize(num_samples_);
  Reshuffle();
  cursor_ = 0;
}

void Dataset::RestoreServingPos(ServingPos pos) {
  cursor_ = pos.cursor;
  if (order_.empty() || epoch_ == pos.epoch) return;
  // The epoch moved past the snapshot: replay the permutation sequence from
  // the shuffle origin. Each epoch's permutation is a pure function of
  // (origin, epoch index), so the replay reproduces the exact order the
  // snapshot indexed — O(epoch * n), paid once at feeder teardown.
  shuffle_state_ = shuffle_origin_;
  epoch_ = 0;
  Reshuffle();
  while (epoch_ < pos.epoch) {
    Reshuffle();
    ++epoch_;
  }
}

std::expected<void, std::string> Dataset::SkipServed(uint64_t rows) {
  uint64_t records = rows;
  if (input_kind_ == 1) {
    // One record serves input_dim_ rows. The compiler fixes batch as a
    // whole number of sequences, so a remainder here means the caller's
    // step arithmetic and this corpus disagree — refuse loudly rather
    // than silently desynchronize the replayed cursor.
    if (rows % input_dim_ != 0)
      return diag::feeding::Error(
          "served rows are not a whole number of token records — cannot "
          "replay the serving position");
    records = rows / input_dim_;
  }
  RestoreServingPos({records % num_samples_, records / num_samples_});
  return {};
}

void Dataset::Reshuffle() {
  for (uint64_t i = 0; i < num_samples_; ++i) order_[i] = i;
  // Fisher–Yates with an unbiased-enough bound (num_samples << 2^64).
  for (uint64_t i = num_samples_ - 1; i > 0; --i) {
    const uint64_t j = SplitMix64Next(&shuffle_state_) % (i + 1);
    std::swap(order_[i], order_[j]);
  }
}

std::expected<Dataset, std::string> Dataset::SplitValidation(double fraction) {
  if (!(fraction > 0.0) || fraction >= 1.0)
    return diag::feeding::Error("validation fraction must be in (0, 1)");
  if (num_samples_ < 2) return diag::feeding::Error("too few samples to split");
  if (!order_.empty())
    return diag::feeding::Error("split before enabling shuffle");

  uint64_t val_n =
      static_cast<uint64_t>(static_cast<double>(num_samples_) * fraction);
  if (val_n == 0) val_n = 1;
  if (val_n >= num_samples_) val_n = num_samples_ - 1;
  const uint64_t train_n = num_samples_ - val_n;
  const uint64_t lbytes = label_bytes_per_sample();

  Dataset val;
  val.num_samples_ = val_n;
  val.input_dim_ = input_dim_;
  val.label_kind_ = label_kind_;
  val.label_dim_ = label_dim_;
  val.input_kind_ = input_kind_;
  val.tokenizer_hash_ = tokenizer_hash_;
  val.soft_k_ = soft_k_;
  val.soft_temperature_bits_ = soft_temperature_bits_;
  // Both halves are the one file the plan may be pinned to: the engine
  // validates the validation set as it validates the training set.
  val.content_hash_ = content_hash_;
  if (input_kind_ == 1) {
    // Token corpora split at RECORD (sequence) granularity: the tail
    // records move wholesale — ids, mask rows, teacher block — so no
    // sequence is ever cut in half.
    auto move_tail = [&](auto& mine, auto& theirs, uint64_t stride) {
      theirs.assign(mine.begin() + static_cast<ptrdiff_t>(train_n * stride),
                    mine.end());
      mine.resize(train_n * stride);
    };
    move_tail(tokens_, val.tokens_, input_dim_ + 1);
    if (!mask_.empty()) move_tail(mask_, val.mask_, input_dim_);
    if (soft_k_ != 0) {
      move_tail(soft_ids_, val.soft_ids_, input_dim_ * soft_k_);
      move_tail(soft_probs_, val.soft_probs_, input_dim_ * soft_k_);
      move_tail(soft_rest_, val.soft_rest_, input_dim_);
    }
    num_samples_ = train_n;
    cursor_ = 0;
    labels_scanned_ = false;  // the extent was the whole corpus's
    soft_scanned_ = false;
    return val;
  }
  val.inputs_.assign(
      inputs_.begin() + static_cast<ptrdiff_t>(train_n * input_dim_),
      inputs_.end());
  val.labels_.assign(labels_.begin() + static_cast<ptrdiff_t>(train_n * lbytes),
                     labels_.end());

  inputs_.resize(train_n * input_dim_);
  labels_.resize(train_n * lbytes);
  num_samples_ = train_n;
  cursor_ = 0;
  labels_scanned_ = false;  // the extent was the whole corpus's
  return val;
}

std::expected<Dataset, std::string> Dataset::SplitHeldOut(
    const std::vector<uint64_t>& held, uint64_t split_hash) {
  if (!order_.empty())
    return diag::feeding::Error("split before enabling shuffle");
  if (held.empty() || held.size() >= num_samples_)
    return diag::feeding::Error(
        "the held-out set must leave at least one record on each side");
  for (size_t i = 0; i < held.size(); ++i) {
    if (held[i] >= num_samples_)
      return diag::feeding::Error("held-out index past the corpus");
    if (i > 0 && held[i] <= held[i - 1])
      return diag::feeding::Error(
          "held-out indices are not sorted and "
          "distinct");
  }
  const uint64_t val_n = held.size(), train_n = num_samples_ - val_n;
  const uint64_t lbytes = label_bytes_per_sample();

  Dataset val;
  val.num_samples_ = val_n;
  val.input_dim_ = input_dim_;
  val.label_kind_ = label_kind_;
  val.label_dim_ = label_dim_;
  val.input_kind_ = input_kind_;
  val.tokenizer_hash_ = tokenizer_hash_;
  val.soft_k_ = soft_k_;
  val.soft_temperature_bits_ = soft_temperature_bits_;
  val.content_hash_ = content_hash_;
  val.split_hash_ = split_hash;
  split_hash_ = split_hash;

  // One pass over the records: the held-out ones are copied out in order
  // and the kept ones compacted forward in place (`held` is sorted and
  // distinct), so both halves keep the corpus's record order and the corpus
  // never holds a second copy of its training side — the extra memory is
  // the validation set's, as in SplitValidation.
  auto partition = [&](auto& mine, auto& theirs, uint64_t stride) {
    using V = std::remove_reference_t<decltype(mine)>;
    V out;
    out.reserve(val_n * stride);
    size_t h = 0;
    uint64_t kept = 0;  // the slot the next kept record moves to
    for (uint64_t r = 0; r < num_samples_; ++r) {
      const auto src = mine.begin() + static_cast<ptrdiff_t>(r * stride);
      const auto end = src + static_cast<ptrdiff_t>(stride);
      if (h < held.size() && held[h] == r) {
        out.insert(out.end(), src, end);
        ++h;
        continue;
      }
      if (kept != r)  // a forward move: the slot lies before the record
        std::copy(src, end,
                  mine.begin() + static_cast<ptrdiff_t>(kept * stride));
      ++kept;
    }
    mine.resize(kept * stride);
    theirs = std::move(out);
  };
  if (input_kind_ == 1) {
    partition(tokens_, val.tokens_, input_dim_ + 1);
    if (!mask_.empty()) partition(mask_, val.mask_, input_dim_);
    if (soft_k_ != 0) {
      partition(soft_ids_, val.soft_ids_, input_dim_ * soft_k_);
      partition(soft_probs_, val.soft_probs_, input_dim_ * soft_k_);
      partition(soft_rest_, val.soft_rest_, input_dim_);
    }
  } else {
    partition(inputs_, val.inputs_, input_dim_);
    if (lbytes) partition(labels_, val.labels_, lbytes);
  }
  num_samples_ = train_n;
  cursor_ = 0;
  labels_scanned_ = false;
  soft_scanned_ = false;
  return val;
}

uint64_t Dataset::HeldOutTwins(const std::vector<uint64_t>& held) const {
  // A record's bytes, in one string: ids then mask (token corpora), or
  // features then labels — compared as bytes, so a feature row's floats are
  // equal exactly when their bits are. A teacher block (SDS v4) is not
  // compared: the teacher read the record's ids after the one context, so
  // equal ids are the same example whatever rounding its block carries.
  const uint64_t lbytes = input_kind_ == 1 ? 0 : label_bytes_per_sample();
  auto bytes_of = [&](uint64_t r) {
    std::string out;
    auto add = [&](const auto& store, uint64_t stride) {
      if (stride == 0 || store.empty()) return;
      const auto* p = reinterpret_cast<const char*>(store.data() + r * stride);
      out.append(p, stride * sizeof(store[0]));
    };
    if (input_kind_ == 1) {
      add(tokens_, input_dim_ + 1);
      add(mask_, input_dim_);
    } else {
      add(inputs_, input_dim_);
      add(labels_, lbytes);
    }
    return out;
  };
  std::vector<uint8_t> is_held(static_cast<size_t>(num_samples_), 0);
  for (const uint64_t r : held)
    if (r < num_samples_) is_held[static_cast<size_t>(r)] = 1;
  std::unordered_map<uint64_t, std::vector<uint64_t>> training;
  for (uint64_t r = 0; r < num_samples_; ++r) {
    if (is_held[static_cast<size_t>(r)]) continue;
    const std::string b = bytes_of(r);
    training[seeml::update::ContentHash64(
                 reinterpret_cast<const uint8_t*>(b.data()), b.size())]
        .push_back(r);
  }
  uint64_t twins = 0;
  for (uint64_t r = 0; r < num_samples_; ++r) {
    if (!is_held[static_cast<size_t>(r)]) continue;
    const std::string b = bytes_of(r);
    auto it = training.find(seeml::update::ContentHash64(
        reinterpret_cast<const uint8_t*>(b.data()), b.size()));
    if (it == training.end()) continue;
    for (const uint64_t t : it->second)
      if (bytes_of(t) == b) {
        ++twins;
        break;
      }
  }
  return twins;
}

std::optional<double> Dataset::LabelEntropyNats() const {
  if (label_kind_ != 1) return std::nullopt;
  // Every class label the corpus serves, in record order. Token record r
  // is tokens_[r·(seq+1), ...]: the inputs are its first seq ids, the
  // labels positions 1..seq (the shifted view).
  auto each_label = [&](auto&& visit) {
    if (input_kind_ == 1) {
      // A masked corpus's labels are the target positions alone.
      const uint64_t stride = input_dim_ + 1;
      for (uint64_t r = 0; r < num_samples_; ++r)
        for (uint64_t j = 1; j <= input_dim_; ++j)
          if (mask_.empty() || mask_[r * input_dim_ + (j - 1)])
            visit(tokens_[r * stride + j]);
    } else {
      for (uint64_t i = 0; i < num_samples_; ++i) {
        int32_t label;
        std::memcpy(&label, labels_.data() + i * sizeof(label), sizeof(label));
        visit(label);
      }
    }
  };
  uint64_t n = 0;
  int32_t lo = INT32_MAX, hi = INT32_MIN;
  each_label([&](int32_t v) {
    lo = std::min(lo, v);
    hi = std::max(hi, v);
    ++n;
  });
  if (n == 0) return std::nullopt;
  // Counted in a dense table over [lo, hi] — class and token ids are a
  // vocabulary-sized range, which the feeder contract bounds before
  // training — and in a hash map only for a range too wide to tabulate.
  // Summed over the sorted counts: one order on every host, so the same
  // bits wherever the screen is printed.
  std::vector<uint64_t> sorted;
  const auto span = static_cast<uint64_t>(static_cast<int64_t>(hi) - lo) + 1;
  if (span <= (uint64_t{1} << 20)) {
    std::vector<uint64_t> counts(span, 0);
    each_label([&](int32_t v) {
      ++counts[static_cast<uint64_t>(static_cast<int64_t>(v) - lo)];
    });
    for (const uint64_t c : counts)
      if (c != 0) sorted.push_back(c);
  } else {
    std::unordered_map<int32_t, uint64_t> counts;
    each_label([&](int32_t v) { ++counts[v]; });
    sorted.reserve(counts.size());
    for (const auto& [label, count] : counts) sorted.push_back(count);
  }
  std::sort(sorted.begin(), sorted.end());
  double entropy = 0.0;
  const double total = static_cast<double>(n);
  for (const uint64_t c : sorted) {
    const double p = static_cast<double>(c) / total;
    entropy -= p * std::log(p);
  }
  return entropy;
}

}  // namespace seeml::update_rt
