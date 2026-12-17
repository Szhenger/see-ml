#ifndef SEEML_TEST_SUPPORT_CTX_KL_VECTORS_H_
#define SEEML_TEST_SUPPORT_CTX_KL_VECTORS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// =============================================================================
// The context-distillation conformance vectors (test/fixtures/golden/
// ctx_kl_vectors.txt, written by make_ctx_kl_vectors.py beside it): rows of
// the ctx-kl objective with their loss and gradient computed to 60 decimal
// digits. One file, read here by the CPU kernels' suite and the Metal
// suite and in Python by the oracle's — so the three implementations are
// held to one answer, not to each other. The file's format is stated in
// its generator.
// =============================================================================

namespace seeml::testing {

struct CtxKlVector {
  std::string name;
  uint32_t c = 0, k = 0;
  float t = 1.0f, rest = 0.0f;
  std::vector<int32_t> ids;  // [k]
  std::vector<float> probs;  // [k]
  std::vector<float> z;      // [c]
  double loss = 0.0;         // the row's bracket; a kernel's loss is T^2 x
  double q_rest = 0.0;       // the student's mass off the kept classes
  bool has_loss = false, has_rest = false;  // the reader's: both lines seen
  std::vector<double> g;  // [c] q - p*; a kernel's gradient is
                          // seed * T x (one row)

  /// q in f64 from the logits — for pricing a tolerance, never as the
  /// expectation (that is `g`).
  std::vector<double> Probabilities() const {
    std::vector<double> q(c);
    double m = -INFINITY, sum = 0.0;
    for (uint32_t i = 0; i < c; ++i) m = std::max(m, double{z[i]} / t);
    for (uint32_t i = 0; i < c; ++i) sum += std::exp(double{z[i]} / t - m);
    for (uint32_t i = 0; i < c; ++i)
      q[i] = std::exp(double{z[i]} / t - m) / sum;
    return q;
  }
  /// Where class `i` stands among the kept ids: its slot, or k when it is
  /// one of the rest.
  uint32_t SlotOf(uint32_t i) const {
    for (uint32_t j = 0; j < k; ++j)
      if (static_cast<uint32_t>(ids[j]) == i) return j;
    return k;
  }
  /// The most the gradient entry of class `i` may be off, for a kernel
  /// that scales by `scale`. A kept class's entry is scale * (q_c - p_j),
  /// each operand good to f32's rounding: 1e-4 of the entry and 2e-6 of
  /// the two operands. Off the kept classes the entry is scale * q_c *
  /// (1 - r / q_R), which cancels as the student's rest share nears the
  /// teacher's and is only as good as q_R: 1e-4 of the entry and 1e-5 of
  /// its two terms, and r * 2^-45 for what the stored q resolves — a class
  /// below that share of the rest may be stored as 0 at the smallest mass
  /// the kernels keep (2^-81 over f32's least normal, 2^-126). Neither
  /// allowance reaches a kept class: there r / q_R is no part of the entry,
  /// and where it is large the bound would hold nothing.
  double GradientBound(const std::vector<double>& q, uint32_t i,
                       double scale) const {
    const double entry = 1e-4 * std::fabs(scale * g[i]) + 1e-30;
    const uint32_t j = SlotOf(i);
    if (j < k) return entry + 2e-6 * scale * (q[i] + double{probs[j]});
    const double ratio = rest > 0.0f ? double{rest} / q_rest : 0.0;
    return entry + 1e-5 * scale * q[i] * (1.0 + ratio) + scale * rest * 0x1p-45;
  }
};

/// Every case of the committed file; empty, with `error` set, when the file
/// is missing or does not parse (a case whose lines disagree with its
/// header is an error, not a shorter case).
inline std::vector<CtxKlVector> ReadCtxKlVectors(const std::string& path,
                                                 std::string* error) {
  std::vector<CtxKlVector> out;
  std::ifstream in(path);
  if (!in) {
    *error = "cannot open " + path;
    return {};
  }
  const auto fail = [&](const std::string& why) {
    *error = path + ": " + why;
    return std::vector<CtxKlVector>{};
  };
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream words(line);
    std::string key;
    words >> key;
    std::vector<std::string> rest;
    for (std::string w; words >> w;) rest.push_back(w);
    // A token that is not wholly a number is an error, not a 0.
    bool bad = false;
    const auto number = [&bad](const std::string& w) {
      char* end = nullptr;
      const double value = std::strtod(w.c_str(), &end);  // a hex float
      bad |= end == w.c_str() || *end != '\0';
      return value;
    };
    const auto integer = [&bad](const std::string& w) {
      char* end = nullptr;
      const long value = std::strtol(w.c_str(), &end, 10);
      bad |= end == w.c_str() || *end != '\0' || value < 0;
      return value;
    };
    if (key == "case") {
      if (rest.size() != 5) return fail("a case line of another shape");
      CtxKlVector v;
      v.name = rest[0];
      v.c = static_cast<uint32_t>(integer(rest[1]));
      v.k = static_cast<uint32_t>(integer(rest[2]));
      v.t = static_cast<float>(number(rest[3]));
      v.rest = static_cast<float>(number(rest[4]));
      if (bad) return fail(v.name + ": a case line that is not numbers");
      // A finite, positive power of two, as the generator writes it (z / T
      // exact in f32). Below 0 the gradient bounds would be negative and
      // every check against them vacuous, so anything else is refused.
      int exponent = 0;
      if (!(std::frexp(v.t, &exponent) == 0.5f))
        return fail(v.name + ": the temperature is not a power of two above 0");
      out.push_back(std::move(v));
      continue;
    }
    if (out.empty()) return fail("a line before the first case");
    CtxKlVector& v = out.back();
    if (key == "ids") {
      for (const std::string& w : rest)
        v.ids.push_back(static_cast<int32_t>(integer(w)));
      if (v.ids.size() != v.k) return fail(v.name + ": ids are not k");
    } else if (key == "probs") {
      for (const std::string& w : rest)
        v.probs.push_back(static_cast<float>(number(w)));
      if (v.probs.size() != v.k) return fail(v.name + ": probs are not k");
    } else if (key == "z") {
      for (const std::string& w : rest)
        v.z.push_back(static_cast<float>(number(w)));
      if (v.z.size() != v.c) return fail(v.name + ": logits are not C");
    } else if (key == "loss" && rest.size() == 1) {
      v.loss = number(rest[0]);
      v.has_loss = true;
    } else if (key == "rest" && rest.size() == 1) {
      v.q_rest = number(rest[0]);
      v.has_rest = true;
    } else if (key == "g") {
      for (const std::string& w : rest) v.g.push_back(number(w));
      if (v.g.size() != v.c) return fail(v.name + ": the gradient is not C");
    } else {
      return fail(v.name + ": an unknown line '" + key + "'");
    }
    if (bad) return fail(v.name + ": a '" + key + "' token is not a number");
  }
  for (const CtxKlVector& v : out)
    if (v.ids.size() != v.k || v.probs.size() != v.k || v.z.size() != v.c ||
        v.g.size() != v.c || !v.has_loss || !v.has_rest)
      return fail(v.name + ": a case is missing lines");
  if (out.empty()) return fail("no case");
  return out;
}

}  // namespace seeml::testing

#endif  // SEEML_TEST_SUPPORT_CTX_KL_VECTORS_H_
