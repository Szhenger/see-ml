#include <algorithm>
#include <cmath>

#include "runtime/executor/kernel_policy.h"
#include "runtime/executor/update_kernels.h"
#include "source/parallel/parallel_for.h"

// =============================================================================
// Loss family: softmax cross-entropy, MSE, KL distillation and the context
// distillation KL over a sparse teacher (ctx-kl), each a
// forward-backward pair. Every loss reduces through SumOver: one partial per
// chunk, combined in chunk order — bitwise-deterministic for every thread
// count (chunk geometry is a pure function of the shape).
// =============================================================================

namespace seeml::update_rt::kernels {

namespace up = seeml::update;

namespace {

// Numerically stable in-place row softmax with optional temperature.
//
// The row's sum is accumulated in f64, in class order. In f32 a running sum
// near 2^k drops every term below 2^(k-25), and a language-model head has
// that tail: at 151,936 classes (Qwen2.5-0.5B) the f32 sum read 4.6e-4 low
// on average and 8.3e-4 at worst, so every probability of the row, the loss
// and the gradient built on them were high by that fraction — the reference
// backend less accurate than Metal's tree sum (measured 2026-11-30). The f64
// sum is still one row, one order: a pure function of the row, so the
// thread-count invariance holds. The reciprocal stays an f32 divide of the
// sum rounded to f32, so wherever the f32 accumulation was already the
// correctly rounded sum (short rows, as in attention-sized fixtures) every
// bit is what it was.
// The row's max and f64 sum are returned for a loss that needs the row's
// log-sum-exp (ctx-kl); the others ignore them. RowExpSum is the one
// statement of both — RowSoftmax stores each exponential on the way, the
// ctx-kl eval tail (CtxKlRowsLoss) only sums them — so the tail's lse is
// the forward's bit for bit.
struct RowStats {
  float max;
  double sum;
};
template <bool kStore>
RowStats RowExpSum(const float* logits, float* probs, size_t C, float inv_T) {
  float max_v = logits[0] * inv_T;
  for (size_t c = 1; c < C; ++c) max_v = std::fmax(max_v, logits[c] * inv_T);
  double sum = 0.0;
  for (size_t c = 0; c < C; ++c) {
    const float e = std::exp(logits[c] * inv_T - max_v);
    if constexpr (kStore) probs[c] = e;
    sum += static_cast<double>(e);
  }
  return {max_v, sum};
}
RowStats RowSoftmax(const float* logits, float* probs, size_t C, float inv_T) {
  const RowStats row = RowExpSum<true>(logits, probs, C, inv_T);
  const float inv_sum = 1.0f / static_cast<float>(row.sum);
  for (size_t c = 0; c < C; ++c) probs[c] *= inv_sum;
  return row;
}
/// The row's log-sum-exp in f64: its max plus the log of its f64 sum.
double LseOf(const RowStats& row) {
  return static_cast<double>(row.max) + std::log(row.sum);
}

/// Every loss's reduction: the sum over [0, n) of what `add(i, total)` adds
/// for item i, in f64 — each chunk's items in order, then the chunks' sums
/// in chunk order. The chunks are a function of n and `grain` alone, so the
/// total is the same at every thread count, and bit for bit the same
/// wherever the same items are added at the same grain.
template <typename Add>
double SumOver(size_t n, size_t grain, Add&& add) {
  double partials[up::kMaxParallelChunks] = {};
  up::ParallelFor(n, grain, [&](size_t begin, size_t end, size_t chunk) {
    double total = 0.0;
    for (size_t i = begin; i < end; ++i) add(i, total);
    partials[chunk] = total;
  });
  double total = 0.0;
  const size_t chunks = up::ParallelChunkCount(n, grain);
  for (size_t c = 0; c < chunks; ++c) total += partials[c];
  return total;
}

/// The rows a masked loss averages over: a label below 0 is masked.
uint64_t TargetRows(const int32_t* labels, size_t N) {
  uint64_t targets = 0;
  for (size_t n = 0; n < N; ++n) targets += labels[n] >= 0;
  return targets;
}

// The top-k ids of a row, sorted, so the rest bucket R — every class not
// among them — is walked in class order beside them: Complement calls
// `f(c)` for each c in R, ascending. Duplicates are skipped whole (the
// feeder refuses them; the walk stays in bounds either way).
struct SortedIds {
  int32_t ids[up::kCtxKlMaxK];
  size_t k;
  SortedIds(const int32_t* row, size_t count) : k(count) {
    std::copy(row, row + count, ids);
    std::sort(ids, ids + count);
  }
  template <typename F>
  void Complement(size_t C, F&& f) const {
    size_t s = 0;
    for (size_t c = 0; c < C; ++c) {
      bool member = false;
      while (s < k && static_cast<size_t>(ids[s]) == c) {
        member = true;
        ++s;
      }
      if (!member) f(c);
    }
  }
  /// q_R: the stored q summed in f64 over the complement, class order —
  /// never 1 - sum q_j, which cancels when the top-k holds nearly all the
  /// mass.
  double RestOf(const float* q, size_t C) const {
    double q_rest = 0.0;
    Complement(C, [&](size_t c) { q_rest += static_cast<double>(q[c]); });
    return q_rest;
  }
};

/// The rest bucket in the log domain, for a row whose rest mass the stored
/// q cannot hold (kCtxKlRestFloor): the softmax restricted to the classes
/// off the top-k, over z / T formed as the row's own softmax forms it. With
/// no class off the top-k, or none above -inf, the mass is 0 and its log
/// -inf.
class RestSoftmax {
 public:
  RestSoftmax(const float* z, float inv_T, size_t C, const SortedIds& top)
      : z_(z), inv_T_(inv_T), C_(C), top_(top) {
    top_.Complement(C_, [&](size_t c) { max_ = std::fmax(max_, At(c)); });
    if (max_ > -INFINITY)
      top_.Complement(C_, [&](size_t c) { sum_ += std::exp(At(c) - max_); });
  }
  /// log sum_{c in R} exp(z_c / T).
  double Lse() const { return max_ + std::log(sum_); }
  /// The rest classes of `q` stored at mass kCtxKlRestHeld, in shape.
  void Hold(float* q) const {
    if (sum_ == 0.0) return;
    const double held = static_cast<double>(kCtxKlRestHeld) / sum_;
    top_.Complement(C_, [&](size_t c) {
      q[c] = static_cast<float>(held * std::exp(At(c) - max_));
    });
  }

 private:
  double At(size_t c) const { return static_cast<double>(z_[c] * inv_T_); }
  const float* z_;
  float inv_T_;
  size_t C_;
  const SortedIds& top_;
  double max_ = -INFINITY, sum_ = 0.0;
};

/// One row's ctx-kl bracket, unscaled — sum_j p_j (log p_j - log q_j) +
/// r (log r - log q_R) — with log q_j = z_j * (1/T) - lse read off the
/// logits in f64 and q_R the f64 sum of the stored q over the complement,
/// or in the log domain where that is below kCtxKlRestFloor. The one
/// statement CtxKlFwd and the eval tail (CtxKlRowsLoss) both call, so the
/// two cannot drift. `hold` is the forward's own q, whose rest classes it
/// then stores again for the backward (RestSoftmax::Hold); null in the tail.
double CtxKlBracket(const float* z, const float* q, double lse, float inv_T,
                    const int32_t* ids, const float* probs, float r, size_t C,
                    size_t k, float* hold) {
  double bracket = 0.0;
  for (size_t j = 0; j < k; ++j) {
    const float p = probs[j];
    if (p <= 0.0f) continue;  // 0 log 0 = 0; a NaN is not skipped
    const double log_q =
        static_cast<double>(z[static_cast<size_t>(ids[j])] * inv_T) - lse;
    bracket +=
        static_cast<double>(p) * (std::log(static_cast<double>(p)) - log_q);
  }
  // The rest bucket: skipped whole when the teacher put no mass there
  // (k = C, or a sharp teacher) — q_R is then never summed or logged.
  if (!(r <= 0.0f)) {
    const SortedIds top(ids, k);
    const double q_rest = top.RestOf(q, C);
    double log_q_rest = std::log(q_rest);
    if (q_rest < kCtxKlRestFloor) {
      const RestSoftmax rest(z, inv_T, C, top);
      log_q_rest = rest.Lse() - lse;
      if (hold != nullptr) rest.Hold(hold);
    }
    bracket += static_cast<double>(r) *
               (std::log(static_cast<double>(r)) - log_q_rest);
  }
  return bracket;
}

}  // namespace

void SoftmaxXEntFwd(const float* logits, const int32_t* labels, float* loss,
                    float* probs, size_t N, size_t C) {
  const double total =
      SumOver(N, RowGrain(C, kGrainMath), [&](size_t n, double& sum) {
    RowSoftmax(logits + n * C, probs + n * C, C, 1.0f);
    const size_t label = static_cast<size_t>(labels[n]);
    // A NaN probability propagates (the engine's finite-loss guard must
    // trip while the gradients poison the parameters), and an underflowed
    // one is read from the row's logits: NegLogPicked.
    sum += NegLogPicked(probs[n * C + label], logits + n * C, C, label, 1.0f);
  });
  *loss = static_cast<float>(total / static_cast<double>(N));
}

void SoftmaxXEntBwd(const float* probs, const int32_t* labels,
                    const float* seed, float* dlogits, size_t N, size_t C) {
  const float scale = *seed / static_cast<float>(N);
  up::ParallelFor(N, RowGrain(C, kGrainCheap),
                  [&](size_t r0, size_t r1, size_t) {
    for (size_t n = r0; n < r1; ++n) {
      for (size_t c = 0; c < C; ++c)
        dlogits[n * C + c] = scale * probs[n * C + c];
      dlogits[n * C + static_cast<size_t>(labels[n])] -= scale;
    }
  });
}

void SoftmaxXEntMaskedFwd(const float* logits, const int32_t* labels,
                          float* loss, float* probs, size_t N, size_t C) {
  const double total =
      SumOver(N, RowGrain(C, kGrainMath), [&](size_t n, double& sum) {
    // Every row's probabilities (the accuracy tail reads them); the
    // loss over the target rows alone, with the plain kernel's row
    // expression and NaN rule.
    RowSoftmax(logits + n * C, probs + n * C, C, 1.0f);
    if (labels[n] < 0) return;
    const size_t label = static_cast<size_t>(labels[n]);
    sum += NegLogPicked(probs[n * C + label], logits + n * C, C, label, 1.0f);
  });
  const uint64_t T = TargetRows(labels, N);
  *loss = T ? static_cast<float>(total / static_cast<double>(T)) : 0.0f;
}

void SoftmaxXEntMaskedBwd(const float* probs, const int32_t* labels,
                          const float* seed, float* dlogits, size_t N,
                          size_t C) {
  const uint64_t T = TargetRows(labels, N);
  const float scale = T ? *seed / static_cast<float>(T) : 0.0f;
  up::ParallelFor(N, RowGrain(C, kGrainCheap),
                  [&](size_t r0, size_t r1, size_t) {
    for (size_t n = r0; n < r1; ++n) {
      if (labels[n] < 0) {
        for (size_t c = 0; c < C; ++c) dlogits[n * C + c] = 0.0f;
        continue;
      }
      for (size_t c = 0; c < C; ++c)
        dlogits[n * C + c] = scale * probs[n * C + c];
      dlogits[n * C + static_cast<size_t>(labels[n])] -= scale;
    }
  });
}

void MseFwd(const float* pred, const float* target, float* loss, size_t n) {
  const double total = SumOver(n, kGrainCheap, [&](size_t i, double& sum) {
    const double d = static_cast<double>(pred[i]) - target[i];
    sum += d * d;
  });
  *loss = static_cast<float>(total / static_cast<double>(n));
}

void MseBwd(const float* pred, const float* target, const float* seed,
            float* dpred, size_t n) {
  const float scale = 2.0f * *seed / static_cast<float>(n);
  up::ParallelFor(n, kGrainCheap, [&](size_t b, size_t e, size_t) {
    for (size_t i = b; i < e; ++i) dpred[i] = scale * (pred[i] - target[i]);
  });
}

void KLDistillFwd(const float* s_logits, const float* t_logits, float* loss,
                  float* p_s, float* p_t, size_t N, size_t C, float T,
                  float loss_scale) {
  const float inv_T = 1.0f / T;
  const double total =
      SumOver(N, RowGrain(C, kGrainMath), [&](size_t n, double& sum) {
    RowSoftmax(s_logits + n * C, p_s + n * C, C, inv_T);
    RowSoftmax(t_logits + n * C, p_t + n * C, C, inv_T);
    // One row, many classes read: the student's log-sum-exp is taken at
    // most once a row (PickedRow), not once a class below the floor.
    PickedRow student(s_logits + n * C, C, inv_T);
    for (size_t c = 0; c < C; ++c) {
      const float pt = p_t[n * C + c];
      if (pt <= 0.0f) continue;
      // SoftmaxXEntFwd's discipline for the student's log-probability:
      // a NaN propagates, an underflowed one is read from the student's
      // logits at the temperature. (A NaN teacher probability already
      // propagates: `pt <= 0.0f` is false for NaN, and log(NaN) is NaN.)
      sum += static_cast<double>(pt) * (std::log(static_cast<double>(pt)) +
                                        student.NegLog(p_s[n * C + c], c));
    }
  });
  // The mean divergence is rounded to f32 first, then scaled: with
  // loss_scale == 1.0f the multiply is exact, so pre-v8 plans (which carry
  // no scale) produce the same bits as before the T^2 convention landed.
  *loss = static_cast<float>(total / static_cast<double>(N)) * loss_scale;
}

void KLDistillBwd(const float* p_s, const float* p_t, const float* seed,
                  float* dlogits, size_t N, size_t C, float T,
                  float loss_scale) {
  // d/ds [loss_scale * mean KL(p_t || softmax(s/T))] = loss_scale*(p_s-p_t)/(N*T);
  // with loss_scale = T^2 this is the Hinton gradient T*(p_s - p_t)/N.
  // (*seed * 1.0f) is exact, so the scale-free case keeps its old bits.
  const float scale = (*seed * loss_scale) / (static_cast<float>(N) * T);
  up::ParallelFor(N * C, kGrainCheap, [&](size_t b, size_t e, size_t) {
    for (size_t i = b; i < e; ++i) dlogits[i] = scale * (p_s[i] - p_t[i]);
  });
}

// --- Context distillation (plan v28) -------------------------------------------
// The student's probabilities are RowSoftmax's, so with k = C and r = 0 the
// stored q is KLDistillFwd's p_s bit for bit and the backward is
// KLDistillBwd's. The forward reads log q_j off the logits (z_c * (1/T) -
// lse, in f64), not off the rounded q, so a top-k id the student has all
// but ruled out still scores its true, finite loss. The rest bucket's q_R
// is the one sum both kernels take — over the stored q, in f64 — and a row
// whose rest f32 cannot hold is scored in the log domain and stored again
// at a mass it can (kCtxKlRestFloor), so the backward, which sees only q,
// never divides by a sum that underflowed.

void CtxKlFwd(const float* logits, const SoftTeacher& soft, float* loss,
              float* q, size_t N, size_t C, size_t k, float T,
              float loss_scale) {
  const float inv_T = 1.0f / T;
  const double total =
      SumOver(N, RowGrain(C, kGrainMath), [&](size_t n, double& sum) {
    const float* z = logits + n * C;
    float* qn = q + n * C;
    const RowStats row = RowSoftmax(z, qn, C, inv_T);
    sum += CtxKlBracket(z, qn, LseOf(row), inv_T, soft.ids + n * k,
                        soft.probs + n * k, soft.rest[n], C, k, qn);
  });
  // Rounded to f32, then scaled: KLDistillFwd's order.
  *loss = static_cast<float>(total / static_cast<double>(N)) * loss_scale;
}

void CtxKlBwd(const float* q, const SoftTeacher& soft, const float* seed,
              float* dlogits, size_t N, size_t C, size_t k, float T,
              float loss_scale) {
  // KLDistillBwd's scale: seed * loss_scale / (N * T), one f32 expression.
  const float scale = (*seed * loss_scale) / (static_cast<float>(N) * T);
  up::ParallelFor(N, RowGrain(C, kGrainCheap),
                  [&](size_t r0, size_t r1, size_t) {
    for (size_t n = r0; n < r1; ++n) {
      const float* qn = q + n * C;
      float* dn = dlogits + n * C;
      const int32_t* ids = soft.ids + n * k;
      const float* probs = soft.probs + n * k;
      const float r = soft.rest[n];
      if (r <= 0.0f) {
        // No rest mass: p* is 0 off the top-k (KLDistillBwd's expression
        // with p_t = 0), and q_R, which may be 0 here, is never divided by.
        for (size_t c = 0; c < C; ++c) dn[c] = scale * (qn[c] - 0.0f);
      } else {
        // p*_c = r * q_c / q_R off the top-k: the teacher's rest mass,
        // shared out as the student shares its own. q_R in f64 over the
        // complement of the stored q, class order; the difference in f64,
        // rounded once.
        const SortedIds sorted(ids, k);
        const double ratio = static_cast<double>(r) / sorted.RestOf(qn, C);
        const double s = static_cast<double>(scale);
        sorted.Complement(C, [&](size_t c) {
          const double qc = static_cast<double>(qn[c]);
          dn[c] = static_cast<float>(s * (qc - qc * ratio));
        });
      }
      // The top-k: p*_c = p_j.
      for (size_t j = 0; j < k; ++j) {
        const size_t c = static_cast<size_t>(ids[j]);
        dn[c] = scale * (qn[c] - probs[j]);
      }
    }
  });
}

double CtxKlRowLoss(const float* logits, const float* q, const int32_t* ids,
                    const float* probs, float rest, size_t C, size_t k,
                    float T) {
  // The forward's own steps for one row: the same 1/T, RowSoftmax's max and
  // f64 sum (without storing q again), the same bracket.
  const float inv_T = 1.0f / T;
  const RowStats row = RowExpSum<false>(logits, nullptr, C, inv_T);
  return CtxKlBracket(logits, q, LseOf(row), inv_T, ids, probs, rest, C, k,
                      nullptr);
}

double CtxKlRowsLoss(const float* logits, const float* q,
                     const SoftTeacher& soft, size_t rows, size_t C, size_t k,
                     float T) {
  // The forward's reduction (SumOver at the forward's grain) over the first
  // `rows` rows: over a whole batch, the forward's own total bit for bit.
  const float inv_T = 1.0f / T;
  return SumOver(rows, RowGrain(C, kGrainMath), [&](size_t n, double& sum) {
    const float* z = logits + n * C;
    const RowStats row = RowExpSum<false>(z, nullptr, C, inv_T);
    sum += CtxKlBracket(z, q + n * C, LseOf(row), inv_T, soft.ids + n * k,
                        soft.probs + n * k, soft.rest[n], C, k, nullptr);
  });
}

}  // namespace seeml::update_rt::kernels
