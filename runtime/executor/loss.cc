#include <cmath>

#include "runtime/executor/kernel_policy.h"
#include "runtime/executor/update_kernels.h"
#include "source/parallel/parallel_for.h"

// =============================================================================
// Loss family: softmax cross-entropy, MSE, and KL distillation, each a
// forward-backward pair. Every loss reduces with one partial per chunk,
// combined in chunk order — bitwise-deterministic for every thread count
// (chunk geometry is a pure function of the shape).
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
void RowSoftmax(const float* logits, float* probs, size_t C, float inv_T) {
  float max_v = logits[0] * inv_T;
  for (size_t c = 1; c < C; ++c) max_v = std::fmax(max_v, logits[c] * inv_T);
  double sum = 0.0;
  for (size_t c = 0; c < C; ++c) {
    probs[c] = std::exp(logits[c] * inv_T - max_v);
    sum += static_cast<double>(probs[c]);
  }
  const float inv_sum = 1.0f / static_cast<float>(sum);
  for (size_t c = 0; c < C; ++c) probs[c] *= inv_sum;
}

}  // namespace

void SoftmaxXEntFwd(const float* logits, const int32_t* labels, float* loss,
                    float* probs, size_t N, size_t C) {
  const size_t grain = RowGrain(C, kGrainMath);
  double partials[up::kMaxParallelChunks] = {};
  up::ParallelFor(N, grain, [&](size_t r0, size_t r1, size_t chunk) {
    double total = 0.0;
    for (size_t n = r0; n < r1; ++n) {
      RowSoftmax(logits + n * C, probs + n * C, C, 1.0f);
      const size_t label = static_cast<size_t>(labels[n]);
      // A NaN probability propagates (the engine's finite-loss guard must
      // trip while the gradients poison the parameters), and an underflowed
      // one is read from the row's logits: NegLogPicked.
      total +=
          NegLogPicked(probs[n * C + label], logits + n * C, C, label, 1.0f);
    }
    partials[chunk] = total;
  });
  double total = 0.0;
  const size_t chunks = up::ParallelChunkCount(N, grain);
  for (size_t c = 0; c < chunks; ++c) total += partials[c];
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
  const size_t grain = RowGrain(C, kGrainMath);
  double partials[up::kMaxParallelChunks] = {};
  uint64_t targets[up::kMaxParallelChunks] = {};
  up::ParallelFor(N, grain, [&](size_t r0, size_t r1, size_t chunk) {
    double total = 0.0;
    uint64_t t = 0;
    for (size_t n = r0; n < r1; ++n) {
      // Every row's probabilities (the accuracy tail reads them); the
      // loss over the target rows alone, with the plain kernel's row
      // expression and NaN rule.
      RowSoftmax(logits + n * C, probs + n * C, C, 1.0f);
      if (labels[n] < 0) continue;
      const size_t label = static_cast<size_t>(labels[n]);
      total +=
          NegLogPicked(probs[n * C + label], logits + n * C, C, label, 1.0f);
      ++t;
    }
    partials[chunk] = total;
    targets[chunk] = t;
  });
  double total = 0.0;
  uint64_t T = 0;
  const size_t chunks = up::ParallelChunkCount(N, grain);
  for (size_t c = 0; c < chunks; ++c) {
    total += partials[c];
    T += targets[c];
  }
  *loss = T ? static_cast<float>(total / static_cast<double>(T)) : 0.0f;
}

void SoftmaxXEntMaskedBwd(const float* probs, const int32_t* labels,
                          const float* seed, float* dlogits, size_t N,
                          size_t C) {
  uint64_t T = 0;
  for (size_t n = 0; n < N; ++n) T += labels[n] >= 0;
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
  const size_t grain = kGrainCheap;
  double partials[up::kMaxParallelChunks] = {};
  up::ParallelFor(n, grain, [&](size_t b, size_t e, size_t chunk) {
    double total = 0.0;
    for (size_t i = b; i < e; ++i) {
      const double d = static_cast<double>(pred[i]) - target[i];
      total += d * d;
    }
    partials[chunk] = total;
  });
  double total = 0.0;
  const size_t chunks = up::ParallelChunkCount(n, grain);
  for (size_t c = 0; c < chunks; ++c) total += partials[c];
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
  const size_t grain = RowGrain(C, kGrainMath);
  double partials[up::kMaxParallelChunks] = {};
  up::ParallelFor(N, grain, [&](size_t r0, size_t r1, size_t chunk) {
    double total = 0.0;
    for (size_t n = r0; n < r1; ++n) {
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
        total += static_cast<double>(pt) * (std::log(static_cast<double>(pt)) +
                                            student.NegLog(p_s[n * C + c], c));
      }
    }
    partials[chunk] = total;
  });
  double total = 0.0;
  const size_t chunks = up::ParallelChunkCount(N, grain);
  for (size_t c = 0; c < chunks; ++c) total += partials[c];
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

}  // namespace seeml::update_rt::kernels
