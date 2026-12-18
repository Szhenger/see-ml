#ifndef SEEML_RUNTIME_EXECUTOR_UPDATE_KERNELS_H_
#define SEEML_RUNTIME_EXECUTOR_UPDATE_KERNELS_H_

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "runtime/executor/kernel_policy.h"  // GemmTiles: the cache-tile geometry
#include "source/plan/bf16.h"         // Bf16: the widening B element type
#include "source/plan/instruction.h"  // EpilogueAct: the fused-epilogue ABI

// =============================================================================
// The training kernel library executed by the UpdateEngine dispatcher —
// the executor's façade. The implementations are partitioned per kernel
// family (gemm / elementwise / activation / normalization / loss /
// optimizer), all sharing the decomposition policy of kernel_policy.h.
//
// These are the only implementations: portable C++ with no intrinsics and
// no per-ISA variants anywhere in the tree — the compiler's vectorizer
// targets whatever the package is built for, and the blocked cores are
// written (register blocks, packed panels, fixed reduction lanes) so that
// it can. A hand-written SIMD variant would be a new translation unit
// behind these same signatures; none exists, and docs/benchmarks.md
// (Tier B, the GEMM row) records why none is currently worth writing.
// Every kernel is allocation-free and operates on
// caller-provided arena/rodata pointers — the zero-allocation contract of
// the update runtime.
//
// Aliasing contract: distinct pointer parameters never overlap (the
// compiler's arena allocator does not reuse an operand's slot for a result
// born at the same instruction). The implementations rely on this to
// restrict-qualify their inner loops.
// =============================================================================

namespace seeml::update_rt::kernels {

// --- GEMM family: C[M,N] -----------------------------------------------------
// The forward GEMMs take an optional fused epilogue (plan v5): after a row
// of C is fully accumulated, C[m,n] = act(C[m,n] + bias[n]) is applied in
// the write-back, per-element identical to the standalone kAddBias and
// k<Act>Fwd kernels — one pass over hot C instead of three arena
// round-trips. bias == nullptr skips the bias; act == kNone the activation.
// Every GEMM takes its cache-tile geometry last (GemmTiles, kernel_policy.h;
// the compiled-in defaults when omitted): the CPU backend passes the plan
// header's tiles, tests and tools pass what they measure. Bits never depend
// on it.
void GemmNN(const float* A, const float* B, float* C, size_t M, size_t N,
            size_t K, const float* bias = nullptr,
            seeml::update::EpilogueAct act = seeml::update::EpilogueAct::kNone,
            const GemmTiles& tiles = kDefaultGemmTiles,
            const float* addend = nullptr,
            float alpha = 1.0f);  // C = [D +] alpha * A[M,K] @ B[K,N]
// `addend` (plan v14, kFlagGemmAddend): C = addend[M,N] + A @ B, each
// element `d + s` over the complete dot product — the bits of the GEMM
// followed by an elementwise add, without the second pass over the tensor.
// It excludes the bias / activation epilogue.
// `alpha` (plan v19, the instruction's imm word): C = alpha * A @ B. The
// NN and TN cores fold it into A's elements as they enter the product, one
// rounding each — the multiply a standalone kScale over A performed — so
// they compute the bits of kScale(A) followed by the GEMM; the NT core
// multiplies the finished dot product, the bits of the GEMM followed by a
// kScale over C. Each is the pass the LoRA lowering's scale took at that
// site, without the pass.
void GemmNT(const float* A, const float* B, float* C, size_t M, size_t N,
            size_t K, const GemmTiles& tiles = kDefaultGemmTiles,
            const float* addend = nullptr, float alpha = 1.0f,
            const NtKTiles& kt = kDefaultNtKTiles);
// C = [D +] alpha * A[M,K] @ B[N,K]^T. `kt` is the K tiling of the three NT
// forms (kernel_policy.h): a traversal only — every setting, and the
// untiled core, compute the same bits.
void GemmTN(const float* A, const float* B, float* C, size_t M, size_t N,
            size_t K, const GemmTiles& tiles = kDefaultGemmTiles,
            const float* addend = nullptr,
            float alpha = 1.0f);  // C = [D +] alpha * A[K,M]^T @ B[K,N]
void GemmAccNN(
    const float* A, const float* B, float* C, size_t M, size_t N, size_t K,
    float alpha,
    const GemmTiles& tiles = kDefaultGemmTiles);  // C += alpha * A @ B

// --- Quantized GEMM: B is per-tensor symmetric int8, dequantized on the fly.
// GemmNNQ8 takes an activation epilogue only: the instruction's in[3] slot
// carries the dequant scale, so a fused bias has nowhere to ride (ABI note
// in source/plan/instruction.h).
void GemmNNQ8(
    const float* A, const int8_t* B, float* C, size_t M, size_t N, size_t K,
    float scale,
    seeml::update::EpilogueAct act = seeml::update::EpilogueAct::kNone,
    const GemmTiles& tiles = kDefaultGemmTiles,
    const float* col_scale = nullptr);
// C = A[M,K] @ (scale*B)[K,N]
void GemmNTQ8(const float* A, const int8_t* B, float* C, size_t M, size_t N,
              size_t K, float scale, const GemmTiles& tiles = kDefaultGemmTiles,
              const float* k_scale = nullptr,
              const NtKTiles& kt = kDefaultNtKTiles);
// C = A[M,K] @ (scale*B)[N,K]^T
// Per-column scales (plan v17, kFlagQ8ColScale): with `col_scale` (float[N])
// the NN form computes C[m, n] = act(col_scale[n] * sum_k A[m, k] * q[k, n]);
// with `k_scale` (float[K]) the NT form computes
// C[m, n] = sum_k A[m, k] * (q[n, k] * k_scale[k]). `scale` is then unused.

// --- bf16 GEMM (plan v10): B is bfloat16 rodata, widened exactly to f32 on
// the way into the tile; compute is f32. GemmNNBF16 takes the full fused
// epilogue like GemmNN (its in[3] is free for the bias).
void GemmNNBF16(
    const float* A, const uint16_t* B, float* C, size_t M, size_t N, size_t K,
    const float* bias = nullptr,
    seeml::update::EpilogueAct act = seeml::update::EpilogueAct::kNone,
    const GemmTiles& tiles = kDefaultGemmTiles);
// C = A[M,K] @ widen(B)[K,N]
void GemmNTBF16(const float* A, const uint16_t* B, float* C, size_t M, size_t N,
                size_t K, const GemmTiles& tiles = kDefaultGemmTiles,
                const NtKTiles& kt = kDefaultNtKTiles);
// C = A[M,K] @ widen(B)[N,K]^T

// --- Elementwise / broadcast -------------------------------------------------
void AddEW(const float* x, const float* y, float* out, size_t n);
void MulEW(const float* x, const float* y, float* out, size_t n);
void AddBias(const float* x, const float* b, float* out, size_t rows,
             size_t cols);
void ReluFwd(const float* x, float* out, size_t n);
void ReluBwd(const float* dy, const float* x, float* dx, size_t n);
void GeluFwd(const float* x, float* out, size_t n);  // tanh approximation
void GeluBwd(const float* dy, const float* x, float* dx, size_t n);
void SiluFwd(const float* x, float* out, size_t n);  // x * sigmoid(x)
void SiluBwd(const float* dy, const float* x, float* dx, size_t n);
void Scale(const float* x, float* out, float alpha, size_t n);
// A fused elementwise chain (plan v13): `stages` is kFusedMap's out[1]
// word, `others[1..2]` the operand slots binary stages name (others[0] is
// unused), `imm` the two scale immediates. Bit-identical to running the
// standalone kernels in sequence.
void FusedMap(const float* x, const float* const others[3], float* out,
              size_t n, uint64_t stages, const float imm[2]);
void ReduceRows(const float* dy, float* db, size_t rows, size_t cols);

// --- LayerNorm over the last dim of x[N,D], affine gamma/beta[D] --------------
// Forward caches per-row mean and reciprocal stddev for the backward kernel.
// `eps` is the plan's (v16: the instruction's imm word; 1e-5 by default).
void LayerNormFwd(const float* x, const float* gamma, const float* beta,
                  float* y, float* mean, float* rstd, size_t rows, size_t cols,
                  float eps = seeml::update::kDefaultNormEps);
void LayerNormBwd(const float* dy, const float* x, const float* gamma,
                  const float* mean, const float* rstd, float* dx, size_t rows,
                  size_t cols);

// --- RMSNorm over the last dim of x[N,D], affine gamma[D] (plan v6) ----------
// y = x * rstd * gamma with rstd = 1/sqrt(mean(x^2) + eps); forward caches
// per-row rstd for the backward kernel. No bias, no mean subtraction.
void RmsNormFwd(const float* x, const float* gamma, float* y, float* rstd,
                size_t rows, size_t cols,
                float eps = seeml::update::kDefaultNormEps);
void RmsNormBwd(const float* dy, const float* x, const float* gamma,
                const float* rstd, float* dx, size_t rows, size_t cols);

// --- Transformer family (plan v6) --------------------------------------------
// Activations are rank-2 [B*S, H*d] row-major, heads interleaved along the
// row: element (b, s, h, c) lives at [(b*S + s) * H*d + h*d + c]. The
// attention probability matrix P[B,H,S,S] is flattened [B*H*S, S]:
// P(b,h,i,j) at [((b*H + h)*S + i) * S + j].

// Rotary position embedding on interleaved pairs (2c, 2c+1) within each
// head; angle(s, c) = s * base^(-2c/d), d even. `backward` rotates by the
// negated angle — the exact transpose of the forward rotation.
// `table` (plan v12) is a RopeTable result for the same (S, d, base), or
// nullptr to compute the angles in place; both give identical bits.
void RopeFwd(const float* x, float* y, size_t B, size_t S, size_t H, size_t d,
             float base, const float* table = nullptr);
void RopeBwd(const float* dy, float* dx, size_t B, size_t S, size_t H, size_t d,
             float base, const float* table = nullptr);
// table[(s * (d/2) + c) * 2 + {0, 1}] = cos, sin of s * base^(-2c/d), by
// the recurrence above.
void RopeTable(float* table, size_t S, size_t d, float base);

// Causal scaled-dot-product attention forward: per (b, h),
//   P = softmax_rows(mask(Q K^T / sqrt(d))),  O = P V
// with the causal mask admitting j <= i. P is written for the backward
// primitives (masked entries are exactly 0).
void AttnFwd(const float* q, const float* k, const float* v, float* o,
             float* probs, size_t B, size_t S, size_t H, size_t d,
             const int32_t* starts = nullptr);
// Backward primitives (dispatched in this order by the compiled stream):
// The segment mask (#191, plan v25): starts[b*S + t] = the first position of
// t's document in window b (one past the last `eos` strictly before t;
// the plan's id operand, the document separator: #218).
void SegmentStarts(const int32_t* tokens, int32_t* starts, size_t B, size_t S,
                   int32_t eos);
void AttnDP(const float* dout, const float* v, float* dp, size_t B, size_t S,
            size_t H, size_t d);  // dP = dO V^T
void AttnDV(const float* probs, const float* dout, float* dv, size_t B,
            size_t S, size_t H, size_t d);  // dV = P^T dO
// Row-softmax backward for any [rows, cols]: dS = P * (dP - rowsum(dP * P)).
void SoftmaxRowsBwd(const float* probs, const float* dp, float* ds, size_t rows,
                    size_t cols);
void AttnDQ(const float* ds, const float* k, float* dq, size_t B, size_t S,
            size_t H, size_t d);  // dQ = (dS K) / sqrt(d)
void AttnDK(const float* ds, const float* q, float* dk, size_t B, size_t S,
            size_t H, size_t d);  // dK = (dS^T Q) / sqrt(d)

// The tiled family (plan v15, E11): the same attention, the same bits, no
// S x S matrix. `stats` is [B*H*S, kAttnStatsWidth] f32: per query row the
// score max m, the inverse softmax denominator 1/l (both written by the
// forward), and the softmax-backward rowsum delta (written by AttnDQTiled,
// read by AttnDKTiled — the compiled stream runs dQ first). Every backward
// pass recomputes the probabilities it needs from Q, K and (m, 1/l), with
// the cached kernels' expressions in the cached kernels' orders, so each
// result equals the cached family's float for float.
// The segment mask (#191 step 2, plan v26): with `starts` (kSegmentStarts'
// result) the forward scores no key before a row's document start and
// leaves the row's clamped start in stats[.., kAttnStatsStart]; the three
// backward passes read it from there (0, and nothing masked, when the
// forward had no starts).
void AttnFwdTiled(const float* q, const float* k, const float* v, float* o,
                  float* stats, size_t B, size_t S, size_t H, size_t d,
                  const int32_t* starts = nullptr);
void AttnDQTiled(const float* q, const float* k, const float* v,
                 const float* dout, float* stats, float* dq, size_t B, size_t S,
                 size_t H, size_t d);
void AttnDKTiled(const float* q, const float* k, const float* v,
                 const float* dout, const float* stats, float* dk, size_t B,
                 size_t S, size_t H, size_t d);
void AttnDVTiled(const float* q, const float* k, const float* dout,
                 const float* stats, float* dv, size_t B, size_t S, size_t H,
                 size_t d);

// --- Token-native input (plan v7) --------------------------------------------
// Frozen embedding gather: out[t, :] = table[tokens[t], :]. The feeder
// contract proved every token < V before dispatch (exactly as class labels
// are bounded), so the kernel gathers blindly, per the executor doctrine.
void EmbedFwd(const int32_t* tokens, const float* table, float* out,
              size_t rows, size_t dim);

// --- Losses ------------------------------------------------------------------
// -log of the probability the row softmax wrote for class `c`, as every
// loss of the family reads it. An f32 probability holds a row's loss only
// down to its own underflow: below kPickedProbFloor the family used to
// read the floor itself, so a confidently wrong row reported 27.63
// (-log 1e-12) whatever its logits said, and the gate compared validation
// losses with that ceiling on them (review 2026-11-25). There the loss is
// now the log-sum-exp form over the row's own logits, in double — the same
// quantity where the two meet, and exact below. At or above the floor the
// expression, and so every bit, is what it was; a NaN probability still
// propagates, so the engine's finite-loss guard trips (fmax would scrub
// it). `logits` is the row softmax's input and `inv_T` its temperature.
inline constexpr float kPickedProbFloor = 1e-12f;
// One softmax row, for a loss that reads more than one of its classes (KL
// reads every class the teacher gives mass to): the row's log-sum-exp is
// taken once, at the first class below the floor, and kept. Taken per
// class it made the KL forward O(C^2) a row — at a 49,152-class head with
// an ordinary logit spread, seconds a row where the kernel takes
// microseconds.
class PickedRow {
 public:
  PickedRow(const float* logits, size_t C, float inv_T)
      : logits_(logits), C_(C), inv_T_(inv_T) {}

  /// -log p for class `c`, whose probability the row softmax wrote as `p`.
  [[nodiscard]] double NegLog(float p, size_t c) {
    if (std::isnan(p) || p >= kPickedProbFloor)
      return -std::log(static_cast<double>(p));
    if (!reduced_) {
      max_ = static_cast<double>(logits_[0] * inv_T_);
      for (size_t i = 1; i < C_; ++i)
        max_ = std::fmax(max_, static_cast<double>(logits_[i] * inv_T_));
      double sum = 0.0;
      for (size_t i = 0; i < C_; ++i)
        sum += std::exp(static_cast<double>(logits_[i] * inv_T_) - max_);
      log_sum_ = std::log(sum);
      reduced_ = true;
    }
    return log_sum_ - (static_cast<double>(logits_[c] * inv_T_) - max_);
  }

 private:
  const float* logits_;
  size_t C_;
  float inv_T_;
  bool reduced_ = false;
  double max_ = 0.0, log_sum_ = 0.0;
};
[[nodiscard]] inline double NegLogPicked(float p, const float* logits, size_t C,
                                         size_t c, float inv_T) {
  return PickedRow(logits, C, inv_T).NegLog(p, c);
}
// loss = -(1/N) sum_n log softmax(logits)_n[label_n]; probs cached for bwd.
void SoftmaxXEntFwd(const float* logits, const int32_t* labels, float* loss,
                    float* probs, size_t N, size_t C);
// dlogits = seed * (probs - onehot(labels)) / N
void SoftmaxXEntBwd(const float* probs, const int32_t* labels,
                    const float* seed, float* dlogits, size_t N, size_t C);
// The masked pair (S3 #149): a label < 0 marks a row the loss ignores.
// loss = -(1/T) sum_{n: label_n >= 0} log softmax(logits)_n[label_n], T the
// target rows (0 when T = 0); probs cached for every row. dlogits =
// seed * (probs - onehot) / T on target rows, 0 on ignored rows.
void SoftmaxXEntMaskedFwd(const float* logits, const int32_t* labels,
                          float* loss, float* probs, size_t N, size_t C);
void SoftmaxXEntMaskedBwd(const float* probs, const int32_t* labels,
                          const float* seed, float* dlogits, size_t N,
                          size_t C);

// loss = (1/n) sum (pred - target)^2;  dpred = seed * 2 (pred - target) / n
void MseFwd(const float* pred, const float* target, float* loss, size_t n);
void MseBwd(const float* pred, const float* target, const float* seed,
            float* dpred, size_t n);

// Distillation: p = softmax(logits / T).
//   loss     = loss_scale * (1/N) sum_n KL(p_t_n || p_s_n)
//   dstudent = seed * loss_scale * (p_s - p_t) / (N*T)
// The compiler sets loss_scale = T^2 (Hinton et al.: the soft-target term's
// gradient then scales as T, commensurate with a hard-label term at any
// temperature) and carries it in the plan; loss_scale = 1 reproduces the
// pre-v8 unscaled divergence bit-for-bit.
void KLDistillFwd(const float* s_logits, const float* t_logits, float* loss,
                  float* p_s, float* p_t, size_t N, size_t C, float T,
                  float loss_scale);
void KLDistillBwd(const float* p_s, const float* p_t, const float* seed,
                  float* dlogits, size_t N, size_t C, float T,
                  float loss_scale);

// Context distillation (plan v28): the teacher's sparse distribution, as
// the label slot stages it for N rows and top-k k — labels, then the ids,
// the probabilities and the rest mass, structure of arrays.
struct SoftTeacher {
  const int32_t* labels;  // [N] next-token ids (the xent's, at offset 0)
  const int32_t* ids;     // [N, k] the teacher's top-k, distinct per row
  const float* probs;     // [N, k] their probabilities
  const float* rest;      // [N]    the mass off the top-k
};
inline SoftTeacher SoftTeacherAt(const void* slot, size_t N, size_t k) {
  const auto* words = static_cast<const int32_t*>(slot);
  const auto* floats = static_cast<const float*>(slot);
  return {words, words + N, floats + N + N * k, floats + N + 2 * N * k};
}
/// The rest bucket's floor. A student whose rest mass q_R, summed from the
/// f32 q the forward stores, is below kCtxKlRestFloor has it taken in the
/// log domain instead: log q_R is the rest's own log-sum-exp over the
/// logits less the row's, finite at any distance below the row's maximum.
/// The forward then stores the row's rest classes with their shape at mass
/// kCtxKlRestHeld, so the backward, which reads only the stored q, divides
/// by a normal float. The held mass stands in for one below 2^-80, and the
/// classes holding less than 2^-45 of the rest (f32's least normal over the
/// held mass) may be stored as 0, which hands their shares, under C 2^-45
/// together, to the others: no gradient entry moves by more than 2^-80 +
/// r C 2^-45, times the instruction's scale. Above the floor nothing
/// changes: each class that matters there is a normal float — the smaller
/// ones, rounded or flushed, hold under 2^-24 of q_R even over 2^22 classes.
/// The held mass lies below the floor, so a reader of the stored q (the
/// eval tail) finds the same rows and scores them as the forward did.
inline constexpr float kCtxKlRestFloor = 0x1p-80f;
inline constexpr float kCtxKlRestHeld = 0x1p-81f;

// The KL over k + 1 buckets — each top-k id, and the rest R of the
// vocabulary — between the teacher (p_j, r) and q = softmax(logits / T):
//   loss = loss_scale * (1/N) sum_n [ sum_j p_j (log p_j - log q_j)
//                                     + r (log r - log q_R) ]
// with 0 log 0 = 0 (a term whose p_j or r is 0 is skipped: with r = 0 the
// rest bucket is empty and log q_R is never formed), log q_c = z_c/T - lse
// in f64 (lse = the row's max plus the log of RowSoftmax's f64 sum), and
// q_R summed in f64 over the complement of the top-k, never 1 - sum q_j —
// over the q the forward stores, the sum the backward takes too, down to
// kCtxKlRestFloor; below it, log q_R in the log domain. So the loss and the
// gradient are finite wherever the logits are.
// q (f32, every class) is written for the backward:
//   dlogits = seed * loss_scale * (q - p*) / (N*T),
//   p*_c = p_j on the top-k (c = i_j), r * q_c / q_R off it,
// q_R recomputed in f64 from the stored q. NaN and Inf propagate; the
// block is the feeder's to prove valid (ids < C, distinct; p, r in [0, 1]).
void CtxKlFwd(const float* logits, const SoftTeacher& soft, float* loss,
              float* q, size_t N, size_t C, size_t k, float T,
              float loss_scale);
void CtxKlBwd(const float* q, const SoftTeacher& soft, const float* seed,
              float* dlogits, size_t N, size_t C, size_t k, float T,
              float loss_scale);
// One row's bracket, unscaled, exactly as the forward scores the row — log
// q_j read off the row's logits at temperature T (the same lse, in f64),
// q_R the f64 sum of the stored q (the forward's output) over the
// complement, or in the log domain below the floor — through the one row
// statement CtxKlFwd itself uses. So a top-k id whose q_j underflowed in
// f32 while p_j > 0, and a rest bucket f32 cannot hold, score their true,
// finite loss here as in the forward, never log(0). A one-row forward's
// loss is float(CtxKlRowLoss(...)) * loss_scale, bit for bit. The tests'
// handle on a single row; the eval tail takes a batch's rows together
// (CtxKlRowsLoss, below).
double CtxKlRowLoss(const float* logits, const float* q, const int32_t* ids,
                    const float* probs, float rest, size_t C, size_t k,
                    float T);
// The sum of the first `rows` rows' brackets, unscaled, reduced as the
// forward reduces them (its chunks, in its order): thread-count invariant,
// and for rows = N the forward's total exactly — float(sum / N) * loss_scale
// is the loss CtxKlFwd wrote. What the eval tail calls for a batch's real
// rows.
double CtxKlRowsLoss(const float* logits, const float* q,
                     const SoftTeacher& soft, size_t rows, size_t C, size_t k,
                     float T);

// --- Gradient conditioning ---------------------------------------------------
// Per-tensor L2 norm clip in place: g *= min(1, max_norm / ||g||_2). Returns
// false, touching nothing, when max_norm is not a finite positive float or
// the norm is not finite (CR1 #142 F09) — the fused steps' rule below.
bool ClipNorm(float* g, size_t n, float max_norm);
// The global clip (#190, plan v24): acc[0] += ||g||^2, the squared norm
// with the clip's own f64 chunk partials, rounded to f32 once as it lands.
void SqNormAccum(const float* g, size_t n, float* acc);
// g *= min(1, max_norm / sqrt(acc[0])). False, touching nothing, when
// max_norm is not a finite positive float or the norm is not finite.
bool ClipGlobal(float* g, size_t n, const float* acc, float max_norm);

// --- Optimizers (in-place) ---------------------------------------------------
// `clip_norm` > 0 (plan v12) folds ClipNorm into the step: it consumes
// g * min(1, clip_norm / ||g||_2) — the exact floats ClipNorm would have
// stored — and never writes g. Returns false, touching nothing, when that
// norm is not finite: the gradient is already poisoned, and stepping on it
// would poison the parameters and AdamW's moments with it.
[[nodiscard]] bool SgdStep(float* p, const float* g, size_t n, float lr,
                           float weight_decay, float clip_norm = 0.0f);
[[nodiscard]] bool AdamWStep(float* p, const float* g, float* m, float* v,
                             size_t n, float lr, float beta1, float beta2,
                             float eps, float weight_decay, uint64_t step,
                             float clip_norm = 0.0f);

// 8-bit moments (plan v27, S5 #192): AdamWStep over block-wise quantized
// state — m int8 [n], v uint8 [n] (instruction.h's codes), scales f32
// [2 * MomentBlocks(n)] (m absmaxes, then v maxes). The parameter moves by
// AdamWStep's expression on the dequantized moments; the new moments are
// requantized per block, without bias: the dither is instruction.h's
// MomentDither of `step`, the element's index and `operand` (the m codes'
// plan operand, kAdamW8Step's in[2]) — no state, so the bytes do not
// depend on the worker count or on where a run was resumed.
// kNormRefused / kMomentRefused touch nothing: a non-finite clip norm, or
// a new moment (or a stored scale) not finite.
enum class MomentStep : uint8_t { kDone, kNormRefused, kMomentRefused };
[[nodiscard]] MomentStep AdamW8Step(float* p, const float* g, int8_t* m8,
                                    uint8_t* v8, float* scales, size_t n,
                                    float lr, float beta1, float beta2,
                                    float eps, float weight_decay,
                                    uint64_t step, uint64_t operand,
                                    float clip_norm = 0.0f);

// --- Gradient accumulation (plan v9): dst += src, in place -------------------
void Accumulate(float* dst, const float* src, size_t n);

// --- Utility -------------------------------------------------------------------
void Fill(float* dst, float value, size_t n);
void Copy(const float* src, float* dst, size_t n);

}  // namespace seeml::update_rt::kernels

#endif  // SEEML_RUNTIME_EXECUTOR_UPDATE_KERNELS_H_
