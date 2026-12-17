// =============================================================================
// Reference-kernel tests: every kernel in the update runtime's dispatch table
// checked against hand-computed values or an independent naive formulation.
// These are the numerical ground truth the compiled plans execute on.
// =============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "runtime/executor/update_kernels.h"
#include "source/parallel/parallel_for.h"
#include "source/plan/bf16.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"
#include "test/support/ctx_kl_vectors.h"

namespace {

namespace k = seeml::update_rt::kernels;
using seeml::testing::RandnVector;

// --- GEMM family ---------------------------------------------------------------

TEST(Gemm, NNMatchesHandComputedProduct) {
  // A[2,3] @ B[3,2]
  const std::vector<float> a = {1, 2, 3, 4, 5, 6};
  const std::vector<float> b = {7, 8, 9, 10, 11, 12};
  std::vector<float> c(4, -1.0f);  // pre-poisoned: GemmNN overwrites
  k::GemmNN(a.data(), b.data(), c.data(), 2, 2, 3);
  EXPECT_NEAR(c[0], 58.0f, 1e-6);   // 1*7 + 2*9 + 3*11
  EXPECT_NEAR(c[1], 64.0f, 1e-6);   // 1*8 + 2*10 + 3*12
  EXPECT_NEAR(c[2], 139.0f, 1e-6);  // 4*7 + 5*9 + 6*11
  EXPECT_NEAR(c[3], 154.0f, 1e-6);
}

TEST(Gemm, NTMatchesNNWithExplicitTranspose) {
  const size_t M = 3, N = 4, K = 5;
  const std::vector<float> a = RandnVector(M * K, 1);
  const std::vector<float> b = RandnVector(K * N, 2);  // [K, N]
  std::vector<float> b_t(N * K);                       // [N, K]
  for (size_t kk = 0; kk < K; ++kk)
    for (size_t n = 0; n < N; ++n) b_t[n * K + kk] = b[kk * N + n];

  std::vector<float> want(M * N), got(M * N);
  k::GemmNN(a.data(), b.data(), want.data(), M, N, K);
  k::GemmNT(a.data(), b_t.data(), got.data(), M, N, K);
  for (size_t i = 0; i < M * N; ++i) EXPECT_NEAR(got[i], want[i], 1e-5);
}

TEST(Gemm, TNMatchesNNWithExplicitTranspose) {
  const size_t M = 3, N = 4, K = 5;
  const std::vector<float> a = RandnVector(M * K, 3);  // [M, K] for NN
  const std::vector<float> b = RandnVector(K * N, 4);  // [K, N]
  std::vector<float> a_t(K * M);                       // [K, M]
  for (size_t m = 0; m < M; ++m)
    for (size_t kk = 0; kk < K; ++kk) a_t[kk * M + m] = a[m * K + kk];

  std::vector<float> want(M * N), got(M * N);
  k::GemmNN(a.data(), b.data(), want.data(), M, N, K);
  k::GemmTN(a_t.data(), b.data(), got.data(), M, N, K);
  for (size_t i = 0; i < M * N; ++i) EXPECT_NEAR(got[i], want[i], 1e-5);
}

TEST(Gemm, AlphaIsBitwiseTheScaleItReplaces) {
  // v19 (F7 #138): the NN and TN cores fold alpha into A's elements (the
  // bits of kScale(A) then the GEMM); the NT core scales the finished dot
  // product (the bits of the GEMM then kScale(C)). Exact equality, with an
  // alpha that is not a power of two, on shapes that take every K tail.
  const size_t M = 7, N = 9, K = 37;
  const float alpha = 0.3f;
  const std::vector<float> a = RandnVector(M * K, 21);
  const std::vector<float> b = RandnVector(K * N, 22);
  std::vector<float> a_scaled(M * K);
  for (size_t i = 0; i < M * K; ++i) a_scaled[i] = alpha * a[i];
  std::vector<float> want(M * N), got(M * N);
  k::GemmNN(a_scaled.data(), b.data(), want.data(), M, N, K);
  k::GemmNN(a.data(), b.data(), got.data(), M, N, K, nullptr,
            seeml::update::EpilogueAct::kNone, k::kDefaultGemmTiles, nullptr,
            alpha);
  EXPECT_EQ(std::memcmp(want.data(), got.data(), M * N * sizeof(float)), 0);

  std::vector<float> a_t(K * M), a_t_scaled(K * M);  // [K, M]
  for (size_t m = 0; m < M; ++m)
    for (size_t kk = 0; kk < K; ++kk) {
      a_t[kk * M + m] = a[m * K + kk];
      a_t_scaled[kk * M + m] = a_scaled[m * K + kk];
    }
  k::GemmTN(a_t_scaled.data(), b.data(), want.data(), M, N, K);
  k::GemmTN(a_t.data(), b.data(), got.data(), M, N, K, k::kDefaultGemmTiles,
            nullptr, alpha);
  EXPECT_EQ(std::memcmp(want.data(), got.data(), M * N * sizeof(float)), 0);

  std::vector<float> b_t(N * K);  // [N, K]
  for (size_t kk = 0; kk < K; ++kk)
    for (size_t n = 0; n < N; ++n) b_t[n * K + kk] = b[kk * N + n];
  k::GemmNT(a.data(), b_t.data(), want.data(), M, N, K);
  for (float& v : want) v = alpha * v;
  k::GemmNT(a.data(), b_t.data(), got.data(), M, N, K, k::kDefaultGemmTiles,
            nullptr, alpha);
  EXPECT_EQ(std::memcmp(want.data(), got.data(), M * N * sizeof(float)), 0);
}

TEST(Gemm, EpilogueIsBitwiseIdenticalToUnfusedSequence) {
  // The fused write-back must evaluate exactly the floats the standalone
  // kGemmNN + kAddBias + k<Act>Fwd sequence would — fusion is a bandwidth
  // optimization, never a numerics change. Exact equality, not tolerance.
  using seeml::update::EpilogueAct;
  const size_t M = 5, N = 7, K = 6;
  const std::vector<float> a = RandnVector(M * K, 11);
  const std::vector<float> b = RandnVector(K * N, 12);
  const std::vector<float> bias = RandnVector(N, 13);

  const struct {
    EpilogueAct act;
    void (*fwd)(const float*, float*, size_t);
  } acts[] = {
      {EpilogueAct::kNone, nullptr},
      {EpilogueAct::kRelu, k::ReluFwd},
      {EpilogueAct::kGelu, k::GeluFwd},
      {EpilogueAct::kSilu, k::SiluFwd},
  };
  for (const auto& [act, fwd] : acts) {
    // Distinct buffers per stage: the standalone kernels carry the
    // no-overlap restrict contract the arena binder guarantees.
    std::vector<float> raw(M * N), summed(M * N), want(M * N), got(M * N);
    k::GemmNN(a.data(), b.data(), raw.data(), M, N, K);
    k::AddBias(raw.data(), bias.data(), summed.data(), M, N);
    if (fwd)
      fwd(summed.data(), want.data(), M * N);
    else
      want = summed;

    k::GemmNN(a.data(), b.data(), got.data(), M, N, K, bias.data(), act);
    for (size_t i = 0; i < M * N; ++i) EXPECT_EQ(got[i], want[i]);
  }
}

TEST(Gemm, ActOnlyEpilogueSkipsBias) {
  using seeml::update::EpilogueAct;
  const size_t M = 3, N = 5, K = 4;
  const std::vector<float> a = RandnVector(M * K, 21);
  const std::vector<float> b = RandnVector(K * N, 22);
  std::vector<float> raw(M * N), want(M * N), got(M * N);
  k::GemmNN(a.data(), b.data(), raw.data(), M, N, K);
  k::SiluFwd(raw.data(), want.data(), M * N);
  k::GemmNN(a.data(), b.data(), got.data(), M, N, K, nullptr,
            EpilogueAct::kSilu);
  for (size_t i = 0; i < M * N; ++i) EXPECT_EQ(got[i], want[i]);
}

TEST(Gemm, Q8ActEpilogueMatchesUnfusedSequence) {
  using seeml::update::EpilogueAct;
  const size_t M = 4, N = 6, K = 5;
  const std::vector<float> a = RandnVector(M * K, 31);
  std::vector<int8_t> bq(K * N);
  for (size_t i = 0; i < bq.size(); ++i)
    bq[i] = static_cast<int8_t>((static_cast<int>(i * 37) % 255) - 127);
  const float scale = 0.033f;

  std::vector<float> raw(M * N), want(M * N), got(M * N);
  k::GemmNNQ8(a.data(), bq.data(), raw.data(), M, N, K, scale);
  k::ReluFwd(raw.data(), want.data(), M * N);
  k::GemmNNQ8(a.data(), bq.data(), got.data(), M, N, K, scale,
              EpilogueAct::kRelu);
  for (size_t i = 0; i < M * N; ++i) EXPECT_EQ(got[i], want[i]);
}

TEST(Gemm, Bf16VariantsAreBitwiseTheF32GemmsOverTheWidenedMatrix) {
  using seeml::update::Bf16BitsToFloat32;
  using seeml::update::EpilogueAct;
  using seeml::update::Float32ToBf16Bits;
  const size_t M = 37, N = 259, K = 21;  // ragged, tile-crossing
  const std::vector<float> a = RandnVector(M * K, 71);
  const std::vector<float> b = RandnVector(K * N, 72);
  const std::vector<float> bt = RandnVector(N * K, 73);
  const std::vector<float> bias = RandnVector(N, 74);
  std::vector<uint16_t> bh(b.size()), bth(bt.size());
  std::vector<float> bw(b.size()), btw(bt.size());  // the widened matrices
  for (size_t i = 0; i < b.size(); ++i) {
    bh[i] = Float32ToBf16Bits(b[i]);
    bw[i] = Bf16BitsToFloat32(bh[i]);
    EXPECT_NEAR(bw[i], b[i], 4e-3 * std::fabs(b[i]) + 1e-38);  // 8-bit mantissa
  }
  for (size_t i = 0; i < bt.size(); ++i) {
    bth[i] = Float32ToBf16Bits(bt[i]);
    btw[i] = Bf16BitsToFloat32(bth[i]);
  }
  std::vector<float> want(M * N), got(M * N);
  k::GemmNN(a.data(), bw.data(), want.data(), M, N, K, bias.data(),
            EpilogueAct::kGelu);
  k::GemmNNBF16(a.data(), bh.data(), got.data(), M, N, K, bias.data(),
                EpilogueAct::kGelu);
  for (size_t i = 0; i < M * N; ++i) EXPECT_EQ(got[i], want[i]);
  k::GemmNT(a.data(), btw.data(), want.data(), M, N, K);
  k::GemmNTBF16(a.data(), bth.data(), got.data(), M, N, K);
  for (size_t i = 0; i < M * N; ++i) EXPECT_EQ(got[i], want[i]);
  // Round-to-nearest-even and NaN quieting, spot-checked.
  EXPECT_EQ(Float32ToBf16Bits(1.0f), 0x3F80u);
  // tie -> even
  EXPECT_EQ(Bf16BitsToFloat32(Float32ToBf16Bits(1.00390625f)), 1.0f);
  EXPECT_EQ(Bf16BitsToFloat32(Float32ToBf16Bits(1.01171875f)), 1.015625f);
  EXPECT_TRUE(std::isnan(Bf16BitsToFloat32(
      Float32ToBf16Bits(std::numeric_limits<float>::quiet_NaN()))));
  // Infinities stay infinite; the largest finite f32 rounds up to +inf
  // (the standard overflow of round-to-nearest-even narrowing), never NaN.
  EXPECT_EQ(Float32ToBf16Bits(std::numeric_limits<float>::infinity()), 0x7F80u);
  EXPECT_EQ(Float32ToBf16Bits(-std::numeric_limits<float>::infinity()),
            0xFF80u);
  EXPECT_EQ(Float32ToBf16Bits(std::numeric_limits<float>::max()), 0x7F80u);
  EXPECT_EQ(Float32ToBf16Bits(-0.0f), 0x8000u);
  // Negative values round by magnitude (sign-magnitude representation).
  EXPECT_EQ(Bf16BitsToFloat32(Float32ToBf16Bits(-1.01171875f)), -1.015625f);
  EXPECT_EQ(Bf16BitsToFloat32(Float32ToBf16Bits(-1.00390625f)), -1.0f);
  // A subnormal whose rounding carries into the exponent: just below the
  // smallest normal rounds up to it.
  const float below_min = std::bit_cast<float>(0x007FFFFFu);
  EXPECT_EQ(Float32ToBf16Bits(below_min), 0x0080u);
  EXPECT_EQ(Bf16BitsToFloat32(0x0080u), std::numeric_limits<float>::min());
}

TEST(Gemm, AccNNAccumulatesScaledProduct) {
  const std::vector<float> a = {1, 0, 0, 1};  // I2
  const std::vector<float> b = {5, 6, 7, 8};
  std::vector<float> c = {100, 200, 300, 400};
  k::GemmAccNN(a.data(), b.data(), c.data(), 2, 2, 2, 0.5f);
  EXPECT_NEAR(c[0], 102.5f, 1e-6);
  EXPECT_NEAR(c[1], 203.0f, 1e-6);
  EXPECT_NEAR(c[2], 303.5f, 1e-6);
  EXPECT_NEAR(c[3], 404.0f, 1e-6);
}

// --- Elementwise / broadcast ------------------------------------------------------

TEST(Elementwise, AddEW) {
  const std::vector<float> x = {1, 2, 3};
  const std::vector<float> y = {10, 20, 30};
  std::vector<float> out(3);
  k::AddEW(x.data(), y.data(), out.data(), 3);
  EXPECT_NEAR(out[0], 11.0f, 1e-6);
  EXPECT_NEAR(out[2], 33.0f, 1e-6);
}

TEST(Elementwise, AddBiasBroadcastsOverRows) {
  const std::vector<float> x = {1, 2, 3, 4, 5, 6};  // [2, 3]
  const std::vector<float> b = {10, 20, 30};
  std::vector<float> out(6);
  k::AddBias(x.data(), b.data(), out.data(), 2, 3);
  EXPECT_NEAR(out[0], 11.0f, 1e-6);
  EXPECT_NEAR(out[2], 33.0f, 1e-6);
  EXPECT_NEAR(out[3], 14.0f, 1e-6);
  EXPECT_NEAR(out[5], 36.0f, 1e-6);
}

TEST(Elementwise, ReluKeepsEveryNumbersBitsAndLetsANaNThrough) {
  // Review 2026-11-25: `x > 0 ? x : 0` turned a NaN into a zero — a dead
  // unit the finite-loss guard never saw — against the loss family's own
  // rule that a NaN must surface. `x <= 0 ? 0 : x` is the same function
  // of every number, -0 and the infinities included.
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> x = {-inf,   -2.0f, -1e-45f, -0.0f, 0.0f,
                                1e-45f, 0.5f,  inf,     nan};
  const std::vector<float> want = {0.0f,   0.0f, 0.0f, 0.0f, 0.0f,
                                   1e-45f, 0.5f, inf,  nan};
  std::vector<float> out(x.size()), dx(x.size());
  k::ReluFwd(x.data(), out.data(), x.size());
  for (size_t i = 0; i + 1 < x.size(); ++i)
    EXPECT_EQ(std::bit_cast<uint32_t>(out[i]),
              std::bit_cast<uint32_t>(want[i]));
  EXPECT_TRUE(std::isnan(out.back()));
  // The backward keys on the same comparison: a unit whose input is a NaN
  // passes its adjoint on instead of zeroing it.
  const std::vector<float> dy(x.size(), 3.0f);
  k::ReluBwd(dy.data(), x.data(), dx.data(), x.size());
  for (size_t i = 0; i < x.size(); ++i)
    EXPECT_EQ(dx[i], x[i] <= 0.0f ? 0.0f : 3.0f);
  EXPECT_EQ(dx.back(), 3.0f);
}

TEST(Elementwise, ReluFwdClampsNegatives) {
  const std::vector<float> x = {-2, -0.5f, 0, 0.5f, 2};
  std::vector<float> out(5);
  k::ReluFwd(x.data(), out.data(), 5);
  EXPECT_NEAR(out[0], 0.0f, 0.0);
  EXPECT_NEAR(out[1], 0.0f, 0.0);
  EXPECT_NEAR(out[2], 0.0f, 0.0);
  EXPECT_NEAR(out[3], 0.5f, 0.0);
  EXPECT_NEAR(out[4], 2.0f, 0.0);
}

TEST(Elementwise, ReluBwdGatesOnPrimalInput) {
  const std::vector<float> dy = {1, 1, 1, 1};
  const std::vector<float> x = {-1, 0, 0.5f, 3};
  std::vector<float> dx(4);
  k::ReluBwd(dy.data(), x.data(), dx.data(), 4);
  EXPECT_NEAR(dx[0], 0.0f, 0.0);
  EXPECT_NEAR(dx[1], 0.0f, 0.0);  // subgradient 0 at the kink
  EXPECT_NEAR(dx[2], 1.0f, 0.0);
  EXPECT_NEAR(dx[3], 1.0f, 0.0);
}

TEST(Elementwise, Scale) {
  const std::vector<float> x = {1, -2, 4};
  std::vector<float> out(3);
  k::Scale(x.data(), out.data(), 2.5f, 3);
  EXPECT_NEAR(out[0], 2.5f, 1e-6);
  EXPECT_NEAR(out[1], -5.0f, 1e-6);
  EXPECT_NEAR(out[2], 10.0f, 1e-6);
}

TEST(Elementwise, ReduceRowsSumsColumns) {
  const std::vector<float> dy = {1, 2, 3, 10, 20, 30};  // [2, 3]
  std::vector<float> db(3, -99.0f);                     // overwritten
  k::ReduceRows(dy.data(), db.data(), 2, 3);
  EXPECT_NEAR(db[0], 11.0f, 1e-6);
  EXPECT_NEAR(db[1], 22.0f, 1e-6);
  EXPECT_NEAR(db[2], 33.0f, 1e-6);
}

// --- Softmax cross-entropy -----------------------------------------------------------

TEST(SoftmaxXEnt, UniformLogitsGiveLogC) {
  const size_t N = 2, C = 4;
  const std::vector<float> logits(N * C, 0.0f);
  const std::vector<int32_t> labels = {0, 3};
  std::vector<float> probs(N * C);
  float loss = 0.0f;
  k::SoftmaxXEntFwd(logits.data(), labels.data(), &loss, probs.data(), N, C);
  EXPECT_NEAR(loss, std::log(4.0), 1e-6);
  for (float p : probs) EXPECT_NEAR(p, 0.25f, 1e-6);
}

TEST(SoftmaxXEnt, ForwardIsShiftInvariantAndBoundedBelow) {
  const size_t N = 1, C = 3;
  const std::vector<float> logits = {1.0f, 2.0f, 3.0f};
  const std::vector<float> shifted = {101.0f, 102.0f, 103.0f};
  const std::vector<int32_t> labels = {2};
  std::vector<float> probs(C);
  float loss_a = 0.0f, loss_b = 0.0f;
  k::SoftmaxXEntFwd(logits.data(), labels.data(), &loss_a, probs.data(), N, C);
  k::SoftmaxXEntFwd(shifted.data(), labels.data(), &loss_b, probs.data(), N, C);
  EXPECT_NEAR(loss_a, loss_b, 1e-6);  // numerically stable softmax
  EXPECT_GT(loss_a, 0.0f);
}

TEST(SoftmaxXEnt, TheMaskedPairIsThePlainPairOverTheTargetRows) {
  // S3 #149: with a label of -1 on row 1 of 3, the masked loss is the plain
  // loss over rows 0 and 2 alone; the ignored row's probabilities are still
  // written and its gradient is zero; a batch with no target has loss 0 and
  // a zero gradient.
  const size_t N = 3, C = 4;
  const std::vector<float> logits = {1.0f, 2.0f, 0.5f,  -1.0f, 3.0f, 0.0f,
                                     0.0f, 0.0f, -2.0f, 1.0f,  1.5f, 0.25f};
  const std::vector<int32_t> labels = {2, -1, 0};
  std::vector<float> probs(N * C), probs_ref(2 * C);
  float loss = 0.0f, loss_ref = 0.0f;
  k::SoftmaxXEntMaskedFwd(logits.data(), labels.data(), &loss, probs.data(), N,
                          C);
  std::vector<float> two_rows(logits.begin(), logits.begin() + C);
  two_rows.insert(two_rows.end(), logits.begin() + 2 * C, logits.end());
  const std::vector<int32_t> two_labels = {2, 0};
  k::SoftmaxXEntFwd(two_rows.data(), two_labels.data(), &loss_ref,
                    probs_ref.data(), 2, C);
  EXPECT_NEAR(loss, loss_ref, 1e-7);
  for (size_t c = 0; c < C; ++c) {
    EXPECT_NEAR(probs[c], probs_ref[c], 1e-7);
    EXPECT_NEAR(probs[2 * C + c], probs_ref[C + c], 1e-7);
  }
  float row1 = 0.0f;
  for (size_t c = 0; c < C; ++c) row1 += probs[C + c];
  EXPECT_NEAR(row1, 1.0f, 1e-6);  // the ignored row's softmax is written
  const float seed = 2.0f;
  std::vector<float> d(N * C), d_ref(2 * C);
  k::SoftmaxXEntMaskedBwd(probs.data(), labels.data(), &seed, d.data(), N, C);
  k::SoftmaxXEntBwd(probs_ref.data(), two_labels.data(), &seed, d_ref.data(), 2,
                    C);
  for (size_t c = 0; c < C; ++c) {
    EXPECT_NEAR(d[c], d_ref[c], 1e-7);
    EXPECT_EQ(d[C + c], 0.0f);
    EXPECT_NEAR(d[2 * C + c], d_ref[C + c], 1e-7);
  }
  const std::vector<int32_t> none = {-1, -1, -1};
  k::SoftmaxXEntMaskedFwd(logits.data(), none.data(), &loss, probs.data(), N,
                          C);
  EXPECT_EQ(loss, 0.0f);
  k::SoftmaxXEntMaskedBwd(probs.data(), none.data(), &seed, d.data(), N, C);
  for (float v : d) EXPECT_EQ(v, 0.0f);
  // No mask: bit-identical to the plain pair.
  const std::vector<int32_t> all = {2, 1, 0};
  float loss_m = 0.0f, loss_p = 0.0f;
  std::vector<float> pm(N * C), pp(N * C), dm(N * C), dp(N * C);
  k::SoftmaxXEntMaskedFwd(logits.data(), all.data(), &loss_m, pm.data(), N, C);
  k::SoftmaxXEntFwd(logits.data(), all.data(), &loss_p, pp.data(), N, C);
  EXPECT_EQ(loss_m, loss_p);
  EXPECT_EQ(pm, pp);
  k::SoftmaxXEntMaskedBwd(pm.data(), all.data(), &seed, dm.data(), N, C);
  k::SoftmaxXEntBwd(pp.data(), all.data(), &seed, dp.data(), N, C);
  EXPECT_EQ(dm, dp);
}

TEST(SoftmaxXEnt, BackwardIsScaledProbsMinusOneHot) {
  const size_t N = 2, C = 3;
  const std::vector<float> probs = {0.2f, 0.3f, 0.5f, 0.1f, 0.8f, 0.1f};
  const std::vector<int32_t> labels = {2, 1};
  const float seed = 2.0f;
  std::vector<float> dlogits(N * C);
  k::SoftmaxXEntBwd(probs.data(), labels.data(), &seed, dlogits.data(), N, C);

  // dlogits = seed * (probs - onehot) / N
  EXPECT_NEAR(dlogits[0], 0.2f, 1e-6);         // 2 * 0.2 / 2
  EXPECT_NEAR(dlogits[2], 0.5f - 1.0f, 1e-6);  // label hit
  EXPECT_NEAR(dlogits[4], 0.8f - 1.0f, 1e-6);
  // Each row of dlogits sums to zero (softmax gradient identity).
  EXPECT_NEAR(dlogits[0] + dlogits[1] + dlogits[2], 0.0f, 1e-6);
  EXPECT_NEAR(dlogits[3] + dlogits[4] + dlogits[5], 0.0f, 1e-6);
}

// --- MSE ----------------------------------------------------------------------------

TEST(Mse, ForwardIsMeanSquaredError) {
  const std::vector<float> pred = {1, 2};
  const std::vector<float> target = {0, 0};
  float loss = 0.0f;
  k::MseFwd(pred.data(), target.data(), &loss, 2);
  EXPECT_NEAR(loss, 2.5f, 1e-6);  // (1 + 4) / 2
}

TEST(Mse, BackwardIsScaledResidual) {
  const std::vector<float> pred = {1, 2};
  const std::vector<float> target = {0, 0};
  const float seed = 2.0f;
  std::vector<float> dpred(2);
  k::MseBwd(pred.data(), target.data(), &seed, dpred.data(), 2);
  // dpred = seed * 2 * (pred - target) / n = 2 * (pred - target)
  EXPECT_NEAR(dpred[0], 2.0f, 1e-6);
  EXPECT_NEAR(dpred[1], 4.0f, 1e-6);
}

// --- KL distillation -----------------------------------------------------------------

TEST(KLDistill, IdenticalLogitsGiveZeroLossAndGradient) {
  const size_t N = 2, C = 3;
  const std::vector<float> logits = {1, 2, 3, -1, 0, 1};
  std::vector<float> p_s(N * C), p_t(N * C);
  float loss = -1.0f;
  k::KLDistillFwd(logits.data(), logits.data(), &loss, p_s.data(), p_t.data(),
                  N, C, 2.0f, 4.0f);
  EXPECT_NEAR(loss, 0.0f, 1e-6);

  const float seed = 1.0f;
  std::vector<float> dlogits(N * C);
  k::KLDistillBwd(p_s.data(), p_t.data(), &seed, dlogits.data(), N, C, 2.0f,
                  4.0f);
  for (float d : dlogits) EXPECT_NEAR(d, 0.0f, 1e-7);
}

TEST(KLDistill, DivergentLogitsGivePositiveLossAndZeroSumRows) {
  const size_t N = 1, C = 3;
  const std::vector<float> s_logits = {2, 0, -1};
  const std::vector<float> t_logits = {0, 1, 0};
  std::vector<float> p_s(C), p_t(C);
  float loss = 0.0f;
  k::KLDistillFwd(s_logits.data(), t_logits.data(), &loss, p_s.data(),
                  p_t.data(), N, C, 1.0f, 1.0f);
  EXPECT_GT(loss, 0.0f);

  // Cached distributions are proper softmaxes.
  EXPECT_NEAR(p_s[0] + p_s[1] + p_s[2], 1.0f, 1e-6);
  EXPECT_NEAR(p_t[0] + p_t[1] + p_t[2], 1.0f, 1e-6);

  const float seed = 1.0f;
  std::vector<float> dlogits(C);
  k::KLDistillBwd(p_s.data(), p_t.data(), &seed, dlogits.data(), N, C, 1.0f,
                  1.0f);
  // dstudent = (p_s - p_t) / (N*T): rows sum to zero.
  EXPECT_NEAR(dlogits[0] + dlogits[1] + dlogits[2], 0.0f, 1e-6);
  EXPECT_NEAR(dlogits[0], p_s[0] - p_t[0], 1e-6);
}

TEST(KLDistill, TemperatureSoftensDistributions) {
  const size_t N = 1, C = 2;
  const std::vector<float> s_logits = {4, 0};
  const std::vector<float> t_logits = {0, 4};
  std::vector<float> p_s(C), p_t(C);
  float sharp = 0.0f, soft = 0.0f;
  // Unscaled (loss_scale = 1): the divergence itself flattens with T.
  k::KLDistillFwd(s_logits.data(), t_logits.data(), &sharp, p_s.data(),
                  p_t.data(), N, C, 1.0f, 1.0f);
  k::KLDistillFwd(s_logits.data(), t_logits.data(), &soft, p_s.data(),
                  p_t.data(), N, C, 8.0f, 1.0f);
  EXPECT_GT(sharp, soft);  // high temperature flattens the divergence
}

TEST(KLDistill, LossScaleIsHintonTemperatureSquared) {
  // loss(T, scale) == scale * loss(T, 1) exactly (one f32 multiply), and
  // with scale = T^2 the gradient is T*(p_s - p_t)/N — the convention the
  // compiler emits (#13), commensurate with a hard-label term at any T.
  const size_t N = 2, C = 3;
  const std::vector<float> s_logits = {2, 0, -1, 0.5f, 0.5f, -2};
  const std::vector<float> t_logits = {0, 1, 0, -1, 2, 0};
  const float T = 2.0f;
  std::vector<float> p_s(N * C), p_t(N * C);
  float plain = 0.0f, scaled = 0.0f;
  k::KLDistillFwd(s_logits.data(), t_logits.data(), &plain, p_s.data(),
                  p_t.data(), N, C, T, 1.0f);
  k::KLDistillFwd(s_logits.data(), t_logits.data(), &scaled, p_s.data(),
                  p_t.data(), N, C, T, T * T);
  EXPECT_EQ(scaled, plain * (T * T));

  const float seed = 1.0f;
  std::vector<float> dlogits(N * C);
  k::KLDistillBwd(p_s.data(), p_t.data(), &seed, dlogits.data(), N, C, T,
                  T * T);
  for (size_t i = 0; i < N * C; ++i)
    EXPECT_NEAR(dlogits[i], T * (p_s[i] - p_t[i]) / static_cast<float>(N),
                1e-6);
}

TEST(KLDistill, ScaledGradientMatchesFiniteDifferences) {
  // d loss / d s_logit at T = 2 with the T^2 scale, central differences in
  // double against the f32 kernel pair (G13's ask: the kernel-level FD
  // check the sign/monotonicity tests never gave this loss).
  const size_t N = 2, C = 4;
  std::vector<float> s_logits = {1.5f,  -0.5f, 0.25f, 2.0f,
                                 -1.0f, 0.0f,  0.75f, 0.5f};
  const std::vector<float> t_logits = {0.0f, 1.0f,  -1.0f, 0.5f,
                                       2.0f, -0.5f, 0.0f,  1.0f};
  const float T = 2.0f, scale = T * T;
  std::vector<float> p_s(N * C), p_t(N * C), dlogits(N * C);
  float loss = 0.0f;
  const float seed = 1.0f;
  k::KLDistillFwd(s_logits.data(), t_logits.data(), &loss, p_s.data(),
                  p_t.data(), N, C, T, scale);
  k::KLDistillBwd(p_s.data(), p_t.data(), &seed, dlogits.data(), N, C, T,
                  scale);
  const float eps = 1e-2f;
  for (size_t i = 0; i < N * C; ++i) {
    const float saved = s_logits[i];
    float plus = 0.0f, minus = 0.0f;
    s_logits[i] = saved + eps;
    k::KLDistillFwd(s_logits.data(), t_logits.data(), &plus, p_s.data(),
                    p_t.data(), N, C, T, scale);
    s_logits[i] = saved - eps;
    k::KLDistillFwd(s_logits.data(), t_logits.data(), &minus, p_s.data(),
                    p_t.data(), N, C, T, scale);
    s_logits[i] = saved;
    const double numeric = (static_cast<double>(plus) - minus) / (2.0 * eps);
    EXPECT_NEAR(dlogits[i], numeric, 2e-4);
  }
}

// --- Context distillation: the bucket KL (plan v28) ---------------------------------

// The kernel's operands over a block: the label slot it reads, as staged.
struct CtxKlCase {
  seeml::testing::SoftTeacherBlock block;
  std::vector<uint8_t> slot;
  std::vector<float> logits;
  k::SoftTeacher soft() const {
    return k::SoftTeacherAt(slot.data(), block.rows, block.k);
  }
};
CtxKlCase MakeCtxKlCase(uint64_t N, uint64_t C, uint64_t k, uint64_t seed,
                        float spread = 2.0f) {
  CtxKlCase c{seeml::testing::MakeSoftTeacher(N, C, k, seed, spread), {}, {}};
  c.slot = c.block.Slot();
  c.logits = RandnVector(N * C, seed + 1000, 1.5f);
  return c;
}

// The objective (docs/compiler.md, "Context distillation") in f64, from
// the scaled logits the kernel defines (z * (1/T),
// rounded to f32 as RowSoftmax rounds them): the mean bracket times the
// scale, and the gradient seed * scale * (q - p*) / (N*T).
struct CtxKlReference {
  double loss = 0.0;
  std::vector<double> grad;
};
CtxKlReference ReferenceCtxKl(const CtxKlCase& c, float T, float scale,
                              float seed = 1.0f) {
  const auto& b = c.block;
  const size_t N = b.rows, C = b.classes, K = b.k;
  const float inv_T = 1.0f / T;
  CtxKlReference ref;
  ref.grad.resize(N * C);
  double total = 0.0;
  for (size_t n = 0; n < N; ++n) {
    std::vector<double> x(C), q(C);
    double max = -INFINITY;
    for (size_t i = 0; i < C; ++i)
      max = std::max(max,
                     x[i] = static_cast<double>(c.logits[n * C + i] * inv_T));
    double sum = 0.0;
    for (size_t i = 0; i < C; ++i) sum += std::exp(x[i] - max);
    const double lse = max + std::log(sum);
    for (size_t i = 0; i < C; ++i) q[i] = std::exp(x[i] - lse);
    std::vector<bool> in_k(C, false);
    for (size_t j = 0; j < K; ++j) in_k[b.ids[n * K + j]] = true;
    // The rest bucket by its own log-sum-exp: log q_R = rest_lse - lse and
    // q_c / q_R = exp(x_c - rest_lse), exact at any distance below the max.
    double rest_max = -INFINITY, rest_sum = 0.0;
    for (size_t i = 0; i < C; ++i)
      if (!in_k[i]) rest_max = std::max(rest_max, x[i]);
    for (size_t i = 0; i < C; ++i)
      if (!in_k[i]) rest_sum += std::exp(x[i] - rest_max);
    const double rest_lse = rest_max + std::log(rest_sum);
    double bracket = 0.0;
    for (size_t j = 0; j < K; ++j) {
      const double p = b.probs[n * K + j];
      if (p > 0) bracket += p * (std::log(p) - (x[b.ids[n * K + j]] - lse));
    }
    const double r = b.rest[n];
    if (r > 0) bracket += r * (std::log(r) - (rest_lse - lse));
    total += bracket;
    const double g =
        static_cast<double>(seed) * scale / (N * static_cast<double>(T));
    for (size_t i = 0; i < C; ++i)
      ref.grad[n * C + i] =
          g *
          (q[i] - (r > 0 && !in_k[i] ? r * std::exp(x[i] - rest_lse) : 0.0));
    for (size_t j = 0; j < K; ++j)
      ref.grad[n * C + b.ids[n * K + j]] =
          g * (q[b.ids[n * K + j]] - static_cast<double>(b.probs[n * K + j]));
  }
  ref.loss = scale * total / static_cast<double>(N);
  return ref;
}

TEST(CtxKl, MatchesAnF64ReferenceAcrossShapesAndTemperatures) {
  // Random (N, C, k, T), a generic spread and a flat teacher (rest-heavy
  // rows), k = 1 through k = C: the f32 kernels against the objective in f64,
  // within the f32 rounding of the probabilities and the logits.
  struct Shape {
    size_t N, C, k;
    float T, spread;
  };
  const Shape shapes[] = {{3, 7, 3, 2.0f, 2.0f},   {5, 11, 1, 1.0f, 2.0f},
                          {4, 9, 9, 0.5f, 3.0f},   {2, 33, 4, 4.0f, 0.1f},
                          {6, 64, 16, 1.0f, 1.0f}, {1, 5, 2, 1e-1f, 2.0f}};
  uint64_t seed = 1;
  for (const Shape& s : shapes) {
    const CtxKlCase c = MakeCtxKlCase(s.N, s.C, s.k, seed++, s.spread);
    const float scale = s.T * s.T;
    std::vector<float> q(s.N * s.C), d(s.N * s.C);
    float loss = 0.0f;
    k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), s.N, s.C, s.k, s.T,
                scale);
    const float seed_v = 0.75f;
    k::CtxKlBwd(q.data(), c.soft(), &seed_v, d.data(), s.N, s.C, s.k, s.T,
                scale);
    const CtxKlReference ref = ReferenceCtxKl(c, s.T, scale, seed_v);
    EXPECT_NEAR(loss, ref.loss, 1e-5 * std::max(1.0, std::fabs(ref.loss)));
    double gmax = 0.0;
    for (double g : ref.grad) gmax = std::max(gmax, std::fabs(g));
    for (size_t i = 0; i < d.size(); ++i)
      EXPECT_NEAR(d[i], ref.grad[i], 1e-6 + 1e-5 * gmax);
    // The flat teacher's rows are rest-heavy: the rest term carries them.
    if (s.spread < 0.5f)
      for (float r : c.block.rest) EXPECT_GT(r, 0.5f);
  }
}

TEST(CtxKl, MatchesTheCommittedConformanceVectors) {
  // The committed rows (test/fixtures/golden/ctx_kl_vectors.txt): loss and
  // gradient computed to 60 digits from the float32 inputs, the same file
  // the Metal suite and the Python oracle read — one answer for the three,
  // where the reference above is this suite's own. The CPU kernels sum in
  // f64, so they are held closer than the file's general bound: the loss to
  // 2e-6 (and 2e-7 T^2 where the teacher is the student's own and the KL is
  // 0), the gradient to a quarter of the bound (a kept class's entry is two
  // f32 roundings of q from the bound's floor; another libm's exp is a
  // third).
  std::string error;
  const std::vector<seeml::testing::CtxKlVector> vectors =
      seeml::testing::ReadCtxKlVectors(
          seeml::testing::RepoRoot() +
              "/test/fixtures/golden/ctx_kl_vectors.txt",
          &error);
  if (vectors.empty()) ADD_FAILURE(error);
  double worst_loss = 0.0, worst_grad = 0.0;
  for (const seeml::testing::CtxKlVector& v : vectors) {
    const int32_t label = 0;
    const k::SoftTeacher soft{&label, v.ids.data(), v.probs.data(), &v.rest};
    const float scale = v.t * v.t, seed = 0.75f;
    std::vector<float> q(v.c), d(v.c);
    float loss = 0.0f;
    k::CtxKlFwd(v.z.data(), soft, &loss, q.data(), 1, v.c, v.k, v.t, scale);
    k::CtxKlBwd(q.data(), soft, &seed, d.data(), 1, v.c, v.k, v.t, scale);
    const double want = double{scale} * v.loss;
    const double loss_off =
        std::fabs(loss - want) / (2e-6 * std::fabs(want) + 2e-7 * scale);
    worst_loss = std::max(worst_loss, loss_off);
    if (!(loss_off <= 1.0))
      ADD_FAILURE(v.name + ": loss " + std::to_string(loss) + ", the vector " +
                  std::to_string(want));
    const std::vector<double> probs = v.Probabilities();
    const double gscale = double{seed} * v.t;  // seed T^2 / (N T), one row
    size_t off = 0;
    for (uint32_t i = 0; i < v.c; ++i) {
      const double excess = std::fabs(d[i] - gscale * v.g[i]) /
                            (0.25 * v.GradientBound(probs, i, gscale));
      worst_grad = std::max(worst_grad, excess);
      off += !(excess <= 1.0);
    }
    if (off != 0)
      ADD_FAILURE(v.name + ": " + std::to_string(off) +
                  " gradient entries off the vector");
  }
  std::printf(
      "  %zu vectors; worst loss %.3f of its bound, worst gradient "
      "%.3f of its\n",
      vectors.size(), worst_loss, worst_grad);
}

TEST(CtxKl, WithKEqualToCAndNoRestItIsTheDenseKlPair) {
  // With k = C the rest bucket is empty (r = 0) and the bucket KL
  // is the dense KL of opcodes 15/16. q is RowSoftmax's, so it is
  // KLDistillFwd's p_s bit for bit, and so is the backward; the loss reads
  // log q off the logits rather than the rounded p_s, so it agrees within
  // f32 rounding. The ids in class order and shuffled.
  const size_t N = 4, C = 6;
  for (const float T : {1.0f, 2.0f, 0.5f}) {
    const std::vector<float> s_logits = RandnVector(N * C, 71, 2.0f);
    const std::vector<float> t_logits = RandnVector(N * C, 72, 2.0f);
    std::vector<float> p_s(N * C), p_t(N * C), dl_kl(N * C);
    float kl = 0.0f;
    const float scale = T * T, seed = 1.0f;
    k::KLDistillFwd(s_logits.data(), t_logits.data(), &kl, p_s.data(),
                    p_t.data(), N, C, T, scale);
    k::KLDistillBwd(p_s.data(), p_t.data(), &seed, dl_kl.data(), N, C, T,
                    scale);
    for (const bool shuffled : {false, true}) {
      seeml::testing::SoftTeacherBlock b;
      b.rows = N;
      b.classes = C;
      b.k = C;
      for (size_t n = 0; n < N; ++n) {
        b.labels.push_back(0);
        b.rest.push_back(0.0f);
        for (size_t j = 0; j < C; ++j) {
          const size_t c = shuffled ? (j * 5 + n) % C : j;  // 5 is prime to 6
          b.ids.push_back(static_cast<int32_t>(c));
          b.probs.push_back(p_t[n * C + c]);
        }
      }
      const std::vector<uint8_t> slot = b.Slot();
      const k::SoftTeacher soft = k::SoftTeacherAt(slot.data(), N, C);
      std::vector<float> q(N * C), dl(N * C);
      float loss = 0.0f;
      k::CtxKlFwd(s_logits.data(), soft, &loss, q.data(), N, C, C, T, scale);
      k::CtxKlBwd(q.data(), soft, &seed, dl.data(), N, C, C, T, scale);
      EXPECT_EQ(std::memcmp(q.data(), p_s.data(), q.size() * 4), 0);
      EXPECT_EQ(std::memcmp(dl.data(), dl_kl.data(), dl.size() * 4), 0);
      EXPECT_NEAR(loss, kl, 2e-6 * std::max(1.0f, std::fabs(kl)));
    }
  }
}

TEST(CtxKl, GradientMatchesCentralDifferences) {
  // d loss / d logit at T = 2 with the T^2 scale, central differences in
  // double against the f32 pair — rows with rest mass, one whose teacher
  // put no mass off its top-k (r = 0), and a top-k slot of probability 0.
  const size_t N = 3, C = 7, K = 3;
  CtxKlCase c = MakeCtxKlCase(N, C, K, 81);
  c.block.probs[1 * K + 0] += c.block.rest[1];  // row 1: r = 0
  c.block.rest[1] = 0.0f;
  c.block.rest[2] += c.block.probs[2 * K + 2];  // row 2: a slot of p = 0
  c.block.probs[2 * K + 2] = 0.0f;
  c.slot = c.block.Slot();
  const float T = 2.0f, scale = T * T, seed = 1.0f;
  std::vector<float> q(N * C), d(N * C);
  float loss = 0.0f;
  k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, T, scale);
  k::CtxKlBwd(q.data(), c.soft(), &seed, d.data(), N, C, K, T, scale);
  const float eps = 1e-2f;
  for (size_t i = 0; i < N * C; ++i) {
    const float saved = c.logits[i];
    float plus = 0.0f, minus = 0.0f;
    c.logits[i] = saved + eps;
    k::CtxKlFwd(c.logits.data(), c.soft(), &plus, q.data(), N, C, K, T, scale);
    c.logits[i] = saved - eps;
    k::CtxKlFwd(c.logits.data(), c.soft(), &minus, q.data(), N, C, K, T, scale);
    c.logits[i] = saved;
    const double numeric = (static_cast<double>(plus) - minus) / (2.0 * eps);
    EXPECT_NEAR(d[i], numeric, 2e-4);
  }
}

TEST(CtxKl, EachRowsGradientSumsToZero) {
  // sum_c (q_c - p*_c) = (1 - q_R) - (1 - r) + q_R - r = 0 for a valid block.
  const size_t N = 5, C = 40, K = 6;
  const CtxKlCase c = MakeCtxKlCase(N, C, K, 91);
  const float T = 1.5f, scale = T * T, seed = 1.0f;
  std::vector<float> q(N * C), d(N * C);
  float loss = 0.0f;
  k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, T, scale);
  k::CtxKlBwd(q.data(), c.soft(), &seed, d.data(), N, C, K, T, scale);
  for (size_t n = 0; n < N; ++n) {
    double sum = 0.0, mass = 0.0;
    for (size_t i = 0; i < C; ++i) {
      sum += d[n * C + i];
      mass += std::fabs(d[n * C + i]);
    }
    EXPECT_GT(mass, 1e-3);
    EXPECT_NEAR(sum, 0.0, 1e-6 * mass + 1e-7);
  }
}

TEST(CtxKl, TheBucketKlIsNonNegativeBoundedByTheDenseKlAndZeroAtAMatch) {
  // The objective's properties: L >= 0; L <= T^2 KL(P || Q) for the dense teacher
  // P the block was cut from (chain rule), with equality when r = 0; L = 0
  // (and the gradient 0) when the student's buckets are the teacher's.
  const size_t N = 4, C = 12, K = 4;
  const float T = 1.0f, scale = 1.0f, seed = 1.0f;
  const CtxKlCase c = MakeCtxKlCase(N, C, K, 101);
  std::vector<float> q(N * C), d(N * C);
  float loss = 0.0f;
  k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, T, scale);
  EXPECT_GT(loss, 0.0f);
  double dense = 0.0;
  for (size_t n = 0; n < N; ++n) {
    double max = -INFINITY, sum = 0.0;
    for (size_t i = 0; i < C; ++i)
      max = std::max(max, static_cast<double>(c.logits[n * C + i]));
    for (size_t i = 0; i < C; ++i)
      sum += std::exp(static_cast<double>(c.logits[n * C + i]) - max);
    for (size_t i = 0; i < C; ++i) {
      const double p = c.block.dense[n * C + i];
      const double log_q = c.logits[n * C + i] - max - std::log(sum);
      dense += p * (std::log(p) - log_q);
    }
  }
  dense /= N;
  EXPECT_LT(loss, dense);
  // The student as the teacher: logits whose softmax is the dense P give
  // matching buckets — a loss and a gradient at f32 rounding.
  std::vector<float> same(N * C);
  for (size_t i = 0; i < N * C; ++i)
    same[i] = static_cast<float>(std::log(c.block.dense[i]));
  k::CtxKlFwd(same.data(), c.soft(), &loss, q.data(), N, C, K, T, scale);
  EXPECT_NEAR(loss, 0.0f, 1e-6);
  EXPECT_GE(loss, -1e-6f);
  k::CtxKlBwd(q.data(), c.soft(), &seed, d.data(), N, C, K, T, scale);
  for (float g : d) EXPECT_NEAR(g, 0.0f, 1e-7);
}

TEST(CtxKl, TheEvalTailsRowsAreTheForwards) {
  // CtxKlRowLoss is the forward's own row helper (the eval tail's ragged
  // batch rescores a row through it): a one-row forward's loss is
  // float(row) * scale bit for bit, and over a whole batch the mean of the
  // rows, scaled, is the forward's loss up to the order of the f64 sum.
  const size_t N = 6, C = 30, K = 5;
  const CtxKlCase c = MakeCtxKlCase(N, C, K, 111);
  const float T = 2.0f, scale = T * T;
  std::vector<float> q(N * C);
  float loss = 0.0f;
  k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, T, scale);
  const k::SoftTeacher soft = c.soft();
  double sum = 0.0;
  for (size_t n = 0; n < N; ++n) {
    const double row = k::CtxKlRowLoss(
        c.logits.data() + n * C, q.data() + n * C, soft.ids + n * K,
        soft.probs + n * K, soft.rest[n], C, K, T);
    sum += row;
    // The row alone, through the forward: the same bits.
    const std::vector<uint8_t> one = [&] {
      seeml::testing::SoftTeacherBlock b = c.block;
      b.rows = 1;
      b.labels = {c.block.labels[n]};
      b.ids.assign(c.block.ids.begin() + n * K,
                   c.block.ids.begin() + (n + 1) * K);
      b.probs.assign(c.block.probs.begin() + n * K,
                     c.block.probs.begin() + (n + 1) * K);
      b.rest = {c.block.rest[n]};
      return b.Slot();
    }();
    std::vector<float> q1(C);
    float alone = 0.0f;
    k::CtxKlFwd(c.logits.data() + n * C, k::SoftTeacherAt(one.data(), 1, K),
                &alone, q1.data(), 1, C, K, T, scale);
    EXPECT_EQ(std::bit_cast<uint32_t>(static_cast<float>(row) * scale),
              std::bit_cast<uint32_t>(alone));
  }
  EXPECT_NEAR(sum / N * scale, loss, 1e-6 * std::max(1.0f, loss));
}

TEST(CtxKl, TheEvalTailReducesItsRowsAsTheForwardDoes) {
  // CtxKlRowsLoss is what the eval tail calls for a batch's real rows: the
  // forward's chunks, in the forward's order. Over a whole batch its sum is
  // the forward's own total — float(sum / N) * scale is the loss CtxKlFwd
  // wrote, bit for bit — and over a prefix it is the sum of the rows'
  // CtxKlRowLoss up to the order of an f64 sum. Rows of 8 classes, so the
  // batch is many chunks (asserted) and the prefix ends inside one.
  const size_t N = 2048, C = 8, K = 3;
  ASSERT_GT(seeml::update::ParallelChunkCount(N, k::RowGrain(C, k::kGrainMath)),
            1u);
  const CtxKlCase c = MakeCtxKlCase(N, C, K, 113);
  const float T = 1.5f, scale = T * T;
  std::vector<float> q(N * C);
  float loss = 0.0f;
  k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, T, scale);
  const k::SoftTeacher soft = c.soft();
  const double whole =
      k::CtxKlRowsLoss(c.logits.data(), q.data(), soft, N, C, K, T);
  EXPECT_EQ(std::bit_cast<uint32_t>(
                static_cast<float>(whole / static_cast<double>(N)) * scale),
            std::bit_cast<uint32_t>(loss));
  for (const size_t rows : {size_t{0}, size_t{1}, size_t{777}, N - 1}) {
    double want = 0.0;
    for (size_t n = 0; n < rows; ++n)
      want += k::CtxKlRowLoss(c.logits.data() + n * C, q.data() + n * C,
                              soft.ids + n * K, soft.probs + n * K,
                              soft.rest[n], C, K, T);
    const double got =
        k::CtxKlRowsLoss(c.logits.data(), q.data(), soft, rows, C, K, T);
    EXPECT_NEAR(got, want, 1e-12 * std::max(1.0, std::fabs(want)));
  }
}

TEST(CtxKl, ATopKIdTheStudentRuledOutKeepsItsFiniteLossInTheTail) {
  // At T = 0.05 a peaked row's top-k id sits 200 below the
  // max in z / T, so its f32 q is exactly 0 while the teacher gives it
  // p = 1/4. The forward reads log q_j off the logits — a finite loss —
  // and so must the eval tail: a rescore from log(q_j) of the stored q
  // read +inf there. The row's argmax stays in the rest bucket, so q_R is
  // 1 and the rest term is finite too.
  const size_t C = 4, K = 1;
  const float T = 0.05f, scale = T * T;
  const std::vector<float> z = {10.0f, 0.0f, 1.0f, 2.0f};
  seeml::testing::SoftTeacherBlock b;
  b.rows = 1;
  b.classes = C;
  b.k = K;
  b.labels = {0};
  b.ids = {1};
  b.probs = {0.25f};
  b.rest = {0.75f};
  const std::vector<uint8_t> slot = b.Slot();
  const k::SoftTeacher soft = k::SoftTeacherAt(slot.data(), 1, K);
  std::vector<float> q(C);
  float loss = 0.0f;
  k::CtxKlFwd(z.data(), soft, &loss, q.data(), 1, C, K, T, scale);
  ASSERT_EQ(q[1], 0.0f);  // the regime: the top-k id's q underflowed
  ASSERT_GT(b.probs[0], 0.0f);
  ASSERT_TRUE(std::isfinite(loss));
  const double row = k::CtxKlRowLoss(z.data(), q.data(), soft.ids, soft.probs,
                                     soft.rest[0], C, K, T);
  ASSERT_TRUE(std::isfinite(row));
  EXPECT_EQ(std::bit_cast<uint32_t>(static_cast<float>(row) * scale),
            std::bit_cast<uint32_t>(loss));
  // The value: 1/4 (log 1/4 + 200) + 3/4 log 3/4, times T^2 — the
  // 200 being (z_0 - z_1) / T, within f32 rounding of 1/T.
  const double want = 0.25 * (std::log(0.25) + 200.0) + 0.75 * std::log(0.75);
  EXPECT_NEAR(row, want, 1e-4);
}

TEST(CtxKl, ARowWithNoRestMassNeverFormsQR) {
  // r = 0 skips the rest term whole. A row whose teacher holds all
  // its mass in the top-k, while the student's rest has underflowed to 0,
  // stays finite — log q_R and r * q_c / q_R (0 / 0) are never formed.
  const size_t N = 2, C = 6, K = 2;
  CtxKlCase c = MakeCtxKlCase(N, C, K, 131);
  c.block.probs[0] += c.block.rest[0];
  c.block.rest[0] = 0.0f;
  c.slot = c.block.Slot();
  for (size_t i = 0; i < C; ++i) c.logits[i] = -1e4f;
  for (size_t j = 0; j < K; ++j) c.logits[c.block.ids[j]] = 0.0f;
  std::vector<float> q(N * C), d(N * C);
  float loss = 0.0f;
  const float seed = 1.0f;
  k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, 1.0f, 1.0f);
  k::CtxKlBwd(q.data(), c.soft(), &seed, d.data(), N, C, K, 1.0f, 1.0f);
  EXPECT_TRUE(std::isfinite(loss));
  for (float g : d) EXPECT_TRUE(std::isfinite(g));
}

TEST(CtxKl, ARestBucketF32CannotHoldIsScoredInTheLogDomain) {
  // Row 0's rest classes sit `gap` below its top-k in z / T (z spread by
  // the temperature), row 1 ordinary. Down to a rest mass of 2^-80 (a gap
  // near 55) the stored q holds it and stays the softmax's own; past that
  // the row is scored in the log domain, its rest classes stored again in
  // shape at 2^-81. At every gap and temperature: loss and gradient finite
  // and the f64 reference's, the row's gradient sums to 0, and the eval
  // tail, which reads the stored q, reads the forward's loss bit for bit.
  const size_t N = 2, C = 40, K = 3;
  for (const float T : {1.0f, 0.25f, 0.05f})
    for (const float gap : {20.0f, 50.0f, 60.0f, 90.0f, 150.0f, 1e4f}) {
      const std::string label =
          "T " + std::to_string(T) + " gap " + std::to_string(gap);
      CtxKlCase c = MakeCtxKlCase(N, C, K, 123);
      ASSERT_GT(c.block.rest[0], 0.0f);
      std::vector<bool> kept(C, false);
      for (size_t j = 0; j < K; ++j)
        kept[static_cast<size_t>(c.block.ids[j])] = true;
      for (size_t i = 0; i < C; ++i)
        c.logits[i] = T * ((kept[i] ? 0.0f : -gap) + 0.01f * (i % 7));
      const float scale = T * T, seed = 1.0f;
      std::vector<float> q(N * C), d(N * C);
      float loss = 0.0f;
      k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, T,
                  scale);
      const CtxKlReference ref = ReferenceCtxKl(c, T, scale, seed);
      if (!(std::fabs(loss - ref.loss) <= 2e-6 * std::fabs(ref.loss)))
        ADD_FAILURE(label + ": loss " + std::to_string(loss) + ", f64 " +
                    std::to_string(ref.loss));
      EXPECT_EQ(static_cast<float>(k::CtxKlRowsLoss(c.logits.data(), q.data(),
                                                    c.soft(), N, C, K, T) /
                                   static_cast<double>(N)) *
                    scale,
                loss);
      double held = 0.0;
      for (size_t i = 0; i < C; ++i)
        if (!kept[i]) held += q[i];
      if (gap <= 50.0f) {
        EXPECT_GT(held, 0x1p-80);
      } else {
        EXPECT_NEAR(held / 0x1p-81, 1.0, 1e-6);
      }
      k::CtxKlBwd(q.data(), c.soft(), &seed, d.data(), N, C, K, T, scale);
      double gmax = 0.0, row0 = 0.0;
      for (double g : ref.grad) gmax = std::max(gmax, std::fabs(g));
      for (size_t i = 0; i < d.size(); ++i) {
        if (i < C) row0 += d[i];
        if (!(std::fabs(d[i] - ref.grad[i]) <= 1e-5 * gmax))
          ADD_FAILURE(label + ": d[" + std::to_string(i) + "] " +
                      std::to_string(d[i]) + ", f64 " +
                      std::to_string(ref.grad[i]));
      }
      EXPECT_NEAR(row0, 0.0, 1e-6 * T);
    }
}

TEST(CtxKl, NonFiniteValuesPropagate) {
  // No clamping: a NaN logit is a NaN loss. A rest bucket of -inf logits
  // holds no mass at any precision against a teacher that put some there:
  // a +inf loss, the gate's to refuse.
  const size_t N = 2, C = 5, K = 2;
  CtxKlCase c = MakeCtxKlCase(N, C, K, 121);
  std::vector<float> q(N * C);
  float loss = 0.0f;
  c.logits[3] = std::numeric_limits<float>::quiet_NaN();
  k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, 1.0f, 1.0f);
  EXPECT_TRUE(std::isnan(loss));
  c = MakeCtxKlCase(N, C, K, 122);
  for (size_t i = 0; i < C; ++i)
    c.logits[i] = -std::numeric_limits<float>::infinity();
  for (size_t j = 0; j < K; ++j) c.logits[c.block.ids[j]] = 0.0f;
  ASSERT_GT(c.block.rest[0], 0.0f);
  k::CtxKlFwd(c.logits.data(), c.soft(), &loss, q.data(), N, C, K, 1.0f, 1.0f);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0f);
}

// --- Optimizers -----------------------------------------------------------------------

TEST(Optimizers, SgdStepWithDecoupledWeightDecay) {
  std::vector<float> p = {1.0f, -2.0f};
  const std::vector<float> g = {0.5f, 0.5f};
  EXPECT_TRUE(
      k::SgdStep(p.data(), g.data(), 2, /*lr=*/0.1f, /*weight_decay=*/0.2f));
  // p -= lr * (g + wd * p)
  EXPECT_NEAR(p[0], 1.0f - 0.1f * (0.5f + 0.2f * 1.0f), 1e-6);
  EXPECT_NEAR(p[1], -2.0f - 0.1f * (0.5f + 0.2f * -2.0f), 1e-6);
}

TEST(Optimizers, AdamWFirstStepMatchesClosedForm) {
  const float lr = 0.01f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.1f;
  const float g0 = 0.4f, p0 = 2.0f;
  std::vector<float> p = {p0}, m = {0.0f}, v = {0.0f};
  const std::vector<float> g = {g0};
  EXPECT_TRUE(k::AdamWStep(p.data(), g.data(), m.data(), v.data(), 1, lr, b1,
                           b2, eps, wd,
                           /*step=*/1));

  // Step 1 bias correction makes m_hat = g and v_hat = g^2 exactly.
  EXPECT_NEAR(m[0], (1.0f - b1) * g0, 1e-7);
  EXPECT_NEAR(v[0], (1.0f - b2) * g0 * g0, 1e-9);
  const float expected = p0 - lr * (g0 / (std::sqrt(g0 * g0) + eps) + wd * p0);
  EXPECT_NEAR(p[0], expected, 1e-6);
}

TEST(Optimizers, AdamWTracksIndependentReference) {
  // Two steps of AdamW against a from-scratch double-precision reference.
  const float lr = 0.05f, b1 = 0.9f, b2 = 0.99f, eps = 1e-8f, wd = 0.01f;
  std::vector<float> p = {1.5f}, m = {0.0f}, v = {0.0f};
  const std::vector<float> grads = {0.3f, -0.2f};

  double rp = 1.5, rm = 0.0, rv = 0.0;
  for (uint64_t step = 1; step <= 2; ++step) {
    const float gf = grads[step - 1];
    EXPECT_TRUE(k::AdamWStep(p.data(), &gf, m.data(), v.data(), 1, lr, b1, b2,
                             eps, wd, step));

    const double gd = gf;
    rm = b1 * rm + (1.0 - b1) * gd;
    rv = b2 * rv + (1.0 - b2) * gd * gd;
    const double mh = rm / (1.0 - std::pow(b1, static_cast<double>(step)));
    const double vh = rv / (1.0 - std::pow(b2, static_cast<double>(step)));
    rp -= lr * (mh / (std::sqrt(vh) + eps) + wd * rp);
  }
  EXPECT_NEAR(p[0], rp, 1e-5);
}

// --- Utility -------------------------------------------------------------------------

TEST(Utility, FillAndCopy) {
  std::vector<float> dst(4, 0.0f);
  k::Fill(dst.data(), 3.5f, 4);
  for (float x : dst) EXPECT_NEAR(x, 3.5f, 0.0);

  const std::vector<float> src = {1, 2, 3, 4};
  k::Copy(src.data(), dst.data(), 4);
  EXPECT_NEAR(dst[0], 1.0f, 0.0);
  EXPECT_NEAR(dst[3], 4.0f, 0.0);
}

// --- Parallel execution: bitwise determinism across thread counts -------------
//
// The kernels partition work into chunks whose geometry depends only on the
// problem shape, so serial and wide executions must produce identical BITS —
// not merely close values. Shapes below are chosen large enough that the
// wide runs actually fan out (multiple chunks per kernel).

/// Pins the pool width for one test; restores automatic resolution after.
struct ScopedThreads {
  explicit ScopedThreads(size_t n) { seeml::update::SetParallelThreadCount(n); }
  ~ScopedThreads() { seeml::update::SetParallelThreadCount(0); }
};

// --- A vocabulary-width row: the softmax sum is not an f32 accumulation ------
//
// A language-model head's row has one or two large exponentials and a long
// tail of small ones. Summed one at a time in f32 the tail falls below the
// running sum's last bit and is dropped: at Qwen2.5-0.5B's 151,936 classes
// the reference backend's loss read 4.6e-4 low and every probability that
// much high (measured 2026-11-30). The rows below have that shape; the
// references are the log-sum-exp in f64.

constexpr size_t kWideC = 151936;

/// `rows` rows of kWideC logits: a tail spread over [-14, -4) and three
/// peaks a row, from a fixed LCG (no <random> distribution: those differ
/// across standard libraries).
std::vector<float> WideLogits(size_t rows, uint32_t seed) {
  std::vector<float> x(rows * kWideC);
  uint32_t s = seed;
  auto unit = [&s] {
    s = s * 1664525u + 1013904223u;
    return static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
  };
  for (size_t r = 0; r < rows; ++r) {
    float* row = x.data() + r * kWideC;
    for (size_t c = 0; c < kWideC; ++c) row[c] = -4.0f - 10.0f * unit();
    row[(r * 7919 + 13) % kWideC] = 0.0f;
    row[(r * 104729 + 977) % kWideC] = -0.5f;
    row[(r * 1299709 + 31) % kWideC] = -1.5f;
  }
  return x;
}

/// log softmax(row * inv_T) in f64, the whole row.
std::vector<double> LogSoftmaxF64(const float* row, float inv_T) {
  std::vector<double> out(kWideC);
  double max_v = static_cast<double>(row[0] * inv_T);
  for (size_t c = 1; c < kWideC; ++c)
    max_v = std::max(max_v, static_cast<double>(row[c] * inv_T));
  double sum = 0.0;
  for (size_t c = 0; c < kWideC; ++c)
    sum += std::exp(static_cast<double>(row[c] * inv_T) - max_v);
  const double log_sum = std::log(sum);
  for (size_t c = 0; c < kWideC; ++c)
    out[c] = static_cast<double>(row[c] * inv_T) - max_v - log_sum;
  return out;
}

TEST(SoftmaxXEnt, AVocabularyWidthRowSumsToOneAndMatchesF64) {
  const size_t N = 6;
  const std::vector<float> logits = WideLogits(N, 0x5eed);
  // Labels on a peak, on the tail, and (masked variant) absent.
  std::vector<int32_t> labels(N);
  for (size_t r = 0; r < N; ++r)
    labels[r] = static_cast<int32_t>(r % 2 ? (r * 7919 + 13) % kWideC
                                           : (r * 50021 + 5) % kWideC);
  double ref = 0.0, ref_masked = 0.0;
  size_t targets = 0;
  std::vector<int32_t> masked = labels;
  masked[1] = masked[4] = -1;
  for (size_t r = 0; r < N; ++r) {
    const double nll = -LogSoftmaxF64(logits.data() + r * kWideC,
                                      1.0f)[static_cast<size_t>(labels[r])];
    ref += nll;
    if (masked[r] >= 0) {
      ref_masked += nll;
      ++targets;
    }
  }
  ref /= static_cast<double>(N);
  ref_masked /= static_cast<double>(targets);

  std::vector<float> probs(N * kWideC), probs_wide(N * kWideC);
  float loss = 0.0f, loss_wide = 0.0f, loss_masked = 0.0f;
  {
    ScopedThreads one(1);
    k::SoftmaxXEntFwd(logits.data(), labels.data(), &loss, probs.data(), N,
                      kWideC);
  }
  {
    ScopedThreads four(4);
    k::SoftmaxXEntFwd(logits.data(), labels.data(), &loss_wide,
                      probs_wide.data(), N, kWideC);
  }
  // The f32 accumulation missed these by 1e-4 and more.
  EXPECT_NEAR(loss, ref, 2e-6);
  for (size_t r = 0; r < N; ++r) {
    double total = 0.0;
    for (size_t c = 0; c < kWideC; ++c)
      total += static_cast<double>(probs[r * kWideC + c]);
    EXPECT_NEAR(total, 1.0, 1e-6);
  }
  // One row, one order: the thread count changes no bit.
  EXPECT_EQ(std::bit_cast<uint32_t>(loss), std::bit_cast<uint32_t>(loss_wide));
  EXPECT_EQ(std::memcmp(probs.data(), probs_wide.data(),
                        probs.size() * sizeof(float)),
            0);

  // The gradient is built on the same probabilities: a row's sums to zero.
  const float seed = 1.0f;
  std::vector<float> d(N * kWideC);
  k::SoftmaxXEntBwd(probs.data(), labels.data(), &seed, d.data(), N, kWideC);
  for (size_t r = 0; r < N; ++r) {
    double total = 0.0;
    for (size_t c = 0; c < kWideC; ++c)
      total += static_cast<double>(d[r * kWideC + c]);
    EXPECT_NEAR(total * static_cast<double>(N), 0.0, 1e-6);
  }

  k::SoftmaxXEntMaskedFwd(logits.data(), masked.data(), &loss_masked,
                          probs_wide.data(), N, kWideC);
  EXPECT_NEAR(loss_masked, ref_masked, 2e-6);
}

TEST(KLDistill, AVocabularyWidthRowMatchesF64) {
  const size_t N = 2;
  const float T = 2.0f;
  const std::vector<float> student = WideLogits(N, 0x5eed);
  const std::vector<float> teacher = WideLogits(N, 0xfeed);
  double ref = 0.0;
  for (size_t r = 0; r < N; ++r) {
    const std::vector<double> ls =
        LogSoftmaxF64(student.data() + r * kWideC, 1.0f / T);
    const std::vector<double> lt =
        LogSoftmaxF64(teacher.data() + r * kWideC, 1.0f / T);
    for (size_t c = 0; c < kWideC; ++c)
      ref += std::exp(lt[c]) * (lt[c] - ls[c]);
  }
  ref /= static_cast<double>(N);
  std::vector<float> p_s(N * kWideC), p_t(N * kWideC);
  float loss = 0.0f;
  k::KLDistillFwd(student.data(), teacher.data(), &loss, p_s.data(), p_t.data(),
                  N, kWideC, T, 1.0f);
  EXPECT_NEAR(loss, ref, 2e-6);
  for (size_t r = 0; r < N; ++r) {
    double total = 0.0;
    for (size_t c = 0; c < kWideC; ++c)
      total += static_cast<double>(p_t[r * kWideC + c]);
    EXPECT_NEAR(total, 1.0, 1e-6);
  }
}

template <typename Fn>
std::vector<float> RunAtWidth(size_t threads, size_t out_size, Fn&& fill) {
  ScopedThreads scoped(threads);
  std::vector<float> out(out_size, 0.0f);
  fill(out.data());
  return out;
}

#define EXPECT_BITWISE_EQ_F32(a, b)                             \
  do {                                                          \
    const std::vector<float> bitwise_a_ = (a);                  \
    const std::vector<float> bitwise_b_ = (b);                  \
    ASSERT_EQ(bitwise_a_.size(), bitwise_b_.size());            \
    EXPECT_EQ(std::memcmp(bitwise_a_.data(), bitwise_b_.data(), \
                          bitwise_a_.size() * sizeof(float)),   \
              0);                                               \
  } while (0)

TEST(ParallelDeterminism, GemmNtTailPathsAreThreadCountInvariant) {
  // #66's eight-lane NT core: K = 21 runs the 8-lane main loop AND the
  // k % 8 tail, N = 259 runs the 4-column path AND the 1-column path across
  // the kTileN boundary (256), M = 69 is two tasks (the grid's row bands
  // are 64 rows), the second a ragged five rows. Both NT variants must be
  // bit-identical at 1 and 8 threads — the lane rule is a pure function of
  // K.
  const size_t M = 69, N = 259, K = 21;
  const std::vector<float> a = RandnVector(M * K, 15);
  const std::vector<float> bt = RandnVector(N * K, 16);
  std::vector<int8_t> q8(N * K);
  for (size_t i = 0; i < q8.size(); ++i)
    q8[i] = static_cast<int8_t>((i * 53 + 7) % 255 - 127);
  auto nt = [&](float* c) { k::GemmNT(a.data(), bt.data(), c, M, N, K); };
  auto ntq8 = [&](float* c) {
    k::GemmNTQ8(a.data(), q8.data(), c, M, N, K, 0.02f);
  };
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, M * N, nt), RunAtWidth(8, M * N, nt));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, M * N, ntq8), RunAtWidth(8, M * N, ntq8));
  // And the values are right: against a double reference with dequant.
  const std::vector<float> got = RunAtWidth(1, M * N, ntq8);
  for (size_t m = 0; m < M; ++m)
    for (size_t n = 0; n < N; ++n) {
      double ref = 0.0;
      for (size_t kk = 0; kk < K; ++kk)
        ref += static_cast<double>(a[m * K + kk]) * q8[n * K + kk];
      EXPECT_NEAR(got[m * N + n], 0.02 * ref, 1e-4 * (1.0 + std::fabs(ref)));
    }
}

TEST(Gemm, TheKTiledNtCoreIsTheUntiledCoreBitForBit) {
  // GemmNT's K tiling (kernel_policy.h, NtKTiles): a vocabulary-wide inner
  // dimension streamed whole rows of B per output pair — 75 GFLOP/s at
  // Qwen2.5-0.5B's head input gradient where the other forms ran at 230-290
  // (2026-12-02). The tiled core carries each output's eight lane
  // accumulators across the tiles, so it must be the untiled core's bits on
  // every shape, storage form, tile setting and thread count — the tiling
  // is a traversal, never a reduction order. `min_k` forces each path here:
  // SIZE_MAX keeps the untiled core, 0 tiles everything.
  const k::NtKTiles untiled{1024, 64, 64, SIZE_MAX};
  // (k, cols, rows): tiles shorter and longer than K, a K that is and is not
  // a multiple of the tile, blocks narrower than a 4-column group and odd
  // row blocks (which the core rounds to even), one-block-fits-all, and
  // blocks of SIZE_MAX: the core clamps a block to the task's cell (rounded
  // to even unclamped, a row block of SIZE_MAX is a loop step of zero).
  const k::NtKTiles settings[] = {{8, 4, 2, 0},
                                  {16, 5, 3, 0},
                                  {24, 64, 64, 0},
                                  {64, 7, 1, 0},
                                  {1024, 64, 64, 0},
                                  {40, 1, 5, 0},
                                  {32, SIZE_MAX, SIZE_MAX, 0}};
  struct Shape {
    size_t M, N, K;
  };
  // K % 8 tails of 0, 5 and 7; K below one lane block; odd M; N % 4 != 0;
  // N across the default N tile.
  const Shape shapes[] = {{5, 259, 21}, {6, 9, 64},  {7, 13, 127},
                          {1, 3, 5},    {9, 6, 200}, {4, 8, 1031}};
  for (const Shape& sh : shapes) {
    const size_t M = sh.M, N = sh.N, K = sh.K;
    const std::vector<float> a = RandnVector(M * K, 41);
    const std::vector<float> bt = RandnVector(N * K, 42);
    const std::vector<float> d = RandnVector(M * N, 43);
    const std::vector<float> ks = RandnVector(K, 44);
    std::vector<int8_t> q8(N * K);
    for (size_t i = 0; i < q8.size(); ++i)
      q8[i] = static_cast<int8_t>((i * 53 + 7) % 255 - 127);
    std::vector<uint16_t> bh(N * K);
    for (size_t i = 0; i < bh.size(); ++i)
      bh[i] = seeml::update::Float32ToBf16Bits(bt[i]);
    // Five forms: f32, f32 with an addend and a scale, int8 per tensor,
    // int8 per column (the tiled core scales A a tile at a time), bf16.
    using Run = std::function<void(float*, const k::NtKTiles&)>;
    const Run forms[] = {[&](float* c, const k::NtKTiles& kt) {
      k::GemmNT(a.data(), bt.data(), c, M, N, K, k::kDefaultGemmTiles, nullptr,
                1.0f, kt);
    }, [&](float* c, const k::NtKTiles& kt) {
      k::GemmNT(a.data(), bt.data(), c, M, N, K, k::kDefaultGemmTiles, d.data(),
                0.37f, kt);
    }, [&](float* c, const k::NtKTiles& kt) {
      k::GemmNTQ8(a.data(), q8.data(), c, M, N, K, 0.02f, k::kDefaultGemmTiles,
                  nullptr, kt);
    }, [&](float* c, const k::NtKTiles& kt) {
      k::GemmNTQ8(a.data(), q8.data(), c, M, N, K, 99.0f, k::kDefaultGemmTiles,
                  ks.data(), kt);
    }, [&](float* c, const k::NtKTiles& kt) {
      k::GemmNTBF16(a.data(), bh.data(), c, M, N, K, k::kDefaultGemmTiles, kt);
    }};
    for (const Run& form : forms) {
      const std::vector<float> want =
          RunAtWidth(1, M * N, [&](float* c) { form(c, untiled); });
      for (const k::NtKTiles& kt : settings)
        for (size_t threads : {size_t{1}, size_t{3}, size_t{8}})
          EXPECT_BITWISE_EQ_F32(
              want, RunAtWidth(threads, M * N, [&](float* c) { form(c, kt); }));
    }
  }
  // The shapes above are one task each (the grid wants 2^20 products a
  // task), so their thread loop exercises the pool, not a split. These two
  // are several tasks — every form's tiled core must be the untiled core's
  // bits when the work is divided among threads too. The first splits into
  // row bands. The second is two column bands (N is above the N tile), so
  // a task's columns start past zero — with an odd row, a leftover column
  // and a K % 8 tail in it.
  for (const Shape& sh : {Shape{24, 40, 9000}, Shape{7, 601, 517}}) {
    const size_t M = sh.M, N = sh.N, K = sh.K;
    const std::vector<float> a = RandnVector(M * K, 51);
    const std::vector<float> bt = RandnVector(N * K, 52);
    const std::vector<float> ks = RandnVector(K, 53);
    std::vector<int8_t> q8(N * K);
    for (size_t i = 0; i < q8.size(); ++i)
      q8[i] = static_cast<int8_t>((i * 53 + 7) % 255 - 127);
    std::vector<uint16_t> bh(N * K);
    for (size_t i = 0; i < bh.size(); ++i)
      bh[i] = seeml::update::Float32ToBf16Bits(bt[i]);
    using Run = std::function<void(float*, const k::NtKTiles&)>;
    const Run forms[] = {[&](float* c, const k::NtKTiles& kt) {
      k::GemmNT(a.data(), bt.data(), c, M, N, K, k::kDefaultGemmTiles, nullptr,
                0.5f, kt);
    }, [&](float* c, const k::NtKTiles& kt) {
      k::GemmNTQ8(a.data(), q8.data(), c, M, N, K, 0.02f, k::kDefaultGemmTiles,
                  nullptr, kt);
    }, [&](float* c, const k::NtKTiles& kt) {
      k::GemmNTQ8(a.data(), q8.data(), c, M, N, K, 99.0f, k::kDefaultGemmTiles,
                  ks.data(), kt);
    }, [&](float* c, const k::NtKTiles& kt) {
      k::GemmNTBF16(a.data(), bh.data(), c, M, N, K, k::kDefaultGemmTiles, kt);
    }};
    for (const Run& form : forms) {
      const std::vector<float> want =
          RunAtWidth(1, M * N, [&](float* c) { form(c, untiled); });
      for (const k::NtKTiles& kt :
           {k::NtKTiles{1024, 64, 64, 0}, k::NtKTiles{256, 12, 6, 0},
            k::NtKTiles{64, SIZE_MAX, SIZE_MAX, 0}})
        for (size_t threads : {size_t{1}, size_t{3}, size_t{8}})
          EXPECT_BITWISE_EQ_F32(
              want, RunAtWidth(threads, M * N, [&](float* c) { form(c, kt); }));
    }
  }
  // The defaults tile at their own threshold and leave shorter K alone;
  // a tile that is not a multiple of the lane count is not a tiling the
  // core accepts — it keeps the untiled core rather than move a term to
  // another lane.
  EXPECT_TRUE(k::NtKTilesValid(k::kDefaultNtKTiles));
  EXPECT_EQ(k::kDefaultNtKTiles.k % 8, 0u);
  EXPECT_FALSE(k::NtKTilesValid(k::NtKTiles{12, 64, 64, 0}));
  {
    const size_t M = 3, N = 5, K = k::kDefaultNtKTiles.min_k + 13;
    const std::vector<float> a = RandnVector(M * K, 45);
    const std::vector<float> bt = RandnVector(N * K, 46);
    auto at = [&](const k::NtKTiles& kt) {
      return RunAtWidth(8, M * N, [&](float* c) {
        k::GemmNT(a.data(), bt.data(), c, M, N, K, k::kDefaultGemmTiles,
                  nullptr, 1.0f, kt);
      });
    };
    const std::vector<float> want = at(untiled);
    EXPECT_BITWISE_EQ_F32(want, at(k::kDefaultNtKTiles));
    EXPECT_BITWISE_EQ_F32(want, at(k::NtKTiles{12, 64, 64, 0}));
  }
}

TEST(Gemm, Q8NtIsBitwiseTheF32NtOverTheWidenedMatrixTimesScale) {
  // #104: GemmNTQ8 widens each eight-wide block of B before the lane loop
  // (so the int8 form vectorizes like the f32 one). Widening is exact, the
  // lane rule and combine order are shared, and the scale is one final
  // multiply — so the q8 kernel must equal scale * GemmNT over the widened
  // matrix bit for bit, at 1 and 8 threads. K = 21 runs the 8-lane loop and
  // the tail; N = 259 runs the 4-column and 1-column paths across the
  // kTileN boundary; M = 37 gives ragged row chunks.
  const size_t M = 37, N = 259, K = 21;
  const float scale = 0.0123f;
  const std::vector<float> a = RandnVector(M * K, 75);
  std::vector<int8_t> q8(N * K);
  std::vector<float> widened(N * K);
  for (size_t i = 0; i < q8.size(); ++i) {
    q8[i] = static_cast<int8_t>((i * 97 + 13) % 255 - 127);
    widened[i] = static_cast<float>(q8[i]);
  }
  for (const size_t threads : {size_t{1}, size_t{8}}) {
    ScopedThreads scoped(threads);
    std::vector<float> want(M * N), got(M * N);
    k::GemmNT(a.data(), widened.data(), want.data(), M, N, K);
    for (float& w : want) w = scale * w;
    k::GemmNTQ8(a.data(), q8.data(), got.data(), M, N, K, scale);
    EXPECT_EQ(std::memcmp(got.data(), want.data(), M * N * sizeof(float)), 0);
  }
}

TEST(ParallelDeterminism, GemmFamilyIsThreadCountInvariant) {
  // M = 69 is two tasks — a full 64-row band and a ragged five rows; at 64
  // rows or fewer both widths would run the one same call.
  const size_t M = 69, N = 96, K = 48;
  const std::vector<float> a = RandnVector(M * K, 11);
  const std::vector<float> b = RandnVector(K * N, 12);
  const std::vector<float> bt = RandnVector(N * K, 13);
  const std::vector<float> at = RandnVector(K * M, 14);
  std::vector<int8_t> q8(K * N);
  for (size_t i = 0; i < q8.size(); ++i)
    q8[i] = static_cast<int8_t>((i * 37 + 11) % 255 - 127);

  auto nn = [&](float* c) { k::GemmNN(a.data(), b.data(), c, M, N, K); };
  auto nt = [&](float* c) { k::GemmNT(a.data(), bt.data(), c, M, N, K); };
  auto tn = [&](float* c) { k::GemmTN(at.data(), b.data(), c, M, N, K); };
  auto acc = [&](float* c) {
    k::Fill(c, 0.25f, M * N);
    k::GemmAccNN(a.data(), b.data(), c, M, N, K, 0.5f);
  };
  auto nnq8 = [&](float* c) {
    k::GemmNNQ8(a.data(), q8.data(), c, M, N, K, 0.01f);
  };
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, M * N, nn), RunAtWidth(8, M * N, nn));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, M * N, nt), RunAtWidth(8, M * N, nt));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, M * N, tn), RunAtWidth(8, M * N, tn));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, M * N, acc), RunAtWidth(8, M * N, acc));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, M * N, nnq8), RunAtWidth(8, M * N, nnq8));
}

TEST(ParallelDeterminism, GemmTilesNeverChangeBits) {
  // The tile geometry (plan v11, tool/autotune.py's knob) picks traversal
  // order and the K panel a pass folds in; with the K tile a multiple of
  // the 4-wide unroll the per-element expression is identical under every
  // geometry — the contract that lets a measured table pick any of them.
  // Ragged M/N/K cross every tile boundary the candidate set has.
  const size_t M = 37, N = 517, K = 131;
  const std::vector<float> a = RandnVector(M * K, 21);
  const std::vector<float> b = RandnVector(K * N, 22);
  const std::vector<float> bt = RandnVector(N * K, 23);
  const std::vector<float> at = RandnVector(K * M, 24);
  const std::vector<float> bias = RandnVector(N, 25);
  std::vector<int8_t> q8(K * N), q8t(N * K);
  std::vector<uint16_t> bh(K * N), bth(N * K);
  for (size_t i = 0; i < q8.size(); ++i) {
    q8[i] = static_cast<int8_t>((i * 37 + 11) % 255 - 127);
    q8t[i] = static_cast<int8_t>((i * 53 + 7) % 255 - 127);
    bh[i] = seeml::update::Float32ToBf16Bits(b[i]);
    bth[i] = seeml::update::Float32ToBf16Bits(bt[i]);
  }
  using seeml::update::EpilogueAct;
  const k::GemmTiles candidates[] = {{64, 256}, {4, 1},      {16, 64}, {128, 4},
                                     {512, 16}, {256, 1024}, {8, 517}};
  auto run = [&](const k::GemmTiles& t) {
    std::vector<float> out;
    auto push = [&](const std::vector<float>& c) {
      out.insert(out.end(), c.begin(), c.end());
    };
    std::vector<float> c(M * N);
    k::GemmNN(a.data(), b.data(), c.data(), M, N, K, bias.data(),
              EpilogueAct::kGelu, t);
    push(c);
    k::GemmNT(a.data(), bt.data(), c.data(), M, N, K, t);
    push(c);
    k::GemmTN(at.data(), b.data(), c.data(), M, N, K, t);
    push(c);
    k::Fill(c.data(), 0.25f, M * N);
    k::GemmAccNN(a.data(), b.data(), c.data(), M, N, K, 0.5f, t);
    push(c);
    k::GemmNNQ8(a.data(), q8.data(), c.data(), M, N, K, 0.01f,
                EpilogueAct::kSilu, t);
    push(c);
    k::GemmNTQ8(a.data(), q8t.data(), c.data(), M, N, K, 0.02f, t);
    push(c);
    k::GemmNNBF16(a.data(), bh.data(), c.data(), M, N, K, bias.data(),
                  EpilogueAct::kRelu, t);
    push(c);
    k::GemmNTBF16(a.data(), bth.data(), c.data(), M, N, K, t);
    push(c);
    return out;
  };
  const std::vector<float> reference = run(k::kDefaultGemmTiles);
  for (const k::GemmTiles& t : candidates) {
    EXPECT_TRUE(k::GemmTilesValid(t));
    EXPECT_BITWISE_EQ_F32(run(t), reference);
    ScopedThreads eight(8);
    EXPECT_BITWISE_EQ_F32(run(t), reference);
  }
  EXPECT_FALSE(k::GemmTilesValid({6, 16}));
  EXPECT_FALSE(k::GemmTilesValid({0, 16}));
  EXPECT_FALSE(k::GemmTilesValid({64, 0}));
}

TEST(ParallelDeterminism, LossReductionsAreThreadCountInvariant) {
  const size_t N = 2048, C = 8;
  const std::vector<float> logits = RandnVector(N * C, 21);
  const std::vector<float> targets = RandnVector(N * C, 22);
  std::vector<int32_t> labels(N);
  for (size_t i = 0; i < N; ++i) labels[i] = static_cast<int32_t>(i % C);

  auto xent = [&](float* out) {
    std::vector<float> probs(N * C);
    k::SoftmaxXEntFwd(logits.data(), labels.data(), out, probs.data(), N, C);
    std::memcpy(out + 1, probs.data(),
                std::min<size_t>(N * C, 63) * sizeof(float));
  };
  // MseFwd sums a chunk per kGrainCheap elements: several chunks, the last
  // one ragged, or both widths run the one same loop.
  const size_t mse_n = 2 * k::kGrainCheap + 1000;
  ASSERT_GT(seeml::update::ParallelChunkCount(mse_n, k::kGrainCheap), 1u);
  const std::vector<float> mse_pred = RandnVector(mse_n, 23);
  const std::vector<float> mse_target = RandnVector(mse_n, 24);
  auto mse = [&](float* out) {
    k::MseFwd(mse_pred.data(), mse_target.data(), out, mse_n);
  };
  auto kl = [&](float* out) {
    std::vector<float> p_s(N * C), p_t(N * C);
    k::KLDistillFwd(logits.data(), targets.data(), out, p_s.data(), p_t.data(),
                    N, C, 2.0f, 4.0f);
  };
  // The ctx-kl pair (v28): N rows over several chunks — the forward's f64
  // partials combined in chunk order, the backward row-parallel — at one,
  // three and the default width, the loss, q and dlogits.
  const size_t ctx_k = 3;
  ASSERT_GT(seeml::update::ParallelChunkCount(N, k::RowGrain(C, k::kGrainMath)),
            1u);
  const seeml::testing::SoftTeacherBlock block =
      seeml::testing::MakeSoftTeacher(N, C, ctx_k, 25);
  const std::vector<uint8_t> slot = block.Slot();
  auto ctx = [&](float* out) {
    const k::SoftTeacher soft = k::SoftTeacherAt(slot.data(), N, ctx_k);
    const float seed = 0.5f;
    k::CtxKlFwd(logits.data(), soft, out, out + 1, N, C, ctx_k, 2.0f, 4.0f);
    k::CtxKlBwd(out + 1, soft, &seed, out + 1 + N * C, N, C, ctx_k, 2.0f, 4.0f);
  };
  const size_t ctx_out = 1 + 2 * N * C;
  // The eval tail's sum over a batch's real rows (CtxKlRowsLoss): an f64,
  // carried out as its two f32 halves, over a prefix that ends mid-chunk.
  auto ctx_tail = [&](float* out) {
    const k::SoftTeacher soft = k::SoftTeacherAt(slot.data(), N, ctx_k);
    std::vector<float> q(N * C);
    float loss = 0.0f;
    k::CtxKlFwd(logits.data(), soft, &loss, q.data(), N, C, ctx_k, 2.0f, 4.0f);
    const double sum = k::CtxKlRowsLoss(logits.data(), q.data(), soft, N - 345,
                                        C, ctx_k, 2.0f);
    std::memcpy(out, &sum, sizeof(sum));
  };
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 2, ctx_tail), RunAtWidth(3, 2, ctx_tail));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 2, ctx_tail), RunAtWidth(0, 2, ctx_tail));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 64, xent), RunAtWidth(8, 64, xent));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 1, mse), RunAtWidth(8, 1, mse));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 1, kl), RunAtWidth(8, 1, kl));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, ctx_out, ctx),
                        RunAtWidth(3, ctx_out, ctx));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, ctx_out, ctx),
                        RunAtWidth(0, ctx_out, ctx));
}

TEST(ParallelDeterminism, StatefulKernelsAreThreadCountInvariant) {
  const size_t n = 100'000;
  const std::vector<float> g = RandnVector(n, 31);
  const std::vector<float> p0 = RandnVector(n, 32);
  const std::vector<float> m0 = RandnVector(n, 33, 0.1f);
  std::vector<float> v0(n);
  for (size_t i = 0; i < n; ++i) v0[i] = std::fabs(m0[i]) + 0.01f;

  auto adamw = [&](float* out) {
    std::vector<float> p = p0, m = m0, v = v0;
    EXPECT_TRUE(k::AdamWStep(p.data(), g.data(), m.data(), v.data(), n, 0.01f,
                             0.9f, 0.999f, 1e-8f, 0.01f, 3));
    std::memcpy(out, p.data(), n * sizeof(float));
  };
  auto clip = [&](float* out) {
    std::memcpy(out, g.data(), n * sizeof(float));
    EXPECT_TRUE(k::ClipNorm(out, n, 1.0f));  // ||g|| >> 1: rescales
  };
  const size_t rows = 64, cols = 2048;
  const std::vector<float> dy = RandnVector(rows * cols, 34);
  auto reduce = [&](float* out) { k::ReduceRows(dy.data(), out, rows, cols); };
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, n, adamw), RunAtWidth(8, n, adamw));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, n, clip), RunAtWidth(8, n, clip));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 2048, reduce),
                        RunAtWidth(8, 2048, reduce));
}

TEST(ParallelDeterminism, RowAndElementwiseKernelsAreThreadCountInvariant) {
  const size_t rows = 512, cols = 96;
  const size_t n = rows * cols;
  const std::vector<float> x = RandnVector(n, 41);
  const std::vector<float> dy = RandnVector(n, 42);
  const std::vector<float> gamma = RandnVector(cols, 43);
  const std::vector<float> beta = RandnVector(cols, 44);

  auto layernorm = [&](float* out) {
    std::vector<float> mean(rows), rstd(rows), y(n), dx(n);
    k::LayerNormFwd(x.data(), gamma.data(), beta.data(), y.data(), mean.data(),
                    rstd.data(), rows, cols);
    k::LayerNormBwd(dy.data(), x.data(), gamma.data(), mean.data(), rstd.data(),
                    dx.data(), rows, cols);
    std::memcpy(out, y.data(), n * sizeof(float));
    std::memcpy(out + n, dx.data(), n * sizeof(float));
  };
  auto gelu = [&](float* out) {
    k::GeluFwd(x.data(), out, n);
    k::GeluBwd(dy.data(), x.data(), out + n, n);
  };
  auto silu = [&](float* out) {
    k::SiluFwd(x.data(), out, n);
    k::SiluBwd(dy.data(), x.data(), out + n, n);
  };
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 2 * n, layernorm),
                        RunAtWidth(8, 2 * n, layernorm));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 2 * n, gelu), RunAtWidth(8, 2 * n, gelu));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 2 * n, silu), RunAtWidth(8, 2 * n, silu));
}

// --- Transformer family (plan v6) ---------------------------------------------

TEST(RmsNorm, ForwardMatchesNaiveFormula) {
  const size_t rows = 3, cols = 5;
  const std::vector<float> x = RandnVector(rows * cols, 60);
  const std::vector<float> gamma = RandnVector(cols, 61);
  std::vector<float> y(rows * cols), rstd(rows);
  k::RmsNormFwd(x.data(), gamma.data(), y.data(), rstd.data(), rows, cols);
  for (size_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (size_t c = 0; c < cols; ++c)
      ss += static_cast<double>(x[r * cols + c]) * x[r * cols + c];
    const double rs = 1.0 / std::sqrt(ss / cols + 1e-5);
    EXPECT_NEAR(rstd[r], static_cast<float>(rs), 1e-5);
    for (size_t c = 0; c < cols; ++c)
      EXPECT_NEAR(y[r * cols + c],
                  static_cast<float>(x[r * cols + c] * rs * gamma[c]), 1e-5);
  }
}

TEST(Normalization, TheEpsilonIsTheModelsAndTheDefaultIsTheOldBits) {
  // P7 (#96): the forwards take the plan's epsilon. The default argument is
  // the same 1e-5f the kernels hard-coded, so an unchanged model computes
  // the same bits; a Qwen2-class 1e-6 changes rstd exactly as the formula
  // says. Rows with a small mean square make the epsilon visible.
  const size_t rows = 3, cols = 7;
  std::vector<float> x = RandnVector(rows * cols, 65);
  for (float& v : x) v *= 1e-3f;
  const std::vector<float> gamma = RandnVector(cols, 66);
  const std::vector<float> beta = RandnVector(cols, 67);
  std::vector<float> y0(rows * cols), y1(rows * cols), r0(rows), r1(rows);
  std::vector<float> m0(rows), m1(rows);
  k::RmsNormFwd(x.data(), gamma.data(), y0.data(), r0.data(), rows, cols);
  k::RmsNormFwd(x.data(), gamma.data(), y1.data(), r1.data(), rows, cols,
                1e-5f);
  EXPECT_BITWISE_EQ_F32(y0, y1);
  k::RmsNormFwd(x.data(), gamma.data(), y1.data(), r1.data(), rows, cols,
                1e-6f);
  for (size_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (size_t c = 0; c < cols; ++c)
      ss += static_cast<double>(x[r * cols + c]) * x[r * cols + c];
    EXPECT_NEAR(r1[r], 1.0 / std::sqrt(ss / cols + 1e-6), 1e-4 * r1[r]);
    EXPECT_GT(r1[r], r0[r] * 1.2f);  // the epsilon dominates these rows
  }
  k::LayerNormFwd(x.data(), gamma.data(), beta.data(), y0.data(), m0.data(),
                  r0.data(), rows, cols);
  k::LayerNormFwd(x.data(), gamma.data(), beta.data(), y1.data(), m1.data(),
                  r1.data(), rows, cols, 1e-5f);
  EXPECT_BITWISE_EQ_F32(y0, y1);
  k::LayerNormFwd(x.data(), gamma.data(), beta.data(), y1.data(), m1.data(),
                  r1.data(), rows, cols, 1e-6f);
  EXPECT_GT(r1[0], r0[0] * 1.2f);
}

TEST(RmsNorm, BackwardMatchesFiniteDifferences) {
  const size_t rows = 2, cols = 4, n = rows * cols;
  const std::vector<float> x = RandnVector(n, 62);
  const std::vector<float> gamma = RandnVector(cols, 63);
  const std::vector<float> dy = RandnVector(n, 64);
  std::vector<float> y(n), rstd(rows), dx(n);
  k::RmsNormFwd(x.data(), gamma.data(), y.data(), rstd.data(), rows, cols);
  k::RmsNormBwd(dy.data(), x.data(), gamma.data(), rstd.data(), dx.data(), rows,
                cols);
  // L = sum(dy * y): dL/dx_i must match the central difference.
  const double eps = 1e-3;
  for (size_t i = 0; i < n; ++i) {
    std::vector<float> xp = x, xm = x;
    xp[i] += static_cast<float>(eps);
    xm[i] -= static_cast<float>(eps);
    std::vector<float> yp(n), ym(n), tmp(rows);
    k::RmsNormFwd(xp.data(), gamma.data(), yp.data(), tmp.data(), rows, cols);
    k::RmsNormFwd(xm.data(), gamma.data(), ym.data(), tmp.data(), rows, cols);
    double lp = 0.0, lm = 0.0;
    for (size_t j = 0; j < n; ++j) {
      lp += static_cast<double>(dy[j]) * yp[j];
      lm += static_cast<double>(dy[j]) * ym[j];
    }
    EXPECT_NEAR(dx[i], static_cast<float>((lp - lm) / (2 * eps)), 2e-3);
  }
}

TEST(Rope, BackwardIsTheExactAdjointOfForward) {
  // For an orthogonal per-pair rotation R: <R x, y> == <x, R^T y> for all
  // x, y — the defining property of the VJP the backward kernel implements.
  const size_t B = 2, S = 3, H = 2, d = 4, n = B * S * H * d;
  const std::vector<float> x = RandnVector(n, 70);
  const std::vector<float> y = RandnVector(n, 71);
  std::vector<float> rx(n), rty(n);
  k::RopeFwd(x.data(), rx.data(), B, S, H, d, 10000.0f);
  k::RopeBwd(y.data(), rty.data(), B, S, H, d, 10000.0f);
  double lhs = 0.0, rhs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    lhs += static_cast<double>(rx[i]) * y[i];
    rhs += static_cast<double>(x[i]) * rty[i];
  }
  EXPECT_NEAR(static_cast<float>(lhs), static_cast<float>(rhs), 1e-4);
  // Position 0 rotates by angle 0: the first row of every sequence is
  // passed through bit-for-bit.
  for (size_t b = 0; b < B; ++b)
    for (size_t c = 0; c < H * d; ++c)
      EXPECT_EQ(rx[b * S * H * d + c], x[b * S * H * d + c]);
}

TEST(Attention, ForwardMatchesNaiveReferenceAndIsCausal) {
  const size_t B = 2, S = 3, H = 2, d = 2, D = H * d;
  const std::vector<float> q = RandnVector(B * S * D, 80);
  const std::vector<float> k2 = RandnVector(B * S * D, 81);
  const std::vector<float> v = RandnVector(B * S * D, 82);
  std::vector<float> o(B * S * D), p(B * H * S * S);
  k::AttnFwd(q.data(), k2.data(), v.data(), o.data(), p.data(), B, S, H, d);

  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));
  for (size_t b = 0; b < B; ++b)
    for (size_t h = 0; h < H; ++h)
      for (size_t i = 0; i < S; ++i) {
        // Softmax over the causal prefix, computed independently.
        std::vector<double> e(S, 0.0);
        double denom = 0.0;
        for (size_t j = 0; j <= i; ++j) {
          double dot = 0.0;
          for (size_t c = 0; c < d; ++c)
            dot += static_cast<double>(q[(b * S + i) * D + h * d + c]) *
                   k2[(b * S + j) * D + h * d + c];
          e[j] = std::exp(dot * inv_sqrt_d);
          denom += e[j];
        }
        for (size_t j = 0; j <= i; ++j)
          EXPECT_NEAR(p[((b * H + h) * S + i) * S + j],
                      static_cast<float>(e[j] / denom), 1e-5);
        // Masked entries must be EXACTLY 0.0f — the backward primitives'
        // causal early-exits (AttnDV from i=j, AttnDQ/DK to j<=i) are only
        // mathematically valid on that bit, not on "small".
        for (size_t j = i + 1; j < S; ++j)
          EXPECT_EQ(p[((b * H + h) * S + i) * S + j], 0.0f);
        for (size_t c = 0; c < d; ++c) {
          double acc = 0.0;
          for (size_t j = 0; j <= i; ++j)
            acc += (e[j] / denom) * v[(b * S + j) * D + h * d + c];
          EXPECT_NEAR(o[(b * S + i) * D + h * d + c], static_cast<float>(acc),
                      1e-5);
        }
      }
}

TEST(Attention, BackwardPrimitivesMatchFiniteDifferences) {
  // L = sum(w * O): the primitive chain dP -> dS -> {dQ, dK} plus dV must
  // match central differences of L through the full forward.
  const size_t B = 1, S = 3, H = 2, d = 2, D = H * d, n = B * S * D;
  const std::vector<float> q = RandnVector(n, 90);
  const std::vector<float> k2 = RandnVector(n, 91);
  const std::vector<float> v = RandnVector(n, 92);
  const std::vector<float> w = RandnVector(n, 93);  // dL/dO

  const size_t pn = B * H * S * S;
  std::vector<float> o(n), p(pn);
  k::AttnFwd(q.data(), k2.data(), v.data(), o.data(), p.data(), B, S, H, d);
  std::vector<float> dp(pn), ds(pn), dq(n), dk(n), dv(n);
  k::AttnDP(w.data(), v.data(), dp.data(), B, S, H, d);
  k::AttnDV(p.data(), w.data(), dv.data(), B, S, H, d);
  k::SoftmaxRowsBwd(p.data(), dp.data(), ds.data(), B * H * S, S);
  k::AttnDQ(ds.data(), k2.data(), dq.data(), B, S, H, d);
  k::AttnDK(ds.data(), q.data(), dk.data(), B, S, H, d);

  auto loss = [&](const std::vector<float>& qq, const std::vector<float>& kk,
                  const std::vector<float>& vv) {
    std::vector<float> oo(n), pp(pn);
    k::AttnFwd(qq.data(), kk.data(), vv.data(), oo.data(), pp.data(), B, S, H,
               d);
    double l = 0.0;
    for (size_t i = 0; i < n; ++i) l += static_cast<double>(w[i]) * oo[i];
    return l;
  };
  const double eps = 1e-3;
  auto check = [&](const std::vector<float>& base, const std::vector<float>& g,
                   int which) {
    for (size_t i = 0; i < n; ++i) {
      std::vector<float> bp = base, bm = base;
      bp[i] += static_cast<float>(eps);
      bm[i] -= static_cast<float>(eps);
      const double lp = which == 0   ? loss(bp, k2, v)
                        : which == 1 ? loss(q, bp, v)
                                     : loss(q, k2, bp);
      const double lm = which == 0   ? loss(bm, k2, v)
                        : which == 1 ? loss(q, bm, v)
                                     : loss(q, k2, bm);
      EXPECT_NEAR(g[i], static_cast<float>((lp - lm) / (2 * eps)), 2e-3);
    }
  };
  check(q, dq, 0);
  check(k2, dk, 1);
  check(v, dv, 2);
}

TEST(Loss, SingleClassSoftmaxIsExactlyCertain) {
  // C = 1: every row's softmax is exactly 1 and the loss exactly 0 — the
  // denominator always contains the max element's exp(0).
  const size_t N = 3;
  const std::vector<float> logits = {2.0f, -5.0f, 100.0f};
  const std::vector<int32_t> labels = {0, 0, 0};
  float loss = -1.0f;
  std::vector<float> probs(N, 0.0f);
  k::SoftmaxXEntFwd(logits.data(), labels.data(), &loss, probs.data(), N, 1);
  EXPECT_EQ(loss, 0.0f);
  for (float p : probs) EXPECT_EQ(p, 1.0f);
}

TEST(Loss, AConfidentlyWrongRowReportsItsOwnLoss) {
  // Review 2026-11-25: the family read -log(max(p, 1e-12)) from the f32
  // probability, so every row whose label's probability had underflowed
  // reported 27.63 whatever its logits said — the two rows below, whose
  // losses are 100 and 50, a mean of 27.63. Below the floor the loss is
  // now the log-sum-exp of the row's logits; at and above it, the bits it
  // always was.
  const size_t C = 2;
  const std::vector<float> logits = {0.0f, 100.0f, 0.0f, 50.0f};
  const std::vector<int32_t> labels = {0, 0};
  std::vector<float> probs(2 * C);
  float loss = 0.0f;
  k::SoftmaxXEntFwd(logits.data(), labels.data(), &loss, probs.data(), 2, C);
  EXPECT_NEAR(loss, 75.0, 1e-5);
  // The masked pair, with an ignored row between them.
  const std::vector<float> three = {0.0f, 100.0f, 9.0f, -9.0f, 0.0f, 50.0f};
  const std::vector<int32_t> masked = {0, -1, 0};
  std::vector<float> p3(3 * C);
  k::SoftmaxXEntMaskedFwd(three.data(), masked.data(), &loss, p3.data(), 3, C);
  EXPECT_NEAR(loss, 75.0, 1e-5);
  // The probabilities are untouched by the rule: the cached row is what
  // the backward reads, and it is the row softmax's own: e^-100, a
  // subnormal no f32 log could have told from e^-50.
  EXPECT_GT(probs[0], 0.0f);
  EXPECT_LT(probs[0], 1e-40f);
  EXPECT_EQ(probs[1], 1.0f);
  // Continuous across the floor: a gap of 27 is above it (p = 1.9e-12),
  // 28 below (p = 6.9e-13, which the floor read as 27.63).
  for (float gap : {27.0f, 28.0f, 40.0f}) {
    const std::vector<float> row = {0.0f, gap};
    const std::vector<int32_t> zero = {0};
    std::vector<float> p(C);
    k::SoftmaxXEntFwd(row.data(), zero.data(), &loss, p.data(), 1, C);
    EXPECT_NEAR(loss, static_cast<double>(gap), 1e-4);
  }
  // KL against a teacher certain of the class the student has ruled out:
  // sum p_t (log p_t - log p_s) = 1 * (0 + 100).
  const std::vector<float> student = {100.0f, 0.0f}, teacher = {0.0f, 100.0f};
  std::vector<float> ps(C), pt(C);
  k::KLDistillFwd(student.data(), teacher.data(), &loss, ps.data(), pt.data(),
                  1, C, 1.0f, 1.0f);
  EXPECT_NEAR(loss, 100.0, 1e-4);
  // Several classes of one row below the floor share the row's one
  // log-sum-exp (PickedRow): log p_s = {0, -100, -100, -70}, the teacher a
  // third on each of the last three, so KL = log(1/3) + (100 + 100 + 70)/3.
  const std::vector<float> s4 = {100.0f, 0.0f, 0.0f, 30.0f};
  const std::vector<float> t4 = {0.0f, 100.0f, 100.0f, 100.0f};
  std::vector<float> ps4(4), pt4(4);
  k::KLDistillFwd(s4.data(), t4.data(), &loss, ps4.data(), pt4.data(), 1, 4,
                  1.0f, 1.0f);
  EXPECT_NEAR(loss, 90.0 - std::log(3.0), 1e-4);
  // The row's reduction is taken once, however many classes read it: at an
  // LM head's width a per-class reduction is C^2 exponentials a row.
  const size_t wide = 8192;
  std::vector<float> sw(wide, 0.0f), tw(wide, 0.0f), psw(wide), ptw(wide);
  sw[0] = 60.0f;  // every other student class is e^-60, below the floor
  k::KLDistillFwd(sw.data(), tw.data(), &loss, psw.data(), ptw.data(), 1, wide,
                  1.0f, 1.0f);
  // KL = -log(wide) + 60 * (wide - 1) / wide, the teacher being uniform.
  EXPECT_NEAR(loss,
              60.0 * static_cast<double>(wide - 1) / static_cast<double>(wide) -
                  std::log(static_cast<double>(wide)),
              1e-3);
  // An infinite logit is still a non-finite loss, never a finite floor.
  const std::vector<float> gone = {-std::numeric_limits<float>::infinity(),
                                   0.0f};
  const std::vector<int32_t> zero = {0};
  std::vector<float> p(C);
  k::SoftmaxXEntFwd(gone.data(), zero.data(), &loss, p.data(), 1, C);
  EXPECT_TRUE(std::isinf(loss));
}

TEST(Loss, NanLogitPropagatesToTheLossSlot) {
  // The engine's finite-loss guard depends on this: a NaN anywhere in the
  // logits must surface in the loss, not be scrubbed by the max reduction.
  const size_t N = 2, C = 3;
  std::vector<float> logits(N * C, 0.5f);
  logits[4] = std::numeric_limits<float>::quiet_NaN();
  const std::vector<int32_t> labels = {0, 2};
  float loss = 0.0f;
  std::vector<float> probs(N * C);
  k::SoftmaxXEntFwd(logits.data(), labels.data(), &loss, probs.data(), N, C);
  EXPECT_TRUE(std::isnan(loss));
}

TEST(ClipNorm, ZeroGradientIsExactAndABadCapIsRefused) {
  std::vector<float> g = {0.0f, 0.0f, 0.0f};
  EXPECT_TRUE(k::ClipNorm(g.data(), g.size(), 1.0f));  // ||g|| = 0: no 0/0
  for (float v : g) EXPECT_EQ(v, 0.0f);

  // CR1 #142 F13 / F18: a cap that is not a finite positive float is
  // refused with g untouched — it used to scale by exactly 0 here and by
  // stale scratch on the GPU; the validator refuses such a plan first.
  const std::vector<float> h0 = {3.0f, -4.0f};
  for (const float cap : {0.0f, -1.0f, INFINITY, NAN}) {
    std::vector<float> h = h0;
    EXPECT_FALSE(k::ClipNorm(h.data(), h.size(), cap));
    EXPECT_BITWISE_EQ_F32(h0, h);
  }
}

TEST(SegmentMask, NoRowSeesAnotherDocumentAndUnmaskedRowsKeepTheirBits) {
  // #191: window 0 holds a document ending at position 2 (EOS id 9), so
  // rows 3..5 start a new one; window 1 holds no EOS. Perturbing k and v at
  // positions 0..2 changes nothing rows 3..5 produce, and with every start
  // at 0 the masked forward is the unmasked one, bit for bit.
  const size_t B = 2, S = 6, H = 2, d = 4, D = H * d;
  const std::vector<int32_t> tokens = {1, 2, 9, 3, 4, 5, 6, 7, 8, 1, 2, 3};
  std::vector<int32_t> starts(B * S, -1);
  k::SegmentStarts(tokens.data(), starts.data(), B, S, 9);
  EXPECT_EQ(starts, (std::vector<int32_t>{0, 0, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0}));
  std::mt19937 rng(3);
  std::normal_distribution<float> n01;
  std::vector<float> q(B * S * D), kk(B * S * D), v(B * S * D);
  for (auto* t : {&q, &kk, &v})
    for (float& x : *t) x = n01(rng);
  auto run = [&](const std::vector<float>& kin, const std::vector<float>& vin,
                 const int32_t* st) {
    std::vector<float> o(B * S * D), p(B * H * S * S);
    k::AttnFwd(q.data(), kin.data(), vin.data(), o.data(), p.data(), B, S, H, d,
               st);
    return std::make_pair(o, p);
  };
  const auto [o, p] = run(kk, v, starts.data());
  // Masked keys are exact zeros, and each row still sums to one.
  for (size_t h = 0; h < H; ++h)
    for (size_t i = 3; i < S; ++i) {
      const float* row = p.data() + (h * S + i) * S;  // window 0
      for (size_t j = 0; j < 3; ++j) EXPECT_EQ(row[j], 0.0f);
      double sum = 0.0;
      for (size_t j = 0; j < S; ++j) sum += row[j];
      EXPECT_NEAR(sum, 1.0, 1e-6);
    }
  std::vector<float> k2 = kk, v2 = v;
  for (size_t t = 0; t < 3; ++t)
    for (size_t c = 0; c < D; ++c) {
      k2[t * D + c] += 5.0f;
      v2[t * D + c] -= 3.0f;
    }
  const auto [o2, p2] = run(k2, v2, starts.data());
  for (size_t i = 3; i < S; ++i)
    for (size_t c = 0; c < D; ++c)
      EXPECT_EQ(std::bit_cast<uint32_t>(o[i * D + c]),
                std::bit_cast<uint32_t>(o2[i * D + c]));
  const std::vector<int32_t> zeros(B * S, 0);
  const auto [oz, pz] = run(kk, v, zeros.data());
  const auto [ou, pu] = run(kk, v, nullptr);
  EXPECT_BITWISE_EQ_F32(ou, oz);
  EXPECT_BITWISE_EQ_F32(pu, pz);
}

TEST(SegmentMask, StartsOutsideTheRowAreClampedNotFollowed) {
  // Review 2026-11-16 D1: a start below 0 or past the row is a loop bound
  // the kernel never follows — it clamps into [0, i]. Under ASan (CI's job)
  // an unclamped start of S + 100 or of -5 would write past the P row.
  const size_t B = 1, S = 4, H = 1, d = 2, D = H * d;
  std::vector<float> q(B * S * D, 0.5f), kk(B * S * D, 0.25f), v(B * S * D);
  for (size_t t = 0; t < v.size(); ++t) v[t] = static_cast<float>(t);
  auto run = [&](const std::vector<int32_t>& st) {
    // + a canary
    std::vector<float> o(B * S * D), p(B * H * S * S + 64, -7.0f);
    k::AttnFwd(q.data(), kk.data(), v.data(), o.data(), p.data(), B, S, H, d,
               st.data());
    return std::make_pair(o, p);
  };
  auto canary_intact = [&](const std::vector<float>& p) {
    for (size_t t = B * H * S * S; t < p.size(); ++t)
      if (p[t] != -7.0f) return false;
    return true;
  };
  // Garbage, and what it clamps to: start 0 for the negatives, the row
  // itself (its own key only) for the ones past it.
  const auto [og, pg] = run({-5, 104, -2147483647 - 1, 2147483647});
  const auto [oc, pc] = run({0, 1, 0, 3});
  EXPECT_TRUE(canary_intact(pg));  // nothing written past the P cache
  EXPECT_BITWISE_EQ_F32(oc, og);
  EXPECT_BITWISE_EQ_F32(pc, pg);
  // A row clamped to its own key attends to itself alone.
  EXPECT_EQ(pg[1 * S + 1], 1.0f);
  EXPECT_EQ(pg[3 * S + 3], 1.0f);
}

namespace {

// One attention layer's forward and backward, both families, for the twin
// tests: the cached family through its five kernels, the tiled family
// through its four.
struct AttnResult {
  std::vector<float> o, dq, dk, dv;
};
AttnResult RunCachedAttention(const std::vector<float>& q,
                              const std::vector<float>& kk,
                              const std::vector<float>& v,
                              const std::vector<float>& dout, size_t B,
                              size_t S, size_t H, size_t d,
                              const int32_t* starts) {
  const size_t D = H * d;
  AttnResult r{std::vector<float>(B * S * D), std::vector<float>(B * S * D),
               std::vector<float>(B * S * D), std::vector<float>(B * S * D)};
  std::vector<float> p(B * H * S * S), dp(B * H * S * S), ds(B * H * S * S);
  k::AttnFwd(q.data(), kk.data(), v.data(), r.o.data(), p.data(), B, S, H, d,
             starts);
  k::AttnDV(p.data(), dout.data(), r.dv.data(), B, S, H, d);
  k::AttnDP(dout.data(), v.data(), dp.data(), B, S, H, d);
  k::SoftmaxRowsBwd(p.data(), dp.data(), ds.data(), B * H * S, S);
  k::AttnDQ(ds.data(), kk.data(), r.dq.data(), B, S, H, d);
  k::AttnDK(ds.data(), q.data(), r.dk.data(), B, S, H, d);
  return r;
}
AttnResult RunTiledAttention(const std::vector<float>& q,
                             const std::vector<float>& kk,
                             const std::vector<float>& v,
                             const std::vector<float>& dout, size_t B, size_t S,
                             size_t H, size_t d, const int32_t* starts,
                             std::vector<float>* stats_out = nullptr) {
  const size_t D = H * d;
  AttnResult r{std::vector<float>(B * S * D), std::vector<float>(B * S * D),
               std::vector<float>(B * S * D), std::vector<float>(B * S * D)};
  std::vector<float> stats(B * H * S * seeml::update::kAttnStatsWidth);
  k::AttnFwdTiled(q.data(), kk.data(), v.data(), r.o.data(), stats.data(), B, S,
                  H, d, starts);
  k::AttnDQTiled(q.data(), kk.data(), v.data(), dout.data(), stats.data(),
                 r.dq.data(), B, S, H, d);
  k::AttnDKTiled(q.data(), kk.data(), v.data(), dout.data(), stats.data(),
                 r.dk.data(), B, S, H, d);
  k::AttnDVTiled(q.data(), kk.data(), dout.data(), stats.data(), r.dv.data(), B,
                 S, H, d);
  if (stats_out) *stats_out = stats;
  return r;
}

}  // namespace

TEST(SegmentMask, TheTiledFamilyComputesTheCachedFamilysMaskedBits) {
  // #191 step 2 (plan v26): the tiled forward takes the starts and leaves
  // each row's start in its stats row; dQ, dK and dV read it back. Skipping
  // a masked term is adding the cached family's exact zero, so all four
  // results carry the cached family's bits — at one thread, three and
  // eight. S = 37 is ragged against every block size a backend uses; the
  // windows hold a document ending at a block edge (EOS at 31, so rows
  // from 32 start there), consecutive EOS (a one-token document, whose row
  // attends to itself alone), an EOS at the last position, and none.
  const size_t B = 4, S = 37, H = 2, d = 6, D = H * d;
  const int32_t eos = 9;
  std::vector<int32_t> tokens(B * S, 1);
  tokens[0 * S + 31] = eos;
  tokens[1 * S + 4] = eos;
  tokens[1 * S + 5] = eos;
  tokens[1 * S + 20] = eos;
  tokens[2 * S + (S - 1)] = eos;
  std::vector<int32_t> starts(B * S, -1);
  k::SegmentStarts(tokens.data(), starts.data(), B, S, eos);
  EXPECT_EQ(starts[0 * S + 32], 32);
  EXPECT_EQ(starts[1 * S + 5], 5);  // start == i: the row sees itself only
  EXPECT_EQ(starts[1 * S + 6], 6);
  EXPECT_EQ(starts[2 * S + (S - 1)], 0);
  const std::vector<float> q = RandnVector(B * S * D, 11),
                           kk = RandnVector(B * S * D, 12),
                           v = RandnVector(B * S * D, 13),
                           dout = RandnVector(B * S * D, 14);
  for (const int32_t* st : {static_cast<const int32_t*>(starts.data()),
                            static_cast<const int32_t*>(nullptr)}) {
    const AttnResult want = RunCachedAttention(q, kk, v, dout, B, S, H, d, st);
    for (unsigned threads : {1u, 3u, 8u}) {
      ScopedThreads scoped(threads);
      std::vector<float> stats;
      const AttnResult got =
          RunTiledAttention(q, kk, v, dout, B, S, H, d, st, &stats);
      EXPECT_BITWISE_EQ_F32(want.o, got.o);
      EXPECT_BITWISE_EQ_F32(want.dq, got.dq);
      EXPECT_BITWISE_EQ_F32(want.dk, got.dk);
      EXPECT_BITWISE_EQ_F32(want.dv, got.dv);
      // The stats row's fourth float is the row's start (0 with no mask).
      for (size_t b = 0; b < B; ++b)
        for (size_t h = 0; h < H; ++h)
          for (size_t i = 0; i < S; ++i)
            EXPECT_EQ(stats[((b * H + h) * S + i) * 4 + 3],
                      st ? static_cast<float>(st[b * S + i]) : 0.0f);
    }
  }
  // And the mask masks: perturbing window 0's first document (positions
  // 0..31) changes nothing its second document's rows produce or receive.
  std::vector<float> k2 = kk, v2 = v, q2 = q;
  for (size_t t = 0; t < 32; ++t)
    for (size_t c = 0; c < D; ++c) {
      k2[t * D + c] += 5.0f;
      v2[t * D + c] -= 3.0f;
      q2[t * D + c] *= 2.0f;
    }
  const AttnResult a =
      RunTiledAttention(q, kk, v, dout, B, S, H, d, starts.data());
  const AttnResult b2 =
      RunTiledAttention(q2, k2, v2, dout, B, S, H, d, starts.data());
  for (size_t i = 32; i < S; ++i)
    for (size_t c = 0; c < D; ++c) {
      EXPECT_EQ(std::bit_cast<uint32_t>(a.o[i * D + c]),
                std::bit_cast<uint32_t>(b2.o[i * D + c]));
      EXPECT_EQ(std::bit_cast<uint32_t>(a.dq[i * D + c]),
                std::bit_cast<uint32_t>(b2.dq[i * D + c]));
      EXPECT_EQ(std::bit_cast<uint32_t>(a.dk[i * D + c]),
                std::bit_cast<uint32_t>(b2.dk[i * D + c]));
      EXPECT_EQ(std::bit_cast<uint32_t>(a.dv[i * D + c]),
                std::bit_cast<uint32_t>(b2.dv[i * D + c]));
    }
}

TEST(SegmentMask, AStatsRowsStartIsClampedNotFollowed) {
  // The tiled backward reads each row's start from the arena (the stats
  // row's fourth float). Whatever float sits there, the kernels clamp it
  // into [0, i] before it bounds a loop: garbage computes what its clamped
  // value computes, and nothing outside the operands is touched (ASan, in
  // CI, would say). NaN and the negatives are 0; the huge ones are the row.
  const size_t B = 1, S = 5, H = 1, d = 2, D = H * d;
  const std::vector<float> q = RandnVector(B * S * D, 21),
                           kk = RandnVector(B * S * D, 22),
                           v = RandnVector(B * S * D, 23),
                           dout = RandnVector(B * S * D, 24);
  auto backward = [&](const std::vector<float>& pad) {
    std::vector<float> o(B * S * D), stats(B * H * S * 4);
    k::AttnFwdTiled(q.data(), kk.data(), v.data(), o.data(), stats.data(), B, S,
                    H, d);
    for (size_t i = 0; i < S; ++i) stats[i * 4 + 3] = pad[i];
    AttnResult r{o, std::vector<float>(B * S * D),
                 std::vector<float>(B * S * D), std::vector<float>(B * S * D)};
    k::AttnDQTiled(q.data(), kk.data(), v.data(), dout.data(), stats.data(),
                   r.dq.data(), B, S, H, d);
    k::AttnDKTiled(q.data(), kk.data(), v.data(), dout.data(), stats.data(),
                   r.dk.data(), B, S, H, d);
    k::AttnDVTiled(q.data(), kk.data(), dout.data(), stats.data(), r.dv.data(),
                   B, S, H, d);
    return r;
  };
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const AttnResult garbage = backward({-5.0f, nan, 1e30f, inf, 2.75f});
  const AttnResult clamped = backward({0.0f, 0.0f, 2.0f, 3.0f, 2.0f});
  EXPECT_BITWISE_EQ_F32(clamped.dq, garbage.dq);
  EXPECT_BITWISE_EQ_F32(clamped.dk, garbage.dk);
  EXPECT_BITWISE_EQ_F32(clamped.dv, garbage.dv);
  EXPECT_EQ(seeml::update::AttnStatsStart(nan, 7), 0u);
  EXPECT_EQ(seeml::update::AttnStatsStart(-0.0f, 7), 0u);
  EXPECT_EQ(seeml::update::AttnStatsStart(7.0f, 7), 7u);
  EXPECT_EQ(seeml::update::AttnStatsStart(6.99f, 7), 6u);
  EXPECT_EQ(seeml::update::AttnStatsStart(inf, 0), 0u);
}

TEST(ClipGlobal, EveryTensorSharesTheOneFactorAndTheJointNormLandsOnTheCap) {
  // #190: ||a||^2 = 169, ||b||^2 = 25 — one norm, sqrt(194), over both; a
  // cap of 1 scales both by the same 1 / sqrt(194), so the update keeps its
  // direction. A per-tensor clip would scale a by 1/13 and b by 1/5.
  std::vector<float> a = {3.0f, -4.0f, 12.0f}, b = {0.0f, 5.0f};
  float acc = 0.0f;
  k::SqNormAccum(a.data(), a.size(), &acc);
  k::SqNormAccum(b.data(), b.size(), &acc);
  EXPECT_EQ(acc, 194.0f);
  EXPECT_TRUE(k::ClipGlobal(a.data(), a.size(), &acc, 1.0f));
  EXPECT_TRUE(k::ClipGlobal(b.data(), b.size(), &acc, 1.0f));
  const float s = static_cast<float>(1.0 / std::sqrt(194.0));
  EXPECT_EQ(a[0], 3.0f * s);
  EXPECT_EQ(b[1], 5.0f * s);
  double joint = 0.0;
  for (float v : a) joint += double(v) * v;
  for (float v : b) joint += double(v) * v;
  EXPECT_NEAR(std::sqrt(joint), 1.0, 1e-6);
  // Inside the ball: untouched, bit for bit.
  std::vector<float> c = {0.1f, 0.2f};
  float small = 0.0f;
  k::SqNormAccum(c.data(), c.size(), &small);
  const std::vector<float> c0 = c;
  EXPECT_TRUE(k::ClipGlobal(c.data(), c.size(), &small, 1.0f));
  EXPECT_BITWISE_EQ_F32(c0, c);
  // A non-finite sum and a bad cap are refused with g untouched.
  std::vector<float> d = {1.0f, INFINITY};
  float bad = 0.0f;
  k::SqNormAccum(d.data(), d.size(), &bad);
  std::vector<float> e = {3.0f, 4.0f};
  const std::vector<float> e0 = e;
  EXPECT_FALSE(k::ClipGlobal(e.data(), e.size(), &bad, 1.0f));
  EXPECT_BITWISE_EQ_F32(e0, e);
  for (const float cap : {0.0f, -1.0f, INFINITY, NAN}) {
    EXPECT_FALSE(k::ClipGlobal(e.data(), e.size(), &acc, cap));
    EXPECT_BITWISE_EQ_F32(e0, e);
  }
}

TEST(ClipNorm, AVectorAboveTheCapLandsOnIt) {
  // G13 (#97): ||g|| = 13 over a cap of 2 — the clipped vector's norm is
  // the cap, to the rounding of one f32 scale factor per element.
  std::vector<float> g = {3.0f, -4.0f, 12.0f};
  EXPECT_TRUE(k::ClipNorm(g.data(), g.size(), 2.0f));
  double norm = 0.0;
  for (float v : g) norm += static_cast<double>(v) * v;
  EXPECT_NEAR(std::sqrt(norm), 2.0, 2.0 * 4e-7);
  EXPECT_NEAR(g[0], 3.0f * 2.0f / 13.0f, 1e-6);
  // A vector under the cap is returned unchanged, bit for bit.
  std::vector<float> h = {0.1f, -0.2f};
  const std::vector<float> h0 = h;
  EXPECT_TRUE(k::ClipNorm(h.data(), h.size(), 2.0f));
  EXPECT_BITWISE_EQ_F32(h0, h);
}

TEST(ClipNorm, ANonFiniteGradientIsRefusedUntouched) {
  // CR1 #142 F09: an inf or NaN element makes the norm non-finite, and the
  // standalone kernel refuses as the fused steps do — false, g bit for bit
  // as it was — so the backends' verdict is one string and the engine
  // stops before the step. (G13 #97 had it leave the poison in place for
  // the finite-loss guard; refusing at the clip is earlier, and leaves no
  // NaN-scaled gradient behind.)
  for (const float bad : {INFINITY, -INFINITY, NAN}) {
    const std::vector<float> g0 = {1.0f, bad, 2.0f};
    std::vector<float> g = g0;
    EXPECT_FALSE(k::ClipNorm(g.data(), g.size(), 1.0f));
    EXPECT_BITWISE_EQ_F32(g0, g);
  }
}

TEST(LayerNorm, ZeroVarianceRowNormalizesToBeta) {
  const size_t rows = 1, cols = 4;
  const std::vector<float> x(cols, 7.25f);  // constant row: variance 0
  const std::vector<float> gamma(cols, 2.0f);
  const std::vector<float> beta = {0.5f, -1.0f, 3.0f, 0.0f};
  std::vector<float> y(cols), mean(rows), rstd(rows);
  k::LayerNormFwd(x.data(), gamma.data(), beta.data(), y.data(), mean.data(),
                  rstd.data(), rows, cols);
  // (x - mu) is exactly 0 per element, so y == beta bit-for-bit.
  for (size_t c = 0; c < cols; ++c) EXPECT_EQ(y[c], beta[c]);
}

TEST(Activation, GeluAndSiluBackwardsMatchFiniteDifferences) {
  // The smooth activations' backward kernels were pinned only through the
  // compiled-plan system check; a direct central-difference unit test
  // covers the input space (both signs, near zero, the |x| ~ 1-5 shoulder)
  // without a compiler in the loop.
  const size_t n = 9;
  const std::vector<float> x = {-5.0f, -2.0f, -0.5f, -1e-3f, 0.0f,
                                1e-3f, 0.5f,  2.0f,  5.0f};
  const std::vector<float> dy(n, 1.0f);
  const double eps = 1e-3;
  std::vector<float> dx(n), fwd_p(n), fwd_m(n), xp(n), xm(n);

  k::GeluBwd(dy.data(), x.data(), dx.data(), n);
  for (size_t i = 0; i < n; ++i) {
    xp = x;
    xm = x;
    xp[i] += static_cast<float>(eps);
    xm[i] -= static_cast<float>(eps);
    k::GeluFwd(xp.data(), fwd_p.data(), n);
    k::GeluFwd(xm.data(), fwd_m.data(), n);
    EXPECT_NEAR(dx[i], static_cast<float>((fwd_p[i] - fwd_m[i]) / (2 * eps)),
                2e-3);
  }

  k::SiluBwd(dy.data(), x.data(), dx.data(), n);
  for (size_t i = 0; i < n; ++i) {
    xp = x;
    xm = x;
    xp[i] += static_cast<float>(eps);
    xm[i] -= static_cast<float>(eps);
    k::SiluFwd(xp.data(), fwd_p.data(), n);
    k::SiluFwd(xm.data(), fwd_m.data(), n);
    EXPECT_NEAR(dx[i], static_cast<float>((fwd_p[i] - fwd_m[i]) / (2 * eps)),
                2e-3);
  }
}

TEST(Gelu, BackwardStaysFiniteAtExtremeInputs) {
  // In the saturated-tanh regime the sech^2 factor is a true zero while u'
  // overflows; the dead term must be dropped, not evaluated as 0 * Inf.
  const std::vector<float> x = {1e30f, -1e30f};
  const std::vector<float> dy = {2.0f, 2.0f};
  std::vector<float> dx(2);
  k::GeluBwd(dy.data(), x.data(), dx.data(), 2);
  EXPECT_EQ(dx[0], 2.0f);  // derivative saturates to 1
  EXPECT_EQ(dx[1], 0.0f);  // derivative saturates to 0
}

TEST(Embed, GathersTableRowsByTokenId) {
  // table [4, 3]; tokens pick rows out of order and with a repeat.
  const std::vector<float> table = {0,  1,  2,  10, 11, 12,
                                    20, 21, 22, 30, 31, 32};
  const std::vector<int32_t> tokens = {2, 0, 3, 0};
  std::vector<float> out(tokens.size() * 3, -1.0f);
  k::EmbedFwd(tokens.data(), table.data(), out.data(), tokens.size(), 3);
  const std::vector<float> want = {20, 21, 22, 0, 1, 2, 30, 31, 32, 0, 1, 2};
  for (size_t i = 0; i < want.size(); ++i) EXPECT_EQ(out[i], want[i]);
}

TEST(Attention, SingleTokenSequenceIsIdentityOverV) {
  // S = 1: the causal prefix is one element, P is exactly 1, and O copies V.
  const size_t B = 2, S = 1, H = 2, d = 3, n = B * S * H * d;
  const std::vector<float> q = RandnVector(n, 130);
  const std::vector<float> k2 = RandnVector(n, 131);
  const std::vector<float> v = RandnVector(n, 132);
  std::vector<float> o(n), p(B * H * S * S);
  k::AttnFwd(q.data(), k2.data(), v.data(), o.data(), p.data(), B, S, H, d);
  for (float pv : p) EXPECT_EQ(pv, 1.0f);
  for (size_t i = 0; i < n; ++i) EXPECT_EQ(o[i], v[i]);
}

TEST(Rope, GoldenValuesPinTheConvention) {
  // The adjoint-identity and finite-difference tests are blind to a
  // convention bug implemented consistently in both kernels (flipped
  // rotation sign, off-by-one frequency, position offset). Pin the exact
  // definition — theta(s, pair p) = s * base^(-2p/d), rotation
  // [[cos,-sin],[sin,cos]] — with independently computed values.
  const size_t B = 1, S = 2, H = 1, d = 4;
  const std::vector<float> x = RandnVector(B * S * H * d, 72);
  std::vector<float> y(x.size());
  const float base = 10000.0f;
  k::RopeFwd(x.data(), y.data(), B, S, H, d, base);
  // Position s = 1, pair 0: theta = 1.
  const size_t r1 = H * d;  // row offset of position 1
  EXPECT_NEAR(
      y[r1 + 0],
      static_cast<float>(x[r1 + 0] * std::cos(1.0) - x[r1 + 1] * std::sin(1.0)),
      1e-5);
  EXPECT_NEAR(
      y[r1 + 1],
      static_cast<float>(x[r1 + 0] * std::sin(1.0) + x[r1 + 1] * std::cos(1.0)),
      1e-5);
  // Position s = 1, pair 1: theta = base^(-2/d) = 10000^(-1/2) = 0.01.
  const double t1 = 0.01;
  EXPECT_NEAR(
      y[r1 + 2],
      static_cast<float>(x[r1 + 2] * std::cos(t1) - x[r1 + 3] * std::sin(t1)),
      1e-5);
  EXPECT_NEAR(
      y[r1 + 3],
      static_cast<float>(x[r1 + 2] * std::sin(t1) + x[r1 + 3] * std::cos(t1)),
      1e-5);
}

TEST(Attention, TheTiledFamilyIsTheCachedFamilyBitForBit) {
  // E11 (#94): the tiled kernels keep a stats row instead of P and
  // recompute every probability, with the cached kernels' expressions in
  // the cached kernels' orders — so O, dQ, dK and dV are the cached
  // family's floats exactly, at any width, and no S x S buffer exists.
  struct Shape {
    size_t B, S, H, d;
  };
  for (const Shape sh : {Shape{1, 1, 1, 4}, Shape{2, 7, 3, 5},
                         Shape{2, 64, 2, 8}, Shape{1, 130, 4, 16}}) {
    const size_t n = sh.B * sh.S * sh.H * sh.d;
    const size_t pn = sh.B * sh.H * sh.S * sh.S;
    const size_t rows = sh.B * sh.H * sh.S;
    const auto q = RandnVector(n, 201 + sh.S);
    const auto k2 = RandnVector(n, 202 + sh.S);
    const auto v = RandnVector(n, 203 + sh.S);
    const auto w = RandnVector(n, 204 + sh.S);  // dL/dO
    std::vector<float> o(n), p(pn), dp(pn), ds(pn), dq(n), dk(n), dv(n);
    k::AttnFwd(q.data(), k2.data(), v.data(), o.data(), p.data(), sh.B, sh.S,
               sh.H, sh.d);
    k::AttnDP(w.data(), v.data(), dp.data(), sh.B, sh.S, sh.H, sh.d);
    k::AttnDV(p.data(), w.data(), dv.data(), sh.B, sh.S, sh.H, sh.d);
    k::SoftmaxRowsBwd(p.data(), dp.data(), ds.data(), rows, sh.S);
    k::AttnDQ(ds.data(), k2.data(), dq.data(), sh.B, sh.S, sh.H, sh.d);
    k::AttnDK(ds.data(), q.data(), dk.data(), sh.B, sh.S, sh.H, sh.d);
    for (const size_t threads : {size_t{1}, size_t{8}}) {
      ScopedThreads scoped(threads);
      std::vector<float> to(n, 9.0f), tq(n, 9.0f), tk(n, 9.0f), tv(n, 9.0f);
      std::vector<float> stats(rows * seeml::update::kAttnStatsWidth, 9.0f);
      k::AttnFwdTiled(q.data(), k2.data(), v.data(), to.data(), stats.data(),
                      sh.B, sh.S, sh.H, sh.d);
      k::AttnDQTiled(q.data(), k2.data(), v.data(), w.data(), stats.data(),
                     tq.data(), sh.B, sh.S, sh.H, sh.d);
      k::AttnDKTiled(q.data(), k2.data(), v.data(), w.data(), stats.data(),
                     tk.data(), sh.B, sh.S, sh.H, sh.d);
      k::AttnDVTiled(q.data(), k2.data(), w.data(), stats.data(), tv.data(),
                     sh.B, sh.S, sh.H, sh.d);
      EXPECT_BITWISE_EQ_F32(o, to);
      EXPECT_BITWISE_EQ_F32(dq, tq);
      EXPECT_BITWISE_EQ_F32(dk, tk);
      EXPECT_BITWISE_EQ_F32(dv, tv);
    }
  }
}

TEST(Attention, KernelsAreThreadCountInvariant) {
  // Shapes sized so every kernel decomposes into MANY chunks (units >>
  // grain) — with tiny shapes both widths run one chunk and the comparison
  // is vacuous. B*H*S = 256 units at grain ~5 gives ~52 chunks for the
  // attention family; the whole forward+backward chain and both RoPE
  // directions run under each width.
  const size_t B = 2, S = 64, H = 2, d = 8, n = B * S * H * d;
  const size_t pn = B * H * S * S;
  const std::vector<float> q = RandnVector(n, 95);
  const std::vector<float> k2 = RandnVector(n, 96);
  const std::vector<float> v = RandnVector(n, 97);
  const std::vector<float> w = RandnVector(n, 98);  // dL/dO
  auto attn_chain = [&](float* out) {
    // Layout: o[n], p[pn], dp[pn], ds[pn], dq[n], dk[n], dv[n].
    float* o = out;
    float* p = o + n;
    float* dp = p + pn;
    float* ds = dp + pn;
    float* dq = ds + pn;
    float* dk = dq + n;
    float* dv = dk + n;
    k::AttnFwd(q.data(), k2.data(), v.data(), o, p, B, S, H, d);
    k::AttnDP(w.data(), v.data(), dp, B, S, H, d);
    k::AttnDV(p, w.data(), dv, B, S, H, d);
    k::SoftmaxRowsBwd(p, dp, ds, B * H * S, S);
    k::AttnDQ(ds, k2.data(), dq, B, S, H, d);
    k::AttnDK(ds, q.data(), dk, B, S, H, d);
  };
  auto rope = [&](float* out) {
    k::RopeFwd(q.data(), out, B, S, H, d, 10000.0f);
    k::RopeBwd(w.data(), out + n, B, S, H, d, 10000.0f);
  };
  auto rms = [&](float* out) {
    std::vector<float> gamma(H * d, 1.0f);
    float* y = out;
    float* rstd = y + n;
    float* dx = rstd + B * S;
    k::RmsNormFwd(q.data(), gamma.data(), y, rstd, B * S, H * d);
    k::RmsNormBwd(w.data(), q.data(), gamma.data(), rstd, dx, B * S, H * d);
  };
  const size_t chain = 4 * n + 3 * pn;
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, chain, attn_chain),
                        RunAtWidth(8, chain, attn_chain));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 2 * n, rope), RunAtWidth(8, 2 * n, rope));
  EXPECT_BITWISE_EQ_F32(RunAtWidth(1, 2 * n + B * S, rms),
                        RunAtWidth(8, 2 * n + B * S, rms));
}

// --- The bitwise-safe kernel batch (E3, #82) ----------------------------------
// Each item must change memory traffic and nothing else: exact equality
// against the form it replaces, at one thread and at eight.

TEST(KernelBatch, RopeThroughTheTableIsBitIdenticalToRecomputing) {
  const size_t B = 3, S = 37, H = 5, d = 12, n = B * S * H * d;
  const auto x = RandnVector(n, 91);
  for (const float base : {10000.0f, 500000.0f}) {
    for (const size_t threads : {size_t{1}, size_t{8}}) {
      ScopedThreads scoped(threads);
      std::vector<float> table(S * d), plain(n), tabled(n);
      k::RopeTable(table.data(), S, d, base);
      k::RopeFwd(x.data(), plain.data(), B, S, H, d, base);
      k::RopeFwd(x.data(), tabled.data(), B, S, H, d, base, table.data());
      EXPECT_BITWISE_EQ_F32(plain, tabled);
      k::RopeBwd(x.data(), plain.data(), B, S, H, d, base);
      k::RopeBwd(x.data(), tabled.data(), B, S, H, d, base, table.data());
      EXPECT_BITWISE_EQ_F32(plain, tabled);
      // Position 0 is the identity rotation: cos 1, sin 0, for every pair.
      for (size_t c = 0; c < d / 2; ++c) {
        EXPECT_EQ(table[2 * c], 1.0f);
        EXPECT_EQ(table[2 * c + 1], 0.0f);
      }
    }
  }
}

TEST(KernelBatch, ReduceRowsTilesChangeNoBits) {
  // Columns straddle the 256-wide accumulation tile and the chunk grid;
  // the reference is the serial loop the kernel has always been equal to.
  for (const size_t cols : {size_t{1}, size_t{255}, size_t{256}, size_t{257},
                            size_t{1000}, size_t{4099}}) {
    const size_t rows = 129;
    const auto dy = RandnVector(rows * cols, 17 + cols);
    std::vector<float> want(cols, 0.0f);
    for (size_t r = 0; r < rows; ++r)
      for (size_t c = 0; c < cols; ++c) want[c] += dy[r * cols + c];
    for (const size_t threads : {size_t{1}, size_t{8}}) {
      ScopedThreads scoped(threads);
      std::vector<float> got(cols, -7.0f);  // must be overwritten, not added to
      k::ReduceRows(dy.data(), got.data(), rows, cols);
      EXPECT_BITWISE_EQ_F32(want, got);
    }
  }
}

TEST(KernelBatch, FusedClipStepsEqualClipThenStep) {
  const size_t n = 70001;  // several chunks of the norm reduction
  for (const float scale : {4.0f, 1e-3f}) {  // clipped, and inside the ball
    const auto g0 = RandnVector(n, 5, scale);
    const auto p0 = RandnVector(n, 6);
    for (const size_t threads : {size_t{1}, size_t{8}}) {
      ScopedThreads scoped(threads);
      const float clip = 1.0f;
      // AdamW, three consecutive steps so the moments carry.
      std::vector<float> pa = p0, ma(n, 0.0f), va(n, 0.0f);
      std::vector<float> pb = p0, mb(n, 0.0f), vb(n, 0.0f);
      for (uint64_t step = 1; step <= 3; ++step) {
        std::vector<float> g = g0;
        EXPECT_TRUE(k::ClipNorm(g.data(), n, clip));
        EXPECT_TRUE(k::AdamWStep(pa.data(), g.data(), ma.data(), va.data(), n,
                                 1e-2f, 0.9f, 0.999f, 1e-8f, 0.01f, step));
        std::vector<float> raw = g0;
        EXPECT_TRUE(k::AdamWStep(pb.data(), raw.data(), mb.data(), vb.data(), n,
                                 1e-2f, 0.9f, 0.999f, 1e-8f, 0.01f, step,
                                 clip));
        EXPECT_BITWISE_EQ_F32(raw, g0);  // the fused step never writes g
      }
      EXPECT_BITWISE_EQ_F32(pa, pb);
      EXPECT_BITWISE_EQ_F32(ma, mb);
      EXPECT_BITWISE_EQ_F32(va, vb);
      // SGD: g * s feeds an add directly — the contraction hazard.
      std::vector<float> sa = p0, sb = p0, g = g0;
      EXPECT_TRUE(k::ClipNorm(g.data(), n, clip));
      EXPECT_TRUE(k::SgdStep(sa.data(), g.data(), n, 0.1f, 0.2f));
      EXPECT_TRUE(k::SgdStep(sb.data(), g0.data(), n, 0.1f, 0.2f, clip));
      EXPECT_BITWISE_EQ_F32(sa, sb);
    }
  }
}

TEST(KernelBatch, FusedClipRefusesANonFiniteNormAndTouchesNothing) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  // 3e38 squares to 9e76, finite in the f64 reduction: a huge gradient is
  // clipped, not refused.
  for (const float poison : {inf, -inf, nan, 3e38f}) {
    std::vector<float> g = {0.5f, poison, -0.25f};
    const std::vector<float> p0 = {1.0f, 2.0f, 3.0f};
    std::vector<float> p = p0, m(3, 0.125f), v(3, 0.5f);
    const bool finite = std::isfinite(poison);
    EXPECT_EQ(k::AdamWStep(p.data(), g.data(), m.data(), v.data(), 3, 1e-2f,
                           0.9f, 0.999f, 1e-8f, 0.0f, 1, /*clip_norm=*/1.0f),
              finite);
    if (!finite) {
      EXPECT_BITWISE_EQ_F32(p, p0);
      EXPECT_BITWISE_EQ_F32(m, std::vector<float>(3, 0.125f));
      EXPECT_BITWISE_EQ_F32(v, std::vector<float>(3, 0.5f));
    }
    std::vector<float> q = p0;
    EXPECT_EQ(k::SgdStep(q.data(), g.data(), 3, 0.1f, 0.0f, 1.0f), finite);
    if (!finite) EXPECT_BITWISE_EQ_F32(q, p0);
  }
}

// --- The GEMM redesign (E1, #80): traversal, never bits -----------------------
// The register-blocked, packed, 2D-partitioned cores must compute exactly
// what the kernels' reduction contract says, written here the naive way:
//   NN family   c += a0*b0 + a1*b1 + a2*b2 + a3*b3 over k-quads aligned to
//               k = 0, then one term at a time for the K % 4 tail;
//   NT family   eight lanes by k mod 8, combined in lane order, times alpha.
// Exact equality, on shapes chosen to cross every internal boundary: the
// four-row block (M % 4), the 64-row band, column bands (few rows, wide
// N), the N tile and the panel clamp (oversized tiles), the two-row dX
// pairing threshold (K = 64) and its odd row and leftover columns.

std::vector<float> ReferenceNN(const std::vector<float>& A,
                               const std::vector<float>& B, size_t M, size_t N,
                               size_t K, float alpha, bool a_t,
                               std::vector<float> C) {
  auto a_at = [&](size_t k, size_t m) {
    return a_t ? A[k * M + m] : A[m * K + k];
  };
  for (size_t m = 0; m < M; ++m)
    for (size_t n = 0; n < N; ++n) {
      float c = C[m * N + n];
      size_t k = 0;
      for (; k + 4 <= K; k += 4) {
        const float a0 = alpha * a_at(k, m), a1 = alpha * a_at(k + 1, m);
        const float a2 = alpha * a_at(k + 2, m), a3 = alpha * a_at(k + 3, m);
        c += a0 * B[k * N + n] + a1 * B[(k + 1) * N + n] +
             a2 * B[(k + 2) * N + n] + a3 * B[(k + 3) * N + n];
      }
      for (; k < K; ++k) {
        const float a = alpha * a_at(k, m);
        c += a * B[k * N + n];
      }
      C[m * N + n] = c;
    }
  return C;
}

std::vector<float> ReferenceNT(const std::vector<float>& A,
                               const std::vector<float>& B, size_t M, size_t N,
                               size_t K, float alpha) {
  std::vector<float> C(M * N);
  for (size_t m = 0; m < M; ++m)
    for (size_t n = 0; n < N; ++n) {
      float lane[8] = {};
      for (size_t k = 0; k < K; ++k) lane[k % 8] += A[m * K + k] * B[n * K + k];
      float sum = lane[0];
      for (size_t l = 1; l < 8; ++l) sum += lane[l];
      C[m * N + n] = alpha * sum;
    }
  return C;
}

struct GemmShape {
  size_t M, N, K;
};
constexpr GemmShape kGemmShapes[] = {
    {1, 1, 1},      {3, 5, 7},      {4, 4, 4},       {5, 9, 3},
    {67, 129, 66},  {130, 257, 63}, {131, 517, 203},  // ragged everywhere
    {8, 1100, 300},                                   // column bands
    {2, 700, 900},  {257, 33, 64},  {66, 131, 65},    // NT pairing edges
};

TEST(GemmRedesign, SixVariantsAgainstADoubleReferenceAtATileCrossingShape) {
  // G13 (#97): the bitwise tests compare each kernel with the reduction
  // expression it is specified to compute; this compares every variant's
  // VALUES with a double-precision product, at M = 37, N = 517, K = 131 —
  // ragged in K % 4 and N % 4, crossing the K and N tiles and the NT
  // pairing — at 1 and 8 threads. The Algorithm Review ran this by hand
  // (6.2e-6 max relative error); now it is a test.
  const size_t M = 37, N = 517, K = 131;
  const auto A = RandnVector(M * K, 3701);
  const auto B = RandnVector(K * N, 3702);   // [K, N] for NN / TN / Acc
  const auto Bt = RandnVector(N * K, 3703);  // [N, K] for NT
  const auto At = RandnVector(K * M, 3704);  // [K, M] for TN
  const auto C0 = RandnVector(M * N, 3705);
  std::vector<int8_t> q(K * N), qt(N * K);
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = static_cast<int8_t>((i * 131 + 17) % 255 - 127);
    qt[i] = static_cast<int8_t>((i * 89 + 5) % 255 - 127);
  }
  const float qs = 0.0137f, alpha = 0.375f;
  auto check = [&](const char* what, const std::vector<float>& got,
                   auto&& ref) {
    double worst = 0.0;
    for (size_t m = 0; m < M; ++m)
      for (size_t n = 0; n < N; ++n) {
        double sum = 0.0, mag = 0.0;
        for (size_t kk = 0; kk < K; ++kk) {
          const double t = ref(m, n, kk);
          sum += t;
          mag += std::fabs(t);
        }
        sum = ref.finish(m, n, sum);
        const double err = std::fabs(got[m * N + n] - sum) / (1.0 + mag);
        worst = std::max(worst, err);
      }
    EXPECT_TRUE(worst < 2e-6);
    if (!(worst < 2e-6))
      ADD_FAILURE(std::string(what) + ": worst scaled error " +
                  std::to_string(worst));
  };
  struct Plain {
    std::function<double(size_t, size_t, size_t)> term;
    double operator()(size_t m, size_t n, size_t k) const {
      return term(m, n, k);
    }
    double finish(size_t, size_t, double s) const { return s; }
  };
  struct Acc {
    const std::vector<float>* c0;
    std::function<double(size_t, size_t, size_t)> term;
    size_t N;
    double operator()(size_t m, size_t n, size_t k) const {
      return term(m, n, k);
    }
    double finish(size_t m, size_t n, double s) const {
      return (*c0)[m * N + n] + s;
    }
  };
  for (const size_t threads : {size_t{1}, size_t{8}}) {
    ScopedThreads scoped(threads);
    std::vector<float> c(M * N);
    k::GemmNN(A.data(), B.data(), c.data(), M, N, K);
    check("nn", c, Plain{[&](size_t m, size_t n, size_t kk) {
      return static_cast<double>(A[m * K + kk]) * B[kk * N + n];
    }});
    k::GemmNT(A.data(), Bt.data(), c.data(), M, N, K);
    check("nt", c, Plain{[&](size_t m, size_t n, size_t kk) {
      return static_cast<double>(A[m * K + kk]) * Bt[n * K + kk];
    }});
    k::GemmTN(At.data(), B.data(), c.data(), M, N, K);
    check("tn", c, Plain{[&](size_t m, size_t n, size_t kk) {
      return static_cast<double>(At[kk * M + m]) * B[kk * N + n];
    }});
    c = C0;
    k::GemmAccNN(A.data(), B.data(), c.data(), M, N, K, alpha);
    check("acc", c, Acc{&C0, [&](size_t m, size_t n, size_t kk) {
      return alpha * static_cast<double>(A[m * K + kk]) * B[kk * N + n];
    }, N});
    k::GemmNNQ8(A.data(), q.data(), c.data(), M, N, K, qs);
    check("nn.q8", c, Plain{[&](size_t m, size_t n, size_t kk) {
      return qs * static_cast<double>(A[m * K + kk]) * q[kk * N + n];
    }});
    k::GemmNTQ8(A.data(), qt.data(), c.data(), M, N, K, qs);
    check("nt.q8", c, Plain{[&](size_t m, size_t n, size_t kk) {
      return qs * static_cast<double>(A[m * K + kk]) * qt[n * K + kk];
    }});
  }
}

TEST(Gemm, PerColumnInt8ScalesAgainstADoubleReference) {
  // v17 (E12, #95): the NN form scales each output column in its epilogue
  // (before the activation); the NT form — W read as [N, K] — scales each
  // int8 element by its reduction index's scale as it widens. Values
  // against a double reference at a tile-crossing ragged shape, 1 and 8
  // threads; the two forms are the forward and the dX GEMM of one weight.
  const size_t M = 37, N = 517, K = 131;
  const auto A = RandnVector(M * K, 4101);
  std::vector<int8_t> q(K * N), qt(N * K);
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = static_cast<int8_t>((i * 131 + 17) % 255 - 127);
    qt[i] = static_cast<int8_t>((i * 89 + 5) % 255 - 127);
  }
  std::vector<float> cs_n(N), cs_k(K);
  for (size_t i = 0; i < N; ++i)
    cs_n[i] = 1e-3f * static_cast<float>(1 + i % 29);
  for (size_t i = 0; i < K; ++i)
    cs_k[i] = 2e-3f * static_cast<float>(1 + i % 17);
  for (const size_t threads : {size_t{1}, size_t{8}}) {
    ScopedThreads scoped(threads);
    std::vector<float> nn(M * N), nt(M * N);
    k::GemmNNQ8(A.data(), q.data(), nn.data(), M, N, K, 99.0f,
                seeml::update::EpilogueAct::kRelu, k::kDefaultGemmTiles,
                cs_n.data());
    k::GemmNTQ8(A.data(), qt.data(), nt.data(), M, N, K, 99.0f,
                k::kDefaultGemmTiles, cs_k.data());
    double worst_nn = 0.0, worst_nt = 0.0;
    for (size_t m = 0; m < M; ++m)
      for (size_t n = 0; n < N; ++n) {
        double s_nn = 0.0, s_nt = 0.0, mag_nn = 0.0, mag_nt = 0.0;
        for (size_t kk = 0; kk < K; ++kk) {
          const double a = A[m * K + kk];
          const double t_nn = a * q[kk * N + n];
          const double t_nt =
              a * (static_cast<double>(qt[n * K + kk]) * cs_k[kk]);
          s_nn += t_nn;
          s_nt += t_nt;
          mag_nn += std::fabs(t_nn);
          mag_nt += std::fabs(t_nt);
        }
        const double want_nn = std::max(0.0, cs_n[n] * s_nn);  // relu
        worst_nn = std::max(worst_nn, std::fabs(nn[m * N + n] - want_nn) /
                                          (1.0 + cs_n[n] * mag_nn));
        worst_nt = std::max(worst_nt,
                            std::fabs(nt[m * N + n] - s_nt) / (1.0 + mag_nt));
      }
    EXPECT_TRUE(worst_nn < 2e-6);
    EXPECT_TRUE(worst_nt < 2e-6);
  }
}

TEST(GemmRedesign, TheNNFamilyIsTheReferenceReductionExactly) {
  for (const GemmShape& sh : kGemmShapes) {
    const size_t M = sh.M, N = sh.N, K = sh.K;
    const auto A = RandnVector(M * K, 1000 + M);
    const auto B = RandnVector(K * N, 2000 + N);
    const auto C0 = RandnVector(M * N, 3000 + K);  // GemmAccNN's running C
    const std::vector<float> zeros(M * N, 0.0f);
    const auto want_nn = ReferenceNN(A, B, M, N, K, 1.0f, false, zeros);
    const auto want_tn = ReferenceNN(A, B, M, N, K, 1.0f, true, zeros);
    const auto want_acc = ReferenceNN(A, B, M, N, K, 0.375f, false, C0);
    // The runtime defaults, a tiling that forces the panel clamp, and the
    // smallest legal one.
    for (const k::GemmTiles tiles :
         {k::kDefaultGemmTiles, k::GemmTiles{4096, 100000},
          k::GemmTiles{4, 1}}) {
      for (const size_t threads : {size_t{1}, size_t{8}}) {
        ScopedThreads scoped(threads);
        std::vector<float> got(M * N, 9.0f);  // must be overwritten
        k::GemmNN(A.data(), B.data(), got.data(), M, N, K, nullptr,
                  seeml::update::EpilogueAct::kNone, tiles);
        EXPECT_BITWISE_EQ_F32(want_nn, got);
        std::fill(got.begin(), got.end(), 9.0f);
        k::GemmTN(A.data(), B.data(), got.data(), M, N, K, tiles);
        EXPECT_BITWISE_EQ_F32(want_tn, got);
        got = C0;
        k::GemmAccNN(A.data(), B.data(), got.data(), M, N, K, 0.375f, tiles);
        EXPECT_BITWISE_EQ_F32(want_acc, got);
      }
    }
  }
}

TEST(GemmRedesign, TheAddendIsTheGemmThenAnAddExactly) {
  // kFlagGemmAddend (plan v14, E10): C = D + A@B must be the bits of the
  // two instructions it replaces — the GEMM into a transient, then an
  // elementwise add in either operand order — for all three f32 forms, at
  // any tiling and any width.
  for (const GemmShape& sh : kGemmShapes) {
    const size_t M = sh.M, N = sh.N, K = sh.K;
    const auto A = RandnVector(M * K, 7000 + M);
    const auto Bnn = RandnVector(K * N, 7100 + N);
    const auto D = RandnVector(M * N, 7200 + K);
    for (const k::GemmTiles tiles :
         {k::kDefaultGemmTiles, k::GemmTiles{4096, 100000},
          k::GemmTiles{4, 1}}) {
      for (const size_t threads : {size_t{1}, size_t{8}}) {
        ScopedThreads scoped(threads);
        std::vector<float> plain(M * N), want(M * N), got(M * N, 9.0f);
        auto summed = [&] {
          for (size_t i = 0; i < M * N; ++i) want[i] = plain[i] + D[i];
        };
        k::GemmNN(A.data(), Bnn.data(), plain.data(), M, N, K, nullptr,
                  seeml::update::EpilogueAct::kNone, tiles);
        summed();
        k::GemmNN(A.data(), Bnn.data(), got.data(), M, N, K, nullptr,
                  seeml::update::EpilogueAct::kNone, tiles, D.data());
        EXPECT_BITWISE_EQ_F32(want, got);

        // NT reads B as [N, K]; TN reads A as [K, M]. Same element counts.
        k::GemmNT(A.data(), Bnn.data(), plain.data(), M, N, K, tiles);
        summed();
        std::fill(got.begin(), got.end(), 9.0f);
        k::GemmNT(A.data(), Bnn.data(), got.data(), M, N, K, tiles, D.data());
        EXPECT_BITWISE_EQ_F32(want, got);

        k::GemmTN(A.data(), Bnn.data(), plain.data(), M, N, K, tiles);
        summed();
        std::fill(got.begin(), got.end(), 9.0f);
        k::GemmTN(A.data(), Bnn.data(), got.data(), M, N, K, tiles, D.data());
        EXPECT_BITWISE_EQ_F32(want, got);
      }
    }
  }
}

TEST(GemmRedesign, TheNTFamilyIsTheReferenceReductionExactly) {
  for (const GemmShape& sh : kGemmShapes) {
    const size_t M = sh.M, N = sh.N, K = sh.K;
    const auto A = RandnVector(M * K, 4000 + M);
    const auto B = RandnVector(N * K, 5000 + N);
    const auto want = ReferenceNT(A, B, M, N, K, 1.0f);
    for (const k::GemmTiles tiles :
         {k::kDefaultGemmTiles, k::GemmTiles{8, 3}}) {
      for (const size_t threads : {size_t{1}, size_t{8}}) {
        ScopedThreads scoped(threads);
        std::vector<float> got(M * N, 9.0f);
        k::GemmNT(A.data(), B.data(), got.data(), M, N, K, tiles);
        EXPECT_BITWISE_EQ_F32(want, got);
      }
    }
  }
}

TEST(GemmRedesign, PackedInt8AndBf16WeightsWidenToTheSameBits) {
  // The panel widens a tile once instead of once per sweep; widening is
  // exact, so the q8 and bf16 GEMMs must equal the f32 GEMMs run over the
  // widened matrix (times the dequant scale, which rides alpha).
  for (const GemmShape& sh :
       {GemmShape{131, 517, 203}, GemmShape{6, 900, 70}}) {
    const size_t M = sh.M, N = sh.N, K = sh.K;
    const auto A = RandnVector(M * K, 77);
    std::vector<int8_t> q(K * N);
    std::vector<float> widened(K * N);
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = static_cast<int8_t>(static_cast<int>((i * 37) % 255) - 127);
      widened[i] = static_cast<float>(q[i]);
    }
    const float scale = 0.0131f;
    const std::vector<float> zeros(M * N, 0.0f);
    const auto want = ReferenceNN(A, widened, M, N, K, scale, false, zeros);
    for (const size_t threads : {size_t{1}, size_t{8}}) {
      ScopedThreads scoped(threads);
      std::vector<float> got(M * N, 9.0f);
      k::GemmNNQ8(A.data(), q.data(), got.data(), M, N, K, scale);
      EXPECT_BITWISE_EQ_F32(want, got);
    }
    // bf16: every value here is exactly representable, so widen(B) == B.
    std::vector<float> exact(K * N);
    std::vector<uint16_t> half(K * N);
    for (size_t i = 0; i < exact.size(); ++i) {
      exact[i] =
          static_cast<float>(static_cast<int>((i * 13) % 64) - 32) * 0.125f;
      half[i] = seeml::update::Float32ToBf16Bits(exact[i]);
    }
    const auto want_h = ReferenceNN(A, exact, M, N, K, 1.0f, false, zeros);
    // NT reads B as [N, K]: the same bytes, the other orientation.
    const auto A_nt = RandnVector(M * N, 78);  // A is [M, N-as-K] here
    const auto want_nt = ReferenceNT(A_nt, exact, M, K, N, 1.0f);
    for (const size_t threads : {size_t{1}, size_t{8}}) {
      ScopedThreads scoped(threads);
      std::vector<float> got(M * N, 9.0f);
      k::GemmNNBF16(A.data(), half.data(), got.data(), M, N, K);
      EXPECT_BITWISE_EQ_F32(want_h, got);
      std::vector<float> got_nt(M * K, 9.0f);
      k::GemmNTBF16(A_nt.data(), half.data(), got_nt.data(), M, K, N);
      EXPECT_BITWISE_EQ_F32(want_nt, got_nt);
    }
  }
}

// --- kFusedMap (E4, #83): a chain is the sequence it replaces, bit for bit ----

TEST(FusedMap, EveryStageMatchesItsStandaloneKernelInSequence) {
  namespace up = seeml::update;
  using up::FusedStage;
  using up::MakeFusedStage;
  // Sizes around the 1024-float block and the parallel grain; values that
  // exercise the activations' interesting ranges.
  for (const size_t n :
       {size_t{1}, size_t{1023}, size_t{1024}, size_t{1025}, size_t{70001}}) {
    const auto x = RandnVector(n, 11, 2.0f);
    const auto y = RandnVector(n, 12);
    const auto z = RandnVector(n, 13);
    const float a0 = 2.0f / 3.0f, a1 = -0.375f;
    for (const size_t threads : {size_t{1}, size_t{8}}) {
      ScopedThreads scoped(threads);
      // silu(x) -> + y -> * a0 -> z * (.)   [four stages, the run on the
      // right of the last product], against the four standalone kernels.
      std::vector<float> t1(n), t2(n), t3(n), want(n), got(n, 9.0f);
      k::SiluFwd(x.data(), t1.data(), n);
      k::AddEW(t1.data(), y.data(), t2.data(), n);
      k::Scale(t2.data(), t3.data(), a0, n);
      k::MulEW(z.data(), t3.data(), want.data(), n);
      const uint64_t prog =
          uint64_t{MakeFusedStage(FusedStage::kSilu)} |
          uint64_t{MakeFusedStage(FusedStage::kAdd, 1)} << 8 |
          uint64_t{MakeFusedStage(FusedStage::kScale, 0)} << 16 |
          uint64_t{MakeFusedStage(FusedStage::kMul, 2, true)} << 24;
      const float* others[3] = {nullptr, y.data(), z.data()};
      const float imm[2] = {a0, a1};
      k::FusedMap(x.data(), others, got.data(), n, prog, imm);
      EXPECT_BITWISE_EQ_F32(want, got);

      // The LoRA forward chain, scale -> add: a multiply feeding an add is
      // exactly where a contraction would change bits.
      k::Scale(x.data(), t1.data(), a1, n);
      k::AddEW(y.data(), t1.data(), want.data(), n);
      const uint64_t lora = uint64_t{MakeFusedStage(FusedStage::kScale, 1)} |
                            uint64_t{MakeFusedStage(FusedStage::kAdd, 1, true)}
                                << 8;
      std::fill(got.begin(), got.end(), 9.0f);
      k::FusedMap(x.data(), others, got.data(), n, lora, imm);
      EXPECT_BITWISE_EQ_F32(want, got);

      // gelu -> relu -> mul, two unary stages back to back on the block.
      k::GeluFwd(x.data(), t1.data(), n);
      k::ReluFwd(t1.data(), t2.data(), n);
      k::MulEW(t2.data(), z.data(), want.data(), n);
      const uint64_t acts = uint64_t{MakeFusedStage(FusedStage::kGelu)} |
                            uint64_t{MakeFusedStage(FusedStage::kRelu)} << 8 |
                            uint64_t{MakeFusedStage(FusedStage::kMul, 2)} << 16;
      std::fill(got.begin(), got.end(), 9.0f);
      k::FusedMap(x.data(), others, got.data(), n, acts, imm);
      EXPECT_BITWISE_EQ_F32(want, got);
    }
  }
}

// --- 8-bit moments (plan v27, S5 #192) ----------------------------------------

/// One kAdamW8Step's state: the codes and the scales a tensor of n carries.
struct Moments8 {
  explicit Moments8(size_t n)
      : m(n, 0), v(n, 0), scales(2 * seeml::update::MomentBlocks(n), 0.0f) {}
  std::vector<int8_t> m;
  std::vector<uint8_t> v;
  std::vector<float> scales;
  bool operator==(const Moments8&) const = default;
};

k::MomentStep Step8(std::vector<float>& p, const std::vector<float>& g,
                    Moments8& s, uint64_t step, float clip = 0.0f,
                    float lr = 0.01f, uint64_t operand = 8192) {
  return k::AdamW8Step(p.data(), g.data(), s.m.data(), s.v.data(),
                       s.scales.data(), p.size(), lr, 0.9f, 0.999f, 1e-8f,
                       0.01f, step, operand, clip);
}

TEST(Moments8, TheMCodeIsSignAndLevelOverFourDecadesAndReachesZero) {
  namespace up = seeml::update;
  const float amax = 3.0f;
  // The absmax is the top level either side, and dequantizes exactly; zero
  // is code 0.
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(amax, amax, 0)), 127);
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(-amax, amax, 0xFFFFFFu)), -127);
  EXPECT_EQ(up::MomentValueM(127, amax), amax);
  EXPECT_EQ(up::MomentValueM(-127, amax), -amax);
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(0.0f, amax, 0)), 0);
  EXPECT_EQ(up::MomentValueM(0, amax), 0.0f);
  // Clamped, never wrapped; -128 is never written and reads as -127.
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(1e9f, amax, 0)), 127);
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(-1e9f, amax, 0)), -127);
  EXPECT_EQ(up::MomentValueM(-128, amax), -amax);
  // Inside the code's 15.75 octaves a coded m is one of the two levels
  // around it, whatever the dither: within a level (2^(1/8)) of itself,
  // its sign kept.
  const double level = std::exp2(1.0 / 8.0);
  std::mt19937 rng(51);
  std::uniform_real_distribution<double> octaves(0.0, 15.7);
  for (int i = 0; i < 4000; ++i) {
    const float m = static_cast<float>((i % 2 ? -1.0 : 1.0) * amax *
                                       std::exp2(-octaves(rng)));
    const int8_t q = up::MomentCodeM(m, amax, rng() >> 8);
    ASSERT_NE(static_cast<int>(q), 0);
    const double back = up::MomentValueM(q, amax);
    EXPECT_GT(back / m, 1.0 / level / 1.000001);
    EXPECT_LT(back / m, level * 1.000001);
  }
  // Below the lowest level m is 0 or that level — it can reach zero, as v
  // must not: the smallest dither is below every nonzero threshold, the
  // largest below none but 2^24's.
  const float lowest = up::MomentValueM(1, amax);
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(0.5f * lowest, amax, 0)), 1);
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(0.5f * lowest, amax, 0xFFFFFFu)),
            0);
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(-0.5f * lowest, amax, 0)), -1);
  EXPECT_EQ(static_cast<int>(up::MomentCodeM(amax * 1e-30f, amax, 0)), 0);
  // Monotone: a larger code is a larger m.
  for (int q = -126; q <= 127; ++q)
    EXPECT_GT(up::MomentValueM(static_cast<int8_t>(q), amax),
              up::MomentValueM(static_cast<int8_t>(q - 1), amax));
}

TEST(Moments8, TheVCodeHoldsRelativeErrorOverNineDecadesAndNeverZeroes) {
  namespace up = seeml::update;
  const float vmax = 3.0f;
  // The max is the top level, and dequantizes exactly.
  EXPECT_EQ(static_cast<int>(up::MomentCodeV(vmax, vmax, 0)), 255);
  EXPECT_EQ(up::MomentValueV(255, vmax), vmax);
  EXPECT_EQ(static_cast<int>(up::MomentCodeV(0.0f, vmax, 0)), 0);
  EXPECT_EQ(up::MomentValueV(0, vmax), 0.0f);
  // A coded v is one of the two levels around it, whatever the dither:
  // within a level (2^(1/8)) of itself over the code's 31.75 octaves.
  const double level = std::exp2(1.0 / 8.0);
  std::mt19937 rng(52);
  std::uniform_real_distribution<double> octaves(0.0, 31.5);
  for (int i = 0; i < 4000; ++i) {
    const float v = static_cast<float>(vmax * std::exp2(-octaves(rng)));
    const uint8_t q = up::MomentCodeV(v, vmax, rng() >> 8);
    ASSERT_GE(static_cast<int>(q), 1);
    const double back = up::MomentValueV(q, vmax);
    EXPECT_GT(back / v, 1.0 / level / 1.000001);
    EXPECT_LT(back / v, level * 1.000001);
  }
  // Below the lowest level a nonzero v keeps the lowest level, code 1 —
  // never 0, which would leave its m stepping by m / eps — under the
  // dither that rounds everything else down, too.
  for (uint32_t dither : {0u, 0xFFFFFFu}) {
    EXPECT_EQ(static_cast<int>(up::MomentCodeV(vmax * 1e-30f, vmax, dither)),
              1);
    EXPECT_EQ(static_cast<int>(up::MomentCodeV(
                  std::numeric_limits<float>::denorm_min(), vmax, dither)),
              1);
    EXPECT_EQ(static_cast<int>(up::MomentCodeV(0.5f * up::MomentValueV(1, vmax),
                                               vmax, dither)),
              1);
  }
  // Every code dequantizes to a level no larger than the max, monotone.
  for (int q = 2; q <= 255; ++q)
    EXPECT_GT(up::MomentValueV(static_cast<uint8_t>(q), vmax),
              up::MomentValueV(static_cast<uint8_t>(q - 1), vmax));
}

TEST(Moments8, AValueOnALevelNeverMovesAndBetweenTwoItAveragesToItself) {
  // The rule (#192 review): between the two decodable values around x the
  // code is the upper one when the dither is below the fraction of the way
  // there — in the decoded domain, so on a level the fraction is 0 and no
  // dither moves the code, and off it the dequantized value's mean over
  // the dither is x. Round-to-nearest fails the second half: its mean is
  // the nearer level, up to 4.4 % off.
  namespace up = seeml::update;
  for (float scale : {3.0f, 1.7e-9f, 4.1e11f}) {
    for (uint32_t dither : {0u, 1u, 0x7FFFFFu, 0xFFFFFFu}) {
      for (int q = 1; q <= 127; ++q) {
        const auto code = static_cast<int8_t>(q);
        ASSERT_EQ(static_cast<int>(up::MomentCodeM(
                      up::MomentValueM(code, scale), scale, dither)),
                  q);
        ASSERT_EQ(static_cast<int>(up::MomentCodeM(
                      -up::MomentValueM(code, scale), scale, dither)),
                  -q);
      }
      for (int q = 1; q <= 255; ++q) {
        const auto code = static_cast<uint8_t>(q);
        ASSERT_EQ(static_cast<int>(up::MomentCodeV(
                      up::MomentValueV(code, scale), scale, dither)),
                  q);
      }
    }
  }
  std::mt19937 rng(59);
  std::uniform_real_distribution<double> octaves(0.0, 15.0);
  const float scale = 2.5f;
  const uint32_t key_m = up::MomentDitherKey(7, 4096, up::kMomentDitherM);
  const uint32_t key_v = up::MomentDitherKey(7, 4096, up::kMomentDitherV);
  const uint64_t draws = 40'000;
  for (int trial = 0; trial < 40; ++trial) {
    // The last trials sit under m's lowest level: between 0 and it.
    const float x = static_cast<float>(
        scale * std::exp2(trial < 36 ? -octaves(rng) : -15.8 - trial * 0.01));
    double m_sum = 0.0, v_sum = 0.0;
    for (uint64_t i = 0; i < draws; ++i) {
      m_sum += up::MomentValueM(
          up::MomentCodeM(-x, scale, up::MomentDither(key_m, i)), scale);
      v_sum += up::MomentValueV(
          up::MomentCodeV(x, scale, up::MomentDither(key_v, i)), scale);
    }
    // A level is 9 % wide: 40000 draws put the mean within 0.1 % of x
    // (three standard errors are 0.07 %), 1.5 % under m's lowest level
    // where the two values are 0 and the level.
    EXPECT_NEAR(m_sum / static_cast<double>(draws), -x,
                (trial < 36 ? 0.001 : 0.015) * x);
    EXPECT_NEAR(v_sum / static_cast<double>(draws), x, 0.001 * x);
  }
}

TEST(Moments8, TheDitherIsAStatelessHashPinnedAcrossBackends) {
  // The same vectors are pinned in test/tool/frontier_exec_test.py
  // (test_eight_bit_moments_dither_is_the_devices_hash): the oracle and
  // the device draw the same 24 bits from the step, the m codes' operand
  // and the element, and code a fixed block alike.
  namespace up = seeml::update;
  auto draw = [](uint64_t step, uint64_t operand, uint32_t stream) {
    const uint32_t key = up::MomentDitherKey(step, operand, stream);
    return std::vector<uint32_t>{
        up::MomentDither(key, 0), up::MomentDither(key, 1),
        up::MomentDither(key, 2), up::MomentDither(key, 3)};
  };
  EXPECT_TRUE(draw(1, 8192, up::kMomentDitherM) ==
              (std::vector<uint32_t>{9272214, 15330162, 8064360, 10661393}));
  EXPECT_TRUE(draw(1, 8192, up::kMomentDitherV) ==
              (std::vector<uint32_t>{15715996, 11661756, 10892955, 7251541}));
  // The operand's and the step's high words are folded in, not dropped.
  const uint64_t one = 1;
  EXPECT_TRUE(draw(3000, (one << 40) + 12288, up::kMomentDitherM) ==
              (std::vector<uint32_t>{11430572, 14592737, 14047368, 2439640}));
  EXPECT_TRUE(draw((one << 32) + 5, 8192, up::kMomentDitherV) ==
              (std::vector<uint32_t>{11355500, 15652291, 14557753, 5131573}));
  // The index is taken mod 2^32.
  const uint32_t key = up::MomentDitherKey(1, 8192, up::kMomentDitherM);
  EXPECT_EQ(up::MomentDither(key, (one << 32) + 3), up::MomentDither(key, 3));
  // One block's codes at step 7 of operand 8192: the moments 0.37 (i + 1),
  // alternating in sign, and their squares.
  const uint32_t key_m = up::MomentDitherKey(7, 8192, up::kMomentDitherM);
  const uint32_t key_v = up::MomentDitherKey(7, 8192, up::kMomentDitherV);
  const std::vector<int> want_m = {103, -111, 115, -119, 122, -124, 125, -127};
  const std::vector<int> want_v = {207, 223, 232, 239, 244, 248, 252, 255};
  std::vector<float> x(8);
  for (size_t i = 0; i < 8; ++i) x[i] = static_cast<float>(i + 1) * 0.37f;
  for (size_t i = 0; i < 8; ++i) {
    const float m = i % 2 ? -x[i] : x[i];
    const float v = x[i] * x[i];
    EXPECT_EQ(
        static_cast<int>(up::MomentCodeM(m, x[7], up::MomentDither(key_m, i))),
        want_m[i]);
    EXPECT_EQ(static_cast<int>(
                  up::MomentCodeV(v, x[7] * x[7], up::MomentDither(key_v, i))),
              want_v[i]);
  }
}

TEST(Moments8, TheFirstStepMovesTheParametersAsF32AdamWDoes) {
  // From zero state the dequantized moments are exactly zero, so step 1
  // moves p by AdamWStep's expression over the same floats.
  const size_t n = 700;  // three blocks, the last one 188 short
  const std::vector<float> g = RandnVector(n, 53);
  std::vector<float> p8 = RandnVector(n, 54), p32 = p8;
  std::vector<float> m(n, 0.0f), v(n, 0.0f);
  Moments8 s(n);
  ASSERT_TRUE(Step8(p8, g, s, 1) == k::MomentStep::kDone);
  ASSERT_TRUE(k::AdamWStep(p32.data(), g.data(), m.data(), v.data(), n, 0.01f,
                           0.9f, 0.999f, 1e-8f, 0.01f, 1));
  for (size_t i = 0; i < n; ++i) EXPECT_NEAR(p8[i], p32[i], 1e-6);
  // The stored moments are the f32 ones, coded per block.
  for (size_t b = 0; b < 3; ++b) {
    float amax = 0.0f, vmax = 0.0f;
    for (size_t i = b * 256; i < std::min<size_t>(n, (b + 1) * 256); ++i) {
      amax = std::max(amax, std::fabs(m[i]));
      vmax = std::max(vmax, v[i]);
    }
    EXPECT_EQ(s.scales[b], amax);
    EXPECT_EQ(s.scales[3 + b], vmax);
  }
}

TEST(Moments8, EachBlockKeepsItsOwnScaleAcrossTheBoundary) {
  // A gradient a million times larger in block 0 leaves block 1's small
  // values their own resolution: block-wise, not per tensor.
  const size_t n = 2 * 256 + 3;  // and a three-value tail block
  std::vector<float> g(n, 1e-3f);
  for (size_t i = 0; i < 256; ++i) g[i] = 1e3f;
  g[300] = -2e-3f;
  std::vector<float> p(n, 0.0f);
  Moments8 s(n);
  ASSERT_TRUE(Step8(p, g, s, 1) == k::MomentStep::kDone);
  EXPECT_NEAR(s.scales[0], 0.1f * 1e3f, 1e-2);
  EXPECT_NEAR(s.scales[1], 0.1f * 2e-3f, 1e-9);
  EXPECT_NEAR(s.scales[2], 0.1f * 1e-3f, 1e-9);
  EXPECT_EQ(static_cast<int>(s.m[300]), -127);
  // 1e-3 of a 2e-3 absmax: an octave down, level 8 exactly — no dither.
  EXPECT_EQ(static_cast<int>(s.m[301]), 119);
  EXPECT_EQ(static_cast<int>(s.m[n - 1]), 127);
  EXPECT_EQ(static_cast<int>(s.v[n - 1]), 255);
}

TEST(Moments8, AnAllZeroBlockStoresZerosAndDividesByNothing) {
  // LoRA's A gradient is exactly zero at step 1 (B starts at zero): its
  // blocks must code as zeros with a zero scale, and the next step must
  // dequantize them as zeros — no 0 / 0 anywhere.
  const size_t n = 512;
  std::vector<float> g(n, 0.0f);
  for (size_t i = 256; i < n; ++i) g[i] = 0.5f;
  std::vector<float> p(n, 1.0f);
  Moments8 s(n);
  for (uint64_t step = 1; step <= 3; ++step)
    ASSERT_TRUE(Step8(p, g, s, step) == k::MomentStep::kDone);
  EXPECT_EQ(s.scales[0], 0.0f);
  EXPECT_EQ(s.scales[2], 0.0f);
  for (size_t i = 0; i < 256; ++i) {
    ASSERT_EQ(static_cast<int>(s.m[i]), 0);
    ASSERT_EQ(static_cast<int>(s.v[i]), 0);
    ASSERT_TRUE(std::isfinite(p[i]));
    EXPECT_LT(p[i], 1.0f);  // weight decay alone
  }
  // A block of moments below the floor (2^-80) is stored as zeros too.
  std::vector<float> tiny(256, 1e-30f), q(256, 0.0f);
  Moments8 t(256);
  ASSERT_TRUE(Step8(q, tiny, t, 1) == k::MomentStep::kDone);
  EXPECT_EQ(t.scales[0], 0.0f);
  EXPECT_EQ(t.scales[1], 0.0f);
}

TEST(Moments8, ANonFiniteMomentOrScaleIsRefusedUntouched) {
  const size_t n = 300;
  std::vector<float> g = RandnVector(n, 55);
  std::vector<float> p = RandnVector(n, 56);
  Moments8 s(n);
  ASSERT_TRUE(Step8(p, g, s, 1) == k::MomentStep::kDone);
  const std::vector<float> p_before = p;
  const Moments8 s_before = s;
  auto untouched = [&](const char* what) {
    EXPECT_TRUE(p == p_before);
    if (!(s == s_before)) ADD_FAILURE(std::string(what) + ": state written");
  };
  // A NaN gradient with no clip: the moment it makes is not finite.
  g[290] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(Step8(p, g, s, 2) == k::MomentStep::kMomentRefused);
  untouched("nan gradient");
  // With a fused clip the norm refuses first, in the clip's words.
  EXPECT_TRUE(Step8(p, g, s, 2, 1.0f) == k::MomentStep::kNormRefused);
  untouched("nan gradient, clipped");
  // An infinite gradient makes an infinite v.
  g[290] = std::numeric_limits<float>::infinity();
  EXPECT_TRUE(Step8(p, g, s, 2) == k::MomentStep::kMomentRefused);
  untouched("inf gradient");
  // A finite gradient whose square overflows: v is infinite.
  g[290] = 1e23f;  // (1 - beta2) g g = 1e43
  EXPECT_TRUE(Step8(p, g, s, 2) == k::MomentStep::kMomentRefused);
  untouched("overflowing square");
  g[290] = 0.25f;
  // A stored scale that is not a finite non-negative float (state is an
  // input: a checkpoint, an arena) is refused, not dequantized.
  for (float bad : {std::numeric_limits<float>::quiet_NaN(), -1.0f,
                    std::numeric_limits<float>::infinity()}) {
    Moments8 hostile = s;
    hostile.scales[3] = bad;  // block 1's v max
    std::vector<float> q = p;
    EXPECT_TRUE(Step8(q, g, hostile, 2) == k::MomentStep::kMomentRefused);
    EXPECT_TRUE(q == p);
  }
  ASSERT_TRUE(Step8(p, g, s, 2) == k::MomentStep::kDone);  // the control
}

TEST(Moments8, ManyStepsTrackF32AdamW) {
  // Fifty steps on a drifting gradient: the 8-bit state's parameters stay
  // within a few percent of the f32 state's total movement.
  const size_t n = 1000;
  std::vector<float> p8 = RandnVector(n, 57), p32 = p8;
  const std::vector<float> start = p8;
  std::vector<float> m(n, 0.0f), v(n, 0.0f);
  Moments8 s(n);
  for (uint64_t step = 1; step <= 50; ++step) {
    std::vector<float> g = RandnVector(n, 100 + step, 0.1f);
    for (size_t i = 0; i < n; ++i) g[i] += 0.05f * start[i];
    ASSERT_TRUE(Step8(p8, g, s, step) == k::MomentStep::kDone);
    ASSERT_TRUE(k::AdamWStep(p32.data(), g.data(), m.data(), v.data(), n, 0.01f,
                             0.9f, 0.999f, 1e-8f, 0.01f, step));
  }
  double moved = 0.0, apart = 0.0;
  for (size_t i = 0; i < n; ++i) {
    moved += std::fabs(static_cast<double>(p32[i]) - start[i]);
    apart += std::fabs(static_cast<double>(p8[i]) - p32[i]);
  }
  std::printf("  [ %-32s ] apart / moved %.4f\n", "adamw8 50 steps",
              apart / moved);
  EXPECT_LT(apart, 0.05 * moved);
}

/// The f32 m a stored code stands for.
float MValue8(const Moments8& s, size_t i) {
  return seeml::update::MomentValueM(s.m[i], s.scales[i / 256]);
}
/// The f32 v a stored code stands for.
float VValue8(const Moments8& s, size_t i) {
  const size_t blocks = s.scales.size() / 2;
  return seeml::update::MomentValueV(s.v[i], s.scales[blocks + i / 256]);
}

TEST(Moments8, StarvedMomentsFollowTheTrueAverageBesideALargeNeighbour) {
  // The dead band (#192 review). One block: element 0 keeps gradient 1 and
  // so holds the block's scales; the other 255 see 0.3 for ten steps and
  // then zero-mean noise of 1e-3 — a thousandth of the block's largest.
  // Their true m decays to ~2e-4 and their parameters stop near 0.02. A
  // requantization that rounds to the nearest level never lets a code
  // under half a level's change move: m stays where the burst left it and
  // the parameters walk on it for 3000 steps (mean |p| 0.5). The unbiased
  // rule must hold the 8-bit state to the f32 trajectory: the starved m
  // within 2x of the true average's size, and the parameters within a
  // quarter of the f32 ones' own size.
  const size_t n = 256;
  std::vector<float> p8(n, 0.0f), p32(n, 0.0f), m(n, 0.0f), v(n, 0.0f);
  Moments8 s(n);
  for (uint64_t step = 1; step <= 3000; ++step) {
    std::vector<float> g = RandnVector(n, 5000 + step, 1e-3f);
    if (step <= 10) std::fill(g.begin(), g.end(), 0.3f);
    g[0] = 1.0f;
    ASSERT_TRUE(Step8(p8, g, s, step, 0.0f, 1e-3f) == k::MomentStep::kDone);
    ASSERT_TRUE(k::AdamWStep(p32.data(), g.data(), m.data(), v.data(), n, 1e-3f,
                             0.9f, 0.999f, 1e-8f, 0.01f, step));
  }
  double m8_abs = 0.0, m32_abs = 0.0, p32_abs = 0.0, p8_abs = 0.0, apart = 0.0;
  for (size_t i = 1; i < n; ++i) {
    m8_abs += std::fabs(static_cast<double>(MValue8(s, i)));
    m32_abs += std::fabs(static_cast<double>(m[i]));
    p8_abs += std::fabs(static_cast<double>(p8[i]));
    p32_abs += std::fabs(static_cast<double>(p32[i]));
    apart += std::fabs(static_cast<double>(p8[i]) - p32[i]);
  }
  std::printf(
      "  [ %-32s ] mean |m| 8-bit %.3g f32 %.3g; mean |p| 8-bit %.4f "
      "f32 %.4f; mean |p8 - p32| %.4f\n",
      "adamw8 starved m", m8_abs / 255, m32_abs / 255, p8_abs / 255,
      p32_abs / 255, apart / 255);
  EXPECT_LT(m8_abs, 2.0 * m32_abs);
  EXPECT_GT(m8_abs, 0.5 * m32_abs);
  EXPECT_LT(apart, 0.25 * p32_abs);
  // The element that holds the scales is coded exactly: it never differs.
  EXPECT_NEAR(p8[0], p32[0], 1e-4);
}

TEST(Moments8, AGradientChangeUnderHalfALevelStillMovesTheFirstMoment) {
  // m's dead band on any code rounded to nearest (#192 review): a finer
  // code narrows the band and keeps it. Element 0 holds the scales with
  // gradient 1; the other 255 settle on gradient 0.010 and are then given
  // 0.013. The new m is 0.9 of the coded one plus 0.1 of the gradient: 3 %
  // above the code it had, under half of a 9 % level — rounded to nearest
  // it returns to its code and m stays 22 % low for good (the first rule's
  // linear code, a step of 1 / 127 there, held it 39 % low). Dithered, one
  // step in three moves it a level, and the 255 average the true m.
  const size_t n = 256;
  std::vector<float> p8(n, 0.0f), p32(n, 0.0f), m(n, 0.0f), v(n, 0.0f);
  Moments8 s(n);
  for (uint64_t step = 1; step <= 600; ++step) {
    std::vector<float> g(n, step <= 300 ? 0.010f : 0.013f);
    g[0] = 1.0f;
    ASSERT_TRUE(Step8(p8, g, s, step, 0.0f, 1e-3f) == k::MomentStep::kDone);
    ASSERT_TRUE(k::AdamWStep(p32.data(), g.data(), m.data(), v.data(), n, 1e-3f,
                             0.9f, 0.999f, 1e-8f, 0.01f, step));
  }
  double m8_sum = 0.0, m32_sum = 0.0;
  for (size_t i = 1; i < n; ++i) {
    m8_sum += MValue8(s, i);
    m32_sum += m[i];
    // Each element is on one of the two levels around the true m.
    EXPECT_NEAR(MValue8(s, i), m[i], 0.10 * m[i]);
  }
  std::printf("  [ %-32s ] mean m 8-bit %.5f f32 %.5f\n", "adamw8 nudged m",
              m8_sum / 255, m32_sum / 255);
  EXPECT_NEAR(m32_sum / 255, 0.013, 1e-5);  // the scenario: f32 arrived
  EXPECT_NEAR(m8_sum, m32_sum, 0.03 * m32_sum);
}

TEST(Moments8, TheSecondMomentFallsAndRisesWithItsGradient) {
  // v's dead band (#192 review): beta2 moves v by 0.1 % a step, a level of
  // the code is 9 %, so rounding to the nearest level returns every code
  // whose block max does not fall with it to where it was — v could never
  // decay, and rose only by jumps of more than half a level. Element 0
  // keeps gradient 1 (the block's max); the other 255 see 0.3 for 200
  // steps, nothing for 2800 (f32's v falls 16x), then 0.06 for 3000 more
  // (v rises again). The coded v is unbiased, so its mean over the 255
  // must follow f32's both ways (within 15 %: the 255 are independent
  // draws). Each element carries the dither's scatter: falling 16x
  // against a block max that does not fall is 32 levels crossed by
  // chance, a level at a time with probability 1.2 % a step, and the
  // count of crossings scatters as a Poisson count does — a log-normal
  // factor of about 1.8 (one sigma) around f32's v, the price of having no
  // bias, bounded here at a factor 10 where the first rule was 85x off.
  // Once the gradient returns the scatter decays with v's own memory.
  const size_t n = 256;
  std::vector<float> p8(n, 0.0f), p32(n, 0.0f), m(n, 0.0f), v(n, 0.0f);
  Moments8 s(n);
  auto run = [&](uint64_t from, uint64_t to, float gradient) {
    std::vector<float> g(n, gradient);
    g[0] = 1.0f;
    for (uint64_t step = from; step <= to; ++step) {
      ASSERT_TRUE(Step8(p8, g, s, step, 0.0f, 1e-3f) == k::MomentStep::kDone);
      ASSERT_TRUE(k::AdamWStep(p32.data(), g.data(), m.data(), v.data(), n,
                               1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, step));
    }
  };
  auto check = [&](const char* phase, double factor) {
    double v8_sum = 0.0, v32_sum = 0.0, log_sq = 0.0;
    for (size_t i = 1; i < n; ++i) {
      const double a = VValue8(s, i), b = v[i];
      v8_sum += a;
      v32_sum += b;
      log_sq += std::log(a / b) * std::log(a / b);
      if (!(a < factor * b && a > b / factor))
        ADD_FAILURE(std::string(phase) + ": element " + std::to_string(i) +
                    " v " + std::to_string(a) + " against f32 " +
                    std::to_string(b));
    }
    std::printf(
        "  [ %-32s ] %s: mean v 8-bit %.4g f32 %.4g; per-element "
        "scatter a factor %.2f (rms)\n",
        "adamw8 v", phase, v8_sum / 255, v32_sum / 255,
        std::exp(std::sqrt(log_sq / 255)));
    EXPECT_NEAR(v8_sum, v32_sum, 0.15 * v32_sum);
  };
  run(1, 200, 0.3f);
  const float peak = v[1];
  run(201, 3000, 0.0f);
  EXPECT_LT(v[1], peak / 15.0f);  // the scenario: f32's v fell 16x
  check("fall", 10.0);
  run(3001, 6000, 0.06f);
  check("rise", 1.5);
  double apart = 0.0, moved = 0.0;
  for (size_t i = 1; i < n; ++i) {
    apart += std::fabs(static_cast<double>(p8[i]) - p32[i]);
    moved += std::fabs(static_cast<double>(p32[i]));
  }
  EXPECT_LT(apart, 0.05 * moved);
}

TEST(ParallelDeterminism, TheEightBitStepIsThreadCountInvariant) {
  // Blocks are the unit of work: one block, one chunk. 1, 3 and 8 workers
  // write the same parameters, codes and scales, bit for bit, over steps
  // that carry the state and with the fused clip.
  const size_t n = 100'003;
  bool done = true;
  auto run = [&](size_t threads) {
    ScopedThreads scoped(threads);
    std::vector<float> p = RandnVector(n, 58);
    Moments8 s(n);
    for (uint64_t step = 1; step <= 4; ++step) {
      const std::vector<float> g = RandnVector(n, 200 + step);
      done &=
          Step8(p, g, s, step, step % 2 ? 50.0f : 0.0f) == k::MomentStep::kDone;
    }
    return std::pair{p, s};
  };
  const auto one = run(1);
  for (size_t threads : {3, 8}) {
    const auto wide = run(threads);
    EXPECT_BITWISE_EQ_F32(wide.first, one.first);
    EXPECT_TRUE(wide.second == one.second);
  }
  // Run to run: the dither has no state to carry between two runs.
  const auto again = run(1);
  EXPECT_BITWISE_EQ_F32(again.first, one.first);
  EXPECT_TRUE(again.second == one.second);
  EXPECT_TRUE(done);
}

TEST(ParallelDeterminism, TheEightBitDitherIsKeyedOnTheStepAndTheOperand) {
  // What makes a resumed run the uninterrupted one: the requantization
  // draws from (step, operand, element) and from nothing else. One state
  // stepped with one gradient has the same new moments whatever the step
  // number — the same scales — and codes them with another draw when the
  // step number differs, or the operand; the same step and operand twice
  // are the same bytes. A resumed run that took its step number from
  // anywhere but the checkpoint would not be bit-identical
  // (test/system/update_system_test.cc holds that end to end).
  const size_t n = 4099;
  const std::vector<float> g1 = RandnVector(n, 301), g2 = RandnVector(n, 302);
  std::vector<float> p0 = RandnVector(n, 303);
  Moments8 s0(n);
  ASSERT_TRUE(Step8(p0, g1, s0, 1) == k::MomentStep::kDone);
  bool done = true;
  auto second = [&](uint64_t step, uint64_t operand) {
    std::vector<float> p = p0;
    Moments8 s = s0;
    done &= Step8(p, g2, s, step, 0.0f, 0.01f, operand) == k::MomentStep::kDone;
    return s;
  };
  const Moments8 base = second(2, 8192);
  EXPECT_TRUE(second(2, 8192) == base);
  for (const Moments8& other : {second(3, 8192), second(2, 12288)}) {
    EXPECT_TRUE(other.scales == base.scales);
    size_t m_differ = 0, v_differ = 0;
    for (size_t i = 0; i < n; ++i) {
      // The same moment, another draw: the same level or its neighbour.
      ASSERT_LE(std::abs(static_cast<int>(other.m[i]) - base.m[i]), 1);
      ASSERT_LE(std::abs(static_cast<int>(other.v[i]) - base.v[i]), 1);
      m_differ += other.m[i] != base.m[i];
      v_differ += other.v[i] != base.v[i];
    }
    // Two draws of a coin differ half the time at even odds: of 4099
    // moments spread across their levels, more than an eighth do.
    EXPECT_GT(m_differ, n / 8);
    EXPECT_GT(v_differ, n / 8);
  }
  EXPECT_TRUE(done);
}

}  // namespace
