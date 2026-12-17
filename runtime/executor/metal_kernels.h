#ifndef SEEML_RUNTIME_EXECUTOR_METAL_KERNELS_H_
#define SEEML_RUNTIME_EXECUTOR_METAL_KERNELS_H_

// =============================================================================
// The Metal kernel library (G1b-4): Metal Shading Language source for every
// opcode the Metal backend executes on the GPU, JIT-compiled once per
// process by metal_backend.mm. Runtime-owned (not compiler-emitted) so the
// CPU and GPU kernel semantics are versioned together with the runtime
// they ship in; the compile-side kernel emitter's job — tile geometry —
// becomes a preamble the backend prepends.
//
// Per-backend determinism: every kernel is a pure function of its
// arguments with a fixed reduction order (serial per thread, or the
// simdgroup MMA order per tile), no atomics — so a dispatch is
// bitwise-reproducible run-to-run on the same device. It is NOT bitwise
// against the CPU library: the GPU contracts FMAs and has no double
// accumulators, so cross-backend comparisons are tolerance-based.
//
// Operands: every kernel takes the arena (buffer 0, writable) and rodata
// (buffer 1, read-only) as raw byte bases plus a KArgs block (buffer 2)
// carrying byte offsets, a per-operand address-space bit, dims and scalars
// — one setBuffer pair per encoder, one setBytes per dispatch, and no
// buffer-offset alignment constraints beyond the element alignment the
// validator already proved.
// =============================================================================

namespace seeml::update_rt {

// The kernel library is three strings: the includes, a prelude every
// library shares (the KArgs block, the operand macros, the activation
// expressions — one statement of the ABI), and the kernels themselves. The
// relaxed family below compiles as a second library under Metal 4 from the
// same prelude.
inline constexpr char kMetalKernelHead[] = R"msl(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

)msl";

inline constexpr char kMetalKernelPrelude[] = R"msl(
struct KArgs {
  ulong off[6];
  uint space;
  uint m, n, k;
  uint rows, cols;
  uint B, S, H, D;
  uint flags;
  uint step;
  uint pad0, pad1;
  float f[8];
  // GEMM family only: leading dimensions, batch geometry and the per-
  // operand batch strides (elements): bs[2*i] per outer batch, bs[2*i+1]
  // per inner batch, for operands A, B, C.
  uint lda, ldb, ldc;
  uint batch, batch_h;
  uint pad2, pad3, pad4;
  ulong bs[6];
  // F7 #138 step 4, the low-rank epilogue — the Metal backend's own
  // dispatch fusion, no plan field: the arena offsets of the next rank-r
  // GEMM's T [M, r] and B [r, N] and of its output C', its r and alpha.
  ulong lr_off[3];
  uint lr_k;
  float lr_alpha;
};

#define KSIG device uchar* ar [[buffer(0)]], device const uchar* ro [[buffer(1)]], \
             constant KArgs& p [[buffer(2)]], device const uchar* src [[buffer(5)]]
// space: bit i = slot i reads rodata; bit 8 + i = the source model (v17).
#define RBASE(i) ((p.space & (1u << (8u + (i)))) ? src \
                  : (p.space & (1u << (i))) ? ro : (device const uchar*)ar)
#define RF(i) ((device const float*)(RBASE(i) + p.off[i]))
#define RQ(i) ((device const char*)(RBASE(i) + p.off[i]))
#define RI(i) ((device const int*)(RBASE(i) + p.off[i]))
#define WF(i) ((device float*)(ar + p.off[i]))

// --- Activation expressions (kernel_policy.h) ------------------------------
static inline float sigmoid_expr(float x) { return 1.0f / (1.0f + exp(-x)); }
// The CPU's ReluExpr: a NaN fails the comparison and stays a NaN.
static inline float relu_expr(float x) { return x <= 0.0f ? 0.0f : x; }
static inline float gelu_expr(float x) {
  const float t = tanh(0.7978845608028654f * (x + 0.044715f * x * x * x));
  return 0.5f * x * (1.0f + t);
}
static inline float silu_expr(float x) { return x * sigmoid_expr(x); }
static inline float apply_act(float v, uint act) {
  switch (act) {
    case 1: return relu_expr(v);
    case 2: return gelu_expr(v);
    case 3: return silu_expr(v);
    default: return v;
  }
}

)msl";

inline constexpr char kMetalKernelSource[] = R"msl(
// --- GEMM family --------------------------------------------------------
// Four kernels per variant, chosen by shape on the host. The TILED kernel
// computes 64x64 output tiles with K in panels of 16 and 128 threads = 4
// simdgroups, each owning a 32x32 quadrant as 4x4 simdgroup_float8x8
// accumulators (multiply-accumulated in a fixed K order; every loop over
// them is fully unrolled so they live in registers). Every panel is two
// slabs (A: 64 rows x 16 k, B: 16 k x 64 cols, or the transposed shapes)
// that each thread fetches as two 4-vectors ONE PANEL AHEAD into
// registers and stores to threadgroup memory after the current panel's
// MMAs — global latency overlaps the math. Vector loads need 16-byte
// alignment: the host sets flag bits 4/5 when an operand's byte offset
// and leading dimension allow them; otherwise, and at the ragged edges,
// elements load one at a time (zero past the edge). The skinny kernels
// (K <= 16: one thread per output; N <= 16: one simdgroup per row with a
// fixed shuffle tree; M <= 16: one thread per column) take the shapes a
// 64x64 tile would waste — an adapter's rank-8 factors, a K=8 product.
//
// Every variant is STRIDED and BATCHED: p.lda/ldb/ldc are the leading
// dimensions (elements) and threadgroup/thread z selects a batch whose
// operand offsets are z/batch_h * bs[b] + z%batch_h * bs[h] elements — so
// the attention family runs as GEMMs over the [B*S, H*d] activations
// without any copy. AT/BT: operand stored transposed (TN: A is [K,M]; NT:
// B is [N,K]); Q8: B is int8, dequantized as scale * q; BF16: B is
// bfloat16, widened exactly (its bits in the high half).
static inline float widen(float v) { return v; }
static inline float widen(char v) { return (float)v; }
static inline float widen(ushort v) { return as_type<float>((uint)v << 16); }
static inline float4 widen4(float4 v) { return v; }
static inline float4 widen4(char4 v) { return float4(v); }
static inline float4 widen4(ushort4 v) { return as_type<float4>(uint4(v) << 16); }

// Slab P1: 64 rows x 16 along the contiguous k axis (A when !AT, B when
// BT). Vector v in 0..255: row v>>2, k quad (v&3)*4.
template <typename E>
static inline float4 fetch_p1(device const E* src, uint ld, uint row0,
                              uint rows, uint k0, uint K, uint v, bool vec) {
  const uint r = v >> 2, kq = (v & 3u) * 4u;
  const uint gr = row0 + r, gk = k0 + kq;
  if (gr >= rows) return float4(0.0f);
  if (vec && gk + 4u <= K)
    return widen4(*(device const ::vec<E, 4>*)(src + gr * ld + gk));
  float4 o = float4(0.0f);
  for (uint t = 0; t < 4u; ++t)
    if (gk + t < K) o[t] = widen(src[gr * ld + gk + t]);
  return o;
}
// Slab P2: 16 k rows x 64 along the contiguous column axis (B when !BT,
// A when AT). Vector v in 0..255: k row v>>4, column quad (v&15)*4.
template <typename E>
static inline float4 fetch_p2(device const E* src, uint ld, uint k0, uint K,
                              uint col0, uint cols, uint v, bool vec) {
  const uint kr = v >> 4, cq = (v & 15u) * 4u;
  const uint gk = k0 + kr, gc = col0 + cq;
  if (gk >= K) return float4(0.0f);
  if (vec && gc + 4u <= cols)
    return widen4(*(device const ::vec<E, 4>*)(src + gk * ld + gc));
  float4 o = float4(0.0f);
  for (uint t = 0; t < 4u; ++t)
    if (gc + t < cols) o[t] = widen(src[gk * ld + gc + t]);
  return o;
}

// Per-column int8 scales in the NT form (v17): the scale of W's output
// column is this GEMM's reduction index, applied as the quad widens.
static inline float4 kscale4(device const float* cs, uint gk, uint K) {
  float4 s = float4(0.0f);
  for (uint t = 0; t < 4u; ++t)
    if (gk + t < K) s[t] = cs[gk + t];
  return s;
}

#define LDP1 20u  // [64][16] slab, stride padded to 20 floats
#define LDP2 68u  // [16][64] slab, stride padded to 68 floats
#define GEMM_SMEM 2560u  // two [64][20] slabs (NT) is the largest; also the 32x64 epilogue stage

// Batch offsets (elements) for batch index z.
static inline ulong batch_off(constant KArgs& p, uint z, uint which) {
  return (ulong)(z / p.batch_h) * p.bs[2u * which] +
         (ulong)(z % p.batch_h) * p.bs[2u * which + 1u];
}

// Split-K (p.pad0 = splits > 1, batch == 1 only): threadgroup z owns K
// range [z*kper, min(K, (z+1)*kper)) and writes its raw partial tile to
// the workspace (buffer 4) at z*M*N; k_gemm_splitk_fin then sums the
// partials in split order and applies the epilogue — a fixed order, so
// the result is bitwise-reproducible run-to-run like every kernel here.
template <bool AT, bool BT, typename EB, bool ACC, bool LR>
static inline void gemm_tile(device const float* A, device const EB* B,
                             device float* C, device const float* bias,
                             device const float* cs, device const float* D,
                             uint M, uint N, uint K, uint lda, uint ldb,
                             uint ldc, float alpha, uint act, bool vecA,
                             bool vecB, uint splits, device float* ws,
                             threadgroup float* smem, uint3 tg, uint tid,
                             uint sgid, device const float* T,
                             device const float* BL, device float* C2,
                             uint Kt, float alpha_t, bool skip_c,
                             bool vec_c2, threadgroup float* lr_t,
                             threadgroup float4* lr_b4) {
  const uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  uint kbeg = 0, kend = K;
  if (splits > 1u) {
    const uint kper = ((K + splits - 1u) / splits + 15u) & ~15u;
    kbeg = min(K, tg.z * kper);
    kend = min(K, kbeg + kper);
    ws += (ulong)tg.z * (ulong)M * (ulong)N;
  }
  threadgroup float* a_tile = smem;  // [64][LDP1] or [16][LDP2]
  threadgroup float* b_tile = smem + (AT ? 16u * LDP2 : 64u * LDP1);
  simdgroup_float8x8 acc[4][4];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i)
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
  const uint sg_r = (sgid >> 1) * 32u, sg_c = (sgid & 1u) * 32u;
  const uint v0 = tid, v1 = tid + 128u;
  float4 ra0, ra1, rb0, rb1;
#define GEMM_FETCH(K0)                                                        \
  if (!AT) {                                                                  \
    ra0 = fetch_p1(A, lda, m0, M, (K0), K, v0, vecA);                        \
    ra1 = fetch_p1(A, lda, m0, M, (K0), K, v1, vecA);                        \
  } else {                                                                    \
    ra0 = fetch_p2(A, lda, (K0), K, m0, M, v0, vecA);                        \
    ra1 = fetch_p2(A, lda, (K0), K, m0, M, v1, vecA);                        \
  }                                                                           \
  if (!BT) {                                                                  \
    rb0 = fetch_p2(B, ldb, (K0), K, n0, N, v0, vecB);                        \
    rb1 = fetch_p2(B, ldb, (K0), K, n0, N, v1, vecB);                        \
  } else {                                                                    \
    rb0 = fetch_p1(B, ldb, n0, N, (K0), K, v0, vecB);                        \
    rb1 = fetch_p1(B, ldb, n0, N, (K0), K, v1, vecB);                        \
    if (cs) {                                                                 \
      rb0 *= kscale4(cs, (K0) + (v0 & 3u) * 4u, K);                           \
      rb1 *= kscale4(cs, (K0) + (v1 & 3u) * 4u, K);                           \
    }                                                                         \
  }
  GEMM_FETCH(kbeg)
  for (uint k0 = kbeg; k0 < kend; k0 += 16u) {
    if (!AT) {
      *(threadgroup float4*)(a_tile + (v0 >> 2) * LDP1 + (v0 & 3u) * 4u) = ra0;
      *(threadgroup float4*)(a_tile + (v1 >> 2) * LDP1 + (v1 & 3u) * 4u) = ra1;
    } else {
      *(threadgroup float4*)(a_tile + (v0 >> 4) * LDP2 + (v0 & 15u) * 4u) = ra0;
      *(threadgroup float4*)(a_tile + (v1 >> 4) * LDP2 + (v1 & 15u) * 4u) = ra1;
    }
    if (!BT) {
      *(threadgroup float4*)(b_tile + (v0 >> 4) * LDP2 + (v0 & 15u) * 4u) = rb0;
      *(threadgroup float4*)(b_tile + (v1 >> 4) * LDP2 + (v1 & 15u) * 4u) = rb1;
    } else {
      *(threadgroup float4*)(b_tile + (v0 >> 2) * LDP1 + (v0 & 3u) * 4u) = rb0;
      *(threadgroup float4*)(b_tile + (v1 >> 2) * LDP1 + (v1 & 3u) * 4u) = rb1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + 16u < kend) { GEMM_FETCH(k0 + 16u) }
#pragma clang loop unroll(full)
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_float8x8 af[4], bf[4];
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4; ++i) {
        if (!AT)
          simdgroup_load(af[i], a_tile + (sg_r + i * 8u) * LDP1 + kk, LDP1);
        else
          simdgroup_load(af[i], a_tile + kk * LDP2 + sg_r + i * 8u, LDP2,
                         ulong2(0, 0), true);
      }
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        if (!BT)
          simdgroup_load(bf[j], b_tile + kk * LDP2 + sg_c + j * 8u, LDP2);
        else
          simdgroup_load(bf[j], b_tile + (sg_c + j * 8u) * LDP1 + kk, LDP1,
                         ulong2(0, 0), true);
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef GEMM_FETCH
  // Epilogue: stage each 32-row half of C over the (now dead) slabs, then
  // a guarded write-back with alpha / bias / activation (or accumulate).
  for (uint hf = 0; hf < 2u; ++hf) {
    if ((sgid >> 1) == hf) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
          simdgroup_store(acc[i][j], smem + (i * 8u) * 64u + sg_c + j * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (LR) {
      // F7 #138 step 4: this half tile's operands of the low-rank epilogue
      // through threadgroup memory — B's [Kt x 64] block and T's [32 x Kt]
      // block, read once with coalesced loads — so the element loop reads
      // them at threadgroup speed instead of 2·Kt device loads per element
      // (the device-load forms cost about what the dispatches they replaced
      // cost: the ledger's _v1.._v4 rows).
      for (uint q = tid; q < Kt * 16u; q += 128u) {
        const uint k = q >> 4, gn = n0 + (q & 15u) * 4u;
        float4 b = float4(0.0f);
        for (uint t = 0; t < 4u; ++t)
          if (gn + t < N) b[t] = BL[k * N + gn + t];
        lr_b4[q] = b;
      }
      for (uint q = tid; q < 32u * Kt; q += 128u) {
        const uint row = q / Kt, k = q - row * Kt, gm = m0 + hf * 32u + row;
        lr_t[q] = gm < M ? T[gm * Kt + k] : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint e = tid; e < 2048u; e += 128u) {
      const uint r = e >> 6, c = e & 63u;
      const uint gm = m0 + hf * 32u + r, gn = n0 + c;
      if (gm < M && gn < N) {
        float v = smem[e];
        if (splits > 1u) {
          ws[gm * N + gn] = v;
        } else if (ACC) {
          C[gm * ldc + gn] += alpha * v;
        } else {
          v = (!BT && cs) ? cs[gn] * v : alpha * v;  // v17 column scale
          if (D) v = D[gm * N + gn] + v;  // the addend: d + the finished product
          if (bias) v += bias[gn];
          const float out = apply_act(v, act);
          // F7 #138 step 4: under the low-rank epilogue the base value is
          // stored only where the program reads it again (skip_c clear);
          // at a LoRA site the rank-r instruction is its only reader.
          if (!(LR && skip_c)) C[gm * ldc + gn] = out;
          if (LR) smem[e] = out;  // for the vector pass below
        }
      }
    }
    if (LR) {
      // F7 #138 step 4: the rank-r product the next instruction adds to
      // each base value, four consecutive columns per thread as
      // k_gemm_nn_small takes them — serial k from zero, alpha on the
      // finished sum, the addend first, per component — so C' holds the
      // bits of the two dispatches this replaces. (A scalar pass per
      // element cost what the small dispatch cost: the ledger's _v1.._v5.)
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint q = tid; q < 512u; q += 128u) {
        const uint r = q >> 4, qd = q & 15u, c4 = qd * 4u;
        const uint gm = m0 + hf * 32u + r, gn = n0 + c4;
        if (gm < M && gn < N) {
          float4 acc = float4(0.0f);
          for (uint k = 0; k < Kt; ++k)
            acc += lr_t[r * Kt + k] * lr_b4[k * 16u + qd];
          float4 x = alpha_t * acc;
          const uint s = r * 64u + c4;
          x = float4(smem[s], smem[s + 1u], smem[s + 2u], smem[s + 3u]) + x;
          if (vec_c2 && gn + 3u < N) {
            *(device float4*)(C2 + gm * N + gn) = x;
          } else {
            for (uint t = 0; t < 4u; ++t)
              if (gn + t < N) C2[gm * N + gn + t] = x[t];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
// The split-K finish: partials summed in split order, then the epilogue.
// p.pad0 = splits; flags bit 6 = accumulate into C (the GemmAcc form).
kernel void k_gemm_splitk_fin(KSIG, device const float* ws [[buffer(4)]],
                              uint g [[thread_position_in_grid]]) {
  const uint total = p.m * p.n;
  if (g >= total) return;
  float v = 0.0f;
  for (uint z = 0; z < p.pad0; ++z) v += ws[(ulong)z * total + g];
  const uint gm = g / p.n, gn = g % p.n;
  device float* C = WF(2) + gm * p.ldc + gn;
  if (p.flags & 64u) {
    *C += p.f[0] * v;
  } else {
    v = (p.flags & 128u) ? RF(3)[gn] * v : p.f[0] * v;  // v17 NN col scale
    if (p.flags & 2048u) v = RF(3)[g] + v;  // the addend (v14), F7 step 3
    if (p.flags & 8u) v += RF(3)[gn];
    *C = apply_act(v, p.flags & 7u);
  }
}

// K <= 16: one thread per FOUR consecutive outputs of a row (the row's
// last thread takes the ragged tail), serial K per output — exactly the
// per-output order of the one-thread-per-output form this was, so the
// bits are unchanged; what changes is that the B row, D and C move as
// 16-byte vectors where the host found them aligned (flag 32 for B, 4096
// for C and D). F7 #138 step 3: the per-element form moved a LoRA site's
// 6 MB of C and D at 65 GB/s.
template <bool AT, bool BT, typename EB, bool ACC>
static inline void gemm_small(device const float* A, device const EB* B,
                              device float* C, device const float* bias,
                              device const float* cs, device const float* D,
                              uint M, uint N, uint K, uint lda, uint ldb,
                              uint ldc, float alpha, uint act, uint g,
                              bool vecB, bool vecC) {
  const uint quads = (N + 3u) / 4u;
  const uint m = g / quads, n0 = (g % quads) * 4u;
  const uint w = min(4u, N - n0);
  const bool vb = !BT && vecB && w == 4u;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint k = 0; k < K; ++k) {
    const float a = AT ? A[k * lda + m] : A[m * lda + k];
    float4 b;
    if (vb) {
      b = widen4(*(device const ::vec<EB, 4>*)(B + k * ldb + n0));
    } else {
      b = float4(0.0f);
      for (uint t = 0; t < 4u; ++t)
        if (t < w) b[t] = widen(BT ? B[(n0 + t) * ldb + k] : B[k * ldb + n0 + t]);
    }
    if (BT && cs) b *= cs[k];
    acc0 += a * b[0];
    acc1 += a * b[1];
    acc2 += a * b[2];
    acc3 += a * b[3];
  }
  float4 acc = float4(acc0, acc1, acc2, acc3);
  if (ACC) {
    for (uint t = 0; t < w; ++t) C[m * ldc + n0 + t] += alpha * acc[t];
    return;
  }
  float4 v;
  for (uint t = 0; t < 4u; ++t)
    v[t] = (!BT && cs) ? cs[min(n0 + t, N - 1u)] * acc[t] : alpha * acc[t];
  if (vecC && w == 4u) {
    if (D) v = *(device const float4*)(D + m * N + n0) + v;
    if (bias)
      for (uint t = 0; t < 4u; ++t) v[t] += bias[n0 + t];
    for (uint t = 0; t < 4u; ++t) v[t] = apply_act(v[t], act);
    *(device float4*)(C + m * ldc + n0) = v;
    return;
  }
  for (uint t = 0; t < w; ++t) {
    float x = v[t];
    if (D) x = D[m * N + n0 + t] + x;
    if (bias) x += bias[n0 + t];
    C[m * ldc + n0 + t] = apply_act(x, act);
  }
}
// N <= 16: one simdgroup per output row, the lanes striding K, the lane
// partials combined by a fixed shuffle tree (deterministic). Every lane
// keeps 16 accumulators in registers: the column index is clamped (never
// branched on) so the unrolled loop stays register-only; columns past N
// compute a harmless duplicate that is never stored.
// F7 #138 step 3: a rank-8 site keeps 8 accumulators, not 16 (half the
// loads the clamped loop issued), the NN form reads its 8-wide B row as
// two vectors where aligned, and the transposed-A form (dB = t^T @ dC:
// A[k, m] with the lanes striding k — one cache line per lane per step)
// stages A through threadgroup memory in the _rows_tg kernel below. The
// lane-to-k assignment and the shuffle tree are the same in every form,
// so every output is the same bits.
template <bool AT, bool BT, typename EB, bool ACC, uint NCAP>
static inline void gemm_rows_accumulate(device const float* A,
                                        device const EB* B,
                                        device const float* cs, uint N,
                                        uint K, uint lda, uint ldb, uint m,
                                        uint lane, bool vecB,
                                        thread float* acc) {
  const bool vb = !BT && NCAP == 8u && vecB && N == 8u;
  for (uint k = lane; k < K; k += 32u) {
    const float a = AT ? A[k * lda + m] : A[m * lda + k];
    if (vb) {
      const float4 b0 = widen4(*(device const ::vec<EB, 4>*)(B + k * ldb));
      const float4 b1 = widen4(*(device const ::vec<EB, 4>*)(B + k * ldb + 4u));
      acc[0] += a * b0[0]; acc[1] += a * b0[1];
      acc[2] += a * b0[2]; acc[3] += a * b0[3];
      acc[4] += a * b1[0]; acc[5] += a * b1[1];
      acc[6] += a * b1[2]; acc[7] += a * b1[3];
    } else {
#pragma clang loop unroll(full)
      for (uint n = 0; n < NCAP; ++n) {
        const uint nc = min(n, N - 1u);
        float b = widen(BT ? B[nc * ldb + k] : B[k * ldb + nc]);
        if (BT && cs) b *= cs[k];
        acc[n] += a * b;
      }
    }
  }
}
template <bool AT, bool BT, typename EB, bool ACC, uint NCAP>
static inline void gemm_rows_finish(device float* C,
                                    device const float* bias,
                                    device const float* cs,
                                    device const float* D, uint N, uint ldc,
                                    float alpha, uint act, uint m, uint lane,
                                    thread float* acc) {
#pragma clang loop unroll(full)
  for (uint n = 0; n < NCAP; ++n) {
    float v = acc[n];
    v += simd_shuffle_down(v, 16u);
    v += simd_shuffle_down(v, 8u);
    v += simd_shuffle_down(v, 4u);
    v += simd_shuffle_down(v, 2u);
    v += simd_shuffle_down(v, 1u);
    acc[n] = v;
  }
  if (lane != 0u) return;
  for (uint n = 0; n < N; ++n) {
    if (ACC) {
      C[m * ldc + n] += alpha * acc[n];
    } else {
      float v = (!BT && cs) ? cs[n] * acc[n] : alpha * acc[n];
      if (D) v = D[m * N + n] + v;
      if (bias) v += bias[n];
      C[m * ldc + n] = apply_act(v, act);
    }
  }
}
template <bool AT, bool BT, typename EB, bool ACC, uint NCAP>
static inline void gemm_rows_impl(device const float* A, device const EB* B,
                                  device float* C, device const float* bias,
                                  device const float* cs,
                                  device const float* D, uint M, uint N,
                                  uint K, uint lda, uint ldb, uint ldc,
                                  float alpha, uint act, uint m, uint lane,
                                  bool vecB) {
  float acc[NCAP];
#pragma clang loop unroll(full)
  for (uint n = 0; n < NCAP; ++n) acc[n] = 0.0f;
  gemm_rows_accumulate<AT, BT, EB, ACC, NCAP>(A, B, cs, N, K, lda, ldb, m,
                                              lane, vecB, acc);
  gemm_rows_finish<AT, BT, EB, ACC, NCAP>(C, bias, cs, D, N, ldc, alpha,
                                          act, m, lane, acc);
}
template <bool AT, bool BT, typename EB, bool ACC>
static inline void gemm_rows(device const float* A, device const EB* B,
                             device float* C, device const float* bias,
                             device const float* cs, device const float* D,
                             uint M, uint N, uint K, uint lda, uint ldb,
                             uint ldc, float alpha, uint act, uint m,
                             uint lane, bool vecB) {
  if (N <= 8u)
    gemm_rows_impl<AT, BT, EB, ACC, 8u>(A, B, C, bias, cs, D, M, N, K, lda,
                                        ldb, ldc, alpha, act, m, lane, vecB);
  else
    gemm_rows_impl<AT, BT, EB, ACC, 16u>(A, B, C, bias, cs, D, M, N, K, lda,
                                         ldb, ldc, alpha, act, m, lane, vecB);
}
// The staged form: a threadgroup of 8 simdgroups owns 8 consecutive rows
// and, 32 k at a time, loads the [32 k x 8 m] block of A cooperatively
// (eight lanes per 32-byte row segment instead of one cache line per
// lane) into threadgroup memory; simdgroup s then takes row m0 + s with
// lane l reading k0 + l — the lane-to-k assignment of gemm_rows, so the
// same bits. Rows past M load zeros and store nothing; every thread
// reaches every barrier.
template <bool AT, bool BT, typename EB, bool ACC, uint NCAP>
static inline void gemm_rows_tg_impl(device const float* A,
                                     device const EB* B, device float* C,
                                     device const float* bias,
                                     device const float* cs,
                                     device const float* D, uint M, uint N,
                                     uint K, uint lda, uint ldb, uint ldc,
                                     float alpha, uint act, uint m0,
                                     uint tid, uint sgid, uint lane,
                                     threadgroup float* tile) {
  const uint m = m0 + sgid;
  const bool live = m < M;
  float acc[NCAP];
#pragma clang loop unroll(full)
  for (uint n = 0; n < NCAP; ++n) acc[n] = 0.0f;
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    const uint kk = tid >> 3, mm = tid & 7u;
    const uint kt = k0 + kk, mt = m0 + mm;
    tile[kk * 8u + mm] =
        (kt < K && mt < M) ? (AT ? A[kt * lda + mt] : A[mt * lda + kt]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k = k0 + lane;
    if (live && k < K) {
      const float a = tile[lane * 8u + sgid];
#pragma clang loop unroll(full)
      for (uint n = 0; n < NCAP; ++n) {
        const uint nc = min(n, N - 1u);
        float b = widen(BT ? B[nc * ldb + k] : B[k * ldb + nc]);
        if (BT && cs) b *= cs[k];
        acc[n] += a * b;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!live) return;
  gemm_rows_finish<AT, BT, EB, ACC, NCAP>(C, bias, cs, D, N, ldc, alpha,
                                          act, m, lane, acc);
}
template <bool AT, bool BT, typename EB, bool ACC>
static inline void gemm_rows_tg(device const float* A, device const EB* B,
                                device float* C, device const float* bias,
                                device const float* cs,
                                device const float* D, uint M, uint N,
                                uint K, uint lda, uint ldb, uint ldc,
                                float alpha, uint act, uint m0, uint tid,
                                uint sgid, uint lane,
                                threadgroup float* tile) {
  if (N <= 8u)
    gemm_rows_tg_impl<AT, BT, EB, ACC, 8u>(A, B, C, bias, cs, D, M, N, K, lda,
                                           ldb, ldc, alpha, act, m0, tid,
                                           sgid, lane, tile);
  else
    gemm_rows_tg_impl<AT, BT, EB, ACC, 16u>(A, B, C, bias, cs, D, M, N, K,
                                            lda, ldb, ldc, alpha, act, m0,
                                            tid, sgid, lane, tile);
}
// The staged-B form (F7 #138, the nt_rows floor): for a transposed B — the
// adapter's dt = dC @ Bᵀ, B [N x K] with N <= 16 — a threadgroup of 8
// simdgroups owns 8 consecutive rows and, 32 k at a time, loads the
// [N x 32 k] block of B cooperatively (simdgroup s loads row s, and s + 8
// at NCAP 16, lane l column k0 + l: one coalesced line per row) into
// threadgroup memory transposed, so each lane then reads its NCAP b
// values as float4s instead of NCAP scalar loads from NCAP rows per k —
// the loads that made the unstaged form latency-bound at 512 simdgroups.
// Same lane-to-k assignment, the same products in the same order (the
// per-column scale is applied to b as it is staged, where the unstaged
// form applied it before the same multiply-add), the same shuffle tree:
// every output is the same bits as gemm_rows. Rows past M load and store
// nothing; every thread reaches every barrier.
template <bool AT, bool BT, typename EB, bool ACC, uint NCAP>
static inline void gemm_rows_tgb_impl(device const float* A,
                                      device const EB* B, device float* C,
                                      device const float* bias,
                                      device const float* cs,
                                      device const float* D, uint M, uint N,
                                      uint K, uint lda, uint ldb, uint ldc,
                                      float alpha, uint act, uint m0,
                                      uint sgid, uint lane,
                                      threadgroup float* tile) {
  const uint m = m0 + sgid;
  const bool live = m < M;
  float acc[NCAP];
#pragma clang loop unroll(full)
  for (uint n = 0; n < NCAP; ++n) acc[n] = 0.0f;
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    const uint k = k0 + lane;
#pragma clang loop unroll(full)
    for (uint r = 0; r < NCAP / 8u; ++r) {
      const uint n = sgid + 8u * r;
      const uint nc = min(n, N - 1u);  // past N: a duplicate, never stored
      float b = 0.0f;
      if (k < K) {
        b = widen(BT ? B[nc * ldb + k] : B[k * ldb + nc]);
        if (BT && cs) b *= cs[k];
      }
      tile[lane * NCAP + n] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live && k < K) {
      const float a = AT ? A[k * lda + m] : A[m * lda + k];
      const threadgroup float4* bv =
          (const threadgroup float4*)(tile + lane * NCAP);
#pragma clang loop unroll(full)
      for (uint q = 0; q < NCAP / 4u; ++q) {
        const float4 b4 = bv[q];
        acc[4u * q] += a * b4[0];
        acc[4u * q + 1u] += a * b4[1];
        acc[4u * q + 2u] += a * b4[2];
        acc[4u * q + 3u] += a * b4[3];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!live) return;
  gemm_rows_finish<AT, BT, EB, ACC, NCAP>(C, bias, cs, D, N, ldc, alpha,
                                          act, m, lane, acc);
}
template <bool AT, bool BT, typename EB, bool ACC>
static inline void gemm_rows_tgb(device const float* A, device const EB* B,
                                 device float* C, device const float* bias,
                                 device const float* cs,
                                 device const float* D, uint M, uint N,
                                 uint K, uint lda, uint ldb, uint ldc,
                                 float alpha, uint act, uint m0, uint sgid,
                                 uint lane, threadgroup float* tile) {
  if (N <= 8u)
    gemm_rows_tgb_impl<AT, BT, EB, ACC, 8u>(A, B, C, bias, cs, D, M, N, K,
                                            lda, ldb, ldc, alpha, act, m0,
                                            sgid, lane, tile);
  else
    gemm_rows_tgb_impl<AT, BT, EB, ACC, 16u>(A, B, C, bias, cs, D, M, N, K,
                                             lda, ldb, ldc, alpha, act, m0,
                                             sgid, lane, tile);
}
// M <= 16: one thread per output column, serial K, all rows in registers
// (row index clamped, as gemm_rows).
template <bool AT, bool BT, typename EB, bool ACC>
static inline void gemm_cols(device const float* A, device const EB* B,
                             device float* C, device const float* bias,
                             device const float* cs, device const float* D,
                             uint M, uint N, uint K, uint lda, uint ldb,
                             uint ldc, float alpha, uint act, uint n) {
  float acc[16];
#pragma clang loop unroll(full)
  for (uint m = 0; m < 16u; ++m) acc[m] = 0.0f;
  for (uint k = 0; k < K; ++k) {
    float b = widen(BT ? B[n * ldb + k] : B[k * ldb + n]);
    if (BT && cs) b *= cs[k];
#pragma clang loop unroll(full)
    for (uint m = 0; m < 16u; ++m) {
      const uint mc = min(m, M - 1u);
      acc[m] += (AT ? A[k * lda + mc] : A[mc * lda + k]) * b;
    }
  }
  const float bv = bias ? bias[n] : 0.0f;
  for (uint m = 0; m < M; ++m) {
    if (ACC) {
      C[m * ldc + n] += alpha * acc[m];
    } else {
      float v = (!BT && cs) ? cs[n] * acc[m] : alpha * acc[m];
      if (D) v = D[m * N + n] + v;
      C[m * ldc + n] = apply_act(v + bv, act);
    }
  }
}

// M <= 16, N below the coalescing threshold: one simdgroup per column,
// lanes striding K, the same fixed shuffle tree as gemm_rows.
template <bool AT, bool BT, typename EB, bool ACC, uint MCAP>
static inline void gemm_colsg_finish(device float* C, device const float* bias,
                                     device const float* cs,
                                     device const float* D, uint M, uint N,
                                     uint ldc, float alpha, uint act, uint n,
                                     uint lane, thread float* acc) {
#pragma clang loop unroll(full)
  for (uint m = 0; m < MCAP; ++m) {
    float v = acc[m];
    v += simd_shuffle_down(v, 16u);
    v += simd_shuffle_down(v, 8u);
    v += simd_shuffle_down(v, 4u);
    v += simd_shuffle_down(v, 2u);
    v += simd_shuffle_down(v, 1u);
    acc[m] = v;
  }
  if (lane != 0u) return;
  const float bv = bias ? bias[n] : 0.0f;
  for (uint m = 0; m < M; ++m) {
    if (ACC) {
      C[m * ldc + n] += alpha * acc[m];
    } else {
      float v = (!BT && cs) ? cs[n] * acc[m] : alpha * acc[m];
      if (D) v = D[m * N + n] + v;
      C[m * ldc + n] = apply_act(v + bv, act);
    }
  }
}
template <bool AT, bool BT, typename EB, bool ACC, uint MCAP>
static inline void gemm_colsg_impl(device const float* A, device const EB* B,
                                   device float* C, device const float* bias,
                                   device const float* cs,
                                   device const float* D, uint M, uint N,
                                   uint K, uint lda, uint ldb, uint ldc,
                                   float alpha, uint act, uint n, uint lane) {
  float acc[MCAP];
#pragma clang loop unroll(full)
  for (uint m = 0; m < MCAP; ++m) acc[m] = 0.0f;
  for (uint k = lane; k < K; k += 32u) {
    float b = widen(BT ? B[n * ldb + k] : B[k * ldb + n]);
    if (BT && cs) b *= cs[k];
#pragma clang loop unroll(full)
    for (uint m = 0; m < MCAP; ++m) {
      const uint mc = min(m, M - 1u);
      acc[m] += (AT ? A[k * lda + mc] : A[mc * lda + k]) * b;
    }
  }
  gemm_colsg_finish<AT, BT, EB, ACC, MCAP>(C, bias, cs, D, M, N, ldc, alpha,
                                           act, n, lane, acc);
}
// F7 #138 step 3: 8 accumulators at a rank-8 site (M <= 8), and the
// staged form below for the untransposed B (B[k, n] with the lanes
// striding k — one cache line per lane per step, the dA = X^T @ dt site).
template <bool AT, bool BT, typename EB, bool ACC>
static inline void gemm_colsg(device const float* A, device const EB* B,
                              device float* C, device const float* bias,
                              device const float* cs, device const float* D,
                              uint M, uint N, uint K, uint lda, uint ldb,
                              uint ldc, float alpha, uint act, uint n,
                              uint lane) {
  if (M <= 8u)
    gemm_colsg_impl<AT, BT, EB, ACC, 8u>(A, B, C, bias, cs, D, M, N, K, lda,
                                         ldb, ldc, alpha, act, n, lane);
  else
    gemm_colsg_impl<AT, BT, EB, ACC, 16u>(A, B, C, bias, cs, D, M, N, K, lda,
                                          ldb, ldc, alpha, act, n, lane);
}
// The staged form: 8 simdgroups own 8 consecutive columns and load the
// [32 k x 8 n] block of B cooperatively (a per-k scale, when B carries
// one, applied as the block is staged — before the product, as the
// unstaged form applies it); simdgroup s then takes column n0 + s with
// lane l reading k0 + l, the assignment of gemm_colsg, so the same bits.
template <bool AT, bool BT, typename EB, bool ACC, uint MCAP>
static inline void gemm_colsg_tg_impl(device const float* A,
                                      device const EB* B, device float* C,
                                      device const float* bias,
                                      device const float* cs,
                                      device const float* D, uint M, uint N,
                                      uint K, uint lda, uint ldb, uint ldc,
                                      float alpha, uint act, uint n0,
                                      uint tid, uint sgid, uint lane,
                                      threadgroup float* tile) {
  const uint n = n0 + sgid;
  const bool live = n < N;
  float acc[MCAP];
#pragma clang loop unroll(full)
  for (uint m = 0; m < MCAP; ++m) acc[m] = 0.0f;
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    const uint kk = tid >> 3, nn = tid & 7u;
    const uint kt = k0 + kk, nt = n0 + nn;
    float b = 0.0f;
    if (kt < K && nt < N) {
      b = widen(BT ? B[nt * ldb + kt] : B[kt * ldb + nt]);
      if (BT && cs) b *= cs[kt];
    }
    tile[kk * 8u + nn] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k = k0 + lane;
    if (live && k < K) {
      const float bk = tile[lane * 8u + sgid];
#pragma clang loop unroll(full)
      for (uint m = 0; m < MCAP; ++m) {
        const uint mc = min(m, M - 1u);
        acc[m] += (AT ? A[k * lda + mc] : A[mc * lda + k]) * bk;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!live) return;
  gemm_colsg_finish<AT, BT, EB, ACC, MCAP>(C, bias, cs, D, M, N, ldc, alpha,
                                           act, n, lane, acc);
}
template <bool AT, bool BT, typename EB, bool ACC>
static inline void gemm_colsg_tg(device const float* A, device const EB* B,
                                 device float* C, device const float* bias,
                                 device const float* cs,
                                 device const float* D, uint M, uint N,
                                 uint K, uint lda, uint ldb, uint ldc,
                                 float alpha, uint act, uint n0, uint tid,
                                 uint sgid, uint lane,
                                 threadgroup float* tile) {
  if (M <= 8u)
    gemm_colsg_tg_impl<AT, BT, EB, ACC, 8u>(A, B, C, bias, cs, D, M, N, K,
                                            lda, ldb, ldc, alpha, act, n0,
                                            tid, sgid, lane, tile);
  else
    gemm_colsg_tg_impl<AT, BT, EB, ACC, 16u>(A, B, C, bias, cs, D, M, N, K,
                                             lda, ldb, ldc, alpha, act, n0,
                                             tid, sgid, lane, tile);
}

// flags 128 / 256 (v17): per-column int8 scales in slot 3, for the NN / NT
// form — the NT form applies them as B widens, the NN form in the epilogue.
// flag 2048 (F7 #138, step 3): the GEMM addend D [M, N] in slot 3, summed
// into the write-back as `d + s` over the finished dot product — the bits
// of the GEMM followed by the kAddEW dispatch this used to be, without it.
#define GEMM_OPERANDS(Z, EB, BIAS_EXPR)                                       \
  RF(0) + batch_off(p, (Z), 0u),                                              \
      (device const EB*)(RBASE(1) + p.off[1]) + batch_off(p, (Z), 1u),        \
      WF(2) + batch_off(p, (Z), 2u), BIAS_EXPR,                               \
      ((p.flags & 384u) ? RF(3) : (device const float*)0),                    \
      ((p.flags & 2048u) ? RF(3) : (device const float*)0), p.m, p.n, p.k,    \
      p.lda, p.ldb, p.ldc, p.f[0], p.flags & 7u
#define GEMM_KERNELS(NAME, AT, BT, EB, ACC, BIAS_EXPR)                        \
  kernel void NAME(KSIG, device float* ws [[buffer(4)]],                      \
                   uint3 tg [[threadgroup_position_in_grid]],                 \
                   uint tid [[thread_index_in_threadgroup]],                  \
                   uint sgid [[simdgroup_index_in_threadgroup]]) {            \
    threadgroup float smem[GEMM_SMEM];                                        \
    const uint z = p.pad0 > 1u ? 0u : tg.z;                                   \
    gemm_tile<AT, BT, EB, ACC, false>(GEMM_OPERANDS(z, EB, BIAS_EXPR), (p.flags & 16u) != 0u,       \
                               (p.flags & 32u) != 0u, p.pad0, ws, smem, tg,   \
                               tid, sgid, (device const float*)0, (device const float*)0, (device float*)0, 0u, 0.0f, false, false, (threadgroup float*)0, (threadgroup float4*)0);                                    \
  }                                                                           \
  kernel void NAME##_small(KSIG, uint g [[thread_position_in_grid]]) {        \
    const uint per = p.m * ((p.n + 3u) / 4u), z = g / per;                    \
    if (z >= p.batch) return;                                                 \
    gemm_small<AT, BT, EB, ACC>(GEMM_OPERANDS(z, EB, BIAS_EXPR), g - z * per,                \
                                (p.flags & 32u) != 0u, (p.flags & 4096u) != 0u);             \
  }                                                                           \
  kernel void NAME##_rows(KSIG, uint g [[thread_position_in_grid]],           \
                          uint lane [[thread_index_in_simdgroup]]) {          \
    const uint row = g >> 5, z = row / p.m;                                   \
    if (z >= p.batch) return;                                                 \
    gemm_rows<AT, BT, EB, ACC>(GEMM_OPERANDS(z, EB, BIAS_EXPR), row - z * p.m, lane,         \
                               (p.flags & 32u) != 0u);                                       \
  }                                                                           \
  kernel void NAME##_rows_tg(KSIG, uint g [[thread_position_in_grid]],        \
                             uint tid [[thread_index_in_threadgroup]],        \
                             uint sgid [[simdgroup_index_in_threadgroup]],    \
                             uint lane [[thread_index_in_simdgroup]]) {       \
    threadgroup float tile[256];                                              \
    const uint group = g >> 8, groups_m = (p.m + 7u) / 8u;                    \
    const uint z = group / groups_m, m0 = (group % groups_m) * 8u;            \
    if (z >= p.batch) return;                                                 \
    gemm_rows_tg<AT, BT, EB, ACC>(GEMM_OPERANDS(z, EB, BIAS_EXPR), m0, tid, sgid, lane,      \
                                  tile);                                                     \
  }                                                                           \
  kernel void NAME##_rows_tgb(KSIG, uint g [[thread_position_in_grid]],       \
                              uint sgid [[simdgroup_index_in_threadgroup]],   \
                              uint lane [[thread_index_in_simdgroup]]) {      \
    threadgroup float4 tile4[128]; /* [32 lanes x 16 n] */                    \
    const uint group = g >> 8, groups_m = (p.m + 7u) / 8u;                    \
    const uint z = group / groups_m, m0 = (group % groups_m) * 8u;            \
    if (z >= p.batch) return;                                                 \
    gemm_rows_tgb<AT, BT, EB, ACC>(GEMM_OPERANDS(z, EB, BIAS_EXPR), m0, sgid, lane,          \
                                   (threadgroup float*)tile4);                               \
  }                                                                           \
  kernel void NAME##_colsg_tg(KSIG, uint g [[thread_position_in_grid]],       \
                              uint tid [[thread_index_in_threadgroup]],       \
                              uint sgid [[simdgroup_index_in_threadgroup]],   \
                              uint lane [[thread_index_in_simdgroup]]) {      \
    threadgroup float tile[256];                                              \
    const uint group = g >> 8, groups_n = (p.n + 7u) / 8u;                    \
    const uint z = group / groups_n, n0 = (group % groups_n) * 8u;            \
    if (z >= p.batch) return;                                                 \
    gemm_colsg_tg<AT, BT, EB, ACC>(GEMM_OPERANDS(z, EB, BIAS_EXPR), n0, tid, sgid, lane,     \
                                   tile);                                                    \
  }                                                                           \
  kernel void NAME##_cols(KSIG, uint g [[thread_position_in_grid]]) {         \
    const uint z = g / p.n;                                                   \
    if (z >= p.batch) return;                                                 \
    gemm_cols<AT, BT, EB, ACC>(GEMM_OPERANDS(z, EB, BIAS_EXPR), g - z * p.n);                \
  }                                                                           \
  kernel void NAME##_colsg(KSIG, uint g [[thread_position_in_grid]],          \
                           uint lane [[thread_index_in_simdgroup]]) {         \
    const uint col = g >> 5, z = col / p.n;                                   \
    if (z >= p.batch) return;                                                 \
    gemm_colsg<AT, BT, EB, ACC>(GEMM_OPERANDS(z, EB, BIAS_EXPR), col - z * p.n, lane);       \
  }

GEMM_KERNELS(k_gemm_nn, false, false, float, false, ((p.flags & 8u) ? RF(3) : (device const float*)0))
GEMM_KERNELS(k_gemm_nt, false, true, float, false, (device const float*)0)
GEMM_KERNELS(k_gemm_tn, true, false, float, false, (device const float*)0)
GEMM_KERNELS(k_gemm_acc, false, false, float, true, (device const float*)0)
GEMM_KERNELS(k_gemm_nn_q8, false, false, char, false, (device const float*)0)
GEMM_KERNELS(k_gemm_nt_q8, false, true, char, false, (device const float*)0)
GEMM_KERNELS(k_gemm_nn_bf16, false, false, ushort, false, ((p.flags & 8u) ? RF(3) : (device const float*)0))
GEMM_KERNELS(k_gemm_nt_bf16, false, true, ushort, false, (device const float*)0)
// F7 #138 step 4: the tile kernel with the low-rank epilogue, the NN forms
// a LoRA site's base product takes. The backend dispatches it for a base
// GEMM whose output the next rank-r GEMM reads as its addend
// (MetalBackend::PlanLowRank), with that instruction's operands in
// p.lr_*: one dispatch, both outputs, the bits of two.
#define GEMM_TILE_LR(NAME, EB, BIAS_EXPR)                                      \
  kernel void NAME(KSIG, device float* ws [[buffer(4)]],                      \
                   uint3 tg [[threadgroup_position_in_grid]],                 \
                   uint tid [[thread_index_in_threadgroup]],                  \
                   uint sgid [[simdgroup_index_in_threadgroup]]) {            \
    threadgroup float smem[GEMM_SMEM];                                        \
    threadgroup float lr_t[512];    /* [32 rows x 16 r] */                     \
    threadgroup float4 lr_b4[256];  /* [16 r x 16 quads of columns] */         \
    gemm_tile<false, false, EB, false, true>(                                 \
        GEMM_OPERANDS(0u, EB, BIAS_EXPR), (p.flags & 16u) != 0u,              \
        (p.flags & 32u) != 0u, 1u, ws, smem, tg, tid, sgid,                   \
        (device const float*)(ar + p.lr_off[0]),                              \
        (device const float*)(ar + p.lr_off[1]),                              \
        (device float*)(ar + p.lr_off[2]), p.lr_k, p.lr_alpha,                \
        (p.flags & 8192u) != 0u, (p.flags & 16384u) != 0u, lr_t, lr_b4);     \
  }
GEMM_TILE_LR(k_gemm_nn_lr, float, ((p.flags & 8u) ? RF(3) : (device const float*)0))
GEMM_TILE_LR(k_gemm_nn_q8_lr, char, (device const float*)0)

// --- Elementwise (one thread per element; p.n = count) ---------------------
kernel void k_add_ew(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(2)[g] = RF(0)[g] + RF(1)[g];
}
kernel void k_mul_ew(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(2)[g] = RF(0)[g] * RF(1)[g];
}
kernel void k_add_bias(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.rows * p.cols) WF(2)[g] = RF(0)[g] + RF(1)[g % p.cols];
}
kernel void k_relu_fwd(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(1)[g] = relu_expr(RF(0)[g]);
}
kernel void k_relu_bwd(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(2)[g] = RF(1)[g] <= 0.0f ? 0.0f : RF(0)[g];
}
kernel void k_gelu_fwd(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(1)[g] = gelu_expr(RF(0)[g]);
}
kernel void k_gelu_bwd(KSIG, uint g [[thread_position_in_grid]]) {
  if (g >= p.n) return;
  const float v = RF(1)[g];
  const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  const float t = tanh(u);
  const float one_minus_t2 = 1.0f - t * t;
  const float tail =
      one_minus_t2 == 0.0f
          ? 0.0f
          : 0.5f * v * one_minus_t2 *
                (0.7978845608028654f * (1.0f + 3.0f * 0.044715f * v * v));
  WF(2)[g] = RF(0)[g] * (0.5f * (1.0f + t) + tail);
}
kernel void k_silu_fwd(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(1)[g] = silu_expr(RF(0)[g]);
}
kernel void k_silu_bwd(KSIG, uint g [[thread_position_in_grid]]) {
  if (g >= p.n) return;
  const float x = RF(1)[g];
  const float s = sigmoid_expr(x);
  WF(2)[g] = RF(0)[g] * (s * (1.0f + x * (1.0f - s)));
}
kernel void k_scale(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(1)[g] = p.f[0] * RF(0)[g];
}
// The fused elementwise chain (plan v13): p.flags = the stage bytes, first
// stage low; p.f[0..1] = the scale immediates; operand slots as on the
// CPU (0 = x, 1..2 = the binary stages' tensors, 3 = out). One thread per
// element runs the stages in order, each in a statement of its own, so a
// stage's product is rounded before the next stage's add can see it — the
// values the k_scale / k_add_ew / k_mul_ew sequence would have stored.
kernel void k_fused_map(KSIG, uint g [[thread_position_in_grid]]) {
  if (g >= p.n) return;
  float run = RF(0)[g];
  for (uint s = 0; s < 4; ++s) {
    const uint stage = (p.flags >> (8u * s)) & 0xFFu;
    const uint kind = stage & 0x0Fu;
    if (kind == 0u) break;
    const uint arg = (stage >> 4u) & 0x3u;
    const bool right = (stage & 0x80u) != 0u;
    float next = run;
    if (kind == 1u) {
      const float y = (arg == 1u ? RF(1) : RF(2))[g];
      next = right ? y + run : run + y;
    } else if (kind == 2u) {
      const float y = (arg == 1u ? RF(1) : RF(2))[g];
      next = right ? y * run : run * y;
    } else if (kind == 3u) {
      next = p.f[arg] * run;
    } else if (kind == 4u) {
      next = relu_expr(run);
    } else if (kind == 5u) {
      next = gelu_expr(run);
    } else if (kind == 6u) {
      next = silu_expr(run);
    }
    run = next;
  }
  WF(3)[g] = run;
}
kernel void k_fill(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(0)[g] = p.f[0];
}
// The backend's self-test at Bind (F5 #133): one thread writes p.f[0] into
// the scratch buffer, proving a dispatch executes on this device.
kernel void k_selftest(KSIG, device float* scratch [[buffer(3)]]) {
  scratch[0] = p.f[0];
}
kernel void k_copy(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(1)[g] = RF(0)[g];
}
kernel void k_accumulate(KSIG, uint g [[thread_position_in_grid]]) {
  if (g < p.n) WF(0)[g] += RF(1)[g];
}
// The optimizer kernels honor the clip refusal flag at buffer 7 (CR1 #142
// F11): once a clip in this command buffer has seen a non-finite norm, no
// parameter-writing kernel after it writes — the CPU's abort at the first
// refused step, for a backend that executes the buffer whole.
// p.f: lr, weight_decay
kernel void k_sgd(KSIG, device const float* flag [[buffer(7)]],
                  uint g [[thread_position_in_grid]]) {
  if (g >= p.n || flag[0] != 0.0f) return;
  device float* pp = WF(0);
  pp[g] -= p.f[0] * (RF(1)[g] + p.f[1] * pp[g]);
}
// p.f: lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_bc2
kernel void k_adamw(KSIG, device const float* flag [[buffer(7)]],
                    uint g [[thread_position_in_grid]]) {
  if (g >= p.n || flag[0] != 0.0f) return;
  device float* pp = WF(0);
  device float* m = WF(2);
  device float* v = WF(3);
  const float lr = p.f[0], beta1 = p.f[1], beta2 = p.f[2], eps = p.f[3];
  const float wd = p.f[4], inv_bc1 = p.f[5], inv_bc2 = p.f[6];
  const float om_b1 = 1.0f - beta1, om_b2 = 1.0f - beta2;
  const float gi = RF(1)[g];
  const float mi = beta1 * m[g] + om_b1 * gi;
  const float vi = beta2 * v[g] + om_b2 * gi * gi;
  m[g] = mi;
  v[g] = vi;
  const float m_hat = mi * inv_bc1;
  const float v_hat = vi * inv_bc2;
  pp[g] -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * pp[g]);
}
// The fused-clip steps (plan v12): g scaled by the factor k_clip_finish
// left in scratch[256], never written back; g * s is a
// product in a statement of its own, as the CPU kernels do.
kernel void k_sgd_clip(KSIG, device float* scratch [[buffer(3)]],
                       device const float* flag [[buffer(7)]],
                       uint g [[thread_position_in_grid]]) {
  if (g >= p.n || flag[0] != 0.0f) return;
  device float* pp = WF(0);
  const float gi = RF(1)[g] * scratch[256];
  pp[g] -= p.f[0] * (gi + p.f[1] * pp[g]);
}
kernel void k_adamw_clip(KSIG, device float* scratch [[buffer(3)]],
                         device const float* flag [[buffer(7)]],
                         uint g [[thread_position_in_grid]]) {
  if (g >= p.n || flag[0] != 0.0f) return;
  device float* pp = WF(0);
  device float* m = WF(2);
  device float* v = WF(3);
  const float lr = p.f[0], beta1 = p.f[1], beta2 = p.f[2], eps = p.f[3];
  const float wd = p.f[4], inv_bc1 = p.f[5], inv_bc2 = p.f[6];
  const float om_b1 = 1.0f - beta1, om_b2 = 1.0f - beta2;
  const float gi = RF(1)[g] * scratch[256];
  const float mi = beta1 * m[g] + om_b1 * gi;
  const float vi = beta2 * v[g] + om_b2 * gi * gi;
  m[g] = mi;
  v[g] = vi;
  const float m_hat = mi * inv_bc1;
  const float v_hat = vi * inv_bc2;
  pp[g] -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * pp[g]);
}
// 8-bit moments (plan v27, S5 #192): source/plan/instruction.h's codes,
// operation for operation — the same f32 bit tables, exponent-field bit
// operations, compares, single IEEE multiplies, subtractions and one
// division on named floats, and the dither's 32-bit integer hash (the
// rounding is unbiased, not to nearest: instruction.h). One simdgroup a
// block of 256: lane l holds values l, l + 32, ...
// p.n = count, p.m = blocks, p.flags bit 0 = the fused clip's factor is in
// scratch[256]; p.f: lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_bc2;
// p.step, p.pad0 = MomentDitherKey of this step and tensor for m and for v.
// Slots: 0 p, 1 g, 2 m codes (int8), 3 v codes (uint8), 4 the scales
// (every block's m absmax, then every block's v max).
constant uint kMomentLevelBits[8] = {
    0x3f800000u, 0x3f6ac0c7u, 0x3f5744fdu, 0x3f45672au,
    0x3f3504f3u, 0x3f25fed7u, 0x3f1837f0u, 0x3f0b95c2u};
constant uint kMomentThresholdBits[8] = {
    0x3ff5257du, 0x3fe0ccdfu, 0x3fce248cu, 0x3fbd08a4u,
    0x3fad583fu, 0x3f9ef532u, 0x3f91c3d3u, 0x3f85aac3u};
static inline uint moment_mix(uint x) {
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x;
}
static inline uint moment_dither(uint key, uint index) {
  return moment_mix(key + index) >> 8;
}
static inline float moment_level_value(uint n, float scale) {
  const float octave = as_type<float>((127u - n / 8u) << 23);
  const float unit = as_type<float>(kMomentLevelBits[n % 8u]) * octave;
  return scale * unit;
}
// MomentLevel: max_level + 1 stands for the zero code (to_zero only).
static inline uint moment_level(float x, float scale, uint max_level,
                                bool to_zero, uint dither) {
  const uint bits = as_type<uint>(x / scale);
  const uint biased = (bits >> 23) & 0xFFu;
  uint n = max_level;
  if (biased != 0u) {
    const float y = as_type<float>((bits & 0x7FFFFFu) | 0x3F800000u);
    int below = 0;
    for (uint j = 0; j < 8u; ++j)
      below += y < as_type<float>(kMomentThresholdBits[j]) ? 1 : 0;
    const int level = 8 * (126 - int(biased)) + below;
    n = level < 0 ? 0u : min(uint(level), max_level);
  }
  const float at = moment_level_value(n, scale);
  float lo = at, hi = at;
  uint lo_n = n, hi_n = n;
  if (x > at) {
    if (n == 0u) return 0u;
    hi_n = n - 1u;
    hi = moment_level_value(hi_n, scale);
  } else if (x < at) {
    if (n == max_level && !to_zero) return n;
    lo_n = n + 1u;
    lo = n == max_level ? 0.0f : moment_level_value(lo_n, scale);
  } else {
    return n;
  }
  if (!(x > lo)) return lo_n;
  if (!(x < hi)) return hi_n;
  const float above = x - lo;
  const float width = hi - lo;
  const float fraction = above / width;
  const float scaled = fraction * 16777216.0f;
  const uint threshold = uint(scaled);
  return dither < threshold ? hi_n : lo_n;
}
static inline float moment_value_m(char q, float amax) {
  if (q == 0) return 0.0f;
  const int magnitude = q < 0 ? -int(q) : int(q);
  const uint n = magnitude > 127 ? 0u : 127u - uint(magnitude);
  const float value = moment_level_value(n, amax);
  return q < 0 ? -value : value;
}
static inline float moment_value_v(uint q, float vmax) {
  if (q == 0u) return 0.0f;
  return moment_level_value(255u - q, vmax);
}
static inline char moment_code_m(float m, float amax, uint dither) {
  if (m == 0.0f) return char(0);
  const uint n = moment_level(abs(m), amax, 126u, true, dither);
  const int q = 127 - int(n);
  return char(m < 0.0f ? -q : q);
}
static inline uchar moment_code_v(float v, float vmax, uint dither) {
  if (!(v > 0.0f)) return uchar(0);
  return uchar(255u - moment_level(v, vmax, 254u, false, dither));
}
// Proves every new moment of the block finite and its stored scales finite
// and non-negative; writes nothing but the refusal flag (2: a moment, which
// Flush reports in the CPU's words), and never over a clip's 1.
kernel void k_adamw8_check(KSIG, device float* scratch [[buffer(3)]],
                           device float* flag [[buffer(7)]],
                           uint t [[thread_position_in_grid]]) {
  const uint b = t / 32u, lane = t % 32u;
  if (b >= p.m) return;
  device const float* sc = RF(4);
  device const char* m8 = (device const char*)(ar + p.off[2]);
  device const uchar* v8 = (device const uchar*)(ar + p.off[3]);
  const float ms = sc[b], vs = sc[p.m + b];
  bool ok = isfinite(ms) && isfinite(vs) && ms >= 0.0f && vs >= 0.0f;
  const float s = (p.flags & 1u) ? scratch[256] : 1.0f;
  const float om_b1 = 1.0f - p.f[1], om_b2 = 1.0f - p.f[2];
  for (uint k = 0; k < 8u; ++k) {
    const uint i = b * 256u + lane + 32u * k;
    if (i >= p.n) break;
    const float gi = RF(1)[i] * s;
    const float m0 = moment_value_m(m8[i], ms);
    const float v0 = moment_value_v(v8[i], vs);
    const float mi = p.f[1] * m0 + om_b1 * gi;
    const float vi = p.f[2] * v0 + om_b2 * gi * gi;
    ok = ok && isfinite(mi) && isfinite(vi);
  }
  if (!simd_all(ok) && lane == 0u && flag[0] == 0.0f) flag[0] = 2.0f;
}
kernel void k_adamw8(KSIG, device float* scratch [[buffer(3)]],
                     device const float* flag [[buffer(7)]],
                     uint t [[thread_position_in_grid]]) {
  const uint b = t / 32u, lane = t % 32u;
  if (b >= p.m || flag[0] != 0.0f) return;
  device float* pp = WF(0);
  device float* sc = WF(4);
  device char* m8 = (device char*)(ar + p.off[2]);
  device uchar* v8 = (device uchar*)(ar + p.off[3]);
  const float lr = p.f[0], beta1 = p.f[1], beta2 = p.f[2], eps = p.f[3];
  const float wd = p.f[4], inv_bc1 = p.f[5], inv_bc2 = p.f[6];
  const float om_b1 = 1.0f - beta1, om_b2 = 1.0f - beta2;
  const float s = (p.flags & 1u) ? scratch[256] : 1.0f;
  const float ms = sc[b];
  const float vs = sc[p.m + b];
  float mloc[8], vloc[8];
  float amax_m = 0.0f, max_v = 0.0f;
  for (uint k = 0; k < 8u; ++k) {
    const uint i = b * 256u + lane + 32u * k;
    if (i >= p.n) break;
    const float gi = RF(1)[i] * s;
    const float m0 = moment_value_m(m8[i], ms);
    const float v0 = moment_value_v(v8[i], vs);
    const float mi = beta1 * m0 + om_b1 * gi;
    const float vi = beta2 * v0 + om_b2 * gi * gi;
    mloc[k] = mi;
    vloc[k] = vi;
    amax_m = max(amax_m, abs(mi));
    max_v = max(max_v, vi);
    const float m_hat = mi * inv_bc1;
    const float v_hat = vi * inv_bc2;
    pp[i] -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * pp[i]);
  }
  // Every lane has read its codes and the block's scales above.
  amax_m = simd_max(amax_m);
  max_v = simd_max(max_v);
  // kMomentScaleFloor, 2^-80, as its bits.
  const float floor_v = as_type<float>(0x17800000u);
  const bool m_zero = amax_m < floor_v, v_zero = max_v < floor_v;
  for (uint k = 0; k < 8u; ++k) {
    const uint i = b * 256u + lane + 32u * k;
    if (i >= p.n) break;
    m8[i] = m_zero ? char(0)
                   : moment_code_m(mloc[k], amax_m, moment_dither(p.step, i));
    v8[i] = v_zero ? uchar(0)
                   : moment_code_v(vloc[k], max_v, moment_dither(p.pad0, i));
  }
  if (lane == 0u) {
    sc[b] = m_zero ? 0.0f : amax_m;
    sc[p.m + b] = v_zero ? 0.0f : max_v;
  }
}

// --- Row / column reductions (one thread per row or column) ----------------
kernel void k_reduce_rows(KSIG, uint c [[thread_position_in_grid]]) {
  if (c >= p.cols) return;
  device const float* dy = RF(0);
  float acc = 0.0f;
  for (uint r = 0; r < p.rows; ++r) acc += dy[r * p.cols + c];
  WF(1)[c] = acc;
}
// The normalization family: one simdgroup per row, columns strided by
// lane, every row reduction a fixed shuffle tree (deterministic).
static inline float simd_sum_tree(float v) {
  v += simd_shuffle_xor(v, 16u);
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}
// A sum that keeps what f32 drops. A running f32 sum near 2^k loses every
// term below 2^(k-25), and a language-model head's tail is tens of
// thousands of them: the lane that held a row's largest exponential lost
// the rest of its tail, so the row's sum read low — about 4e-6 at 49,152
// classes and 1e-5 to 2e-5 at 151,936 (measured 2026-12-15), every
// probability high by that fraction and the loss low by it, where the CPU
// sums in f64.
// comp_add keeps each addition's rounding error beside the sum (Neumaier's
// form, exact whichever operand is the larger; the terms are never
// negative), and simd_sum_tree_comp carries the errors through the shuffle
// tree with a TwoSum a level — exact for either order of its operands, so
// both lanes of a pair hold the same two values. The library compiles with
// precise math: none of it is simplified away.
struct comp_sum {
  float s;
  float c;
};
static inline comp_sum comp_add(comp_sum a, float e) {
  const float t = a.s + e;
  a.c += (a.s >= e) ? (a.s - t) + e : (e - t) + a.s;
  a.s = t;
  return a;
}
static inline float simd_sum_tree_comp(comp_sum a) {
  for (ushort mask = 16; mask != 0; mask >>= 1) {
    const float o = simd_shuffle_xor(a.s, mask);
    const float t = a.s + o;
    const float v = t - a.s;
    const float err = (a.s - (t - v)) + (o - v);
    a.c = (a.c + simd_shuffle_xor(a.c, mask)) + err;
    a.s = t;
  }
  return a.s + a.c;
}
kernel void k_layernorm_fwd(KSIG, uint g [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint r = g >> 5;
  if (r >= p.rows) return;
  const uint cols = p.cols;
  device const float* x = RF(0) + (ulong)r * cols;
  device const float* gamma = RF(1);
  device const float* beta = RF(2);
  device float* y = WF(3) + (ulong)r * cols;
  float sum = 0.0f;
  for (uint c = lane; c < cols; c += 32u) sum += x[c];
  const float mu = simd_sum_tree(sum) / (float)cols;
  float var = 0.0f;
  for (uint c = lane; c < cols; c += 32u) {
    const float d = x[c] - mu;
    var += d * d;
  }
  const float rs = 1.0f / sqrt(simd_sum_tree(var) / (float)cols + p.f[0]);
  if (lane == 0u) {
    WF(4)[r] = mu;
    WF(5)[r] = rs;
  }
  for (uint c = lane; c < cols; c += 32u)
    y[c] = (x[c] - mu) * rs * gamma[c] + beta[c];
}
kernel void k_layernorm_bwd(KSIG, uint g [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint r = g >> 5;
  if (r >= p.rows) return;
  const uint cols = p.cols;
  device const float* dy = RF(0) + (ulong)r * cols;
  device const float* x = RF(1) + (ulong)r * cols;
  device const float* gamma = RF(2);
  device float* dx = WF(3) + (ulong)r * cols;
  const float mu = RF(4)[r], rs = RF(5)[r];
  const float inv_d = 1.0f / (float)cols;
  float sum_g = 0.0f, sum_gx = 0.0f;
  for (uint c = lane; c < cols; c += 32u) {
    const float xhat = (x[c] - mu) * rs;
    const float gg = dy[c] * gamma[c];
    sum_g += gg;
    sum_gx += gg * xhat;
  }
  const float mg = simd_sum_tree(sum_g) * inv_d;
  const float mgx = simd_sum_tree(sum_gx) * inv_d;
  for (uint c = lane; c < cols; c += 32u) {
    const float xhat = (x[c] - mu) * rs;
    const float gg = dy[c] * gamma[c];
    dx[c] = rs * (gg - mg - xhat * mgx);
  }
}
kernel void k_rmsnorm_fwd(KSIG, uint g [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint r = g >> 5;
  if (r >= p.rows) return;
  const uint cols = p.cols;
  device const float* x = RF(0) + (ulong)r * cols;
  device const float* gamma = RF(1);
  device float* y = WF(2) + (ulong)r * cols;
  float ss = 0.0f;
  for (uint c = lane; c < cols; c += 32u) ss += x[c] * x[c];
  const float rs = 1.0f / sqrt(simd_sum_tree(ss) / (float)cols + p.f[0]);
  if (lane == 0u) WF(3)[r] = rs;
  for (uint c = lane; c < cols; c += 32u) y[c] = x[c] * rs * gamma[c];
}
kernel void k_rmsnorm_bwd(KSIG, uint g [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint r = g >> 5;
  if (r >= p.rows) return;
  const uint cols = p.cols;
  device const float* dy = RF(0) + (ulong)r * cols;
  device const float* x = RF(1) + (ulong)r * cols;
  device const float* gamma = RF(2);
  device float* dx = WF(3) + (ulong)r * cols;
  const float rs = RF(4)[r];
  const float inv_d = 1.0f / (float)cols;
  float sum_gx = 0.0f;
  for (uint c = lane; c < cols; c += 32u) sum_gx += (dy[c] * gamma[c]) * x[c];
  const float mgx = simd_sum_tree(sum_gx) * inv_d;
  for (uint c = lane; c < cols; c += 32u)
    dx[c] = rs * (dy[c] * gamma[c] - x[c] * rs * rs * mgx);
}

// --- ClipNorm: the CPU's chunk geometry, partials combined in chunk order --
// p.n = count, p.k = chunk grain, p.m = chunk count, p.f[0] = max_norm.
// scratch[c] holds chunk c's partial; scratch[256] the resulting scale;
// buffer 7 is the refusal flag (CR1 #142 F11): one float, its own buffer
// so no kernel that grows or fills the scratch can touch it, raised by
// k_clip_finish on a non-finite norm, honored by every kernel below and
// by the optimizer steps, read and cleared by the host at Flush.
kernel void k_clip_partials(KSIG, device float* scratch [[buffer(3)]],
                            uint c [[thread_position_in_grid]]) {
  if (c >= p.m) return;
  device const float* g = RF(0);
  const uint b = c * p.k;
  const uint e = min(b + p.k, p.n);
  float sq = 0.0f;
  for (uint i = b; i < e; ++i) sq += g[i] * g[i];
  scratch[c] = sq;
}
kernel void k_clip_finish(KSIG, device float* scratch [[buffer(3)]],
                          device float* flag [[buffer(7)]],
                          uint t [[thread_position_in_grid]]) {
  if (t != 0) return;
  float sq = 0.0f;
  for (uint c = 0; c < p.m; ++c) sq += scratch[c];
  const float norm = sqrt(sq);
  // A non-finite norm raises the refusal flag (sticky for the command
  // buffer; the host clears it) and leaves the scale at 1: the kernels
  // that consume it skip their writes, and Flush reports the refusal in
  // the CPU's words. The library is compiled with precise math, so
  // isfinite is exact here.
  if (!isfinite(norm)) {
    flag[0] = 1.0f;
    scratch[256] = 1.0f;
    return;
  }
  scratch[256] = (norm <= p.f[0] || norm == 0.0f) ? 1.0f : p.f[0] / norm;
}
// The global clip (#190, plan v24). k_sqnorm_finish folds k_clip_partials'
// chunk sums (in chunk order) into the one-float slot in ref slot 1;
// k_clip_global_scale turns that slot into the factor k_clip_apply uses,
// raising the refusal flag on a non-finite norm as k_clip_finish does.
kernel void k_sqnorm_finish(KSIG, device float* scratch [[buffer(3)]],
                            uint t [[thread_position_in_grid]]) {
  if (t != 0) return;
  float sq = 0.0f;
  for (uint c = 0; c < p.m; ++c) sq += scratch[c];
  WF(1)[0] += sq;
}
kernel void k_clip_global_scale(KSIG, device float* scratch [[buffer(3)]],
                                device float* flag [[buffer(7)]],
                                uint t [[thread_position_in_grid]]) {
  if (t != 0) return;
  const float norm = sqrt(RF(1)[0]);
  if (!isfinite(norm)) {
    flag[0] = 1.0f;
    scratch[256] = 1.0f;
    return;
  }
  scratch[256] = (norm <= p.f[0] || norm == 0.0f) ? 1.0f : p.f[0] / norm;
}
kernel void k_clip_apply(KSIG, device float* scratch [[buffer(3)]],
                         device const float* flag [[buffer(7)]],
                         uint g [[thread_position_in_grid]]) {
  if (g < p.n && flag[0] == 0.0f) WF(0)[g] *= scratch[256];
}

// --- Transformer family --------------------------------------------------
// The RoPE angle table (plan v12; on the GPU since F8 #139): one thread per
// position s running the rotation kernels' own recurrence through the same
// cos / sin, so a rotation that reads the table computes the bits of one
// that recomputes its angles. p.S = S, p.D = d, p.f[0] = base^(-2/d).
// Until F8 it was built on the CPU — the last CPU-resident instruction of
// a SmolLM-shaped train program, written into a transient the GPU had just
// used, so the backend flushed and waited there every step.
kernel void k_rope_table(KSIG, uint s [[thread_position_in_grid]]) {
  if (s >= p.S) return;
  const uint pairs = p.D / 2u;  // `half` is a type name in MSL
  device float* row = WF(0) + s * pairs * 2u;
  float freq = 1.0f;
  for (uint c = 0; c < pairs; ++c) {
    const float theta = (float)s * freq;
    row[2u * c] = cos(theta);
    row[2u * c + 1u] = sin(theta);
    freq *= p.f[0];
  }
}
// One thread per (b, s, h) unit; p.f[0] = base^(-2/d), the recurrence step.
// flag 1: slot 2 names the angle table, read instead of recomputed.
kernel void k_rope_fwd(KSIG, uint u [[thread_position_in_grid]]) {
  const uint B = p.B, S = p.S, H = p.H, d = p.D;
  if (u >= B * S * H) return;
  const uint D = H * d;
  const uint s = (u / H) % S;
  device const float* xr = RF(0) + (u / H) * D + (u % H) * d;
  device float* yr = WF(1) + (u / H) * D + (u % H) * d;
  device const float* row =
      (p.flags & 1u) ? RF(2) + s * (d / 2u) * 2u : (device const float*)0;
  float freq = 1.0f;
  for (uint c = 0; c + 1 < d; c += 2) {
    float cs, sn;
    if (row) {
      cs = row[c];  // pair c/2 lives at [c, c + 1]
      sn = row[c + 1];
    } else {
      const float theta = (float)s * freq;
      cs = cos(theta);
      sn = sin(theta);
      freq *= p.f[0];
    }
    const float a = xr[c], b2 = xr[c + 1];
    yr[c] = a * cs - b2 * sn;
    yr[c + 1] = a * sn + b2 * cs;
  }
}
kernel void k_rope_bwd(KSIG, uint u [[thread_position_in_grid]]) {
  const uint B = p.B, S = p.S, H = p.H, d = p.D;
  if (u >= B * S * H) return;
  const uint D = H * d;
  const uint s = (u / H) % S;
  device const float* gr = RF(0) + (u / H) * D + (u % H) * d;
  device float* dr = WF(1) + (u / H) * D + (u % H) * d;
  device const float* row =
      (p.flags & 1u) ? RF(2) + s * (d / 2u) * 2u : (device const float*)0;
  float freq = 1.0f;
  for (uint c = 0; c + 1 < d; c += 2) {
    float cs, sn;
    if (row) {
      cs = row[c];
      sn = row[c + 1];
    } else {
      const float theta = (float)s * freq;
      cs = cos(theta);
      sn = sin(theta);
      freq *= p.f[0];
    }
    const float a = gr[c], b2 = gr[c + 1];
    dr[c] = a * cs + b2 * sn;
    dr[c + 1] = -a * sn + b2 * cs;
  }
}
// The embedding gather (plan v7; on the GPU since F8 #139): one thread per
// output element, out[t, :] = table[tokens[t], :]. p.rows = T, p.cols = D,
// p.k = V. A token outside the table is a feeder-contract violation the
// runtime bound refuses before anything executes; here it leaves its row
// unwritten rather than reading past the table.
kernel void k_embed_fwd(KSIG, uint g [[thread_position_in_grid]]) {
  if (g >= p.rows * p.cols) return;
  const uint t = g / p.cols, j = g % p.cols;
  const int tok = RI(0)[t];
  if (tok < 0 || (uint)tok >= p.k) return;
  WF(2)[g] = RF(1)[(ulong)tok * p.cols + j];
}
// Causal row softmax over the scores the QK^T GEMM left in the P cache:
// one simdgroup per row (b, h, i), four columns per lane when S = 128,
// max and sum by fixed shuffle trees (deterministic), masked columns
// j > i written as exact zeros — the layout AttnFwd's CPU kernel leaves.
// p.rows = B*H*S, p.cols = S.
// The segment mask (#191, plan v25): with p.flags bit 0, ref slot 1 holds
// the i32 document start of every token position, and keys before row i's
// start are written as exact zeros like the causal ones (p.H = heads).
kernel void k_attn_softmax(KSIG, uint g [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint r = g >> 5;
  if (r >= p.rows) return;
  const uint S = p.cols, i = r % S;
  device float* row = WF(0) + (ulong)r * S;
  uint j0 = 0u;
  if (p.flags & 1u) {
    const uint b = r / (p.H * S);
    // Clamped into [0, i] as the CPU kernel clamps (review 2026-11-16 D1).
    const int s0 = ((device const int*)(RBASE(1) + p.off[1]))[(ulong)b * S + i];
    j0 = s0 <= 0 ? 0u : min((uint)s0, i);
  }
  for (uint j = lane; j < j0; j += 32u) row[j] = 0.0f;
  float m = -INFINITY;
  for (uint j = j0 + lane; j <= i; j += 32u) m = max(m, row[j]);
  m = max(m, simd_shuffle_xor(m, 16u));
  m = max(m, simd_shuffle_xor(m, 8u));
  m = max(m, simd_shuffle_xor(m, 4u));
  m = max(m, simd_shuffle_xor(m, 2u));
  m = max(m, simd_shuffle_xor(m, 1u));
  float sum = 0.0f;
  for (uint j = j0 + lane; j <= i; j += 32u) {
    const float e = exp(row[j] - m);
    row[j] = e;
    sum += e;
  }
  sum += simd_shuffle_xor(sum, 16u);
  sum += simd_shuffle_xor(sum, 8u);
  sum += simd_shuffle_xor(sum, 4u);
  sum += simd_shuffle_xor(sum, 2u);
  sum += simd_shuffle_xor(sum, 1u);
  const float inv = 1.0f / sum;
  for (uint j = j0 + lane; j <= i; j += 32u) row[j] *= inv;
  for (uint j = i + 1u + lane; j < S; j += 32u) row[j] = 0.0f;
}
// One thread per window: the document start of every position (#191).
// p.B = windows, p.S = positions, p.k = the EOS id.
kernel void k_segment_starts(KSIG, uint b [[thread_position_in_grid]]) {
  if (b >= p.B) return;
  device const int* tok = (device const int*)(RBASE(0) + p.off[0]);
  device int* starts = (device int*)(ar + p.off[1]);
  int start = 0;
  for (uint t = 0; t < p.S; ++t) {
    starts[(ulong)b * p.S + t] = start;
    if (tok[(ulong)b * p.S + t] == (int)p.k) start = (int)(t + 1u);
  }
}
// dS = P * (dP - rowsum(dP * P)): one simdgroup per row, fixed shuffle
// tree for the rowsum. Masked entries carry p == 0, so their dS is 0.
kernel void k_softmax_rows_bwd(KSIG, uint g [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint r = g >> 5;
  if (r >= p.rows) return;
  const uint cols = p.cols;
  device const float* pr = RF(0) + (ulong)r * cols;
  device const float* dpr = RF(1) + (ulong)r * cols;
  device float* dsr = WF(2) + (ulong)r * cols;
  float dot = 0.0f;
  for (uint c = lane; c < cols; c += 32u) dot += dpr[c] * pr[c];
  dot += simd_shuffle_xor(dot, 16u);
  dot += simd_shuffle_xor(dot, 8u);
  dot += simd_shuffle_xor(dot, 4u);
  dot += simd_shuffle_xor(dot, 2u);
  dot += simd_shuffle_xor(dot, 1u);
  for (uint c = lane; c < cols; c += 32u) dsr[c] = pr[c] * (dpr[c] - dot);
}
// --- Tiled attention (plan v15; on the GPU since F3 #131) -------------------
// One simdgroup per unit — a query row (b, h, i) for the forward and dQ, a
// key row (b, h, j) for dK and dV: the CPU kernels' units, each writing
// only what it owns. No S x S matrix and no threadgroup memory either: a
// unit's probabilities are recomputed from Q, K and the stats row on
// every pass that needs them (the forward's three, dQ's two) rather than
// kept, so every simdgroup is resident at once at any S. The lanes stride
// the OTHER row index (j for a query row, i for a key row), each lane
// accumulating its share of the unit's d outputs in registers, and the
// shares are combined by the xor butterfly (every lane the same sum, in
// the same order), 64 columns at a time, every 64-wide register loop
// fully unrolled (left rolled, the accumulator array is indexed
// dynamically and spills to private memory, and the kernel runs at memory
// speed instead of register speed). The expressions are the CPU
// kernels': s = dot / sqrt(d), p = exp(s - m) * (1 / l), ds = p * (dp -
// delta), g = ds / sqrt(d); the summation orders are this backend's own
// (lane partials in lane order, then the tree), fixed, so a dispatch is
// bitwise run-to-run and agrees with the CPU — double-accumulated dots
// and sums, serial j — at tolerance like every kernel here.
static inline float simd_xor_sum(float v) {
  v += simd_shuffle_xor(v, 16u);
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}
// The row dot product, the elements in order; with flag 1 (the host saw
// every row 16-byte aligned and d a multiple of 4) the rows are read as
// float4 — the same products summed in the same order, a quarter of the
// memory transactions.
static inline float row_dot(device const float* a, device const float* b,
                            uint d, bool vec) {
  float dot = 0.0f;
  if (vec) {
    for (uint c = 0; c < d; c += 4u) {
      const float4 x = *(device const float4*)(a + c);
      const float4 y = *(device const float4*)(b + c);
      dot += x[0] * y[0];
      dot += x[1] * y[1];
      dot += x[2] * y[2];
      dot += x[3] * y[3];
    }
  } else {
    for (uint c = 0; c < d; ++c) dot += a[c] * b[c];
  }
  return dot;
}
// acc[t] += s * row[t] over a 64-column block, as vectors when aligned.
static inline void row_axpy64(thread float* acc, float s, device const float* row,
                              uint c0, uint d, bool vec) {
  if (vec && c0 + 64u <= d) {
#pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; t += 4u) {
      const float4 r = *(device const float4*)(row + t);
      acc[t] += s * r[0];
      acc[t + 1u] += s * r[1];
      acc[t + 2u] += s * r[2];
      acc[t + 3u] += s * r[3];
    }
    return;
  }
#pragma clang loop unroll(full)
  for (uint t = 0; t < 64u; ++t)
    if (c0 + t < d) acc[t] += s * row[t];
}
// The segment mask on the tiled family (#191 step 2, plan v26), all twelve
// kernels below. A forward kernel given p.flags bit 1 reads the i32
// document start of every token position through ref slot 5 (the slot the
// backward keeps its result in; a forward has none), skips the keys before
// the row's start as it skips the causal ones, and leaves the CLAMPED start
// in the stats row's fourth float; a backward kernel reads it back from
// there — 0 from a forward without the mask, so nothing is skipped and an
// unmasked dispatch sums what it always summed, in the order it always
// did. Both conversions clamp into [0, i] first (the CPU kernels' rule:
// no value read from the arena is a bound or an index unchecked; the float
// is clamped in the float domain, NaN to 0, before it is converted).
// Skipping is a per-thread predicate inside the loops that already carry
// the causal one; every threadgroup barrier stays in uniform control flow.
static inline uint seg_start_i(int s0, uint i) {
  return s0 <= 0 ? 0u : min((uint)s0, i);
}
static inline uint seg_start_f(float f, uint i) {
  if (!(f > 0.0f)) return 0u;  // NaN, negatives, zero
  return f >= (float)i ? i : (uint)f;
}
// The first key index >= j0 a lane striding by 32 from `lane` visits: the
// lane's own sequence with its masked head dropped, order unchanged.
static inline uint lane_from(uint lane, uint j0) {
  return j0 > lane ? lane + ((j0 - lane + 31u) / 32u) * 32u : lane;
}
#define TILED_FWD_START(b, i, live)                                         \
  (((p.flags & 2u) != 0u && (live))                                         \
       ? seg_start_i(((device const int*)(RBASE(5) + p.off[5]))[(ulong)(b) * p.S + (i)], (i)) \
       : 0u)
// p.B, p.S, p.H, p.D = d; p.f[0] = 1 / sqrt(d). Slots: 0 q, 1 k, 2 v,
// 3 o (forward) / dO (backward), 4 stats [B*H*S, 4], 5 the backward's
// result (the forward's starts, with flag bit 1). The grid is one
// simdgroup per unit.
kernel void k_attn_fwd_tiled(KSIG, uint g [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint B = p.B, S = p.S, H = p.H, d = p.D, D = H * d;
  const uint u = g >> 5;
  if (u >= B * H * S) return;
  const uint b = u / (H * S), rem = u % (H * S), h = rem / S, i = rem % S;
  device const float* q = RF(0) + (b * S + i) * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* vbase = RF(2) + b * S * D + h * d;
  device float* o = WF(3) + (b * S + i) * D + h * d;
  device float* st = WF(4) + u * 4u;
  const float inv_sqrt_d = p.f[0];
  const bool vec = (p.flags & 1u) != 0u;
  const uint j0 = TILED_FWD_START(b, i, true);
  const uint jl = lane_from(lane, j0);
  float lmax = -INFINITY;
  for (uint j = jl; j <= i; j += 32u)
    lmax = max(lmax, row_dot(q, kbase + j * D, d, vec) * inv_sqrt_d);
  const float m = simd_max(lmax);
  float lsum = 0.0f;
  for (uint j = jl; j <= i; j += 32u)
    lsum += exp(row_dot(q, kbase + j * D, d, vec) * inv_sqrt_d - m);
  const float inv = 1.0f / simd_xor_sum(lsum);
  for (uint c0 = 0; c0 < d; c0 += 64u) {
    float acc[64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; ++t) acc[t] = 0.0f;
    for (uint j = jl; j <= i; j += 32u) {
      const float pj = exp(row_dot(q, kbase + j * D, d, vec) * inv_sqrt_d - m) * inv;
      device const float* vj = vbase + j * D + c0;
      row_axpy64(acc, pj, vj, c0, d, vec);
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; ++t) {
      const float v = simd_xor_sum(acc[t]);
      if (lane == 0u && c0 + t < d) o[c0 + t] = v;
    }
  }
  if (lane == 0u) {
    st[0] = m;
    st[1] = inv;
    st[2] = 0.0f;
    st[3] = (float)j0;
  }
}
kernel void k_attn_dq_tiled(KSIG, uint g [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint B = p.B, S = p.S, H = p.H, d = p.D, D = H * d;
  const uint u = g >> 5;
  if (u >= B * H * S) return;
  const uint b = u / (H * S), rem = u % (H * S), h = rem / S, i = rem % S;
  device const float* q = RF(0) + (b * S + i) * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* vbase = RF(2) + b * S * D + h * d;
  device const float* dout = RF(3) + (b * S + i) * D + h * d;
  device float* st = WF(4) + u * 4u;
  device float* dq = WF(5) + (b * S + i) * D + h * d;
  const float inv_sqrt_d = p.f[0];
  const bool vec = (p.flags & 1u) != 0u;
  const float m = st[0], inv = st[1];
  const uint jl = lane_from(lane, seg_start_f(st[3], i));
  float ldot = 0.0f;
  for (uint j = jl; j <= i; j += 32u) {
    const float pj = exp(row_dot(q, kbase + j * D, d, vec) * inv_sqrt_d - m) * inv;
    const float dp = row_dot(dout, vbase + j * D, d, vec);
    ldot += dp * pj;
  }
  const float delta = simd_xor_sum(ldot);
  for (uint c0 = 0; c0 < d; c0 += 64u) {
    float acc[64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; ++t) acc[t] = 0.0f;
    for (uint j = jl; j <= i; j += 32u) {
      const float pj = exp(row_dot(q, kbase + j * D, d, vec) * inv_sqrt_d - m) * inv;
      const float dp = row_dot(dout, vbase + j * D, d, vec);
      const float ds = pj * (dp - delta);
      const float gg = ds * inv_sqrt_d;
      device const float* kj = kbase + j * D + c0;
      row_axpy64(acc, gg, kj, c0, d, vec);
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; ++t) {
      const float v = simd_xor_sum(acc[t]);
      if (lane == 0u && c0 + t < d) dq[c0 + t] = v;
    }
  }
  if (lane == 0u) st[2] = delta;
}
// dK and dV: a key row j, the lanes striding the query rows i >= j.
kernel void k_attn_dk_tiled(KSIG, uint g [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint B = p.B, S = p.S, H = p.H, d = p.D, D = H * d;
  const uint u = g >> 5;
  if (u >= B * H * S) return;
  const uint b = u / (H * S), rem = u % (H * S), h = rem / S, j = rem % S;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kj = RF(1) + (b * S + j) * D + h * d;
  device const float* vj = RF(2) + (b * S + j) * D + h * d;
  device const float* dobase = RF(3) + b * S * D + h * d;
  device const float* stats = RF(4) + (b * H + h) * S * 4u;
  device float* dk = WF(5) + (b * S + j) * D + h * d;
  const float inv_sqrt_d = p.f[0];
  const bool vec = (p.flags & 1u) != 0u;
  for (uint c0 = 0; c0 < d; c0 += 64u) {
    float acc[64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; ++t) acc[t] = 0.0f;
    for (uint i = j + lane; i < S; i += 32u) {
      device const float* qi = qbase + i * D;
      device const float* doi = dobase + i * D;
      device const float* st = stats + i * 4u;
      if (j < seg_start_f(st[3], i)) continue;  // row i's document starts later
      const float pij = exp(row_dot(qi, kj, d, vec) * inv_sqrt_d - st[0]) * st[1];
      const float ds = pij * (row_dot(doi, vj, d, vec) - st[2]);
      const float gg = ds * inv_sqrt_d;
      row_axpy64(acc, gg, qi + c0, c0, d, vec);
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; ++t) {
      const float v = simd_xor_sum(acc[t]);
      if (lane == 0u && c0 + t < d) dk[c0 + t] = v;
    }
  }
}
kernel void k_attn_dv_tiled(KSIG, uint g [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint B = p.B, S = p.S, H = p.H, d = p.D, D = H * d;
  const uint u = g >> 5;
  if (u >= B * H * S) return;
  const uint b = u / (H * S), rem = u % (H * S), h = rem / S, j = rem % S;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kj = RF(1) + (b * S + j) * D + h * d;
  device const float* dobase = RF(3) + b * S * D + h * d;
  device const float* stats = RF(4) + (b * H + h) * S * 4u;
  device float* dv = WF(5) + (b * S + j) * D + h * d;
  const float inv_sqrt_d = p.f[0];
  const bool vec = (p.flags & 1u) != 0u;
  for (uint c0 = 0; c0 < d; c0 += 64u) {
    float acc[64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; ++t) acc[t] = 0.0f;
    for (uint i = j + lane; i < S; i += 32u) {
      device const float* qi = qbase + i * D;
      device const float* doi = dobase + i * D;
      device const float* st = stats + i * 4u;
      if (j < seg_start_f(st[3], i)) continue;
      const float pij = exp(row_dot(qi, kj, d, vec) * inv_sqrt_d - st[0]) * st[1];
      row_axpy64(acc, pij, doi + c0, c0, d, vec);
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 64u; ++t) {
      const float v = simd_xor_sum(acc[t]);
      if (lane == 0u && c0 + t < d) dv[c0 + t] = v;
    }
  }
}

// --- Tiled attention, the blocked form (F3 #131 step 2, head width <= 64) --
// A threadgroup of 128 threads owns 128 consecutive query rows (forward,
// dQ) or key rows (dK, dV) of one (b, h); the other operand's rows come
// through threadgroup memory 32 at a time, loaded cooperatively once per
// block and read by every thread, so a row of K is fetched once per 128
// query rows instead of once per query row — the per-row kernels above
// streamed it from L2 once per row, ~14 GB per kernel at S = 2048. One
// thread per row, serial over the other index, nothing reduced across
// lanes: every output is summed in the CPU kernels' own order (serial j
// for a query row, serial i for a key row) with the CPU kernels'
// expressions, and the only difference from the reference is the f32
// dot in place of the double. Bitwise run-to-run on its device. The
// head's own row lives in registers (64 floats, zero past d); the
// accumulators are kept 32 columns at a time, so the pass over the
// blocks runs once per column half.
#define ATT_BLK 32u
#define ATT_ROWS 128u
#define ATT_D 64u
// Thread t of 128 loads 16 consecutive floats of row (t / 4) of a 32-row
// block whose rows are `D` floats apart in memory and `d` wide (zero
// past d, so a narrower head reads as a 64-wide one).
static inline void stage_rows(threadgroup float* tile, device const float* base,
                              uint row0, uint rows_total, uint D, uint d,
                              uint t, bool vec) {
  const uint r = t >> 2, c0 = (t & 3u) * 16u;
  const uint row = row0 + r;
  threadgroup float* dst = tile + r * ATT_D + c0;
  if (row < rows_total && c0 < d) {
    device const float* src = base + row * D + c0;
    if (vec && c0 + 16u <= d) {
      for (uint q = 0; q < 16u; q += 4u) {
        const float4 x = *(device const float4*)(src + q);
        dst[q] = x[0]; dst[q + 1u] = x[1]; dst[q + 2u] = x[2]; dst[q + 3u] = x[3];
      }
    } else {
      for (uint q = 0; q < 16u; ++q) dst[q] = (c0 + q < d) ? src[q] : 0.0f;
    }
  } else {
    for (uint q = 0; q < 16u; ++q) dst[q] = 0.0f;
  }
}
// The dot over the full 64-float row — both sides are zero past d, and
// adding those zero products changes no bit — so the loop is a constant
// one the compiler unrolls, and the row stays in registers (a loop to the
// runtime d indexes the register array dynamically and spills it).
static inline float tg_dot(thread const float* r, threadgroup const float* row,
                           uint) {
  float dot = 0.0f;
#pragma clang loop unroll(full)
  for (uint c = 0; c < ATT_D; ++c) dot += r[c] * row[c];
  return dot;
}
kernel void k_attn_fwd_tiled_blk(KSIG, uint3 tg [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]]) {
  threadgroup float kt[ATT_BLK * ATT_D];
  threadgroup float vt[ATT_BLK * ATT_D];
  const uint S = p.S, H = p.H, d = p.D, D = H * d;
  const uint nblk = (S + ATT_ROWS - 1u) / ATT_ROWS;
  const uint bh = tg.x / nblk, i0 = (tg.x % nblk) * ATT_ROWS;
  const uint b = bh / H, h = bh % H;
  const uint i = i0 + t;
  const bool live = i < S;
  const bool vec = (p.flags & 1u) != 0u;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* vbase = RF(2) + b * S * D + h * d;
  const float inv_sqrt_d = p.f[0];
  float qr[ATT_D];
  #pragma clang loop unroll(full)

  for (uint c = 0; c < ATT_D; ++c) qr[c] = (live && c < d) ? qbase[i * D + c] : 0.0f;
  const uint js = TILED_FWD_START(b, i, live);  // the row's document start
  const uint last = min(i0 + ATT_ROWS, S);  // rows this group covers
  const uint kblocks = (last + ATT_BLK - 1u) / ATT_BLK;
  float m = -INFINITY;
  for (uint kb = 0; kb < kblocks; ++kb) {
    stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live)
      for (uint jj = 0; jj < ATT_BLK; ++jj) {
        const uint j = kb * ATT_BLK + jj;
        if (j > i) break;
        if (j < js) continue;
        m = max(m, tg_dot(qr, kt + jj * ATT_D, d) * inv_sqrt_d);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float l = 0.0f;
  for (uint kb = 0; kb < kblocks; ++kb) {
    stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live)
      for (uint jj = 0; jj < ATT_BLK; ++jj) {
        const uint j = kb * ATT_BLK + jj;
        if (j > i) break;
        if (j < js) continue;
        l += exp(tg_dot(qr, kt + jj * ATT_D, d) * inv_sqrt_d - m);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = 1.0f / l;
  device float* o = WF(3) + (b * S + i) * D + h * d;
  for (uint c0 = 0; c0 < d; c0 += 32u) {
    float acc[32];
    #pragma clang loop unroll(full)

    for (uint c = 0; c < 32u; ++c) acc[c] = 0.0f;
    for (uint kb = 0; kb < kblocks; ++kb) {
      stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
      stage_rows(vt, vbase, kb * ATT_BLK, S, D, d, t, vec);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live)
        for (uint jj = 0; jj < ATT_BLK; ++jj) {
          const uint j = kb * ATT_BLK + jj;
          if (j > i) break;
          if (j < js) continue;
          const float pj = exp(tg_dot(qr, kt + jj * ATT_D, d) * inv_sqrt_d - m) * inv;
          threadgroup const float* vr = vt + jj * ATT_D + c0;
          #pragma clang loop unroll(full)

          for (uint c = 0; c < 32u; ++c) acc[c] += pj * vr[c];
        }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live)
      #pragma clang loop unroll(full)

      for (uint c = 0; c < 32u; ++c)
        if (c0 + c < d) o[c0 + c] = acc[c];
  }
  if (live) {
    device float* st = WF(4) + ((b * H + h) * S + i) * 4u;
    st[0] = m; st[1] = inv; st[2] = 0.0f; st[3] = (float)js;
  }
}
kernel void k_attn_dq_tiled_blk(KSIG, uint3 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup float kt[ATT_BLK * ATT_D];
  threadgroup float vt[ATT_BLK * ATT_D];
  const uint S = p.S, H = p.H, d = p.D, D = H * d;
  const uint nblk = (S + ATT_ROWS - 1u) / ATT_ROWS;
  const uint bh = tg.x / nblk, i0 = (tg.x % nblk) * ATT_ROWS;
  const uint b = bh / H, h = bh % H;
  const uint i = i0 + t;
  const bool live = i < S;
  const bool vec = (p.flags & 1u) != 0u;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* vbase = RF(2) + b * S * D + h * d;
  device const float* dobase = RF(3) + b * S * D + h * d;
  device float* st = WF(4) + ((b * H + h) * S + i) * 4u;
  device float* dq = WF(5) + (b * S + i) * D + h * d;
  const float inv_sqrt_d = p.f[0];
  const float m = live ? st[0] : 0.0f, inv = live ? st[1] : 0.0f;
  const uint js = live ? seg_start_f(st[3], i) : 0u;
  float qr[ATT_D], dor[ATT_D];
  #pragma clang loop unroll(full)

  for (uint c = 0; c < ATT_D; ++c) {
    qr[c] = (live && c < d) ? qbase[i * D + c] : 0.0f;
    dor[c] = (live && c < d) ? dobase[i * D + c] : 0.0f;
  }
  const uint last = min(i0 + ATT_ROWS, S);
  const uint kblocks = (last + ATT_BLK - 1u) / ATT_BLK;
  float delta = 0.0f;
  for (uint kb = 0; kb < kblocks; ++kb) {
    stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
    stage_rows(vt, vbase, kb * ATT_BLK, S, D, d, t, vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live)
      for (uint jj = 0; jj < ATT_BLK; ++jj) {
        const uint j = kb * ATT_BLK + jj;
        if (j > i) break;
        if (j < js) continue;
        const float pj = exp(tg_dot(qr, kt + jj * ATT_D, d) * inv_sqrt_d - m) * inv;
        const float dp = tg_dot(dor, vt + jj * ATT_D, d);
        delta += dp * pj;
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint c0 = 0; c0 < d; c0 += 32u) {
    float acc[32];
    #pragma clang loop unroll(full)

    for (uint c = 0; c < 32u; ++c) acc[c] = 0.0f;
    for (uint kb = 0; kb < kblocks; ++kb) {
      stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
      stage_rows(vt, vbase, kb * ATT_BLK, S, D, d, t, vec);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live)
        for (uint jj = 0; jj < ATT_BLK; ++jj) {
          const uint j = kb * ATT_BLK + jj;
          if (j > i) break;
          if (j < js) continue;
          const float pj = exp(tg_dot(qr, kt + jj * ATT_D, d) * inv_sqrt_d - m) * inv;
          const float dp = tg_dot(dor, vt + jj * ATT_D, d);
          const float gg = pj * (dp - delta) * inv_sqrt_d;
          threadgroup const float* kr = kt + jj * ATT_D + c0;
          #pragma clang loop unroll(full)

          for (uint c = 0; c < 32u; ++c) acc[c] += gg * kr[c];
        }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live)
      #pragma clang loop unroll(full)

      for (uint c = 0; c < 32u; ++c)
        if (c0 + c < d) dq[c0 + c] = acc[c];
  }
  if (live) st[2] = delta;
}
// dK and dV: a threadgroup of 128 key rows, the query rows, dO rows and
// stats rows staged 32 at a time from the group's first key row on.
static inline void stage_stats(threadgroup float* tile, device const float* stats,
                               uint row0, uint S, uint t) {
  if (t < ATT_BLK) {
    const uint i = row0 + t;
    for (uint q = 0; q < 4u; ++q)
      tile[t * 4u + q] = i < S ? stats[i * 4u + q] : 0.0f;
  }
}
kernel void k_attn_dk_tiled_blk(KSIG, uint3 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup float qt[ATT_BLK * ATT_D];
  threadgroup float dot_[ATT_BLK * ATT_D];
  threadgroup float stt[ATT_BLK * 4u];
  const uint S = p.S, H = p.H, d = p.D, D = H * d;
  const uint nblk = (S + ATT_ROWS - 1u) / ATT_ROWS;
  const uint bh = tg.x / nblk, j0 = (tg.x % nblk) * ATT_ROWS;
  const uint b = bh / H, h = bh % H;
  const uint j = j0 + t;
  const bool live = j < S;
  const bool vec = (p.flags & 1u) != 0u;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* vbase = RF(2) + b * S * D + h * d;
  device const float* dobase = RF(3) + b * S * D + h * d;
  device const float* stats = RF(4) + (b * H + h) * S * 4u;
  device float* dk = WF(5) + (b * S + j) * D + h * d;
  const float inv_sqrt_d = p.f[0];
  float kr[ATT_D], vr[ATT_D];
  #pragma clang loop unroll(full)

  for (uint c = 0; c < ATT_D; ++c) {
    kr[c] = (live && c < d) ? kbase[j * D + c] : 0.0f;
    vr[c] = (live && c < d) ? vbase[j * D + c] : 0.0f;
  }
  const uint first = (j0 / ATT_BLK) * ATT_BLK;  // query blocks from the group's first key row
  for (uint c0 = 0; c0 < d; c0 += 32u) {
    float acc[32];
    #pragma clang loop unroll(full)

    for (uint c = 0; c < 32u; ++c) acc[c] = 0.0f;
    for (uint ib = first; ib < S; ib += ATT_BLK) {
      stage_rows(qt, qbase, ib, S, D, d, t, vec);
      stage_rows(dot_, dobase, ib, S, D, d, t, vec);
      stage_stats(stt, stats, ib, S, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live)
        for (uint ii = 0; ii < ATT_BLK; ++ii) {
          const uint i = ib + ii;
          if (i >= S) break;
          if (i < j) continue;
          if (j < seg_start_f(stt[ii * 4u + 3u], i)) continue;
          threadgroup const float* qi = qt + ii * ATT_D;
          const float pij = exp(tg_dot(kr, qi, d) * inv_sqrt_d - stt[ii * 4u]) * stt[ii * 4u + 1u];
          const float dp = tg_dot(vr, dot_ + ii * ATT_D, d);
          const float gg = pij * (dp - stt[ii * 4u + 2u]) * inv_sqrt_d;
          #pragma clang loop unroll(full)

          for (uint c = 0; c < 32u; ++c) acc[c] += gg * qi[c0 + c];
        }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live)
      #pragma clang loop unroll(full)

      for (uint c = 0; c < 32u; ++c)
        if (c0 + c < d) dk[c0 + c] = acc[c];
  }
}
kernel void k_attn_dv_tiled_blk(KSIG, uint3 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup float qt[ATT_BLK * ATT_D];
  threadgroup float dot_[ATT_BLK * ATT_D];
  threadgroup float stt[ATT_BLK * 4u];
  const uint S = p.S, H = p.H, d = p.D, D = H * d;
  const uint nblk = (S + ATT_ROWS - 1u) / ATT_ROWS;
  const uint bh = tg.x / nblk, j0 = (tg.x % nblk) * ATT_ROWS;
  const uint b = bh / H, h = bh % H;
  const uint j = j0 + t;
  const bool live = j < S;
  const bool vec = (p.flags & 1u) != 0u;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* dobase = RF(3) + b * S * D + h * d;
  device const float* stats = RF(4) + (b * H + h) * S * 4u;
  device float* dv = WF(5) + (b * S + j) * D + h * d;
  const float inv_sqrt_d = p.f[0];
  float kr[ATT_D];
  #pragma clang loop unroll(full)

  for (uint c = 0; c < ATT_D; ++c) kr[c] = (live && c < d) ? kbase[j * D + c] : 0.0f;
  const uint first = (j0 / ATT_BLK) * ATT_BLK;
  for (uint c0 = 0; c0 < d; c0 += 32u) {
    float acc[32];
    #pragma clang loop unroll(full)

    for (uint c = 0; c < 32u; ++c) acc[c] = 0.0f;
    for (uint ib = first; ib < S; ib += ATT_BLK) {
      stage_rows(qt, qbase, ib, S, D, d, t, vec);
      stage_rows(dot_, dobase, ib, S, D, d, t, vec);
      stage_stats(stt, stats, ib, S, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live)
        for (uint ii = 0; ii < ATT_BLK; ++ii) {
          const uint i = ib + ii;
          if (i >= S) break;
          if (i < j) continue;
          if (j < seg_start_f(stt[ii * 4u + 3u], i)) continue;
          const float pij = exp(tg_dot(kr, qt + ii * ATT_D, d) * inv_sqrt_d - stt[ii * 4u]) * stt[ii * 4u + 1u];
          threadgroup const float* doi = dot_ + ii * ATT_D + c0;
          #pragma clang loop unroll(full)

          for (uint c = 0; c < 32u; ++c) acc[c] += pij * doi[c];
        }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live)
      #pragma clang loop unroll(full)

      for (uint c = 0; c < 32u; ++c)
        if (c0 + c < d) dv[c0 + c] = acc[c];
  }
}

// --- Tiled attention, the relaxed form (F3 #131 design item 2; plan v20:
// kFlagRelaxed on opcodes 47-50; head width <= 64) ---------------------------
// The blocked kernels' passes with every block's products on
// simdgroup_matrix tiles. A threadgroup of 4 simdgroups owns 32
// consecutive query rows (forward, dQ) or key rows (dK, dV) of one (b, h),
// 8 per simdgroup, held as eight 8 x 8 fragments over the 64 head columns
// (zero past d); the other operand's rows come through threadgroup memory
// 32 at a time, as in the blocked form. Each block's row-by-row dot
// products — Q K^T, dO V^T, and the transposes dK and dV take — are one
// 8 x 32 tile of fragment products; each accumulation over the other index
// — P V, dS K, dS^T Q, P^T dO — a fragment product into 8 x 64
// accumulators. The elementwise work between them (the 1/sqrt(d) scale,
// the causal mask, exp against the row's stats, the delta and dS
// expressions, all the blocked kernels' own) runs on the block staged in
// threadgroup memory, one lane per 8 entries of a row, a row's reductions
// over its 4 lanes by a fixed shuffle tree. What differs from the
// reference is the order of the f32 sums inside the fragment products and
// the 1/l scale applied once to the forward's sum rather than to each
// probability: a relaxed kernel, priced by the certificate's
// attn.*.tiled sites for any summation order, and bitwise run-to-run on
// its device. Each simdgroup's share of `own` is its own 8 x 64 region —
// the staged operand rows first, then its S / dP blocks, then its output
// rows — so no simdgroup ever reads another's scratch. The hand-offs
// inside that region — a block stored as a matrix and read by lanes,
// rewritten by lanes and loaded as a matrix — are threadgroup barriers
// nonetheless: on the hosted Apple M1 (Virtual) GPU the simdgroup-barrier
// form failed the twin test (wrong forward and dQ rows, different run to
// run), and every such point is in uniform control flow.
#define AMM_ROWS 32u
// The simdgroup's 8 rows of a staged [32 x 64] tile as eight fragments.
static inline void amm_rows(thread simdgroup_float8x8* f,
                            threadgroup const float* tile, uint sg) {
#pragma clang loop unroll(full)
  for (uint c = 0; c < 8u; ++c)
    simdgroup_load(f[c], tile + sg * 8u * ATT_D + c * 8u, ATT_D);
}
// s[n] = rows (8 x 64, fragments f) . tile[8n .. 8n+8)^T: the 8 x 32 block
// of dot products of the simdgroup's rows with the tile's 32 rows.
static inline void amm_dots(thread simdgroup_float8x8* s,
                            thread const simdgroup_float8x8* f,
                            threadgroup const float* tile) {
#pragma clang loop unroll(full)
  for (uint n = 0; n < 4u; ++n) {
    s[n] = simdgroup_float8x8(0.0f);
#pragma clang loop unroll(full)
    for (uint c = 0; c < 8u; ++c) {
      simdgroup_float8x8 kt;
      simdgroup_load(kt, tile + n * 8u * ATT_D + c * 8u, ATT_D, ulong2(0, 0),
                     true);
      simdgroup_multiply_accumulate(s[n], f[c], kt, s[n]);
    }
  }
}
static inline void amm_store_block(thread const simdgroup_float8x8* s,
                                   threadgroup float* w) {
#pragma clang loop unroll(full)
  for (uint n = 0; n < 4u; ++n) simdgroup_store(s[n], w + n * 8u, 32u);
}
// acc (8 x 64) += w (8 x 32, row stride 32) . tile (32 x 64).
static inline void amm_accumulate(thread simdgroup_float8x8* acc,
                                  threadgroup const float* w,
                                  threadgroup const float* tile) {
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4u; ++j) {
    simdgroup_float8x8 wf;
    simdgroup_load(wf, w + j * 8u, 32u);
#pragma clang loop unroll(full)
    for (uint c = 0; c < 8u; ++c) {
      simdgroup_float8x8 vt;
      simdgroup_load(vt, tile + j * 8u * ATT_D + c * 8u, ATT_D);
      simdgroup_multiply_accumulate(acc[c], wf, vt, acc[c]);
    }
  }
}
// The accumulators' 8 x 64 rows out through the simdgroup's region `ow`,
// row (lane / 4) and 16 of its columns per lane, times `scale`, the first
// d columns to `dst` (the row's own address) when the row is live.
static inline void amm_write_rows(thread const simdgroup_float8x8* acc,
                                  threadgroup float* ow, device float* dst,
                                  bool live, float scale, uint d, uint lane) {
#pragma clang loop unroll(full)
  for (uint c = 0; c < 8u; ++c) simdgroup_store(acc[c], ow + c * 8u, ATT_D);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!live) return;
  const uint r = lane >> 2, c0 = (lane & 3u) * 16u;
  for (uint e = 0; e < 16u; ++e)
    if (c0 + e < d) dst[c0 + e] = ow[r * ATT_D + c0 + e] * scale;
}
kernel void k_attn_fwd_tiled_mma(KSIG, uint3 tg [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float own[AMM_ROWS * ATT_D];
  threadgroup float kt[ATT_BLK * ATT_D];
  threadgroup float vt[ATT_BLK * ATT_D];
  const uint S = p.S, H = p.H, d = p.D, D = H * d;
  const uint nblk = (S + AMM_ROWS - 1u) / AMM_ROWS;
  const uint bh = tg.x / nblk, i0 = (tg.x % nblk) * AMM_ROWS;
  const uint b = bh / H, h = bh % H;
  const bool vec = (p.flags & 1u) != 0u;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* vbase = RF(2) + b * S * D + h * d;
  const float inv_sqrt_d = p.f[0];
  stage_rows(own, qbase, i0, S, D, d, t, vec);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 qf[8];
  amm_rows(qf, own, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* w = own + sg * 8u * ATT_D;  // [8 x 32] S / P block
  const uint r = lane >> 2, c0 = (lane & 3u) * 8u;
  const uint i = i0 + sg * 8u + r;
  const uint js = TILED_FWD_START(b, i, i < S);  // the row's document start
  const uint last = min(i0 + AMM_ROWS, S);
  const uint kblocks = (last + ATT_BLK - 1u) / ATT_BLK;
  simdgroup_float8x8 s[4];
  // Pass 1: the row max of the scaled scores.
  float m = -INFINITY;
  for (uint kb = 0; kb < kblocks; ++kb) {
    stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_dots(s, qf, kt);
    amm_store_block(s, w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0; e < 8u; ++e) {
      const uint j = kb * ATT_BLK + c0 + e;
      if (j >= js && j <= i && j < S)
        m = max(m, w[r * 32u + c0 + e] * inv_sqrt_d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  m = max(m, simd_shuffle_xor(m, 1u));
  m = max(m, simd_shuffle_xor(m, 2u));
  // Pass 2: the denominator and P V in one sweep, P = exp(s - m) left
  // unnormalized and the rows scaled by 1 / l once, on the way out.
  float l = 0.0f;
  simdgroup_float8x8 acc[8];
#pragma clang loop unroll(full)
  for (uint c = 0; c < 8u; ++c) acc[c] = simdgroup_float8x8(0.0f);
  for (uint kb = 0; kb < kblocks; ++kb) {
    stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
    stage_rows(vt, vbase, kb * ATT_BLK, S, D, d, t, vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_dots(s, qf, kt);
    amm_store_block(s, w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0; e < 8u; ++e) {
      const uint j = kb * ATT_BLK + c0 + e;
      threadgroup float* x = w + r * 32u + c0 + e;
      const float pe =
          (j >= js && j <= i && j < S) ? exp(*x * inv_sqrt_d - m) : 0.0f;
      l += pe;
      *x = pe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_accumulate(acc, w, vt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  l += simd_shuffle_xor(l, 1u);
  l += simd_shuffle_xor(l, 2u);
  const float inv = 1.0f / l;
  const bool live = i < S;
  amm_write_rows(acc, own + sg * 8u * ATT_D, WF(3) + (b * S + i) * D + h * d,
                 live, inv, d, lane);
  if (live && (lane & 3u) == 0u) {
    device float* st = WF(4) + ((b * H + h) * S + i) * 4u;
    st[0] = m; st[1] = inv; st[2] = 0.0f; st[3] = (float)js;
  }
}
kernel void k_attn_dq_tiled_mma(KSIG, uint3 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float own[AMM_ROWS * ATT_D];
  threadgroup float kt[ATT_BLK * ATT_D];
  threadgroup float vt[ATT_BLK * ATT_D];
  const uint S = p.S, H = p.H, d = p.D, D = H * d;
  const uint nblk = (S + AMM_ROWS - 1u) / AMM_ROWS;
  const uint bh = tg.x / nblk, i0 = (tg.x % nblk) * AMM_ROWS;
  const uint b = bh / H, h = bh % H;
  const bool vec = (p.flags & 1u) != 0u;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* vbase = RF(2) + b * S * D + h * d;
  device const float* dobase = RF(3) + b * S * D + h * d;
  const float inv_sqrt_d = p.f[0];
  simdgroup_float8x8 qf[8], df[8];
  stage_rows(own, qbase, i0, S, D, d, t, vec);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amm_rows(qf, own, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  stage_rows(own, dobase, i0, S, D, d, t, vec);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amm_rows(df, own, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* w = own + sg * 8u * ATT_D;  // [8 x 32] S, then dS
  threadgroup float* wp = w + 8u * 32u;          // [8 x 32] dP
  const uint r = lane >> 2, c0 = (lane & 3u) * 8u;
  const uint i = i0 + sg * 8u + r;
  const bool live = i < S;
  device float* st = WF(4) + ((b * H + h) * S + i) * 4u;
  const float m = live ? st[0] : 0.0f, inv = live ? st[1] : 0.0f;
  const uint js = live ? seg_start_f(st[3], i) : 0u;
  const uint last = min(i0 + AMM_ROWS, S);
  const uint kblocks = (last + ATT_BLK - 1u) / ATT_BLK;
  simdgroup_float8x8 s[4], dp[4];
  // Pass 1: delta = sum_j p_ij dp_ij, the softmax-backward rowsum.
  float delta = 0.0f;
  for (uint kb = 0; kb < kblocks; ++kb) {
    stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
    stage_rows(vt, vbase, kb * ATT_BLK, S, D, d, t, vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_dots(s, qf, kt);
    amm_dots(dp, df, vt);
    amm_store_block(s, w);
    amm_store_block(dp, wp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0; e < 8u; ++e) {
      const uint j = kb * ATT_BLK + c0 + e;
      if (live && j >= js && j <= i && j < S) {
        const float pj = exp(w[r * 32u + c0 + e] * inv_sqrt_d - m) * inv;
        delta += wp[r * 32u + c0 + e] * pj;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  delta += simd_shuffle_xor(delta, 1u);
  delta += simd_shuffle_xor(delta, 2u);
  // Pass 2: dQ = sum_j dS_ij k_j, dS = p (dp - delta) / sqrt(d).
  simdgroup_float8x8 acc[8];
#pragma clang loop unroll(full)
  for (uint c = 0; c < 8u; ++c) acc[c] = simdgroup_float8x8(0.0f);
  for (uint kb = 0; kb < kblocks; ++kb) {
    stage_rows(kt, kbase, kb * ATT_BLK, S, D, d, t, vec);
    stage_rows(vt, vbase, kb * ATT_BLK, S, D, d, t, vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_dots(s, qf, kt);
    amm_dots(dp, df, vt);
    amm_store_block(s, w);
    amm_store_block(dp, wp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0; e < 8u; ++e) {
      const uint j = kb * ATT_BLK + c0 + e;
      threadgroup float* x = w + r * 32u + c0 + e;
      float gg = 0.0f;
      if (live && j >= js && j <= i && j < S) {
        const float pj = exp(*x * inv_sqrt_d - m) * inv;
        gg = pj * (wp[r * 32u + c0 + e] - delta) * inv_sqrt_d;
      }
      *x = gg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_accumulate(acc, w, kt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  amm_write_rows(acc, own + sg * 8u * ATT_D, WF(5) + (b * S + i) * D + h * d,
                 live, 1.0f, d, lane);
  if (live && (lane & 3u) == 0u) st[2] = delta;
}
// dK and dV: the threadgroup owns 32 key rows; the query rows, dO rows
// and stats rows come in 32 at a time from the key block's first row on
// (the causal triangle: no earlier query sees these keys).
kernel void k_attn_dk_tiled_mma(KSIG, uint3 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float own[AMM_ROWS * ATT_D];
  threadgroup float qt[ATT_BLK * ATT_D];
  threadgroup float dt[ATT_BLK * ATT_D];
  threadgroup float stt[ATT_BLK * 4u];
  const uint S = p.S, H = p.H, d = p.D, D = H * d;
  const uint nblk = (S + AMM_ROWS - 1u) / AMM_ROWS;
  const uint bh = tg.x / nblk, j0 = (tg.x % nblk) * AMM_ROWS;
  const uint b = bh / H, h = bh % H;
  const bool vec = (p.flags & 1u) != 0u;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* vbase = RF(2) + b * S * D + h * d;
  device const float* dobase = RF(3) + b * S * D + h * d;
  device const float* stats = RF(4) + (b * H + h) * S * 4u;
  const float inv_sqrt_d = p.f[0];
  simdgroup_float8x8 kf[8], vf[8];
  stage_rows(own, kbase, j0, S, D, d, t, vec);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amm_rows(kf, own, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  stage_rows(own, vbase, j0, S, D, d, t, vec);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amm_rows(vf, own, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* w = own + sg * 8u * ATT_D;  // [8 x 32] S^T, then dS^T
  threadgroup float* wp = w + 8u * 32u;          // [8 x 32] dP^T
  const uint r = lane >> 2, c0 = (lane & 3u) * 8u;
  const uint j = j0 + sg * 8u + r;
  const bool live = j < S;
  simdgroup_float8x8 s[4], dp[4], acc[8];
#pragma clang loop unroll(full)
  for (uint c = 0; c < 8u; ++c) acc[c] = simdgroup_float8x8(0.0f);
  for (uint ib = j0; ib < S; ib += ATT_BLK) {
    stage_rows(qt, qbase, ib, S, D, d, t, vec);
    stage_rows(dt, dobase, ib, S, D, d, t, vec);
    stage_stats(stt, stats, ib, S, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_dots(s, kf, qt);
    amm_dots(dp, vf, dt);
    amm_store_block(s, w);
    amm_store_block(dp, wp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0; e < 8u; ++e) {
      const uint ii = c0 + e, i = ib + ii;
      threadgroup float* x = w + r * 32u + ii;
      float gg = 0.0f;
      if (live && i >= j && i < S &&
          j >= seg_start_f(stt[ii * 4u + 3u], i)) {
        const float pij =
            exp(*x * inv_sqrt_d - stt[ii * 4u]) * stt[ii * 4u + 1u];
        gg = pij * (wp[r * 32u + ii] - stt[ii * 4u + 2u]) * inv_sqrt_d;
      }
      *x = gg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_accumulate(acc, w, qt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  amm_write_rows(acc, own + sg * 8u * ATT_D, WF(5) + (b * S + j) * D + h * d,
                 live, 1.0f, d, lane);
}
kernel void k_attn_dv_tiled_mma(KSIG, uint3 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float own[AMM_ROWS * ATT_D];
  threadgroup float qt[ATT_BLK * ATT_D];
  threadgroup float dt[ATT_BLK * ATT_D];
  threadgroup float stt[ATT_BLK * 4u];
  const uint S = p.S, H = p.H, d = p.D, D = H * d;
  const uint nblk = (S + AMM_ROWS - 1u) / AMM_ROWS;
  const uint bh = tg.x / nblk, j0 = (tg.x % nblk) * AMM_ROWS;
  const uint b = bh / H, h = bh % H;
  const bool vec = (p.flags & 1u) != 0u;
  device const float* qbase = RF(0) + b * S * D + h * d;
  device const float* kbase = RF(1) + b * S * D + h * d;
  device const float* dobase = RF(3) + b * S * D + h * d;
  device const float* stats = RF(4) + (b * H + h) * S * 4u;
  const float inv_sqrt_d = p.f[0];
  simdgroup_float8x8 kf[8];
  stage_rows(own, kbase, j0, S, D, d, t, vec);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amm_rows(kf, own, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* w = own + sg * 8u * ATT_D;  // [8 x 32] S^T, then P^T
  const uint r = lane >> 2, c0 = (lane & 3u) * 8u;
  const uint j = j0 + sg * 8u + r;
  const bool live = j < S;
  simdgroup_float8x8 s[4], acc[8];
#pragma clang loop unroll(full)
  for (uint c = 0; c < 8u; ++c) acc[c] = simdgroup_float8x8(0.0f);
  for (uint ib = j0; ib < S; ib += ATT_BLK) {
    stage_rows(qt, qbase, ib, S, D, d, t, vec);
    stage_rows(dt, dobase, ib, S, D, d, t, vec);
    stage_stats(stt, stats, ib, S, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_dots(s, kf, qt);
    amm_store_block(s, w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0; e < 8u; ++e) {
      const uint ii = c0 + e, i = ib + ii;
      threadgroup float* x = w + r * 32u + ii;
      *x = (live && i >= j && i < S &&
            j >= seg_start_f(stt[ii * 4u + 3u], i))
               ? exp(*x * inv_sqrt_d - stt[ii * 4u]) * stt[ii * 4u + 1u]
               : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amm_accumulate(acc, w, dt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  amm_write_rows(acc, own + sg * 8u * ATT_D, WF(5) + (b * S + j) * D + h * d,
                 live, 1.0f, d, lane);
}

// --- Softmax cross-entropy (opcodes 11 / 12; F8 #139) ----------------------
// The loss ran on the CPU until F8, draining the GPU every pass. One
// simdgroup per row over C columns (49,152 at an LM head), the max by the
// fixed shuffle tree and the sum compensated (comp_add,
// simd_sum_tree_comp: a plain f32 lane sum dropped the tail behind the
// row's largest exponential and read 5e-6 low at 49,152 classes, 1e-5 at
// 151,936); the row's -log p[label] lands in scratch[row]
// and k_xent_finish folds the rows in order (compensated f32; the CPU
// folds its chunk partials in f64) into the loss slot. The CPU's NaN rule
// is kept: a NaN probability propagates, and one below the floor is read
// from the row's logits (NegLogPicked), not clamped.
// p.rows = N, p.cols = C; slots: 0 logits, 1 labels (i32), 2 loss, 3 probs.
kernel void k_xent_fwd(KSIG, device float* scratch [[buffer(3)]],
                       uint g [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint r = g >> 5;
  if (r >= p.rows) return;
  const uint cols = p.cols;
  device const float* x = RF(0) + (ulong)r * cols;
  device const int* labels = (device const int*)(RBASE(1) + p.off[1]);
  device float* pr = WF(3) + (ulong)r * cols;
  const uint label = (uint)labels[r];
  float m = -INFINITY;
  for (uint c = lane; c < cols; c += 32u) m = max(m, x[c]);
  m = max(m, simd_shuffle_xor(m, 16u));
  m = max(m, simd_shuffle_xor(m, 8u));
  m = max(m, simd_shuffle_xor(m, 4u));
  m = max(m, simd_shuffle_xor(m, 2u));
  m = max(m, simd_shuffle_xor(m, 1u));
  comp_sum lane_sum = {0.0f, 0.0f};
  float pl = 0.0f;
  for (uint c = lane; c < cols; c += 32u) {
    const float e = exp(x[c] - m);
    pr[c] = e;
    lane_sum = comp_add(lane_sum, e);
    if (c == label) pl = e;
  }
  const float sum = simd_sum_tree_comp(lane_sum);
  const float inv = 1.0f / sum;
  for (uint c = lane; c < cols; c += 32u) pr[c] *= inv;
  // The label's probability as its lane computed it (e * inv, the CPU's
  // expression), handed to lane 0 by a sum every other lane adds 0 to.
  pl = simd_sum_tree(pl * inv);
  // Below the floor the loss is read from the row's logits (the CPU's
  // NegLogPicked, in f32 here): log(sum) - (x[label] - m).
  if (lane == 0u)
    scratch[r] = (isnan(pl) || pl >= 1e-12f) ? -log(pl)
                                             : log(sum) - (x[label] - m);
}
kernel void k_xent_finish(KSIG, device float* scratch [[buffer(3)]],
                          uint t [[thread_position_in_grid]]) {
  if (t != 0) return;
  // Kahan over the rows in order: the library compiles with precise math,
  // so the compensation survives; the sum is within 2 ulp of the f64 fold.
  float sum = 0.0f, comp = 0.0f;
  for (uint r = 0; r < p.rows; ++r) {
    const float y = scratch[r] - comp;
    const float next = sum + y;
    comp = (next - sum) - y;
    sum = next;
  }
  WF(2)[0] = sum / (float)p.rows;
}
// dlogits = (seed / N) * probs, minus seed / N at the label: one thread per
// element, the CPU's two operations in the CPU's order (bitwise).
// Slots: 0 probs, 1 labels (i32), 2 seed, 3 dlogits.
kernel void k_xent_bwd(KSIG, uint g [[thread_position_in_grid]]) {
  const ulong total = (ulong)p.rows * p.cols;
  if (g >= total) return;
  const uint n = g / p.cols, c = g - n * p.cols;
  const float scale = RF(2)[0] / (float)p.rows;
  device const int* labels = (device const int*)(RBASE(1) + p.off[1]);
  float d = scale * RF(0)[g];
  if ((int)c == labels[n]) d -= scale;
  WF(3)[g] = d;
}
// The masked pair (S3 #149): a label < 0 marks a row the loss ignores. The
// row kernel writes every row's probabilities (the accuracy tail reads
// them) and leaves -log p[label] in scratch for a target row, 0 for an
// ignored one; the finish kernel counts the target rows as it folds and
// divides by the count (0 when there is none) — the CPU kernel's
// expressions in the CPU's order.
kernel void k_xent_masked_fwd(KSIG, device float* scratch [[buffer(3)]],
                              uint g [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint r = g >> 5;
  if (r >= p.rows) return;
  const uint cols = p.cols;
  device const float* x = RF(0) + (ulong)r * cols;
  device const int* labels = (device const int*)(RBASE(1) + p.off[1]);
  device float* pr = WF(3) + (ulong)r * cols;
  const int label = labels[r];
  float m = -INFINITY;
  for (uint c = lane; c < cols; c += 32u) m = max(m, x[c]);
  m = max(m, simd_shuffle_xor(m, 16u));
  m = max(m, simd_shuffle_xor(m, 8u));
  m = max(m, simd_shuffle_xor(m, 4u));
  m = max(m, simd_shuffle_xor(m, 2u));
  m = max(m, simd_shuffle_xor(m, 1u));
  comp_sum lane_sum = {0.0f, 0.0f};
  float pl = 0.0f;
  for (uint c = lane; c < cols; c += 32u) {
    const float e = exp(x[c] - m);
    pr[c] = e;
    lane_sum = comp_add(lane_sum, e);
    if (label >= 0 && c == (uint)label) pl = e;
  }
  const float sum = simd_sum_tree_comp(lane_sum);
  const float inv = 1.0f / sum;
  for (uint c = lane; c < cols; c += 32u) pr[c] *= inv;
  pl = simd_sum_tree(pl * inv);
  if (lane == 0u) {
    if (label < 0) {
      scratch[r] = 0.0f;
    } else {
      scratch[r] = (isnan(pl) || pl >= 1e-12f)
                       ? -log(pl)
                       : log(sum) - (x[(uint)label] - m);
    }
  }
}
kernel void k_xent_masked_finish(KSIG, device float* scratch [[buffer(3)]],
                                 uint t [[thread_position_in_grid]]) {
  if (t != 0) return;
  device const int* labels = (device const int*)(RBASE(1) + p.off[1]);
  float sum = 0.0f, comp = 0.0f;
  uint count = 0u;
  for (uint r = 0; r < p.rows; ++r) {
    if (labels[r] < 0) continue;
    ++count;
    const float y = scratch[r] - comp;
    const float next = sum + y;
    comp = (next - sum) - y;
    sum = next;
  }
  WF(2)[0] = count ? sum / (float)count : 0.0f;
}
// The target count, for the backward: one thread, into scratch[0].
kernel void k_xent_masked_count(KSIG, device float* scratch [[buffer(3)]],
                                uint t [[thread_position_in_grid]]) {
  if (t != 0) return;
  device const int* labels = (device const int*)(RBASE(1) + p.off[1]);
  uint count = 0u;
  for (uint r = 0; r < p.rows; ++r) count += labels[r] >= 0 ? 1u : 0u;
  scratch[0] = (float)count;
}
// dlogits = (seed / T) * probs, minus seed / T at the label, on the target
// rows; 0 on an ignored row. Slots: 0 probs, 1 labels, 2 seed, 3 dlogits.
kernel void k_xent_masked_bwd(KSIG, device float* scratch [[buffer(3)]],
                              uint g [[thread_position_in_grid]]) {
  const ulong total = (ulong)p.rows * p.cols;
  if (g >= total) return;
  const uint n = g / p.cols, c = g - n * p.cols;
  device const int* labels = (device const int*)(RBASE(1) + p.off[1]);
  const int label = labels[n];
  if (label < 0) {
    WF(3)[g] = 0.0f;
    return;
  }
  const float count = scratch[0];
  const float scale = count > 0.0f ? RF(2)[0] / count : 0.0f;
  float d = scale * RF(0)[g];
  if ((int)c == label) d -= scale;
  WF(3)[g] = d;
}

// --- Context distillation (opcodes 59 / 60, plan v28) -----------------------
// The KL over k + 1 buckets against a teacher's stored top-k
// (docs/compiler.md, "Context distillation"): one
// simdgroup per row as k_xent_fwd, the max by the fixed shuffle tree and
// the two sums over the classes — the softmax's and the rest mass —
// compensated (comp_add, simd_sum_tree_comp), so a 150,000-class tail is
// summed to f32's last bits. "Is class c one of the row's k ids?" is answered exactly
// for any ids: the lanes sort a copy of the ids into threadgroup memory by
// rank (stable, so even a duplicate the feeder refuses gets a slot of its
// own), and each lane walks that list beside its classes — lane L sees
// c = L, L + 32, ... ascending, so one cursor that only moves forward
// answers in a register, the k ids passed once over the row wherever they
// fall (all of them in one lane's stride included). The rest mass q_R is
// the tree sum of the STORED q over the complement, never 1 - sum q_j
// (which cancels when the top-k holds nearly all the mass); the forward
// and the backward take it with the same lanes, order and tree. A rest mass
// below CTX_KL_REST_FLOOR is taken in the log domain and stored again at
// CTX_KL_REST_HELD (ctx_hold_rest; the CPU's rule, kCtxKlRestFloor in
// update_kernels.h), so the backward divides by a normal float. Rows are
// fixed-order functions of their inputs, every write is a distinct
// element, and no atomics: bitwise run to run.
// Slot 1 is the soft block: labels i32[N] | ids i32[N k] | probs f32[N k] |
// rest f32[N]. p.rows = N, p.cols = C, p.k = k <= CTX_KL_MAX_K; f[0] = 1/T
// (the CPU's f32 reciprocal), f[1] the loss scale, f[2] = T.
// CTX_KL_MAX_K (the widest top-k), CTX_KL_ROWS (the simdgroups, so the
// rows, of a threadgroup) and the rest bucket's two floors are defined
// ahead of this source from the C++ constants that state the same things —
// MetalKernelConstants, metal_backend.mm — so neither can fall behind.
#define CTX_KL_STRIDE (CTX_KL_MAX_K + 1u)  // a row's sorted ids, a sentinel

// Row r's ids, probabilities and rest mass in the soft block at `base`.
static inline device const int* ctx_ids(device const uchar* base, uint rows,
                                        uint k, uint r) {
  return (device const int*)base + (ulong)rows + (ulong)r * k;
}
static inline device const float* ctx_probs(device const uchar* base,
                                            uint rows, uint k, uint r) {
  return (device const float*)base + (ulong)rows * (1ul + k) + (ulong)r * k;
}
static inline float ctx_rest(device const uchar* base, uint rows, uint k,
                             uint r) {
  return ((device const float*)base)[(ulong)rows * (1ul + 2ul * k) + r];
}
// The row's k ids, ascending, then a sentinel above every class: lane L
// places the slots j = L, L + 32, ... at their stable ranks, a permutation.
static inline void ctx_sort_ids(device const int* ids, uint k, uint lane,
                                threadgroup uint* out) {
  for (uint j = lane; j < k; j += 32u) {
    const uint v = (uint)ids[j];
    uint rank = 0u;
    for (uint i = 0u; i < k; ++i) {
      const uint u = (uint)ids[i];
      rank += (u < v || (u == v && i < j)) ? 1u : 0u;
    }
    out[rank] = v;
  }
  if (lane == 0u) out[k] = 0xFFFFFFFFu;
}
// q_R: the stored q summed over the classes not among the sorted ids, each
// lane in class order, then the fixed tree — compensated (comp_add): a rest
// bucket that holds the row's likeliest class has the same tail to lose.
static inline float ctx_rest_sum(device const float* q, uint cols, uint lane,
                                 threadgroup const uint* srt) {
  comp_sum acc = {0.0f, 0.0f};
  uint s = 0u, next = srt[0];
  for (uint c = lane; c < cols; c += 32u) {
    while (next < c) next = srt[++s];
    if (next != c) acc = comp_add(acc, q[c]);
  }
  return simd_sum_tree_comp(acc);
}
// The largest of the 32 lanes' values, every lane the same.
static inline float simd_max_tree(float m) {
  m = max(m, simd_shuffle_xor(m, 16u));
  m = max(m, simd_shuffle_xor(m, 8u));
  m = max(m, simd_shuffle_xor(m, 4u));
  m = max(m, simd_shuffle_xor(m, 2u));
  return max(m, simd_shuffle_xor(m, 1u));
}
// A rest bucket too small for f32: log q_R is the log-sum-exp of the row's
// rest classes less the row's own (`row_max` + `row_log_sum`), finite at
// any distance below the maximum, and the rest classes are stored again in
// shape at mass CTX_KL_REST_HELD. Returns log q_R, every lane the same;
// -inf when no rest class is above -inf.
static inline float ctx_hold_rest(device const float* x, device float* q,
                                  uint cols, uint lane, float inv_t,
                                  float row_max, float row_log_sum,
                                  threadgroup const uint* srt) {
  float m = -INFINITY;
  uint s = 0u, next = srt[0];
  for (uint c = lane; c < cols; c += 32u) {
    while (next < c) next = srt[++s];
    if (next != c) m = max(m, x[c] * inv_t);
  }
  m = simd_max_tree(m);
  if (m == -INFINITY) return m;
  comp_sum lane_sum = {0.0f, 0.0f};
  s = 0u, next = srt[0];
  for (uint c = lane; c < cols; c += 32u) {
    while (next < c) next = srt[++s];
    if (next != c) lane_sum = comp_add(lane_sum, exp(x[c] * inv_t - m));
  }
  const float sum = simd_sum_tree_comp(lane_sum);
  const float held = CTX_KL_REST_HELD / sum;
  s = 0u, next = srt[0];
  for (uint c = lane; c < cols; c += 32u) {
    while (next < c) next = srt[++s];
    if (next != c) q[c] = exp(x[c] * inv_t - m) * held;
  }
  return (m - row_max) + (log(sum) - row_log_sum);
}
// Forward: q = softmax(x / T) to slot 3, the row's bracket
//   sum_j p_j (log p_j - log q_j) + r (log r - log q_R)
// to scratch[row] (0 log 0 = 0: a slot with p_j <= 0 is skipped, and the
// rest term when r <= 0; a NaN is skipped by neither). log q_j is read off
// the logits, (x * (1/T) - m) - log(sum), as the CPU reads it, so a top-k
// id the student has all but ruled out scores its finite loss. q_R is
// read back from the q just stored, by ctx_rest_sum as in the backward
// (the CPU's RestOf in both, likewise): summed in the normalizing pass,
// q * inv + q_R could contract to one rounding and the two kernels' q_R
// would differ in bits. Each lane reads back only its own writes. A q_R
// below the floor goes to the log domain (ctx_hold_rest); the branch is the
// row's, since every lane holds the same tree sum.
// Every thread of a group reaches the barrier: a row past N only skips
// work.
kernel void k_ctx_kl_fwd(KSIG, device float* scratch [[buffer(3)]],
                         uint g [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sorted[CTX_KL_ROWS * CTX_KL_STRIDE];
  threadgroup uint* srt = sorted + sg * CTX_KL_STRIDE;
  const uint r = g >> 5;
  const bool live = r < p.rows;
  const uint k = p.k, cols = p.cols;
  device const uchar* block = RBASE(1) + p.off[1];
  const uint row = live ? r : 0u;
  device const int* ids = ctx_ids(block, p.rows, k, row);
  device const float* probs = ctx_probs(block, p.rows, k, row);
  const float rest = ctx_rest(block, p.rows, k, row);
  if (live) ctx_sort_ids(ids, k, lane, srt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!live) return;
  const float inv_t = p.f[0];
  device const float* x = RF(0) + (ulong)r * cols;
  device float* q = WF(3) + (ulong)r * cols;
  float m = -INFINITY;
  for (uint c = lane; c < cols; c += 32u) m = max(m, x[c] * inv_t);
  m = simd_max_tree(m);
  comp_sum lane_sum = {0.0f, 0.0f};
  for (uint c = lane; c < cols; c += 32u) {
    const float e = exp(x[c] * inv_t - m);
    q[c] = e;
    lane_sum = comp_add(lane_sum, e);
  }
  const float sum = simd_sum_tree_comp(lane_sum);
  const float inv = 1.0f / sum;
  for (uint c = lane; c < cols; c += 32u) q[c] *= inv;
  const float log_sum = log(sum);
  // The rest bucket is skipped whole when the teacher put no mass there
  // (k = C, or a sharp teacher): q_R is then never summed or logged.
  const bool rest_term = !(rest <= 0.0f);
  float log_q_rest = 0.0f;
  if (rest_term) {
    const float q_rest = ctx_rest_sum(q, cols, lane, srt);
    log_q_rest = q_rest < CTX_KL_REST_FLOOR
                     ? ctx_hold_rest(x, q, cols, lane, inv_t, m, log_sum, srt)
                     : log(q_rest);
  }
  float b = 0.0f;
  for (uint j = lane; j < k; j += 32u) {
    const float pj = probs[j];
    if (pj <= 0.0f) continue;
    const float log_q = (x[(uint)ids[j]] * inv_t - m) - log_sum;
    b += pj * (log(pj) - log_q);
  }
  b = simd_sum_tree(b);
  if (lane == 0u) {
    if (rest_term) b += rest * (log(rest) - log_q_rest);
    scratch[r] = b;
  }
}
// The rows folded in order, compensated as in k_xent_finish, then the
// CPU's order: the mean rounded to f32, times the loss scale. A non-finite
// partial sum ends the compensation — (inf - sum) - inf is a NaN, which
// would turn a row's +inf (a rest of -inf logits) into a NaN at the next
// row where the CPU's f64 sum stays +inf.
kernel void k_ctx_kl_finish(KSIG, device float* scratch [[buffer(3)]],
                            uint t [[thread_position_in_grid]]) {
  if (t != 0) return;
  float sum = 0.0f, comp = 0.0f;
  for (uint r = 0; r < p.rows; ++r) {
    const float y = scratch[r] - comp;
    const float next = sum + y;
    comp = isfinite(next) ? (next - sum) - y : 0.0f;
    sum = next;
  }
  WF(2)[0] = (sum / (float)p.rows) * p.f[1];
}
// Backward, one simdgroup per row: d = scale (q - p*) with scale = seed *
// loss_scale / (N T), the CPU's f32 expression. Off the top-k p*_c =
// q_c (r / q_R), or 0 when r <= 0 (q_R is then never divided by); on the
// top-k p*_c = p_j, written by slot j's lane. The class loop skips the
// top-k, so no element is written twice: the CPU writes every class and
// then the top-k over them, which across lanes would be a race.
// Slots: 0 q, 1 the soft block, 2 seed, 3 dlogits.
kernel void k_ctx_kl_bwd(KSIG, uint g [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sorted[CTX_KL_ROWS * CTX_KL_STRIDE];
  threadgroup uint* srt = sorted + sg * CTX_KL_STRIDE;
  const uint r = g >> 5;
  const bool live = r < p.rows;
  const uint k = p.k, cols = p.cols;
  device const uchar* block = RBASE(1) + p.off[1];
  const uint row = live ? r : 0u;
  device const int* ids = ctx_ids(block, p.rows, k, row);
  device const float* probs = ctx_probs(block, p.rows, k, row);
  const float rest = ctx_rest(block, p.rows, k, row);
  if (live) ctx_sort_ids(ids, k, lane, srt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!live) return;
  device const float* q = RF(0) + (ulong)r * cols;
  device float* d = WF(3) + (ulong)r * cols;
  const float scale = (RF(2)[0] * p.f[1]) / ((float)p.rows * p.f[2]);
  uint s = 0u, next = srt[0];
  if (rest <= 0.0f) {
    for (uint c = lane; c < cols; c += 32u) {
      while (next < c) next = srt[++s];
      if (next != c) d[c] = scale * q[c];
    }
  } else {
    // The completed target is rest * q_c / q_R, at most rest. Either
    // backend's forward stores a rest mass of at least about 2^-81 (the
    // held one), so the quotient is a normal float.
    const float ratio = rest / ctx_rest_sum(q, cols, lane, srt);
    for (uint c = lane; c < cols; c += 32u) {
      while (next < c) next = srt[++s];
      if (next != c) {
        const float qc = q[c];
        d[c] = scale * (qc - qc * ratio);
      }
    }
  }
  for (uint j = lane; j < k; j += 32u) {
    const uint c = (uint)ids[j];
    d[c] = scale * (q[c] - probs[j]);
  }
}
)msl";

// =============================================================================
// The relaxed GEMM family (plan v18, kFlagRelaxed; F2 #130). A second
// library, compiled under Metal 4 when the device and OS admit it (macOS
// 26, Apple GPUs): MetalPerformancePrimitives' matmul2d tensor op — on the
// M5 the per-core neural accelerators — over bf16-rounded activations and
// the EXACT stored weight (int8 levels, bf16, or f32) into f32
// accumulators. The op fixes its own reduction order, so a dispatch is
// bitwise run-to-run like every other kernel here; its bits differ from
// the simdgroup kernels' and from the CPU's, which is what the numerics
// certificate the plan must carry prices. Where the library cannot be
// built the backend runs relaxed instructions on the exact kernels, which
// every certificate admits.
//
// Two dispatches per GEMM, three when its K is split (the slab kernel's
// header, below). k_to_bf16 rounds A [M, K] (f32, leading
// dimension lda, at off[0]) to bfloat16 — round to nearest, ties to even,
// the rounding tool/frontier_exec.py models — packed into the backend's
// scratch (buffer 6); flag 512 first multiplies column k by the k-th scale
// in slot 3 (an NT int8 GEMM's reduction-index scales, folded before the
// rounding). The GEMM kernel then multiplies the 64 x 32 tile its
// threadgroup owns (four simdgroups) and applies the epilogue on the
// cooperative destination tensor: f[0] (the per-tensor int8 scale, else
// 1), flag 128 the per-column scale of an NN int8 GEMM (slot 3, N floats),
// flag 8 the bias (slot 3), the activation in the low two bits, and flag
// 1024 the addend (slot 3, M x N). The op bounds M, N and K from the
// tensor extents, so ragged shapes need no edge path.
// =============================================================================
inline constexpr char kMetalRelaxedKernelHead[] = R"msl(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

)msl";

inline constexpr char kMetalRelaxedKernelSource[] = R"msl(
static inline bfloat to_bf16_rne(float v) {
  uint u = as_type<uint>(v);
  // A NaN stays a quiet NaN, as Float32ToBf16Bits keeps it (bf16.h): one
  // whose payload sits only in the low 16 bits truncated to 0x7F80, an
  // infinity the finite-loss guard reads as an overflow, not a NaN.
  if ((u & 0x7FFFFFFFu) > 0x7F800000u)
    return as_type<bfloat>((ushort)((u >> 16) | 0x0040u));
  if ((u & 0x7F800000u) != 0x7F800000u)  // finite: round to nearest even
    u = u + 0x7FFFu + ((u >> 16) & 1u);
  return as_type<bfloat>((ushort)(u >> 16));
}

kernel void k_to_bf16(KSIG, device bfloat* bf [[buffer(6)]],
                      uint g [[thread_position_in_grid]]) {
  if (g >= p.m * p.k) return;
  const uint r = g / p.k, c = g - r * p.k;
  float v = RF(0)[r * p.lda + c];
  if (p.flags & 512u) v *= RF(3)[c];
  bf[g] = to_bf16_rne(v);
}

// Split-K (p.pad0 = slabs > 1): threadgroup z owns the K slab
// [z * p.pad1, min(K, (z + 1) * p.pad1)) — a view of both operands, not a
// copy — and writes its raw f32 partial tile to the workspace (buffer 4) at
// z * M * N; k_gemm_rx_fin sums the partials in slab order and applies the
// epilogue. The tensor op's rate falls with the inner dimension a
// threadgroup reduces over (measured 2026-12-04 on an M5, one 512 x 896
// product: 3,700 GFLOP/s at K = 4,864, 2,100 at 38,912, 1,200 at 151,936),
// exactly as the simdgroup kernels' does without their split.
template <typename TB, bool NT>
static inline void gemm_relaxed(device uchar* ar, device const uchar* ro,
                                device const uchar* src, constant KArgs& p,
                                device bfloat* abf, device float* ws,
                                uint3 tg) {
  constexpr auto desc = matmul2d_descriptor(
      64, 32, static_cast<int>(dynamic_extent), false, NT, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  const bool split = p.pad0 > 1u;
  const uint k0 = split ? tg.z * p.pad1 : 0u;
  const uint kn = split ? min(p.k - k0, p.pad1) : p.k;
  const array<int, 2> astride = {1, (int)p.k};
  tensor<device bfloat, dextents<int, 2>, tensor_inline> ta(
      abf + k0, dextents<int, 2>((int)kn, (int)p.m), astride);
  device TB* b = (device TB*)(RBASE(1) + p.off[1]);
  // NN: B is [K, N] with leading dimension ldb (extents N, K); NT: [N, K]
  // (extents K, N). The contiguous axis strides 1, the other ldb.
  const array<int, 2> bstride = {1, (int)p.ldb};
  tensor<device TB, dextents<int, 2>, tensor_inline> tb(
      NT ? b + k0 : b + (ulong)k0 * p.ldb,
      NT ? dextents<int, 2>((int)kn, (int)p.n)
         : dextents<int, 2>((int)p.n, (int)kn), bstride);
  const uint m0 = tg.y * 64u, n0 = tg.x * 32u;
  auto ma = ta.slice(0, (int)m0);
  auto mb = NT ? tb.slice(0, (int)n0) : tb.slice((int)n0, 0);
  auto ct = op.template get_destination_cooperative_tensor<
      decltype(ma), decltype(mb), float>();
  op.run(ma, mb, ct);
  device float* c = WF(2);
  const uint act = p.flags & 3u;
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
    if (!ct.is_valid_element(i)) continue;
    auto idx = ct.get_multidimensional_index(i);
    const uint gn = n0 + (uint)idx[0], gm = m0 + (uint)idx[1];
    if (gm >= p.m || gn >= p.n) continue;
    if (split) {  // the raw partial; k_gemm_rx_fin owns the epilogue
      ws[(ulong)tg.z * p.m * p.n + (ulong)gm * p.n + gn] = ct[i];
      continue;
    }
    float v = ct[i] * p.f[0];
    if (p.flags & 128u) v *= RF(3)[gn];
    if (p.flags & 8u) v += RF(3)[gn];
    v = apply_act(v, act);
    if (p.flags & 1024u) v += RF(3)[gm * p.n + gn];
    c[gm * p.ldc + gn] = v;
  }
}
#define RX_KERNEL(NAME, TB, NT)                                              \
  kernel void NAME(KSIG, device bfloat* abf [[buffer(6)]],                   \
                   device float* ws [[buffer(4)]],                           \
                   uint3 tg [[threadgroup_position_in_grid]]) {              \
    gemm_relaxed<TB, NT>(ar, ro, src, p, abf, ws, tg);                       \
  }
RX_KERNEL(k_gemm_rx_nn_q8, int8_t, false)
RX_KERNEL(k_gemm_rx_nt_q8, int8_t, true)
RX_KERNEL(k_gemm_rx_nn_bf16, bfloat, false)
RX_KERNEL(k_gemm_rx_nt_bf16, bfloat, true)
RX_KERNEL(k_gemm_rx_nn_f32, float, false)
RX_KERNEL(k_gemm_rx_nt_f32, float, true)

// The relaxed split-K finish: the slabs' partials summed in slab order,
// then gemm_relaxed's epilogue, term for term.
kernel void k_gemm_rx_fin(KSIG, device const float* ws [[buffer(4)]],
                          uint g [[thread_position_in_grid]]) {
  const uint total = p.m * p.n;
  if (g >= total) return;
  float v = 0.0f;
  for (uint z = 0; z < p.pad0; ++z) v += ws[(ulong)z * total + g];
  const uint gm = g / p.n, gn = g - gm * p.n;
  v *= p.f[0];
  if (p.flags & 128u) v *= RF(3)[gn];
  if (p.flags & 8u) v += RF(3)[gn];
  v = apply_act(v, p.flags & 3u);
  if (p.flags & 1024u) v += RF(3)[gm * p.n + gn];
  WF(2)[gm * p.ldc + gn] = v;
}
)msl";

}  // namespace seeml::update_rt

#endif  // SEEML_RUNTIME_EXECUTOR_METAL_KERNELS_H_
