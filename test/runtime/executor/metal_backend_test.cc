// =============================================================================
// Metal backend tests (G1b): every program family the compiler emits,
// trained on the CPU reference and on the Metal backend from identical
// plans, data and seeds, agrees at tolerance — losses, eval program, and
// the persistent segment (adapters + AdamW moments) — while the Metal
// backend agrees with ITSELF bitwise run-to-run (the per-backend
// determinism doctrine, docs/roadmap.md Project 5). Plus the sync
// contract: CPU-resident instructions interleaved with pending GPU work
// see a coherent arena. Hardware-gated: on a Metal-less host the suite
// passes vacuously with a note.
// =============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "test/framework/seetest.h"
#include "test/support/builders.h"
#include "test/support/ctx_kl_vectors.h"

#if defined(__APPLE__)

#include <fcntl.h>
#include <unistd.h>

#include "compiler/driver/update_compiler.h"
#include "runtime/dispatcher/update_engine.h"
#include "runtime/executor/backend.h"
#include "runtime/executor/metal_backend.h"
#include "source/plan/update_types.h"
#include "test/support/scoped_temp_dir.h"

namespace {

using namespace seeml::update;
using namespace seeml::update_rt;
using namespace seeml::testing;

/// `if (Skip()) return;` opens every test that needs the device: without
/// one the test is reported SKIPPED with this reason, not passed.
bool Skip() {
  if (MetalBackendAvailable()) return false;
  ReportSkip(__FILE__, __LINE__,
             "no Metal device; the Metal backend is untested here");
  return true;
}

struct Run {
  std::vector<float> curve;
  std::vector<float> persistent;
  float eval_loss = 0.0f;
  std::string device;
  uint64_t relaxed_executions = 0;
  uint64_t relaxed_declined = 0;
  uint64_t cpu_resident = 0;  // instructions the GPU backend ran on the CPU
  uint64_t cpu_drains = 0;    // and the waits for the GPU they forced
};

using DataMaker = std::expected<Dataset, std::string> (*)(uint64_t seed);

std::expected<Run, std::string> TrainOn(BackendKind kind,
                                        const std::vector<uint8_t>& plan,
                                        DataMaker make, uint64_t steps,
                                        RelaxedPlanPermit permit = {}) {
  UpdateEngine engine;
  if (auto r = engine.SelectBackend(kind); !r)
    return std::unexpected(r.error());
  if (auto r = engine.LoadFromMemory(plan.data(), plan.size(), permit); !r)
    return std::unexpected(r.error());
  auto data = make(17);
  if (!data) return std::unexpected(data.error());
  data->EnableShuffle(3);
  TrainOptions options;
  options.log_every = 0;
  options.record_loss_curve = true;
  auto report = engine.Train(*data, steps, options);
  if (!report) return std::unexpected(report.error());
  Run run;
  run.curve = report->loss_curve;
  const size_t floats = engine.header().persistent_size / sizeof(float);
  run.persistent.resize(floats);
  std::memcpy(run.persistent.data(), engine.arena(), floats * sizeof(float));
  auto eval = engine.Evaluate(*data);
  if (!eval) return std::unexpected(eval.error());
  run.eval_loss = *eval;
  run.device = engine.backend_device();
  run.relaxed_executions = engine.relaxed_executions();
  run.relaxed_declined = engine.relaxed_declined();
  run.cpu_resident = engine.cpu_resident_executions();
  run.cpu_drains = engine.cpu_resident_drains();
  return run;
}

void ExpectClose(const char* what, const std::vector<float>& got,
                 const std::vector<float>& want, double rel, double abs_floor) {
  ASSERT_EQ(got.size(), want.size());
  size_t worst = 0;
  double worst_err = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double err = std::fabs(static_cast<double>(got[i]) - want[i]);
    const double tol =
        abs_floor + rel * std::fabs(static_cast<double>(want[i]));
    // !(err <= tol): a NaN fails the comparison it could never pass, and
    // is recorded as the worst (CR1 #142 F29 — `err > tol` was false for
    // a NaN, so a NaN output matched anything).
    const bool bad = !(err <= tol);
    if (bad && (std::isnan(err) || err > worst_err)) {
      worst_err = std::isnan(err) ? INFINITY : err;
      worst = i;
    }
  }
  if (worst_err > 0.0)
    ADD_FAILURE(std::string(what) + "[" + std::to_string(worst) + "]: metal " +
                std::to_string(got[worst]) + " vs cpu " +
                std::to_string(want[worst]));
}

// --- Fixture families --------------------------------------------------------

std::expected<Dataset, std::string> ClassData(uint64_t seed) {
  return MakeClassificationData(64, 16, seed);
}
std::expected<Dataset, std::string> DecoderData(uint64_t seed) {
  return MakeClassificationData(64, 8, seed);
}
std::expected<Dataset, std::string> TokenData(uint64_t seed) {
  return MakeTokenCorpus(32, 4, 16, seed);
}
std::expected<Dataset, std::string> RegressionData(uint64_t seed) {
  return MakeRegressionData(64, 16, 3, seed);
}
std::expected<Dataset, std::string> UnlabeledData(uint64_t seed) {
  return MakeUnlabeledData(64, 8, seed);
}

struct Family {
  const char* name;
  std::vector<uint8_t> plan;
  DataMaker data;
};

std::vector<Family> Families() {
  std::vector<Family> out;
  auto add = [&](const char* name, std::expected<CompiledUpdate, std::string> c,
                 DataMaker data) {
    if (!c) {
      ADD_FAILURE(std::string(name) + ": " + c.error());
      return;
    }
    out.push_back({name, c->plan, data});
  };
  {  // MLP, cross-entropy, AdamW, clip + cosine schedule: the classic path
    SmfModel m = MakeMlp(16, 32, 4, 31);
    UpdateConfig c = BaseConfig(16);
    c.optimizer.clip_norm = 0.5f;
    c.optimizer.lr_schedule = LrSchedule::kCosineWithWarmup;
    c.optimizer.warmup_steps = 2;
    c.default_steps = 12;
    add("mlp_xent_adamw_clip_cosine", UpdateCompiler(c).Compile(m), ClassData);
  }
  {  // gradient accumulation: the grad + step programs, kAccumulate on GPU
    SmfModel m = MakeMlp(16, 32, 4, 39);
    UpdateConfig c = BaseConfig(8);
    c.grad_accum_steps = 2;
    c.optimizer.clip_norm = 0.5f;
    add("mlp_xent_grad_accum_2", UpdateCompiler(c).Compile(m), ClassData);
  }
  {  // bf16 frozen weights: the widening GEMM pair with a fused epilogue
    SmfModel m = MakeMlp(16, 32, 4, 40);
    UpdateConfig c = BaseConfig(16);
    c.bf16_base = true;
    add("mlp_xent_bf16_base", UpdateCompiler(c).Compile(m), ClassData);
  }
  {  // same model, SGD, quantized base: the q8 GEMM pair
    SmfModel m = MakeMlp(16, 32, 4, 32);
    UpdateConfig c = BaseConfig(16);
    c.optimizer.kind = OptimizerKind::kSgd;
    c.quantize_base = true;
    add("mlp_xent_sgd_q8", UpdateCompiler(c).Compile(m), ClassData);
  }
  {  // gated net: gelu / silu / mul / layer_norm + fused epilogues
    SmfModel m = MakeGatedNet(16, 24, 4, 33);
    UpdateConfig c = BaseConfig(16);
    add("gated_gelu_silu_layernorm", UpdateCompiler(c).Compile(m), ClassData);
  }
  {  // tiny decoder: rms_norm / rope / attention / add / swiglu
    SmfModel m = MakeTinyDecoder(8, 2, 4, 16, 2, 34);
    UpdateConfig c = BaseConfig(16);
    add("decoder_rmsnorm_rope_attention", UpdateCompiler(c).Compile(m),
        DecoderData);
  }
  {  // the same decoder with the tiled attention family (F3): the four
     // tiled opcodes on the GPU, the stats row in place of the P cache
    SmfModel m = MakeTinyDecoder(8, 2, 4, 16, 2, 34);
    UpdateConfig c = BaseConfig(16);
    c.attention = AttentionKind::kTiled;
    add("decoder_tiled_attention", UpdateCompiler(c).Compile(m), DecoderData);
  }
  {  // token-native decoder: the embedding gather stays on the CPU
    SmfModel m = MakeTinyTokenDecoder(16, 8, 2, 4, 16, 35);
    UpdateConfig c = BaseConfig(16);
    add("token_decoder_embed", UpdateCompiler(c).Compile(m), TokenData);
  }
  {  // MSE regression
    SmfModel m = MakeMlp(16, 32, 3, 36);
    UpdateConfig c = BaseConfig(16);
    c.loss = LossKind::kMse;
    add("mlp_mse", UpdateCompiler(c).Compile(m), RegressionData);
  }
  {  // KL distillation against a teacher (composite of GPU + CPU loss)
    SmfModel s = MakeMlp(8, 12, 4, 37), t = MakeMlp(8, 20, 4, 38);
    UpdateConfig c = BaseConfig(16);
    c.loss = LossKind::kKLDistill;
    c.temperature = 2.0f;
    add("mlp_kl_distill", UpdateCompiler(c).Compile(s, &t), UnlabeledData);
  }
  return out;
}

TEST(MetalBackend, EveryProgramFamilyMatchesCpuAtTolerance) {
  if (Skip()) return;
  for (const Family& f : Families()) {
    auto cpu = TrainOn(BackendKind::kCpu, f.plan, f.data, 8);
    auto gpu = TrainOn(BackendKind::kMetal, f.plan, f.data, 8);
    ASSERT_OK(cpu);
    ASSERT_OK(gpu);
    std::printf("  [ %-32s ] metal: %s\n", f.name, gpu->device.c_str());
    // Losses: GPU f32 reductions vs the CPU's double partials, compounded
    // over 8 steps of AdamW — the per-backend doctrine prices this at
    // tolerance, and the release gate (#65) at 1% after 300 steps.
    ExpectClose((std::string(f.name) + " loss curve").c_str(), gpu->curve,
                cpu->curve, 2e-3, 1e-4);
    EXPECT_NEAR(gpu->eval_loss, cpu->eval_loss,
                1e-4 + 2e-3 * std::fabs(cpu->eval_loss));
    // The persistent segment: adapters and optimizer moments. Second
    // moments are squares of tiny gradients, hence the absolute floor.
    ExpectClose((std::string(f.name) + " persistent").c_str(), gpu->persistent,
                cpu->persistent, 5e-3, 1e-6);
  }
}

TEST(MetalBackend, IsBitwiseReproducibleRunToRun) {
  if (Skip()) return;
  SmfModel m = MakeTinyDecoder(8, 2, 4, 16, 2, 41);
  UpdateConfig c = BaseConfig(16);
  c.optimizer.clip_norm = 1.0f;
  auto compiled = UpdateCompiler(c).Compile(m);
  ASSERT_OK(compiled);
  auto first = TrainOn(BackendKind::kMetal, compiled->plan, DecoderData, 20);
  auto again = TrainOn(BackendKind::kMetal, compiled->plan, DecoderData, 20);
  ASSERT_OK(first);
  ASSERT_OK(again);
  ASSERT_EQ(first->curve.size(), 20u);
  EXPECT_EQ(std::memcmp(first->curve.data(), again->curve.data(),
                        first->curve.size() * sizeof(float)),
            0);
  EXPECT_EQ(first->eval_loss, again->eval_loss);
  EXPECT_TRUE(first->persistent == again->persistent);
}

TEST(MetalBackend, ZeroCopyResidencyWhenThePlanIsPageAligned) {
  if (Skip()) return;
  SmfModel m = MakeMlp(16, 32, 4, 42);
  auto compiled = UpdateCompiler(BaseConfig(16)).Compile(m);
  ASSERT_OK(compiled);
  // A page-aligned copy of the blob (what the .incbin stub produces) lets
  // the backend wrap rodata zero-copy; the heap vector forces the copy.
  ASSERT_EQ(compiled->plan.size() % kSeeuRodataAlignment, 0u);
  void* aligned =
      std::aligned_alloc(kSeeuRodataAlignment, compiled->plan.size());
  ASSERT_TRUE(aligned != nullptr);
  std::memcpy(aligned, compiled->plan.data(), compiled->plan.size());
  {
    UpdateEngine engine;
    ASSERT_OK(engine.SelectBackend(BackendKind::kMetal));
    ASSERT_OK(engine.LoadFromMemory(static_cast<const uint8_t*>(aligned),
                                    compiled->plan.size()));
    EXPECT_STR_CONTAINS(engine.backend_device(), "zero-copy");
  }
  {
    std::vector<uint8_t> shifted(compiled->plan.size() + 64);
    std::memcpy(shifted.data() + 64, compiled->plan.data(),
                compiled->plan.size());
    UpdateEngine engine;
    ASSERT_OK(engine.SelectBackend(BackendKind::kMetal));
    ASSERT_OK(
        engine.LoadFromMemory(shifted.data() + 64, compiled->plan.size()));
    EXPECT_STR_CONTAINS(engine.backend_device(), "copied");
  }
  std::free(aligned);
}

TEST(MetalBackend, CpuInstructionsWaitForThePendingGpuWorkTheyTouch) {
  if (Skip()) return;
  auto metal = CreateMetalBackend();
  ASSERT_OK(metal);
  // A 16 KiB arena; slots (bytes): a @0, c @512, b @2048 (zeros), loss
  // @3072, d @4096, e @5120 (the table's 32 values), seed @6144 (16.0).
  // Rodata: a [4][8] table (bound; nothing reads it).
  constexpr size_t kArenaBytes = 16384;
  uint8_t* arena =
      static_cast<uint8_t*>(std::aligned_alloc(16384, kArenaBytes));
  ASSERT_TRUE(arena != nullptr);
  std::memset(arena, 0, kArenaBytes);
  std::vector<float> table(32);
  for (size_t i = 0; i < 32; ++i) table[i] = 0.25f * static_cast<float>(i);
  std::memcpy(arena + 5120, table.data(), 32 * sizeof(float));
  const float seed = 16.0f;
  std::memcpy(arena + 6144, &seed, sizeof(seed));
  ASSERT_OK((*metal)->Bind(
      arena, kArenaBytes, reinterpret_cast<const uint8_t*>(table.data()),
      table.size() * sizeof(float), table.size() * sizeof(float)));
  auto f32 = [](float v) { return uint64_t{std::bit_cast<uint32_t>(v)}; };
  UpdateInstruction fill;  // GPU: a = 2.0
  fill.opcode = static_cast<uint16_t>(OpCode::kFill);
  fill.in[0] = MakeArenaRef(0);
  fill.in[1] = f32(2.0f);
  fill.out[0] = 32;
  UpdateInstruction scale;  // GPU: c = 3 * a  (reads a)
  scale.opcode = static_cast<uint16_t>(OpCode::kScale);
  scale.in[0] = MakeArenaRef(0);
  scale.in[1] = MakeArenaRef(512);
  scale.in[2] = f32(3.0f);
  scale.out[0] = 32;
  // CPU-resident (the MSE family stays on the CPU; the gather moved to
  // the GPU with F8): a = 2 * seed * (e - b) / 32 = e (WRITES a: must
  // wait for the scale that reads it).
  UpdateInstruction grad;
  grad.opcode = static_cast<uint16_t>(OpCode::kMseBwd);
  grad.in[0] = MakeArenaRef(5120);
  grad.in[1] = MakeArenaRef(2048);
  grad.in[2] = MakeArenaRef(6144);
  grad.in[3] = MakeArenaRef(0);
  grad.out[0] = 32;
  UpdateInstruction mse;  // CPU: loss = mean((a - b)^2) (reads a)
  mse.opcode = static_cast<uint16_t>(OpCode::kMseFwd);
  mse.in[0] = MakeArenaRef(0);
  mse.in[1] = MakeArenaRef(2048);
  mse.in[2] = MakeArenaRef(3072);
  mse.out[0] = 32;
  UpdateInstruction half;  // GPU: d = 0.5 * c
  half.opcode = static_cast<uint16_t>(OpCode::kScale);
  half.in[0] = MakeArenaRef(512);
  half.in[1] = MakeArenaRef(4096);
  half.in[2] = f32(0.5f);
  half.out[0] = 32;
  StepParams params;
  for (const UpdateInstruction* ins : {&fill, &scale, &grad, &mse, &half})
    ASSERT_OK((*metal)->Execute(*ins, params));
  ASSERT_OK((*metal)->Flush());
  const float* a = reinterpret_cast<const float*>(arena);
  const float* c = reinterpret_cast<const float*>(arena + 512);
  const float* d = reinterpret_cast<const float*>(arena + 4096);
  double want_loss = 0.0;
  for (size_t r = 0; r < 4; ++r)
    for (size_t j = 0; j < 8; ++j) {
      const float t = table[r * 8 + j];
      EXPECT_EQ(a[r * 8 + j], t);  // the CPU write landed after the scale read
      want_loss += static_cast<double>(t) * t;
    }
  for (size_t i = 0; i < 32; ++i) {
    EXPECT_EQ(c[i], 6.0f);  // scaled the 2.0 fill, not the gathered rows
    EXPECT_EQ(d[i], 3.0f);
  }
  EXPECT_NEAR(*reinterpret_cast<const float*>(arena + 3072), want_loss / 32.0,
              1e-5);
  std::free(arena);
}

// --- Kernel-level twins: one instruction stream on both backends --------------
// The GEMM family and the attention family have shape-dependent kernel
// selection on the GPU (64x64 simdgroup tiles with split-K, the three
// skinny forms, the batched strided form the attention primitives use),
// so each selection path is driven against the CPU reference on the
// SAME arena bytes and compared at tolerance.

struct Twin {
  std::vector<float> cpu, gpu;
  // The instructions each backend ran on a relaxed kernel (review F42).
  uint64_t cpu_relaxed = 0, gpu_relaxed = 0;
};

// Runs `program` on the CPU and on Metal over identical arena/rodata
// contents (arena floats, rodata bytes); returns both final arenas.
std::expected<Twin, std::string> RunTwin(
    const std::vector<UpdateInstruction>& program,
    const std::vector<float>& arena_init, const std::vector<uint8_t>& rodata) {
  Twin twin;
  for (int which = 0; which < 2; ++which) {
    auto backend =
        which == 0
            ? std::expected<std::unique_ptr<ExecutorBackend>, std::string>(
                  CreateCpuBackend())
            : CreateMetalBackend();
    if (!backend) return std::unexpected(backend.error());
    const size_t bytes =
        (arena_init.size() * sizeof(float) + 16383) & ~size_t{16383};
    uint8_t* arena = static_cast<uint8_t*>(std::aligned_alloc(16384, bytes));
    if (!arena) return std::unexpected("aligned_alloc failed");
    std::memset(arena, 0, bytes);
    std::memcpy(arena, arena_init.data(), arena_init.size() * sizeof(float));
    if (auto r = (*backend)->Bind(arena, bytes, rodata.data(), rodata.size(),
                                  rodata.size());
        !r) {
      std::free(arena);
      return std::unexpected(r.error());
    }
    StepParams params;
    for (const auto& ins : program)
      if (auto r = (*backend)->Execute(ins, params); !r) {
        std::free(arena);
        return std::unexpected(r.error());
      }
    if (auto r = (*backend)->Flush(); !r) {
      std::free(arena);
      return std::unexpected(r.error());
    }
    std::vector<float>& out = which == 0 ? twin.cpu : twin.gpu;
    out.resize(arena_init.size());
    std::memcpy(out.data(), arena, arena_init.size() * sizeof(float));
    (which == 0 ? twin.cpu_relaxed : twin.gpu_relaxed) =
        (*backend)->relaxed_executions();
    backend->reset();  // unbind before the arena goes away
    std::free(arena);
  }
  return twin;
}

void ExpectRangeClose(const char* what, const Twin& t, size_t first,
                      size_t count, double rel, double abs_floor) {
  std::vector<float> g(t.gpu.begin() + first, t.gpu.begin() + first + count);
  std::vector<float> c(t.cpu.begin() + first, t.cpu.begin() + first + count);
  ExpectClose(what, g, c, rel, abs_floor);
}

uint64_t F32Bits(float v) { return uint64_t{std::bit_cast<uint32_t>(v)}; }

TEST(MetalBackend, RopeTableAndEmbeddingGatherRunOnTheGpu) {
  if (Skip()) return;
  // F8 (#139): the angle table (45) and the gather (41) were the last
  // CPU-resident instructions of a SmolLM-shaped train program — the
  // table, written into a transient the GPU had just used, drained the
  // queue every step. On the GPU the table is the rotation kernels' own
  // recurrence, so a rotation through it computes the bits of one that
  // recomputes; the gather is exact on both backends.
  constexpr uint32_t B = 2, S = 16, H = 3, d = 8, V = 5, T = 6;
  const float base = 10000.0f;
  // Arena (floats): x @0 [B*S, H*d] = 384, table @512 [S, d/2, 2] = 128,
  // y via the table @1024, y recomputed @2048, tokens @3072 (i32 [T]),
  // the gathered rows @3584 [T, d].
  std::vector<float> arena(4096, 0.0f);
  std::mt19937_64 rng(2026);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  for (size_t i = 0; i < size_t{B} * S * H * d; ++i) arena[i] = unit(rng);
  const int32_t tokens[T] = {4, 0, 2, 2, 1, 3};
  for (size_t t = 0; t < T; ++t)
    arena[3072 + t] = std::bit_cast<float>(tokens[t]);
  std::vector<uint8_t> rodata(size_t{V} * d * 4);
  std::vector<float> rows(size_t{V} * d);
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i] = unit(rng);
    std::memcpy(rodata.data() + i * 4, &rows[i], 4);
  }
  UpdateInstruction table;
  table.opcode = static_cast<uint16_t>(OpCode::kRopeTable);
  table.in[0] = MakeArenaRef(512 * 4);
  table.out[0] = (uint64_t{S} << 32) | d;
  table.out[1] = F32Bits(base);
  UpdateInstruction via;
  via.opcode = static_cast<uint16_t>(OpCode::kRopeFwd);
  via.in[0] = MakeArenaRef(0);
  via.in[1] = MakeArenaRef(1024 * 4);
  via.in[2] = MakeArenaRef(512 * 4);
  via.out[0] = (uint64_t{B} << 32) | S;
  via.out[1] = (uint64_t{H} << 32) | d;
  via.out[2] = F32Bits(base);
  UpdateInstruction direct = via;
  direct.in[1] = MakeArenaRef(2048 * 4);
  direct.in[2] = kNullRef;
  UpdateInstruction embed;
  embed.opcode = static_cast<uint16_t>(OpCode::kEmbedFwd);
  embed.in[0] = MakeArenaRef(3072 * 4);
  embed.in[1] = MakeRodataRef(0);
  embed.in[2] = MakeArenaRef(3584 * 4);
  embed.out[0] = T;
  embed.out[1] = (uint64_t{V} << 32) | d;
  auto twin = RunTwin({table, via, direct, embed}, arena, rodata);
  ASSERT_OK(twin);
  EXPECT_EQ(std::memcmp(&twin->gpu[1024], &twin->gpu[2048], 384 * 4), 0);
  ExpectRangeClose("rope table", *twin, 512, 128, 1e-5, 1e-5);
  ExpectRangeClose("rope through the table", *twin, 1024, 384, 1e-5, 1e-5);
  EXPECT_EQ(std::memcmp(&twin->gpu[3584], &twin->cpu[3584], size_t{T} * d * 4),
            0);
  for (size_t t = 0; t < T; ++t)
    for (size_t j = 0; j < d; ++j)
      EXPECT_EQ(twin->gpu[3584 + t * d + j],
                rows[static_cast<size_t>(tokens[t]) * d + j]);
}

TEST(MetalBackend, TiledAttentionMatchesCpuAndIsBitwiseRunToRun) {
  if (Skip()) return;
  // F3 (#131): the four tiled opcodes on the GPU — one simdgroup per
  // query or key row, every probability recomputed, the lanes' shares
  // combined by a fixed tree — against the CPU family at tolerance (the
  // CPU accumulates its dots and sums in double, serially), and bitwise
  // against themselves. Ragged S (> 32, not a multiple of 32), a head
  // width above 64 (two column blocks), and one of 16.
  struct Shape {
    uint32_t B, S, H, d;
  };
  for (const Shape sh :
       {Shape{2, 40, 2, 16}, Shape{1, 130, 3, 48}, Shape{1, 70, 2, 96}}) {
    const size_t n = size_t{sh.B} * sh.S * sh.H * sh.d;
    const size_t rows = size_t{sh.B} * sh.H * sh.S;
    // Arena (floats): q, k, v, dO, o, stats [rows, 4], dq, dk, dv.
    const size_t q_at = 0, k_at = n, v_at = 2 * n, do_at = 3 * n, o_at = 4 * n;
    const size_t st_at = 5 * n, dq_at = st_at + rows * 4, dk_at = dq_at + n,
                 dv_at = dk_at + n, total = dv_at + n;
    std::vector<float> arena(total, 0.0f);
    std::mt19937_64 rng(2028 + sh.S);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (size_t i = 0; i < 4 * n; ++i) arena[i] = unit(rng);
    auto ref = [](size_t floats) { return MakeArenaRef(floats * 4); };
    UpdateInstruction fwd;
    fwd.opcode = static_cast<uint16_t>(OpCode::kAttnFwdTiled);
    fwd.in[0] = ref(q_at);
    fwd.in[1] = ref(k_at);
    fwd.in[2] = ref(v_at);
    fwd.in[3] = ref(o_at);
    fwd.out[0] = ref(st_at);
    fwd.out[1] = (uint64_t{sh.B} << 32) | sh.S;
    fwd.out[2] = (uint64_t{sh.H} << 32) | sh.d;
    auto bwd = [&](OpCode op, size_t result) {
      UpdateInstruction ins;
      ins.opcode = static_cast<uint16_t>(op);
      ins.in[0] = ref(q_at);
      ins.in[1] = ref(k_at);
      ins.in[2] = ref(v_at);
      ins.in[3] = ref(do_at);
      ins.out[0] = ref(st_at);
      ins.out[1] = ref(result);
      ins.out[2] = PackAttnGeometry(sh.B, sh.S, sh.H, sh.d);
      return ins;
    };
    const std::vector<UpdateInstruction> program = {
        fwd, bwd(OpCode::kAttnDQTiled, dq_at), bwd(OpCode::kAttnDKTiled, dk_at),
        bwd(OpCode::kAttnDVTiled, dv_at)};
    auto twin = RunTwin(program, arena, {});
    ASSERT_OK(twin);
    auto again = RunTwin(program, arena, {});
    ASSERT_OK(again);
    const std::string tag = std::to_string(sh.B) + "x" + std::to_string(sh.S) +
                            "x" + std::to_string(sh.H) + "x" +
                            std::to_string(sh.d);
    ExpectRangeClose((tag + " o").c_str(), *twin, o_at, n, 1e-4, 1e-5);
    ExpectRangeClose((tag + " stats").c_str(), *twin, st_at, rows * 4, 1e-4,
                     1e-5);
    ExpectRangeClose((tag + " dq").c_str(), *twin, dq_at, n, 1e-4, 1e-5);
    ExpectRangeClose((tag + " dk").c_str(), *twin, dk_at, n, 1e-4, 1e-5);
    ExpectRangeClose((tag + " dv").c_str(), *twin, dv_at, n, 1e-4, 1e-5);
    EXPECT_EQ(std::memcmp(&twin->gpu[o_at], &again->gpu[o_at],
                          (total - o_at) * sizeof(float)),
              0);
  }
}

TEST(MetalBackend, RelaxedTiledAttentionMatchesCpuAndIsBitwiseRunToRun) {
  if (Skip()) return;
  // F3 (#131) design item 2, plan v20: the four tiled opcodes under
  // kFlagRelaxed take the matrix-tile form at head widths <= 64 — the
  // blocked passes with every block's products on simdgroup_matrix tiles —
  // against the CPU family at the same tolerance the exact kernels meet,
  // bitwise against themselves, and counted as relaxed executions. The CPU
  // ignores the bit: its bytes are the exact program's. Shapes: ragged S
  // under one 32-row block and across several (40, 130, 300), the d = 64 a
  // SmolLM head has, d = 16 and 48 (zero-padded columns), and d = 96, which
  // keeps the exact per-row form and counts nothing.
  struct Shape {
    uint32_t B, S, H, d;
  };
  for (const Shape sh :
       {Shape{2, 40, 2, 16}, Shape{1, 130, 3, 48}, Shape{1, 300, 2, 64},
        Shape{2, 33, 1, 64}, Shape{1, 70, 2, 96}}) {
    const size_t n = size_t{sh.B} * sh.S * sh.H * sh.d;
    const size_t rows = size_t{sh.B} * sh.H * sh.S;
    const size_t q_at = 0, k_at = n, v_at = 2 * n, do_at = 3 * n, o_at = 4 * n;
    const size_t st_at = 5 * n, dq_at = st_at + rows * 4, dk_at = dq_at + n,
                 dv_at = dk_at + n, total = dv_at + n;
    std::vector<float> arena(total, 0.0f);
    std::mt19937_64 rng(4077 + sh.S + sh.d);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (size_t i = 0; i < 4 * n; ++i) arena[i] = unit(rng);
    auto ref = [](size_t floats) { return MakeArenaRef(floats * 4); };
    auto program_with = [&](uint16_t flags) {
      UpdateInstruction fwd;
      fwd.opcode = static_cast<uint16_t>(OpCode::kAttnFwdTiled);
      fwd.flags = flags;
      fwd.in[0] = ref(q_at);
      fwd.in[1] = ref(k_at);
      fwd.in[2] = ref(v_at);
      fwd.in[3] = ref(o_at);
      fwd.out[0] = ref(st_at);
      fwd.out[1] = (uint64_t{sh.B} << 32) | sh.S;
      fwd.out[2] = (uint64_t{sh.H} << 32) | sh.d;
      std::vector<UpdateInstruction> program = {fwd};
      for (const auto& [op, result] :
           {std::pair{OpCode::kAttnDQTiled, dq_at},
            std::pair{OpCode::kAttnDKTiled, dk_at},
            std::pair{OpCode::kAttnDVTiled, dv_at}}) {
        UpdateInstruction ins;
        ins.opcode = static_cast<uint16_t>(op);
        ins.flags = flags;
        ins.in[0] = ref(q_at);
        ins.in[1] = ref(k_at);
        ins.in[2] = ref(v_at);
        ins.in[3] = ref(do_at);
        ins.out[0] = ref(st_at);
        ins.out[1] = ref(result);
        ins.out[2] = PackAttnGeometry(sh.B, sh.S, sh.H, sh.d);
        program.push_back(ins);
      }
      return program;
    };
    const auto relaxed = program_with(kFlagRelaxed);
    auto twin = RunTwin(relaxed, arena, {});
    ASSERT_OK(twin);
    auto again = RunTwin(relaxed, arena, {});
    ASSERT_OK(again);
    auto exact = RunTwin(program_with(0), arena, {});
    ASSERT_OK(exact);
    const std::string tag = std::to_string(sh.B) + "x" + std::to_string(sh.S) +
                            "x" + std::to_string(sh.H) + "x" +
                            std::to_string(sh.d) + " relaxed";
    ExpectRangeClose((tag + " o").c_str(), *twin, o_at, n, 1e-4, 1e-5);
    ExpectRangeClose((tag + " stats").c_str(), *twin, st_at, rows * 4, 1e-4,
                     1e-5);
    ExpectRangeClose((tag + " dq").c_str(), *twin, dq_at, n, 1e-4, 1e-5);
    ExpectRangeClose((tag + " dk").c_str(), *twin, dk_at, n, 1e-4, 1e-5);
    ExpectRangeClose((tag + " dv").c_str(), *twin, dv_at, n, 1e-4, 1e-5);
    EXPECT_EQ(std::memcmp(&twin->gpu[o_at], &again->gpu[o_at],
                          (total - o_at) * sizeof(float)),
              0);
    // The CPU takes no permission: its bytes are the exact program's.
    EXPECT_EQ(
        std::memcmp(twin->cpu.data(), exact->cpu.data(), total * sizeof(float)),
        0);
    EXPECT_EQ(twin->cpu_relaxed, 0u);
    EXPECT_EQ(exact->gpu_relaxed, 0u);
    EXPECT_EQ(twin->gpu_relaxed, sh.d <= 64 ? 4u : 0u);
  }
}

TEST(MetalBackend, GemmShapesMatchCpuOnEveryKernelPath) {
  if (Skip()) return;
  struct Shape {
    uint32_t m, n, k;
    const char* path;
  };
  // Each shape selects a different GPU kernel: the tiled kernel on a
  // ragged edge, its split-K form (few tiles, long K), the K<=8 per-
  // element form, the N<=8 simdgroup-per-row form, the M<=8 simdgroup-
  // per-column form and its wide-N per-thread form.
  const Shape shapes[] = {
      {64, 64, 64, "tiled, exact tiles"},
      {100, 70, 50, "tiled, ragged"},
      {129, 65, 33, "tiled, ragged + odd K"},
      {200, 300, 4100, "tiled, split-K"},
      {512, 576, 8, "K<=8 per element"},
      {512, 8, 576, "N<=8 simdgroup rows"},
      {8, 576, 512, "M<=8 simdgroup columns"},
      {8, 4200, 64, "M<=8 per-thread columns"},
      {33, 17, 20, "tiled, tiny ragged"},
      // F7 step 3: the four-output small form's ragged tail (N % 4 != 0)
      // and scalar write-back, the 8-accumulator rows form below rank 8
      // (N < 8: clamped columns, the vector B path refused), and the
      // staged columns form's clamp (M < 8).
      {100, 70, 8, "K<=8, ragged N"},
      {512, 5, 576, "N<8 simdgroup rows (staged for tn)"},
      {5, 576, 512, "M<8 simdgroup columns (staged for nn/tn)"},
      // A dimension of 9 to 16 — an adapter of rank 12 or 16 — takes the
      // tile kernels (kGemmSkinnyKernelDim, 2026-12-03: the skinny forms
      // are built for rank 8 and ran their sixteen-accumulator generic form
      // from 9 up, slower than the tiles). Each of K, N and M at 9, 12 and
      // 16, with the split-K form a thin output brings, one tile wide or
      // tall, and a wide N.
      {512, 576, 16, "K=16 on the tiles"},
      {512, 576, 9, "K=9 on the tiles"},
      {100, 70, 12, "K=12, ragged N"},
      {512, 16, 576, "N=16 on the tiles (one tile wide, split-K)"},
      {512, 12, 576, "N=12 on the tiles"},
      {16, 576, 512, "M=16 on the tiles (one tile tall, split-K)"},
      {9, 576, 512, "M=9 on the tiles"},
      {16, 4200, 64, "M=16, wide N"},
      // A very long K takes a split per 4,096 past the cap of sixteen
      // (kGemmMaxLongSplits, 2026-12-04): seventeen here, the last ragged.
      {70, 100, 73000, "tiled, seventeen splits of a very long K"},
  };
  enum Kind { kF32, kQ8, kBF16 };
  struct Variant {
    OpCode op;
    Kind kind;
    bool at, bt, acc;
    uint16_t flags;
    const char* name;
    float alpha = 1.0f;  // v19: the f32 forms' imm word
  };
  const Variant variants[] = {
      {OpCode::kGemmNN, kF32, false, false, false, 0, "nn"},
      {OpCode::kGemmNN, kF32, false, false, false,
       static_cast<uint16_t>(kFlagEpilogueBias |
                             (static_cast<uint16_t>(EpilogueAct::kSilu)
                              << kFlagEpilogueActShift)),
       "nn+bias+silu"},
      {OpCode::kGemmNT, kF32, false, true, false, 0, "nt"},
      {OpCode::kGemmTN, kF32, true, false, false, 0, "tn"},
      // The GEMM addend (v14): C = D + A@B, D at the "bias" slot's offset
      // widened to M*N floats below.
      {OpCode::kGemmNN, kF32, false, false, false, kFlagGemmAddend,
       "nn+addend"},
      {OpCode::kGemmNT, kF32, false, true, false, kFlagGemmAddend, "nt+addend"},
      {OpCode::kGemmTN, kF32, true, false, false, kFlagGemmAddend, "tn+addend"},
      // The GEMM alpha (v19): the f32 forms' imm word, on its own and
      // beside the addend (a LoRA site's forward).
      {OpCode::kGemmNN, kF32, false, false, false, 0, "nn+alpha", 2.0f},
      {OpCode::kGemmNN, kF32, false, false, false, kFlagGemmAddend,
       "nn+alpha+addend", 0.75f},
      {OpCode::kGemmNT, kF32, false, true, false, 0, "nt+alpha", 2.0f},
      {OpCode::kGemmTN, kF32, true, false, false, 0, "tn+alpha", 0.75f},
      {OpCode::kGemmAccNN, kF32, false, false, true, 0, "acc"},
      {OpCode::kGemmNNQ8, kQ8, false, false, false, 0, "nn.q8"},
      {OpCode::kGemmNTQ8, kQ8, false, true, false, 0, "nt.q8"},
      // v17: per-column scales (a rodata vector in slot 3).
      {OpCode::kGemmNNQ8, kQ8, false, false, false,
       static_cast<uint16_t>(kFlagQ8ColScale |
                             (static_cast<uint16_t>(EpilogueAct::kGelu)
                              << kFlagEpilogueActShift)),
       "nn.q8.cols+gelu"},
      {OpCode::kGemmNTQ8, kQ8, false, true, false, kFlagQ8ColScale,
       "nt.q8.cols"},
      {OpCode::kGemmNNBF16, kBF16, false, false, false,
       static_cast<uint16_t>(kFlagEpilogueBias), "nn.bf16+bias"},
      {OpCode::kGemmNTBF16, kBF16, false, true, false, 0, "nt.bf16"},
  };
  std::mt19937_64 rng(2026);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  for (const Shape& sh : shapes) {
    for (const Variant& v : variants) {
      // Twice per case: operands at 16-byte-aligned offsets (the vector
      // load path) and at 4-byte offsets (the scalar path).
      for (uint32_t skew : {0u, 4u}) {
        // The very long K runs each kernel and weight form once: its
        // addend, alpha and unaligned cases are the finish kernel's and
        // the loads', covered at 4,100 (the sanitizer run on CI's
        // software GPU took 1.5 minutes longer with all 36).
        if (sh.k > 65536 &&
            (skew != 0 || (v.flags & kFlagGemmAddend) || v.alpha != 1.0f))
          continue;
        const size_t a_elems = size_t{sh.m} * sh.k,
                     b_elems = size_t{sh.k} * sh.n;
        const size_t c_elems = size_t{sh.m} * sh.n;
        const uint64_t a_off = skew,
                       c_off = 64 * ((a_off + a_elems * 4 + 63) / 64);
        const uint64_t bias_off = 64 * ((c_off + c_elems * 4 + 63) / 64);
        // Room for the bias (N floats) or the addend (M*N floats) there.
        const size_t arena_floats = (bias_off + c_elems * 4 + 64) / 4;
        std::vector<float> arena(arena_floats);
        for (auto& x : arena) x = unit(rng);  // C starts non-zero (Acc)
        const size_t elem = v.kind == kQ8 ? 1 : v.kind == kBF16 ? 2 : 4;
        // Per-column scales ride after B, f32-aligned: N floats for the NN
        // form, K for the NT form (W read as [N, K]).
        const bool cols = (v.flags & kFlagQ8ColScale) != 0;
        const size_t scale_n = v.bt ? sh.k : sh.n;
        const size_t scale_off = (skew + b_elems * elem + 3) & ~size_t{3};
        std::vector<uint8_t> rodata(cols ? scale_off + scale_n * 4
                                         : skew + b_elems * elem);
        if (cols)
          for (size_t i = 0; i < scale_n; ++i) {
            const float sc = 0.002f + 0.0001f * static_cast<float>(i % 97);
            std::memcpy(rodata.data() + scale_off + i * 4, &sc, 4);
          }
        for (size_t i = 0; i < b_elems; ++i) {
          const float x = unit(rng);
          uint8_t* dst = rodata.data() + skew + i * elem;
          if (v.kind == kF32)
            std::memcpy(dst, &x, 4);
          else if (v.kind == kQ8)
            dst[0] = static_cast<uint8_t>(static_cast<int8_t>(x * 100.0f));
          else {
            const uint16_t b =
                static_cast<uint16_t>(std::bit_cast<uint32_t>(x) >> 16);
            std::memcpy(dst, &b, 2);
          }
        }
        UpdateInstruction ins;
        ins.opcode = static_cast<uint16_t>(v.op);
        ins.flags = v.flags;
        if (v.alpha != 1.0f) ins.imm = std::bit_cast<uint32_t>(v.alpha);
        ins.in[0] = MakeArenaRef(a_off);
        ins.in[1] = MakeRodataRef(skew);
        ins.in[2] = MakeArenaRef(c_off);
        if (v.flags & (kFlagEpilogueBias | kFlagGemmAddend))
          ins.in[3] = MakeArenaRef(bias_off);
        else if (cols)
          ins.in[3] = MakeRodataRef(scale_off);
        else if (v.kind == kQ8)
          ins.in[3] = F32Bits(0.01f);
        else if (v.acc)
          ins.in[3] = F32Bits(0.5f);
        ins.out[0] = sh.m;
        ins.out[1] = sh.n;
        ins.out[2] = sh.k;
        auto twin = RunTwin({ins}, arena, rodata);
        ASSERT_OK(twin);
        const std::string what =
            std::string(v.name) + " " + sh.path + " " + std::to_string(sh.m) +
            "x" + std::to_string(sh.n) + "x" + std::to_string(sh.k) +
            (skew ? " (scalar path)" : " (vector path)");
        // f32 sums of unit products in different orders: the floor is for
        // K up to 4,100 and grows with K past it (the 73,000-long sums
        // differ by up to 7e-4; a dropped split by tens).
        const double floor = 2e-4 * std::max(1.0, sh.k / 4100.0);
        ExpectRangeClose(what.c_str(), *twin, c_off / 4, c_elems, 2e-4, floor);
      }
    }
  }
}

TEST(MetalBackend, RelaxedGemmsMatchCpuAtTheBf16Tolerance) {
  // Plan v18: the six frozen-weight GEMMs under kFlagRelaxed run on the
  // Metal 4 tensor-op family (bf16-rounded activations, exact weights)
  // where it built, and on the exact kernels where it did not — either way
  // against the exact CPU result at the tolerance one bf16 rounding of the
  // activation implies, on every epilogue the family takes (bias, act, the
  // NN and NT per-column int8 scales, the addend), on ragged and split-K
  // shapes, and skinny shapes (where the exact kernels always serve). The
  // GPU result is bitwise across two runs.
  if (Skip()) return;
  auto backend = CreateMetalBackend();
  ASSERT_OK(backend);
  const bool tensor_ops =
      (*backend)->device().find("Metal 4 tensor-op library available") !=
      std::string::npos;
  backend->reset();
  struct Shape {
    uint32_t m, n, k;
  };
  // {200, 300, 4100} is split-K on both families: five relaxed slabs of
  // 1,024 with a last slab of four. The three after the skinny shape are
  // the relaxed split's edges (2026-12-04): exactly two slabs, one element
  // short of two (the unsplit dispatch), and a ragged third.
  const Shape shapes[] = {{64, 64, 64},    {129, 65, 33}, {200, 300, 4100},
                          {512, 8, 576},   {33, 17, 20},  {70, 100, 2048},
                          {70, 100, 2047}, {65, 33, 3001}};
  enum Kind { kF32, kQ8, kBF16 };
  struct Variant {
    OpCode op;
    Kind kind;
    bool bt;
    uint16_t flags;
    const char* name;
  };
  const uint16_t rx = kFlagRelaxed;
  const Variant variants[] = {
      {OpCode::kGemmNN, kF32, false, rx, "nn.rx"},
      {OpCode::kGemmNN, kF32, false,
       static_cast<uint16_t>(rx | kFlagEpilogueBias |
                             (static_cast<uint16_t>(EpilogueAct::kSilu)
                              << kFlagEpilogueActShift)),
       "nn.rx+bias+silu"},
      {OpCode::kGemmNN, kF32, false,
       static_cast<uint16_t>(rx | kFlagGemmAddend), "nn.rx+addend"},
      {OpCode::kGemmNT, kF32, true, rx, "nt.rx"},
      {OpCode::kGemmNT, kF32, true, static_cast<uint16_t>(rx | kFlagGemmAddend),
       "nt.rx+addend"},
      {OpCode::kGemmNNQ8, kQ8, false, rx, "nn.q8.rx"},
      {OpCode::kGemmNNQ8, kQ8, false,
       static_cast<uint16_t>(rx | kFlagQ8ColScale |
                             (static_cast<uint16_t>(EpilogueAct::kGelu)
                              << kFlagEpilogueActShift)),
       "nn.q8.rx.cols+gelu"},
      {OpCode::kGemmNTQ8, kQ8, true, rx, "nt.q8.rx"},
      {OpCode::kGemmNTQ8, kQ8, true,
       static_cast<uint16_t>(rx | kFlagQ8ColScale), "nt.q8.rx.cols"},
      {OpCode::kGemmNNBF16, kBF16, false,
       static_cast<uint16_t>(rx | kFlagEpilogueBias), "nn.bf16.rx+bias"},
      {OpCode::kGemmNTBF16, kBF16, true, rx, "nt.bf16.rx"},
  };
  std::mt19937_64 rng(2027);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  size_t relaxed_differs = 0, cases = 0;
  for (const Shape& sh : shapes) {
    for (const Variant& v : variants) {
      const size_t a_elems = size_t{sh.m} * sh.k, b_elems = size_t{sh.k} * sh.n;
      const size_t c_elems = size_t{sh.m} * sh.n;
      const uint64_t a_off = 0, c_off = 64 * ((a_elems * 4 + 63) / 64);
      const uint64_t bias_off = 64 * ((c_off + c_elems * 4 + 63) / 64);
      const size_t arena_floats = (bias_off + c_elems * 4 + 64) / 4;
      std::vector<float> arena(arena_floats, 0.0f);
      for (size_t i = 0; i < a_elems; ++i) arena[a_off / 4 + i] = unit(rng);
      for (size_t i = 0; i < c_elems; ++i)
        arena[bias_off / 4 + i] = 0.5f * unit(rng);
      // B in rodata: f32 [K, N] (or [N, K]), int8 levels, or bf16 bits;
      // the int8 forms' per-column scales follow at a 64-byte boundary.
      const size_t scales = v.bt ? sh.k : sh.n;
      std::vector<uint8_t> rodata;
      const size_t b_bytes = b_elems * (v.kind == kF32    ? 4
                                        : v.kind == kBF16 ? 2
                                                          : 1);
      const uint64_t scale_off = 64 * ((b_bytes + 63) / 64);
      rodata.resize(scale_off + scales * 4, 0);
      for (size_t i = 0; i < b_elems; ++i) {
        const float x = unit(rng);
        if (v.kind == kF32) {
          std::memcpy(&rodata[i * 4], &x, 4);
        } else if (v.kind == kBF16) {
          const uint16_t h =
              static_cast<uint16_t>(std::bit_cast<uint32_t>(x) >> 16);
          std::memcpy(&rodata[i * 2], &h, 2);
        } else {
          rodata[i] = static_cast<uint8_t>(
              static_cast<int8_t>(std::lround(x * 100.0f)));
        }
      }
      for (size_t i = 0; i < scales; ++i) {
        const float sc = 0.01f * (1.0f + 0.5f * (i % 7));
        std::memcpy(&rodata[scale_off + i * 4], &sc, 4);
      }
      UpdateInstruction ins;
      ins.opcode = static_cast<uint16_t>(v.op);
      ins.flags = v.flags;
      ins.in[0] = MakeArenaRef(a_off);
      ins.in[1] = MakeRodataRef(0);
      ins.in[2] = MakeArenaRef(c_off);
      ins.in[3] = (v.flags & kFlagQ8ColScale) ? MakeRodataRef(scale_off)
                  : (v.flags & (kFlagEpilogueBias | kFlagGemmAddend))
                      ? MakeArenaRef(bias_off)
                  : v.kind == kQ8 ? F32Bits(0.02f)
                                  : kNullRef;
      ins.out[0] = sh.m;
      ins.out[1] = sh.n;
      ins.out[2] = sh.k;
      auto twin = RunTwin({ins}, arena, rodata);
      ASSERT_OK(twin);
      auto again = RunTwin({ins}, arena, rodata);
      ASSERT_OK(again);
      const std::string what =
          std::string(v.name) + " " + std::to_string(sh.m) + "x" +
          std::to_string(sh.n) + "x" + std::to_string(sh.k);
      // One bf16 rounding of each activation: up to 2^-8 relative per
      // term, so sqrt(K)-ish of that on a dot of unit products.
      const double abs_floor =
          2.0 * std::ldexp(1.0, -8) * std::sqrt(double(sh.k));
      ExpectRangeClose(what.c_str(), *twin, c_off / 4, c_elems, 1e-2,
                       abs_floor);
      for (size_t i = 0; i < c_elems; ++i)
        EXPECT_EQ(std::bit_cast<uint32_t>(twin->gpu[c_off / 4 + i]),
                  std::bit_cast<uint32_t>(again->gpu[c_off / 4 + i]));
      ++cases;
      for (size_t i = 0; i < c_elems; ++i)
        if (twin->gpu[c_off / 4 + i] != twin->cpu[c_off / 4 + i]) {
          ++relaxed_differs;
          break;
        }
    }
  }
  // With the tensor-op library present the relaxed path really ran: the
  // non-skinny cases differ from the exact CPU bits (a rounded activation)
  // in all but a coincidence; without it every case may match exactly.
  if (tensor_ops) EXPECT_GE(relaxed_differs, cases / 2);
  // Without it this test compared the exact fallback and nothing else: the
  // relaxed kernels did not run, and a green line would say they had
  // (review 2026-11-25 — the hosted macOS runner's GPU is paravirtual, so
  // CI is such a host). Counted as what it is.
  if (!tensor_ops)
    ReportSkip(__FILE__, __LINE__,
               "no Metal 4 tensor-op library on this GPU: the relaxed GEMM "
               "kernels did not run (their exact fallback was compared)");
}

TEST(MetalBackend, TheRelaxedSplitIsTheProductOfTheRoundedOperands) {
  // Relaxed split-K (2026-12-04): a relaxed GEMM of two K slabs or more runs
  // a slab per threadgroup z and a finish kernel. Here against the product
  // it must be — f64 over the bf16-rounded activation and the stored bf16
  // weight — far inside the certificate's 2^-7: an order of summation moves
  // an f32 sum of 4,864 unit products by parts in 10^7 (measured 2.5e-7
  // split, 1.3e-6 unsplit), a slab read at the wrong offset by its own size.
  // NN and NT, a ragged last slab, an odd row and column count.
  if (Skip()) return;
  {
    auto probe = CreateMetalBackend();
    ASSERT_OK(probe);
    if ((*probe)->device().find("Metal 4 tensor-op library available") ==
        std::string::npos)
      return ReportSkip(__FILE__, __LINE__,
                        "no Metal 4 tensor-op library on this GPU: the "
                        "relaxed GEMM kernels did not run");
  }
  struct Shape {
    uint32_t m, n, k;
  };
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  auto rne = [](float v) {  // bf16, round to nearest even (finite inputs)
    uint32_t u = std::bit_cast<uint32_t>(v);
    u = u + 0x7FFFu + ((u >> 16) & 1u);
    return std::bit_cast<float>(u & 0xFFFF0000u);
  };
  for (const Shape& sh : {Shape{70, 100, 4864}, Shape{65, 33, 2500}}) {
    for (const bool nt : {false, true}) {
      const size_t a_elems = size_t{sh.m} * sh.k, b_elems = size_t{sh.n} * sh.k;
      const uint64_t c_off = 64 * ((a_elems * 4 + 63) / 64);
      std::vector<float> arena((c_off + size_t{sh.m} * sh.n * 4 + 64) / 4);
      for (auto& x : arena) x = unit(rng);
      std::vector<uint8_t> rodata(b_elems * 2);
      std::vector<float> b(b_elems);
      for (size_t i = 0; i < b_elems; ++i) {
        const uint16_t bits =
            static_cast<uint16_t>(std::bit_cast<uint32_t>(unit(rng)) >> 16);
        std::memcpy(rodata.data() + i * 2, &bits, 2);
        b[i] = std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
      }
      UpdateInstruction ins;
      ins.opcode =
          static_cast<uint16_t>(nt ? OpCode::kGemmNTBF16 : OpCode::kGemmNNBF16);
      ins.flags = kFlagRelaxed;
      ins.in[0] = MakeArenaRef(0);
      ins.in[1] = MakeRodataRef(0);
      ins.in[2] = MakeArenaRef(c_off);
      ins.out[0] = sh.m;
      ins.out[1] = sh.n;
      ins.out[2] = sh.k;
      auto twin = RunTwin({ins}, arena, rodata);
      ASSERT_OK(twin);
      EXPECT_EQ(twin->gpu_relaxed, 1u);
      double scale = 0.0, err = 0.0;
      for (uint32_t m = 0; m < sh.m; ++m)
        for (uint32_t n = 0; n < sh.n; ++n) {
          double ref = 0.0;
          for (uint32_t kk = 0; kk < sh.k; ++kk)
            ref += static_cast<double>(rne(arena[size_t{m} * sh.k + kk])) *
                   (nt ? b[size_t{n} * sh.k + kk] : b[size_t{kk} * sh.n + n]);
          scale = std::max(scale, std::fabs(ref));
          err = std::max(
              err,
              std::fabs(twin->gpu[c_off / 4 + size_t{m} * sh.n + n] - ref));
        }
      EXPECT_LT(err, 2e-6 * scale);
    }
  }
}

TEST(MetalBackend, AttentionMatchesCpuAtModelShape) {
  if (Skip()) return;
  // SmolLM-135M's geometry: 9 heads of 64 over S = 128, two sequences —
  // the shapes where the GPU runs each primitive as batched strided GEMMs
  // (Q K^T, P V, dO V^T, P^T dO, dS K, dS^T Q) plus the row softmax pair.
  const uint32_t B = 2, S = 128, H = 9, d = 64, D = H * d;
  const size_t act = size_t{B} * S * D, pm = size_t{B} * H * S * S;
  // Slots (floats): q, k, v, o, dout, dv, dq, dk (act each); probs, dp, ds.
  size_t off = 0;
  auto slot = [&](size_t n) {
    const size_t o = off;
    off += (n + 15) & ~size_t{15};
    return o;
  };
  const size_t q = slot(act), k = slot(act), v = slot(act), o = slot(act);
  const size_t dout = slot(act), dv = slot(act), dq = slot(act), dk = slot(act);
  const size_t probs = slot(pm), dp = slot(pm), ds = slot(pm);
  std::vector<float> arena(off);
  std::mt19937_64 rng(31);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (size_t i = 0; i < 5 * ((act + 15) & ~size_t{15}); ++i)
    arena[i] = normal(rng);
  auto ref = [](size_t floats) { return MakeArenaRef(floats * 4); };
  const uint64_t bs = (uint64_t{B} << 32) | S, hd = (uint64_t{H} << 32) | d;
  UpdateInstruction fwd, adp, adv, sbwd, adq, adk;
  fwd.opcode = static_cast<uint16_t>(OpCode::kAttnFwd);
  fwd.in[0] = ref(q);
  fwd.in[1] = ref(k);
  fwd.in[2] = ref(v);
  fwd.in[3] = ref(o);
  fwd.out[0] = ref(probs);
  fwd.out[1] = bs;
  fwd.out[2] = hd;
  adp.opcode = static_cast<uint16_t>(OpCode::kAttnDP);
  adp.in[0] = ref(dout);
  adp.in[1] = ref(v);
  adp.in[2] = ref(dp);
  adp.out[0] = bs;
  adp.out[1] = hd;
  adv.opcode = static_cast<uint16_t>(OpCode::kAttnDV);
  adv.in[0] = ref(probs);
  adv.in[1] = ref(dout);
  adv.in[2] = ref(dv);
  adv.out[0] = bs;
  adv.out[1] = hd;
  sbwd.opcode = static_cast<uint16_t>(OpCode::kSoftmaxRowsBwd);
  sbwd.in[0] = ref(probs);
  sbwd.in[1] = ref(dp);
  sbwd.in[2] = ref(ds);
  sbwd.out[0] = (uint64_t{B * H * S} << 32) | S;
  adq.opcode = static_cast<uint16_t>(OpCode::kAttnDQ);
  adq.in[0] = ref(ds);
  adq.in[1] = ref(k);
  adq.in[2] = ref(dq);
  adq.out[0] = bs;
  adq.out[1] = hd;
  adk.opcode = static_cast<uint16_t>(OpCode::kAttnDK);
  adk.in[0] = ref(ds);
  adk.in[1] = ref(q);
  adk.in[2] = ref(dk);
  adk.out[0] = bs;
  adk.out[1] = hd;
  auto twin = RunTwin({fwd, adp, adv, sbwd, adq, adk}, arena, {});
  ASSERT_OK(twin);
  ExpectRangeClose("attention O", *twin, o, act, 1e-4, 1e-5);
  ExpectRangeClose("attention P", *twin, probs, pm, 1e-4, 1e-6);
  ExpectRangeClose("attention dV", *twin, dv, act, 1e-4, 1e-4);
  ExpectRangeClose("attention dS", *twin, ds, pm, 1e-4, 1e-5);
  ExpectRangeClose("attention dQ", *twin, dq, act, 1e-4, 1e-4);
  ExpectRangeClose("attention dK", *twin, dk, act, 1e-4, 1e-4);
  // dP: the CPU zeroes the masked half; the GPU's dO V^T GEMM fills it with
  // finite values that P == 0 annihilates in dS (checked above). Compare
  // the causal prefix only, and pin the GPU's masked entries finite.
  for (size_t r = 0; r < size_t{B} * H * S; ++r) {
    const size_t i = r % S;
    std::vector<float> g(twin->gpu.begin() + dp + r * S,
                         twin->gpu.begin() + dp + r * S + i + 1);
    std::vector<float> c(twin->cpu.begin() + dp + r * S,
                         twin->cpu.begin() + dp + r * S + i + 1);
    ExpectClose("attention dP row", g, c, 1e-4, 1e-5);
    for (size_t j = i + 1; j < S; ++j)
      EXPECT_TRUE(std::isfinite(twin->gpu[dp + r * S + j]));
  }
  // The causal mask itself: P above the diagonal is exactly zero.
  for (size_t r = 0; r < size_t{B} * H * S; ++r)
    for (size_t j = r % S + 1; j < S; ++j)
      EXPECT_EQ(twin->gpu[probs + r * S + j], 0.0f);
}

TEST(MetalBackend, SoftmaxCrossEntropyMatchesCpu) {
  if (Skip()) return;
  // The loss pair on the GPU (F8 #139): the LM-head width, a ragged width
  // and a wider batch; probabilities and the loss at the backend tolerance,
  // the gradient bitwise (its two operations are the CPU's, in order).
  struct Shape {
    uint32_t n, c;
  };
  // N = 300 exceeds the 257-float scratch the backend starts with: the
  // forward ends its encoder, grows the scratch and reopens, mid-Execute.
  for (const Shape s :
       {Shape{4, 49152}, Shape{5, 301}, Shape{64, 1000}, Shape{300, 64}}) {
    const size_t nc = size_t{s.n} * s.c;
    size_t off = 0;
    auto slot = [&](size_t n) {
      const size_t o = off;
      off += (n + 15) & ~size_t{15};
      return o;
    };
    const size_t logits = slot(nc), probs = slot(nc), dlogits = slot(nc);
    const size_t labels = slot(s.n), seed = slot(1), loss = slot(1);
    std::vector<float> arena(off, 0.0f);
    std::mt19937_64 rng(s.c);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    for (size_t i = 0; i < nc; ++i) arena[logits + i] = normal(rng);
    for (uint32_t n = 0; n < s.n; ++n)
      arena[labels + n] =
          std::bit_cast<float>(static_cast<int32_t>((n * 7919u + 13u) % s.c));
    // Row 1 is confidently wrong (review 2026-11-25): its label's
    // probability (e^-50) is below the floor, and both backends read its
    // loss from the logits — 50 — where both used to read the floor's
    // 27.63. The gap is kept small enough that no probability of the row
    // is subnormal: the two backends are not compared there.
    arena[logits + s.c + (7919u + 13u) % s.c] = -40.0f;
    arena[logits + s.c + (7919u + 14u) % s.c] = 10.0f;
    arena[seed] = 0.5f;
    auto ref = [](size_t floats) { return MakeArenaRef(floats * 4); };
    UpdateInstruction fwd, bwd;
    fwd.opcode = static_cast<uint16_t>(OpCode::kSoftmaxXEntFwd);
    fwd.in[0] = ref(logits);
    fwd.in[1] = ref(labels);
    fwd.in[2] = ref(loss);
    fwd.in[3] = ref(probs);
    fwd.out[0] = s.n;
    fwd.out[1] = s.c;
    bwd.opcode = static_cast<uint16_t>(OpCode::kSoftmaxXEntBwd);
    bwd.in[0] = ref(probs);
    bwd.in[1] = ref(labels);
    bwd.in[2] = ref(seed);
    bwd.in[3] = ref(dlogits);
    bwd.out[0] = s.n;
    bwd.out[1] = s.c;
    auto twin = RunTwin({fwd, bwd}, arena, {});
    ASSERT_OK(twin);
    // The loss holds the backend-agreement bound; the probabilities and
    // their gradient get the attention family's 1e-4: the CPU's row sum is
    // a serial f32 accumulation over C terms (sqrt(C) ulp of drift at the
    // LM-head width), the GPU's a 32-lane tree, and at C = 49,152 the two
    // differ by up to ~4e-5 — the GPU is the more accurate of the pair.
    ExpectRangeClose("xent probs", *twin, probs, nc, 1e-4, 1e-9);
    ExpectRangeClose("xent loss", *twin, loss, 1, 1e-5, 1e-7);
    ExpectRangeClose("xent dlogits", *twin, dlogits, nc, 1e-4, 1e-9);
    EXPECT_TRUE(std::isfinite(twin->gpu[loss]));
    EXPECT_GT(twin->cpu[loss], 50.0f / static_cast<float>(s.n));
    EXPECT_GT(twin->gpu[loss], 50.0f / static_cast<float>(s.n));
    // Same probabilities in, bit-identical gradient out.
    std::vector<float> again(arena);
    std::memcpy(again.data() + probs, twin->cpu.data() + probs,
                nc * sizeof(float));
    auto grad = RunTwin({bwd}, again, {});
    ASSERT_OK(grad);
    size_t mismatched = 0;
    for (size_t i = 0; i < nc; ++i)
      mismatched += std::bit_cast<uint32_t>(grad->gpu[dlogits + i]) !=
                    std::bit_cast<uint32_t>(grad->cpu[dlogits + i]);
    EXPECT_EQ(mismatched, size_t{0});
  }
  // The masked pair (S3 #149): every third row ignored, one shape with no
  // target at all; the GPU's loss, probabilities and gradient hold the
  // plain pair's bounds, and the ignored rows' gradient is exactly zero on
  // both backends.
  for (const Shape s : {Shape{6, 301}, Shape{64, 1000}, Shape{3, 17}}) {
    const size_t nc = size_t{s.n} * s.c;
    size_t off = 0;
    auto slot = [&](size_t n) {
      const size_t o = off;
      off += (n + 15) & ~size_t{15};
      return o;
    };
    const size_t logits = slot(nc), probs = slot(nc), dlogits = slot(nc);
    const size_t labels = slot(s.n), seed = slot(1), loss = slot(1);
    std::vector<float> arena(off, 0.0f);
    std::mt19937_64 rng(s.c + 1);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    for (size_t i = 0; i < nc; ++i) arena[logits + i] = normal(rng);
    const bool none = s.n == 3;
    for (uint32_t n = 0; n < s.n; ++n)
      arena[labels + n] = std::bit_cast<float>(
          none || n % 3 == 1 ? int32_t{-1}
                             : static_cast<int32_t>((n * 7919u + 13u) % s.c));
    arena[seed] = 0.5f;
    auto ref = [](size_t floats) { return MakeArenaRef(floats * 4); };
    UpdateInstruction fwd, bwd;
    fwd.opcode = static_cast<uint16_t>(OpCode::kSoftmaxXEntMaskedFwd);
    fwd.in[0] = ref(logits);
    fwd.in[1] = ref(labels);
    fwd.in[2] = ref(loss);
    fwd.in[3] = ref(probs);
    fwd.out[0] = s.n;
    fwd.out[1] = s.c;
    bwd.opcode = static_cast<uint16_t>(OpCode::kSoftmaxXEntMaskedBwd);
    bwd.in[0] = ref(probs);
    bwd.in[1] = ref(labels);
    bwd.in[2] = ref(seed);
    bwd.in[3] = ref(dlogits);
    bwd.out[0] = s.n;
    bwd.out[1] = s.c;
    auto twin = RunTwin({fwd, bwd}, arena, {});
    ASSERT_OK(twin);
    ExpectRangeClose("masked xent probs", *twin, probs, nc, 1e-4, 1e-9);
    ExpectRangeClose("masked xent loss", *twin, loss, 1, 1e-5, 1e-7);
    ExpectRangeClose("masked xent dlogits", *twin, dlogits, nc, 1e-4, 1e-9);
    if (none) {
      EXPECT_EQ(twin->gpu[loss], 0.0f);
      EXPECT_EQ(twin->cpu[loss], 0.0f);
    } else {
      EXPECT_GT(twin->cpu[loss], 0.0f);
    }
    for (uint32_t n = 0; n < s.n; ++n) {
      if (!(none || n % 3 == 1)) continue;
      for (uint32_t c = 0; c < s.c; ++c) {
        EXPECT_EQ(twin->gpu[dlogits + size_t{n} * s.c + c], 0.0f);
        EXPECT_EQ(twin->cpu[dlogits + size_t{n} * s.c + c], 0.0f);
      }
    }
  }
  // A NaN logit poisons the loss on both backends (the engine's finite-loss
  // guard depends on it): no fmax scrubbing on the GPU either.
  {
    const uint32_t n = 3, c = 17;
    std::vector<float> arena(2 * n * c + 2 * 16 + n, 0.1f);
    const size_t logits = 0, probs = n * c, labels = 2 * n * c,
                 loss = labels + 16, seed = loss + 16;
    for (uint32_t i = 0; i < n; ++i)
      arena[labels + i] = std::bit_cast<float>(int32_t{1});
    arena[logits + c + 2] = std::numeric_limits<float>::quiet_NaN();
    UpdateInstruction fwd;
    fwd.opcode = static_cast<uint16_t>(OpCode::kSoftmaxXEntFwd);
    fwd.in[0] = MakeArenaRef(logits * 4);
    fwd.in[1] = MakeArenaRef(labels * 4);
    fwd.in[2] = MakeArenaRef(loss * 4);
    fwd.in[3] = MakeArenaRef(probs * 4);
    fwd.out[0] = n;
    fwd.out[1] = c;
    (void)seed;
    auto twin = RunTwin({fwd}, arena, {});
    ASSERT_OK(twin);
    EXPECT_TRUE(std::isnan(twin->gpu[loss]));
    EXPECT_TRUE(std::isnan(twin->cpu[loss]));
  }
}

// --- Context distillation on the GPU (opcodes 59 / 60, plan v28) ------------
// The bucket KL against a stored top-k teacher: a simdgroup a row, the
// row's ids sorted into threadgroup memory for an exact membership walk,
// q_R the tree sum of the stored q over the complement. Rows past the
// kernels' static bound take the CPU kernels.

/// What `run` leaves on stderr with SEEML_METAL_PROFILE=1 set: each Metal
/// backend created and destroyed inside prints its profile table there — a
/// GPU instruction under its kernels' names, a CPU-resident one as "cpu
/// opcode N". `run` records what it needs and must not assert (a report
/// would land in the capture); the caller asserts.
std::string ProfileTableOf(const std::function<void()>& run) {
  ScopedTempDir dir;
  const std::string path = dir.File("profile.txt");
  std::fflush(stderr);
  const int saved = dup(STDERR_FILENO);
  const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (saved < 0 || fd < 0) {
    if (saved >= 0) close(saved);
    if (fd >= 0) close(fd);
    return "(stderr could not be captured)";
  }
  dup2(fd, STDERR_FILENO);
  close(fd);
  setenv("SEEML_METAL_PROFILE", "1", 1);
  run();
  unsetenv("SEEML_METAL_PROFILE");
  std::fflush(stderr);
  dup2(saved, STDERR_FILENO);
  close(saved);
  std::ifstream in(path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

/// How many times the profile table's rows whose key contains `key` ran
/// (each row: seconds, share, "count x", mean, key).
uint64_t ProfileCount(const std::string& table, const std::string& key) {
  uint64_t total = 0;
  std::istringstream lines(table);
  for (std::string line; std::getline(lines, line);) {
    if (line.find(key) == std::string::npos) continue;
    const size_t x = line.find(" x ");
    const size_t pct = line.find('%');
    if (x == std::string::npos || pct == std::string::npos || pct > x) continue;
    total += std::stoull(line.substr(pct + 1, x - pct - 1));
  }
  return total;
}

/// One ctx-kl twin: N rows of C logits, the teacher's top-k per row, and
/// the arena (floats) they are staged in — logits, q and dlogits [N, C],
/// the soft block (labels, ids, probs, rest), the loss and the seed.
struct CtxKl {
  uint32_t n = 0, c = 0, k = 0;
  float t = 1.0f;
  std::vector<float> logits;  // [n, c]
  std::vector<int32_t> ids;   // [n, k]
  std::vector<float> probs;   // [n, k]
  std::vector<float> rest;    // [n]
  float seed = 0.5f;
  size_t logits_at = 0, q_at = 0, d_at = 0, soft_at = 0, loss_at = 0,
         seed_at = 0, floats = 0;

  void Lay() {
    size_t off = 0;
    auto slot = [&off](size_t len) {
      const size_t o = off;
      off += (len + 15) & ~size_t{15};
      return o;
    };
    const size_t nc = size_t{n} * c;
    logits_at = slot(nc);
    q_at = slot(nc);
    d_at = slot(nc);
    soft_at = slot(size_t{n} * (2 + 2 * size_t{k}));
    loss_at = slot(1);
    seed_at = slot(1);
    floats = off;
  }
  std::vector<float> Arena() const {
    std::vector<float> a(floats, 0.0f);
    std::copy(logits.begin(), logits.end(), a.begin() + logits_at);
    float* soft = a.data() + soft_at;  // the labels stay 0: unread here
    const size_t nk = size_t{n} * k;
    for (size_t i = 0; i < nk; ++i) {
      soft[n + i] = std::bit_cast<float>(ids[i]);
      soft[n + nk + i] = probs[i];
    }
    for (size_t i = 0; i < n; ++i) soft[n + 2 * nk + i] = rest[i];
    a[seed_at] = seed;
    return a;
  }
  UpdateInstruction Op(OpCode op) const {
    const bool fwd = op == OpCode::kCtxKlFwd;
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(op);
    ins.in[0] = MakeArenaRef((fwd ? logits_at : q_at) * 4);
    ins.in[1] = MakeArenaRef(soft_at * 4);
    ins.in[2] = MakeArenaRef((fwd ? loss_at : seed_at) * 4);
    ins.in[3] = MakeArenaRef((fwd ? q_at : d_at) * 4);
    ins.out[0] = PackWords(n, c);
    ins.out[1] = PackWords(F32Bits(t * t), F32Bits(t));
    ins.out[2] = k;
    return ins;
  }
  bool Member(uint32_t row, uint32_t cls) const {
    const int32_t* row_ids = ids.data() + size_t{row} * k;
    return std::find(row_ids, row_ids + k, static_cast<int32_t>(cls)) !=
           row_ids + k;
  }
};

/// Rows of every kind the kernels must get right, by row index mod 6: 0 an
/// ordinary teacher (r = 0.3), 1 one with no rest mass (r = 0), 2 a
/// rest-heavy one (r = 0.95), 3 top-k slots of probability 0, 4 ids all
/// congruent to 5 mod 32 — one lane's stride — listed descending, 5 the
/// top of the vocabulary, descending. With k = C every row has r = 0 (A3).
CtxKl MakeCtxKl(uint32_t n, uint32_t c, uint32_t k, float t, uint64_t seed) {
  CtxKl f;
  f.n = n;
  f.c = c;
  f.k = k;
  f.t = t;
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0f, 2.5f);
  f.logits.resize(size_t{n} * c);
  for (float& x : f.logits) x = normal(rng);
  std::vector<uint8_t> taken(c);
  std::vector<int32_t> all(c);
  std::iota(all.begin(), all.end(), 0);
  for (uint32_t row = 0; row < n; ++row) {
    const uint32_t kind = row % 6;
    std::vector<int32_t> ids;
    std::fill(taken.begin(), taken.end(), uint8_t{0});
    const auto take = [&](uint32_t id) {
      if (!taken[id] && ids.size() < k) {
        taken[id] = 1;
        ids.push_back(static_cast<int32_t>(id));
      }
    };
    if (k == c) {
      std::shuffle(all.begin(), all.end(), rng);
      ids = all;
    } else if (kind == 4) {
      for (uint32_t id = c; id-- > 0;)
        if (id % 32 == 5) take(id);
    } else if (kind == 5) {
      for (uint32_t id = c; id-- > 0;) take(id);
    }
    while (ids.size() < k) take(static_cast<uint32_t>(rng() % c));
    float r = kind == 1   ? 0.0f
              : kind == 2 ? 0.95f
              : kind == 3 ? 0.2f
              : kind == 4 ? 0.25f
              : kind == 5 ? 0.1f
                          : 0.3f;
    if (k == c) r = 0.0f;
    std::vector<double> w(k);
    double sum = 0.0;
    for (uint32_t j = 0; j < k; ++j) {
      w[j] = (kind == 3 && j % 3 == 1) ? 0.0 : std::exp(normal(rng) / 2.5);
      sum += w[j];
    }
    for (uint32_t j = 0; j < k; ++j) {
      f.ids.push_back(ids[j]);
      f.probs.push_back(static_cast<float>((1.0 - r) * w[j] / sum));
    }
    f.rest.push_back(r);
  }
  f.Lay();
  return f;
}

/// The objective (docs/compiler.md) in f64 from the logits: q = softmax(z /
/// T), the mean bucket KL
/// times T², and the gradient seed * T² / (N T) * (q - p*).
struct CtxKlExact {
  double loss = 0.0;
  std::vector<double> q, d;  // [n, c]
};
CtxKlExact CtxKlReference(const CtxKl& f) {
  CtxKlExact out;
  out.q.resize(size_t{f.n} * f.c);
  out.d.resize(size_t{f.n} * f.c);
  const double t = f.t;
  const double scale = static_cast<double>(f.seed) * t * t / (f.n * t);
  double total = 0.0;
  for (uint32_t row = 0; row < f.n; ++row) {
    const float* z = f.logits.data() + size_t{row} * f.c;
    double* q = out.q.data() + size_t{row} * f.c;
    double* d = out.d.data() + size_t{row} * f.c;
    double m = -INFINITY, sum = 0.0;
    for (uint32_t c = 0; c < f.c; ++c) m = std::max(m, z[c] / t);
    for (uint32_t c = 0; c < f.c; ++c) sum += std::exp(z[c] / t - m);
    const double lse = m + std::log(sum);
    for (uint32_t c = 0; c < f.c; ++c) q[c] = std::exp(z[c] / t - lse);
    double bracket = 0.0, q_rest = 0.0;
    for (uint32_t c = 0; c < f.c; ++c)
      if (!f.Member(row, c)) q_rest += q[c];
    const double r = f.rest[row];
    for (uint32_t c = 0; c < f.c; ++c)
      d[c] = scale * (q[c] - (r > 0.0 ? r * q[c] / q_rest : 0.0));
    for (uint32_t j = 0; j < f.k; ++j) {
      const double p = f.probs[size_t{row} * f.k + j];
      const int32_t id = f.ids[size_t{row} * f.k + j];
      d[id] = scale * (q[id] - p);
      if (p > 0.0) bracket += p * (std::log(p) - (z[id] / t - lse));
    }
    if (r > 0.0) bracket += r * (std::log(r) - std::log(q_rest));
    total += bracket;
  }
  out.loss = total / f.n * t * t;
  return out;
}

/// The teacher cut from the student's own distribution (each row's top-k
/// ids kept): p_j = q_{i_j} and r = q_R in f64, rounded to f32 — the loss
/// is 0 but for rounding and the gradient all but vanishes, where both
/// cancel hardest.
CtxKl Converged(CtxKl f) {
  const CtxKlExact exact = CtxKlReference(f);
  for (uint32_t row = 0; row < f.n; ++row) {
    const double* q = exact.q.data() + size_t{row} * f.c;
    double q_rest = 0.0;
    for (uint32_t c = 0; c < f.c; ++c)
      if (!f.Member(row, c)) q_rest += q[c];
    for (uint32_t j = 0; j < f.k; ++j)
      f.probs[size_t{row} * f.k + j] =
          static_cast<float>(q[f.ids[size_t{row} * f.k + j]]);
    f.rest[row] = static_cast<float>(q_rest);
  }
  return f;
}

/// The worst agreement of a twin's dlogits with `want`, as a multiple of
/// the bound |want| * 1e-4 + scale * q_c * (1 + r / q_R) * 1e-5 (q from
/// `q`). Off the top-k d_c = scale * q_c * (1 - r / q_R) cancels as the
/// student's rest share nears the teacher's, and there the f32 q_R (the
/// GPU's tree; the CPU sums in f64) bounds the agreement, not a relative
/// error: hence the second term, priced against scale * q_c.
double CtxKlGradExcess(const CtxKl& f, const float* got, const double* want,
                       const double* q_all) {
  const double scale = static_cast<double>(f.seed) * f.t * f.t / (f.n * f.t);
  double worst = 0.0;
  for (uint32_t row = 0; row < f.n; ++row) {
    const double* q = q_all + size_t{row} * f.c;
    double q_rest = 0.0;
    for (uint32_t c = 0; c < f.c; ++c)
      if (!f.Member(row, c)) q_rest += q[c];
    const double ratio = f.rest[row] > 0.0f ? f.rest[row] / q_rest : 0.0;
    for (uint32_t c = 0; c < f.c; ++c) {
      const size_t i = size_t{row} * f.c + c;
      const double err = std::fabs(static_cast<double>(got[i]) - want[i]);
      const double bound = 1e-4 * std::fabs(want[i]) +
                           1e-5 * scale * q[c] * (1.0 + ratio) + 1e-30;
      if (!(err <= worst * bound))
        worst = std::isnan(err) ? INFINITY : err / bound;
    }
  }
  return worst;
}
double CtxKlGradExcessVsCpu(const CtxKl& f, const Twin& tw) {
  const size_t nc = size_t{f.n} * f.c;
  const std::vector<double> want(tw.cpu.begin() + f.d_at,
                                 tw.cpu.begin() + f.d_at + nc);
  const std::vector<double> q(tw.cpu.begin() + f.q_at,
                              tw.cpu.begin() + f.q_at + nc);
  return CtxKlGradExcess(f, tw.gpu.data() + f.d_at, want.data(), q.data());
}

TEST(MetalBackend, CtxKlKernelsMatchTheCpuAndTheF64ReferenceBitwiseRunToRun) {
  if (Skip()) return;
  // Widths not a multiple of 32 and the LM head's; k from 1 to the label
  // slot's 256, and k = C (no rest bucket); temperatures either side of 1;
  // N = 11 leaves a threadgroup's last simdgroups past N (they reach the
  // barrier and do nothing), N = 300 regrows the backend's 257-float
  // scratch mid-Execute; each case far from convergence and at it (the
  // teacher cut from the student, Converged). Every case: loss, q and
  // dlogits against the CPU kernels and against the f64 reference, the
  // GPU's arena bitwise across two runs, and the backward from the CPU's q
  // bitwise the CPU's wherever it does not depend on q_R (rows with r = 0;
  // the top-k entries of every row).
  // Losses: 1e-5 relative (the cross-entropy pair's) with an absolute
  // floor of 1e-6 T² at convergence, where the bucket KL is a sum of terms
  // p_j (log p_j - log q_j) of f32 logarithms that cancel to ~0; q at the
  // softmax family's 1e-4.
  struct Shape {
    uint32_t n, c, k;
  };
  std::vector<Shape> shapes;
  for (const uint32_t c : {33u, 64u, 1000u, 49152u})
    for (const uint32_t k : {1u, 8u, 32u, 256u})
      if (k <= c) shapes.push_back({c == 49152u ? 6u : 11u, c, k});
  shapes.push_back({11, 33, 33});
  shapes.push_back({11, 64, 64});
  shapes.push_back({300, 64, 8});
  double worst_loss = 0.0, worst_floor = 0.0, worst_q = 0.0, worst_d = 0.0;
  for (const Shape s : shapes)
    for (const float t : {0.5f, 1.0f, 2.0f})
      for (const bool converged : {false, true}) {
        const std::string label =
            "N=" + std::to_string(s.n) + " C=" + std::to_string(s.c) +
            " k=" + std::to_string(s.k) + " T=" + std::to_string(t) +
            (converged ? " converged" : "");
        CtxKl f = MakeCtxKl(s.n, s.c, s.k, t, uint64_t{s.c} * 31 + s.k);
        if (converged) f = Converged(f);
        const CtxKlExact exact = CtxKlReference(f);
        const std::vector<float> arena = f.Arena();
        const std::vector<UpdateInstruction> program = {
            f.Op(OpCode::kCtxKlFwd), f.Op(OpCode::kCtxKlBwd)};
        auto twin = RunTwin(program, arena, {});
        ASSERT_OK(twin);
        const double gpu = twin->gpu[f.loss_at], cpu = twin->cpu[f.loss_at];
        const double floor = 1e-6 * t * t;
        for (const double want : {cpu, exact.loss}) {
          const double err = std::fabs(gpu - want);
          if (converged) {
            worst_floor = std::max(worst_floor, err / floor);
          } else {
            worst_loss = std::max(worst_loss, err / std::fabs(want));
          }
          if (!(err <= 1e-5 * std::fabs(want) + (converged ? floor : 0.0)))
            ADD_FAILURE(label + ": loss metal " + std::to_string(gpu) +
                        " cpu " + std::to_string(cpu) + " f64 " +
                        std::to_string(exact.loss));
        }
        if (!converged && !(gpu > 0.0)) ADD_FAILURE(label + ": loss <= 0");
        const size_t nc = size_t{s.n} * s.c;
        for (size_t i = 0; i < nc; ++i) {
          const double err = std::fabs(twin->gpu[f.q_at + i] - exact.q[i]);
          const double cpu_err =
              std::fabs(twin->gpu[f.q_at + i] - double{twin->cpu[f.q_at + i]});
          worst_q = std::max(worst_q, std::max(err, cpu_err) / exact.q[i]);
          if (!(std::max(err, cpu_err) <= 1e-4 * exact.q[i] + 1e-12)) {
            ADD_FAILURE(label + ": q[" + std::to_string(i) + "]");
            break;
          }
        }
        const double excess =
            std::max(CtxKlGradExcessVsCpu(f, *twin),
                     CtxKlGradExcess(f, twin->gpu.data() + f.d_at,
                                     exact.d.data(), exact.q.data()));
        worst_d = std::max(worst_d, excess);
        if (!(excess <= 1.0))
          ADD_FAILURE(label + ": dlogits " + std::to_string(excess) +
                      "x the bound");
        auto again = RunTwin(program, arena, {});
        ASSERT_OK(again);
        if (std::memcmp(again->gpu.data(), twin->gpu.data(),
                        twin->gpu.size() * sizeof(float)) != 0)
          ADD_FAILURE(label + ": two Metal runs differ");
        std::vector<float> from_q(arena);
        std::copy(twin->cpu.begin() + f.q_at, twin->cpu.begin() + f.q_at + nc,
                  from_q.begin() + f.q_at);
        auto grad = RunTwin({program[1]}, from_q, {});
        ASSERT_OK(grad);
        size_t mismatched = 0;
        for (uint32_t row = 0; row < s.n; ++row)
          for (uint32_t c = 0; c < s.c; ++c) {
            if (f.rest[row] > 0.0f && !f.Member(row, c)) continue;
            const size_t i = f.d_at + size_t{row} * s.c + c;
            mismatched += std::bit_cast<uint32_t>(grad->gpu[i]) !=
                          std::bit_cast<uint32_t>(grad->cpu[i]);
          }
        if (mismatched != 0)
          ADD_FAILURE(label + ": " + std::to_string(mismatched) +
                      " q_R-free gradient entries differ in bits");
      }
  std::printf(
      "  worst: loss %.2e relative (%.3f of the floor at convergence); q "
      "%.2e relative; dlogits %.3f of the bound\n",
      worst_loss, worst_floor, worst_q, worst_d);
}

TEST(MetalBackend, CtxKlMatchesTheCommittedConformanceVectors) {
  if (Skip()) return;
  // The committed rows (test/fixtures/golden/ctx_kl_vectors.txt; loss and
  // gradient to 60 digits), through the instruction pair on both backends:
  // the same file the CPU kernels' suite and the Python oracle read. Each
  // side against the vector, not against the other — the loss within 1e-5
  // (and 1e-6 T^2 where the KL is 0), every gradient entry within the
  // file's bound.
  std::string error;
  const std::vector<seeml::testing::CtxKlVector> vectors =
      seeml::testing::ReadCtxKlVectors(
          seeml::testing::RepoRoot() +
              "/test/fixtures/golden/ctx_kl_vectors.txt",
          &error);
  if (vectors.empty()) ADD_FAILURE(error);
  double worst[2] = {0.0, 0.0};
  for (const seeml::testing::CtxKlVector& v : vectors) {
    CtxKl f;
    f.n = 1;
    f.c = v.c;
    f.k = v.k;
    f.t = v.t;
    f.logits = v.z;
    f.ids = v.ids;
    f.probs = v.probs;
    f.rest = {v.rest};
    f.Lay();
    auto twin = RunTwin({f.Op(OpCode::kCtxKlFwd), f.Op(OpCode::kCtxKlBwd)},
                        f.Arena(), {});
    ASSERT_OK(twin);
    const double scale = double{v.t} * v.t, want = scale * v.loss;
    const double gscale = double{f.seed} * v.t;
    const std::vector<double> probs = v.Probabilities();
    for (int which = 0; which < 2; ++which) {
      const std::vector<float>& side = which == 0 ? twin->cpu : twin->gpu;
      const std::string who = v.name + (which == 0 ? " cpu" : " metal");
      if (!(std::fabs(side[f.loss_at] - want) <=
            1e-5 * std::fabs(want) + 1e-6 * scale))
        ADD_FAILURE(who + ": loss " + std::to_string(side[f.loss_at]) +
                    ", the vector " + std::to_string(want));
      size_t off = 0;
      for (uint32_t i = 0; i < v.c; ++i) {
        const double excess = std::fabs(side[f.d_at + i] - gscale * v.g[i]) /
                              v.GradientBound(probs, i, gscale);
        worst[which] = std::max(worst[which], excess);
        off += !(excess <= 1.0);
      }
      if (off != 0)
        ADD_FAILURE(who + ": " + std::to_string(off) +
                    " gradient entries off the vector");
    }
  }
  std::printf(
      "  %zu vectors; worst gradient, of its bound: cpu %.3f metal "
      "%.3f\n",
      vectors.size(), worst[0], worst[1]);
}

TEST(MetalBackend, CtxKlPropagatesNonFiniteValuesAsTheCpuDoes) {
  if (Skip()) return;
  // Row 2 (rest-heavy, r = 0.95) of four: its rest classes sit 150 below
  // its top-k at T = 1, so every rest q underflows to exactly 0 in f32 on
  // both backends. q_R = 0 with r > 0: the loss is +inf — not a NaN, though
  // a row follows it in the compensated fold — and the rest entries of the
  // gradient 0 / 0, alike. With r = 0 instead the rest term is skipped: the
  // loss is finite and no gradient entry is a NaN. A NaN logit poisons the
  // loss on both.
  CtxKl f = MakeCtxKl(4, 64, 4, 1.0f, 2026);
  for (uint32_t c = 0; c < f.c; ++c)
    f.logits[2 * f.c + c] = f.Member(2, c) ? 0.0f : -150.0f;
  const std::vector<UpdateInstruction> program = {f.Op(OpCode::kCtxKlFwd),
                                                  f.Op(OpCode::kCtxKlBwd)};
  {
    auto twin = RunTwin(program, f.Arena(), {});
    ASSERT_OK(twin);
    for (const std::vector<float>* side : {&twin->gpu, &twin->cpu}) {
      const float loss = (*side)[f.loss_at];
      EXPECT_TRUE(std::isinf(loss) && loss > 0.0f);
      size_t nans = 0, top_nans = 0;
      for (uint32_t row = 0; row < f.n; ++row)
        for (uint32_t c = 0; c < f.c; ++c) {
          const bool nan = std::isnan((*side)[f.d_at + row * f.c + c]);
          if (row == 2 && !f.Member(row, c)) {
            nans += nan;
          } else {
            top_nans += nan;
          }
        }
      EXPECT_EQ(nans, size_t{f.c - f.k});
      EXPECT_EQ(top_nans, size_t{0});
    }
  }
  {
    CtxKl no_rest = f;
    no_rest.rest[2] = 0.0f;
    auto twin = RunTwin(program, no_rest.Arena(), {});
    ASSERT_OK(twin);
    for (const std::vector<float>* side : {&twin->gpu, &twin->cpu}) {
      EXPECT_TRUE(std::isfinite((*side)[f.loss_at]));
      size_t nans = 0;
      for (size_t i = 0; i < size_t{f.n} * f.c; ++i)
        nans += std::isnan((*side)[f.d_at + i]);
      EXPECT_EQ(nans, size_t{0});
      for (uint32_t c = 0; c < f.c; ++c)
        if (!f.Member(2, c)) EXPECT_EQ((*side)[f.d_at + 2 * f.c + c], 0.0f);
    }
    EXPECT_NEAR(twin->gpu[f.loss_at], twin->cpu[f.loss_at],
                1e-5 * std::fabs(twin->cpu[f.loss_at]));
  }
  {
    CtxKl poisoned = MakeCtxKl(4, 64, 4, 1.0f, 2027);
    poisoned.logits[3 * poisoned.c + 7] =
        std::numeric_limits<float>::quiet_NaN();
    auto twin = RunTwin({poisoned.Op(OpCode::kCtxKlFwd)}, poisoned.Arena(), {});
    ASSERT_OK(twin);
    EXPECT_TRUE(std::isnan(twin->gpu[poisoned.loss_at]));
    EXPECT_TRUE(std::isnan(twin->cpu[poisoned.loss_at]));
  }
}

TEST(MetalBackend, CtxKlLosesTheRestBucketOnlyWhereItsStoredMassIsZero) {
  if (Skip()) return;
  // One row a run (r = 0.3), its rest classes `gap` below its four top-k
  // ids at T = 1: the rest mass falls with the gap until f32 cannot hold
  // it. On each backend, whatever its arithmetic does below FLT_MIN, the
  // loss is finite exactly where a stored rest q is not zero, and so is
  // every gradient entry — never a finite loss beside a non-finite
  // gradient, which the engine's finite-loss check would let through.
  // Where the bucket is lost is the backend's own: the CPU keeps subnormal
  // probabilities and holds it to about 2^-149 (a gap near 103); a GPU that
  // flushes them to zero — Apple silicon, measured — stops at FLT_MIN (a
  // gap near 87). At gap 95, between the two, the GPU may do either: lose
  // the bucket, or hold it as the CPU does with the gradient that goes
  // with it — there rest / q_R is past FLT_MAX (0.3 over 8e-41), which is
  // why the backward scales the pair before dividing. The gaps stand clear
  // of both edges, so no ulp of exp() decides a row; the rungs bracket the
  // edges, they do not locate them.
  struct Rung {
    float gap;
    bool cpu_holds;
    int gpu_holds;  // 1, 0, or -1 for the device's own choice
  };
  for (const Rung rung : {Rung{60.0f, true, 1}, Rung{80.0f, true, 1},
                          Rung{95.0f, true, -1}, Rung{150.0f, false, 0}}) {
    const std::string label = "gap " + std::to_string(rung.gap);
    const bool band = rung.gpu_holds < 0;
    CtxKl f = MakeCtxKl(1, 64, 4, 1.0f, 2028);
    // Large enough that a subnormal q_R overflows rest / q_R at gap 95
    // (the quotient passes FLT_MAX from r = 0.03 up).
    ASSERT_TRUE(f.rest[0] >= 0.1f);
    for (uint32_t c = 0; c < f.c; ++c)
      f.logits[c] = f.Member(0, c) ? 0.0f : -rung.gap;
    const CtxKlExact exact = CtxKlReference(f);
    auto twin = RunTwin({f.Op(OpCode::kCtxKlFwd), f.Op(OpCode::kCtxKlBwd)},
                        f.Arena(), {});
    ASSERT_OK(twin);
    bool held[2] = {false, false};
    for (int which = 0; which < 2; ++which) {
      const std::vector<float>& side = which == 0 ? twin->cpu : twin->gpu;
      const std::string who = label + (which == 0 ? " cpu" : " metal");
      size_t rest_nans = 0, top_bad = 0, rest_bad = 0, off = 0, top_off = 0;
      for (uint32_t c = 0; c < f.c; ++c) {
        const float d = side[f.d_at + c];
        const bool member = f.Member(0, c);
        if (member) {
          top_bad += !std::isfinite(d);
        } else {
          held[which] |= side[f.q_at + c] != 0.0f;
          rest_nans += std::isnan(d);
          rest_bad += !std::isfinite(d);
        }
        // A probability held below FLT_MIN carries about ten bits here,
        // and the rest gradient is as good as their quotient: 2e-3 in the
        // band, the kernels' 1e-4 everywhere else.
        const double want = exact.d[c];
        const double tol = (band && !member ? 2e-3 : 1e-4) * std::fabs(want);
        const bool wrong =
            std::isfinite(d) && !(std::fabs(d - want) <= tol + 1e-12);
        off += wrong;
        top_off += member && wrong;
      }
      const float loss = side[f.loss_at];
      if (top_bad != 0) ADD_FAILURE(who + ": a top-k gradient is not finite");
      // A kept class's entry, scale * (q_c - p_j), does not pass through
      // q_R: it holds its value whether the bucket is held or lost.
      if (top_off != 0)
        ADD_FAILURE(who + ": " + std::to_string(top_off) +
                    " top-k gradient entries off the f64 reference");
      if (held[which]) {
        if (!std::isfinite(loss) || rest_bad != 0)
          ADD_FAILURE(who + ": holds the bucket, loss " + std::to_string(loss) +
                      ", " + std::to_string(rest_bad) +
                      " rest gradients not finite");
        if (off != 0)
          ADD_FAILURE(who + ": " + std::to_string(off) +
                      " gradient entries off the f64 reference");
        const double rel = band ? 1e-4 : 1e-5;
        if (!(std::fabs(loss - exact.loss) <= rel * exact.loss))
          ADD_FAILURE(who + ": loss " + std::to_string(loss) + " f64 " +
                      std::to_string(exact.loss));
      } else if (!(std::isinf(loss) && loss > 0.0f) ||
                 rest_nans != size_t{f.c - f.k}) {
        ADD_FAILURE(who + ": lost the bucket, loss " + std::to_string(loss) +
                    ", " + std::to_string(rest_nans) + " rest gradients NaN");
      }
    }
    EXPECT_EQ(held[0], rung.cpu_holds);
    if (!band) EXPECT_EQ(held[1], rung.gpu_holds == 1);
    if (rung.gpu_holds == 1) {
      const double excess =
          std::max(CtxKlGradExcessVsCpu(f, *twin),
                   CtxKlGradExcess(f, twin->gpu.data() + f.d_at, exact.d.data(),
                                   exact.q.data()));
      if (!(excess <= 1.0))
        ADD_FAILURE(label + ": dlogits " + std::to_string(excess) +
                    "x the bound");
    } else if (band) {
      std::printf("  %s: metal %s the rest bucket the CPU holds\n",
                  label.c_str(), held[1] ? "holds" : "loses");
    }
  }
}

/// `f` over a language model's logits: a bulk of N(0, 3) and one class 20
/// above it a row, so tens of thousands of the row's exponentials lie below
/// 2^-25 of its largest. That class is the row's first teacher id when
/// `kept`, and a class of the rest bucket otherwise.
CtxKl WithALanguageModelTail(CtxKl f, uint64_t seed, bool kept) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> bulk(0.0f, 3.0f);
  for (uint32_t row = 0; row < f.n; ++row) {
    float* z = f.logits.data() + size_t{row} * f.c;
    for (uint32_t c = 0; c < f.c; ++c) z[c] = bulk(rng);
    uint32_t top = static_cast<uint32_t>(f.ids[size_t{row} * f.k]);
    if (!kept) {
      top = static_cast<uint32_t>(rng() % f.c);
      while (f.Member(row, top)) top = (top + 1) % f.c;
    }
    z[top] = 20.0f;
  }
  return f;
}

TEST(MetalBackend, CtxKlSumsALanguageModelTailToF32sLastBits) {
  if (Skip()) return;
  // A running f32 sum near 2^k drops every term below 2^(k-25). A lane's
  // plain accumulation of a head's exponentials therefore lost the tail
  // behind the row's largest one: on these rows the softmax denominator
  // read low by about 4e-6 at 49,152 classes and 1e-5 to 2e-5 at 151,936,
  // every stored probability high by that fraction and the loss low by it
  // — the twin against PyTorch sat one-signed below it for 120 steps
  // (2026-12-15). The teacher here is cut from the student, so the bucket
  // KL is 0 and the bias is the whole reading. Two layouts, because the
  // two sums fail apart: a plain denominator reads the KL at -1.6e-6 to
  // -9.5e-6 in either, and a plain rest sum beside a compensated
  // denominator reads +2.3e-6 and +5.6e-6 only where the largest class is
  // in the rest bucket. Both sums hold f32's last bits now — the floor of
  // the main twin case, 1e-6, with the readings near 5e-8 — as the CPU's
  // f64 sums always did.
  for (const uint32_t c : {49152u, 151936u})
    for (const bool kept : {true, false}) {
      const std::string label = "C=" + std::to_string(c) +
                                (kept ? " largest class kept" : " in the rest");
      const CtxKl f = Converged(WithALanguageModelTail(
          MakeCtxKl(6, c, 32, 1.0f, 77), 1234 + c, kept));
      const CtxKlExact exact = CtxKlReference(f);
      auto twin = RunTwin({f.Op(OpCode::kCtxKlFwd), f.Op(OpCode::kCtxKlBwd)},
                          f.Arena(), {});
      ASSERT_OK(twin);
      double mass[2] = {0.0, 0.0};
      for (int which = 0; which < 2; ++which) {
        const std::vector<float>& side = which == 0 ? twin->cpu : twin->gpu;
        const std::string who = label + (which == 0 ? " cpu" : " metal");
        for (uint32_t row = 0; row < f.n; ++row) {
          double sum = 0.0;
          for (uint32_t i = 0; i < c; ++i)
            sum += side[f.q_at + size_t{row} * c + i];
          mass[which] = std::max(mass[which], std::fabs(sum - 1.0));
        }
        if (!(mass[which] <= 1e-6))
          ADD_FAILURE(who + ": a row's probabilities sum " +
                      std::to_string(mass[which] * 1e6) + "e-6 from 1");
        if (!(std::fabs(side[f.loss_at]) <= 1e-6))
          ADD_FAILURE(who + ": the matched teacher's KL reads " +
                      std::to_string(side[f.loss_at] * 1e6) + "e-6");
      }
      const double excess =
          std::max(CtxKlGradExcessVsCpu(f, *twin),
                   CtxKlGradExcess(f, twin->gpu.data() + f.d_at, exact.d.data(),
                                   exact.q.data()));
      if (!(excess <= 1.0))
        ADD_FAILURE(label + ": dlogits " + std::to_string(excess) +
                    "x the bound");
      std::printf(
          "  %s: KL cpu %+.1e metal %+.1e; worst |sum q - 1| cpu %.1e "
          "metal %.1e\n",
          label.c_str(), static_cast<double>(twin->cpu[f.loss_at]),
          static_cast<double>(twin->gpu[f.loss_at]), mass[0], mass[1]);
    }
}

TEST(MetalBackend, CrossEntropySumsALanguageModelTailToF32sLastBits) {
  if (Skip()) return;
  // The cross-entropy forwards over the rows of the ctx-kl case above (a
  // bulk of N(0, 3) and one class 20 above it), each row's label that
  // largest class, so the row's loss is the log of its denominator and
  // nothing else. A lane's plain f32 sum dropped the tail behind the
  // largest exponential: on these rows the loss read 1.6e-6 low at 49,152
  // classes and 8.0e-6 at 151,936, a row's probabilities summing 3.9e-6
  // and 1.9e-5 above 1 (with a label in the bulk, 5.3e-6 and 1.0e-5 low),
  // where the CPU's f64 sum is exact to f32's last bits. Compensated, the
  // two agree to 5e-8: the plain forward and the masked one (one row
  // ignored).
  for (const uint32_t c : {49152u, 151936u})
    for (const bool masked : {false, true}) {
      const std::string label =
          "C=" + std::to_string(c) + (masked ? " masked" : " plain");
      const uint32_t n = 6;
      const CtxKl rows =
          WithALanguageModelTail(MakeCtxKl(n, c, 32, 1.0f, 77), 1234 + c, true);
      const size_t nc = size_t{n} * c;
      const size_t labels_at = nc, loss_at = nc + 16, probs_at = nc + 32;
      std::vector<float> arena(probs_at + nc, 0.0f);
      std::copy(rows.logits.begin(), rows.logits.end(), arena.begin());
      double want = 0.0;
      uint32_t counted = 0;
      for (uint32_t row = 0; row < n; ++row) {
        const float* z = rows.logits.data() + size_t{row} * c;
        const int32_t top = rows.ids[size_t{row} * rows.k];
        const bool ignored = masked && row == 2;
        arena[labels_at + row] = std::bit_cast<float>(ignored ? -1 : top);
        if (ignored) continue;
        double m = -INFINITY, sum = 0.0;
        for (uint32_t i = 0; i < c; ++i) m = std::max(m, double{z[i]});
        for (uint32_t i = 0; i < c; ++i) sum += std::exp(double{z[i]} - m);
        want += m + std::log(sum) - double{z[top]};
        ++counted;
      }
      want /= counted;
      UpdateInstruction ins;
      ins.opcode = static_cast<uint16_t>(masked ? OpCode::kSoftmaxXEntMaskedFwd
                                                : OpCode::kSoftmaxXEntFwd);
      ins.in[0] = MakeArenaRef(0);
      ins.in[1] = MakeArenaRef(labels_at * 4);
      ins.in[2] = MakeArenaRef(loss_at * 4);
      ins.in[3] = MakeArenaRef(probs_at * 4);
      ins.out[0] = n;
      ins.out[1] = c;
      auto twin = RunTwin({ins}, arena, {});
      ASSERT_OK(twin);
      double mass[2] = {0.0, 0.0};
      for (int which = 0; which < 2; ++which) {
        const std::vector<float>& side = which == 0 ? twin->cpu : twin->gpu;
        const std::string who = label + (which == 0 ? " cpu" : " metal");
        for (uint32_t row = 0; row < n; ++row) {
          double sum = 0.0;
          for (uint32_t i = 0; i < c; ++i)
            sum += side[probs_at + size_t{row} * c + i];
          mass[which] = std::max(mass[which], std::fabs(sum - 1.0));
        }
        if (!(mass[which] <= 1e-6))
          ADD_FAILURE(who + ": a row's probabilities sum " +
                      std::to_string(mass[which] * 1e6) + "e-6 from 1");
        if (!(std::fabs(side[loss_at] - want) <= 1e-6))
          ADD_FAILURE(who + ": loss " + std::to_string(side[loss_at]) +
                      " f64 " + std::to_string(want));
      }
      std::printf(
          "  %s: loss f64 %.7f, cpu %+.1e metal %+.1e; worst |sum p - "
          "1| cpu %.1e metal %.1e\n",
          label.c_str(), want, twin->cpu[loss_at] - want,
          twin->gpu[loss_at] - want, mass[0], mass[1]);
    }
}

TEST(MetalBackend, CtxKlTakesATeacherMassBelowFltMinAsTheCpuDoes) {
  if (Skip()) return;
  // The corpus reader admits a teacher probability or a rest mass anywhere
  // in (0, 1], the subnormals included (a sharp teacher's tail, or its rest
  // mass at a low temperature). Such a term is worth at most 1e-36 nats:
  // both backends must score the row as if it were absent, whatever the
  // GPU does with a subnormal operand — not a log of a flushed zero times
  // a mass that was not flushed.
  CtxKl f = MakeCtxKl(6, 64, 4, 1.0f, 2029);
  f.probs[0 * f.k + 1] = 1e-40f;  // row 0: one kept probability
  ASSERT_TRUE(f.rest[2] > 0.0f);
  f.rest[2] = 1e-40f;  // row 2: the rest mass
  // row 4: both, at the smallest float (2^-149)
  f.probs[4 * f.k + 0] = std::numeric_limits<float>::denorm_min();
  f.rest[4] = std::numeric_limits<float>::denorm_min();
  const CtxKlExact exact = CtxKlReference(f);
  auto twin = RunTwin({f.Op(OpCode::kCtxKlFwd), f.Op(OpCode::kCtxKlBwd)},
                      f.Arena(), {});
  ASSERT_OK(twin);
  for (const std::vector<float>* side : {&twin->gpu, &twin->cpu}) {
    EXPECT_TRUE(std::isfinite((*side)[f.loss_at]));
    EXPECT_NEAR((*side)[f.loss_at], exact.loss, 1e-5 * exact.loss);
    size_t bad = 0;
    for (size_t i = 0; i < size_t{f.n} * f.c; ++i)
      bad += !std::isfinite((*side)[f.d_at + i]);
    EXPECT_EQ(bad, size_t{0});
  }
  const double excess =
      std::max(CtxKlGradExcessVsCpu(f, *twin),
               CtxKlGradExcess(f, twin->gpu.data() + f.d_at, exact.d.data(),
                               exact.q.data()));
  if (!(excess <= 1.0))
    ADD_FAILURE("dlogits " + std::to_string(excess) + "x the bound");
  std::printf("  loss f64 %.9f cpu %.9f metal %.9f\n", exact.loss,
              static_cast<double>(twin->cpu[f.loss_at]),
              static_cast<double>(twin->gpu[f.loss_at]));
}

TEST(MetalBackend, ACtxKlRowPastTheKernelBoundRunsOnTheCpuKernels) {
  if (Skip()) return;
  // The static rule (WithinKernelLimits): a row of more than 2^19 classes
  // takes the CPU kernels — the shape decides, never the data. At 2^19 + 1
  // the Metal run's arena is the CPU run's bit for bit and its profile
  // names the CPU-resident opcodes; at 2^19 the GPU kernels run, at the
  // family tolerance.
  constexpr uint32_t kBound = uint32_t{1} << 19;
  for (const uint32_t c : {kBound + 1, kBound}) {
    const bool past = c > kBound;
    const CtxKl f = MakeCtxKl(1, c, 8, 1.0f, 41);
    const std::vector<UpdateInstruction> program = {f.Op(OpCode::kCtxKlFwd),
                                                    f.Op(OpCode::kCtxKlBwd)};
    std::expected<Twin, std::string> twin = std::unexpected("not run");
    const std::string table =
        ProfileTableOf([&] { twin = RunTwin(program, f.Arena(), {}); });
    ASSERT_OK(twin);
    const bool on_cpu = table.find("cpu opcode 59") != std::string::npos &&
                        table.find("cpu opcode 60") != std::string::npos;
    const bool on_gpu = table.find("k_ctx_kl_fwd") != std::string::npos &&
                        table.find("k_ctx_kl_bwd") != std::string::npos;
    EXPECT_EQ(on_cpu, past);
    EXPECT_EQ(on_gpu, !past);
    if (on_cpu == on_gpu) std::printf("%s", table.c_str());
    const size_t nc = size_t{f.n} * f.c;
    if (past) {
      EXPECT_EQ(std::memcmp(twin->gpu.data(), twin->cpu.data(),
                            twin->gpu.size() * sizeof(float)),
                0);
    } else {
      ExpectRangeClose("bound q", *twin, f.q_at, nc, 1e-4, 1e-12);
      ExpectRangeClose("bound loss", *twin, f.loss_at, 1, 1e-5, 1e-6);
      EXPECT_LE(CtxKlGradExcessVsCpu(f, *twin), 1.0);
    }
  }
  // The 32-bit proof the pair shares with every kernel: N * C indexes the
  // logits, N * 32 is the grid.
  auto ctx = [](uint64_t n, uint64_t c) {
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(OpCode::kCtxKlFwd);
    ins.out[0] = PackWords(n, c);
    ins.out[2] = 32;
    return ins;
  };
  EXPECT_TRUE(MetalDispatchFits32(ctx(4096, 49152)));
  EXPECT_FALSE(MetalDispatchFits32(ctx(uint64_t{1} << 16, uint64_t{1} << 16)));
  EXPECT_TRUE(
      MetalDispatchFits32(ctx((uint64_t{1} << 16) - 1, uint64_t{1} << 16)));
  EXPECT_FALSE(MetalDispatchFits32(ctx(uint64_t{1} << 27, 1)));
  EXPECT_TRUE(MetalDispatchFits32(ctx((uint64_t{1} << 27) - 1, 1)));
}

/// A soft-labelled token corpus for the decoder below: 32 records (eight
/// whole batches of four) of 4 + 1 tokens over 16 ids, a teacher's top-4 at
/// T = 2 per position.
constexpr int64_t kCtxVocab = 16, kCtxSeq = 4;
constexpr uint32_t kCtxK = 4;
constexpr float kCtxT = 2.0f;
std::expected<Dataset, std::string> CtxKlData(uint64_t seed) {
  constexpr uint64_t kRecords = 32;
  std::mt19937_64 rng(seed);
  std::vector<int32_t> tokens(kRecords * (kCtxSeq + 1));
  for (int32_t& t : tokens) t = static_cast<int32_t>(rng() % kCtxVocab);
  const SoftTeacherBlock block =
      MakeSoftTeacher(kRecords * kCtxSeq, kCtxVocab, kCtxK, seed + 1);
  SoftLabels soft;
  soft.k = kCtxK;
  soft.temperature_bits = std::bit_cast<uint32_t>(kCtxT);
  soft.ids = block.ids;
  soft.probs = block.probs;
  soft.rest = block.rest;
  return Dataset::FromTokens(std::move(tokens), kRecords, kCtxSeq, {}, 0,
                             std::move(soft));
}
/// The same records with no teacher, for the cross-entropy plan a ctx-kl
/// plan is counted against (a soft corpus is fed to a ctx-kl plan alone).
std::expected<Dataset, std::string> CtxTokenData(uint64_t seed) {
  constexpr uint64_t kRecords = 32;
  std::mt19937_64 rng(seed);
  std::vector<int32_t> tokens(kRecords * (kCtxSeq + 1));
  for (int32_t& t : tokens) t = static_cast<int32_t>(rng() % kCtxVocab);
  return Dataset::FromTokens(std::move(tokens), kRecords, kCtxSeq);
}

TEST(MetalBackend, ACtxKlPlanTrainsAndEvaluatesWithItsLossOnTheGpu) {
  if (Skip()) return;
  // A token decoder's ctx-kl plan and its composite with the cross-entropy:
  // eight AdamW steps and the eval program over a soft-labelled corpus, on
  // the CPU and on Metal, at the family table's tolerance; Metal bitwise
  // run to run; and the profile proves the pair ran on the GPU — its
  // kernels named once per train step and eval batch, no CPU-resident
  // opcode 59 or 60.
  for (const LossKind loss : {LossKind::kCtxKl, LossKind::kXEntPlusCtxKl}) {
    SmfModel m = MakeTinyTokenDecoder(kCtxVocab, 8, 2, kCtxSeq, 16, 43);
    UpdateConfig c = BaseConfig(16);
    c.loss = loss;
    c.soft_k = kCtxK;
    c.temperature = kCtxT;
    c.distill_weight = 0.4f;
    c.optimizer.kind = OptimizerKind::kAdamW;
    auto compiled = UpdateCompiler(c).Compile(m);
    ASSERT_OK(compiled);
    const char* name = loss == LossKind::kCtxKl ? "ctx-kl" : "xent+ctx-kl";
    auto cpu = TrainOn(BackendKind::kCpu, compiled->plan, CtxKlData, 8);
    auto gpu = TrainOn(BackendKind::kMetal, compiled->plan, CtxKlData, 8);
    auto again = TrainOn(BackendKind::kMetal, compiled->plan, CtxKlData, 8);
    ASSERT_OK(cpu);
    ASSERT_OK(gpu);
    ASSERT_OK(again);
    ExpectClose((std::string(name) + " loss curve").c_str(), gpu->curve,
                cpu->curve, 2e-3, 1e-4);
    EXPECT_NEAR(gpu->eval_loss, cpu->eval_loss,
                1e-4 + 2e-3 * std::fabs(cpu->eval_loss));
    ExpectClose((std::string(name) + " persistent").c_str(), gpu->persistent,
                cpu->persistent, 5e-3, 1e-6);
    EXPECT_EQ(std::memcmp(gpu->curve.data(), again->curve.data(),
                          gpu->curve.size() * sizeof(float)),
              0);
    EXPECT_EQ(std::bit_cast<uint32_t>(gpu->eval_loss),
              std::bit_cast<uint32_t>(again->eval_loss));
    EXPECT_TRUE(gpu->persistent == again->persistent);
    std::expected<Run, std::string> profiled = std::unexpected("not run");
    const std::string table = ProfileTableOf([&] {
      profiled = TrainOn(BackendKind::kMetal, compiled->plan, CtxKlData, 8);
    });
    ASSERT_OK(profiled);
    // 8 train steps, then the eval program over 8 batches.
    EXPECT_EQ(ProfileCount(table, "k_ctx_kl_fwd+k_ctx_kl_finish "), 16u);
    EXPECT_EQ(ProfileCount(table, "k_ctx_kl_bwd "), 8u);
    const bool cpu_resident =
        table.find("cpu opcode 59") != std::string::npos ||
        table.find("cpu opcode 60") != std::string::npos;
    EXPECT_FALSE(cpu_resident);
    if (cpu_resident || table.find("k_ctx_kl_bwd") == std::string::npos)
      std::printf("%s", table.c_str());
    // The same statement without a clock or a profile (backend.h): over
    // the same steps and evaluation the plan hands the CPU sub-backend not
    // one instruction more, and drains the GPU not once more, than the
    // cross-entropy plan of the same model does — and the count is the
    // plan's, the same on every run. The CPU backend defers nothing.
    UpdateConfig x = BaseConfig(16);
    x.optimizer.kind = OptimizerKind::kAdamW;
    auto xent = UpdateCompiler(x).Compile(m);
    ASSERT_OK(xent);
    auto hard = TrainOn(BackendKind::kMetal, xent->plan, CtxTokenData, 8);
    ASSERT_OK(hard);
    EXPECT_EQ(gpu->cpu_resident, hard->cpu_resident);
    EXPECT_EQ(gpu->cpu_drains, hard->cpu_drains);
    EXPECT_EQ(gpu->cpu_resident, again->cpu_resident);
    EXPECT_EQ(gpu->cpu_drains, again->cpu_drains);
    EXPECT_EQ(cpu->cpu_resident, 0u);
    EXPECT_EQ(cpu->cpu_drains, 0u);
  }
}

TEST(MetalBackend, ACtxKlPlanPastTheKernelBoundStepsWithItsCpuResidentLoss) {
  // A vocabulary one past the kernels' bound: the pair stays on the CPU (the
  // static rule), between a GPU forward that writes the logits and a GPU
  // backward that reads its dlogits — the backend waits for the one and
  // hands the other over. Eight AdamW steps on the staged soft teacher
  // block match the CPU's at the family table's tolerance, and the profile
  // shows the pair CPU-resident.
  if (Skip()) return;
  constexpr int64_t kVocab = (int64_t{1} << 19) + 1;
  SmfModel m = MakeTinyTokenDecoder(kVocab, 8, 2, 4, 16, 43);
  UpdateConfig c = BaseConfig(16);
  c.loss = LossKind::kCtxKl;
  c.soft_k = 4;
  c.temperature = 2.0f;
  c.optimizer.kind = OptimizerKind::kAdamW;
  auto compiled = UpdateCompiler(c).Compile(m);
  ASSERT_OK(compiled);
  const SoftTeacherBlock block = MakeSoftTeacher(16, kVocab, 4, 4343);
  std::vector<int32_t> tokens(16);
  for (size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<int32_t>((5 * i + 3) % 16);
  struct Steps {
    std::vector<float> curve, persistent;
    uint64_t cpu_resident = 0, cpu_drains = 0;
  };
  const auto run = [&](BackendKind kind) -> std::expected<Steps, std::string> {
    UpdateEngine engine;
    if (auto r = engine.SelectBackend(kind); !r)
      return std::unexpected(r.error());
    if (auto r =
            engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size());
        !r)
      return std::unexpected(r.error());
    FillSoftTeacherSlots(engine, tokens, block);
    Steps out;
    for (int step = 0; step < 8; ++step) {
      engine.ExecuteTrainOnce();
      out.curve.push_back(engine.LossValue());
    }
    out.persistent.resize(engine.header().persistent_size / sizeof(float));
    std::memcpy(out.persistent.data(), engine.arena(),
                out.persistent.size() * sizeof(float));
    out.cpu_resident = engine.cpu_resident_executions();
    out.cpu_drains = engine.cpu_resident_drains();
    return out;
  };
  auto cpu = run(BackendKind::kCpu);
  std::expected<Steps, std::string> gpu = std::unexpected("not run");
  const std::string table =
      ProfileTableOf([&] { gpu = run(BackendKind::kMetal); });
  ASSERT_OK(cpu);
  ASSERT_OK(gpu);
  EXPECT_LT(cpu->curve.back(), cpu->curve.front());  // it learns
  ExpectClose("ctx-kl loss curve", gpu->curve, cpu->curve, 2e-3, 1e-4);
  ExpectClose("ctx-kl persistent", gpu->persistent, cpu->persistent, 5e-3,
              1e-6);
  EXPECT_STR_CONTAINS(table, "cpu opcode 59");
  EXPECT_STR_CONTAINS(table, "cpu opcode 60");
  EXPECT_TRUE(table.find("k_ctx_kl") == std::string::npos);
  // And the counters say what it costs (backend.h): both halves of the pair
  // on the CPU every step, and at least one wait a step — the forward
  // reads logits the GPU has not finished. (A profiled backend flushes
  // after every instruction, so nothing is pending when the pair runs and
  // it counts no drain: the unprofiled run is the one that waits.)
  auto plain = run(BackendKind::kMetal);
  ASSERT_OK(plain);
  EXPECT_GE(plain->cpu_resident, 16u);
  EXPECT_GE(plain->cpu_drains, 8u);
  EXPECT_GE(gpu->cpu_resident, 16u);
  EXPECT_EQ(cpu->cpu_resident, 0u);
  EXPECT_EQ(cpu->cpu_drains, 0u);
}

TEST(MetalBackend, ActivationsStayFiniteAtLargeMagnitude) {
  // The GPU's *fast* tanh returns NaN above ~44, which through the GELU
  // means NaN for any pre-activation past ~10.25; the library must be
  // compiled with the precise transcendental functions. Sweep every
  // activation forward and backward over [-40, 40] on both backends.
  if (Skip()) return;
  auto metal = CreateMetalBackend();
  ASSERT_OK(metal);
  constexpr size_t kArenaBytes = 16384, kN = 801;
  uint8_t* arena =
      static_cast<uint8_t*>(std::aligned_alloc(16384, kArenaBytes));
  ASSERT_TRUE(arena != nullptr);
  std::memset(arena, 0, kArenaBytes);
  float* x = reinterpret_cast<float*>(arena);           // [0, 3204)
  float* dy = reinterpret_cast<float*>(arena + 3264);   // up to 6468
  float* out = reinterpret_cast<float*>(arena + 6528);  // up to 9732
  for (size_t i = 0; i < kN; ++i) {
    x[i] = -40.0f + 0.1f * static_cast<float>(i);
    dy[i] = 0.5f + 0.001f * static_cast<float>(i);
  }
  ASSERT_OK((*metal)->Bind(arena, kArenaBytes, nullptr, 0, 0));
  auto cpu = CreateCpuBackend();
  ASSERT_OK(cpu->Bind(arena, kArenaBytes, nullptr, 0, 0));
  const OpCode fwd[] = {OpCode::kReluFwd, OpCode::kGeluFwd, OpCode::kSiluFwd};
  const OpCode bwd[] = {OpCode::kReluBwd, OpCode::kGeluBwd, OpCode::kSiluBwd};
  StepParams params;
  for (int which = 0; which < 3; ++which) {
    for (int pass = 0; pass < 2; ++pass) {
      UpdateInstruction ins;
      ins.opcode = static_cast<uint16_t>(pass == 0 ? fwd[which] : bwd[which]);
      if (pass == 0) {
        ins.in[0] = MakeArenaRef(0);
        ins.in[1] = MakeArenaRef(6528);
      } else {
        ins.in[0] = MakeArenaRef(3264);
        ins.in[1] = MakeArenaRef(0);
        ins.in[2] = MakeArenaRef(6528);
      }
      ins.out[0] = kN;
      std::vector<float> want(kN), got(kN);
      ASSERT_OK(cpu->Execute(ins, params));
      std::memcpy(want.data(), out, kN * sizeof(float));
      std::memset(out, 0x7f, kN * sizeof(float));  // NaN-ish stale bytes
      ASSERT_OK((*metal)->Execute(ins, params));
      ASSERT_OK((*metal)->Flush());
      std::memcpy(got.data(), out, kN * sizeof(float));
      for (size_t i = 0; i < kN; ++i) {
        EXPECT_TRUE(std::isfinite(got[i]));
        EXPECT_NEAR(got[i], want[i], 1e-4 + 2e-4 * std::fabs(want[i]));
      }
    }
  }
  std::free(arena);
}

TEST(MetalBackend, TheSourceModelStaysOnTheCpuBeyondTheWorkingSet) {
  if (Skip()) return;
  // F5 (#133), the 1.5B rung: a source model the GPU cannot hold beside the
  // arena and rodata stays a CPU mapping — the instructions reading it (the
  // eval program's source-weight GEMMs) run on the CPU sub-backend, the
  // rest on the GPU — and the device line says so. Within the working set
  // the source is wrapped for the GPU as before. Either way the product
  // agrees with the CPU backend's: bit for bit when it ran there.
  constexpr uint32_t M = 8, N = 16, K = 32;
  constexpr size_t kPage = 16384;
  std::vector<float> arena(M * K + M * N, 0.0f);
  std::mt19937_64 rng(2026);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  for (uint32_t i = 0; i < M * K; ++i) arena[i] = unit(rng);
  // The source model: one page, page-aligned, as mmap hands the engine one.
  float* source = static_cast<float*>(std::aligned_alloc(kPage, kPage));
  ASSERT_TRUE(source != nullptr);
  std::memset(source, 0, kPage);
  for (uint32_t i = 0; i < K * N; ++i) source[i] = unit(rng);
  UpdateInstruction gemm;
  gemm.opcode = static_cast<uint16_t>(OpCode::kGemmNN);
  gemm.in[0] = MakeArenaRef(0);
  gemm.in[1] = MakeSourceRef(0);
  gemm.in[2] = MakeArenaRef(M * K * sizeof(float));
  gemm.out[0] = M;
  gemm.out[1] = N;
  gemm.out[2] = K;
  struct Out {
    std::vector<float> c;
    std::string device;
  };
  auto run = [&](bool metal,
                 const char* working_set) -> std::expected<Out, std::string> {
    if (working_set)
      setenv("SEEML_METAL_WORKING_SET", working_set, 1);
    else
      unsetenv("SEEML_METAL_WORKING_SET");
    auto backend =
        metal ? CreateMetalBackend()
              : std::expected<std::unique_ptr<ExecutorBackend>, std::string>(
                    CreateCpuBackend());
    unsetenv("SEEML_METAL_WORKING_SET");
    if (!backend) return std::unexpected(backend.error());
    uint8_t* mem = static_cast<uint8_t*>(std::aligned_alloc(kPage, kPage));
    if (!mem) return std::unexpected("aligned_alloc failed");
    std::memset(mem, 0, kPage);
    std::memcpy(mem, arena.data(), arena.size() * sizeof(float));
    auto fail = [&](std::string why) {
      std::free(mem);
      return std::unexpected(std::move(why));
    };
    if (auto r = (*backend)->Bind(mem, kPage, nullptr, 0, 0); !r)
      return fail(r.error());
    if (auto r = (*backend)->BindSource(
            reinterpret_cast<const uint8_t*>(source), K * N * sizeof(float));
        !r)
      return fail(r.error());
    StepParams params;
    if (auto r = (*backend)->Execute(gemm, params); !r) return fail(r.error());
    if (auto r = (*backend)->Flush(); !r) return fail(r.error());
    Out out;
    out.c.resize(M * N);
    std::memcpy(out.c.data(), mem + M * K * sizeof(float),
                M * N * sizeof(float));
    out.device = (*backend)->device();
    backend->reset();
    std::free(mem);
    return out;
  };
  ASSERT_OK_AND_ASSIGN(Out cpu, run(false, nullptr));
  // A working set of 20,000 bytes holds the one-page arena (16,384) but not
  // the source page beside it: the source stays on the CPU.
  ASSERT_OK_AND_ASSIGN(Out diverted, run(true, "20000"));
  EXPECT_TRUE(diverted.device.find("source model on the CPU") !=
              std::string::npos);
  EXPECT_EQ(std::memcmp(diverted.c.data(), cpu.c.data(), M * N * sizeof(float)),
            0);
  ASSERT_OK_AND_ASSIGN(Out resident, run(true, nullptr));
  EXPECT_TRUE(resident.device.find("source model on the CPU") ==
              std::string::npos);
  ExpectClose("source gemm", resident.c, cpu.c, 1e-5, 1e-6);
  std::free(source);
}

TEST(MetalBackend, MergeDeltasMatchCpuAtTolerance) {
  if (Skip()) return;
  SmfModel m = MakeMlp(16, 32, 4, 43);
  auto compiled = UpdateCompiler(BaseConfig(16)).Compile(m);
  ASSERT_OK(compiled);
  std::vector<float> deltas[2];
  int i = 0;
  for (BackendKind kind : {BackendKind::kCpu, BackendKind::kMetal}) {
    UpdateEngine engine;
    ASSERT_OK(engine.SelectBackend(kind));
    ASSERT_OK(
        engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size()));
    auto data = ClassData(17);
    ASSERT_OK(data);
    TrainOptions options;
    options.log_every = 0;
    ASSERT_OK(engine.Train(*data, 6, options));
    ASSERT_OK(engine.RunMerge());
    for (const auto& ad : compiled->adapters)
      for (int64_t e = 0; e < ad.k * ad.m; ++e)
        deltas[i].push_back(
            ReadArenaF32(engine, ad.delta_ref, static_cast<uint64_t>(e)));
    ++i;
  }
  ExpectClose("merge deltas", deltas[1], deltas[0], 5e-3, 1e-6);
}

// --- F7 #138 step 4: the low-rank epilogue, fused at dispatch -----------------
// At a LoRA site the plan carries the base product into C and then the
// rank-r product with C as its addend; the Metal backend runs the pair as
// one dispatch (PlanLowRank, k_gemm_*_lr) that writes C and C' with the
// bits of the two. SEEML_METAL_UNFUSED_LOWRANK=1 keeps the pair apart —
// the control these tests run against.

struct FoldRun {
  std::vector<float> arena;
  uint64_t fused = 0;
};

// One instruction stream on Metal, with the fold on or off, the range
// shown to the backend as the engine shows it (BeginRange / EndRange).
std::expected<FoldRun, std::string> RunMetalFold(
    const std::vector<UpdateInstruction>& program,
    const std::vector<float>& arena_init, const std::vector<uint8_t>& rodata,
    bool unfused, size_t split_at = 0) {
  if (unfused)
    setenv("SEEML_METAL_UNFUSED_LOWRANK", "1", 1);
  else
    unsetenv("SEEML_METAL_UNFUSED_LOWRANK");
  auto backend = CreateMetalBackend();
  unsetenv("SEEML_METAL_UNFUSED_LOWRANK");
  if (!backend) return std::unexpected(backend.error());
  const size_t bytes =
      (arena_init.size() * sizeof(float) + 16383) & ~size_t{16383};
  uint8_t* arena = static_cast<uint8_t*>(std::aligned_alloc(16384, bytes));
  if (!arena) return std::unexpected("aligned_alloc failed");
  std::memset(arena, 0, bytes);
  std::memcpy(arena, arena_init.data(), arena_init.size() * sizeof(float));
  auto fail = [&](std::string why) {
    std::free(arena);
    return std::unexpected(std::move(why));
  };
  if (auto r = (*backend)->Bind(arena, bytes, rodata.data(), rodata.size(),
                                rodata.size());
      !r)
    return fail(r.error());
  StepParams params;
  // As the engine's step-timing split shows it: the whole program, run as
  // two ranges cut at `split` (the whole program as one range at 0).
  const size_t split = std::min(split_at, program.size());
  for (size_t half = 0; half < 2; ++half) {
    const size_t begin = half == 0 ? 0 : split;
    const size_t end = half == 0 ? split : program.size();
    if (begin == end) continue;
    (*backend)->BeginRange(std::span<const UpdateInstruction>(program), begin,
                           end);
    for (size_t idx = begin; idx < end; ++idx)
      if (auto r = (*backend)->Execute(program[idx], params); !r) {
        (*backend)->EndRange();
        return fail(r.error());
      }
    auto flushed = (*backend)->Flush();
    (*backend)->EndRange();
    if (!flushed) return fail(flushed.error());
  }
  FoldRun run;
  run.arena.resize(arena_init.size());
  std::memcpy(run.arena.data(), arena, arena_init.size() * sizeof(float));
  run.fused = (*backend)->fused_dispatches();
  backend->reset();
  std::free(arena);
  return run;
}

// One LoRA site's instruction stream at a geometry: the fold against the
// unfused control, bit for bit, over the legality and store-drop cases.
void CheckLowRankFoldAt(uint32_t M, uint32_t N, uint32_t K) {
  constexpr uint32_t R = 8;
  std::printf("  [ geometry ] M=%u N=%u K=%u R=%u\n", M, N, K, R);
  // Floats: X [M,K], W [K,N] (the f32 base), A [K,R], B [R,N], T [M,R],
  // C [M,N], C' [M,N], Z [M,N] (a bystander), each 16-byte aligned (every
  // extent is a multiple of four floats at both geometries).
  const uint64_t X = 0, W = X + M * K, A = W + K * N, B = A + K * R,
                 T = B + R * N, C = T + M * R, C2 = C + M * N, Z = C2 + M * N,
                 total = Z + M * N;
  std::vector<float> arena(total, 0.0f);
  std::mt19937 rng(2026);
  std::normal_distribution<float> g(0.0f, 1.0f);
  for (uint64_t i = X; i < W; ++i) arena[i] = 0.5f * g(rng);
  for (uint64_t i = W; i < A; ++i) arena[i] = 0.1f * g(rng);
  for (uint64_t i = A; i < B; ++i) arena[i] = 0.1f * g(rng);
  for (uint64_t i = B; i < T; ++i) arena[i] = 0.1f * g(rng);
  // The q8 base: W's int8 levels in rodata, one per-tensor scale.
  std::vector<uint8_t> rodata(K * N);
  std::uniform_int_distribution<int> q(-127, 127);
  for (auto& b : rodata) b = static_cast<uint8_t>(static_cast<int8_t>(q(rng)));
  const float q8_scale = 0.01f;

  auto gemm = [](OpCode op, uint64_t a, uint64_t b, uint64_t c, uint32_t m,
                 uint32_t n, uint32_t k) {
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(op);
    ins.in[0] = a * sizeof(float);
    ins.in[1] = b * sizeof(float);
    ins.in[2] = c * sizeof(float);
    ins.out[0] = m;
    ins.out[1] = n;
    ins.out[2] = k;
    return ins;
  };
  UpdateInstruction base = gemm(OpCode::kGemmNN, X, W, C, M, N, K);
  UpdateInstruction base_q8 = gemm(OpCode::kGemmNNQ8, X, 0, C, M, N, K);
  base_q8.in[1] = MakeRodataRef(0);
  base_q8.in[3] = F32Bits(q8_scale);
  UpdateInstruction proj = gemm(OpCode::kGemmNN, X, A, T, M, R, K);
  UpdateInstruction lora = gemm(OpCode::kGemmNN, T, B, C2, M, N, R);
  lora.flags = kFlagGemmAddend;
  lora.in[3] = C * sizeof(float);
  lora.imm = static_cast<uint32_t>(F32Bits(0.75f));
  auto add_n = [](uint64_t a, uint64_t b, uint64_t out, uint64_t n) {
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(OpCode::kAddEW);
    ins.in[0] = a * sizeof(float);
    ins.in[1] = b * sizeof(float);
    ins.in[2] = out * sizeof(float);
    ins.out[0] = n;
    return ins;
  };
  auto add = [&](uint64_t a, uint64_t b, uint64_t out) {
    return add_n(a, b, out, M * N);
  };
  // dst += src: a read-modify-write the validator describes as one write.
  auto accumulate = [&](uint64_t dst, uint64_t src) {
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(OpCode::kAccumulate);
    ins.in[0] = dst * sizeof(float);
    ins.in[1] = src * sizeof(float);
    ins.out[0] = M * N;
    return ins;
  };
  struct Case {
    const char* name;
    std::vector<UpdateInstruction> program;
    uint64_t fused;  // pairs the fold may take
    bool c_stored;   // the base value's store stays (C is read again)
    size_t split;    // the program run as two ranges cut here (0: one)
  };
  const Case cases[] = {
      // Nothing reads C after the pair: its store is dropped.
      {"f32 site", {base, proj, lora}, 1, false, 0},
      {"q8 site", {base_q8, proj, lora}, 1, false, 0},
      // C read after the pair: fused, and C written as before.
      {"C read after", {base, proj, lora, add(C, C, Z)}, 1, true, 0},
      // C overwritten whole after the pair: fused, the store dropped (the
      // arena ends the same either way; the drop is the kernel's).
      {"C overwritten after", {base, proj, lora, add(Z, Z, C)}, 1, true, 0},
      // Part of C overwritten after the pair: the rest may be read; stored.
      {"C half-written after",
       {base, proj, lora, add_n(Z, Z, C, M * N / 2)},
       1,
       true,
       0},
      // C accumulated into after the pair — a read-modify-write the
      // validator describes as one covering write: stored.
      {"C accumulated after", {base, proj, lora, accumulate(C, Z)}, 1, true, 0},
      // C read in the NEXT range (the step-timing split): the plan sees the
      // whole program, so the store stays.
      {"C read next range", {base, proj, lora, add(C, C, Z)}, 1, true, 3},
      // The pair cut by the range boundary: both halves run apart.
      {"pair split", {base, proj, lora, add(C, C, Z)}, 0, true, 2},
      // A read of C between the two: the base must have written it by then.
      {"C read between", {base, proj, add(C, C, Z), lora}, 0, true, 0},
      // A write to X between: the deferred base would read the new X.
      {"X written between", {base, proj, add(Z, Z, X), lora}, 0, true, 0},
  };
  for (const Case& cs : cases) {
    auto fused =
        RunMetalFold(cs.program, arena, rodata, /*unfused=*/false, cs.split);
    auto apart =
        RunMetalFold(cs.program, arena, rodata, /*unfused=*/true, cs.split);
    ASSERT_OK(fused);
    ASSERT_OK(apart);
    std::printf("  [ %-22s ] fused dispatches %llu (expected %llu), C %s\n",
                cs.name, static_cast<unsigned long long>(fused->fused),
                static_cast<unsigned long long>(cs.fused),
                cs.c_stored ? "stored" : "not stored");
    EXPECT_EQ(fused->fused, cs.fused);
    EXPECT_EQ(apart->fused, 0u);
    // Bit for bit: every float outside C, and C too where its store stays;
    // where it is dropped C keeps its initial zeros in the fused run.
    uint64_t first_diff = total;
    bool c_zero = true;
    for (uint64_t i = 0; i < total; ++i) {
      const bool in_c = i >= C && i < C + M * N;
      if (in_c && !cs.c_stored) {
        c_zero = c_zero && fused->arena[i] == 0.0f;
        continue;
      }
      if (fused->arena[i] != apart->arena[i] && first_diff == total)
        first_diff = i;
    }
    EXPECT_EQ(first_diff, total);
    if (first_diff != total)
      std::printf("    first difference at float %llu: %.9g vs %.9g\n",
                  static_cast<unsigned long long>(first_diff),
                  fused->arena[first_diff], apart->arena[first_diff]);
    if (!cs.c_stored) EXPECT_TRUE(c_zero);
    // And against the CPU reference at the GEMM twin's tolerance.
    auto twin = RunTwin(cs.program, arena, rodata);
    ASSERT_OK(twin);
    ExpectRangeClose((std::string(cs.name) + " C'").c_str(), *twin, C2, M * N,
                     2e-4, 2e-4);
  }
}

TEST(MetalBackend, TheLowRankFoldIsTheTwoDispatchesAndKnowsItsLegality) {
  if (Skip()) return;
  // One full tile with N a multiple of four (C' as float4s), then ragged
  // tiles in both M and N with N not a multiple of four: the zero-filled
  // staging past the edges and the scalar store of C'.
  CheckLowRankFoldAt(64, 64, 64);
  CheckLowRankFoldAt(100, 70, 48);
}

std::expected<Dataset, std::string> WideClassData(uint64_t seed) {
  return MakeClassificationData(64, 64, seed);
}

TEST(MetalBackend, ACpuScopedCertificateRunsThePlanExactOnMetal) {
  // A certificate scoped to the CPU (certify_numerics.py --scope cpu)
  // priced Accelerate's f32 SGEMM, which rounds no input; the Metal
  // tensor-op kernels round to bf16. So under RelaxedPlanPermit's
  // kCpuOnly the engine clears the relaxed bit on Metal: no relaxed kernel
  // runs, and the training is the exact plan's bit for bit. The same plan
  // under an all-backend permit runs relaxed where the library exists.
  if (Skip()) return;
  SmfModel m = MakeMlp(64, 64, 4, 42);
  UpdateConfig c = BaseConfig(32);
  auto exact = UpdateCompiler(c).Compile(m);
  ASSERT_OK(exact);
  c.precision = Precision::kCertifiedBf16;
  auto relaxed = UpdateCompiler(c).Compile(m);
  ASSERT_OK(relaxed);
  PlanHeader h;
  std::memcpy(&h, relaxed->plan.data(), sizeof(h));
  using Scope = RelaxedPlanPermit::Scope;
  const auto cpu_only =
      RelaxedPlanPermit::CertifiedPlan(h.plan_hash, Scope::kCpuOnly);
  auto base = TrainOn(BackendKind::kMetal, exact->plan, WideClassData, 6);
  ASSERT_OK(base);
  auto scoped =
      TrainOn(BackendKind::kMetal, relaxed->plan, WideClassData, 6, cpu_only);
  ASSERT_OK(scoped);
  EXPECT_GT(scoped->relaxed_declined, 0u);
  EXPECT_EQ(scoped->relaxed_executions, 0u);
  ASSERT_EQ(scoped->curve.size(), base->curve.size());
  EXPECT_EQ(std::memcmp(scoped->curve.data(), base->curve.data(),
                        base->curve.size() * sizeof(float)),
            0);
  EXPECT_TRUE(scoped->persistent == base->persistent);
  EXPECT_EQ(scoped->eval_loss, base->eval_loss);
  // On the CPU the scope declines nothing.
  auto on_cpu =
      TrainOn(BackendKind::kCpu, relaxed->plan, WideClassData, 2, cpu_only);
  ASSERT_OK(on_cpu);
  EXPECT_EQ(on_cpu->relaxed_declined, 0u);
  // Every backend's certificate: nothing declined, and the tensor-op GEMMs
  // run where this host has the library.
  auto all = TrainOn(BackendKind::kMetal, relaxed->plan, WideClassData, 6,
                     RelaxedPlanPermit::CertifiedPlan(h.plan_hash));
  ASSERT_OK(all);
  EXPECT_EQ(all->relaxed_declined, 0u);
  if (all->device.find("Metal 4 tensor-op library available") !=
      std::string::npos)
    EXPECT_GT(all->relaxed_executions, 0u);
  // A plan loaded for the CPU and moved to Metal is declined there too.
  UpdateEngine engine;
  ASSERT_OK(engine.LoadFromMemory(relaxed->plan.data(), relaxed->plan.size(),
                                  cpu_only));
  EXPECT_EQ(engine.relaxed_declined(), 0u);
  ASSERT_OK(engine.SelectBackend(BackendKind::kMetal));
  EXPECT_EQ(engine.relaxed_declined(), scoped->relaxed_declined);
}

TEST(MetalBackend, ANonFiniteGradientNormIsRefusedAlikeOnBothBackends) {
  // CR1 #142 F09 / F11 / F13 — the twin verdict: a gradient with an
  // infinity in it reaches a clip (fused into SGD, fused into AdamW, or the
  // standalone kClipNorm ahead of a plain step), and both backends refuse
  // with one string, parameters, moments and gradient untouched; a zero
  // clip threshold is refused before anything runs. The GPU used to write
  // NaN into p, m and v where the CPU refused, and to scale by stale
  // scratch on a zero threshold.
  if (Skip()) return;
  // Arena (bytes): p at 0, g at 64, m at 128, v at 192 — four floats each.
  const std::vector<float> p0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> g_inf = {1.0f, INFINITY, 2.0f, 3.0f};
  const std::vector<float> g_ok = {3.0f, -4.0f, 12.0f, 0.0f};
  auto arena_with = [&](const std::vector<float>& g) {
    std::vector<float> a(64, 0.0f);
    std::copy(p0.begin(), p0.end(), a.begin());
    std::copy(g.begin(), g.end(), a.begin() + 16);
    return a;
  };
  const std::vector<uint8_t> no_rodata(64, 0);
  UpdateInstruction sgd;
  sgd.opcode = static_cast<uint16_t>(OpCode::kSgdStep);
  sgd.in[0] = MakeArenaRef(0);
  sgd.in[1] = MakeArenaRef(64);
  sgd.out[0] = 4;
  UpdateInstruction sgd_clip = sgd;
  sgd_clip.out[1] = F32Bits(1.0f);
  UpdateInstruction adamw_clip;
  adamw_clip.opcode = static_cast<uint16_t>(OpCode::kAdamWStep);
  adamw_clip.in[0] = MakeArenaRef(0);
  adamw_clip.in[1] = MakeArenaRef(64);
  adamw_clip.in[2] = MakeArenaRef(128);
  adamw_clip.in[3] = MakeArenaRef(192);
  adamw_clip.out[0] = 4;
  adamw_clip.out[1] = F32Bits(1.0f);
  UpdateInstruction clip;
  clip.opcode = static_cast<uint16_t>(OpCode::kClipNorm);
  clip.in[0] = MakeArenaRef(64);
  clip.in[1] = F32Bits(1.0f);
  clip.out[0] = 4;
  UpdateInstruction clip_zero = clip;
  clip_zero.in[1] = F32Bits(0.0f);
  struct Case {
    const char* name;
    std::vector<UpdateInstruction> program;
    const char* verdict;  // the substring both backends must return
  };
  const Case cases[] = {
      {"sgd + fused clip", {sgd_clip}, "gradient norm is not finite"},
      {"adamw + fused clip", {adamw_clip}, "gradient norm is not finite"},
      {"clip_norm, then a plain sgd",
       {clip, sgd},
       "gradient norm is not finite"},
      // Both name the threshold: the CPU in the executor's words, Metal in
      // the validator's — it re-validates every instruction at dispatch,
      // so the rule from the load refuses it before the executor's check.
      {"clip_norm with a zero threshold", {clip_zero, sgd}, "threshold"},
  };
  StepParams params;
  params.lr = 0.1f;
  params.step = 1;
  for (const Case& c : cases) {
    for (int which = 0; which < 2; ++which) {
      auto backend =
          which == 0
              ? std::expected<std::unique_ptr<ExecutorBackend>, std::string>(
                    CreateCpuBackend())
              : CreateMetalBackend();
      ASSERT_OK(backend);
      const std::vector<float> init = arena_with(g_inf);
      const size_t bytes = 16384;
      uint8_t* arena = static_cast<uint8_t*>(std::aligned_alloc(16384, bytes));
      ASSERT_TRUE(arena != nullptr);
      std::memset(arena, 0, bytes);
      std::memcpy(arena, init.data(), init.size() * sizeof(float));
      ASSERT_OK((*backend)->Bind(arena, bytes, no_rodata.data(),
                                 no_rodata.size(), no_rodata.size()));
      // As the engine runs a program: stop at the first refusal.
      std::string error;
      for (const auto& ins : c.program)
        if (auto r = (*backend)->Execute(ins, params); !r) {
          error = r.error();
          break;
        }
      if (auto r = (*backend)->Flush(); !r && error.empty()) error = r.error();
      const std::string what =
          std::string(c.name) + " on " + (*backend)->name();
      if (error.find(c.verdict) == std::string::npos)
        ADD_FAILURE(what + ": expected a refusal naming '" + c.verdict +
                    "', got '" + error + "'");
      // p, m, v and g: as they were, bit for bit — the refusal wrote nothing.
      std::vector<float> after(init.size());
      std::memcpy(after.data(), arena, after.size() * sizeof(float));
      for (size_t i = 0; i < after.size(); ++i)
        if (std::bit_cast<uint32_t>(after[i]) !=
            std::bit_cast<uint32_t>(init[i])) {
          ADD_FAILURE(what + ": arena float " + std::to_string(i) +
                      " was written by a refused step");
          break;
        }
      backend->reset();  // unbind before the arena goes away
      std::free(arena);
    }
  }
  // The positive control: a finite gradient over the cap, clipped and
  // stepped alike (at tolerance: the GPU's norm sums in f32, the CPU's in
  // f64), so the refusals above are not a backend that stopped working.
  // (RunTwin steps with its default parameters — a learning rate of 0 —
  // so the clipped gradient, floats 16..19, is what the two must agree on.)
  auto twin = RunTwin({clip, sgd}, arena_with(g_ok), no_rodata);
  ASSERT_OK(twin);
  ExpectRangeClose("clip_norm over the cap", *twin, 16, 4, 1e-6, 1e-6);
  EXPECT_NEAR(twin->cpu[16], 3.0f / 13.0f, 1e-6);  // ||g|| = 13, cap 1
}

TEST(MetalBackend, AFiniteNormPastTheF32SumIsClippedOnCpuAndRefusedOnMetal) {
  // The one input the two clips answer differently (backend.h,
  // kNonFiniteNormRefusal): 64 floats of 1e20 have the finite norm 8e20,
  // which the CPU's double sum finds and clips to the cap; their squares
  // overflow the GPU's f32 sum, so Metal refuses the step with the
  // non-finite verdict and writes nothing.
  if (Skip()) return;
  constexpr size_t kCount = 64;
  UpdateInstruction clip;
  clip.opcode = static_cast<uint16_t>(OpCode::kClipNorm);
  clip.in[0] = MakeArenaRef(0);
  clip.in[1] = F32Bits(1.0f);
  clip.out[0] = kCount;
  const std::vector<uint8_t> no_rodata(64, 0);
  for (int which = 0; which < 2; ++which) {
    auto backend =
        which == 0
            ? std::expected<std::unique_ptr<ExecutorBackend>, std::string>(
                  CreateCpuBackend())
            : CreateMetalBackend();
    ASSERT_OK(backend);
    const size_t bytes = 16384;
    uint8_t* arena = static_cast<uint8_t*>(std::aligned_alloc(16384, bytes));
    ASSERT_TRUE(arena != nullptr);
    std::memset(arena, 0, bytes);
    const float big = 1e20f;
    for (size_t i = 0; i < kCount; ++i)
      std::memcpy(arena + i * sizeof(float), &big, sizeof(float));
    ASSERT_OK((*backend)->Bind(arena, bytes, no_rodata.data(), no_rodata.size(),
                               no_rodata.size()));
    std::string error;
    if (auto r = (*backend)->Execute(clip, StepParams{}); !r) error = r.error();
    if (auto r = (*backend)->Flush(); !r && error.empty()) error = r.error();
    std::vector<float> after(kCount);
    std::memcpy(after.data(), arena, kCount * sizeof(float));
    backend->reset();  // unbind before the arena goes away
    std::free(arena);
    if (which == 0) {
      EXPECT_EQ(error, std::string());
      for (const float g : after) EXPECT_EQ(g, 0.125f);  // 1e20 / 8e20
    } else {
      EXPECT_EQ(error, std::string(kNonFiniteNormRefusal));
      for (const float g : after)
        EXPECT_EQ(std::bit_cast<uint32_t>(g), std::bit_cast<uint32_t>(big));
    }
  }
}

TEST(MetalBackend, TheSegmentMaskIsAppliedAlike) {
  // #191: the starts bit for bit, and the masked forward at tolerance (the
  // GEMMs' own), with masked probabilities exact zeros on both backends.
  if (Skip()) return;
  const uint32_t B = 2, S = 8, H = 2, d = 4, D = H * d;
  // Arena (floats): tokens 0..15, starts 16..31, q 32.., k, v, o, P.
  const uint64_t tok = 0, st = 16, q = 32, kk = q + B * S * D,
                 v = kk + B * S * D, o = v + B * S * D, p = o + B * S * D;
  std::vector<float> arena(p + B * H * S * S, 0.0f);
  const int32_t ids[] = {1, 2, 9, 3, 4, 9, 5, 6, 7, 8, 1, 2, 3, 4, 5, 9};
  std::memcpy(arena.data() + tok, ids, sizeof(ids));
  std::mt19937 rng(7);
  std::normal_distribution<float> n01;
  for (uint64_t i = q; i < o; ++i) arena[i] = n01(rng);
  UpdateInstruction starts;
  starts.opcode = static_cast<uint16_t>(OpCode::kSegmentStarts);
  starts.in[0] = MakeArenaRef(tok * 4);
  starts.in[1] = MakeArenaRef(st * 4);
  starts.out[0] = (uint64_t{B} << 32) | S;
  starts.out[1] = 9;
  UpdateInstruction fwd;
  fwd.opcode = static_cast<uint16_t>(OpCode::kAttnFwdSeg);
  fwd.in[0] = MakeArenaRef(q * 4);
  fwd.in[1] = MakeArenaRef(kk * 4);
  fwd.in[2] = MakeArenaRef(v * 4);
  fwd.in[3] = MakeArenaRef(o * 4);
  fwd.out[0] = MakeArenaRef(p * 4);
  fwd.out[1] = PackAttnGeometry(B, S, H, d);
  fwd.out[2] = MakeArenaRef(st * 4);
  auto twin = RunTwin({starts, fwd}, arena, std::vector<uint8_t>(64, 0));
  ASSERT_OK(twin);
  for (uint64_t i = st; i < st + B * S; ++i)
    EXPECT_EQ(std::bit_cast<uint32_t>(twin->cpu[i]),
              std::bit_cast<uint32_t>(twin->gpu[i]));
  // after the EOS at 2
  EXPECT_EQ(std::bit_cast<int32_t>(twin->cpu[st + 4]), 3);
  ExpectRangeClose("the masked output", *twin, o, B * S * D, 1e-5, 1e-5);
  ExpectRangeClose("the masked probabilities", *twin, p, B * H * S * S, 1e-5,
                   1e-5);
  // Garbage starts (review 2026-11-16 D1): both backends clamp them into
  // [0, i] alike — the same probabilities, no write outside the P cache.
  {
    std::vector<float> bad = arena;
    const int32_t garbage[] = {
        -5, 104, -2147483647 - 1, 2147483647, 3, 0, 9, 1, 0, 0, 0, 0, 0, 0,
        0,  0};
    std::memcpy(bad.data() + st, garbage, sizeof(garbage));
    auto clamped = RunTwin({fwd}, bad, std::vector<uint8_t>(64, 0));
    ASSERT_OK(clamped);
    ExpectRangeClose("clamped probabilities", *clamped, p, B * H * S * S, 1e-5,
                     1e-5);
    ExpectRangeClose("clamped output", *clamped, o, B * S * D, 1e-5, 1e-5);
  }
  // Row 6 of window 0 starts at 6 (EOS at 5): keys 0..5 are exact zeros.
  for (uint32_t h = 0; h < H; ++h)
    for (uint32_t j = 0; j < 6; ++j) {
      EXPECT_EQ(twin->cpu[p + (h * S + 6) * S + j], 0.0f);
      EXPECT_EQ(twin->gpu[p + (h * S + 6) * S + j], 0.0f);
    }
}

TEST(MetalBackend, TheTiledSegmentMaskIsAppliedAlike) {
  // #191 step 2 (plan v26): the masked tiled forward and the three backward
  // passes that read each row's start from the stats row, on all three
  // kernel forms — per row (head width 96), blocked (16 and 48) and, under
  // kFlagRelaxed, the matrix-tile form — against the CPU family at the
  // tiled kernels' tolerance, bitwise run to run, the start column bit for
  // bit. Window 0 holds consecutive EOS (a one-token document) and EOS at
  // 31 and, where S allows, at 127: documents that start on a 32-row and a
  // 128-row block edge. A second run perturbs the first document's rows
  // and the later documents' results on the GPU do not move by a bit.
  if (Skip()) return;
  struct Shape {
    uint32_t B, S, H, d;
  };
  for (const Shape sh :
       {Shape{2, 40, 2, 16}, Shape{1, 130, 3, 48}, Shape{1, 70, 2, 96}})
    for (const uint16_t flags : {uint16_t{0}, seeml::update::kFlagRelaxed}) {
      const size_t n = size_t{sh.B} * sh.S * sh.H * sh.d;
      const size_t rows = size_t{sh.B} * sh.H * sh.S;
      const size_t D = size_t{sh.H} * sh.d;
      const size_t ids = (size_t{sh.B} * sh.S + 3) & ~size_t{3};
      // Arena (floats): q, k, v, dO, o, stats [rows, 4], dq, dk, dv, then
      // the i32 tokens and starts.
      const size_t q_at = 0, k_at = n, v_at = 2 * n, do_at = 3 * n,
                   o_at = 4 * n;
      const size_t st_at = 5 * n, dq_at = st_at + rows * 4, dk_at = dq_at + n,
                   dv_at = dk_at + n, tok_at = dv_at + n, ss_at = tok_at + ids,
                   total = ss_at + ids;
      std::vector<float> arena(total, 0.0f);
      std::mt19937_64 rng(5191 + sh.S + sh.d);
      std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
      for (size_t i = 0; i < 4 * n; ++i) arena[i] = unit(rng);
      const int32_t eos = 9;
      std::vector<int32_t> tokens(size_t{sh.B} * sh.S, 1);
      for (uint32_t at : {5u, 6u, 31u, 127u})
        if (at < sh.S) tokens[at] = eos;
      std::memcpy(arena.data() + tok_at, tokens.data(),
                  tokens.size() * sizeof(int32_t));
      auto ref = [](size_t floats) { return MakeArenaRef(floats * 4); };
      UpdateInstruction starts;
      starts.opcode = static_cast<uint16_t>(OpCode::kSegmentStarts);
      starts.in[0] = ref(tok_at);
      starts.in[1] = ref(ss_at);
      starts.out[0] = (uint64_t{sh.B} << 32) | sh.S;
      starts.out[1] = static_cast<uint64_t>(eos);
      UpdateInstruction fwd;
      fwd.opcode = static_cast<uint16_t>(OpCode::kAttnFwdTiledSeg);
      fwd.flags = flags;
      fwd.in[0] = ref(q_at);
      fwd.in[1] = ref(k_at);
      fwd.in[2] = ref(v_at);
      fwd.in[3] = ref(o_at);
      fwd.out[0] = ref(st_at);
      fwd.out[1] = PackAttnGeometry(sh.B, sh.S, sh.H, sh.d);
      fwd.out[2] = ref(ss_at);
      std::vector<UpdateInstruction> program = {starts, fwd};
      for (const auto& [op, result] :
           {std::pair{OpCode::kAttnDQTiled, dq_at},
            std::pair{OpCode::kAttnDKTiled, dk_at},
            std::pair{OpCode::kAttnDVTiled, dv_at}}) {
        UpdateInstruction ins;
        ins.opcode = static_cast<uint16_t>(op);
        ins.flags = flags;
        ins.in[0] = ref(q_at);
        ins.in[1] = ref(k_at);
        ins.in[2] = ref(v_at);
        ins.in[3] = ref(do_at);
        ins.out[0] = ref(st_at);
        ins.out[1] = ref(result);
        ins.out[2] = PackAttnGeometry(sh.B, sh.S, sh.H, sh.d);
        program.push_back(ins);
      }
      auto twin = RunTwin(program, arena, {});
      ASSERT_OK(twin);
      auto again = RunTwin(program, arena, {});
      ASSERT_OK(again);
      const std::string tag = std::to_string(sh.S) + "x" +
                              std::to_string(sh.d) +
                              (flags ? " relaxed" : " exact");
      ExpectRangeClose((tag + " o").c_str(), *twin, o_at, n, 1e-4, 1e-5);
      ExpectRangeClose((tag + " dq").c_str(), *twin, dq_at, n, 1e-4, 1e-5);
      ExpectRangeClose((tag + " dk").c_str(), *twin, dk_at, n, 1e-4, 1e-5);
      ExpectRangeClose((tag + " dv").c_str(), *twin, dv_at, n, 1e-4, 1e-5);
      EXPECT_EQ(std::memcmp(&twin->gpu[o_at], &again->gpu[o_at],
                            (tok_at - o_at) * sizeof(float)),
                0);
      // The start column: each row's document start, alike on both
      // backends, and the starts themselves bit for bit.
      for (size_t i = 0; i < size_t{sh.B} * sh.S; ++i)
        EXPECT_EQ(std::bit_cast<uint32_t>(twin->cpu[ss_at + i]),
                  std::bit_cast<uint32_t>(twin->gpu[ss_at + i]));
      for (size_t r = 0; r < rows; ++r) {
        const size_t b = r / (size_t{sh.H} * sh.S), i = r % sh.S;
        const float want = static_cast<float>(
            std::bit_cast<int32_t>(twin->cpu[ss_at + b * sh.S + i]));
        EXPECT_EQ(twin->cpu[st_at + r * 4 + 3], want);
        EXPECT_EQ(twin->gpu[st_at + r * 4 + 3], want);
      }
      EXPECT_EQ(std::bit_cast<int32_t>(twin->cpu[ss_at + 6]), 6);  // start == i
      // a block edge
      EXPECT_EQ(std::bit_cast<int32_t>(twin->cpu[ss_at + 32]), 32);
      // Perturb window 0's rows before position 32 — every document but the
      // last ones: what rows 32.. produce and receive is unmoved on the GPU.
      std::vector<float> other = arena;
      for (size_t t = 0; t < 32; ++t)
        for (size_t c = 0; c < D; ++c) {
          other[q_at + t * D + c] *= 2.0f;
          other[k_at + t * D + c] += 5.0f;
          other[v_at + t * D + c] -= 3.0f;
        }
      auto moved = RunTwin(program, other, {});
      ASSERT_OK(moved);
      for (size_t at : {o_at, dq_at, dk_at, dv_at})
        EXPECT_EQ(std::memcmp(&twin->gpu[at + 32 * D], &moved->gpu[at + 32 * D],
                              (size_t{sh.S} - 32) * D * sizeof(float)),
                  0);
      EXPECT_NE(std::memcmp(&twin->gpu[o_at], &moved->gpu[o_at],
                            32 * D * sizeof(float)),
                0);
    }
  // Garbage in the start column: the backward kernels clamp it as the CPU
  // kernels do, on every form (the float domain first; NaN is 0).
  for (const Shape sh : {Shape{1, 40, 1, 16}, Shape{1, 40, 1, 96}})
    for (const uint16_t flags : {uint16_t{0}, seeml::update::kFlagRelaxed}) {
      const size_t n = size_t{sh.B} * sh.S * sh.H * sh.d;
      const size_t rows = size_t{sh.B} * sh.H * sh.S;
      const size_t q_at = 0, k_at = n, v_at = 2 * n, do_at = 3 * n;
      const size_t st_at = 4 * n, dq_at = st_at + rows * 4, dk_at = dq_at + n,
                   dv_at = dk_at + n, total = dv_at + n;
      std::vector<float> arena(total, 0.0f);
      std::mt19937_64 rng(6191 + sh.d);
      std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
      for (size_t i = 0; i < 4 * n; ++i) arena[i] = unit(rng);
      const float garbage[] = {-5.0f, std::numeric_limits<float>::quiet_NaN(),
                               1e30f, std::numeric_limits<float>::infinity(),
                               2.75f};
      for (size_t r = 0; r < rows; ++r) {
        arena[st_at + r * 4 + 0] = 0.5f;   // a row max
        arena[st_at + r * 4 + 1] = 0.25f;  // a 1 / denominator
        arena[st_at + r * 4 + 3] = garbage[r % 5];
      }
      auto ref = [](size_t floats) { return MakeArenaRef(floats * 4); };
      std::vector<UpdateInstruction> program;
      for (const auto& [op, result] :
           {std::pair{OpCode::kAttnDQTiled, dq_at},
            std::pair{OpCode::kAttnDKTiled, dk_at},
            std::pair{OpCode::kAttnDVTiled, dv_at}}) {
        UpdateInstruction ins;
        ins.opcode = static_cast<uint16_t>(op);
        ins.flags = flags;
        ins.in[0] = ref(q_at);
        ins.in[1] = ref(k_at);
        ins.in[2] = ref(v_at);
        ins.in[3] = ref(do_at);
        ins.out[0] = ref(st_at);
        ins.out[1] = ref(result);
        ins.out[2] = PackAttnGeometry(sh.B, sh.S, sh.H, sh.d);
        program.push_back(ins);
      }
      auto twin = RunTwin(program, arena, {});
      ASSERT_OK(twin);
      const std::string tag = "garbage starts, d " + std::to_string(sh.d) +
                              (flags ? " relaxed" : " exact");
      ExpectRangeClose((tag + " dq").c_str(), *twin, dq_at, n, 1e-4, 1e-5);
      ExpectRangeClose((tag + " dk").c_str(), *twin, dk_at, n, 1e-4, 1e-5);
      ExpectRangeClose((tag + " dv").c_str(), *twin, dv_at, n, 1e-4, 1e-5);
    }
}

TEST(MetalBackend, TheGlobalClipScalesEveryTensorByOneFactorAlike) {
  // #190: two gradients, one norm over both (sqrt(169 + 25)); both backends
  // land each on the shared factor — at tolerance, the GPU summing the
  // squares in f32 where the CPU sums them in f64 — and a non-finite sum is
  // refused alike, the gradient untouched.
  if (Skip()) return;
  const std::vector<uint8_t> no_rodata(64, 0);
  UpdateInstruction acc_a, acc_b, clip_a, clip_b;
  acc_a.opcode = acc_b.opcode = static_cast<uint16_t>(OpCode::kSqNormAccum);
  acc_a.in[0] = MakeArenaRef(0);                  // a: floats 0..3
  acc_b.in[0] = MakeArenaRef(64);                 // b: floats 16..19
  acc_a.in[1] = acc_b.in[1] = MakeArenaRef(128);  // the sum: float 32
  acc_a.out[0] = acc_b.out[0] = 4;
  clip_a.opcode = clip_b.opcode = static_cast<uint16_t>(OpCode::kClipGlobal);
  clip_a.in[0] = MakeArenaRef(0);
  clip_b.in[0] = MakeArenaRef(64);
  clip_a.in[1] = clip_b.in[1] = MakeArenaRef(128);
  clip_a.in[2] = clip_b.in[2] = F32Bits(1.0f);
  clip_a.out[0] = clip_b.out[0] = 4;
  std::vector<float> arena(64, 0.0f);
  const float a0[] = {3.0f, -4.0f, 12.0f, 0.0f},
              b0[] = {0.0f, 0.0f, 0.0f, 5.0f};
  std::copy(std::begin(a0), std::end(a0), arena.begin());
  std::copy(std::begin(b0), std::end(b0), arena.begin() + 16);
  auto twin = RunTwin({acc_a, acc_b, clip_a, clip_b}, arena, no_rodata);
  ASSERT_OK(twin);
  ExpectRangeClose("the joint squared norm", *twin, 32, 1, 1e-6, 1e-6);
  ExpectRangeClose("a, scaled", *twin, 0, 4, 1e-6, 1e-6);
  ExpectRangeClose("b, scaled", *twin, 16, 4, 1e-6, 1e-6);
  const float s = static_cast<float>(1.0 / std::sqrt(194.0));
  EXPECT_NEAR(twin->cpu[0], 3.0f * s, 1e-7);
  EXPECT_NEAR(twin->cpu[19], 5.0f * s, 1e-7);
  EXPECT_NEAR(twin->gpu[19], 5.0f * s, 1e-6);

  // The refusal: an infinity in a, the same words from both, b untouched.
  arena[1] = INFINITY;
  for (int which = 0; which < 2; ++which) {
    auto backend =
        which == 0
            ? std::expected<std::unique_ptr<ExecutorBackend>, std::string>(
                  CreateCpuBackend())
            : CreateMetalBackend();
    ASSERT_OK(backend);
    const size_t bytes = 16384;
    uint8_t* mem = static_cast<uint8_t*>(std::aligned_alloc(16384, bytes));
    ASSERT_TRUE(mem != nullptr);
    std::memset(mem, 0, bytes);
    std::memcpy(mem, arena.data(), arena.size() * sizeof(float));
    ASSERT_OK((*backend)->Bind(mem, bytes, no_rodata.data(), no_rodata.size(),
                               no_rodata.size()));
    StepParams params;
    std::string error;
    for (const auto& ins : {acc_a, acc_b, clip_a, clip_b})
      if (auto r = (*backend)->Execute(ins, params); !r) {
        error = r.error();
        break;
      }
    if (auto r = (*backend)->Flush(); !r && error.empty()) error = r.error();
    const std::string what =
        std::string("global clip on ") + (*backend)->name();
    if (error.find("gradient norm is not finite") == std::string::npos)
      ADD_FAILURE(what + ": expected the non-finite-norm refusal, got '" +
                  error + "'");
    float b_after[4];
    std::memcpy(b_after, mem + 64, sizeof(b_after));
    for (int i = 0; i < 4; ++i)
      if (std::bit_cast<uint32_t>(b_after[i]) != std::bit_cast<uint32_t>(b0[i]))
        ADD_FAILURE(what + ": b was written by a refused clip");
    backend->reset();
    std::free(mem);
  }
}

// --- 8-bit moments (plan v27, S5 #192) ----------------------------------------

/// Runs one kAdamW8Step on a backend from `init`, once per gradient,
/// writing `grads[s]` into the gradient (float offset `g_at`) before step
/// s + 1 and stopping at the first refusal. The arena bytes after, and the
/// refusal (empty when every step ran).
struct Stepped8 {
  std::vector<uint8_t> bytes;
  std::string error;
};
std::expected<Stepped8, std::string> Steps8(
    bool metal, const std::vector<uint8_t>& init, const UpdateInstruction& ins,
    const std::vector<std::vector<float>>& grads, size_t g_at) {
  auto backend =
      !metal ? std::expected<std::unique_ptr<ExecutorBackend>, std::string>(
                   CreateCpuBackend())
             : CreateMetalBackend();
  if (!backend) return std::unexpected(backend.error());
  const size_t bytes = (init.size() + 16383) & ~size_t{16383};
  uint8_t* arena = static_cast<uint8_t*>(std::aligned_alloc(16384, bytes));
  if (!arena) return std::unexpected("aligned_alloc failed");
  std::memset(arena, 0, bytes);
  std::memcpy(arena, init.data(), init.size());
  const std::vector<uint8_t> no_rodata(64, 0);
  std::string error;
  if (auto r = (*backend)->Bind(arena, bytes, no_rodata.data(),
                                no_rodata.size(), no_rodata.size());
      !r)
    error = r.error();
  for (size_t s = 0; s < grads.size() && error.empty(); ++s) {
    std::memcpy(arena + g_at * sizeof(float), grads[s].data(),
                grads[s].size() * sizeof(float));
    StepParams params;
    params.lr = 0.01f;
    params.weight_decay = 0.01f;
    params.step = s + 1;
    if (auto r = (*backend)->Execute(ins, params); !r) error = r.error();
    if (auto r = (*backend)->Flush(); !r && error.empty()) error = r.error();
  }
  Stepped8 out{std::vector<uint8_t>(arena, arena + init.size()), error};
  backend->reset();  // unbind before the arena goes away
  std::free(arena);
  return out;
}

TEST(MetalBackend, TheEightBitMomentStepMatchesCpuAndIsBitwiseRunToRun) {
  // #192: kAdamW8Step over 700 values — three blocks, the last one short —
  // for six steps that carry the state, plain and with the fused clip: the
  // GPU's parameters at tolerance of the CPU's, its codes within one level
  // and its scales within f32 rounding (one simdgroup a block runs the
  // CPU's expressions and draws the CPU's dither; the two differ where a
  // backend contracts a multiply-add the other rounds twice, and a moment
  // whose last bit crosses a level's value or the dither's threshold then
  // lands one level over), and its own bytes bit for bit run to run.
  if (Skip()) return;
  const size_t n = 700, blocks = 3;
  // Bytes: p [0, 2800), g [4096, 6896), m codes at 8192, v codes at 9216,
  // scales at 10240.
  UpdateInstruction step;
  step.opcode = static_cast<uint16_t>(OpCode::kAdamW8Step);
  step.in[0] = MakeArenaRef(0);
  step.in[1] = MakeArenaRef(4096);
  step.in[2] = MakeArenaRef(8192);
  step.in[3] = MakeArenaRef(9216);
  step.out[0] = n;
  step.out[2] = MakeArenaRef(10240);
  std::vector<uint8_t> init(12288, 0);
  const std::vector<float> p0 = RandnVector(n, 61);
  std::memcpy(init.data(), p0.data(), n * sizeof(float));
  std::vector<std::vector<float>> grads;
  for (uint64_t s = 0; s < 6; ++s)
    grads.push_back(RandnVector(n, 70 + s, 0.3f));
  for (const bool clip : {false, true}) {
    UpdateInstruction ins = step;
    if (clip) ins.out[1] = F32Bits(2.0f);  // ||g|| ~ 0.3 sqrt(700): binds
    const std::string tag = clip ? "clipped" : "plain";
    auto cpu_run = Steps8(false, init, ins, grads, 1024);
    auto gpu_run = Steps8(true, init, ins, grads, 1024);
    auto again = Steps8(true, init, ins, grads, 1024);
    ASSERT_OK(cpu_run);
    ASSERT_OK(gpu_run);
    ASSERT_OK(again);
    EXPECT_EQ(cpu_run->error, "");
    EXPECT_EQ(gpu_run->error, "");
    const std::vector<uint8_t>* cpu = &cpu_run->bytes;
    const std::vector<uint8_t>* gpu = &gpu_run->bytes;
    EXPECT_TRUE(*gpu == again->bytes);  // bitwise, run to run
    std::vector<float> pc(n), pg(n);
    std::memcpy(pc.data(), cpu->data(), n * sizeof(float));
    std::memcpy(pg.data(), gpu->data(), n * sizeof(float));
    ExpectClose((tag + " p").c_str(), pg, pc, 1e-5, 1e-6);
    size_t off_by_one = 0;
    for (size_t at : {size_t{8192}, size_t{9216}})
      for (size_t i = 0; i < n; ++i) {
        const int a =
            at == 8192 ? static_cast<int8_t>((*cpu)[at + i]) : (*cpu)[at + i];
        const int b =
            at == 8192 ? static_cast<int8_t>((*gpu)[at + i]) : (*gpu)[at + i];
        if (std::abs(a - b) > 1)
          ADD_FAILURE(tag + ": code " + std::to_string(i) + " at " +
                      std::to_string(at) + ": cpu " + std::to_string(a) +
                      ", metal " + std::to_string(b));
        off_by_one += a != b;
      }
    std::printf("  [ %-32s ] codes one level apart: %zu of %zu\n",
                ("adamw8 " + tag).c_str(), off_by_one, 2 * n);
    std::vector<float> sc(2 * blocks), sg(2 * blocks);
    std::memcpy(sc.data(), cpu->data() + 10240, sc.size() * sizeof(float));
    std::memcpy(sg.data(), gpu->data() + 10240, sg.size() * sizeof(float));
    ExpectClose((tag + " scales").c_str(), sg, sc, 1e-5, 1e-12);
    // The gradient is read, never written.
    EXPECT_EQ(
        std::memcmp(cpu->data() + 4096, grads.back().data(), n * sizeof(float)),
        0);
  }
  // The refusal: a NaN gradient at step 4 (no clip to see it) refuses with
  // one string on both backends and writes nothing — p, the codes and the
  // scales are what the three steps before it left.
  std::vector<std::vector<float>> poisoned(grads.begin(), grads.begin() + 4);
  poisoned[3][650] = std::numeric_limits<float>::quiet_NaN();
  for (const bool metal : {false, true}) {
    auto good = Steps8(
        metal, init, step,
        std::vector<std::vector<float>>(grads.begin(), grads.begin() + 3),
        1024);
    auto bad = Steps8(metal, init, step, poisoned, 1024);
    ASSERT_OK(good);
    ASSERT_OK(bad);
    EXPECT_EQ(good->error, "");
    EXPECT_STR_CONTAINS(bad->error, "optimizer moments are not finite");
    EXPECT_EQ(std::memcmp(bad->bytes.data(), good->bytes.data(), 4096), 0);
    EXPECT_EQ(
        std::memcmp(bad->bytes.data() + 8192, good->bytes.data() + 8192, 4096),
        0);
  }
}

TEST(MetalBackend, TheEightBitMomentTwinsStayALevelApartOverALongRun) {
  // #192, the unbiased rule's twin bound over a trajectory. Both backends
  // draw the same dither (a hash of the step, the element and the operand),
  // so from one state and one f32 moment they write one code; they part
  // only where the GPU contracts the moment blend's multiply-add and the
  // CPU rounds twice — a last-bit difference in the moment, which moves a
  // code when it crosses a level's value or the dither's 24-bit threshold
  // (about one element-step in a million). A split is a level wide and
  // the next step's blend shrinks it (0.9 for m, 0.999 for v), but on a
  // logarithmic code two neighbours a level apart can draw two levels
  // apart, so the bound over a run is stated and measured, not assumed:
  // 4000 values for 300 steps (1.2 million coded moments of each kind),
  // every code within two levels and no more than one in a thousand
  // differing at all.
  if (Skip()) return;
  const size_t n = 4000, blocks = 16;
  UpdateInstruction step;
  step.opcode = static_cast<uint16_t>(OpCode::kAdamW8Step);
  step.in[0] = MakeArenaRef(0);
  step.in[1] = MakeArenaRef(16384);
  step.in[2] = MakeArenaRef(32768);
  step.in[3] = MakeArenaRef(36864);
  step.out[0] = n;
  step.out[2] = MakeArenaRef(40960);
  std::vector<uint8_t> init(45056, 0);
  const std::vector<float> p0 = RandnVector(n, 81);
  std::memcpy(init.data(), p0.data(), n * sizeof(float));
  // A drifting gradient with a per-element scale over three decades, so
  // the codes spread over their levels.
  std::vector<std::vector<float>> grads;
  for (uint64_t s = 0; s < 300; ++s) {
    std::vector<float> g = RandnVector(n, 900 + s, 0.3f);
    for (size_t i = 0; i < n; ++i)
      g[i] = (g[i] + 0.05f * p0[i]) *
             std::exp2(-10.0f * static_cast<float>(i % 97) / 97.0f);
    grads.push_back(std::move(g));
  }
  auto cpu = Steps8(false, init, step, grads, 4096);
  auto gpu = Steps8(true, init, step, grads, 4096);
  auto again = Steps8(true, init, step, grads, 4096);
  ASSERT_OK(cpu);
  ASSERT_OK(gpu);
  ASSERT_OK(again);
  EXPECT_EQ(cpu->error, "");
  EXPECT_EQ(gpu->error, "");
  EXPECT_TRUE(gpu->bytes == again->bytes);  // bitwise, run to run
  size_t apart[3] = {0, 0, 0};              // one level, two, more
  for (size_t at : {size_t{32768}, size_t{36864}})
    for (size_t i = 0; i < n; ++i) {
      const int a = at == 32768 ? static_cast<int8_t>(cpu->bytes[at + i])
                                : cpu->bytes[at + i];
      const int b = at == 32768 ? static_cast<int8_t>(gpu->bytes[at + i])
                                : gpu->bytes[at + i];
      const int d = std::abs(a - b);
      if (d != 0) ++apart[std::min(d, 3) - 1];
    }
  std::printf(
      "  [ %-32s ] of %zu codes after 300 steps: %zu one level "
      "apart, %zu two, %zu more\n",
      "adamw8 twins", 2 * n, apart[0], apart[1], apart[2]);
  EXPECT_EQ(apart[2], 0u);
  EXPECT_LE(apart[0] + apart[1], 2 * n / 1000);
  std::vector<float> pc(n), pg(n), sc(2 * blocks), sg(2 * blocks);
  std::memcpy(pc.data(), cpu->bytes.data(), n * sizeof(float));
  std::memcpy(pg.data(), gpu->bytes.data(), n * sizeof(float));
  ExpectClose("long run p", pg, pc, 1e-3, 1e-4);
  std::memcpy(sc.data(), cpu->bytes.data() + 40960, sc.size() * sizeof(float));
  std::memcpy(sg.data(), gpu->bytes.data() + 40960, sg.size() * sizeof(float));
  ExpectClose("long run scales", sg, sc, 1e-4, 1e-12);
}

TEST(MetalBackend, TheEightBitMomentStepRefusesTouchingNothing) {
  // #192: the refusal leaves the arena as the step found it, on both
  // backends — a hostile stored scale too (a checkpoint is an input).
  if (Skip()) return;
  const size_t n = 300;
  UpdateInstruction step;
  step.opcode = static_cast<uint16_t>(OpCode::kAdamW8Step);
  step.in[0] = MakeArenaRef(0);
  step.in[1] = MakeArenaRef(2048);
  step.in[2] = MakeArenaRef(4096);
  step.in[3] = MakeArenaRef(4608);
  step.out[0] = n;
  step.out[2] = MakeArenaRef(5120);
  std::vector<uint8_t> init(8192, 0);
  const std::vector<float> p0 = RandnVector(n, 62);
  std::memcpy(init.data(), p0.data(), n * sizeof(float));
  for (size_t i = 0; i < n; ++i) init[4096 + i] = static_cast<uint8_t>(i);
  for (size_t i = 0; i < n; ++i) init[4608 + i] = static_cast<uint8_t>(i + 7);
  const float scales[4] = {0.5f, 0.25f, 1e-3f,
                           std::numeric_limits<float>::quiet_NaN()};
  std::memcpy(init.data() + 5120, scales, sizeof(scales));
  const std::vector<float> g = RandnVector(n, 63);
  for (const bool metal : {false, true}) {
    auto backend =
        !metal ? std::expected<std::unique_ptr<ExecutorBackend>, std::string>(
                     CreateCpuBackend())
               : CreateMetalBackend();
    ASSERT_OK(backend);
    uint8_t* arena = static_cast<uint8_t*>(std::aligned_alloc(16384, 16384));
    ASSERT_TRUE(arena != nullptr);
    std::memset(arena, 0, 16384);
    std::memcpy(arena, init.data(), init.size());
    std::memcpy(arena + 2048, g.data(), n * sizeof(float));
    const std::vector<uint8_t> no_rodata(64, 0);
    ASSERT_OK((*backend)->Bind(arena, 16384, no_rodata.data(), no_rodata.size(),
                               no_rodata.size()));
    StepParams params;
    params.lr = 0.01f;
    params.step = 2;
    std::string error;
    if (auto r = (*backend)->Execute(step, params); !r) error = r.error();
    if (auto r = (*backend)->Flush(); !r && error.empty()) error = r.error();
    EXPECT_STR_CONTAINS(error, "optimizer moments are not finite");
    EXPECT_EQ(std::memcmp(arena, init.data(), 2048), 0);  // p
    // The codes and the scales, the poisoned one included.
    EXPECT_EQ(std::memcmp(arena + 4096, init.data() + 4096, 4096), 0);
    backend->reset();
    std::free(arena);
  }
}

TEST(MetalBackend, EightBitMomentPlansTrainAlikeAndBitwiseRunToRun) {
  // #192: compiled plans with --moments int8 — the MLP with the fused
  // clip, and the decoder accumulating two micro-batches under the global
  // clip — train on both backends to the loss curve at the tolerance every
  // family meets, and the GPU's persistent bytes (codes included) are its
  // own bit for bit run to run.
  if (Skip()) return;
  struct Case {
    const char* name;
    std::expected<CompiledUpdate, std::string> compiled;
    DataMaker data;
  };
  UpdateConfig mlp = BaseConfig(16);
  mlp.optimizer.moments = MomentsKind::kInt8;
  mlp.optimizer.clip_norm = 0.5f;
  UpdateConfig dec = BaseConfig(16);
  dec.optimizer.moments = MomentsKind::kInt8;
  dec.optimizer.clip_norm = 0.5f;
  dec.optimizer.clip_global = true;
  dec.grad_accum_steps = 2;
  Case cases[] = {
      {"mlp_int8_moments_clip",
       UpdateCompiler(mlp).Compile(MakeMlp(16, 32, 4, 31)), ClassData},
      {"decoder_int8_moments_global_accum",
       UpdateCompiler(dec).Compile(MakeTinyDecoder(8, 2, 4, 16, 2, 34)),
       DecoderData},
  };
  for (Case& c : cases) {
    ASSERT_OK(c.compiled);
    PlanHeader header;
    std::memcpy(&header, c.compiled->plan.data(), sizeof(header));
    EXPECT_EQ(header.version, kSeeuInt8MomentsVersion);
    auto cpu = TrainOn(BackendKind::kCpu, c.compiled->plan, c.data, 8);
    auto gpu = TrainOn(BackendKind::kMetal, c.compiled->plan, c.data, 8);
    auto again = TrainOn(BackendKind::kMetal, c.compiled->plan, c.data, 8);
    ASSERT_OK(cpu);
    ASSERT_OK(gpu);
    ASSERT_OK(again);
    ExpectClose((std::string(c.name) + " loss curve").c_str(), gpu->curve,
                cpu->curve, 2e-3, 1e-4);
    EXPECT_NEAR(gpu->eval_loss, cpu->eval_loss,
                1e-4 + 2e-3 * std::fabs(cpu->eval_loss));
    EXPECT_TRUE(gpu->curve == again->curve);
    // Bytes, not floats: the codes read as floats may be NaN patterns.
    ASSERT_EQ(gpu->persistent.size(), again->persistent.size());
    EXPECT_EQ(std::memcmp(gpu->persistent.data(), again->persistent.data(),
                          gpu->persistent.size() * sizeof(float)),
              0);
  }
}

TEST(MetalBackend, TheLowRankFoldChangesNoTrainingBits) {
  if (Skip()) return;
  // Both adapted products of this MLP are tile-sized and unsplit
  // (64x64x64 and 64x32x64 at a batch of 64), so each forward carries two
  // foldable pairs; alpha/r = 2 rides the rank-4 product's imm.
  SmfModel m = MakeMlp(64, 64, 32, 42);
  UpdateConfig c = BaseConfig(64);
  auto compiled = UpdateCompiler(c).Compile(m);
  ASSERT_OK(compiled);
  struct Fold {
    Run run;
    uint64_t fused = 0;
  };
  auto train = [&](bool unfused) -> std::expected<Fold, std::string> {
    if (unfused)
      setenv("SEEML_METAL_UNFUSED_LOWRANK", "1", 1);
    else
      unsetenv("SEEML_METAL_UNFUSED_LOWRANK");
    UpdateEngine engine;
    auto selected = engine.SelectBackend(BackendKind::kMetal);
    unsetenv("SEEML_METAL_UNFUSED_LOWRANK");
    if (!selected) return std::unexpected(selected.error());
    if (auto r =
            engine.LoadFromMemory(compiled->plan.data(), compiled->plan.size());
        !r)
      return std::unexpected(r.error());
    auto data = WideClassData(17);
    if (!data) return std::unexpected(data.error());
    data->EnableShuffle(3);
    TrainOptions options;
    options.log_every = 0;
    options.record_loss_curve = true;
    auto report = engine.Train(*data, 20, options);
    if (!report) return std::unexpected(report.error());
    Fold f;
    f.run.curve = report->loss_curve;
    const size_t floats = engine.header().persistent_size / sizeof(float);
    f.run.persistent.resize(floats);
    std::memcpy(f.run.persistent.data(), engine.arena(),
                floats * sizeof(float));
    auto eval = engine.Evaluate(*data);
    if (!eval) return std::unexpected(eval.error());
    f.run.eval_loss = *eval;
    f.fused = engine.fused_dispatches();
    return f;
  };
  auto fused = train(false);
  auto apart = train(true);
  ASSERT_OK(fused);
  ASSERT_OK(apart);
  std::printf(
      "  [ low-rank fold ] %llu fused dispatches over 20 steps and an "
      "evaluation\n",
      static_cast<unsigned long long>(fused->fused));
  EXPECT_TRUE(fused->fused >= 40u);  // two pairs per training forward
  EXPECT_EQ(apart->fused, 0u);
  ASSERT_EQ(fused->run.curve.size(), 20u);
  EXPECT_EQ(std::memcmp(fused->run.curve.data(), apart->run.curve.data(),
                        fused->run.curve.size() * sizeof(float)),
            0);
  EXPECT_EQ(fused->run.eval_loss, apart->run.eval_loss);
  EXPECT_TRUE(fused->run.persistent == apart->run.persistent);
}

TEST(MetalBackend, AGridThatDoesNotFit32BitsIsNotDispatched) {
  // The dispatcher's thread counts are 32-bit; the proof the backend asks of
  // every instruction must bound the very grid each form dispatches, or a
  // count past 2^32 wraps and the kernel writes nothing with no error. An
  // instruction the proof rejects runs on the CPU backend. Asked of the
  // proof itself: the smallest such instruction needs a gigabyte arena to
  // execute.
  if (Skip()) return;
  auto tiled_fwd = [](uint64_t B, uint64_t S, uint64_t H, uint64_t d,
                      uint16_t flags) {
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(OpCode::kAttnFwdTiled);
    ins.flags = flags;
    ins.out[1] = PackWords(B, S);
    ins.out[2] = PackWords(H, d);
    return ins;
  };
  auto packed = [](OpCode op, int word, uint64_t B, uint64_t S, uint64_t H,
                   uint64_t d, uint16_t flags) {
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(op);
    ins.flags = flags;
    ins.out[word] = PackAttnGeometry(B, S, H, d);
    return ins;
  };
  auto cached = [](OpCode op, int word, uint64_t B, uint64_t S, uint64_t H,
                   uint64_t d) {
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(op);
    ins.out[word] = PackWords(B, S);
    ins.out[word + 1] = PackWords(H, d);
    return ins;
  };
  auto gemm = [](OpCode op, uint64_t m, uint64_t n, uint64_t k) {
    UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(op);
    ins.out[0] = m;
    ins.out[1] = n;
    ins.out[2] = k;
    return ins;
  };
  const uint64_t k25 = uint64_t{1} << 25, k24 = uint64_t{1} << 24;
  const uint64_t k27 = uint64_t{1} << 27;
  // Tiled attention at one row a head: the blocked and matrix-tile forms
  // dispatch a 128-thread group per head, 2^32 threads at 2^25 heads.
  EXPECT_FALSE(MetalDispatchFits32(tiled_fwd(k25, 1, 1, 1, 0)));
  EXPECT_FALSE(MetalDispatchFits32(tiled_fwd(k25, 1, 1, 1, kFlagRelaxed)));
  EXPECT_TRUE(MetalDispatchFits32(tiled_fwd(k25 - 1, 1, 1, 1, 0)));
  EXPECT_TRUE(MetalDispatchFits32(tiled_fwd(k25 - 1, 1, 1, 1, kFlagRelaxed)));
  // A head wider than 64 takes the per-row form: 32 threads a row.
  EXPECT_TRUE(MetalDispatchFits32(tiled_fwd(k25, 1, 1, 65, 0)));
  EXPECT_FALSE(MetalDispatchFits32(tiled_fwd(k27, 1, 1, 65, 0)));
  // The packed-geometry members of the family (16-bit fields).
  const struct {
    OpCode op;
    int word;
  } packed_ops[] = {{OpCode::kAttnFwdTiledSeg, 1},
                    {OpCode::kAttnDQTiled, 2},
                    {OpCode::kAttnDKTiled, 2},
                    {OpCode::kAttnDVTiled, 2}};
  for (const auto& c : packed_ops)
    for (const uint16_t flags : {uint16_t{0}, kFlagRelaxed}) {
      EXPECT_FALSE(
          MetalDispatchFits32(packed(c.op, c.word, 8192, 1, 4096, 1, flags)));
      EXPECT_TRUE(
          MetalDispatchFits32(packed(c.op, c.word, 8192, 1, 4095, 1, flags)));
    }
  // The staged skinny GEMMs: a 256-thread group per 8 rows (N <= 8) or 8
  // columns (M <= 8), 2^32 threads from 2^27 - 7 of them.
  EXPECT_FALSE(MetalDispatchFits32(gemm(OpCode::kGemmTN, k27 - 7, 8, 9)));
  EXPECT_TRUE(MetalDispatchFits32(gemm(OpCode::kGemmTN, k27 - 8, 8, 9)));
  EXPECT_FALSE(MetalDispatchFits32(gemm(OpCode::kGemmNN, 8, k27 - 7, 9)));
  EXPECT_TRUE(MetalDispatchFits32(gemm(OpCode::kGemmNN, 8, k27 - 8, 9)));
  // The cached attention family's GEMMs are batched over the heads. Q K^T
  // and dO V^T (S x S, reduced over d) stage a head's S <= 8 rows: 2^32
  // threads at 2^24 heads.
  for (const auto& [op, word] :
       {std::pair{OpCode::kAttnFwd, 1}, std::pair{OpCode::kAttnDP, 0}}) {
    EXPECT_FALSE(MetalDispatchFits32(cached(op, word, k24, 1, 1, 16)));
    EXPECT_TRUE(MetalDispatchFits32(cached(op, word, k24 - 1, 1, 1, 16)));
  }
  EXPECT_FALSE(MetalDispatchFits32(
      packed(OpCode::kAttnFwdSeg, 1, 4096, 1, 4096, 16, 0)));
  EXPECT_TRUE(MetalDispatchFits32(
      packed(OpCode::kAttnFwdSeg, 1, 4096, 1, 4095, 16, 0)));
  // P^T dO and dS^T Q (S x d, reduced over S) stage the S rows at d <= 8,
  // two groups a head at S = 9: 2^32 threads at 2^23 heads.
  for (const OpCode op : {OpCode::kAttnDV, OpCode::kAttnDK}) {
    EXPECT_FALSE(MetalDispatchFits32(cached(op, 0, k24 / 2, 9, 1, 8)));
    EXPECT_TRUE(MetalDispatchFits32(cached(op, 0, k24 / 2 - 1, 9, 1, 8)));
  }
  // Model shapes stay on the GPU.
  EXPECT_TRUE(MetalDispatchFits32(tiled_fwd(8, 2048, 16, 64, 0)));
  EXPECT_TRUE(MetalDispatchFits32(tiled_fwd(8, 2048, 16, 64, kFlagRelaxed)));
  EXPECT_TRUE(MetalDispatchFits32(cached(OpCode::kAttnFwd, 1, 8, 512, 16, 64)));
  EXPECT_TRUE(MetalDispatchFits32(cached(OpCode::kAttnDQ, 0, 8, 512, 16, 64)));
  EXPECT_TRUE(MetalDispatchFits32(gemm(OpCode::kGemmNT, 16384, 8, 1024)));
  EXPECT_TRUE(MetalDispatchFits32(gemm(OpCode::kGemmNN, 16384, 1024, 49152)));
}

}  // namespace

#else  // !__APPLE__

namespace {
TEST(MetalBackend, UnsupportedPlatformIsSkipped) {
  SKIP("Metal exists only on Apple platforms");
}
}  // namespace

#endif
