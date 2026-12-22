// =============================================================================
// verifier/ unit tests: the load-time bounds proof the executor's blind
// dispatch rests on — per-opcode operand extents, the write-only-to-arena
// rule, quantized-B pinning to rodata, overflow-safe bounds math, and the
// regression that every instruction the compiler emits validates.
// =============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <string>
#include <vector>

#include "compiler/driver/update_compiler.h"
#include "runtime/loader/contract.h"
#include "runtime/verifier/plan_validator.h"
#include "source/plan/update_types.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"

namespace {

using namespace seeml::update_rt;
namespace up = seeml::update;
using seeml::testing::BaseConfig;
using seeml::testing::MakeMlp;

constexpr uint64_t kArena = 1024;
constexpr uint64_t kRodata = 256;

up::UpdateInstruction AddEw(uint64_t x, uint64_t y, uint64_t out,
                            uint64_t count) {
  up::UpdateInstruction ins;
  ins.opcode = static_cast<uint16_t>(up::OpCode::kAddEW);
  ins.in[0] = x;
  ins.in[1] = y;
  ins.in[2] = out;
  ins.out[0] = count;
  return ins;
}

TEST(PlanValidator, AcceptsInBoundsOperands) {
  EXPECT_OK(
      ValidateInstruction(AddEw(up::MakeArenaRef(0), up::MakeArenaRef(256),
                                up::MakeArenaRef(512), 64),
                          kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, Bf16GemmsAreVersionGatedAndRodataPinned) {
  // M=4, N=8, K=16: A 64 floats (arena), B 128 bf16 = 256 bytes (rodata),
  // C 32 floats (arena), bias 8 floats (rodata) under the fused flag.
  up::UpdateInstruction g;
  g.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNBF16);
  g.in[0] = up::MakeArenaRef(0);
  g.in[1] = up::MakeRodataRef(0);
  g.in[2] = up::MakeArenaRef(512);
  g.out[0] = 4;
  g.out[1] = 8;
  g.out[2] = 16;
  EXPECT_OK(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  EXPECT_ERROR(
      ValidateInstruction(g, kArena, kRodata, up::kSeeuBf16Version - 1));
  // bf16 B is two bytes per element: 128 elements fit in 256 rodata bytes
  // and would not as f32 — an f32 extent check would over-reject.
  g.out[1] = 8;
  g.out[2] = 16;  // 128 elements x 2 B = 256 B == kRodata, exactly in bounds
  EXPECT_OK(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  g.out[2] = 17;  // 136 elements x 2 B > kRodata
  EXPECT_ERROR(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  g.out[2] = 16;
  g.in[1] = up::MakeArenaRef(768);  // bf16 B must be rodata
  EXPECT_ERROR(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  g.in[1] = up::MakeRodataRef(1);  // ...and 2-byte aligned
  g.out[2] = 8;                    // 64 elements, plenty of room
  EXPECT_ERROR(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  g.in[1] = up::MakeRodataRef(2);
  EXPECT_OK(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  g.out[2] = 16;
  g.in[1] = up::MakeRodataRef(0);
  // The fused bias epilogue is allowed on the bf16 NN GEMM, like kGemmNN.
  g.flags = up::MakeEpilogueFlags(true, up::EpilogueAct::kRelu);
  g.in[3] = up::MakeArenaRef(768);
  EXPECT_OK(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  // ...and not on the NT variant, whose B must be rodata as well.
  g.opcode = static_cast<uint16_t>(up::OpCode::kGemmNTBF16);
  EXPECT_ERROR(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  g.flags = 0;
  EXPECT_OK(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  g.in[1] = up::MakeArenaRef(768);
  EXPECT_ERROR(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, AccumulateIsVersionGatedAndInPlace) {
  up::UpdateInstruction acc;
  acc.opcode = static_cast<uint16_t>(up::OpCode::kAccumulate);
  acc.in[0] = up::MakeArenaRef(0);    // dst: read + written, one operand
  acc.in[1] = up::MakeArenaRef(256);  // src
  acc.out[0] = 32;
  EXPECT_OK(ValidateInstruction(acc, kArena, kRodata, up::kSeeuVersion));
  EXPECT_ERROR(
      ValidateInstruction(acc, kArena, kRodata, up::kSeeuGradAccumVersion - 1));
  acc.in[1] = up::MakeArenaRef(64);  // src overlaps the written dst
  EXPECT_ERROR(ValidateInstruction(acc, kArena, kRodata, up::kSeeuVersion));
  acc.in[1] = up::MakeRodataRef(0);  // a rodata source is fine
  EXPECT_OK(ValidateInstruction(acc, kArena, kRodata, up::kSeeuVersion));
  acc.in[0] = up::MakeRodataRef(0);  // a rodata destination is not
  EXPECT_ERROR(ValidateInstruction(acc, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, TheAccumulatingGemmsAlphaIsAFiniteFloat) {
  // Review 2026-11-25: C += alpha * A @ B carries alpha in in[3]'s low
  // word, and it was the one float an instruction carries that no rule
  // proved finite — a NaN there made every merged delta NaN.
  const auto f32 = [](float f) { return uint64_t{std::bit_cast<uint32_t>(f)}; };
  up::UpdateInstruction acc{};
  acc.opcode = static_cast<uint16_t>(up::OpCode::kGemmAccNN);
  acc.in[0] = up::MakeArenaRef(0);    // A: 2 x 2
  acc.in[1] = up::MakeArenaRef(64);   // B: 2 x 2
  acc.in[2] = up::MakeArenaRef(128);  // C: 2 x 2
  acc.out[0] = 2;
  acc.out[1] = 2;
  acc.out[2] = 2;
  for (float ok : {2.0f, -0.5f, 0.0f}) {
    acc.in[3] = f32(ok);
    EXPECT_OK(ValidateInstruction(acc, kArena, kRodata, up::kSeeuVersion));
  }
  for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()}) {
    acc.in[3] = f32(bad);
    EXPECT_ERROR_CONTAINS(
        ValidateInstruction(acc, kArena, kRodata, up::kSeeuVersion),
        "alpha must be a finite float");
  }
  acc.in[3] = (uint64_t{1} << 32) | f32(2.0f);  // a high word nobody wrote
  EXPECT_ERROR_CONTAINS(
      ValidateInstruction(acc, kArena, kRodata, up::kSeeuVersion),
      "alpha must be a finite float");
}

TEST(PlanValidator, KlLossScaleIsVersionGated) {
  // N=2, C=3 -> 6 floats per logit/prob tensor, disjoint arena slots; the
  // loss is one float. T = 2 in the low word; the v8 scale in the high word.
  const auto f32 = [](float f) { return uint64_t{std::bit_cast<uint32_t>(f)}; };
  up::UpdateInstruction fwd;
  fwd.opcode = static_cast<uint16_t>(up::OpCode::kKLDistillFwd);
  fwd.in[0] = up::MakeArenaRef(0);
  fwd.in[1] = up::MakeArenaRef(64);
  fwd.in[2] = up::MakeArenaRef(128);
  fwd.in[3] = up::MakeArenaRef(192);
  fwd.out[0] = up::MakeArenaRef(256);
  fwd.out[1] = (uint64_t{2} << 32) | 3;
  fwd.out[2] = f32(2.0f);  // no scale: means 1.0 at any version
  EXPECT_OK(ValidateInstruction(fwd, kArena, kRodata, up::kSeeuVersion));
  EXPECT_OK(
      ValidateInstruction(fwd, kArena, kRodata, up::kSeeuKlScaleVersion - 1));

  fwd.out[2] = (f32(4.0f) << 32) | f32(2.0f);  // T^2 scale, the v8 form
  EXPECT_OK(ValidateInstruction(fwd, kArena, kRodata, up::kSeeuVersion));
  // A pre-v8 plan never wrote the high word: corruption, not a feature.
  EXPECT_ERROR(
      ValidateInstruction(fwd, kArena, kRodata, up::kSeeuKlScaleVersion - 1));
  // A written scale must be a finite positive float — 0 or NaN would train
  // on nothing, silently.
  // (an all-zero high word is "absent" and accepted; a signed zero is not)
  fwd.out[2] = (f32(-0.0f) << 32) | f32(2.0f);
  EXPECT_ERROR(ValidateInstruction(fwd, kArena, kRodata, up::kSeeuVersion));
  fwd.out[2] = (f32(std::bit_cast<float>(0x7FC00000u)) << 32) | f32(2.0f);
  EXPECT_ERROR(ValidateInstruction(fwd, kArena, kRodata, up::kSeeuVersion));

  up::UpdateInstruction bwd;
  bwd.opcode = static_cast<uint16_t>(up::OpCode::kKLDistillBwd);
  bwd.in[0] = up::MakeArenaRef(0);
  bwd.in[1] = up::MakeArenaRef(64);
  bwd.in[2] = up::MakeArenaRef(128);
  bwd.in[3] = up::MakeArenaRef(192);
  bwd.out[0] = (uint64_t{2} << 32) | 3;
  bwd.out[1] = (f32(4.0f) << 32) | f32(2.0f);
  EXPECT_OK(ValidateInstruction(bwd, kArena, kRodata, up::kSeeuVersion));
  EXPECT_ERROR(
      ValidateInstruction(bwd, kArena, kRodata, up::kSeeuKlScaleVersion - 1));
}

TEST(PlanValidator, TransformerOpcodesAreVersionGated) {
  // A valid attention instruction: q/k/v/o at disjoint arena offsets
  // (spaced 64 floats apart), probs cache beyond them. B=1, S=4, H=2,
  // d=4 -> T*D = 32 floats each, probs 32 floats.
  up::UpdateInstruction attn;
  attn.opcode = static_cast<uint16_t>(up::OpCode::kAttnFwd);
  attn.in[0] = up::MakeArenaRef(0);
  attn.in[1] = up::MakeArenaRef(64 * 4);
  attn.in[2] = up::MakeArenaRef(128 * 4);
  attn.in[3] = up::MakeArenaRef(192 * 4);
  attn.out[0] = up::MakeArenaRef(256 * 4);
  attn.out[1] = (uint64_t{1} << 32) | 4;  // B<<32|S
  attn.out[2] = (uint64_t{2} << 32) | 4;  // H<<32|d
  EXPECT_OK(ValidateInstruction(attn, 2048, kRodata, up::kSeeuVersion));
  // The identical instruction inside a pre-v6 plan is corruption: no pre-v6
  // compiler emits transformer opcodes.
  EXPECT_ERROR_CONTAINS(
      ValidateInstruction(attn, 2048, kRodata, up::kSeeuTransformerVersion - 1),
      "pre-v6 plan");
  // Overlapping q and o must fail the written-range discipline.
  attn.in[3] = attn.in[0];
  EXPECT_ERROR(ValidateInstruction(attn, 2048, kRodata, up::kSeeuVersion));
  // Zero heads is malformed geometry.
  attn.in[3] = up::MakeArenaRef(192 * 4);
  attn.out[2] = 4;  // H == 0
  EXPECT_ERROR(ValidateInstruction(attn, 2048, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RmsNormBackwardProvesTheStatsRef) {
  // kRmsNormBwd carries the rstd cache as a REF in out[0]; its extent
  // (rows floats) must be proven like any operand, not trusted.
  up::UpdateInstruction bwd;
  bwd.opcode = static_cast<uint16_t>(up::OpCode::kRmsNormBwd);
  bwd.in[0] = up::MakeArenaRef(0);     // dy [4 x 8]
  bwd.in[1] = up::MakeArenaRef(128);   // x
  bwd.in[2] = up::MakeArenaRef(256);   // gamma [8]
  bwd.in[3] = up::MakeArenaRef(512);   // dx (write)
  bwd.out[0] = up::MakeArenaRef(768);  // rstd [4]
  bwd.out[1] = (uint64_t{4} << 32) | 8;
  EXPECT_OK(ValidateInstruction(bwd, kArena, kRodata, up::kSeeuVersion));
  bwd.out[0] = up::MakeArenaRef(kArena - 4);  // one float short of 4
  EXPECT_ERROR(ValidateInstruction(bwd, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, TheTiledAttentionFamilyIsVersionedAndBounded) {
  // B = 1, S = 4, H = 2, d = 4: activations are 32 floats (128 B), the
  // stats row B*H*S*4 = 32 floats. Slots: q 0, k 128, v 256, o/dO 384,
  // stats 512, result 640 — all inside the 1024-byte arena.
  const uint64_t bs = (uint64_t{1} << 32) | 4, hd = (uint64_t{2} << 32) | 4;
  up::UpdateInstruction fwd;
  fwd.opcode = static_cast<uint16_t>(up::OpCode::kAttnFwdTiled);
  fwd.in[0] = up::MakeArenaRef(0);
  fwd.in[1] = up::MakeArenaRef(128);
  fwd.in[2] = up::MakeArenaRef(256);
  fwd.in[3] = up::MakeArenaRef(384);
  fwd.out[0] = up::MakeArenaRef(512);
  fwd.out[1] = bs;
  fwd.out[2] = hd;
  EXPECT_OK(ValidateInstruction(fwd, kArena, kRodata, up::kSeeuVersion));
  const auto old = ValidateInstruction(fwd, kArena, kRodata,
                                       up::kSeeuTiledAttentionVersion - 1);
  ASSERT_FALSE(old.has_value());
  EXPECT_STR_CONTAINS(old.error(), "tiled attention");
  fwd.out[0] = up::MakeArenaRef(1024 - 64);  // stats row runs off the arena
  EXPECT_ERROR(ValidateInstruction(fwd, kArena, kRodata, up::kSeeuVersion));

  for (const up::OpCode op :
       {up::OpCode::kAttnDQTiled, up::OpCode::kAttnDKTiled,
        up::OpCode::kAttnDVTiled}) {
    up::UpdateInstruction bwd;
    bwd.opcode = static_cast<uint16_t>(op);
    bwd.in[0] = up::MakeArenaRef(0);
    bwd.in[1] = up::MakeArenaRef(128);
    bwd.in[2] = up::MakeArenaRef(256);
    bwd.in[3] = up::MakeArenaRef(384);
    bwd.out[0] = up::MakeArenaRef(512);
    bwd.out[1] = up::MakeArenaRef(640);
    bwd.out[2] = up::PackAttnGeometry(1, 4, 2, 4);
    EXPECT_OK(ValidateInstruction(bwd, kArena, kRodata, up::kSeeuVersion));
    bwd.out[2] = up::PackAttnGeometry(1, 4, 0, 4);  // a zero field
    EXPECT_ERROR(ValidateInstruction(bwd, kArena, kRodata, up::kSeeuVersion));
    bwd.out[2] = up::PackAttnGeometry(1, 4, 2, 4);
    bwd.out[1] = up::MakeArenaRef(512);  // the result aliases the stats row
    EXPECT_ERROR(ValidateInstruction(bwd, kArena, kRodata, up::kSeeuVersion));
  }
}

TEST(PlanValidator, TheRelaxedBitReachesTheTiledAttentionFamilyAtV20) {
  // F3 (#131), plan v20: kFlagRelaxed on the four tiled attention opcodes —
  // a permission a backend may take with its matrix-tile kernels — from
  // v20 on, and not on the cached family, whose kernels have no relaxed
  // form. Same geometry and slots as the test above.
  up::UpdateInstruction fwd;
  fwd.opcode = static_cast<uint16_t>(up::OpCode::kAttnFwdTiled);
  fwd.flags = up::kFlagRelaxed;
  fwd.in[0] = up::MakeArenaRef(0);
  fwd.in[1] = up::MakeArenaRef(128);
  fwd.in[2] = up::MakeArenaRef(256);
  fwd.in[3] = up::MakeArenaRef(384);
  fwd.out[0] = up::MakeArenaRef(512);
  fwd.out[1] = (uint64_t{1} << 32) | 4;
  fwd.out[2] = (uint64_t{2} << 32) | 4;
  EXPECT_OK(ValidateInstruction(fwd, kArena, kRodata, up::kSeeuVersion));
  EXPECT_ERROR(ValidateInstruction(fwd, kArena, kRodata,
                                   up::kSeeuRelaxedAttentionVersion - 1));
  for (const up::OpCode op :
       {up::OpCode::kAttnDQTiled, up::OpCode::kAttnDKTiled,
        up::OpCode::kAttnDVTiled}) {
    up::UpdateInstruction bwd;
    bwd.opcode = static_cast<uint16_t>(op);
    bwd.flags = up::kFlagRelaxed;
    bwd.in[0] = up::MakeArenaRef(0);
    bwd.in[1] = up::MakeArenaRef(128);
    bwd.in[2] = up::MakeArenaRef(256);
    bwd.in[3] = up::MakeArenaRef(384);
    bwd.out[0] = up::MakeArenaRef(512);
    bwd.out[1] = up::MakeArenaRef(640);
    bwd.out[2] = up::PackAttnGeometry(1, 4, 2, 4);
    EXPECT_OK(ValidateInstruction(bwd, kArena, kRodata, up::kSeeuVersion));
    EXPECT_ERROR(ValidateInstruction(bwd, kArena, kRodata,
                                     up::kSeeuRelaxedAttentionVersion - 1));
    // Any other flag bit stays corruption on these opcodes.
    bwd.flags = up::kFlagRelaxed | up::kFlagGemmAddend;
    EXPECT_ERROR(ValidateInstruction(bwd, kArena, kRodata, up::kSeeuVersion));
  }
  // The cached family's forward score kernel takes no flag at any version
  // (the same instruction without the bit is valid: the P cache is 32
  // floats at 512, inside the arena).
  up::UpdateInstruction cached = fwd;
  cached.opcode = static_cast<uint16_t>(up::OpCode::kAttnFwd);
  EXPECT_ERROR(ValidateInstruction(cached, kArena, kRodata, up::kSeeuVersion));
  cached.flags = 0;
  EXPECT_OK(ValidateInstruction(cached, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, AttentionBackwardExtentsAreProven) {
  // kAttnDP writes the [B*H*S, S] probability-shaped dP; the write extent
  // derives from the packed geometry and must stay inside the arena, and
  // it must not alias the reads.
  up::UpdateInstruction dp;
  dp.opcode = static_cast<uint16_t>(up::OpCode::kAttnDP);
  dp.in[0] = up::MakeArenaRef(0);       // dO [4 x 8] = 128 B
  dp.in[1] = up::MakeArenaRef(128);     // v
  dp.in[2] = up::MakeArenaRef(256);     // dP: B*H*S*S = 32 floats = 128 B
  dp.out[0] = (uint64_t{1} << 32) | 4;  // B=1, S=4
  dp.out[1] = (uint64_t{2} << 32) | 4;  // H=2, d=4
  EXPECT_OK(ValidateInstruction(dp, kArena, kRodata, up::kSeeuVersion));
  dp.in[2] = up::MakeArenaRef(kArena - 64);  // write range spills out
  EXPECT_ERROR(ValidateInstruction(dp, kArena, kRodata, up::kSeeuVersion));
  dp.in[2] = up::MakeArenaRef(64);  // write overlaps the dO read
  EXPECT_ERROR(ValidateInstruction(dp, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, SoftmaxRowsBackwardByteCountOverflowIsRejected) {
  // rows = cols = 2^31: their product, 2^62 elements, fits u64, but the
  // byte count 4 * 2^62 is 2^64 — without the MulOk on the element count
  // it wraps to ZERO bytes and every range check passes (CR3 #144 F30:
  // the old operands' product, (2^32 - 1)^2, never overflowed, and the
  // range check alone carried the test).
  up::UpdateInstruction sm;
  sm.opcode = static_cast<uint16_t>(up::OpCode::kSoftmaxRowsBwd);
  sm.in[0] = up::MakeArenaRef(0);
  sm.in[1] = up::MakeArenaRef(256);
  sm.in[2] = up::MakeArenaRef(512);
  sm.out[0] = (uint64_t{0x80000000u} << 32) | 0x80000000u;
  EXPECT_ERROR(ValidateInstruction(sm, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, EmbedProvesBuffersAndDemandsRodataTable) {
  // T=4 tokens (i32), table [V=8, D=4] in RODATA, out [4, 4] in the arena.
  up::UpdateInstruction emb;
  emb.opcode = static_cast<uint16_t>(up::OpCode::kEmbedFwd);
  emb.in[0] = up::MakeArenaRef(0);
  emb.in[1] = up::MakeRodataRef(0);  // 8*4*4 = 128 B <= kRodata
  emb.in[2] = up::MakeArenaRef(64);
  emb.out[0] = 4;
  emb.out[1] = (uint64_t{8} << 32) | 4;
  EXPECT_OK(ValidateInstruction(emb, kArena, kRodata, up::kSeeuVersion));
  // The gather's index bound is the FEEDER contract's job, but the buffers
  // are this validator's: an arena-resident table is rejected (only the
  // compiler's rodata packing produces one), as is a pre-v7 plan carrying
  // the opcode, an out-of-bounds output, and an output aliasing the tokens.
  emb.in[1] = up::MakeArenaRef(256);
  EXPECT_ERROR(ValidateInstruction(emb, kArena, kRodata, up::kSeeuVersion));
  // v21 (F6 #134): the source model's own f32 table, where source refs are
  // admitted — an adapter-only plan — and never below v21 or where they
  // are not.
  emb.in[1] = up::MakeSourceRef(4096);
  EXPECT_OK(ValidateInstruction(emb, kArena, kRodata, up::kSeeuVersion,
                                /*allow_source=*/true));
  EXPECT_ERROR(ValidateInstruction(emb, kArena, kRodata, up::kSeeuVersion));
  EXPECT_ERROR(ValidateInstruction(emb, kArena, kRodata,
                                   up::kSeeuSourceWeightsVersion - 1, true));
  emb.in[1] = up::MakeRodataRef(0);
  EXPECT_ERROR_CONTAINS(
      ValidateInstruction(emb, kArena, kRodata, up::kSeeuTokenVersion - 1),
      "token opcode");
  emb.in[2] = up::MakeArenaRef(kArena - 32);
  EXPECT_ERROR(ValidateInstruction(emb, kArena, kRodata, up::kSeeuVersion));
  emb.in[2] = up::MakeArenaRef(0);  // write over the tokens read
  EXPECT_ERROR(ValidateInstruction(emb, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RopeRequiresEvenHeadWidth) {
  up::UpdateInstruction rope;
  rope.opcode = static_cast<uint16_t>(up::OpCode::kRopeFwd);
  rope.in[0] = up::MakeArenaRef(0);
  rope.in[1] = up::MakeArenaRef(96);
  rope.out[0] = (uint64_t{1} << 32) | 2;  // B=1, S=2
  rope.out[1] = (uint64_t{2} << 32) | 3;  // H=2, d=3: odd head width
  rope.out[2] = std::bit_cast<uint32_t>(10000.0f);
  EXPECT_ERROR(ValidateInstruction(rope, kArena, kRodata, up::kSeeuVersion));
  rope.out[1] = (uint64_t{2} << 32) | 4;  // d=4 with disjoint in/out
  rope.in[1] = up::MakeArenaRef(512);
  EXPECT_OK(ValidateInstruction(rope, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RopeBaseMustBeAUsableFloat) {
  // out[2] carries the rotary base as f32 bits (SMF v5 attr1 → lowering).
  // A zero, NaN, infinite, or <= 1 base makes every angle degenerate; a
  // stray high word means the word was not written by this lowering.
  up::UpdateInstruction rope;
  rope.opcode = static_cast<uint16_t>(up::OpCode::kRopeBwd);
  rope.in[0] = up::MakeArenaRef(0);
  rope.in[1] = up::MakeArenaRef(512);
  rope.out[0] = (uint64_t{1} << 32) | 2;  // B=1, S=2
  rope.out[1] = (uint64_t{2} << 32) | 4;  // H=2, d=4
  for (const float ok_base : {10000.0f, 500000.0f, 1000000.0f, 1.5f}) {
    rope.out[2] = std::bit_cast<uint32_t>(ok_base);
    EXPECT_OK(ValidateInstruction(rope, kArena, kRodata, up::kSeeuVersion));
  }
  for (const uint64_t bad :
       {uint64_t{0}, uint64_t{0x7FC00000u}, uint64_t{0x7F800000u},
        uint64_t{std::bit_cast<uint32_t>(1.0f)},
        uint64_t{std::bit_cast<uint32_t>(-10000.0f)},
        (uint64_t{1} << 32) | std::bit_cast<uint32_t>(10000.0f)}) {
    rope.out[2] = bad;
    EXPECT_ERROR(ValidateInstruction(rope, kArena, kRodata, up::kSeeuVersion));
  }
}

TEST(PlanValidator, RejectsReadsPastTheArena) {
  const auto r = ValidateInstruction(
      AddEw(up::MakeArenaRef(900), up::MakeArenaRef(0), up::MakeArenaRef(256),
            64),  // 900 + 256 B > 1024
      kArena, kRodata, up::kSeeuVersion);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "instruction operand out of bounds");
  EXPECT_TRUE(WellFormedDiagnostic(r.error()));
}

TEST(PlanValidator, RejectsWritesIntoRodata) {
  // The frozen weights must be physically unwritable from the stream.
  EXPECT_ERROR(
      ValidateInstruction(AddEw(up::MakeArenaRef(0), up::MakeArenaRef(256),
                                up::MakeRodataRef(0), 16),
                          kArena, kRodata, up::kSeeuVersion));
  up::UpdateInstruction fill;
  fill.opcode = static_cast<uint16_t>(up::OpCode::kFill);
  fill.in[0] = up::MakeRodataRef(0);
  fill.out[0] = 16;
  EXPECT_ERROR(ValidateInstruction(fill, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RejectsNullRefsAndUnknownOpcodes) {
  up::UpdateInstruction null_ref =
      AddEw(up::kNullRef, up::MakeArenaRef(0), up::MakeArenaRef(256), 16);
  EXPECT_ERROR(
      ValidateInstruction(null_ref, kArena, kRodata, up::kSeeuVersion));

  up::UpdateInstruction bogus;
  bogus.opcode = 0xFFFF;
  const auto r = ValidateInstruction(bogus, kArena, kRodata, up::kSeeuVersion);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "unknown opcode");
}

TEST(PlanValidator, QuantizedWeightsMustLiveInRodata) {
  up::UpdateInstruction q8;
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNQ8);
  q8.in[0] = up::MakeArenaRef(0);
  q8.in[1] = up::MakeArenaRef(64);  // int8 B in the mutable arena: forbidden
  q8.in[2] = up::MakeArenaRef(512);
  q8.in[3] = std::bit_cast<uint32_t>(1.0f);  // the dequant scale (CR1 #142)
  q8.out[0] = 2;
  q8.out[1] = 2;
  q8.out[2] = 2;
  EXPECT_ERROR(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  q8.in[1] = up::MakeRodataRef(0);
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RejectsWriteRangesAliasingOtherOperands) {
  // The kernels are compiled with SEEML_RESTRICT: a written range that
  // overlaps another operand is undefined behavior, so a plan carrying one
  // must be a load error, never a dispatch.
  const auto r = ValidateInstruction(
      // out 128..384 overlaps in0 0..256
      AddEw(up::MakeArenaRef(0), up::MakeArenaRef(512), up::MakeArenaRef(128),
            64),
      kArena, kRodata, up::kSeeuVersion);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "alias");
  EXPECT_TRUE(WellFormedDiagnostic(r.error()));
}

TEST(PlanValidator, AllowsReadOnlyOperandsToAlias) {
  // in0 == in1 (x + x): reads may share a range; only writes make an alias.
  EXPECT_OK(ValidateInstruction(AddEw(up::MakeArenaRef(0), up::MakeArenaRef(0),
                                      up::MakeArenaRef(512), 64),
                                kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, InPlaceOptimizerStepsAliasOnlyThroughOneRef) {
  // SGD updates the param through a single read-write ref — legal. The same
  // range surfacing again as the gradient operand is an alias — rejected.
  up::UpdateInstruction sgd;
  sgd.opcode = static_cast<uint16_t>(up::OpCode::kSgdStep);
  sgd.in[0] = up::MakeArenaRef(0);
  sgd.in[1] = up::MakeArenaRef(256);
  sgd.out[0] = 64;
  EXPECT_OK(ValidateInstruction(sgd, kArena, kRodata, up::kSeeuVersion));
  sgd.in[1] = up::MakeArenaRef(128);  // grad overlaps the updated param
  EXPECT_ERROR(ValidateInstruction(sgd, kArena, kRodata, up::kSeeuVersion));

  up::UpdateInstruction adamw;
  adamw.opcode = static_cast<uint16_t>(up::OpCode::kAdamWStep);
  adamw.in[0] = up::MakeArenaRef(0);    // param (in place)
  adamw.in[1] = up::MakeArenaRef(256);  // grad
  adamw.in[2] = up::MakeArenaRef(512);  // m (in place)
  adamw.in[3] = up::MakeArenaRef(768);  // v (in place)
  adamw.out[0] = 64;
  EXPECT_OK(ValidateInstruction(adamw, kArena, kRodata, up::kSeeuVersion));
  adamw.in[3] = up::MakeArenaRef(512);  // v aliases m: two written ranges
  EXPECT_ERROR(ValidateInstruction(adamw, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, BoundsMathIsOverflowSafe) {
  uint64_t out = 0;
  EXPECT_TRUE(MulOk(1u << 20, 1u << 20, &out));
  EXPECT_FALSE(MulOk(UINT64_MAX, 2, &out));
  EXPECT_TRUE(RangeOk(0, 1024, 1024));
  EXPECT_FALSE(RangeOk(1, 1024, 1024));
  // off + bytes wraps u64 — must reject, not wrap.
  EXPECT_FALSE(RangeOk(UINT64_MAX - 8, 64, 1024));

  // A count whose byte size wraps SMALL and nonzero: 4 * (2^62 + 64) is
  // 2^64 + 256, so without the MulOk on the element count the three
  // operands read as 256 bytes each at disjoint offsets inside the arena
  // and nothing else refuses them (CR3 #144 F31: UINT64_MAX / 2 wrapped
  // to 2^64 - 4, which the range check rejected on its own).
  EXPECT_ERROR(ValidateInstruction(
      AddEw(up::MakeArenaRef(0), up::MakeArenaRef(256), up::MakeArenaRef(512),
            (uint64_t{1} << 62) + 64),
      kArena, kRodata, up::kSeeuVersion));
}

up::UpdateInstruction GemmNN(uint64_t a, uint64_t b, uint64_t c, uint64_t m,
                             uint64_t n, uint64_t k) {
  up::UpdateInstruction ins;
  ins.opcode = static_cast<uint16_t>(up::OpCode::kGemmNN);
  ins.in[0] = a;
  ins.in[1] = b;
  ins.in[2] = c;
  ins.out[0] = m;
  ins.out[1] = n;
  ins.out[2] = k;
  return ins;
}

TEST(PlanValidator, ASourceRefIsReadOnlyAndBelongsToTheEvalProgram) {
  // v17 (E12, #95): bit 62 addresses the source model file. The eval
  // program may read f32 weights through it; no other program may, no
  // plan below v17 may, and nothing may write through it.
  up::UpdateInstruction gemm =
      GemmNN(up::MakeArenaRef(0), up::MakeSourceRef(4096),
             up::MakeArenaRef(512), 4, 4, 4);
  EXPECT_OK(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion,
                                /*allow_source=*/true));
  auto ex = DescribeInstruction(gemm, kArena, kRodata, up::kSeeuVersion,
                                /*allow_source=*/true);
  ASSERT_TRUE(ex.has_value());
  bool saw = false;
  for (size_t i = 0; i < ex->count; ++i)
    if (ex->ranges[i].source) {
      saw = true;
      EXPECT_EQ(ex->ranges[i].off, 4096u);
      EXPECT_EQ(ex->ranges[i].bytes, 4u * 4u * sizeof(float));
      EXPECT_FALSE(ex->ranges[i].write);
    }
  EXPECT_TRUE(saw);
  EXPECT_ERROR(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));
  EXPECT_ERROR(ValidateInstruction(gemm, kArena, kRodata,
                                   up::kSeeuShippedEvalVersion - 1, true));
  up::UpdateInstruction into = GemmNN(up::MakeArenaRef(0), up::MakeArenaRef(64),
                                      up::MakeSourceRef(0), 4, 4, 4);
  EXPECT_ERROR(
      ValidateInstruction(into, kArena, kRodata, up::kSeeuVersion, true));
  // A source extent never aliases an arena write at the same offset.
  up::UpdateInstruction same =
      GemmNN(up::MakeArenaRef(0), up::MakeSourceRef(512), up::MakeArenaRef(512),
             4, 4, 4);
  EXPECT_OK(ValidateInstruction(same, kArena, kRodata, up::kSeeuVersion, true));
}

TEST(PlanValidator, PerColumnInt8ScalesAreARodataVectorFromV17) {
  // kFlagQ8ColScale: in[3] is a rodata ref to N floats (NN) or K floats
  // (NT), only on the q8 GEMMs, only from v17.
  const size_t M = 4, N = 8, K = 16;
  up::UpdateInstruction q8;
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNQ8);
  q8.flags = up::kFlagQ8ColScale;
  q8.in[0] = up::MakeArenaRef(0);
  q8.in[1] = up::MakeRodataRef(0);  // K*N int8 = 128 B
  q8.in[2] = up::MakeArenaRef(512);
  q8.in[3] = up::MakeRodataRef(128);  // N floats = 32 B
  q8.out[0] = M;
  q8.out[1] = N;
  q8.out[2] = K;
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  EXPECT_ERROR(ValidateInstruction(q8, kArena, kRodata,
                                   up::kSeeuShippedEvalVersion - 1));
  q8.in[3] = up::MakeArenaRef(256);  // the scales must be rodata
  EXPECT_ERROR(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  q8.in[3] = up::MakeRodataRef(kRodata - 16);  // runs off the section
  EXPECT_ERROR(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNTQ8);
  q8.in[3] = up::MakeRodataRef(128);  // K floats = 64 B for NT
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNN);
  EXPECT_ERROR(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, TheRelaxedBitIsAFrozenGemmPermissionFromV18) {
  // kFlagRelaxed (v18): the six frozen-weight GEMMs, train and step
  // programs only — never the eval program (allow_source), never TN, never
  // below v18. Rodata is 256 B here: K*N f32 = 128 B.
  const size_t M = 4, N = 4, K = 8;
  up::UpdateInstruction g;
  g.opcode = static_cast<uint16_t>(up::OpCode::kGemmNN);
  g.flags = up::kFlagRelaxed;
  g.in[0] = up::MakeArenaRef(0);    // M*K f32 = 128 B
  g.in[1] = up::MakeRodataRef(0);   // K*N f32 = 128 B
  g.in[2] = up::MakeArenaRef(512);  // M*N f32 = 64 B
  g.out[0] = M;
  g.out[1] = N;
  g.out[2] = K;
  EXPECT_OK(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  EXPECT_ERROR(
      ValidateInstruction(g, kArena, kRodata, up::kSeeuRelaxedVersion - 1));
  // At the instruction level the bit is an opcode permission — which
  // program may carry it is the executor contract's rule (contract.cc).
  EXPECT_OK(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion,
                                /*allow_source=*/true));
  // It composes with the epilogue on NN and with the addend on NT.
  g.flags =
      up::kFlagRelaxed | up::MakeEpilogueFlags(false, up::EpilogueAct::kGelu);
  EXPECT_OK(ValidateInstruction(g, kArena, kRodata, up::kSeeuVersion));
  up::UpdateInstruction nt = g;
  nt.opcode = static_cast<uint16_t>(up::OpCode::kGemmNT);
  nt.flags = up::kFlagRelaxed | up::kFlagGemmAddend;
  nt.in[3] = up::MakeArenaRef(768);  // M*N f32 = 64 B
  EXPECT_OK(ValidateInstruction(nt, kArena, kRodata, up::kSeeuVersion));
  // The int8 and bf16 forms take it; TN and everything else do not.
  up::UpdateInstruction q8 = g;
  q8.flags = up::kFlagRelaxed | up::kFlagQ8ColScale;
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNQ8);
  q8.in[3] = up::MakeRodataRef(128);  // N floats = 16 B
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  up::UpdateInstruction bf = g;
  bf.flags = up::kFlagRelaxed;
  // N*K bf16 = 64 B
  bf.opcode = static_cast<uint16_t>(up::OpCode::kGemmNTBF16);
  EXPECT_OK(ValidateInstruction(bf, kArena, kRodata, up::kSeeuVersion));
  up::UpdateInstruction tn = g;
  tn.flags = up::kFlagRelaxed;
  tn.opcode = static_cast<uint16_t>(up::OpCode::kGemmTN);
  tn.in[1] = up::MakeArenaRef(256);  // K*N f32 = 128 B
  EXPECT_ERROR(ValidateInstruction(tn, kArena, kRodata, up::kSeeuVersion));
  up::UpdateInstruction add;
  add.opcode = static_cast<uint16_t>(up::OpCode::kAddEW);
  add.flags = up::kFlagRelaxed;
  add.in[0] = up::MakeArenaRef(0);
  add.in[1] = up::MakeArenaRef(64);
  add.in[2] = up::MakeArenaRef(128);
  add.out[0] = 16;
  EXPECT_ERROR(ValidateInstruction(add, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, TheImmWordIsANormEpsilonAndNothingElse) {
  // v16 (P7, #96): the former pad word carries a normalization forward's
  // epsilon; anywhere else, or below v16, a nonzero imm is corruption.
  // RMSNorm over 4 rows x 4 cols: x at 0, gamma at 64, y at 128, rstd 192.
  up::UpdateInstruction rms;
  rms.opcode = static_cast<uint16_t>(up::OpCode::kRmsNormFwd);
  rms.in[0] = up::MakeArenaRef(0);
  rms.in[1] = up::MakeArenaRef(64);
  rms.in[2] = up::MakeArenaRef(128);
  rms.in[3] = up::MakeArenaRef(192);
  rms.out[0] = (uint64_t{4} << 32) | 4;
  EXPECT_OK(ValidateInstruction(rms, kArena, kRodata, up::kSeeuVersion));
  rms.imm = std::bit_cast<uint32_t>(1e-6f);
  EXPECT_OK(ValidateInstruction(rms, kArena, kRodata, up::kSeeuVersion));
  const auto old =
      ValidateInstruction(rms, kArena, kRodata, up::kSeeuNormEpsVersion - 1);
  ASSERT_FALSE(old.has_value());
  EXPECT_STR_CONTAINS(old.error(), "imm");
  for (const float bad : {-1e-6f, INFINITY, NAN}) {
    rms.imm = std::bit_cast<uint32_t>(bad);
    EXPECT_ERROR(ValidateInstruction(rms, kArena, kRodata, up::kSeeuVersion));
  }
  up::UpdateInstruction add = AddEw(up::MakeArenaRef(0), up::MakeArenaRef(256),
                                    up::MakeArenaRef(512), 16);
  add.imm = std::bit_cast<uint32_t>(1e-6f);
  const auto r = ValidateInstruction(add, kArena, kRodata, up::kSeeuVersion);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "imm");
}

TEST(PlanValidator, TheGemmImmWordIsAFiniteNonzeroAlphaFromV19) {
  // v19 (F7 #138): the three f32 GEMMs carry a scalar alpha's f32 bits in
  // imm (0 = 1.0); below v19, beside kFlagRelaxed, zero / non-finite, or on
  // a narrow-weight GEMM it is corruption.
  for (const up::OpCode op :
       {up::OpCode::kGemmNN, up::OpCode::kGemmNT, up::OpCode::kGemmTN}) {
    up::UpdateInstruction gemm;
    gemm.opcode = static_cast<uint16_t>(op);
    gemm.in[0] = up::MakeArenaRef(0);
    gemm.in[1] = up::MakeArenaRef(256);
    gemm.in[2] = up::MakeArenaRef(512);
    gemm.out[0] = 4;
    gemm.out[1] = 4;
    gemm.out[2] = 4;
    EXPECT_OK(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));
    gemm.imm = std::bit_cast<uint32_t>(2.0f);
    EXPECT_OK(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));
    EXPECT_EQ(up::GemmAlphaOf(gemm.imm), 2.0f);
    const auto old = ValidateInstruction(gemm, kArena, kRodata,
                                         up::kSeeuGemmAlphaVersion - 1);
    ASSERT_FALSE(old.has_value());
    EXPECT_STR_CONTAINS(old.error(), "imm");
    for (const float bad : {INFINITY, NAN}) {
      gemm.imm = std::bit_cast<uint32_t>(bad);
      EXPECT_ERROR(
          ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));
    }
    gemm.imm = std::bit_cast<uint32_t>(-0.0f);  // nonzero bits, zero value
    EXPECT_ERROR(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));
  }
  EXPECT_EQ(up::GemmAlphaOf(0), 1.0f);
  // Alpha beside the relaxed bit: the relaxed family is the frozen-weight
  // products and no relaxed kernel takes an alpha.
  up::UpdateInstruction relaxed =
      GemmNN(up::MakeArenaRef(0), up::MakeRodataRef(0), up::MakeArenaRef(512),
             4, 4, 4);
  relaxed.flags = up::kFlagRelaxed;
  EXPECT_OK(ValidateInstruction(relaxed, kArena, kRodata, up::kSeeuVersion));
  relaxed.imm = std::bit_cast<uint32_t>(2.0f);
  const auto r =
      ValidateInstruction(relaxed, kArena, kRodata, up::kSeeuVersion);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "relaxed");
  // A narrow-weight GEMM defines no imm word.
  up::UpdateInstruction q8 = GemmNN(up::MakeArenaRef(0), up::MakeRodataRef(0),
                                    up::MakeArenaRef(512), 4, 4, 4);
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNQ8);
  q8.in[3] = std::bit_cast<uint32_t>(0.5f);
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  q8.imm = std::bit_cast<uint32_t>(2.0f);
  EXPECT_ERROR(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RejectsFlagsOnPreFlagsPlans) {
  // A pre-v5 plan predates the flags vocabulary: any nonzero word there is
  // corruption, not a feature.
  up::UpdateInstruction gemm = GemmNN(up::MakeArenaRef(0), up::MakeArenaRef(64),
                                      up::MakeArenaRef(512), 4, 4, 4);
  gemm.flags = up::kFlagEpilogueBias;
  gemm.in[3] = up::MakeArenaRef(256);
  const auto r =
      ValidateInstruction(gemm, kArena, kRodata, up::kSeeuFlagsVersion - 1);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "flags");
  EXPECT_TRUE(WellFormedDiagnostic(r.error()));
}

TEST(PlanValidator, RejectsUnknownFlagBits) {
  up::UpdateInstruction gemm = GemmNN(up::MakeArenaRef(0), up::MakeArenaRef(64),
                                      up::MakeArenaRef(512), 4, 4, 4);
  gemm.flags = static_cast<uint16_t>(1u << 15);  // future flag, unknown today
  const auto r = ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "flags");
}

TEST(PlanValidator, RejectsEpilogueFlagsOnNonGemmOpcodes) {
  // The epilogue vocabulary is defined for the forward GEMMs only; a
  // bias/act bit on any other opcode would be silently ignored by
  // Execute() — exactly what the validator must never allow.
  up::UpdateInstruction add = AddEw(up::MakeArenaRef(0), up::MakeArenaRef(256),
                                    up::MakeArenaRef(512), 16);
  add.flags = up::MakeEpilogueFlags(false, up::EpilogueAct::kRelu);
  EXPECT_ERROR(ValidateInstruction(add, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, FusedBiasJoinsBoundsAndOverlapDiscipline) {
  up::UpdateInstruction gemm = GemmNN(up::MakeArenaRef(0), up::MakeArenaRef(64),
                                      up::MakeArenaRef(512), 4, 4, 4);
  gemm.flags = up::MakeEpilogueFlags(true, up::EpilogueAct::kGelu);
  gemm.in[3] = up::MakeArenaRef(256);
  EXPECT_OK(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));

  // Bias read out of bounds: 1020 + 4*4 B > 1024.
  gemm.in[3] = up::MakeArenaRef(1020);
  EXPECT_ERROR(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));

  // Bias overlapping the written C range is an alias, not a layout.
  gemm.in[3] = up::MakeArenaRef(512);
  const auto r = ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "alias");
}

TEST(PlanValidator, TheGemmAddendIsAVersionedReadOfTheWholeResultShape) {
  // kFlagGemmAddend (v14): C = D + A@B on the three f32 GEMMs, D's ref in
  // in[3]. M = N = K = 4: A at 0, B at 64, C at 512, D at 256 (64 B each).
  for (const up::OpCode op :
       {up::OpCode::kGemmNN, up::OpCode::kGemmNT, up::OpCode::kGemmTN}) {
    up::UpdateInstruction gemm =
        GemmNN(up::MakeArenaRef(0), up::MakeArenaRef(64), up::MakeArenaRef(512),
               4, 4, 4);
    gemm.opcode = static_cast<uint16_t>(op);
    gemm.flags = up::kFlagGemmAddend;
    gemm.in[3] = up::MakeArenaRef(256);
    EXPECT_OK(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));

    // A v13 runtime's vocabulary does not hold the bit: corruption there.
    const auto old = ValidateInstruction(gemm, kArena, kRodata,
                                         up::kSeeuGemmAddendVersion - 1);
    ASSERT_FALSE(old.has_value());
    EXPECT_STR_CONTAINS(old.error(), "flags");

    // The addend is M*N floats: 964 + 64 B > 1024.
    gemm.in[3] = up::MakeArenaRef(964);
    EXPECT_ERROR(ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion));

    // The kernels hold C restrict: D may not alias it (GemmAccNN is the
    // in-place form, and rounds differently).
    gemm.in[3] = up::MakeArenaRef(512);
    const auto alias =
        ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion);
    ASSERT_FALSE(alias.has_value());
    EXPECT_STR_CONTAINS(alias.error(), "alias");
  }
}

TEST(PlanValidator, TheGemmAddendSharesItsSlotWithNothing) {
  // in[3] holds one ref: an addend excludes the bias / activation epilogue
  // outright, and the narrow-weight GEMMs (in[3] = a dequant scale, or no
  // addend kernel) and every non-GEMM opcode refuse the bit.
  up::UpdateInstruction gemm = GemmNN(up::MakeArenaRef(0), up::MakeArenaRef(64),
                                      up::MakeArenaRef(512), 4, 4, 4);
  gemm.in[3] = up::MakeArenaRef(256);
  for (const uint16_t epilogue :
       {up::MakeEpilogueFlags(true, up::EpilogueAct::kNone),
        up::MakeEpilogueFlags(false, up::EpilogueAct::kRelu)}) {
    gemm.flags = static_cast<uint16_t>(up::kFlagGemmAddend | epilogue);
    const auto r = ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion);
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), "addend");
  }
  // The accumulate and the narrow-weight forms admit no addend: the flags
  // guard refuses the bit by name. B in rodata, as the narrow forms require
  // anyway, so no other rule can take the credit (CR3 #144 F32).
  gemm.flags = up::kFlagGemmAddend;
  gemm.in[1] = up::MakeRodataRef(0);
  for (const up::OpCode op :
       {up::OpCode::kGemmAccNN, up::OpCode::kGemmNNQ8, up::OpCode::kGemmNTQ8,
        up::OpCode::kGemmNNBF16, up::OpCode::kGemmNTBF16}) {
    gemm.opcode = static_cast<uint16_t>(op);
    const auto r = ValidateInstruction(gemm, kArena, kRodata, up::kSeeuVersion);
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), "misplaced instruction flags");
  }
  up::UpdateInstruction add = AddEw(up::MakeArenaRef(0), up::MakeArenaRef(256),
                                    up::MakeArenaRef(512), 16);
  add.flags = up::kFlagGemmAddend;
  EXPECT_ERROR(ValidateInstruction(add, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RejectsFusedBiasOnQuantizedGemm) {
  // The q8 GEMM's in[3] carries the dequant scale — a bias flag there
  // would make Execute() read the scale bits as an arena ref.
  up::UpdateInstruction q8;
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNQ8);
  q8.in[0] = up::MakeArenaRef(0);
  q8.in[1] = up::MakeRodataRef(0);
  q8.in[2] = up::MakeArenaRef(512);
  q8.in[3] = std::bit_cast<uint32_t>(1.0f);  // the dequant scale (CR1 #142)
  q8.out[0] = 2;
  q8.out[1] = 2;
  q8.out[2] = 2;
  q8.flags = up::MakeEpilogueFlags(false, up::EpilogueAct::kSilu);
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  q8.flags = up::MakeEpilogueFlags(true, up::EpilogueAct::kSilu);
  EXPECT_ERROR(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RejectsZeroExtentOperands) {
  // Every kernel dereferences element 0 unconditionally, so a zero-extent
  // operand is an unchecked pointer, not an empty loop. The canonical
  // exploit was a zero-class softmax: all extents collapse to 0, every
  // range check passes, and the backward kernel then writes through a raw
  // dataset label. Both the packed-width and the plain-count forms must
  // reject.
  up::UpdateInstruction sm;
  sm.opcode = static_cast<uint16_t>(up::OpCode::kSoftmaxXEntFwd);
  sm.in[0] = up::MakeArenaRef(0);
  sm.in[1] = up::MakeArenaRef(256);
  sm.in[2] = up::MakeArenaRef(512);
  sm.in[3] = up::MakeArenaRef(640);
  sm.out[0] = 4;  // N
  sm.out[1] = 0;  // C == 0: the exploit
  EXPECT_ERROR(ValidateInstruction(sm, kArena, kRodata, up::kSeeuVersion));
  sm.out[1] = 4;
  EXPECT_OK(ValidateInstruction(sm, kArena, kRodata, up::kSeeuVersion));

  EXPECT_ERROR(
      ValidateInstruction(AddEw(up::MakeArenaRef(0), up::MakeArenaRef(256),
                                up::MakeArenaRef(512), 0),
                          kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RejectsMisalignedRefs) {
  // Kernels cast arena + offset straight to float*/int32_t*: an unaligned
  // offset is UB on strict-alignment targets, so it must be a load error.
  EXPECT_ERROR(
      ValidateInstruction(AddEw(up::MakeArenaRef(2), up::MakeArenaRef(256),
                                up::MakeArenaRef(512), 16),
                          kArena, kRodata, up::kSeeuVersion));
  // Quantized B is 1-byte-per-element rodata: any offset is fine there.
  up::UpdateInstruction q8;
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNQ8);
  q8.in[0] = up::MakeArenaRef(0);
  q8.in[1] = up::MakeRodataRef(3);
  q8.in[2] = up::MakeArenaRef(512);
  q8.in[3] = std::bit_cast<uint32_t>(1.0f);  // the dequant scale (CR1 #142)
  q8.out[0] = 2;
  q8.out[1] = 2;
  q8.out[2] = 2;
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, RejectsAliasingWriteAndReadOperands) {
  // The kernels carry no-alias (restrict) qualifiers on the arena binder's
  // no-overlap guarantee; a foreign plan must prove disjointness or blind
  // dispatch is UB. Read-read overlap stays legal.
  EXPECT_ERROR(ValidateInstruction(
      AddEw(up::MakeArenaRef(0), up::MakeArenaRef(256), up::MakeArenaRef(32),
            16),  // write [32,96) overlaps read [0,64)
      kArena, kRodata, up::kSeeuVersion));
  EXPECT_OK(ValidateInstruction(
      AddEw(up::MakeArenaRef(0), up::MakeArenaRef(0), up::MakeArenaRef(512),
            16),  // x and y share storage: reads may alias
      kArena, kRodata, up::kSeeuVersion));
}

TEST(PlanValidator, EveryCompiledInstructionValidates) {
  // Regression: the compiler must never emit an instruction the validator
  // rejects — the exact contract the engine's load re-proves on device.
  up::SmfModel model = MakeMlp(6, 10, 3, 1);
  ASSERT_OK_AND_ASSIGN(up::CompiledUpdate compiled,
                       up::UpdateCompiler(BaseConfig(4)).Compile(model));
  up::PlanHeader h;
  std::memcpy(&h, compiled.plan.data(), sizeof(h));

  auto check = [&](uint64_t offset, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
      up::UpdateInstruction ins;
      std::memcpy(&ins, compiled.plan.data() + offset + i * sizeof(ins),
                  sizeof(ins));
      EXPECT_OK(
          ValidateInstruction(ins, h.arena_size, h.rodata_size, h.version));
    }
  };
  check(h.train_instr_offset, h.train_instr_count);
  check(h.eval_instr_offset, h.eval_instr_count);
  check(h.merge_instr_offset, h.merge_instr_count);
}

// --- kFusedMap (plan v13, E4): the micro-program is proven like any operand ---

up::UpdateInstruction FusedMap(uint64_t stages, uint64_t imms = 0) {
  up::UpdateInstruction ins;
  ins.opcode = static_cast<uint16_t>(up::OpCode::kFusedMap);
  ins.in[0] = up::MakeArenaRef(0);
  ins.in[3] = up::MakeArenaRef(768);
  ins.out[0] = 32;
  ins.out[1] = stages;
  ins.out[2] = imms;
  return ins;
}

TEST(PlanValidator, FusedMapProgramsAreProven) {
  using up::FusedStage;
  using up::MakeFusedStage;
  const uint64_t scale0 = MakeFusedStage(FusedStage::kScale, 0);
  const uint64_t add1 = MakeFusedStage(FusedStage::kAdd, 1);
  const uint64_t mul2r = MakeFusedStage(FusedStage::kMul, 2, true);
  const uint64_t silu = MakeFusedStage(FusedStage::kSilu);
  const uint64_t half = std::bit_cast<uint32_t>(0.5f);
  auto check = [&](up::UpdateInstruction ins,
                   uint32_t version = up::kSeeuVersion) {
    return ValidateInstruction(ins, kArena, kRodata, version);
  };

  // scale -> add: the LoRA forward chain.
  up::UpdateInstruction lora = FusedMap(scale0 | add1 << 8, half);
  lora.in[1] = up::MakeArenaRef(256);
  EXPECT_OK(check(lora));
  EXPECT_ERROR_CONTAINS(check(lora, up::kSeeuFusedMapVersion - 1), "pre-v13");

  // Four stages, both slots, both immediates.
  up::UpdateInstruction full = FusedMap(
      silu | add1 << 8 |
          (uint64_t{MakeFusedStage(FusedStage::kScale, 1)} << 16) | mul2r << 24,
      half << 32);
  full.in[1] = up::MakeArenaRef(256);
  full.in[2] = up::MakeRodataRef(0);
  // rodata slot 2 is 256 bytes = 64 floats >= 32: in bounds.
  EXPECT_OK(check(full));

  // Every way a program can lie:
  EXPECT_ERROR(check(FusedMap(0)));  // empty
  EXPECT_ERROR(check(FusedMap(7)));  // unknown kind
  // bytes past 4 stages
  EXPECT_ERROR(check(FusedMap(silu | uint64_t{1} << 40)));
  EXPECT_ERROR(check(FusedMap(silu | silu << 16)));  // data after the end
  EXPECT_ERROR(check(FusedMap(silu | 0x10)));        // arg on a unary
  EXPECT_ERROR(check(FusedMap(MakeFusedStage(FusedStage::kAdd, 0))));  // slot 0
  EXPECT_ERROR(check(FusedMap(add1)));  // slot 1 named, absent
  up::UpdateInstruction stray = FusedMap(silu);
  stray.in[2] = up::MakeArenaRef(512);  // slot 2 present, unnamed
  EXPECT_ERROR(check(stray));
  EXPECT_ERROR(check(FusedMap(silu, half)));  // immediate set, unused
  EXPECT_ERROR(check(FusedMap(
      scale0,
      std::bit_cast<uint32_t>(std::numeric_limits<float>::infinity()))));
  EXPECT_ERROR(check(FusedMap(scale0 | 0x80, half)));  // run-is-right on scale
  up::UpdateInstruction alias = FusedMap(silu);
  alias.in[3] = alias.in[0];  // in-place is not the ABI
  EXPECT_ERROR_CONTAINS(check(alias), "alias");
  up::UpdateInstruction oob = FusedMap(silu);
  oob.out[0] = 1 << 20;
  EXPECT_ERROR(check(oob));
  up::UpdateInstruction ro_out = FusedMap(silu);
  ro_out.in[3] = up::MakeRodataRef(0);
  EXPECT_ERROR(check(ro_out));
}

TEST(PlanValidator, TheEightBitMomentStepBoundsEveryOperandFromV27) {
  // #192: kAdamW8Step's five operands — p and g f32 [n], the m and v codes
  // one byte each [n], the scales f32 [2 * blocks] — each in bounds, in the
  // arena, aligned to its element and apart from every other; the clip
  // word held as kAdamWStep's; refused below v27. Each refusal below is a
  // mutation of the accepted instruction that a hostile plan could carry.
  const auto f32 = [](float f) { return uint64_t{std::bit_cast<uint32_t>(f)}; };
  // n = 257: two blocks, so four scales; p [0, 1028), g [1088, 2116), m
  // codes [2176, 2433), v codes [2496, 2753), scales [2816, 2832).
  const uint64_t arena = 4096;
  up::UpdateInstruction step;
  step.opcode = static_cast<uint16_t>(up::OpCode::kAdamW8Step);
  step.in[0] = up::MakeArenaRef(0);
  step.in[1] = up::MakeArenaRef(1088);
  step.in[2] = up::MakeArenaRef(2176);
  step.in[3] = up::MakeArenaRef(2496);
  step.out[0] = 257;
  step.out[2] = up::MakeArenaRef(2816);
  EXPECT_OK(ValidateInstruction(step, arena, kRodata, up::kSeeuVersion));
  const auto extents =
      DescribeInstruction(step, arena, kRodata, up::kSeeuVersion);
  ASSERT_OK(extents);
  ASSERT_EQ(extents->count, 5u);
  EXPECT_EQ(extents->ranges[2].bytes, 257u);  // codes: one byte a value
  EXPECT_EQ(extents->ranges[3].bytes, 257u);
  EXPECT_EQ(extents->ranges[4].bytes, 16u);  // 2 x 2 blocks of f32
  EXPECT_TRUE(extents->ranges[4].write);
  const auto bad = [&](auto mutate, const char* needle,
                       uint32_t version = up::kSeeuVersion) {
    up::UpdateInstruction ins = step;
    mutate(ins);
    const auto r = ValidateInstruction(ins, arena, kRodata, version);
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), needle);
  };
  bad([](up::UpdateInstruction&) {}, "8-bit moment opcode 58 in a pre-v27",
      up::kSeeuInt8MomentsVersion - 1);
  using I = up::UpdateInstruction;
  // The scales: one float short of the second block's (past the arena),
  // misaligned, in rodata, absent.
  bad([&](I& i) { i.out[2] = up::MakeArenaRef(arena - 12); }, "out of bounds");
  bad([](I& i) { i.out[2] = up::MakeArenaRef(2818); }, "out of bounds");
  bad([](I& i) { i.out[2] = up::MakeRodataRef(0); }, "out of bounds");
  bad([](I& i) { i.out[2] = up::kNullRef; }, "out of bounds");
  // The codes: in rodata (a write), past the arena, overlapping p or g or
  // each other or the scales.
  bad([](I& i) { i.in[2] = up::MakeRodataRef(0); }, "out of bounds");
  bad([&](I& i) { i.in[3] = up::MakeArenaRef(arena - 100); }, "out of bounds");
  bad([](I& i) { i.in[2] = up::MakeArenaRef(1000); }, "alias");
  bad([](I& i) { i.in[3] = up::MakeArenaRef(2300); }, "alias");
  bad([](I& i) { i.out[2] = up::MakeArenaRef(2432); }, "alias");
  bad([](I& i) { i.in[2] = up::MakeArenaRef(1500); }, "alias");  // inside g
  bad([](I& i) { i.out[0] = 0; }, "out of bounds");
  // The fused clip word: kAdamWStep's rule.
  up::UpdateInstruction clipped = step;
  clipped.out[1] = f32(1.0f);
  EXPECT_OK(ValidateInstruction(clipped, arena, kRodata, up::kSeeuVersion));
  for (const uint64_t word :
       {f32(-1.0f), f32(INFINITY), f32(1.0f) | (uint64_t{1} << 32)})
    bad([&](I& i) { i.out[1] = word; }, "optimizer step clip threshold");
  // No flag and no imm word: neither is defined on the opcode.
  bad([](I& i) { i.flags = up::kFlagRelaxed; }, "misplaced instruction flags");
  bad([](I& i) { i.imm = 1; }, "imm word");
}

TEST(PlanValidator, TheCtxKlPairIsBoundedAndVersionedFromV28) {
  // v28 (context distillation): N = 2 rows of C = 3 classes, top-k 2 — the
  // logits or q [0, 24), the soft block [64, 112) (2 rows of 2 + 2k words),
  // the loss or seed [128, 132), q or dlogits [192, 216). Each refusal is a
  // mutation of the accepted instruction a hostile plan could carry.
  const auto f32 = [](float f) { return uint64_t{std::bit_cast<uint32_t>(f)}; };
  const float nan = std::bit_cast<float>(0x7FC00000u);
  for (const up::OpCode op : {up::OpCode::kCtxKlFwd, up::OpCode::kCtxKlBwd}) {
    const bool fwd = op == up::OpCode::kCtxKlFwd;
    up::UpdateInstruction pair;
    pair.opcode = static_cast<uint16_t>(op);
    pair.in[0] = up::MakeArenaRef(0);
    pair.in[1] = up::MakeArenaRef(64);
    pair.in[2] = up::MakeArenaRef(128);
    pair.in[3] = up::MakeArenaRef(192);
    pair.out[0] = (uint64_t{2} << 32) | 3;
    pair.out[1] = (f32(4.0f) << 32) | f32(2.0f);
    pair.out[2] = 2;
    EXPECT_OK(ValidateInstruction(pair, kArena, kRodata, up::kSeeuVersion));
    const auto extents =
        DescribeInstruction(pair, kArena, kRodata, up::kSeeuVersion);
    ASSERT_OK(extents);
    ASSERT_EQ(extents->count, 4u);
    EXPECT_EQ(extents->ranges[1].bytes, 2u * (8 + 8 * 2));  // N (8 + 8k)
    EXPECT_FALSE(extents->ranges[1].write);
    EXPECT_EQ(extents->ranges[2].write, fwd);  // the loss, or the seed
    // k may be C.
    up::UpdateInstruction whole = pair;
    whole.out[2] = 3;
    whole.in[3] = up::MakeArenaRef(256);  // the block grew to 2 x 8 words
    EXPECT_OK(ValidateInstruction(whole, kArena, kRodata, up::kSeeuVersion));
    using I = up::UpdateInstruction;
    const auto bad = [&](auto mutate, const char* needle,
                         uint32_t version = up::kSeeuVersion) {
      up::UpdateInstruction ins = pair;
      mutate(ins);
      const auto r = ValidateInstruction(ins, kArena, kRodata, version);
      ASSERT_FALSE(r.has_value());
      EXPECT_STR_CONTAINS(r.error(), needle);
    };
    bad([](I&) {},
        fwd ? "context distillation opcode 59 in a pre-v28"
            : "context distillation opcode 60 in a pre-v28",
        up::kSeeuCtxKlVersion - 1);
    // The top-k word: in [1, 256], at most C, the whole word.
    for (const uint64_t k :
         {uint64_t{0}, uint64_t{4}, uint64_t{257}, (uint64_t{1} << 32) | 2})
      bad([&](I& i) { i.out[2] = k; }, "ctx_kl top-k");
    // The temperature word: KlWordOk's rules under the pair's name.
    for (const float t : {0.0f, -2.0f, nan, INFINITY, 1e-4f, 1e4f})
      bad([&](I& i) { i.out[1] = (f32(4.0f) << 32) | f32(t); },
          "ctx_kl temperature");
    for (const float scale : {-1.0f, -0.0f, nan, INFINITY})
      bad([&](I& i) { i.out[1] = (f32(scale) << 32) | f32(2.0f); },
          "ctx_kl loss scale");
    // No absent scale on the pair (unlike the KL pair, whose zero high
    // word reads as 1.0): the compiler writes T^2, so a zero high word —
    // +0.0f's bits — is a plan that never stated its scale.
    bad([&](I& i) { i.out[1] = f32(2.0f); }, "ctx_kl carries no loss scale");
    bad([&](I& i) { i.out[1] = (f32(0.0f) << 32) | f32(2.0f); },
        "ctx_kl carries no loss scale");
    // The soft block: one word past the arena, misaligned, absent; and the
    // rows it spans follow N (6 rows reach the written q at 192).
    bad([](I& i) { i.in[1] = up::MakeArenaRef(kArena - 44); }, "out of bounds");
    bad([](I& i) { i.in[1] = up::MakeArenaRef(66); }, "out of bounds");
    bad([](I& i) { i.in[1] = up::kNullRef; }, "out of bounds");
    bad([](I& i) { i.out[0] = (uint64_t{6} << 32) | 3; }, "alias");
    bad([](I& i) { i.out[0] = 3; }, "out of bounds");  // N = 0
    // The written operands: in the arena, apart from everything read.
    bad([](I& i) { i.in[3] = up::MakeRodataRef(0); }, "out of bounds");
    bad([](I& i) { i.in[3] = up::MakeArenaRef(64); }, "alias");  // the block
    bad([](I& i) { i.in[3] = up::MakeArenaRef(8); }, "alias");   // the logits
    if (fwd) bad([](I& i) { i.in[2] = up::MakeRodataRef(0); }, "out of bounds");
    // No flag and no imm word: neither is defined on the pair.
    bad([](I& i) { i.flags = up::kFlagRelaxed; },
        "misplaced instruction flags");
    bad([](I& i) { i.imm = 1; }, "imm word");
  }
}

TEST(PlanValidator, ImmediateFloatsAreFiniteAndInRange) {
  // CR1 #142: every float an instruction carries as bits is proven finite
  // and within its range before a kernel multiplies by it.
  const auto f32 = [](float f) { return uint64_t{std::bit_cast<uint32_t>(f)}; };
  const float nan = std::bit_cast<float>(0x7FC00000u);
  const auto refused = [&](const up::UpdateInstruction& ins, uint32_t version,
                           const char* needle) {
    const auto r = ValidateInstruction(ins, kArena, kRodata, version);
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), needle);
  };
  // The standalone clip threshold (F13 / F18): 0 scaled g by 0 on the CPU
  // and by stale scratch on the GPU; -1 was gradient ascent.
  up::UpdateInstruction clip;
  clip.opcode = static_cast<uint16_t>(up::OpCode::kClipNorm);
  clip.in[0] = up::MakeArenaRef(0);
  clip.in[1] = f32(1.0f);
  clip.out[0] = 16;
  EXPECT_OK(ValidateInstruction(clip, kArena, kRodata, up::kSeeuVersion));
  for (const uint64_t bad : {f32(0.0f), f32(-1.0f), f32(nan), f32(INFINITY),
                             f32(1.0f) | (uint64_t{1} << 32)}) {
    clip.in[1] = bad;
    refused(clip, up::kSeeuVersion, "clip_norm threshold");
  }
  // The segment mask (#191, v25): starts are B*S i32 in, B*S out; the
  // masked forward's packed geometry and its starts operand in bounds.
  up::UpdateInstruction seg;
  seg.opcode = static_cast<uint16_t>(up::OpCode::kSegmentStarts);
  seg.in[0] = up::MakeArenaRef(0);
  seg.in[1] = up::MakeArenaRef(64);
  seg.out[0] = (uint64_t{2} << 32) | 8;  // B = 2, S = 8
  seg.out[1] = 7;
  EXPECT_OK(ValidateInstruction(seg, kArena, kRodata, up::kSeeuVersion));
  refused(seg, up::kSeeuSegmentMaskVersion - 1, "segment mask opcode 55");
  up::UpdateInstruction seg_bad = seg;
  seg_bad.out[1] = uint64_t{1} << 31;
  refused(seg_bad, up::kSeeuVersion, "segment EOS id");
  seg_bad = seg;
  seg_bad.in[1] = up::MakeArenaRef(32);  // overlaps the tokens
  refused(seg_bad, up::kSeeuVersion, "alias");
  up::UpdateInstruction fwd_seg;
  fwd_seg.opcode = static_cast<uint16_t>(up::OpCode::kAttnFwdSeg);
  fwd_seg.in[0] = up::MakeArenaRef(0);  // q: B*S*H*d = 1*4*1*2 = 8 floats
  fwd_seg.in[1] = up::MakeArenaRef(64);
  fwd_seg.in[2] = up::MakeArenaRef(128);
  fwd_seg.in[3] = up::MakeArenaRef(192);
  fwd_seg.out[0] = up::MakeArenaRef(256);  // P: B*H*S*S = 16 floats
  fwd_seg.out[1] = up::PackAttnGeometry(1, 4, 1, 2);
  fwd_seg.out[2] = up::MakeArenaRef(384);  // starts: 4 i32
  EXPECT_OK(ValidateInstruction(fwd_seg, kArena, kRodata, up::kSeeuVersion));
  refused(fwd_seg, up::kSeeuSegmentMaskVersion - 1, "segment mask opcode 56");
  up::UpdateInstruction fwd_bad = fwd_seg;
  fwd_bad.out[1] = up::PackAttnGeometry(1, 0, 1, 2);
  refused(fwd_bad, up::kSeeuVersion, "out of bounds");
  // The masked tiled forward (#191 step 2, v26): kAttnFwdSeg's layout with
  // the stats row [B*H*S, 4] where the cache was. Refused below v26; every
  // operand held, the starts among them; relaxed from v26 as the plain
  // tiled forward is from v20.
  up::UpdateInstruction tiled_seg = fwd_seg;
  tiled_seg.opcode = static_cast<uint16_t>(up::OpCode::kAttnFwdTiledSeg);
  EXPECT_OK(ValidateInstruction(tiled_seg, kArena, kRodata, up::kSeeuVersion));
  refused(tiled_seg, up::kSeeuTiledSegmentMaskVersion - 1,
          "tiled segment mask opcode 57");
  up::UpdateInstruction tiled_bad = tiled_seg;
  tiled_bad.out[2] = up::MakeArenaRef(kArena - 8);  // 4 i32 do not fit
  refused(tiled_bad, up::kSeeuVersion, "out of bounds");
  tiled_bad = tiled_seg;
  tiled_bad.out[0] = up::MakeArenaRef(kArena - 32);  // 16 stats floats do not
  refused(tiled_bad, up::kSeeuVersion, "out of bounds");
  tiled_bad = tiled_seg;
  tiled_bad.out[0] = up::MakeArenaRef(192);  // the stats over the output
  refused(tiled_bad, up::kSeeuVersion, "alias");
  tiled_bad = tiled_seg;
  tiled_bad.out[1] = up::PackAttnGeometry(1, 4, 0, 2);
  refused(tiled_bad, up::kSeeuVersion, "out of bounds");
  up::UpdateInstruction tiled_relaxed = tiled_seg;
  tiled_relaxed.flags = up::kFlagRelaxed;
  EXPECT_OK(
      ValidateInstruction(tiled_relaxed, kArena, kRodata, up::kSeeuVersion));
  up::UpdateInstruction cached_relaxed = fwd_seg;
  cached_relaxed.flags = up::kFlagRelaxed;  // the cached family never is
  EXPECT_FALSE(
      ValidateInstruction(cached_relaxed, kArena, kRodata, up::kSeeuVersion)
          .has_value());
  // The global clip (#190, v24): the threshold held as kClipNorm's is, the
  // one-float slot in bounds and apart from g, and both opcodes refused
  // below v24.
  up::UpdateInstruction acc;
  acc.opcode = static_cast<uint16_t>(up::OpCode::kSqNormAccum);
  acc.in[0] = up::MakeArenaRef(0);
  acc.in[1] = up::MakeArenaRef(64);
  acc.out[0] = 16;
  EXPECT_OK(ValidateInstruction(acc, kArena, kRodata, up::kSeeuVersion));
  refused(acc, up::kSeeuGlobalClipVersion - 1, "global clip opcode 53");
  up::UpdateInstruction aliased = acc;
  aliased.in[1] = up::MakeArenaRef(32);  // inside g
  refused(aliased, up::kSeeuVersion, "alias");
  up::UpdateInstruction global;
  global.opcode = static_cast<uint16_t>(up::OpCode::kClipGlobal);
  global.in[0] = up::MakeArenaRef(0);
  global.in[1] = up::MakeArenaRef(64);
  global.in[2] = f32(1.0f);
  global.out[0] = 16;
  EXPECT_OK(ValidateInstruction(global, kArena, kRodata, up::kSeeuVersion));
  refused(global, up::kSeeuGlobalClipVersion - 1, "global clip opcode 54");
  for (const uint64_t bad : {f32(0.0f), f32(-1.0f), f32(nan), f32(INFINITY),
                             f32(1.0f) | (uint64_t{1} << 32)}) {
    global.in[2] = bad;
    refused(global, up::kSeeuVersion, "global clip threshold");
  }
  // The distillation temperature (F17 / F10): the KL words' low half, at
  // every version — both softmaxes divide by it.
  up::UpdateInstruction fwd;
  fwd.opcode = static_cast<uint16_t>(up::OpCode::kKLDistillFwd);
  fwd.in[0] = up::MakeArenaRef(0);
  fwd.in[1] = up::MakeArenaRef(64);
  fwd.in[2] = up::MakeArenaRef(128);
  fwd.in[3] = up::MakeArenaRef(192);
  fwd.out[0] = up::MakeArenaRef(256);
  fwd.out[1] = (uint64_t{2} << 32) | 3;
  up::UpdateInstruction bwd;
  bwd.opcode = static_cast<uint16_t>(up::OpCode::kKLDistillBwd);
  bwd.in[0] = up::MakeArenaRef(0);
  bwd.in[1] = up::MakeArenaRef(64);
  bwd.in[2] = up::MakeArenaRef(128);
  bwd.in[3] = up::MakeArenaRef(192);
  bwd.out[0] = (uint64_t{2} << 32) | 3;
  for (const float t :
       {up::kKlTemperatureMin, 1.0f, 2.0f, up::kKlTemperatureMax}) {
    fwd.out[2] = f32(t);
    bwd.out[1] = f32(t);
    EXPECT_OK(ValidateInstruction(fwd, kArena, kRodata, up::kSeeuVersion));
    EXPECT_OK(
        ValidateInstruction(bwd, kArena, kRodata, up::kSeeuKlScaleVersion - 1));
  }
  for (const float t : {0.0f, -2.0f, nan, INFINITY, 1e-4f, 1e4f}) {
    fwd.out[2] = f32(t);
    bwd.out[1] = f32(t);
    refused(fwd, up::kSeeuVersion, "temperature");
    refused(bwd, up::kSeeuVersion, "temperature");
    refused(fwd, up::kSeeuKlScaleVersion - 1, "temperature");
  }
  // The per-tensor dequant scale (F33): a zero or NaN scale dequantized the
  // whole weight to nothing or to NaN, and the validator let it through.
  up::UpdateInstruction q8 = GemmNN(up::MakeArenaRef(0), up::MakeRodataRef(0),
                                    up::MakeArenaRef(512), 4, 4, 4);
  q8.opcode = static_cast<uint16_t>(up::OpCode::kGemmNNQ8);
  q8.in[3] = f32(0.5f);
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  for (const uint64_t bad : {f32(0.0f), f32(-0.5f), f32(nan), f32(INFINITY),
                             f32(1.0f) | (uint64_t{1} << 32), up::kNullRef}) {
    q8.in[3] = bad;
    refused(q8, up::kSeeuVersion, "dequant scale");
  }
  // Under the column-scale flag in[3] is the scales' rodata ref instead, and
  // those floats are the load contract's to check (engine_test).
  q8.flags = up::kFlagQ8ColScale;
  q8.in[3] = up::MakeRodataRef(64);  // 4 floats, past B's 16 int8 bytes
  EXPECT_OK(ValidateInstruction(q8, kArena, kRodata, up::kSeeuVersion));
  // The standalone scale's alpha and the fill's value: one multiplies every
  // element and the other is stored into every element, so each is held as
  // the same scale inside a kFusedMap is. Zero and a subnormal are values;
  // a word nobody set (kNullRef) is not.
  up::UpdateInstruction scale;
  scale.opcode = static_cast<uint16_t>(up::OpCode::kScale);
  scale.in[0] = up::MakeArenaRef(0);
  scale.in[1] = up::MakeArenaRef(64);
  scale.out[0] = 16;
  up::UpdateInstruction fill;
  fill.opcode = static_cast<uint16_t>(up::OpCode::kFill);
  fill.in[0] = up::MakeArenaRef(0);
  fill.out[0] = 16;
  for (const float ok : {2.0f, -0.5f, 0.0f, -0.0f, 1e-42f}) {
    scale.in[2] = f32(ok);
    fill.in[1] = f32(ok);
    EXPECT_OK(ValidateInstruction(scale, kArena, kRodata, up::kSeeuVersion));
    EXPECT_OK(ValidateInstruction(fill, kArena, kRodata, up::kSeeuVersion));
  }
  for (const uint64_t bad : {f32(nan), f32(INFINITY), f32(-INFINITY),
                             f32(2.0f) | (uint64_t{1} << 40), up::kNullRef}) {
    scale.in[2] = bad;
    fill.in[1] = bad;
    refused(scale, up::kSeeuVersion, "scale alpha must be a finite float");
    refused(fill, up::kSeeuVersion, "fill value must be a finite float");
  }
}

TEST(PlanContract, TheHeadersEnumWordsEachNameAnEnumerator) {
  // The engine runs the cosine schedule for one value of lr_schedule and a
  // constant rate for every other, so an unknown word would train at the
  // wrong rate without a word; optimizer_kind is held the same way.
  up::SmfModel model = MakeMlp(6, 10, 3, 1);
  ASSERT_OK_AND_ASSIGN(up::CompiledUpdate compiled,
                       up::UpdateCompiler(BaseConfig(4)).Compile(model));
  up::PlanHeader good;
  std::memcpy(&good, compiled.plan.data(), sizeof(good));
  const uint64_t size = compiled.plan.size();
  for (const uint32_t known : {0u, 1u}) {
    up::PlanHeader h = good;
    h.lr_schedule = known;
    EXPECT_OK(VerifyPlanContract(h, size));
    h = good;
    h.optimizer_kind = known;
    EXPECT_OK(VerifyPlanContract(h, size));
  }
  for (const uint32_t unknown : {2u, 7u, 99u, 0xFFFFFFFFu}) {
    up::PlanHeader h = good;
    h.lr_schedule = unknown;
    EXPECT_ERROR_CONTAINS(VerifyPlanContract(h, size),
                          "lr_schedule " + std::to_string(unknown));
    h = good;
    h.optimizer_kind = unknown;
    EXPECT_ERROR_CONTAINS(VerifyPlanContract(h, size),
                          "optimizer_kind " + std::to_string(unknown));
  }
}

// --- Every operand of every opcode is bounded --------------------------------
//
// One table: an opcode's smallest valid instruction (its dimension words,
// immediates and flags) and the operands its kernel reads or writes, each
// with the extent the kernel walks — stated here from the ISA table and the
// backends' dispatch, not from the validator. The harness lays the operands
// out apart from each other and then, one operand at a time, moves it flush
// against the end of its address space (accepted), one element further
// (refused), into rodata if the kernel writes it (refused), and into the
// arena if its storage is rodata-only (refused). A new opcode is one row;
// an opcode whose operands depend on a flag or an optional slot is one row
// per form.

// An operand's word in the instruction: in[0..3], then out[0..2].
enum Slot : size_t { kIn0, kIn1, kIn2, kIn3, kOut0, kOut1, kOut2 };

struct Operand {
  Slot slot;
  uint64_t elems;
  bool write = false;
  uint64_t elem_bytes = sizeof(float);
  bool rodata_only = false;  // narrow weights and the embedding table
};
constexpr Operand R(Slot slot, uint64_t elems) { return {slot, elems}; }
constexpr Operand W(Slot slot, uint64_t elems) { return {slot, elems, true}; }
constexpr Operand Bytes(Slot slot, uint64_t elems) {
  return {slot, elems, true, 1};  // the 8-bit moment codes
}
constexpr Operand Frozen(Slot slot, uint64_t elems, uint64_t elem_bytes) {
  return {slot, elems, false, elem_bytes, true};
}

struct OperandRow {
  const char* name;
  up::UpdateInstruction shape;  // every word but the operands' refs
  std::vector<Operand> operands;
};

uint64_t& WordOf(up::UpdateInstruction& ins, Slot slot) {
  return slot < kOut0 ? ins.in[slot] : ins.out[slot - kOut0];
}

uint64_t F32(float f) { return uint64_t{std::bit_cast<uint32_t>(f)}; }

/// An instruction's non-operand words: the opcode and the three out words.
up::UpdateInstruction Shape(up::OpCode op, uint64_t out0 = 0, uint64_t out1 = 0,
                            uint64_t out2 = 0) {
  up::UpdateInstruction ins;
  ins.opcode = static_cast<uint16_t>(op);
  ins.out[0] = out0;
  ins.out[1] = out1;
  ins.out[2] = out2;
  return ins;
}
up::UpdateInstruction Flagged(up::UpdateInstruction ins, uint16_t flags) {
  ins.flags = flags;
  return ins;
}
/// `ins` with an immediate (not a ref) in an in[] word.
up::UpdateInstruction Imm(up::UpdateInstruction ins, Slot slot, uint64_t word) {
  WordOf(ins, slot) = word;
  return ins;
}

const std::vector<OperandRow>& OperandRows() {
  using Op = up::OpCode;
  // Unequal dimensions throughout, so an extent built from the wrong ones
  // has another size. GEMM: M, N, K. Rows by columns: 2 x 3. Attention:
  // B, S, H, d, giving td = B*S*H*d activations, pn = B*H*S*S cached
  // probabilities, st = B*H*S stats rows of kAttnStatsWidth, t = B*S
  // positions.
  constexpr uint64_t M = 2, N = 3, K = 5;
  constexpr uint64_t n = 3, rows = 2, cols = 3, nc = rows * cols;
  constexpr uint64_t B = 3, S = 5, H = 7, d = 2;
  constexpr uint64_t td = B * S * H * d, pn = B * H * S * S,
                     st = B * H * S * up::kAttnStatsWidth, t = B * S;
  constexpr uint64_t bs = up::PackWords(B, S), hd = up::PackWords(H, d),
                     packed = up::PackAttnGeometry(B, S, H, d),
                     rc = up::PackWords(rows, cols);
  const uint64_t base = F32(10000.0f), temp = F32(2.0f);
  // The ctx-kl pair states its loss scale (T^2) in the high word (v28).
  const uint64_t ctx_temp = (F32(4.0f) << 32) | temp;
  constexpr uint64_t moments = up::kMomentBlock + 1;  // two blocks
  constexpr uint64_t vocab = 5, dim = 3, tokens = 2;
  const uint16_t bias = up::MakeEpilogueFlags(true, up::EpilogueAct::kNone);
  const uint64_t add1 = up::MakeFusedStage(up::FusedStage::kAdd, 1);
  const uint64_t mul2 = up::MakeFusedStage(up::FusedStage::kMul, 2);
  const uint64_t silu = up::MakeFusedStage(up::FusedStage::kSilu);
  const std::vector<Operand> gemm = {R(kIn0, M * K), R(kIn1, K * N),
                                     W(kIn2, M * N)};
  const auto with = [](std::vector<Operand> operands, Operand extra) {
    operands.push_back(extra);
    return operands;
  };
  const auto narrow = [&](uint64_t elem_bytes) {
    return std::vector<Operand>{R(kIn0, M * K), Frozen(kIn1, K * N, elem_bytes),
                                W(kIn2, M * N)};
  };
  const std::vector<Operand> binary = {R(kIn0, n), R(kIn1, n), W(kIn2, n)};
  const std::vector<Operand> unary = {R(kIn0, n), W(kIn1, n)};
  const std::vector<Operand> xent_fwd = {R(kIn0, nc), R(kIn1, rows), W(kIn2, 1),
                                         W(kIn3, nc)};
  const std::vector<Operand> xent_bwd = {R(kIn0, nc), R(kIn1, rows), R(kIn2, 1),
                                         W(kIn3, nc)};
  const std::vector<Operand> rope = {R(kIn0, td), W(kIn1, td)};
  const std::vector<Operand> attn_fwd = {R(kIn0, td), R(kIn1, td), R(kIn2, td),
                                         W(kIn3, td)};
  const std::vector<Operand> attn_bwd = {R(kIn0, pn), R(kIn1, td), W(kIn2, td)};
  const auto tiled_bwd = [&](bool stats_written) {
    return std::vector<Operand>{R(kIn0, td),
                                R(kIn1, td),
                                R(kIn2, td),
                                R(kIn3, td),
                                {kOut0, st, stats_written},
                                W(kOut1, td)};
  };
  static const std::vector<OperandRow> table = {
      {"nop", Shape(Op::kNop), {}},
      // GEMMs: A [M,K] (or [K,M]), B [K,N] (or [N,K]), C [M,N].
      {"gemm_nn", Shape(Op::kGemmNN, M, N, K), gemm},
      {"gemm_nt", Shape(Op::kGemmNT, M, N, K), gemm},
      {"gemm_tn", Shape(Op::kGemmTN, M, N, K), gemm},
      {"gemm_nn+bias", Flagged(Shape(Op::kGemmNN, M, N, K), bias),
       with(gemm, R(kIn3, N))},
      {"gemm_nn+addend",
       Flagged(Shape(Op::kGemmNN, M, N, K), up::kFlagGemmAddend),
       with(gemm, R(kIn3, M * N))},
      {"gemm_nt+addend",
       Flagged(Shape(Op::kGemmNT, M, N, K), up::kFlagGemmAddend),
       with(gemm, R(kIn3, M * N))},
      {"gemm_tn+addend",
       Flagged(Shape(Op::kGemmTN, M, N, K), up::kFlagGemmAddend),
       with(gemm, R(kIn3, M * N))},
      {"gemm_acc_nn", Imm(Shape(Op::kGemmAccNN, M, N, K), kIn3, F32(0.5f)),
       gemm},
      {"gemm_nn_q8", Imm(Shape(Op::kGemmNNQ8, M, N, K), kIn3, F32(0.5f)),
       narrow(1)},
      {"gemm_nt_q8", Imm(Shape(Op::kGemmNTQ8, M, N, K), kIn3, F32(0.5f)),
       narrow(1)},
      // Per-column scales: one per output column of W — N forward, K in dX.
      {"gemm_nn_q8+colscale",
       Flagged(Shape(Op::kGemmNNQ8, M, N, K), up::kFlagQ8ColScale),
       with(narrow(1), Frozen(kIn3, N, sizeof(float)))},
      {"gemm_nt_q8+colscale",
       Flagged(Shape(Op::kGemmNTQ8, M, N, K), up::kFlagQ8ColScale),
       with(narrow(1), Frozen(kIn3, K, sizeof(float)))},
      {"gemm_nn_bf16", Shape(Op::kGemmNNBF16, M, N, K), narrow(2)},
      {"gemm_nn_bf16+bias", Flagged(Shape(Op::kGemmNNBF16, M, N, K), bias),
       with(narrow(2), R(kIn3, N))},
      {"gemm_nt_bf16", Shape(Op::kGemmNTBF16, M, N, K), narrow(2)},
      // Elementwise and broadcast.
      {"add_ew", Shape(Op::kAddEW, n), binary},
      {"mul_ew", Shape(Op::kMulEW, n), binary},
      {"relu_bwd", Shape(Op::kReluBwd, n), binary},
      {"gelu_bwd", Shape(Op::kGeluBwd, n), binary},
      {"silu_bwd", Shape(Op::kSiluBwd, n), binary},
      {"add_bias",
       Shape(Op::kAddBias, rows, cols),
       {R(kIn0, nc), R(kIn1, cols), W(kIn2, nc)}},
      {"relu_fwd", Shape(Op::kReluFwd, n), unary},
      {"gelu_fwd", Shape(Op::kGeluFwd, n), unary},
      {"silu_fwd", Shape(Op::kSiluFwd, n), unary},
      {"scale", Imm(Shape(Op::kScale, n), kIn2, F32(2.0f)), unary},
      {"copy", Shape(Op::kCopy, n), unary},
      {"reduce_rows",
       Shape(Op::kReduceRows, rows, cols),
       {R(kIn0, nc), W(kIn1, cols)}},
      {"fill", Imm(Shape(Op::kFill, n), kIn1, F32(0.0f)), {W(kIn0, n)}},
      {"fused_map", Shape(Op::kFusedMap, n, silu), {R(kIn0, n), W(kIn3, n)}},
      {"fused_map+slots",
       Shape(Op::kFusedMap, n, add1 | mul2 << 8),
       {R(kIn0, n), R(kIn1, n), R(kIn2, n), W(kIn3, n)}},
      // Normalization: x and y [rows, cols], the affine [cols], the cached
      // statistics [rows].
      {"layer_norm_fwd",
       Shape(Op::kLayerNormFwd, rc),
       {R(kIn0, nc), R(kIn1, cols), R(kIn2, cols), W(kIn3, nc), W(kOut1, rows),
        W(kOut2, rows)}},
      {"layer_norm_bwd",
       Shape(Op::kLayerNormBwd, 0, 0, rc),
       {R(kIn0, nc), R(kIn1, nc), R(kIn2, cols), W(kIn3, nc), R(kOut0, rows),
        R(kOut1, rows)}},
      {"rms_norm_fwd",
       Shape(Op::kRmsNormFwd, rc),
       {R(kIn0, nc), R(kIn1, cols), W(kIn2, nc), W(kIn3, rows)}},
      {"rms_norm_bwd",
       Shape(Op::kRmsNormBwd, 0, rc),
       {R(kIn0, nc), R(kIn1, nc), R(kIn2, cols), W(kIn3, nc), R(kOut0, rows)}},
      // Losses: [rows, cols] logits or probabilities, one label a row, the
      // one-float loss or seed.
      {"softmax_xent_fwd", Shape(Op::kSoftmaxXEntFwd, rows, cols), xent_fwd},
      {"softmax_xent_bwd", Shape(Op::kSoftmaxXEntBwd, rows, cols), xent_bwd},
      {"softmax_xent_masked_fwd", Shape(Op::kSoftmaxXEntMaskedFwd, rows, cols),
       xent_fwd},
      {"softmax_xent_masked_bwd", Shape(Op::kSoftmaxXEntMaskedBwd, rows, cols),
       xent_bwd},
      {"mse_fwd", Shape(Op::kMseFwd, n), {R(kIn0, n), R(kIn1, n), W(kIn2, 1)}},
      {"mse_bwd",
       Shape(Op::kMseBwd, n),
       {R(kIn0, n), R(kIn1, n), R(kIn2, 1), W(kIn3, n)}},
      {"kl_distill_fwd",
       Shape(Op::kKLDistillFwd, 0, rc, temp),
       {R(kIn0, nc), R(kIn1, nc), W(kIn2, 1), W(kIn3, nc), W(kOut0, nc)}},
      {"kl_distill_bwd",
       Shape(Op::kKLDistillBwd, rc, temp),
       {R(kIn0, nc), R(kIn1, nc), R(kIn2, 1), W(kIn3, nc)}},
      // Context distillation (v28): the soft operand is the label slot, a
      // row of 2 + 2k four-byte words (label, ids, probs, rest); k = 2.
      {"ctx_kl_fwd",
       Shape(Op::kCtxKlFwd, rc, ctx_temp, 2),
       {R(kIn0, nc), R(kIn1, rows * up::CtxKlSoftWords(2)), W(kIn2, 1),
        W(kIn3, nc)}},
      {"ctx_kl_bwd",
       Shape(Op::kCtxKlBwd, rc, ctx_temp, 2),
       {R(kIn0, nc), R(kIn1, rows * up::CtxKlSoftWords(2)), R(kIn2, 1),
        W(kIn3, nc)}},
      // Clips and optimizer steps: in place over [n].
      {"clip_norm",
       Imm(Shape(Op::kClipNorm, n), kIn1, F32(1.0f)),
       {W(kIn0, n)}},
      {"sqnorm_accum", Shape(Op::kSqNormAccum, n), {R(kIn0, n), W(kIn1, 1)}},
      {"clip_global",
       Imm(Shape(Op::kClipGlobal, n), kIn2, F32(1.0f)),
       {W(kIn0, n), R(kIn1, 1)}},
      {"sgd_step", Shape(Op::kSgdStep, n), {W(kIn0, n), R(kIn1, n)}},
      {"accumulate", Shape(Op::kAccumulate, n), {W(kIn0, n), R(kIn1, n)}},
      {"adamw_step",
       Shape(Op::kAdamWStep, n),
       {W(kIn0, n), R(kIn1, n), W(kIn2, n), W(kIn3, n)}},
      // The codes one byte a value; two scales a block.
      {"adamw8_step",
       Shape(Op::kAdamW8Step, moments),
       {W(kIn0, moments), R(kIn1, moments), Bytes(kIn2, moments),
        Bytes(kIn3, moments), W(kOut2, 2 * up::MomentBlocks(moments))}},
      // Position and tokens: the angle table is [S, d/2, 2].
      {"rope_fwd", Shape(Op::kRopeFwd, bs, hd, base), rope},
      {"rope_bwd", Shape(Op::kRopeBwd, bs, hd, base), rope},
      {"rope_fwd+table", Shape(Op::kRopeFwd, bs, hd, base),
       with(rope, R(kIn2, S * d))},
      {"rope_bwd+table", Shape(Op::kRopeBwd, bs, hd, base),
       with(rope, R(kIn2, S * d))},
      {"rope_table",
       Shape(Op::kRopeTable, up::PackWords(S, d), base),
       {W(kIn0, S * d)}},
      {"embed_fwd",
       Shape(Op::kEmbedFwd, tokens, up::PackWords(vocab, dim)),
       {R(kIn0, tokens), Frozen(kIn1, vocab * dim, sizeof(float)),
        W(kIn2, tokens * dim)}},
      // Cached attention.
      {"attn_fwd", Shape(Op::kAttnFwd, 0, bs, hd),
       with(attn_fwd, W(kOut0, pn))},
      {"segment_starts",
       Shape(Op::kSegmentStarts, bs, 7),
       {R(kIn0, t), W(kIn1, t)}},
      {"attn_fwd_seg", Shape(Op::kAttnFwdSeg, 0, packed),
       with(with(attn_fwd, W(kOut0, pn)), R(kOut2, t))},
      {"attn_dp",
       Shape(Op::kAttnDP, bs, hd),
       {R(kIn0, td), R(kIn1, td), W(kIn2, pn)}},
      {"attn_dv", Shape(Op::kAttnDV, bs, hd), attn_bwd},
      {"softmax_rows_bwd",
       Shape(Op::kSoftmaxRowsBwd, rc),
       {R(kIn0, nc), R(kIn1, nc), W(kIn2, nc)}},
      {"attn_dq", Shape(Op::kAttnDQ, bs, hd), attn_bwd},
      {"attn_dk", Shape(Op::kAttnDK, bs, hd), attn_bwd},
      // Tiled attention: the stats row replaces the cache; only dQ writes it.
      {"attn_fwd_tiled", Shape(Op::kAttnFwdTiled, 0, bs, hd),
       with(attn_fwd, W(kOut0, st))},
      {"attn_fwd_tiled_seg", Shape(Op::kAttnFwdTiledSeg, 0, packed),
       with(with(attn_fwd, W(kOut0, st)), R(kOut2, t))},
      {"attn_dq_tiled", Shape(Op::kAttnDQTiled, 0, 0, packed), tiled_bwd(true)},
      {"attn_dk_tiled", Shape(Op::kAttnDKTiled, 0, 0, packed),
       tiled_bwd(false)},
      {"attn_dv_tiled", Shape(Op::kAttnDVTiled, 0, 0, packed),
       tiled_bwd(false)},
  };
  return table;
}

/// A row's instruction with every operand laid out apart from the others,
/// and address spaces that end in a free tail wide enough for any of them.
struct PlacedRow {
  up::UpdateInstruction ins;
  uint64_t size[2] = {0, 0};  // the arena's, then the rodata's
  uint64_t free[2] = {0, 0};  // where each space's free tail starts
};

constexpr uint64_t kPlacementUnit = 16;

PlacedRow Place(const OperandRow& row) {
  const auto padded = [](uint64_t bytes) {
    return (bytes / kPlacementUnit + 2) * kPlacementUnit;
  };
  PlacedRow placed{row.shape};
  uint64_t widest = 0;
  for (const Operand& o : row.operands) {
    const uint64_t bytes = o.elems * o.elem_bytes;
    uint64_t& at = placed.free[o.rodata_only];
    WordOf(placed.ins, o.slot) =
        o.rodata_only ? up::MakeRodataRef(at) : up::MakeArenaRef(at);
    at += padded(bytes);
    widest = std::max(widest, bytes);
  }
  for (int space = 0; space < 2; ++space)
    placed.size[space] = placed.free[space] + padded(widest);
  return placed;
}

std::expected<void, std::string> Validate(const up::UpdateInstruction& ins,
                                          const PlacedRow& placed) {
  return ValidateInstruction(ins, placed.size[0], placed.size[1],
                             up::kSeeuVersion);
}

/// `placed`'s instruction with operand `o` at `offset` of the arena or the
/// rodata.
up::UpdateInstruction Moved(const PlacedRow& placed, const Operand& o,
                            bool rodata, uint64_t offset) {
  up::UpdateInstruction ins = placed.ins;
  WordOf(ins, o.slot) =
      rodata ? up::MakeRodataRef(offset) : up::MakeArenaRef(offset);
  return ins;
}

TEST(PlanValidator, EveryOperandOfEveryOpcodeIsBounded) {
  for (const OperandRow& row : OperandRows()) {
    const PlacedRow placed = Place(row);
    const std::string opcode =
        "(opcode " + std::to_string(row.shape.opcode) + ")";
    if (const auto r = Validate(placed.ins, placed); !r)
      ADD_FAILURE(std::string(row.name) + " was refused: " + r.error());
    for (const Operand& o : row.operands) {
      const std::string where =
          std::string(row.name) + ", operand word " + std::to_string(o.slot);
      const auto refused = [&](const up::UpdateInstruction& ins,
                               const char* what) {
        const auto r = Validate(ins, placed);
        if (r.has_value())
          ADD_FAILURE(where + ": " + what + " was accepted");
        else if (r.error().find(opcode) == std::string::npos)
          ADD_FAILURE(
              where + ": " + what +
              " was refused without naming the instruction: " + r.error());
      };
      const bool rodata = o.rodata_only;
      const uint64_t flush = placed.size[rodata] - o.elems * o.elem_bytes;
      if (const auto r = Validate(Moved(placed, o, rodata, flush), placed); !r)
        ADD_FAILURE(where + ": an extent ending with its space was refused: " +
                    r.error());
      refused(Moved(placed, o, rodata, flush + o.elem_bytes),
              "an extent one element past its space");
      if (o.write)
        refused(Moved(placed, o, true, placed.free[1]),
                "a written operand in rodata");
      if (o.rodata_only)
        refused(Moved(placed, o, false, placed.free[0]),
                "a rodata-only operand in the arena");
    }
  }
}

TEST(PlanValidator, EveryWrittenOperandLaidOverAnotherIsRefused) {
  // The kernels hold their pointers SEEML_RESTRICT, so a written range over
  // another operand of the same instruction is undefined behaviour inside
  // the bounds the test above proves. The validator ends each case with its
  // aliasing proof; until 2026-12-22 that proof could be deleted for twenty
  // opcode families and no suite failed (review 2026-12-21, S07-4): the
  // table moved each operand to the end of its space and into the other
  // space, never onto a sibling. One row per opcode form is enough here
  // too: each written operand is laid at the start of each other operand of
  // its address space, in turn.
  size_t pairs = 0;
  for (const OperandRow& row : OperandRows()) {
    const PlacedRow placed = Place(row);
    for (const Operand& written : row.operands) {
      if (!written.write) continue;
      for (const Operand& other : row.operands) {
        // A rodata-only operand is in the other address space: no write
        // reaches it (a written ref in rodata is the bounds test's row).
        if (&other == &written || other.rodata_only) continue;
        up::UpdateInstruction ins = placed.ins;
        const uint64_t over = WordOf(ins, other.slot);
        WordOf(ins, written.slot) = over;
        ++pairs;
        const std::string where =
            std::string(row.name) + ": written operand word " +
            std::to_string(written.slot) + " laid over operand word " +
            std::to_string(other.slot);
        const auto r = Validate(ins, placed);
        if (r.has_value())
          ADD_FAILURE(where + " was accepted");
        else if (r.error().find("alias a written range") == std::string::npos)
          ADD_FAILURE(where + " was refused for another reason: " + r.error());
      }
    }
  }
  // The table has rows with one operand only (kNop, kFill, kClipNorm,
  // kRopeTable): they contribute no pair, and that is all that may.
  EXPECT_GT(pairs, size_t{100});
}

TEST(PlanValidator, TheOperandTableCoversEveryOpcode) {
  // The validator's switch is held to the opcode enum by the compiler, so
  // the words it knows are the instruction set: each needs a row above, and
  // a row for a word it does not know is a row for nothing.
  std::vector<bool> has_row(size_t{1} << 16, false);
  for (const OperandRow& row : OperandRows()) has_row[row.shape.opcode] = true;
  for (uint32_t word = 0; word <= 0xFFFFu; ++word) {
    up::UpdateInstruction ins;
    ins.opcode = static_cast<uint16_t>(word);
    const auto r = ValidateInstruction(ins, kArena, kRodata, up::kSeeuVersion);
    const bool known =
        r.has_value() || r.error().find("unknown opcode") == std::string::npos;
    if (known != has_row[word])
      ADD_FAILURE("opcode " + std::to_string(word) +
                  (known ? " has no row in the operand table"
                         : " has a row but is not an opcode"));
  }
}

}  // namespace
