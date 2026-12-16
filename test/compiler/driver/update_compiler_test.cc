// =============================================================================
// UpdateCompiler tests: plan assembly (header contract, section layout,
// segmented arena binding, debug hooks), per-loss configuration, optimizer
// selection, and the compile-time error surface.
// =============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <fstream>
#include <optional>
#include <random>
#include <string>
#include <variant>
#include <vector>

#include "compiler/driver/statistics.h"
#include "compiler/driver/update_compiler.h"
#include "compiler/frontend/accountant/resource_analyzer.h"
#include "compiler/frontend/egressor/model_writer.h"
#include "compiler/frontend/ingressor/model_reader.h"
#include "runtime/executor/update_kernels.h"
#include "runtime/loader/plan_loader.h"
#include "runtime/pipeline/dataset.h"
#include "source/contract/split.h"
#include "source/identity/hash.h"
#include "source/language/dataset_format.h"
#include "source/plan/metadata.h"
#include "test/support/scoped_temp_dir.h"
#include "source/plan/update_types.h"
#include "source/parallel/parallel_for.h"
#include "source/language/model_format.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"

namespace {

using namespace seeml::update;
using seeml::testing::BaseConfig;
using seeml::testing::MakeMlp;
using seeml::testing::MakeTiedMlp;

constexpr int64_t kInDim = 6;
constexpr int64_t kHidden = 10;
constexpr int64_t kOutDim = 3;
constexpr int64_t kBatch = 4;

PlanHeader HeaderOf(const CompiledUpdate& compiled) {
  PlanHeader h;
  std::memcpy(&h, compiled.plan.data(), sizeof(h));
  return h;
}

std::vector<UpdateInstruction> TrainProgramOf(const CompiledUpdate& compiled) {
  const PlanHeader h = HeaderOf(compiled);
  std::vector<UpdateInstruction> instrs(h.train_instr_count);
  std::memcpy(instrs.data(), compiled.plan.data() + h.train_instr_offset,
              h.train_instr_count * sizeof(UpdateInstruction));
  return instrs;
}

std::vector<UpdateInstruction> EvalProgramOf(const CompiledUpdate& compiled) {
  const PlanHeader h = HeaderOf(compiled);
  std::vector<UpdateInstruction> instrs(h.eval_instr_count);
  std::memcpy(instrs.data(), compiled.plan.data() + h.eval_instr_offset,
              h.eval_instr_count * sizeof(UpdateInstruction));
  return instrs;
}

std::vector<UpdateInstruction> StepProgramOf(const CompiledUpdate& compiled) {
  const PlanHeader h = HeaderOf(compiled);
  std::vector<UpdateInstruction> instrs(h.step_instr_count);
  std::memcpy(instrs.data(), compiled.plan.data() + h.step_instr_offset,
              h.step_instr_count * sizeof(UpdateInstruction));
  return instrs;
}

size_t CountOpcode(const std::vector<UpdateInstruction>& instrs, OpCode oc) {
  size_t n = 0;
  for (const UpdateInstruction& ins : instrs)
    if (ins.opcode == static_cast<uint16_t>(oc)) ++n;
  return n;
}

TEST(UpdateCompiler, RopeBaseReachesForwardAndBackwardInstructions) {
  // SMF v5 attr1 → parser "base" attribute → autodiff copy → lowering
  // out[2] on both kRopeFwd and kRopeBwd. A Llama-3-class θ=500k must not
  // silently lower to 10000 anywhere in the train program.
  SmfModel model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 9);
  const float theta = 500000.0f;
  for (SmfOp& op : model.ops)
    if (op.kind == SmfOpKind::kRope) op.attr1 = std::bit_cast<uint32_t>(theta);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(8)).Compile(model));
  const auto instrs = TrainProgramOf(compiled);
  size_t fwd = 0, bwd = 0;
  for (const UpdateInstruction& ins : instrs) {
    const auto op = static_cast<OpCode>(ins.opcode);
    if (op != OpCode::kRopeFwd && op != OpCode::kRopeBwd) continue;
    (op == OpCode::kRopeFwd ? fwd : bwd)++;
    EXPECT_EQ(static_cast<uint32_t>(ins.out[2]),
              std::bit_cast<uint32_t>(theta));
  }
  EXPECT_EQ(fwd, 2u);
  EXPECT_GE(bwd, 1u);
}

TEST(UpdateCompiler, PlanHeaderContract) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 1);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(kBatch)).Compile(model));

  const PlanHeader h = HeaderOf(compiled);
  EXPECT_EQ(h.magic, kSeeuMagic);
  EXPECT_EQ(h.version, kSeeuPreInt8MomentsVersion);
  EXPECT_EQ(h.batch, static_cast<uint64_t>(kBatch));
  EXPECT_EQ(h.label_kind, 1u);  // softmax cross-entropy: class indices
  EXPECT_EQ(h.input_floats, static_cast<uint64_t>(kBatch * kInDim));
  EXPECT_EQ(h.label_bytes, kBatch * sizeof(int32_t));
  EXPECT_EQ(h.optimizer_kind, 1u);  // AdamW default

  // The memory contract is internally consistent.
  EXPECT_GT(h.arena_size, 0u);
  EXPECT_EQ(h.arena_size % 64, 0u);
  EXPECT_LE(h.persistent_size, h.arena_size);
  EXPECT_EQ(h.persist_init_size, h.persistent_size);
  EXPECT_EQ(h.train_instr_count, compiled.train_instruction_count);
  EXPECT_EQ(h.merge_instr_count, compiled.merge_instruction_count);
  EXPECT_GT(h.rodata_size, 0u);
  EXPECT_EQ(h.emit_count, compiled.adapters.size());

  // Every section lies inside the plan blob.
  EXPECT_LE(
      h.train_instr_offset + h.train_instr_count * sizeof(UpdateInstruction),
      compiled.plan.size());
  EXPECT_LE(h.rodata_offset + h.rodata_size, compiled.plan.size());
  EXPECT_LE(h.emit_table_offset + h.emit_count * sizeof(EmitEntry),
            compiled.plan.size());

  // I/O slots live in the mutable arena.
  EXPECT_FALSE(IsRodataRef(h.input_ref));
  EXPECT_FALSE(IsRodataRef(h.label_ref));
  EXPECT_FALSE(IsRodataRef(h.loss_ref));
}

TEST(UpdateCompiler, DebugHooksDescribeAdaptersAndParams) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 2);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(kBatch)).Compile(model));

  ASSERT_EQ(compiled.adapters.size(), 2u);
  ASSERT_EQ(compiled.params.size(), 4u);  // {A, B} x 2 layers

  for (const AdapterDebugInfo& a : compiled.adapters) {
    EXPECT_EQ(a.r, 4);
    EXPECT_NEAR(a.scale, 2.0f, 1e-6);
    EXPECT_TRUE(IsRodataRef(a.weight_rodata_ref));
    EXPECT_FALSE(IsRodataRef(a.a_ref));
    EXPECT_FALSE(IsRodataRef(a.b_ref));
    // Adapters live in the checkpointed persistent segment.
    EXPECT_LT(RefOffset(a.a_ref), compiled.persistent_size);
    EXPECT_LT(RefOffset(a.b_ref), compiled.persistent_size);
  }
  EXPECT_EQ(compiled.adapters[0].weight_name, "w1");
  EXPECT_EQ(compiled.adapters[1].weight_name, "w2");

  // Params are sorted by id and carry live gradient refs.
  for (size_t i = 1; i < compiled.params.size(); ++i)
    EXPECT_LT(compiled.params[i - 1].id, compiled.params[i].id);
  for (const ParamDebugInfo& p : compiled.params) {
    EXPECT_NE(p.param_ref, kNullRef);
    EXPECT_NE(p.grad_ref, kNullRef);
    EXPECT_GT(p.count, 0u);
  }

  // The SIR dump is a human-readable rendering of both programs.
  EXPECT_TRUE(compiled.sir_dump.empty());  // debug output is opt-in
  UpdateConfig dumping = BaseConfig(kBatch);
  dumping.dump_sir = true;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate dumped,
                       UpdateCompiler(dumping).Compile(model));
  EXPECT_TRUE(dumped.plan == compiled.plan);  // the dump changes no byte
  compiled = std::move(dumped);
  EXPECT_STR_CONTAINS(compiled.sir_dump, "sc_high.matmul");
  EXPECT_STR_CONTAINS(compiled.sir_dump, "merge program");
}

TEST(UpdateCompiler, CompilationIsDeterministic) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 3);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate a,
                       UpdateCompiler(BaseConfig(kBatch)).Compile(model));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate b,
                       UpdateCompiler(BaseConfig(kBatch)).Compile(model));
  EXPECT_TRUE(a.plan == b.plan);
}

TEST(UpdateCompiler, TiedWeightMaterializesOnce) {
  SmfModel model = MakeTiedMlp(4, 4);
  UpdateConfig config = BaseConfig(kBatch);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(model));

  // The tied tensor resolves to a single SIR value, and both consuming
  // MatMuls share ONE adapter pair: per-site pairs would train fine but
  // commit W + Δ_1 + Δ_2 to the single file range, polluting every site
  // with every other site's delta. One adapter -> one delta -> one emit
  // entry, and the committed weight is exactly the W + Δ every site
  // computed during training.
  const PlanHeader h = HeaderOf(compiled);
  ASSERT_EQ(compiled.adapters.size(), 1u);
  ASSERT_EQ(h.emit_count, 1u);
}

TEST(UpdateCompiler, MseLossUsesDenseLabels) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 5);
  UpdateConfig config = BaseConfig(kBatch);
  config.loss = LossKind::kMse;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(model));

  const PlanHeader h = HeaderOf(compiled);
  EXPECT_EQ(h.label_kind, 2u);
  EXPECT_EQ(h.label_bytes,
            static_cast<uint64_t>(kBatch * kOutDim) * sizeof(float));

  const auto instrs = TrainProgramOf(compiled);
  EXPECT_EQ(CountOpcode(instrs, OpCode::kMseFwd), 1u);
  EXPECT_EQ(CountOpcode(instrs, OpCode::kSoftmaxXEntFwd), 0u);
}

TEST(UpdateCompiler, DistillationRequiresAndUsesTeacher) {
  SmfModel student = MakeMlp(kInDim, kHidden, kOutDim, 6);
  SmfModel teacher = MakeMlp(kInDim, 14, kOutDim, 7);

  UpdateConfig config = BaseConfig(kBatch);
  config.loss = LossKind::kKLDistill;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(student),
                        "requires a teacher");

  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(student, &teacher));
  const PlanHeader h = HeaderOf(compiled);
  EXPECT_EQ(h.label_kind, 0u);  // the teacher provides the signal in-graph
  EXPECT_EQ(h.label_ref, kNullRef);

  const auto instrs = TrainProgramOf(compiled);
  EXPECT_EQ(CountOpcode(instrs, OpCode::kKLDistillFwd), 1u);
  // Teacher weights ride along frozen: no adapters on them.
  EXPECT_EQ(compiled.adapters.size(), 2u);

  // The objective is decided here: the plan carries T in the low word and
  // the Hinton T^2 scale in the high word of the temperature operand, on
  // both the forward and its VJP (#13).
  const auto bits = [](float f) {
    return uint64_t{std::bit_cast<uint32_t>(f)};
  };
  const float T = config.temperature;
  const uint64_t want = (bits(T * T) << 32) | bits(T);
  size_t fwd = 0, bwd = 0;
  for (const auto& ins : instrs) {
    if (ins.opcode == static_cast<uint16_t>(OpCode::kKLDistillFwd)) {
      EXPECT_EQ(ins.out[2], want);
      ++fwd;
    } else if (ins.opcode == static_cast<uint16_t>(OpCode::kKLDistillBwd)) {
      EXPECT_EQ(ins.out[1], want);
      ++bwd;
    }
  }
  EXPECT_EQ(fwd, 1u);
  EXPECT_EQ(bwd, 1u);
  EXPECT_TRUE(HeaderOf(compiled).version >= seeml::update::kSeeuKlScaleVersion);
}

TEST(UpdateCompiler, GradientAccumulationSplitsTheStream) {
  // G = 4: the train section becomes the grad program (forward, backward,
  // one fold per trainable into a persistent accumulator) and a step
  // section carries clip / step / zero; the seed is 1/G. G = 1 (the
  // default) is the classic one-batch program with no step section.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 51);
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.clip_norm = 1.0f;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate plain,
                       UpdateCompiler(config).Compile(model));
  config.grad_accum_steps = 4;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate accum,
                       UpdateCompiler(config).Compile(model));
  const PlanHeader hp = HeaderOf(plain), ha = HeaderOf(accum);
  EXPECT_EQ(hp.grad_accum_steps, 1u);
  EXPECT_EQ(hp.step_instr_count, 0u);
  EXPECT_EQ(ha.grad_accum_steps, 4u);
  EXPECT_GT(ha.step_instr_count, 0u);
  EXPECT_TRUE(ha.version >= kSeeuGradAccumVersion);
  const size_t trainables = 2 * accum.adapters.size();

  const auto grad = TrainProgramOf(accum);
  EXPECT_EQ(CountOpcode(grad, OpCode::kAccumulate), trainables);
  EXPECT_EQ(CountOpcode(grad, OpCode::kAdamWStep), 0u);
  EXPECT_EQ(CountOpcode(grad, OpCode::kClipNorm), 0u);
  EXPECT_EQ(CountOpcode(TrainProgramOf(plain), OpCode::kAccumulate), 0u);
  EXPECT_EQ(CountOpcode(TrainProgramOf(plain), OpCode::kAdamWStep), trainables);

  std::vector<UpdateInstruction> step(ha.step_instr_count);
  std::memcpy(step.data(), accum.plan.data() + ha.step_instr_offset,
              step.size() * sizeof(UpdateInstruction));
  // The clip rides the step (plan v12): no standalone pass over the
  // accumulator, its threshold in every step's out[1].
  EXPECT_EQ(CountOpcode(step, OpCode::kClipNorm), 0u);
  EXPECT_EQ(CountOpcode(step, OpCode::kAdamWStep), trainables);
  for (const auto& ins : step)
    if (ins.opcode == static_cast<uint16_t>(OpCode::kAdamWStep))
      EXPECT_EQ(std::bit_cast<float>(static_cast<uint32_t>(ins.out[1])), 1.0f);
  EXPECT_EQ(CountOpcode(step, OpCode::kFill), trainables);  // the zeroes
  EXPECT_EQ(CountOpcode(step, OpCode::kAccumulate), 0u);
  // The seed carries 1/G: exactly one fill of 0.25 in the grad program.
  size_t quarter_seeds = 0;
  for (const auto& ins : grad)
    if (ins.opcode == static_cast<uint16_t>(OpCode::kFill) &&
        std::bit_cast<float>(static_cast<uint32_t>(ins.in[1])) == 0.25f)
      ++quarter_seeds;
  EXPECT_EQ(quarter_seeds, 1u);
  // One extra grad-sized set in the persistent segment, activations
  // unchanged (the arena beyond it is the same micro-batch workspace).
  uint64_t grad_bytes = 0;  // each accumulator is a 64-byte-aligned slot
  for (const auto& p : accum.params) {
    grad_bytes += (p.count * sizeof(float) + 63) & ~uint64_t{63};
    EXPECT_NE(p.acc_ref, kNullRef);
  }
  for (const auto& p : plain.params) EXPECT_EQ(p.acc_ref, kNullRef);
  EXPECT_EQ(accum.persistent_size, plain.persistent_size + grad_bytes);
}

TEST(UpdateCompiler, GradientAccumulationSplitsAnSgdStream) {
  // SGD has no moments: per trainable the step program is step + zero with
  // the clip folded into the step (plan v12) — or, with fuse_clip off, the
  // v11 shape clip + step + zero — and the grad program's folds precede it.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 52);
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.kind = OptimizerKind::kSgd;
  config.optimizer.clip_norm = 0.5f;
  config.grad_accum_steps = 2;
  for (const bool fuse : {true, false}) {
    config.fuse_clip = fuse;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate c,
                         UpdateCompiler(config).Compile(model));
    const PlanHeader h = HeaderOf(c);
    const size_t trainables = 2 * c.adapters.size();
    std::vector<UpdateInstruction> step(h.step_instr_count);
    std::memcpy(step.data(), c.plan.data() + h.step_instr_offset,
                step.size() * sizeof(UpdateInstruction));
    EXPECT_EQ(step.size(), (fuse ? 2 : 3) * trainables);
    EXPECT_EQ(CountOpcode(step, OpCode::kClipNorm), fuse ? 0u : trainables);
    EXPECT_EQ(CountOpcode(step, OpCode::kSgdStep), trainables);
    EXPECT_EQ(CountOpcode(step, OpCode::kFill), trainables);
    EXPECT_EQ(static_cast<OpCode>(step[0].opcode),
              fuse ? OpCode::kSgdStep : OpCode::kClipNorm);
    for (const auto& ins : step)
      if (ins.opcode == static_cast<uint16_t>(OpCode::kSgdStep))
        EXPECT_EQ(ins.out[1],
                  fuse ? uint64_t{std::bit_cast<uint32_t>(0.5f)} : 0u);
    const auto grad = TrainProgramOf(c);
    EXPECT_EQ(CountOpcode(grad, OpCode::kAccumulate), trainables);
    EXPECT_EQ(CountOpcode(grad, OpCode::kSgdStep), 0u);
    EXPECT_EQ(CountOpcode(grad, OpCode::kClipNorm), 0u);
  }
}

TEST(UpdateCompiler, CertifiedBf16MarksOnlyTheFrozenGemmsOfTraining) {
  // --precision certified-bf16 (plan v18): kFlagRelaxed on every train /
  // step GEMM whose B is rodata (NN forward, NT dX), on nothing else, and
  // on no eval instruction; the f32 default emits no bit at all, so the
  // two plans differ only in those flags.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 53);
  for (int storage = 0; storage < 3; ++storage) {
    UpdateConfig exact = BaseConfig(kBatch);
    exact.quantize_base = storage == 1;
    exact.bf16_base = storage == 2;
    UpdateConfig relaxed = exact;
    relaxed.precision = Precision::kCertifiedBf16;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate a,
                         UpdateCompiler(exact).Compile(model));
    ASSERT_OK_AND_ASSIGN(CompiledUpdate b,
                         UpdateCompiler(relaxed).Compile(model));
    EXPECT_EQ(a.relaxed_gemms, 0u);
    const auto ta = TrainProgramOf(a), tb = TrainProgramOf(b);
    ASSERT_EQ(ta.size(), tb.size());
    uint64_t flagged = 0;
    for (size_t i = 0; i < ta.size(); ++i) {
      const auto op = static_cast<OpCode>(tb[i].opcode);
      const bool frozen =
          (op == OpCode::kGemmNN || op == OpCode::kGemmNT ||
           op == OpCode::kGemmNNQ8 || op == OpCode::kGemmNTQ8 ||
           op == OpCode::kGemmNNBF16 || op == OpCode::kGemmNTBF16) &&
          IsRodataRef(tb[i].in[1]);
      EXPECT_EQ((tb[i].flags & kFlagRelaxed) != 0, frozen);
      EXPECT_EQ(tb[i].flags & ~kFlagRelaxed, ta[i].flags);
      EXPECT_EQ(ta[i].flags & kFlagRelaxed, 0u);
      flagged += frozen;
    }
    // Every adapted weight: one forward, and one dX for all but the first.
    EXPECT_EQ(flagged, 2 * b.adapters.size() - 1);
    EXPECT_EQ(b.relaxed_gemms, flagged);
    for (const auto& ins : EvalProgramOf(b))
      EXPECT_EQ(ins.flags & kFlagRelaxed, 0u);
    EXPECT_EQ(HeaderOf(b).version, kSeeuPreInt8MomentsVersion);
    EXPECT_GE(kSeeuVersion, kSeeuRelaxedVersion);
  }
}

TEST(UpdateCompiler, CertifiedPrecisionAlsoMarksTheTiledAttentionOfTraining) {
  // Plan v20 (F3 #131): under --precision certified-bf16 the tiled
  // attention instructions of the train program carry kFlagRelaxed beside
  // the frozen-weight GEMMs — all four per attention op (forward, dQ, dK,
  // dV) — and the eval program's do not; the cached family has no relaxed
  // form, so a cached plan marks GEMMs only.
  const int64_t vocab = 16, dim = 8, heads = 2, seq = 8, ffn = 16, batch = 16;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 41);
  UpdateConfig tiled = BaseConfig(batch);
  tiled.attention = AttentionKind::kTiled;
  tiled.precision = Precision::kCertifiedBf16;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate t, UpdateCompiler(tiled).Compile(model));
  auto is_tiled = [](uint16_t opcode) {
    const auto op = static_cast<OpCode>(opcode);
    return op == OpCode::kAttnFwdTiled || op == OpCode::kAttnDQTiled ||
           op == OpCode::kAttnDKTiled || op == OpCode::kAttnDVTiled;
  };
  uint64_t tiled_train = 0, flagged_attention = 0;
  for (const auto& ins : TrainProgramOf(t)) {
    if (!is_tiled(ins.opcode)) continue;
    ++tiled_train;
    flagged_attention += (ins.flags & kFlagRelaxed) != 0;
  }
  EXPECT_GT(tiled_train, 0u);
  EXPECT_EQ(tiled_train % 4, 0u);
  EXPECT_EQ(flagged_attention, tiled_train);
  EXPECT_EQ(t.relaxed_attention, tiled_train);
  EXPECT_GT(t.relaxed_gemms, 0u);
  uint64_t tiled_eval = 0;
  for (const auto& ins : EvalProgramOf(t)) {
    tiled_eval += is_tiled(ins.opcode);
    EXPECT_EQ(ins.flags & kFlagRelaxed, 0u);
  }
  EXPECT_GT(tiled_eval, 0u);  // the eval forward is tiled too, and exact
  EXPECT_EQ(HeaderOf(t).version, kSeeuPreInt8MomentsVersion);
  EXPECT_GE(kSeeuVersion, kSeeuRelaxedAttentionVersion);
  UpdateConfig cached = tiled;
  cached.attention = AttentionKind::kCached;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate c, UpdateCompiler(cached).Compile(model));
  EXPECT_EQ(c.relaxed_attention, 0u);
  EXPECT_EQ(c.relaxed_gemms, t.relaxed_gemms);
  // f32 precision marks nothing, tiled or not.
  UpdateConfig exact = tiled;
  exact.precision = Precision::kF32;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate e, UpdateCompiler(exact).Compile(model));
  EXPECT_EQ(e.relaxed_attention, 0u);
  for (const auto& ins : TrainProgramOf(e))
    EXPECT_EQ(ins.flags & kFlagRelaxed, 0u);
}

TEST(UpdateCompiler, Bf16BaseHalvesRodataAndLowersTheWideningGemms) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 53);
  UpdateConfig f32 = BaseConfig(kBatch);
  UpdateConfig bf16 = BaseConfig(kBatch);
  bf16.bf16_base = true;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate a, UpdateCompiler(f32).Compile(model));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate b, UpdateCompiler(bf16).Compile(model));
  // Declared at v26, the version a plan without 8-bit moments is written
  // at (#192) — at least the one that introduced the widening opcodes.
  EXPECT_EQ(HeaderOf(b).version, kSeeuPreInt8MomentsVersion);
  EXPECT_GE(kSeeuVersion, kSeeuBf16Version);
  // Both matmul weights are adapted: a forward NN per weight, and a
  // backward NT (dX through the frozen weight) for every weight but the
  // first — nothing trainable sits before layer 1's input, so autodiff
  // prunes that adjoint.
  const auto instrs = TrainProgramOf(b);
  EXPECT_EQ(CountOpcode(instrs, OpCode::kGemmNNBF16), b.adapters.size());
  EXPECT_EQ(CountOpcode(instrs, OpCode::kGemmNTBF16), b.adapters.size() - 1);
  // The adapter GEMMs (X@A, t@B and their backward) stay f32: A and B are
  // trainable arena parameters, not frozen rodata.
  EXPECT_EQ(
      CountOpcode(instrs, OpCode::kGemmNN),
      CountOpcode(TrainProgramOf(a), OpCode::kGemmNN) - b.adapters.size());
  EXPECT_EQ(CountOpcode(instrs, OpCode::kGemmNNQ8), 0u);
  for (const auto& ad : b.adapters) {
    EXPECT_TRUE(ad.bf16);
    EXPECT_EQ(ad.quant_scale, 0.0f);
  }
  for (const auto& ad : a.adapters) EXPECT_FALSE(ad.bf16);
  // Weights halve; the biases stay f32 (they are AddBias operands, not
  // matmul weights), so rodata shrinks by exactly the weight bytes / 2.
  uint64_t weight_bytes = 0;
  for (const auto& ad : b.adapters)
    weight_bytes += static_cast<uint64_t>(ad.k * ad.m) * sizeof(float);
  EXPECT_LT(b.rodata_size, a.rodata_size);
  EXPECT_GE(a.rodata_size - b.rodata_size,
            weight_bytes / 2 - 64 * b.adapters.size());
  // One storage precision per weight.
  UpdateConfig both = BaseConfig(kBatch);
  both.bf16_base = true;
  both.quantize_base = true;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(both).Compile(model),
                        "mutually exclusive");
}

TEST(UpdateCompiler, RejectsTeacherShapeMismatch) {
  SmfModel student = MakeMlp(kInDim, kHidden, kOutDim, 8);
  UpdateConfig config = BaseConfig(kBatch);
  config.loss = LossKind::kKLDistill;

  SmfModel narrow_input = MakeMlp(kInDim + 2, kHidden, kOutDim, 9);
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(student, &narrow_input),
                        "teacher input dimensionality");

  SmfModel wrong_output = MakeMlp(kInDim, kHidden, kOutDim + 1, 10);
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(student, &wrong_output),
                        "teacher output dimensionality");
}

TEST(UpdateCompiler, CompositeLossCombinesBothTerms) {
  SmfModel student = MakeMlp(kInDim, kHidden, kOutDim, 11);
  SmfModel teacher = MakeMlp(kInDim, 14, kOutDim, 12);
  UpdateConfig config = BaseConfig(kBatch);
  config.loss = LossKind::kXEntPlusKL;
  config.distill_weight = 0.3f;

  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(student, &teacher));
  const PlanHeader h = HeaderOf(compiled);
  EXPECT_EQ(h.label_kind, 1u);  // the cross-entropy term still needs labels

  const auto instrs = TrainProgramOf(compiled);
  EXPECT_EQ(CountOpcode(instrs, OpCode::kSoftmaxXEntFwd), 1u);
  EXPECT_EQ(CountOpcode(instrs, OpCode::kKLDistillFwd), 1u);
}

TEST(UpdateCompiler, LoraSitesCostNoActivationSizedPassOfTheirOwn) {
  // E10 (#93). Per adapted matmul the program used to spend two
  // activation-sized elementwise passes forward (scale, add) and two
  // backward (the scale's VJP over dC, the fan-out add into dX). Now the
  // scale lives on the rank-r activation and both adds ride their GEMM.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 31);
  UpdateConfig config = BaseConfig(kBatch);  // rank 4, alpha 8
  UpdateConfig unfolded = config;
  unfolded.fuse_gemm_addend = false;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate folded,
                       UpdateCompiler(config).Compile(model));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate plain,
                       UpdateCompiler(unfolded).Compile(model));
  ASSERT_EQ(folded.adapters.size(), 2u);

  // No scale instruction is left in either program (F7 #138, plan v19):
  // alpha/r = 2 is the alpha of the three rank-r products at every site —
  // forward u = t@B (NN), backward dt = dC@B^T (NT) and dB = t^T@dC (TN).
  for (const CompiledUpdate* c : {&folded, &plain}) {
    EXPECT_EQ(CountOpcode(TrainProgramOf(*c), OpCode::kScale), 0u);
    size_t nn_alpha = 0, nt_alpha = 0, tn_alpha = 0;
    for (const UpdateInstruction& ins : TrainProgramOf(*c)) {
      if (ins.imm == 0) continue;
      const auto op = static_cast<OpCode>(ins.opcode);
      if (op != OpCode::kGemmNN && op != OpCode::kGemmNT &&
          op != OpCode::kGemmTN)
        continue;  // the norms' epsilon word
      EXPECT_EQ(GemmAlphaOf(ins.imm), 2.0f);
      if (op == OpCode::kGemmNN) ++nn_alpha;
      if (op == OpCode::kGemmNT) ++nt_alpha;
      if (op == OpCode::kGemmTN) ++tn_alpha;
    }
    EXPECT_EQ(nn_alpha, folded.adapters.size());
    EXPECT_EQ(nt_alpha, folded.adapters.size());
    EXPECT_EQ(tn_alpha, folded.adapters.size());
  }

  // Folded: one forward addend per site (C' = C + ts@B), and one backward
  // wherever dX is needed at all — the first layer's input takes no
  // gradient — each naming a real addend; no standalone add is left.
  size_t nn = 0, nt = 0;
  for (const UpdateInstruction& ins : TrainProgramOf(folded)) {
    if (!(ins.flags & kFlagGemmAddend)) continue;
    EXPECT_EQ(ins.flags, kFlagGemmAddend);
    EXPECT_NE(ins.in[3], kNullRef);
    if (ins.opcode == static_cast<uint16_t>(OpCode::kGemmNN)) ++nn;
    if (ins.opcode == static_cast<uint16_t>(OpCode::kGemmNT)) ++nt;
  }
  EXPECT_EQ(nn, 2u);
  EXPECT_EQ(nt, 1u);
  EXPECT_EQ(CountOpcode(TrainProgramOf(folded), OpCode::kAddEW), 0u);

  // Unfolded: the same sums as instructions of their own, and no flag.
  for (const UpdateInstruction& ins : TrainProgramOf(plain))
    EXPECT_EQ(ins.flags & kFlagGemmAddend, 0);
  EXPECT_EQ(CountOpcode(TrainProgramOf(plain), OpCode::kAddEW), 3u);
  EXPECT_EQ(HeaderOf(plain).train_instr_count,
            HeaderOf(folded).train_instr_count + 3);
  EXPECT_EQ(HeaderOf(plain).eval_instr_count,
            HeaderOf(folded).eval_instr_count + 2);
}

TEST(UpdateCompiler, PerColumnInt8ScalesKeepTheBulkOfAnOutlierWeight) {
  // E12 (#95): LLM projections carry |w| outliers 10-50x the bulk. Under a
  // per-tensor max-abs scale one outlier column sets the step for every
  // column, collapsing the bulk to a few int8 levels; per-column scales
  // (v17) give each column its own. Plant one column at 50x the bulk —
  // with raw mt19937_64 bits, never a distribution — compile, and read the
  // plan's own levels and scales back: the bulk's dequantization error
  // falls by well over 10x, while the outlier column's own error cannot
  // (its scale is the per-tensor one either way) and does not change.
  const int64_t in_dim = 64, hidden = 48, out_dim = 3;
  SmfModel model = MakeMlp(in_dim, hidden, out_dim, 57);
  SmfTensor* w = nullptr;
  for (SmfTensor& t : model.tensors)
    if (t.is_const && t.dims.size() == 2 && t.dims[0] == in_dim) w = &t;
  ASSERT_NE(w, nullptr);
  const size_t K = static_cast<size_t>(w->dims[0]);
  const size_t Mc = static_cast<size_t>(w->dims[1]);
  std::mt19937_64 bits(4242);
  auto unit = [&] {  // [-1, 1), exact in f32, portable
    return static_cast<float>(static_cast<double>(bits() >> 40) /
                                  static_cast<double>(1ull << 23) -
                              1.0);
  };
  std::vector<float> wf(K * Mc);
  const size_t outlier = 7;
  for (size_t k = 0; k < K; ++k)
    for (size_t m = 0; m < Mc; ++m)
      wf[k * Mc + m] = (m == outlier ? 50.0f : 1.0f) * 0.02f * unit();
  w->data = seeml::testing::AsPayload(wf);
  w->byte_size = wf.size() * sizeof(float);

  UpdateConfig config = BaseConfig(kBatch);
  config.quantize_base = true;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(model));
  uint64_t levels_ref = kNullRef;
  for (const auto& a : compiled.adapters)
    if (a.weight_name == w->name) levels_ref = a.weight_rodata_ref;
  ASSERT_NE(levels_ref, kNullRef);
  uint64_t scales_ref = kNullRef;
  for (const UpdateInstruction& ins : TrainProgramOf(compiled))
    if (ins.opcode == static_cast<uint16_t>(OpCode::kGemmNNQ8) &&
        ins.in[1] == levels_ref) {
      EXPECT_TRUE((ins.flags & kFlagQ8ColScale) != 0);
      scales_ref = ins.in[3];
    }
  ASSERT_TRUE(IsRodataRef(scales_ref));
  const PlanHeader h = HeaderOf(compiled);
  const uint8_t* rodata = compiled.plan.data() + h.rodata_offset;
  const auto* q =
      reinterpret_cast<const int8_t*>(rodata + RefOffset(levels_ref));
  const auto* cs =
      reinterpret_cast<const float*>(rodata + RefOffset(scales_ref));

  float tensor_max = 0.0f;
  for (float v : wf) tensor_max = std::max(tensor_max, std::fabs(v));
  const float per_tensor = tensor_max / 127.0f;
  double bulk_sq_col = 0.0, bulk_sq_ten = 0.0, bulk_abs_col = 0.0,
         bulk_abs_ten = 0.0, out_max_col = 0.0, out_max_ten = 0.0;
  for (size_t k = 0; k < K; ++k)
    for (size_t m = 0; m < Mc; ++m) {
      const float v = wf[k * Mc + m];
      const double e_col = std::fabs(q[k * Mc + m] * cs[m] - v);
      const float lvl = std::clamp(std::round(v / per_tensor), -127.0f, 127.0f);
      const double e_ten = std::fabs(lvl * per_tensor - v);
      if (m == outlier) {
        out_max_col = std::max(out_max_col, e_col);
        out_max_ten = std::max(out_max_ten, e_ten);
      } else {
        bulk_sq_col += e_col * e_col;
        bulk_sq_ten += e_ten * e_ten;
        bulk_abs_col += e_col;
        bulk_abs_ten += e_ten;
      }
    }
  const double rms_ratio = std::sqrt(bulk_sq_ten / bulk_sq_col);
  const double mean_ratio = bulk_abs_ten / bulk_abs_col;
  std::fprintf(stderr,
               "per-column int8: bulk RMS error down %.1fx, mean-abs %.1fx; "
               "outlier column max-abs %.3g vs %.3g\n",
               rms_ratio, mean_ratio, out_max_col, out_max_ten);
  EXPECT_GT(rms_ratio, 10.0);
  EXPECT_GT(mean_ratio, 10.0);
  EXPECT_EQ(cs[outlier], per_tensor);  // the outlier's scale is the tensor's
  EXPECT_NEAR(out_max_col, out_max_ten, 1e-9);
}

TEST(UpdateCompiler, NarrowWeightGemmsKeepTheirOwnInstruction) {
  // The addend exists for the f32 GEMMs only. At a LoRA site over an int8
  // or bf16 frozen weight the rank-r GEMM is the one that folds, so the
  // fold loses nothing — and the validator would refuse the other choice.
  for (const bool bf16 : {false, true}) {
    SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 32);
    UpdateConfig config = BaseConfig(kBatch);
    config.quantize_base = !bf16;
    config.bf16_base = bf16;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                         UpdateCompiler(config).Compile(model));
    size_t folded = 0;
    for (const UpdateInstruction& ins : TrainProgramOf(compiled)) {
      if (!(ins.flags & kFlagGemmAddend)) continue;
      ++folded;
      EXPECT_TRUE(ins.opcode == static_cast<uint16_t>(OpCode::kGemmNN) ||
                  ins.opcode == static_cast<uint16_t>(OpCode::kGemmNT));
      EXPECT_FALSE(IsRodataRef(ins.in[1]));  // the adapter, never the base
    }
    EXPECT_EQ(folded, 3u);
  }
}

TEST(UpdateCompiler, EpilogueFusionShrinksDistillPrograms) {
  // Under distillation the frozen teacher's GEMM -> AddBias -> activation
  // chains fuse into flagged GEMM epilogues; the orphaned ops are DCE'd, so
  // both the train and eval programs shrink and the arena loses their
  // transient slots. The same compile with fusion off is the reference.
  SmfModel student = MakeMlp(kInDim, kHidden, kOutDim, 31);
  SmfModel teacher = MakeMlp(kInDim, 14, kOutDim, 32);
  UpdateConfig config = BaseConfig(kBatch);
  config.loss = LossKind::kKLDistill;
  UpdateConfig unfused_config = config;
  unfused_config.fuse_epilogues = false;

  ASSERT_OK_AND_ASSIGN(CompiledUpdate fused,
                       UpdateCompiler(config).Compile(student, &teacher));
  ASSERT_OK_AND_ASSIGN(
      CompiledUpdate unfused,
      UpdateCompiler(unfused_config).Compile(student, &teacher));

  const PlanHeader fh = HeaderOf(fused);
  const PlanHeader uh = HeaderOf(unfused);
  EXPECT_LT(fh.train_instr_count, uh.train_instr_count);
  EXPECT_LT(fh.eval_instr_count, uh.eval_instr_count);
  // No arena-size assertion: fusion removes transient values, but first-fit
  // offsets are not monotone in the interval set (the fused GEMM's result
  // inherits the chain output's longer liveness), so the high-water mark
  // may move either way by a packing accident.

  // The fused stream carries epilogue flags on forward GEMMs; the unfused
  // stream carries none anywhere (flags == 0 was the pre-v5 invariant).
  // (The GEMM addend, v14, is a different pass's flag and rides both.)
  size_t flagged = 0;
  for (const UpdateInstruction& ins : TrainProgramOf(fused)) {
    EXPECT_EQ(ins.flags & static_cast<uint16_t>(~kKnownFlagsMask), 0);
    if ((ins.flags & kEpilogueFlagsMask) == 0) continue;
    ++flagged;
    EXPECT_EQ(ins.opcode, static_cast<uint16_t>(OpCode::kGemmNN));
  }
  EXPECT_GT(flagged, 0u);
  for (const UpdateInstruction& ins : TrainProgramOf(unfused))
    EXPECT_EQ(ins.flags & kEpilogueFlagsMask, 0);

  // The teacher's hidden layer fused bias+relu, its logits layer bias-only:
  // no teacher AddBias survives, and the student's (LoRA-interposed) ones
  // remain — 2 in the fused stream vs 4 unfused.
  EXPECT_EQ(CountOpcode(TrainProgramOf(fused), OpCode::kAddBias),
            CountOpcode(TrainProgramOf(unfused), OpCode::kAddBias) - 2);
}

TEST(UpdateCompiler, OptimizerSelectionShapesTheProgram) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 13);

  UpdateConfig adamw = BaseConfig(kBatch);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate with_adamw,
                       UpdateCompiler(adamw).Compile(model));
  EXPECT_EQ(CountOpcode(TrainProgramOf(with_adamw), OpCode::kAdamWStep), 4u);

  UpdateConfig sgd = BaseConfig(kBatch);
  sgd.optimizer.kind = OptimizerKind::kSgd;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate with_sgd,
                       UpdateCompiler(sgd).Compile(model));
  const auto sgd_instrs = TrainProgramOf(with_sgd);
  EXPECT_EQ(CountOpcode(sgd_instrs, OpCode::kSgdStep), 4u);
  EXPECT_EQ(CountOpcode(sgd_instrs, OpCode::kAdamWStep), 0u);
  // No AdamW moments: SGD's persistent segment holds only the adapters.
  EXPECT_LT(with_sgd.persistent_size, with_adamw.persistent_size);
  EXPECT_EQ(HeaderOf(with_sgd).optimizer_kind, 0u);

  UpdateConfig frozen = BaseConfig(kBatch);
  frozen.emit_optimizer = false;  // gradient-verification builds
  ASSERT_OK_AND_ASSIGN(CompiledUpdate no_opt,
                       UpdateCompiler(frozen).Compile(model));
  const auto no_opt_instrs = TrainProgramOf(no_opt);
  EXPECT_EQ(CountOpcode(no_opt_instrs, OpCode::kAdamWStep), 0u);
  EXPECT_EQ(CountOpcode(no_opt_instrs, OpCode::kSgdStep), 0u);
}

TEST(UpdateCompiler, HyperparametersReachThePlanHeader) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 14);
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.lr = 0.025f;
  config.optimizer.weight_decay = 0.005f;
  config.default_steps = 123;

  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(model));
  const PlanHeader h = HeaderOf(compiled);
  EXPECT_NEAR(h.lr, 0.025f, 1e-9);
  EXPECT_NEAR(h.weight_decay, 0.005f, 1e-9);
  EXPECT_EQ(h.default_steps, 123u);
}

TEST(UpdateCompiler, RegatesTheBudgetOnTheExactCompiledFootprint) {
  // The step-0 estimate is a lower bound blind to gradients, optimizer
  // state, and transients; the driver must re-prove the budget against the
  // bytes the runtime actually keeps resident — arena + plan blob.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 1);
  UpdateConfig config = BaseConfig(kBatch);
  // The gate alone: under `auto` a budget one byte short would turn
  // rematerialization on and shrink the arena into it (see the remat test).
  config.remat = RematKind::kOff;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(model));
  const uint64_t need = compiled.arena_size + compiled.plan.size();

  config.memory_budget_bytes = need;
  EXPECT_OK(UpdateCompiler(config).Compile(model));

  // One byte short of the real footprint: the early lower bound admits it,
  // the final gate must not.
  config.memory_budget_bytes = need - 1;
  const auto r = UpdateCompiler(config).Compile(model);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "cannot run locally");
}

TEST(UpdateCompiler, RejectsModelWithoutInputMetadata) {
  // Topology's reading of the input (S1 #147): the driver no longer reads
  // the tensor table ahead of it, so this is topology's diagnostic.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 15);
  model.input_name = "not_a_tensor";
  EXPECT_ERROR_CONTAINS(UpdateCompiler(BaseConfig(kBatch)).Compile(model),
                        "is not a tensor of the model with a shape");
}

TEST(UpdateCompiler, PropagatesGrafterFailure) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 16);
  UpdateConfig config = BaseConfig(kBatch);
  config.lora.target_filters = {"no_such_weight"};
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(model), "no eligible");
}

TEST(UpdateCompiler, ATargetThatNamesOnlyATiedHeadIsAnError) {
  // P7 (#96): the tied embedding / LM head is ineligible (the gather reads
  // the same tensor), so --targets emb cannot be honoured: a compile error
  // that says why, not a silently unmet filter. A filter naming nothing,
  // beside one that does match, is an error too.
  SmfModel tied = seeml::testing::MakeTiedTokenDecoder(8, 2, 4, 12, 3);
  UpdateConfig config = BaseConfig(8);
  config.lora.target_filters = {"emb"};
  auto r = UpdateCompiler(config).Compile(tied);
  ASSERT_FALSE(r.has_value());
  EXPECT_STR_CONTAINS(r.error(), "--targets 'emb'");
  EXPECT_STR_CONTAINS(r.error(), "tied embedding / LM head");
  config.lora.target_filters = {"wq", "no_such_weight"};
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(tied),
                        "--targets 'no_such_weight' matches no eligible");
  // Without a filter the tied model compiles, adapting everything else.
  config.lora.target_filters = {};
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(tied));
  for (const auto& a : compiled.adapters) EXPECT_NE(a.weight_name, "emb");
  EXPECT_FALSE(compiled.adapters.empty());
}

TEST(UpdateCompiler, PlanBytesAreThreadCountInvariant) {
  // Compilation parallelizes its byte-heavy passes (int8 quantization,
  // seeded randn init of the persistent image); the emitted plan must be
  // bit-identical at any pool width — same blob, same integrity hash.
  UpdateConfig config = BaseConfig(kBatch);
  config.quantize_base = true;  // exercise the parallel max-abs scan + pack

  seeml::update::SetParallelThreadCount(1);
  SmfModel model_a = MakeMlp(kInDim, kHidden, kOutDim, 17);
  auto serial = UpdateCompiler(config).Compile(model_a);
  seeml::update::SetParallelThreadCount(8);
  SmfModel model_b = MakeMlp(kInDim, kHidden, kOutDim, 17);
  auto wide = UpdateCompiler(config).Compile(model_b);
  seeml::update::SetParallelThreadCount(0);

  ASSERT_OK(serial);
  ASSERT_OK(wide);
  EXPECT_TRUE(serial->plan == wide->plan);
}

// --- Single weight residency (E2, #81) ---------------------------------------

TEST(UpdateCompiler, TheConsumingCompileIsTheSamePlanAndReleasesWhatItPacked) {
  // Every storage form, a teacher, and the student/teacher split: the
  // consuming overload must assemble the identical blob — it changes WHEN
  // payloads die, nothing else — and leave no packed payload resident.
  SmfModel student = MakeMlp(kInDim, kHidden, kOutDim, 71);
  SmfModel teacher = MakeMlp(kInDim, 2 * kHidden, kOutDim, 72);
  for (int storage = 0; storage < 3; ++storage) {
    UpdateConfig config = BaseConfig(kBatch);
    config.loss = LossKind::kXEntPlusKL;
    config.quantize_base = storage == 1;
    config.bf16_base = storage == 2;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate kept,
                         UpdateCompiler(config).Compile(student, &teacher));
    SmfModel s = student, t = teacher;
    const uint64_t hash = s.content_hash;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate consumed,
                         UpdateCompiler(config).Compile(std::move(s), &t));
    EXPECT_TRUE(kept.plan == consumed.plan);
    EXPECT_EQ(s.content_hash, hash);  // identity survives the release
    for (const SmfModel* m : {&s, &t}) {
      size_t released = 0;
      for (const SmfTensor& tensor : m->tensors) {
        if (!tensor.is_const) continue;
        EXPECT_GT(tensor.byte_size, 0u);  // metadata is kept
        if (tensor.data.empty()) ++released;
      }
      EXPECT_GT(released, 0u);
    }
    // The caller's originals were never touched.
    for (const SmfTensor& tensor : student.tensors)
      if (tensor.is_const) EXPECT_EQ(tensor.data.size(), tensor.byte_size);
  }
}

// --- The schedule triple is validated at compile time (E8, #91) ---------------

TEST(UpdateCompiler, RefusesSchedulesThatWouldMisbehaveSilently) {
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 91);
  auto compile = [&](auto&& edit) {
    UpdateConfig config = BaseConfig(kBatch);
    config.default_steps = 1000;
    edit(config);
    return UpdateCompiler(config).Compile(model);
  };
  auto cosine = [](UpdateConfig& c) {
    c.optimizer.lr_schedule = LrSchedule::kCosineWithWarmup;
  };
  EXPECT_ERROR_CONTAINS(compile([](UpdateConfig& c) { c.default_steps = 0; }),
                        "step budget must be positive");
  EXPECT_ERROR_CONTAINS(compile([&](UpdateConfig& c) {
    cosine(c);
    c.optimizer.warmup_steps = 1000;  // == the budget
  }),
                        "must be shorter than the step budget");
  EXPECT_ERROR_CONTAINS(
      compile([](UpdateConfig& c) { c.optimizer.warmup_steps = 10; }),
      "cosine schedule only");
  EXPECT_ERROR_CONTAINS(compile([&](UpdateConfig& c) {
    cosine(c);
    c.optimizer.min_lr_factor = 0.0f;
  }),
                        "learning rate of zero");
  ASSERT_OK_AND_ASSIGN(CompiledUpdate zero, compile([&](UpdateConfig& c) {
    cosine(c);
    c.optimizer.min_lr_factor = 0.0f;
    c.optimizer.allow_zero_lr = true;  // asked for twice
  }));
  EXPECT_EQ(HeaderOf(zero).min_lr_factor, 0.0f);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate normal, compile([&](UpdateConfig& c) {
    cosine(c);
    c.optimizer.warmup_steps = 999;
  }));
  EXPECT_EQ(HeaderOf(normal).min_lr_factor, 0.1f);  // the default floor
  // A constant-schedule plan records no floor: byte-identical to the plans
  // compiled before the default moved.
  ASSERT_OK_AND_ASSIGN(CompiledUpdate constant, compile([](UpdateConfig&) {}));
  EXPECT_EQ(HeaderOf(constant).min_lr_factor, 0.0f);
  EXPECT_EQ(HeaderOf(constant).warmup_steps, 0u);
}

TEST(UpdateCompiler, RematerializationShrinksTheArenaAndLeavesEvalAlone) {
  // Roadmap 2b (F5, #133). The forward activations the backward reads stay
  // resident across the whole forward; --remat on re-emits the cheap ones
  // (the norm outputs, silu(gate), the SwiGLU product) right before their
  // backward readers, so the binder frees the originals in the forward.
  // The train program grows by exactly those recomputes, the eval program
  // — the primal snapshot — is the same instruction sequence, and the
  // persistent segment is untouched.
  const int64_t vocab = 16, dim = 8, heads = 2, seq = 4, ffn = 16, batch = 16;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 41);
  UpdateConfig plain = BaseConfig(batch);
  plain.remat = RematKind::kOff;
  UpdateConfig remat = plain;
  remat.remat = RematKind::kOn;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate off,
                       UpdateCompiler(plain).Compile(model));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate on, UpdateCompiler(remat).Compile(model));

  EXPECT_FALSE(off.remat_applied);
  EXPECT_EQ(off.remat_recomputed_values, 0u);
  EXPECT_EQ(off.remat_bytes_saved, 0u);
  EXPECT_TRUE(on.remat_applied);
  EXPECT_GT(on.remat_recomputed_values, 0u);
  EXPECT_LT(on.arena_size, off.arena_size);
  EXPECT_EQ(on.remat_bytes_saved, off.arena_size - on.arena_size);
  EXPECT_EQ(on.persistent_size, off.persistent_size);
  EXPECT_EQ(on.io_size, off.io_size);
  EXPECT_LT(on.transient_size, off.transient_size);
  EXPECT_EQ(on.persistent_size + on.io_size + on.transient_size, on.arena_size);
  // Every recompute is one more train instruction, none of them a GEMM.
  const auto train_off = TrainProgramOf(off);
  const auto train_on = TrainProgramOf(on);
  EXPECT_GT(train_on.size(), train_off.size());
  for (OpCode gemm : {OpCode::kGemmNN, OpCode::kGemmNT, OpCode::kGemmTN,
                      OpCode::kGemmNNQ8, OpCode::kGemmNTQ8})
    EXPECT_EQ(CountOpcode(train_on, gemm), CountOpcode(train_off, gemm));
  // All three norms (the first one's input is the embedding gather, itself
  // recomputed for free from storage), silu(gate) and the SwiGLU product;
  // not the RoPE rotations (pre-rotation Q and K have no backward reader,
  // so recomputing them would only swap which tensor stays live).
  EXPECT_EQ(CountOpcode(train_on, OpCode::kRmsNormFwd),
            2 * CountOpcode(train_off, OpCode::kRmsNormFwd));
  EXPECT_EQ(CountOpcode(train_on, OpCode::kEmbedFwd),
            2 * CountOpcode(train_off, OpCode::kEmbedFwd));
  EXPECT_EQ(CountOpcode(train_on, OpCode::kRopeFwd),
            CountOpcode(train_off, OpCode::kRopeFwd));
  EXPECT_EQ(on.remat_recomputed_values, 8u);  // 3 x (y, rstd), silu, product
  EXPECT_EQ(on.merge_instruction_count, off.merge_instruction_count);
  // The eval program: the same opcodes, flags and immediates in the same
  // order (its transient refs move with the rescan, so not the same bytes).
  const auto eval_off = EvalProgramOf(off);
  const auto eval_on = EvalProgramOf(on);
  ASSERT_EQ(eval_on.size(), eval_off.size());
  for (size_t i = 0; i < eval_on.size(); ++i) {
    EXPECT_EQ(eval_on[i].opcode, eval_off[i].opcode);
    EXPECT_EQ(eval_on[i].flags, eval_off[i].flags);
    EXPECT_EQ(eval_on[i].imm, eval_off[i].imm);
  }

  // `auto` is the memory gate's decision: with the budget one byte short
  // of the plain footprint it recomputes, and the plan is the forced one
  // byte for byte; with room to spare it does not, and the plan is the
  // plain one.
  UpdateConfig automatic = plain;
  automatic.remat = RematKind::kAuto;
  automatic.memory_budget_bytes = off.arena_size + off.plan.size() - 1;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate squeezed,
                       UpdateCompiler(automatic).Compile(model));
  EXPECT_TRUE(squeezed.remat_applied);
  EXPECT_TRUE(squeezed.plan == on.plan);
  automatic.memory_budget_bytes = 2 * (off.arena_size + off.plan.size());
  ASSERT_OK_AND_ASSIGN(CompiledUpdate roomy,
                       UpdateCompiler(automatic).Compile(model));
  EXPECT_FALSE(roomy.remat_applied);
  EXPECT_TRUE(roomy.plan == off.plan);
  // With no budget configured, `auto` never consults the host's memory:
  // the plan is the plain one, byte for byte, on every machine.
  automatic.memory_budget_bytes = 0;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate unconfigured,
                       UpdateCompiler(automatic).Compile(model));
  EXPECT_FALSE(unconfigured.remat_applied);
  EXPECT_TRUE(unconfigured.plan == off.plan);
}

TEST(UpdateCompiler, AnAdapterOnlyPlanCarriesNoRodataAndReadsTheSourceModel) {
  // F6 (#134), plan v21: --adapter-only binds every frozen weight to its
  // f32 payload in the model file — a source ref, in the train program too
  // — and lays out no rodata, so the plan is the instructions, the
  // adapters' initial image and the emit table. Only for a model loaded
  // from a file, the f32 base and exact arithmetic; the driver names each
  // refusal.
  const int64_t vocab = 16, dim = 8, heads = 2, seq = 4, ffn = 16, batch = 16;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 41);
  UpdateConfig config = BaseConfig(batch);
  config.adapter_only = true;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(model),
                        "needs a model loaded from a file");
  seeml::testing::ScopedTempDir dir;
  const std::string path = dir.File("model.smf");
  ASSERT_OK(SaveSmf(path, model));
  ASSERT_OK_AND_ASSIGN(SmfModel saved, LoadSmf(path));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate plain,
                       UpdateCompiler(BaseConfig(batch)).Compile(saved));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate adapter,
                       UpdateCompiler(config).Compile(saved));
  const PlanHeader h = HeaderOf(adapter);
  EXPECT_EQ(h.version, kSeeuPreInt8MomentsVersion);
  EXPECT_EQ(h.rodata_size, 0u);
  EXPECT_EQ(adapter.rodata_size, 0u);
  EXPECT_GT(HeaderOf(plain).rodata_size, 0u);
  // No larger (both toy plans pad to a 16 KiB multiple); the bytes an
  // adapter-only package saves are the SmolLM measurement's claim.
  EXPECT_LE(adapter.plan.size(), plain.plan.size());
  EXPECT_TRUE(adapter.scores_shipped);
  // Every weight read in the train program is a source ref and nothing in
  // it is a rodata ref (an unused slot is kNullRef, whose top bit is not a
  // rodata ref); the validator, which admitted the plan, refuses a write
  // through a source ref in any program.
  size_t source_reads = 0;
  for (const UpdateInstruction& ins : TrainProgramOf(adapter))
    for (uint64_t ref : ins.in) {
      if (ref == kNullRef) continue;
      EXPECT_FALSE(IsRodataRef(ref));
      if (IsSourceRef(ref)) ++source_reads;
    }
  EXPECT_GT(source_reads, 0u);
  // The persistent segment is the plain plan's: the adapters are the same
  // values, initialized the same way.
  EXPECT_EQ(adapter.persistent_size, plain.persistent_size);
  // The narrow bases and the relaxed kernels are refused by name.
  config.quantize_base = true;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(saved), "narrow copies");
  config.quantize_base = false;
  config.bf16_base = true;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(saved), "narrow copies");
  config.bf16_base = false;
  config.precision = Precision::kCertifiedBf16;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(saved), "exact kernels");
  // A teacher's weights live in another file than the one the runtime
  // binds: refused by name, never bound to the student's bytes at the
  // teacher's offsets.
  config.precision = Precision::kF32;
  config.loss = LossKind::kKLDistill;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(saved, &saved),
                        "teacher");
}

TEST(UpdateCompiler, TheEvalProgramScoresThePlanByRequest) {
  // E12 scores the shipped f32 file for a narrow-base plan compiled from a
  // file; --validation-scores plan keeps the eval program on the plan's own
  // narrow copies — a proxy, for a device that cannot hold the file beside
  // the arena (F5 #133's 1.5B rung on 16 GB) — and the report says so. An
  // adapter-only plan has no weights of its own and refuses it.
  const int64_t vocab = 16, dim = 8, heads = 2, seq = 4, ffn = 16, batch = 16;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 41);
  seeml::testing::ScopedTempDir dir;
  const std::string path = dir.File("model.smf");
  ASSERT_OK(SaveSmf(path, model));
  ASSERT_OK_AND_ASSIGN(SmfModel saved, LoadSmf(path));
  UpdateConfig config = BaseConfig(batch);
  config.quantize_base = true;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate shipped,
                       UpdateCompiler(config).Compile(saved));
  EXPECT_TRUE(shipped.scores_shipped);
  config.eval_on_plan = true;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate proxy,
                       UpdateCompiler(config).Compile(saved));
  EXPECT_FALSE(proxy.scores_shipped);
  // The eval program of the proxy plan reads no source ref; the shipped
  // plan's does.
  auto source_reads = [](const CompiledUpdate& c) {
    const PlanHeader h = HeaderOf(c);
    size_t n = 0;
    for (uint64_t i = 0; i < h.eval_instr_count; ++i) {
      UpdateInstruction ins;
      std::memcpy(&ins, c.plan.data() + h.eval_instr_offset + i * sizeof(ins),
                  sizeof(ins));
      for (uint64_t ref : ins.in)
        if (ref != kNullRef && IsSourceRef(ref)) ++n;
    }
    return n;
  };
  EXPECT_GT(source_reads(shipped), 0u);
  EXPECT_EQ(source_reads(proxy), 0u);
  // The train programs are the same bytes: the request touches eval alone.
  const std::vector<UpdateInstruction> train_proxy = TrainProgramOf(proxy);
  const std::vector<UpdateInstruction> train_shipped = TrainProgramOf(shipped);
  ASSERT_EQ(train_proxy.size(), train_shipped.size());
  EXPECT_EQ(std::memcmp(train_proxy.data(), train_shipped.data(),
                        train_proxy.size() * sizeof(UpdateInstruction)),
            0);
  config.quantize_base = false;
  config.adapter_only = true;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(saved),
                        "no weights of its own");
}

TEST(UpdateCompiler, AttentionAutoDecidesAgainstAConfiguredBudgetOnly) {
  // F3 (#131) design item 3, by the rule --remat auto already follows: a
  // decision that changes the plan's bytes may weigh the footprint against
  // a CONFIGURED memory budget, never against the compiling host's memory,
  // so identical inputs compile identical plans on every machine. With no
  // budget the cache budget decides by itself.
  TrainingFootprint fp;
  fp.weight_bytes = 1000;
  fp.activation_bytes = 2000;
  fp.delta_bytes = 500;
  fp.probs_cache_bytes = 4000;
  fp.attention_stats_bytes = 100;
  UpdateConfig config = BaseConfig(kBatch);
  ASSERT_EQ(config.attention, AttentionKind::kAuto);
  config.memory_budget_bytes = 0;  // no budget: the caches fit their own
  EXPECT_EQ(DecideAttention(fp, config), AttentionKind::kCached);
  config.memory_budget_bytes = fp.total_bytes();  // exactly fits with them
  EXPECT_EQ(DecideAttention(fp, config), AttentionKind::kCached);
  config.memory_budget_bytes = fp.total_bytes() - 1;  // not with them
  EXPECT_EQ(DecideAttention(fp, config), AttentionKind::kTiled);
  config.memory_budget_bytes = 0;
  config.attention_cache_budget_bytes = fp.probs_cache_bytes - 1;
  EXPECT_EQ(DecideAttention(fp, config), AttentionKind::kTiled);
  config.attention_cache_budget_bytes = fp.probs_cache_bytes;
  EXPECT_EQ(DecideAttention(fp, config), AttentionKind::kCached);
  // The caches no backward reads (a teacher's) weigh with the rest: the
  // pass tiles on the sum.
  fp.unread_cache_bytes = 1;
  EXPECT_EQ(DecideAttention(fp, config), AttentionKind::kTiled);
  fp.unread_cache_bytes = 0;
  // A forced family is obeyed whatever the budgets say.
  config.memory_budget_bytes = 1;
  config.attention_cache_budget_bytes = 0;
  config.attention = AttentionKind::kCached;
  EXPECT_EQ(DecideAttention(fp, config), AttentionKind::kCached);
  config.memory_budget_bytes = 0;
  config.attention_cache_budget_bytes = 1ull << 40;
  config.attention = AttentionKind::kTiled;
  EXPECT_EQ(DecideAttention(fp, config), AttentionKind::kTiled);

  // Through the driver: with no budget and with one nothing could exceed,
  // the same plan byte for byte — the cached family, by the cache budget.
  // (S = 8: at S = 4 a probability row is exactly a stats row's width, so
  // the two families' footprints coincide and no budget tells them apart.)
  const int64_t vocab = 16, dim = 8, heads = 2, seq = 8, ffn = 16, batch = 16;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 41);
  UpdateConfig plain = BaseConfig(batch);
  plain.remat = RematKind::kOff;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate unbudgeted,
                       UpdateCompiler(plain).Compile(model));
  UpdateConfig roomy = plain;
  roomy.memory_budget_bytes = 1ull << 50;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate budgeted,
                       UpdateCompiler(roomy).Compile(model));
  EXPECT_FALSE(unbudgeted.attention_tiled);
  EXPECT_GT(unbudgeted.probs_cache_bytes, 0u);
  EXPECT_TRUE(unbudgeted.plan == budgeted.plan);

  // The step-0 gate's refusal names its remedy: the caches kept by force
  // under a budget the tiled family would have fit.
  TrainingFootprint est = EstimateTrainingFootprint(model, batch);
  est.delta_bytes = EstimateLoraDeltaBytes(model, plain.lora.target_filters);
  ASSERT_GT(est.probs_cache_bytes, est.attention_stats_bytes);
  UpdateConfig forced = plain;
  forced.attention = AttentionKind::kCached;
  forced.memory_budget_bytes = est.total_bytes() - 1;
  const auto refused = UpdateCompiler(forced).Compile(model);
  ASSERT_FALSE(refused.has_value());
  EXPECT_STR_CONTAINS(refused.error(), "too big to train locally");
  EXPECT_STR_CONTAINS(refused.error(), "--attention tiled would fit");
  // `auto` under the same budget tiles instead of refusing at this gate;
  // what it may still meet is the final gate on the exact arena, whose
  // refusal reads differently.
  UpdateConfig automatic = plain;
  automatic.memory_budget_bytes = est.total_bytes() - 1;
  const auto tiled = UpdateCompiler(automatic).Compile(model);
  if (tiled.has_value())
    EXPECT_TRUE(tiled->attention_tiled);
  else
    EXPECT_STR_CONTAINS(tiled.error(), "cannot run locally");
}

TEST(UpdateCompiler, TopologyRefusesWhatTheReviewFoundMissing) {
  // S1 #147: the cross-input checks that had no home while shape checks ran
  // inside the build loop — each a compile-time refusal naming the rule.
  // F06: the teacher's `t::` namespace is reserved.
  {
    SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 21);
    for (SmfTensor& t : model.tensors)
      if (t.name == "w1") t.name = "t::w1";
    for (SmfOp& op : model.ops)
      for (std::string& in : op.inputs)
        if (in == "w1") in = "t::w1";
    EXPECT_ERROR_CONTAINS(UpdateCompiler(BaseConfig(kBatch)).Compile(model),
                          "reserved namespace 't::'");
  }
  // F68: the output's rows are the batch — a MatMul over a constant LHS
  // has its own row count, and the loss would read labels past the slot.
  {
    SmfModel model;
    model.input_name = "x";
    model.output_name = "logits";
    model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
    model.tensors.push_back(
        {.name = "c",
         .dims = {5, 4},
         .is_const = true,
         .data = seeml::testing::AsPayload(std::vector<float>(20, 0.5f))});
    model.tensors.back().byte_size = 80;
    model.tensors.push_back(
        {.name = "w",
         .dims = {4, 3},
         .is_const = true,
         .data = seeml::testing::AsPayload(std::vector<float>(12, 0.25f))});
    model.tensors.back().byte_size = 48;
    model.ops.push_back({SmfOpKind::kMatMul, "mm", {"c", "w"}, "logits"});
    EXPECT_ERROR_CONTAINS(UpdateCompiler(BaseConfig(kBatch)).Compile(model),
                          "has 5 rows, but the compiled batch is 4");
  }
  // N19: a token model's labels are next-token classes; MSE has no
  // dataset that could satisfy its contract.
  {
    SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, 4, 16, 41);
    UpdateConfig config = BaseConfig(16);
    config.loss = LossKind::kMse;
    EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(model),
                          "--loss mse needs dense f32 labels");
  }
  // F02: a sequential teacher must agree on seq_len — the causal mask and
  // the rotary positions follow each model's own declaration.
  {
    SmfModel student = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 9);
    SmfModel teacher = seeml::testing::MakeTinyDecoder(8, 2, 2, 12, 3, 10);
    UpdateConfig config = BaseConfig(4);
    config.loss = LossKind::kKLDistill;
    EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(student, &teacher),
                          "teacher seq_len 2 disagrees with the student's 4");
  }
}

TEST(UpdateCompiler, TheTokenizerSectionMustMatchTheEmbeddingAndTheHead) {
  // S1 / S2: an SMF v7 tokenizer section's vocabulary is the id space the
  // corpus carries — the embedding table's rows and the head's width.
  const int64_t vocab = 16, dim = 8, heads = 2, seq = 4, ffn = 16, batch = 16;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 41);
  auto section_with_vocab = [](uint32_t v) {
    // The SMTK head alone (kSmtkHeadBytes): magic, version 1, kind 1,
    // pre-tokenizer 1, flags 0, vocab, 0 merges, 0 special, -1 x 4, no
    // template. Topology reads the head; the encoder is not instantiated.
    std::vector<uint8_t> b;
    auto u32 = [&](uint32_t x) {
      for (int i = 0; i < 4; ++i) b.push_back((x >> (8 * i)) & 0xFF);
    };
    u32(0x4B544D53);
    u32(1);
    u32(1);
    u32(1);
    u32(0);
    u32(v);
    u32(0);
    u32(0);
    u32(0xFFFFFFFFu);
    u32(0xFFFFFFFFu);
    u32(0xFFFFFFFFu);
    u32(0xFFFFFFFFu);
    u32(0);
    return b;
  };
  model.tokenizer = section_with_vocab(16);
  auto bound = UpdateCompiler(BaseConfig(batch)).Compile(model);
  ASSERT_OK(bound);
  // The plan is bound to the section: its header carries the hash the
  // corpus must name (v22), and a model without a section binds to none.
  EXPECT_EQ(HeaderOf(*bound).tokenizer_hash, model.TokenizerHash());
  EXPECT_NE(HeaderOf(*bound).tokenizer_hash, 0u);
  model.tokenizer.clear();
  auto unbound = UpdateCompiler(BaseConfig(batch)).Compile(model);
  ASSERT_OK(unbound);
  EXPECT_EQ(HeaderOf(*unbound).tokenizer_hash, 0u);
  model.tokenizer = section_with_vocab(17);
  EXPECT_ERROR_CONTAINS(UpdateCompiler(BaseConfig(batch)).Compile(model),
                        "vocabulary (17 tokens) is not the embedding table's "
                        "rows (16)");
  SmfModel mlp = MakeMlp(kInDim, kHidden, kOutDim, 3);
  mlp.tokenizer = section_with_vocab(static_cast<uint32_t>(kOutDim));
  EXPECT_ERROR_CONTAINS(UpdateCompiler(BaseConfig(kBatch)).Compile(mlp),
                        "takes feature rows, not token ids");
  // A head shorter than the fixed 13 words is refused as truncated (the
  // constant used to say 12, admitting a head without its template length).
  model.tokenizer = section_with_vocab(16);
  model.tokenizer.resize(50);
  EXPECT_ERROR_CONTAINS(UpdateCompiler(BaseConfig(batch)).Compile(model),
                        "truncated head");
  model.tokenizer = section_with_vocab(16);
  model.tokenizer[4] = 2;  // the version word
  EXPECT_ERROR_CONTAINS(UpdateCompiler(BaseConfig(batch)).Compile(model),
                        "unsupported version 2");
  // A teacher reads the student's token ids: one carrying another section
  // (same vocabulary, other bytes) is refused; the student's own, or none,
  // is admitted.
  model.tokenizer = section_with_vocab(16);
  SmfModel teacher =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 42);
  UpdateConfig kl = BaseConfig(batch);
  kl.loss = LossKind::kKLDistill;
  teacher.tokenizer = section_with_vocab(16);
  teacher.tokenizer[32] = 0;  // eos_id -1 -> 0: another section, same vocab
  EXPECT_ERROR_CONTAINS(UpdateCompiler(kl).Compile(model, &teacher),
                        "tokenizer hash mismatch");
  teacher.tokenizer = section_with_vocab(16);
  EXPECT_OK(UpdateCompiler(kl).Compile(model, &teacher));
  teacher.tokenizer.clear();
  EXPECT_OK(UpdateCompiler(kl).Compile(model, &teacher));
}

TEST(UpdateCompiler, TheDataPathPinsThePlanToTheCanonicalCorpus) {
  // S2 #148: --data runs the vendored stages with the model's own section,
  // writes the canonical corpus, pins the plan to it by hash and fills the
  // corpus rows; a given SDS is held to the model and pinned as is.
  seeml::testing::ScopedTempDir dir;
  auto write = [&](const std::string& name, const std::string& bytes) {
    const std::string path = dir.File(name);
    std::ofstream f(path, std::ios::binary);
    f << bytes;
    return path;
  };
  // A byte vocabulary (id = byte) with one special EOS token (id 256).
  auto section = [] {
    std::vector<uint8_t> b;
    auto u32 = [&](uint32_t v) {
      for (int i = 0; i < 4; ++i) b.push_back((v >> (8 * i)) & 0xFF);
    };
    u32(0x4B544D53);
    u32(1);
    u32(1);
    u32(2);
    u32(0);
    u32(257);
    u32(0);
    u32(1);
    u32(256);
    u32(0xFFFFFFFFu);
    u32(0xFFFFFFFFu);
    u32(0xFFFFFFFFu);
    u32(0);
    for (int v = 0; v < 256; ++v) {
      b.push_back(1);
      b.push_back(0);
      b.push_back(static_cast<uint8_t>(v));
    }
    const std::string eos = "<eos>";
    b.push_back(static_cast<uint8_t>(eos.size()));
    b.push_back(0);
    b.insert(b.end(), eos.begin(), eos.end());
    u32(256);
    return b;
  }();
  const int64_t vocab = 257, dim = 8, heads = 2, seq = 4, ffn = 16, batch = 16;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 43);
  model.tokenizer = section;
  // 40 bytes, one document: 8 windows of 5 ids, no remainder.
  const std::string text =
      "abcdefghij"
      "klmnopqrst"
      "uvwxyz0123"
      "456789ABCD";
  UpdateConfig cfg = BaseConfig(batch);
  cfg.default_steps = 8;
  cfg.data_path = write("corpus.txt", text);
  auto compiled = UpdateCompiler(cfg).Compile(model);
  ASSERT_OK(compiled);
  const PlanHeader h = HeaderOf(*compiled);
  EXPECT_NE(h.data_flags & kDataFlagCorpusPinned, 0u);
  EXPECT_FALSE(compiled->corpus_from_sds);
  EXPECT_EQ(compiled->corpus_sds.size(), 64u + 8 * 5 * 4);
  EXPECT_EQ(h.corpus_hash, ContentHash64(compiled->corpus_sds.data(),
                                         compiled->corpus_sds.size()));
  EXPECT_EQ(h.tokenizer_hash, model.TokenizerHash());
  EXPECT_STR_CONTAINS(compiled->corpus_manifest, "\"windows\": 8");
  const std::string screen = compiled->screens.frontend.Json(0);
  EXPECT_STR_CONTAINS(screen, "\"corpus_tokens\": 40");
  EXPECT_STR_CONTAINS(screen, "\"corpus_distinct_ids\": \"40 of 257\"");
  EXPECT_STR_CONTAINS(screen, "\"corpus_targets\": \"32 of 32\"");
  // batch 16 rows = 4 sequences per step; 8 records: 2 batches per epoch,
  // 8 steps cover 4 epochs.
  EXPECT_STR_CONTAINS(screen, "\"batches_per_epoch\": 2");
  EXPECT_STR_CONTAINS(screen, "\"epochs_covered\": 4");
  bool data_phase = false;
  for (const auto& t : compiled->pass_timings) data_phase |= t.name == "data";
  EXPECT_TRUE(data_phase);

  // The same corpus given as an SDS: pinned to the same hash, nothing to
  // write; and the pin differs from a plan compiled without data.
  const std::string sds_path = write(
      "corpus.sds",
      std::string(compiled->corpus_sds.begin(), compiled->corpus_sds.end()));
  cfg.data_path = sds_path;
  auto again = UpdateCompiler(cfg).Compile(model);
  ASSERT_OK(again);
  EXPECT_TRUE(again->corpus_from_sds);
  EXPECT_EQ(HeaderOf(*again).corpus_hash, h.corpus_hash);
  cfg.data_path.clear();
  auto plain = UpdateCompiler(cfg).Compile(model);
  ASSERT_OK(plain);
  EXPECT_EQ(HeaderOf(*plain).corpus_hash, 0u);
  EXPECT_EQ(HeaderOf(*plain).data_flags & kDataFlagCorpusPinned, 0u);

  // The compiled split (S3 #149): two compiles of the same corpus and seed
  // name the same held-out set; the header carries seed, fraction and the
  // indices' hash; a split without a corpus is refused.
  cfg.data_path = sds_path;
  cfg.val_frac = 0.25f;
  cfg.split_seed = 3;
  auto split_a = UpdateCompiler(cfg).Compile(model);
  auto split_b = UpdateCompiler(cfg).Compile(model);
  ASSERT_OK(split_a);
  ASSERT_OK(split_b);
  const PlanHeader hs = HeaderOf(*split_a);
  EXPECT_NE(hs.data_flags & kDataFlagSplit, 0u);
  EXPECT_EQ(hs.split_seed, 3u);
  EXPECT_EQ(hs.val_frac_bits, ValFracBits(0.25f));
  EXPECT_EQ(hs.val_split_hash, SplitHash(HeldOutIndices(8, 3, 0.25f)));
  EXPECT_EQ(hs.val_split_hash, HeaderOf(*split_b).val_split_hash);
  EXPECT_EQ(split_a->plan, split_b->plan);
  EXPECT_STR_CONTAINS(
      split_a->screens.frontend.Json(0),
      "\"validation\": \"2 of 8 records held out, seed 3, split ");
  // The epoch rows count the 6 training records: 1.5 batches per epoch,
  // 8 steps x 4 sequences / 6 records = 5.333 epochs (not the 2 / 4 of the
  // whole corpus).
  EXPECT_STR_CONTAINS(split_a->screens.frontend.Json(0),
                      "\"batches_per_epoch\": 1.5");
  EXPECT_STR_CONTAINS(split_a->screens.frontend.Json(0),
                      "\"epochs_covered\": 5.333");
  cfg.split_seed = 4;
  auto split_c = UpdateCompiler(cfg).Compile(model);
  ASSERT_OK(split_c);
  EXPECT_NE(HeaderOf(*split_c).val_split_hash, hs.val_split_hash);
  cfg.data_path.clear();
  EXPECT_ERROR_CONTAINS(UpdateCompiler(cfg).Compile(model), "needs the corpus");
  cfg.data_path = sds_path;
  cfg.val_frac = 1.5f;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(cfg).Compile(model),
                        "val_frac must lie");
  cfg.val_frac = 0.0f;
  cfg.split_seed = 0;

  // Refusals, by name.
  cfg.data_path = write("corpus.csv", text);
  EXPECT_ERROR_CONTAINS(UpdateCompiler(cfg).Compile(model),
                        "unknown data format");
  cfg.data_path = write("corpus.txt", text);
  SmfModel sectionless = model;
  sectionless.tokenizer.clear();
  EXPECT_ERROR_CONTAINS(UpdateCompiler(cfg).Compile(sectionless),
                        "carries no tokenizer section");
  UpdateConfig mlp_cfg = BaseConfig(kBatch);
  mlp_cfg.data_path = cfg.data_path;
  EXPECT_ERROR_CONTAINS(
      UpdateCompiler(mlp_cfg).Compile(MakeMlp(kInDim, kHidden, kOutDim, 3)),
      "a feature model takes no raw text");
  // An SDS encoded by another tokenizer, and one carrying a loss mask.
  std::vector<int32_t> ids(8 * 5, 1);
  auto foreign = seeml::update_rt::Dataset::FromTokens(ids, 8, seq, {}, 0x999);
  ASSERT_OK(foreign);
  ASSERT_OK(foreign->SaveToFile(dir.File("foreign.sds")));
  cfg.data_path = dir.File("foreign.sds");
  EXPECT_ERROR_CONTAINS(UpdateCompiler(cfg).Compile(model),
                        "another tokenizer");
  std::vector<uint8_t> mask(8 * 4, 1);
  auto masked = seeml::update_rt::Dataset::FromTokens(ids, 8, seq, mask,
                                                      model.TokenizerHash());
  ASSERT_OK(masked);
  ASSERT_OK(masked->SaveToFile(dir.File("masked.sds")));
  cfg.data_path = dir.File("masked.sds");
  // A masked corpus compiles the masked cross-entropy (S3 #149): the flag
  // in the header, opcodes 51 / 52 in place of 11 / 12 in every program,
  // and the loss objective is the cross-entropy alone.
  auto masked_plan = UpdateCompiler(cfg).Compile(model);
  ASSERT_OK(masked_plan);
  EXPECT_NE(HeaderOf(*masked_plan).data_flags & kDataFlagMaskedLoss, 0u);
  {
    const auto all = TrainProgramOf(*masked_plan);
    EXPECT_EQ(CountOpcode(all, OpCode::kSoftmaxXEntFwd), 0u);
    EXPECT_EQ(CountOpcode(all, OpCode::kSoftmaxXEntBwd), 0u);
    EXPECT_GT(CountOpcode(all, OpCode::kSoftmaxXEntMaskedFwd), 0u);
    EXPECT_GT(CountOpcode(all, OpCode::kSoftmaxXEntMaskedBwd), 0u);
  }
  EXPECT_STR_CONTAINS(masked_plan->screens.frontend.Json(0),
                      "\"corpus_targets\": \"32 of 32\"");
  // The mask is the cross-entropy's alone: a feature model under MSE (which
  // topology admits) with --masked-loss is refused by the driver.
  UpdateConfig mse_masked = BaseConfig(kBatch);
  mse_masked.masked_loss = true;
  mse_masked.loss = LossKind::kMse;
  EXPECT_ERROR_CONTAINS(
      UpdateCompiler(mse_masked).Compile(MakeMlp(kInDim, kHidden, kOutDim, 3)),
      "cross-entropy alone");
  // --masked-loss without data: the flag and the masked opcodes, no pin.
  UpdateConfig flagged_cfg = cfg;
  flagged_cfg.data_path.clear();
  flagged_cfg.masked_loss = true;
  auto flagged = UpdateCompiler(flagged_cfg).Compile(model);
  ASSERT_OK(flagged);
  EXPECT_NE(HeaderOf(*flagged).data_flags & kDataFlagMaskedLoss, 0u);
  EXPECT_EQ(HeaderOf(*flagged).data_flags & kDataFlagCorpusPinned, 0u);
  // A record wider than the model's seq_len, and an id past the table.
  auto wide = seeml::update_rt::Dataset::FromTokens(
      std::vector<int32_t>(8 * 6, 1), 8, seq + 1);
  ASSERT_OK(wide);
  ASSERT_OK(wide->SaveToFile(dir.File("wide.sds")));
  cfg.data_path = dir.File("wide.sds");
  EXPECT_ERROR_CONTAINS(UpdateCompiler(cfg).Compile(model), "-token records");
  ids[7] = 257;
  auto oob = seeml::update_rt::Dataset::FromTokens(ids, 8, seq);
  ASSERT_OK(oob);
  ASSERT_OK(oob->SaveToFile(dir.File("oob.sds")));
  cfg.data_path = dir.File("oob.sds");
  EXPECT_ERROR(UpdateCompiler(cfg).Compile(model));

  // --masked-loss over a corpus that carries no mask would pin the plan to
  // the one corpus the device must refuse: a compile-time refusal.
  UpdateConfig masked_plain = cfg;
  masked_plain.data_path = sds_path;
  masked_plain.masked_loss = true;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(masked_plain).Compile(model),
                        "would refuse its own corpus");
  // ... and on a feature model no corpus could carry one at all.
  UpdateConfig masked_feature = BaseConfig(kBatch);
  masked_feature.masked_loss = true;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(masked_feature)
                            .Compile(MakeMlp(kInDim, kHidden, kOutDim, 3)),
                        "token models alone");

  // A feature model takes its corpus as a pre-tokenized .sds (feature
  // rows), pinned by the file's hash like a token corpus; the labels the
  // corpus carries are held to the labels the loss stages, and the device's
  // own feeder rule runs over the finished header before the plan ships.
  auto rows = seeml::testing::MakeClassificationData(16, kInDim, 7);
  ASSERT_OK(rows);
  ASSERT_OK(rows->SaveToFile(dir.File("rows.sds")));
  UpdateConfig feature_cfg = BaseConfig(kBatch);
  feature_cfg.data_path = dir.File("rows.sds");
  auto pinned =
      UpdateCompiler(feature_cfg).Compile(MakeMlp(kInDim, kHidden, kOutDim, 3));
  ASSERT_OK(pinned);
  {
    std::ifstream f(dir.File("rows.sds"), std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
    EXPECT_NE(HeaderOf(*pinned).corpus_hash, 0u);
    EXPECT_EQ(HeaderOf(*pinned).corpus_hash,
              ContentHash64(reinterpret_cast<const uint8_t*>(bytes.data()),
                            bytes.size()));
    EXPECT_NE(HeaderOf(*pinned).data_flags & kDataFlagCorpusPinned, 0u);
  }
  feature_cfg.loss = LossKind::kMse;  // dense targets over class labels
  EXPECT_ERROR_CONTAINS(
      UpdateCompiler(feature_cfg).Compile(MakeMlp(kInDim, kHidden, kOutDim, 3)),
      "carries class-index labels, but the loss stages dense f32 labels");
  auto dense = seeml::testing::MakeRegressionData(16, kInDim, kOutDim + 1, 7);
  ASSERT_OK(dense);
  ASSERT_OK(dense->SaveToFile(dir.File("dense.sds")));
  feature_cfg.data_path = dir.File("dense.sds");
  EXPECT_ERROR_CONTAINS(
      UpdateCompiler(feature_cfg).Compile(MakeMlp(kInDim, kHidden, kOutDim, 3)),
      "dense labels are 4 wide; the model's output is 3");
  auto unlabeled = seeml::testing::MakeUnlabeledData(16, kInDim, 7);
  ASSERT_OK(unlabeled);
  ASSERT_OK(unlabeled->SaveToFile(dir.File("unlabeled.sds")));
  feature_cfg.loss = LossKind::kSoftmaxXEnt;
  feature_cfg.data_path = dir.File("unlabeled.sds");
  EXPECT_ERROR_CONTAINS(
      UpdateCompiler(feature_cfg).Compile(MakeMlp(kInDim, kHidden, kOutDim, 3)),
      "carries no labels, but the loss stages class-index labels");
}

/// A [rows, dim] embedding table named `name`.
SmfTensor EmbeddingTable(const std::string& name, int64_t rows, int64_t dim) {
  SmfTensor t{.name = name, .dims = {rows, dim}, .is_const = true};
  t.data = seeml::testing::AsPayload(seeml::testing::RandnVector(
      static_cast<size_t>(rows * dim), /*seed=*/5, 0.5f));
  t.byte_size = t.data.size();
  return t;
}

/// The tiny token decoder (head `classes` wide) whose table `emb` has
/// `rows` rows and, when `second_rows` is not zero, with a second table
/// `emb2` gathered from the same ids and added to the first.
SmfModel TokenDecoderWithTables(int64_t classes, int64_t rows,
                                int64_t second_rows) {
  const int64_t dim = 8;
  SmfModel m = seeml::testing::MakeTinyTokenDecoder(classes, dim, /*heads=*/2,
                                                    /*seq=*/4, /*ffn=*/16, 41);
  for (SmfTensor& t : m.tensors)
    if (t.name == "emb") t = EmbeddingTable("emb", rows, dim);
  if (second_rows == 0) return m;
  m.tensors.push_back(EmbeddingTable("emb2", second_rows, dim));
  for (size_t i = 1; i < m.ops.size(); ++i)
    for (std::string& in : m.ops[i].inputs)
      if (in == "e") in = "e_sum";
  m.ops.insert(m.ops.begin() + 1,
               {{SmfOpKind::kEmbedding, "embed2", {"x", "emb2"}, "e2"},
                {SmfOpKind::kAdd, "embed_sum", {"e", "e2"}, "e_sum"}});
  return m;
}

TEST(UpdateCompiler, TokenIdsAreHeldBelowTheNarrowestTableOfThePlan) {
  // The device bounds a token id by the narrowest embedding table any
  // program of the plan gathers from (and the narrowest softmax); a corpus
  // the compiler pins must pass that bound, or it pins one no run accepts.
  const int64_t classes = 50, narrow = 10, seq = 4, batch = 16;
  seeml::testing::ScopedTempDir dir;
  auto corpus = [&](const char* name, int32_t ids_below) -> std::string {
    std::vector<int32_t> ids(8 * (seq + 1));
    for (size_t i = 0; i < ids.size(); ++i)
      ids[i] = static_cast<int32_t>((42 + 7 * i) % ids_below);
    auto ds = seeml::update_rt::Dataset::FromTokens(ids, 8, seq, {}, 0);
    if (!ds || !ds->SaveToFile(dir.File(name))) return "/nonexistent.sds";
    return dir.File(name);
  };
  const std::string wide = corpus("wide.sds", classes);  // id 42 first
  const std::string low = corpus("low.sds", narrow);
  const SmfModel one_table = TokenDecoderWithTables(classes, classes, 0);
  const SmfModel small_first = TokenDecoderWithTables(classes, narrow, classes);
  const SmfModel small_last = TokenDecoderWithTables(classes, classes, narrow);
  SmfModel small_teacher = TokenDecoderWithTables(classes, narrow, 0);
  UpdateConfig cfg = BaseConfig(batch);
  UpdateConfig distill = cfg;
  distill.loss = LossKind::kKLDistill;

  // Ids up to the head's width: fine for one full table, refused for a
  // narrower table wherever the op list names it, the teacher's included.
  cfg.data_path = distill.data_path = wide;
  EXPECT_OK(UpdateCompiler(cfg).Compile(one_table));
  for (const auto& [model, table] :
       {std::pair{&small_first, "emb"}, std::pair{&small_last, "emb2"}}) {
    const auto refused = UpdateCompiler(cfg).Compile(*model);
    ASSERT_FALSE(refused.has_value());
    EXPECT_STR_CONTAINS(refused.error(),
                        "Corpus: Dataset: token id 42 at position 0 outside "
                        "[0, 10): the narrowest the ids index is embedding "
                        "table '" +
                            std::string(table) + "' [10 rows]");
  }
  EXPECT_ERROR_CONTAINS(
      UpdateCompiler(distill).Compile(one_table, &small_teacher),
      "outside [0, 10): the narrowest the ids index is the teacher's "
      "embedding table 'emb' [10 rows]");
  // The head, when it is the narrowest, is named the same way.
  EXPECT_ERROR_CONTAINS(
      UpdateCompiler(cfg).Compile(TokenDecoderWithTables(narrow, classes, 0)),
      "outside [0, 10): the narrowest the ids index is the head [10 classes]");

  // Ids every table holds compile, and the bound the device reads off the
  // plan's instructions is the one the corpus was held to.
  cfg.data_path = distill.data_path = low;
  for (const SmfModel* model : {&one_table, &small_first, &small_last}) {
    ASSERT_OK_AND_ASSIGN(CompiledUpdate c, UpdateCompiler(cfg).Compile(*model));
    ASSERT_OK_AND_ASSIGN(
        seeml::update_rt::DecodedPlan decoded,
        seeml::update_rt::DecodePlan(c.plan.data(), c.plan.size()));
    EXPECT_EQ(decoded.vocab_bound,
              model == &one_table ? uint64_t{50} : uint64_t{10});
  }
  ASSERT_OK_AND_ASSIGN(CompiledUpdate taught, UpdateCompiler(distill).Compile(
                                                  one_table, &small_teacher));
  ASSERT_OK_AND_ASSIGN(
      seeml::update_rt::DecodedPlan decoded,
      seeml::update_rt::DecodePlan(taught.plan.data(), taught.plan.size()));
  EXPECT_EQ(decoded.vocab_bound, 10u);
  // Without a corpus there is nothing to hold: a narrower teacher compiles.
  distill.data_path.clear();
  EXPECT_OK(UpdateCompiler(distill).Compile(one_table, &small_teacher));
}

/// A byte vocabulary (id = byte) with one special EOS token, `<eos>` (id
/// 256): the tokenizer section the corpus tests below compile raw text by.
std::vector<uint8_t> ByteEosSection() {
  std::vector<uint8_t> b;
  auto u32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((v >> (8 * i)) & 0xFF);
  };
  for (uint32_t v : {0x4B544D53u, 1u, 1u, 2u, 0u, 257u, 0u, 1u, 256u,
                     0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u})
    u32(v);
  for (int v = 0; v < 256; ++v) {
    b.push_back(1);
    b.push_back(0);
    b.push_back(static_cast<uint8_t>(v));
  }
  const std::string eos = "<eos>";
  b.push_back(static_cast<uint8_t>(eos.size()));
  b.push_back(0);
  b.insert(b.end(), eos.begin(), eos.end());
  u32(256);
  return b;
}

/// The records of a token SDS (v2 or v3, unmasked), each as its bytes.
std::vector<std::string> RecordsOf(const std::vector<uint8_t>& sds) {
  uint32_t version = 0;
  uint64_t n = 0, seq = 0;
  std::memcpy(&version, sds.data() + 4, 4);
  std::memcpy(&n, sds.data() + 8, 8);
  std::memcpy(&seq, sds.data() + 16, 8);
  const size_t head = version >= 3 ? 64 : 40, width = (seq + 1) * 4;
  std::vector<std::string> out;
  for (uint64_t r = 0; r < n; ++r)
    out.emplace_back(
        reinterpret_cast<const char*>(sds.data()) + head + r * width, width);
  return out;
}

TEST(UpdateCompiler, NoHeldOutRecordOfRawTextHasATwinInTraining) {
  // #222 (S2 / S3): every raw-text kind is sanitized, and a window equal to
  // one already kept is dropped before the split — so the held-out records
  // of a compiled split have no byte-identical twin among the training
  // records, checked here on the compiled corpus itself.
  seeml::testing::ScopedTempDir dir;
  auto write = [&](const std::string& name, const std::string& bytes) {
    const std::string path = dir.File(name);
    std::ofstream f(path, std::ios::binary);
    f << bytes;
    return path;
  };
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(257, 8, 2, 4, 16, 43);
  model.tokenizer = ByteEosSection();
  UpdateConfig cfg = BaseConfig(16);
  cfg.default_steps = 8;
  cfg.val_frac = 0.25f;
  std::string line_txt, spaces_jsonl;
  for (int i = 0; i < 10; ++i) line_txt += "the cat sat on the mat.\n";
  for (int k = 0; k < 10; ++k)
    spaces_jsonl += "{\"text\": \"the cat sat on the mat." +
                    std::string(static_cast<size_t>(k), ' ') + "\"}\n";
  for (const auto& [name, text] :
       {std::pair<std::string, std::string>{"line.txt", line_txt},
        {"spaces.jsonl", spaces_jsonl}}) {
    cfg.data_path = write(name, text);
    ASSERT_OK_AND_ASSIGN(CompiledUpdate c, UpdateCompiler(cfg).Compile(model));
    const std::vector<std::string> records = RecordsOf(c.corpus_sds);
    const std::vector<uint64_t> held =
        HeldOutIndices(records.size(), cfg.split_seed, cfg.val_frac);
    ASSERT_TRUE(!held.empty());
    uint64_t twins = 0;
    for (const uint64_t h : held)
      for (uint64_t t = 0; t < records.size(); ++t)
        if (!std::binary_search(held.begin(), held.end(), t) &&
            records[t] == records[h]) {
          ++twins;
          break;
        }
    EXPECT_EQ(twins, 0u);
    EXPECT_EQ(c.corpus_held_out_twins, 0u);
    // The drop is counted: in the manifest, and on the default screen.
    EXPECT_STR_CONTAINS(c.corpus_manifest, "\"dropped_duplicate_windows\": ");
    EXPECT_TRUE(c.corpus_manifest.find("\"dropped_duplicate_windows\": 0,") ==
                std::string::npos);
    const std::string console = RenderCompileScreens(c.screens, false);
    EXPECT_STR_CONTAINS(console, "duplicate windows");
    EXPECT_STR_CONTAINS(console, "held-out twins");
    EXPECT_STR_CONTAINS(c.screens.frontend.Json(0), "\"validation_twins\": 0");
  }

  // A dirty .txt compiles to the clean one's corpus, the three counts in
  // the manifest and on the default screen; the clean one shows no row.
  cfg.val_frac = 0.0f;
  const std::string clean =
      "the quick brown fox jumps over the lazy dog; a stitch in time.\n";
  const std::string dirty =
      clean.substr(0, 10) + "\x01" + clean.substr(10, 20) + "\xe2\x80\xae" +
      clean.substr(30, 20) + "\xff\xfe" + clean.substr(50);
  cfg.data_path = write("clean.txt", clean);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate c_clean,
                       UpdateCompiler(cfg).Compile(model));
  cfg.data_path = write("dirty.txt", dirty);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate c_dirty,
                       UpdateCompiler(cfg).Compile(model));
  EXPECT_TRUE(c_dirty.corpus_sds == c_clean.corpus_sds);
  EXPECT_EQ(HeaderOf(c_dirty).corpus_hash, HeaderOf(c_clean).corpus_hash);
  EXPECT_STR_CONTAINS(c_dirty.corpus_manifest, "\"invalid_utf8_bytes\": 2,");
  EXPECT_STR_CONTAINS(c_dirty.corpus_manifest, "\"control_chars\": 1,");
  EXPECT_STR_CONTAINS(c_dirty.corpus_manifest, "\"bidi_controls\": 1,");
  EXPECT_STR_CONTAINS(RenderCompileScreens(c_dirty.screens, false),
                      "2 invalid UTF-8 byte(s), 1 control char(s), 1 bidi "
                      "control(s) removed");
  EXPECT_TRUE(std::string(RenderCompileScreens(c_clean.screens, true))
                  .find("sanitized") == std::string::npos);

  // All duplicates: one record survives (no refusal for want of a complete
  // window), and a split of one record is refused by name.
  cfg.data_path = write("same.txt", std::string(40, 'a'));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate c_same,
                       UpdateCompiler(cfg).Compile(model));
  EXPECT_EQ(RecordsOf(c_same.corpus_sds).size(), 1u);
  EXPECT_STR_CONTAINS(c_same.corpus_manifest,
                      "\"dropped_duplicate_windows\": 7,");
  cfg.val_frac = 0.25f;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(cfg).Compile(model),
                        "a held-out split needs at least two records");
}

TEST(UpdateCompiler, AGivenSdsWithTwinsCompilesUnmodifiedAndStatesThem) {
  // #222: a given SDS is pinned by its hash and never rewritten; under a
  // compiled split the held-out records with a byte-identical twin in
  // training are counted — a stated fact on the screen and in the result
  // the report carries, not a refusal.
  seeml::testing::ScopedTempDir dir;
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(257, 8, 2, 4, 16, 43);
  model.tokenizer = ByteEosSection();
  // 8 records of 5 ids: A, B, C, D each twice.
  std::vector<int32_t> ids;
  for (int r = 0; r < 8; ++r)
    for (int j = 0; j < 5; ++j) ids.push_back(10 * (r % 4) + j);
  std::vector<uint8_t> sds;
  WriteSdsTokenCorpus([&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    sds.insert(sds.end(), b, b + n);
  }, 8, 4, model.TokenizerHash(), false, ids.data(), nullptr);
  const std::string path = dir.File("twins.sds");
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(sds.data()),
            static_cast<std::streamsize>(sds.size()));
  }
  UpdateConfig cfg = BaseConfig(16);
  cfg.default_steps = 8;
  cfg.data_path = path;
  cfg.val_frac = 0.25f;
  cfg.split_seed = 3;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate c, UpdateCompiler(cfg).Compile(model));
  EXPECT_TRUE(c.corpus_from_sds);
  EXPECT_TRUE(c.corpus_sds.empty());  // nothing to write: the file as given
  EXPECT_EQ(HeaderOf(c).corpus_hash, ContentHash64(sds.data(), sds.size()));
  {
    std::ifstream f(path, std::ios::binary);
    const std::string after((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
    EXPECT_TRUE(after == std::string(reinterpret_cast<const char*>(sds.data()),
                                     sds.size()));
  }
  // Seed 3 holds out records 3 and 4 (D and A); their twins, 7 and 0,
  // train.
  const std::vector<uint64_t> held = HeldOutIndices(8, 3, 0.25f);
  ASSERT_EQ(held.size(), 2u);
  EXPECT_EQ(held[0], 3u);
  EXPECT_EQ(held[1], 4u);
  EXPECT_EQ(c.corpus_held_out_twins, 2u);
  EXPECT_STR_CONTAINS(c.screens.frontend.Json(0), "\"validation_twins\": 2");
  EXPECT_STR_CONTAINS(RenderCompileScreens(c.screens, false), "held-out twins");
  // No duplicate-window row for a given SDS: nothing is dropped from it.
  EXPECT_TRUE(std::string(RenderCompileScreens(c.screens, true))
                  .find("duplicate windows") == std::string::npos);
}

TEST(UpdateCompiler, TheAdapterScaleIsTheRecipesChoice) {
  // S5 #151: lora_scaling picks s = alpha / r (LoRA's own, the default) or
  // rank-stabilized s = alpha / sqrt(r). The default is untouched; the
  // other is a different plan with a different resolved recipe; at rank 1
  // the two scales are the same number and so the same program.
  LoRASpec spec;
  spec.rank = 8;
  spec.alpha = 16.0f;
  EXPECT_EQ(spec.Scale(), 2.0f);
  spec.scaling = LoraScaling::kAlphaOverSqrtRank;
  EXPECT_EQ(spec.Scale(), 16.0f / std::sqrt(8.0f));
  spec.rank = 4;
  EXPECT_EQ(spec.Scale(), 8.0f);

  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 3);
  UpdateConfig config = BaseConfig(kBatch);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate plain,
                       UpdateCompiler(config).Compile(model));
  UpdateConfig rs = config;
  rs.lora.scaling = LoraScaling::kAlphaOverSqrtRank;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate stabilized,
                       UpdateCompiler(rs).Compile(model));
  EXPECT_NE(plain.recipe_hash, stabilized.recipe_hash);
  EXPECT_NE(HeaderOf(plain).plan_hash, HeaderOf(stabilized).plan_hash);
  EXPECT_EQ(plain.train_instruction_count, stabilized.train_instruction_count);
  // The rule reaches the program, not only the recipe (whose hash alone
  // moves the plan hash): rank 4, alpha 8 is s = 2 under alpha / r and
  // s = 4 under alpha / sqrt(r) — the alpha of each adapter's three
  // products (t@B, dC@B^T, t^T@dC) and the grafted adapter's own scale.
  for (const auto& [c, s] :
       {std::pair{&plain, 2.0f}, std::pair{&stabilized, 4.0f}}) {
    size_t alphas = 0;
    for (const UpdateInstruction& ins : TrainProgramOf(*c)) {
      const auto op = static_cast<OpCode>(ins.opcode);
      if (ins.imm == 0 || (op != OpCode::kGemmNN && op != OpCode::kGemmNT &&
                           op != OpCode::kGemmTN))
        continue;
      EXPECT_EQ(GemmAlphaOf(ins.imm), s);
      ++alphas;
    }
    EXPECT_EQ(alphas, 3 * c->adapters.size());
    for (const AdapterDebugInfo& a : c->adapters) EXPECT_EQ(a.scale, s);
  }

  UpdateConfig one = config;
  one.lora.rank = 1;
  UpdateConfig one_rs = one;
  one_rs.lora.scaling = LoraScaling::kAlphaOverSqrtRank;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate a, UpdateCompiler(one).Compile(model));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate b, UpdateCompiler(one_rs).Compile(model));
  EXPECT_NE(a.recipe_hash, b.recipe_hash);  // the recipe still says which
  const PlanHeader ha = HeaderOf(a), hb = HeaderOf(b);
  ASSERT_EQ(ha.train_instr_count, hb.train_instr_count);
  EXPECT_EQ(std::memcmp(a.plan.data() + ha.train_instr_offset,
                        b.plan.data() + hb.train_instr_offset,
                        ha.train_instr_count * sizeof(UpdateInstruction)),
            0);
}

TEST(UpdateCompiler, TheSegmentMaskFindsDocumentsByTheTokenizersEos) {
  // #191: with segment_mask the train and eval programs compute the starts
  // once, before the first attention forward, and every cached forward is
  // the masked one; the EOS id is the tokenizer section's. Refused without
  // a section naming an EOS, and for the tiled family (step 2).
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, 8, 16, 41);
  auto head = [](int32_t eos) {
    std::vector<uint8_t> b;
    auto u32 = [&](uint32_t x) {
      for (int i = 0; i < 4; ++i) b.push_back((x >> (8 * i)) & 0xFF);
    };
    for (uint32_t x :
         {0x4B544D53u, 1u, 1u, 1u, 0u, 16u, 0u, 0u, static_cast<uint32_t>(eos),
          0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u})
      u32(x);
    return b;
  };
  UpdateConfig config = BaseConfig(16);
  config.segment_mask = SegmentMaskKind::kOn;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(model),
                        "names no EOS id");
  model.tokenizer = head(-1);
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(model),
                        "names no EOS id");
  model.tokenizer = head(5);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate c, UpdateCompiler(config).Compile(model));
  for (const auto& program : {TrainProgramOf(c), EvalProgramOf(c)}) {
    size_t starts_at = program.size(), first_attn = program.size(), seg = 0;
    for (size_t i = 0; i < program.size(); ++i) {
      const auto op = static_cast<OpCode>(program[i].opcode);
      if (op == OpCode::kSegmentStarts) {
        EXPECT_EQ(starts_at, program.size());  // once
        starts_at = i;
        EXPECT_EQ(program[i].out[1], 5u);
      }
      if (op == OpCode::kAttnFwdSeg) {
        ++seg;
        if (first_attn == program.size()) first_attn = i;
      }
      EXPECT_TRUE(op != OpCode::kAttnFwd);
    }
    EXPECT_TRUE(starts_at < first_attn);
    EXPECT_TRUE(seg > 0);
  }
  // The tiled family (step 2, plan v26): the same shape — the starts once,
  // every tiled forward the masked one — and the backward opcodes are the
  // unmasked plan's own, which read each row's start from the stats row.
  UpdateConfig tiled = config;
  tiled.attention = AttentionKind::kTiled;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate t, UpdateCompiler(tiled).Compile(model));
  UpdateConfig tiled_plain = BaseConfig(16);
  tiled_plain.attention = AttentionKind::kTiled;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate tu,
                       UpdateCompiler(tiled_plain).Compile(model));
  for (const auto& program : {TrainProgramOf(t), EvalProgramOf(t)}) {
    EXPECT_EQ(CountOpcode(program, OpCode::kSegmentStarts), 1u);
    EXPECT_EQ(CountOpcode(program, OpCode::kAttnFwdTiled), 0u);
    EXPECT_EQ(CountOpcode(program, OpCode::kAttnFwdSeg), 0u);
  }
  EXPECT_EQ(CountOpcode(TrainProgramOf(t), OpCode::kAttnFwdTiledSeg),
            CountOpcode(TrainProgramOf(tu), OpCode::kAttnFwdTiled));
  EXPECT_TRUE(CountOpcode(TrainProgramOf(t), OpCode::kAttnFwdTiledSeg) > 0);
  for (OpCode back :
       {OpCode::kAttnDQTiled, OpCode::kAttnDKTiled, OpCode::kAttnDVTiled})
    EXPECT_EQ(CountOpcode(TrainProgramOf(t), back),
              CountOpcode(TrainProgramOf(tu), back));
  EXPECT_EQ(HeaderOf(t).version, seeml::update::kSeeuPreInt8MomentsVersion);
  // Off by default: the plan is the unmasked one.
  UpdateConfig plain = BaseConfig(16);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate u, UpdateCompiler(plain).Compile(model));
  for (const UpdateInstruction& ins : TrainProgramOf(u))
    EXPECT_TRUE(static_cast<OpCode>(ins.opcode) != OpCode::kSegmentStarts);
  // Every cached forward of the unmasked plan is a masked one here.
  EXPECT_EQ(CountOpcode(TrainProgramOf(c), OpCode::kAttnFwdSeg),
            CountOpcode(TrainProgramOf(u), OpCode::kAttnFwd));
}

TEST(UpdateCompiler, AMaskedCachedForwardRefusesABatchItsWordCannotHold) {
  // Review 2026-11-25: the masked forward packs B, S, H and d into one
  // word, 16 bits each. The tiled family is refused by AttentionTiling;
  // the cached one had no bound, and 65,538 sequences compiled to a
  // forward over 2 that the device accepted. 65,536 wraps to 0.
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(8, 4, 2, 2, 4, 41);
  std::vector<uint8_t> head;
  for (uint32_t x : {0x4B544D53u, 1u, 1u, 1u, 0u, 8u, 0u, 0u, 5u, 0xFFFFFFFFu,
                     0xFFFFFFFFu, 0xFFFFFFFFu, 0u})
    for (int i = 0; i < 4; ++i)
      head.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xFF));
  model.tokenizer = head;
  for (int64_t sequences : {int64_t{65536}, int64_t{65538}}) {
    UpdateConfig config = BaseConfig(2 * sequences);
    config.segment_mask = SegmentMaskKind::kOn;
    config.attention = AttentionKind::kCached;
    EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(model),
                          "exceeds the 16-bit ISA fields");
  }
  UpdateConfig fits = BaseConfig(2 * 4);
  fits.segment_mask = SegmentMaskKind::kOn;
  fits.attention = AttentionKind::kCached;
  EXPECT_OK(UpdateCompiler(fits).Compile(model));
}

TEST(UpdateCompiler, TheSegmentMaskIsDecidedOnTheCorpusGiven) {
  // #191 design item 3: under `auto` the compiler grafts the mask when the
  // corpus it was given holds a window with more than one document, and
  // otherwise compiles exactly the unmasked plan. The decision reads the
  // corpus and the model's tokenizer section alone; it never refuses, and
  // the analysis screen says what it decided and why. `auto` is the
  // default; `off` is no mask and no row.
  const int64_t seq = 8;
  const int32_t eos = 5;
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, seq, 16, 41);
  std::vector<uint8_t> head;
  for (uint32_t x :
       {0x4B544D53u, 1u, 1u, 1u, 0u, 16u, 0u, 0u, static_cast<uint32_t>(eos),
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u})
    for (int i = 0; i < 4; ++i) head.push_back((x >> (8 * i)) & 0xFF);
  model.tokenizer = head;
  seeml::testing::ScopedTempDir dir;
  // Six records of S + 1 ids. `where` places one EOS in record 2 (-1: none).
  // (An empty path, which no compile opens, if the corpus cannot be written.)
  auto corpus = [&](const char* name, int where,
                    const SmfModel& m) -> std::string {
    std::vector<int32_t> ids(6 * (seq + 1), 1);
    if (where >= 0) ids[2 * (seq + 1) + where] = eos;
    auto ds = seeml::update_rt::Dataset::FromTokens(ids, 6, seq, {},
                                                    m.TokenizerHash());
    if (!ds || !ds->SaveToFile(dir.File(name))) return "/nonexistent.sds";
    return dir.File(name);
  };
  auto masked_ops = [](const CompiledUpdate& c) {
    return CountOpcode(TrainProgramOf(c), OpCode::kAttnFwdSeg) +
           CountOpcode(TrainProgramOf(c), OpCode::kAttnFwdTiledSeg);
  };
  auto row = [](const CompiledUpdate& c) { return c.screens.analysis.Json(0); };
  UpdateConfig cfg = BaseConfig(16);
  EXPECT_TRUE(cfg.segment_mask == SegmentMaskKind::kAuto);  // the default
  cfg.segment_mask = SegmentMaskKind::kAuto;

  // No corpus: nothing to decide on, the unmasked plan, and no row.
  ASSERT_OK_AND_ASSIGN(CompiledUpdate none, UpdateCompiler(cfg).Compile(model));
  EXPECT_EQ(masked_ops(none), 0u);
  EXPECT_TRUE(row(none).find("segment_mask") == std::string::npos);

  // A corpus with an EOS mid-window: masked, both families, and the row
  // counts the windows.
  cfg.data_path = corpus("multi.sds", 3, model);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate multi,
                       UpdateCompiler(cfg).Compile(model));
  EXPECT_TRUE(masked_ops(multi) > 0);
  EXPECT_EQ(CountOpcode(TrainProgramOf(multi), OpCode::kAttnFwd), 0u);
  EXPECT_STR_CONTAINS(row(multi),
                      "1 of 6 window(s) hold more than one document");
  UpdateConfig tiled = cfg;
  tiled.attention = AttentionKind::kTiled;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate multi_tiled,
                       UpdateCompiler(tiled).Compile(model));
  EXPECT_TRUE(
      CountOpcode(TrainProgramOf(multi_tiled), OpCode::kAttnFwdTiledSeg) > 0);
  // `off`, the default, over the same corpus: the unmasked plan and no row.
  UpdateConfig off = cfg;
  off.segment_mask = SegmentMaskKind::kOff;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate forced_off,
                       UpdateCompiler(off).Compile(model));
  EXPECT_EQ(masked_ops(forced_off), 0u);
  EXPECT_TRUE(row(forced_off).find("segment_mask") == std::string::npos);
  // `on` says it was asked for.
  UpdateConfig asked = cfg;
  asked.segment_mask = SegmentMaskKind::kOn;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate forced_on,
                       UpdateCompiler(asked).Compile(model));
  EXPECT_TRUE(masked_ops(forced_on) > 0);
  EXPECT_STR_CONTAINS(row(forced_on), "asked for");

  // No window holds two documents — no EOS at all, or one where it masks
  // nothing (the last input position, and the final label): unmasked, and
  // the train program is the no-corpus compile's, instruction for
  // instruction (the corpus pins the header, not the stream).
  for (int where : {-1, static_cast<int>(seq) - 1, static_cast<int>(seq)}) {
    cfg.data_path = corpus("single.sds", where, model);
    ASSERT_OK_AND_ASSIGN(CompiledUpdate single,
                         UpdateCompiler(cfg).Compile(model));
    EXPECT_EQ(masked_ops(single), 0u);
    EXPECT_STR_CONTAINS(row(single),
                        "off: no window of the corpus holds more than one");
    const auto a = TrainProgramOf(single), b = TrainProgramOf(none);
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(
        std::memcmp(a.data(), b.data(), a.size() * sizeof(UpdateInstruction)),
        0);
  }
  // The first input position is enough: positions 1.. start a new document.
  cfg.data_path = corpus("first.sds", 0, model);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate first,
                       UpdateCompiler(cfg).Compile(model));
  EXPECT_TRUE(masked_ops(first) > 0);

  // A model whose tokenizer names no EOS: `auto` compiles unmasked and
  // says why; only an explicit `on` refuses.
  SmfModel no_eos = model;
  no_eos.tokenizer[8 * 4] = no_eos.tokenizer[8 * 4 + 1] =
      no_eos.tokenizer[8 * 4 + 2] = no_eos.tokenizer[8 * 4 + 3] = 0xFF;  // -1
  cfg.data_path = corpus("noeos.sds", 3, no_eos);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate unnamed,
                       UpdateCompiler(cfg).Compile(no_eos));
  EXPECT_EQ(masked_ops(unnamed), 0u);
  EXPECT_STR_CONTAINS(row(unnamed), "names no EOS id");
  UpdateConfig on = cfg;
  on.segment_mask = SegmentMaskKind::kOn;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(on).Compile(no_eos), "names no EOS id");
}

TEST(UpdateCompiler, TheSegmentMaskNeverSplitsAPromptFromItsResponse) {
  // #218: on a checkpoint whose EOS is the chat template's turn end,
  // <|im_end|> (the instruct variants), a chat record holds the EOS after
  // every turn — a prompt/response record and plain text rendered in
  // ChatML alike. The mask finds documents by the document separator
  // instead: <|endoftext|>, which the pack stage joins documents with on
  // such a model. So `auto` masks a chat corpus there, and — checked on
  // the compiled plan's behaviour, by running kSegmentStarts' kernel with
  // the plan's own operand over the compiled corpus — every start falls
  // just after a <|endoftext|>, and no response position's start is after
  // its own prompt's first position. Only an <|im_end|> EOS with no
  // <|endoftext|> in the vocabulary stays guarded: `auto` compiles
  // unmasked and says why, `on` is refused by name. A chat corpus on a
  // model whose EOS is its own token is masked as before.
  seeml::testing::ScopedTempDir dir;
  auto write = [&](const std::string& name, const std::string& bytes) {
    const std::string path = dir.File(name);
    std::ofstream f(path, std::ios::binary);
    f << bytes;
    return path;
  };
  // A byte vocabulary (id = byte) and the given specials (ids 256, ...);
  // the special at `eos` is the EOS.
  auto section = [](const std::vector<std::string>& specials, uint32_t eos) {
    std::vector<uint8_t> b;
    auto u32 = [&](uint32_t v) {
      for (int i = 0; i < 4; ++i) b.push_back((v >> (8 * i)) & 0xFF);
    };
    auto u16 = [&](uint16_t v) {
      for (int i = 0; i < 2; ++i) b.push_back((v >> (8 * i)) & 0xFF);
    };
    for (uint32_t x : {0x4B544D53u, 1u, 1u, 2u, 0u,
                       static_cast<uint32_t>(256 + specials.size()), 0u,
                       static_cast<uint32_t>(specials.size()), 256u + eos,
                       0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u})
      u32(x);
    for (int v = 0; v < 256; ++v) {
      u16(1);
      b.push_back(static_cast<uint8_t>(v));
    }
    for (const std::string& s : specials) {
      u16(static_cast<uint16_t>(s.size()));
      b.insert(b.end(), s.begin(), s.end());
    }
    for (uint32_t i = 0; i < specials.size(); ++i) u32(256 + i);
    return b;
  };
  const int64_t dim = 8, heads = 2, seq = 16, ffn = 16, batch = 32;
  auto model_with = [&](const std::vector<std::string>& specials,
                        uint32_t eos = 0) {
    SmfModel m = seeml::testing::MakeTinyTokenDecoder(
        256 + static_cast<int64_t>(specials.size()), dim, heads, seq, ffn, 47);
    m.tokenizer = section(specials, eos);
    return m;
  };
  const std::string chat =
      write("chat.jsonl",
            "{\"prompt\": \"one?\", \"response\": \"uno\"}\n"
            "{\"prompt\": \"two?\", \"response\": \"dos\"}\n"
            "{\"prompt\": \"three?\", \"response\": \"tres\"}\n"
            "{\"prompt\": \"four?\", \"response\": \"cuatro\"}\n"
            "{\"prompt\": \"five?\", \"response\": \"cinco\"}\n"
            "{\"prompt\": \"six?\", \"response\": \"seis\"}\n");
  const std::string plain = write("plain.jsonl",
                                  "{\"text\": \"the first document is here\"}\n"
                                  "{\"text\": \"and the second one follows\"}\n"
                                  "{\"text\": \"a third document, then\"}\n"
                                  "{\"text\": \"and a fourth to finish\"}\n");
  // The common fine-tuning format: plain {"text"} documents that are
  // already rendered ChatML. A literal special-token string encodes to its
  // id, so on the instruct model each document holds the EOS after every
  // turn — and the plan is not a masked-loss plan.
  const std::string rendered = write(
      "rendered.jsonl",
      "{\"text\": \"<|im_start|>user\\none?<|im_end|>\\n<|im_start|>assistant"
      "\\nuno<|im_end|>\\n\"}\n"
      "{\"text\": \"<|im_start|>user\\ntwo?<|im_end|>\\n<|im_start|>assistant"
      "\\ndos<|im_end|>\\n\"}\n"
      "{\"text\": \"<|im_start|>user\\nthree?<|im_end|>\\n<|im_start|>"
      "assistant\\ntres<|im_end|>\\n\"}\n"
      "{\"text\": \"<|im_start|>user\\nfour?<|im_end|>\\n<|im_start|>"
      "assistant\\ncuatro<|im_end|>\\n\"}\n");
  auto masked_ops = [](const CompiledUpdate& c) {
    return CountOpcode(TrainProgramOf(c), OpCode::kAttnFwdSeg) +
           CountOpcode(TrainProgramOf(c), OpCode::kAttnFwdTiledSeg);
  };
  auto row = [](const CompiledUpdate& c) { return c.screens.analysis.Json(0); };

  // The EOS is the turn end, and the vocabulary has <|endoftext|>: ids
  // 256 <|endoftext|>, 257 <|im_start|>, 258 <|im_end|> (the EOS).
  const int32_t kEndOfText = 256, kImStart = 257, kImEnd = 258;
  const SmfModel instruct =
      model_with({"<|endoftext|>", "<|im_start|>", "<|im_end|>"}, 2);
  // The plan's behaviour on its own corpus: kSegmentStarts' kernel, run
  // with the plan's operand over every compiled record, against what the
  // corpus says — a position is a response position when the last
  // <|im_start|> at or before it opens the assistant turn, and its prompt
  // begins at the <|im_start|> of the user turn before that (before the
  // window when the window does not hold it: the start must then be 0).
  auto check_starts = [&](const CompiledUpdate& c) {
    const auto program = TrainProgramOf(c);
    const auto seg = std::find_if(program.begin(), program.end(),
                                  [](const UpdateInstruction& ins) {
      return static_cast<OpCode>(ins.opcode) == OpCode::kSegmentStarts;
    });
    ASSERT_TRUE(seg != program.end());
    const auto id = static_cast<int32_t>(seg->out[1]);
    const std::vector<uint8_t>& sds = c.corpus_sds;
    uint32_t version = 0, flags = 0;
    uint64_t n = 0, s = 0;
    std::memcpy(&version, sds.data() + 4, 4);
    std::memcpy(&n, sds.data() + 8, 8);
    std::memcpy(&s, sds.data() + 16, 8);
    if (version >= 3) std::memcpy(&flags, sds.data() + 48, 4);
    const size_t stride =
        (s + 1) * 4 + ((flags & kSdsFlagMasked) != 0 ? SdsMaskBytes(s) : 0);
    ASSERT_TRUE(n > 0 && s == static_cast<uint64_t>(seq));
    uint64_t turn_ends_inside = 0, nonzero_starts = 0, response_positions = 0;
    for (uint64_t r = 0; r < n; ++r) {
      std::vector<int32_t> tokens(s);  // the input positions
      std::memcpy(tokens.data(),
                  sds.data() + SdsHeaderBytes(version) + r * stride, s * 4);
      std::vector<int32_t> starts(s, -1);
      seeml::update_rt::kernels::SegmentStarts(tokens.data(), starts.data(), 1,
                                               s, id);
      int64_t user_at = -1;  // the window's last user-turn <|im_start|>
      bool in_response = false;
      for (uint64_t t = 0; t < s; ++t) {
        if (tokens[t] == kImEnd && t + 1 < s) ++turn_ends_inside;
        if (starts[t] != 0) {
          ++nonzero_starts;
          // Every start falls just after a document separator.
          EXPECT_EQ(tokens[static_cast<size_t>(starts[t]) - 1], kEndOfText);
        }
        if (tokens[t] == kImStart && t + 1 < s) {
          in_response = tokens[t + 1] == 'a';
          if (tokens[t + 1] == 'u') user_at = static_cast<int64_t>(t);
        } else if (tokens[t] == kEndOfText) {
          in_response = false;
        }
        if (in_response) {
          ++response_positions;
          EXPECT_TRUE(starts[t] <= std::max<int64_t>(user_at, 0));
        }
      }
    }
    // Not vacuous: the records hold turn ends a scan for the EOS would
    // split at, and the mask does start documents inside them.
    EXPECT_TRUE(turn_ends_inside > 0);
    EXPECT_TRUE(nonzero_starts > 0);
    EXPECT_TRUE(response_positions > 0);
  };
  UpdateConfig cfg = BaseConfig(batch);
  for (const std::string& corpus : {chat, rendered}) {
    cfg.data_path = corpus;
    cfg.segment_mask = SegmentMaskKind::kAuto;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate masked,
                         UpdateCompiler(cfg).Compile(instruct));
    EXPECT_TRUE(masked_ops(masked) > 0);
    EXPECT_STR_CONTAINS(row(masked), "hold more than one document");
    check_starts(masked);
    cfg.segment_mask = SegmentMaskKind::kOn;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate on,
                         UpdateCompiler(cfg).Compile(instruct));
    check_starts(on);
  }

  // The EOS is the turn end and nothing else separates documents: the one
  // case still guarded. Nothing is masked, whatever the corpus — a turn end
  // and a document end are one id, and no corpus can tell them apart.
  const SmfModel guarded = model_with({"<|im_end|>", "<|im_start|>"});
  for (const std::string& corpus : {chat, rendered, plain}) {
    cfg.data_path = corpus;
    cfg.segment_mask = SegmentMaskKind::kAuto;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate held,
                         UpdateCompiler(cfg).Compile(guarded));
    EXPECT_EQ(masked_ops(held), 0u);
    EXPECT_STR_CONTAINS(row(held), "also ends each turn of a chat record");
    EXPECT_STR_CONTAINS(row(held), "no <|endoftext|>");
    cfg.segment_mask = SegmentMaskKind::kOn;
    EXPECT_ERROR_CONTAINS(UpdateCompiler(cfg).Compile(guarded),
                          "would hide every response from its own prompt");
    cfg.segment_mask = SegmentMaskKind::kOff;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate off,
                         UpdateCompiler(cfg).Compile(guarded));
    EXPECT_EQ(masked_ops(off), 0u);
  }

  // A chat corpus on a model whose EOS is its own token: the turn end is
  // not an EOS, the records are whole documents, and the mask is taken.
  const SmfModel base = model_with({"<eos>", "<|im_start|>", "<|im_end|>"});
  cfg.data_path = chat;
  cfg.segment_mask = SegmentMaskKind::kAuto;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate whole, UpdateCompiler(cfg).Compile(base));
  EXPECT_TRUE(masked_ops(whole) > 0);
  cfg.segment_mask = SegmentMaskKind::kOn;
  EXPECT_OK(UpdateCompiler(cfg).Compile(base));
}

TEST(UpdateCompiler, AGlobalClipAccumulatesEveryNormBeforeScalingAny) {
  // #190: under clip_mode global the optimizer program is every
  // kSqNormAccum, then every kClipGlobal (one per adapter tensor, all on the
  // one slot), then the steps with no fused clip, then the slot zeroed; with
  // gradient accumulation all of it is the step program.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 3);
  for (const uint32_t accum : {1u, 2u}) {
    UpdateConfig config = BaseConfig(kBatch);
    config.optimizer.clip_norm = 0.5f;
    config.optimizer.clip_global = true;
    config.grad_accum_steps = accum;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate c,
                         UpdateCompiler(config).Compile(model));
    const PlanHeader h = HeaderOf(c);
    EXPECT_EQ(h.version, kSeeuPreInt8MomentsVersion);
    const auto program = accum > 1 ? StepProgramOf(c) : TrainProgramOf(c);
    std::vector<OpCode> ops;
    for (const UpdateInstruction& ins : program)
      ops.push_back(static_cast<OpCode>(ins.opcode));
    const auto first = [&](OpCode op) {
      return std::find(ops.begin(), ops.end(), op) - ops.begin();
    };
    const auto last = [&](OpCode op) {
      return ops.rend() - std::find(ops.rbegin(), ops.rend(), op) - 1;
    };
    const size_t tensors = c.params.size();
    EXPECT_EQ(std::count(ops.begin(), ops.end(), OpCode::kSqNormAccum),
              static_cast<long>(tensors));
    EXPECT_EQ(std::count(ops.begin(), ops.end(), OpCode::kClipGlobal),
              static_cast<long>(tensors));
    EXPECT_EQ(std::count(ops.begin(), ops.end(), OpCode::kClipNorm), 0);
    EXPECT_TRUE(last(OpCode::kSqNormAccum) < first(OpCode::kClipGlobal));
    EXPECT_TRUE(last(OpCode::kClipGlobal) < first(OpCode::kAdamWStep));
    uint64_t slot = 0;
    for (const UpdateInstruction& ins : program) {
      const auto op = static_cast<OpCode>(ins.opcode);
      if (op == OpCode::kAdamWStep) EXPECT_EQ(ins.out[1], 0u);  // no fused clip
      if (op == OpCode::kSqNormAccum || op == OpCode::kClipGlobal) {
        if (slot == 0) slot = ins.in[1];
        EXPECT_EQ(ins.in[1], slot);
      }
      if (op == OpCode::kClipGlobal)
        EXPECT_EQ(ins.in[2], uint64_t{std::bit_cast<uint32_t>(0.5f)});
    }
    // The slot is zeroed after the last step.
    const UpdateInstruction& tail = program.back();
    EXPECT_EQ(static_cast<OpCode>(tail.opcode), OpCode::kFill);
    EXPECT_EQ(tail.in[0], slot);
    if (accum > 1)
      for (const UpdateInstruction& ins : TrainProgramOf(c))
        EXPECT_TRUE(static_cast<OpCode>(ins.opcode) != OpCode::kSqNormAccum);
  }
  // Per tensor stays the default, and stays the plan it was.
  UpdateConfig per_tensor = BaseConfig(kBatch);
  per_tensor.optimizer.clip_norm = 0.5f;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate p,
                       UpdateCompiler(per_tensor).Compile(model));
  for (const UpdateInstruction& ins : TrainProgramOf(p)) {
    EXPECT_TRUE(static_cast<OpCode>(ins.opcode) != OpCode::kSqNormAccum);
    EXPECT_TRUE(static_cast<OpCode>(ins.opcode) != OpCode::kClipGlobal);
  }
}

TEST(UpdateCompiler, EightBitMomentsAreAV27PlanWithAQuantizedLedgerLine) {
  // #192: --moments int8 lowers every AdamW step to kAdamW8Step — the
  // codes and the scales persistent, the fused clip kept — stamps the plan
  // v27, and the ledger names the pass that changed arithmetic, right
  // after the optimizer pass, counting exactly the 8-bit steps. Under
  // accumulation with the global clip the steps ride the step program.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 3);
  for (uint32_t accum : {1u, 2u}) {
    UpdateConfig config = BaseConfig(kBatch);
    config.optimizer.moments = MomentsKind::kInt8;
    config.optimizer.clip_norm = 0.5f;
    config.optimizer.clip_global = accum > 1;
    config.grad_accum_steps = accum;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate c,
                         UpdateCompiler(config).Compile(model));
    const PlanHeader h = HeaderOf(c);
    EXPECT_EQ(h.version, kSeeuInt8MomentsVersion);
    const auto program = accum > 1 ? StepProgramOf(c) : TrainProgramOf(c);
    uint64_t steps = 0;
    for (const UpdateInstruction& ins : program) {
      const auto op = static_cast<OpCode>(ins.opcode);
      EXPECT_TRUE(op != OpCode::kAdamWStep);
      if (op != OpCode::kAdamW8Step) continue;
      ++steps;
      const uint64_t n = ins.out[0];
      // The fused per-tensor clip rides out[1] as on kAdamWStep; under the
      // global clip the gradients arrive scaled and the word is zero.
      EXPECT_EQ(ins.out[1],
                accum > 1 ? 0u : uint64_t{std::bit_cast<uint32_t>(0.5f)});
      // Codes and scales: the persistent prefix, the scales 2 per block.
      EXPECT_TRUE(RefOffset(ins.in[2]) + n <= h.persistent_size);
      EXPECT_TRUE(RefOffset(ins.in[3]) + n <= h.persistent_size);
      EXPECT_TRUE(RefOffset(ins.out[2]) + 8 * MomentBlocks(n) <=
                  h.persistent_size);
    }
    EXPECT_EQ(steps, 4u);  // A and B of the two adapted weights
    if (accum > 1)
      for (const UpdateInstruction& ins : TrainProgramOf(c))
        EXPECT_TRUE(static_cast<OpCode>(ins.opcode) != OpCode::kAdamW8Step);
    DecodedMetadata meta;
    const auto why =
        PlanMetadataViolation(h, c.plan.data(), c.plan.size(), &meta);
    ASSERT_FALSE(why.has_value());
    size_t at = meta.ledger.size();
    for (size_t i = 0; i < meta.ledger.size(); ++i)
      if (std::string(meta.ledger[i].pass) == "moments-int8") at = i;
    ASSERT_TRUE(at > 0 && at < meta.ledger.size());
    EXPECT_EQ(std::string(meta.ledger[at - 1].pass), "optimizer");
    EXPECT_EQ(meta.ledger[at].arithmetic, kLedgerQuantized);
    EXPECT_EQ(meta.ledger[at].instructions, 4u);
    for (const LedgerEntry& e : meta.ledger)
      if (&e != &meta.ledger[at]) EXPECT_EQ(e.arithmetic, kLedgerExact);
    // The device holds the plan to its ledger, both ways: a quantized line
    // one short — or a plan whose flag dropped the section — is refused.
    std::vector<uint8_t> forged = c.plan;
    const uint64_t entry =
        PlanMetadataOffset(h) + sizeof(PlanMetadata) + at * sizeof(LedgerEntry);
    LedgerEntry e;
    std::memcpy(&e, forged.data() + entry, sizeof(e));
    e.instructions = 3;
    std::memcpy(forged.data() + entry, &e, sizeof(e));
    EXPECT_TRUE(PlanMetadataViolation(h, forged.data(), forged.size()) ==
                std::optional<std::string>(
                    "the ledger accounts for 3 instruction(s) of quantized "
                    "arithmetic, the programs carry 4"));
    PlanHeader no_flag = h;
    no_flag.data_flags &= ~kDataFlagMetadata;
    EXPECT_STR_CONTAINS(
        PlanMetadataViolation(no_flag, c.plan.data(), c.plan.size())
            .value_or(""),
        "8-bit moment steps but no metadata section");
    // A pre-v27 plan's ledger knows two arithmetics.
    PlanHeader old = h;
    old.version = kSeeuPreInt8MomentsVersion;
    EXPECT_STR_CONTAINS(
        PlanMetadataViolation(old, c.plan.data(), c.plan.size()).value_or(""),
        "unknown arithmetic");
    // The persistent segment is smaller than the f32 moments' plan.
    UpdateConfig f32 = config;
    f32.optimizer.moments = MomentsKind::kF32;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate wide,
                         UpdateCompiler(f32).Compile(model));
    EXPECT_LT(h.persistent_size, HeaderOf(wide).persistent_size);
    EXPECT_EQ(HeaderOf(wide).version, kSeeuPreInt8MomentsVersion);
  }
}

TEST(UpdateCompiler, ThePlanCarriesTheManifestAndTheLedger) {
  // Plan v23 (S4 #150 / S5 #151 / S6 #152): the metadata section holds the
  // resolved recipe's hash and one ledger line per pass; an exact plan's
  // ledger names no reordered arithmetic, a relaxed plan's names every
  // relaxed instruction.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 3);
  auto decode = [](const CompiledUpdate& c) {
    DecodedMetadata meta;
    const PlanHeader h = HeaderOf(c);
    if ((h.data_flags & kDataFlagMetadata) == 0)
      ADD_FAILURE("the plan carries no metadata flag");
    // #192: a plan without 8-bit moments is written at v26.
    if (h.version != kSeeuPreInt8MomentsVersion)
      ADD_FAILURE("the plan is not at kSeeuPreInt8MomentsVersion");
    const auto why =
        PlanMetadataViolation(h, c.plan.data(), c.plan.size(), &meta);
    if (why) ADD_FAILURE(*why);
    return meta;
  };
  ASSERT_OK_AND_ASSIGN(CompiledUpdate exact,
                       UpdateCompiler(BaseConfig(kBatch)).Compile(model));
  const DecodedMetadata em = decode(exact);
  ASSERT_TRUE(em.present);
  EXPECT_EQ(em.meta.recipe_hash, exact.recipe_hash);
  EXPECT_NE(em.meta.recipe_hash, 0u);
  EXPECT_EQ(em.meta.export_flags, 0u);  // an in-memory model: no report
  ASSERT_TRUE(em.ledger.size() >= 4);
  std::vector<std::string> passes;
  for (const LedgerEntry& e : em.ledger) {
    EXPECT_EQ(e.arithmetic, kLedgerExact);
    EXPECT_EQ(e.instructions, 0u);
    EXPECT_TRUE(e.why[0] != '\0');
    passes.emplace_back(e.pass);
  }
  for (const char* want : {"lora-graft", "autodiff", "optimizer", "dce"})
    EXPECT_TRUE(std::find(passes.begin(), passes.end(), want) != passes.end());
  EXPECT_EQ(exact.ledger.size(), em.ledger.size());

  // The same request spelled another way resolves to the same plan: an MLP
  // has no attention, so --attention tiled decides nothing, and a memory
  // budget the plan fits changes no byte.
  UpdateConfig respelled = BaseConfig(kBatch);
  respelled.attention = AttentionKind::kTiled;
  respelled.memory_budget_bytes = uint64_t{1} << 30;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate same,
                       UpdateCompiler(respelled).Compile(model));
  EXPECT_EQ(same.recipe_hash, exact.recipe_hash);
  EXPECT_TRUE(same.plan == exact.plan);
  // Another recipe is another hash, and so another plan.
  UpdateConfig other = BaseConfig(kBatch);
  other.optimizer.lr *= 2.0f;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate moved,
                       UpdateCompiler(other).Compile(model));
  EXPECT_NE(moved.recipe_hash, exact.recipe_hash);

  // Relaxed: the precision assignment is the one reordering entry, and it
  // accounts for every relaxed instruction.
  UpdateConfig relaxed_cfg = BaseConfig(kBatch);
  relaxed_cfg.precision = Precision::kCertifiedBf16;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate relaxed,
                       UpdateCompiler(relaxed_cfg).Compile(model));
  ASSERT_TRUE(relaxed.relaxed_gemms > 0);
  const DecodedMetadata rm = decode(relaxed);
  uint64_t reordered = 0, reordering_entries = 0;
  for (const LedgerEntry& e : rm.ledger)
    if (e.arithmetic == kLedgerReordered) {
      ++reordering_entries;
      reordered += e.instructions;
      EXPECT_EQ(std::string(e.pass), "precision");
    }
  EXPECT_EQ(reordering_entries, 1u);
  EXPECT_EQ(reordered, relaxed.relaxed_gemms + relaxed.relaxed_attention);

  // What the exporter proved rides in the section.
  UpdateConfig reported = BaseConfig(kBatch);
  reported.export_report = {.present = true,
                            .report_hash = 0xFEED,
                            .tokenizer_parity = true,
                            .tokenizer_parity_ids = 1234,
                            .logits_parity = true,
                            .logits_parity_max_delta = 6.4e-5f};
  ASSERT_OK_AND_ASSIGN(CompiledUpdate with_report,
                       UpdateCompiler(reported).Compile(model));
  const DecodedMetadata wm = decode(with_report);
  EXPECT_EQ(wm.meta.export_flags, kExportReportPresent |
                                      kExportTokenizerParity |
                                      kExportLogitsParity);
  EXPECT_EQ(wm.meta.export_report_hash, 0xFEEDu);
  EXPECT_EQ(wm.meta.tokenizer_parity_ids, 1234u);
  EXPECT_EQ(wm.meta.logits_parity_max_delta, 6.4e-5f);
  EXPECT_EQ(with_report.recipe_hash, exact.recipe_hash);  // not a recipe field

  // A report built in code holds the reader's rules (ExportReportViolation):
  // a parity "checked" over zero ids passes the loader, and the committed
  // model's own report would then be one ReadExportReport refuses.
  UpdateConfig unreadable = reported;
  unreadable.export_report.tokenizer_parity_ids = 0;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(unreadable).Compile(model),
                        "config export_report: the tokenizer parity is marked "
                        "checked over zero ids");
  unreadable = reported;
  unreadable.export_report.report_hash = 0;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(unreadable).Compile(model),
                        "config export_report: the report carries no hash");
  unreadable = reported;
  unreadable.export_report.logits_parity_max_delta = std::nanf("");
  EXPECT_ERROR_CONTAINS(UpdateCompiler(unreadable).Compile(model),
                        "config export_report: logits_parity_max_delta");
}

TEST(UpdateCompiler, TheRecipesBoundsHoldForAConfigBuiltInCode) {
  // S4 #150, review N18: the rank was unbounded on the library path too,
  // and K x r overflowing the arena arithmetic emitted an invalid plan.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 3);
  UpdateConfig wide = BaseConfig(kBatch);
  wide.lora.rank = 4097;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(wide).Compile(model),
                        "config lora rank 4097 is outside [1, 4096]");
  UpdateConfig empty = BaseConfig(kBatch);
  empty.lora.target_filters = {""};
  EXPECT_ERROR_CONTAINS(UpdateCompiler(empty).Compile(model),
                        "config an adapter target filter is empty");
}

TEST(UpdateCompiler, ANonFiniteWeightIsRefusedBeforeAnyPass) {
  // CR1 #142 F12 / F34: a NaN weight passed the quantization review (max
  // skips NaN) and reached the int8 pack's cast — undefined behavior. The
  // compile refuses the model by tensor name and element before any pass;
  // under UBSan this is the acceptance (the cast is never reached).
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 1);
  SmfTensor* w = nullptr;
  for (SmfTensor& t : model.tensors)
    if (t.is_const && t.dims.size() == 2) {
      w = &t;
      break;
    }
  ASSERT_TRUE(w != nullptr);
  const float nan = std::bit_cast<float>(0x7FC00000u);
  std::memcpy(w->data.data() + 3 * sizeof(float), &nan, sizeof(nan));
  const auto r = UpdateCompiler(BaseConfig(kBatch)).Compile(model);
  ASSERT_FALSE(r.has_value());
  EXPECT_TRUE(r.error().find("'" + w->name + "'") != std::string::npos);
  EXPECT_TRUE(r.error().find("element 3") != std::string::npos);
  // The teacher is swept too: an infinity in it is refused by role.
  SmfModel student = MakeMlp(kInDim, kHidden, kOutDim, 6);
  SmfModel teacher = MakeMlp(kInDim, 14, kOutDim, 7);
  SmfTensor* tw = nullptr;
  for (SmfTensor& t : teacher.tensors)
    if (t.is_const && t.dims.size() == 2) {
      tw = &t;
      break;
    }
  ASSERT_TRUE(tw != nullptr);
  const float inf = INFINITY;
  std::memcpy(tw->data.data(), &inf, sizeof(inf));
  UpdateConfig config = BaseConfig(kBatch);
  config.loss = LossKind::kKLDistill;
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(student, &teacher),
                        "teacher tensor");
}

TEST(UpdateCompiler, ConfigFloatsAreFiniteAndInRange) {
  // CR1 #142 N26: the CLI bounded its flags; the library path bounded
  // nothing, so a NaN learning rate or an unbounded temperature compiled.
  SmfModel model = MakeMlp(kInDim, kHidden, kOutDim, 1);
  const float nan = std::bit_cast<float>(0x7FC00000u);
  struct Case {
    const char* name;
    void (*set)(UpdateConfig&, float);
    float bad;
  };
  const Case cases[] = {
      {"lr", [](UpdateConfig& c, float v) { c.optimizer.lr = v; }, nan},
      {"lr", [](UpdateConfig& c, float v) { c.optimizer.lr = v; }, 0.0f},
      {"beta1", [](UpdateConfig& c, float v) { c.optimizer.beta1 = v; }, 1.0f},
      {"beta2", [](UpdateConfig& c, float v) { c.optimizer.beta2 = v; }, nan},
      {"eps", [](UpdateConfig& c, float v) { c.optimizer.eps = v; }, 0.0f},
      {"weight_decay",
       [](UpdateConfig& c, float v) { c.optimizer.weight_decay = v; }, -0.01f},
      {"clip_norm", [](UpdateConfig& c, float v) { c.optimizer.clip_norm = v; },
       nan},
      {"clip_norm", [](UpdateConfig& c, float v) { c.optimizer.clip_norm = v; },
       -1.0f},
      {"min_lr_factor",
       [](UpdateConfig& c, float v) { c.optimizer.min_lr_factor = v; }, 1.5f},
      {"lora.alpha", [](UpdateConfig& c, float v) { c.lora.alpha = v; }, 0.0f},
  };
  for (const Case& c : cases) {
    UpdateConfig config = BaseConfig(kBatch);
    c.set(config, c.bad);
    EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(model), c.name);
  }
  // The temperature and the distillation weight are checked where they
  // apply — under a KL loss — with the bounds the validator and the CLI
  // share; under cross-entropy a NaN temperature is unused, not a refusal.
  SmfModel teacher = MakeMlp(kInDim, 14, kOutDim, 7);
  for (const float t : {0.0f, -2.0f, nan, 1e-4f, 1e4f}) {
    UpdateConfig config = BaseConfig(kBatch);
    config.loss = LossKind::kKLDistill;
    config.temperature = t;
    EXPECT_ERROR_CONTAINS(UpdateCompiler(config).Compile(model, &teacher),
                          "temperature");
  }
  UpdateConfig xent = BaseConfig(kBatch);
  xent.temperature = nan;
  EXPECT_OK(UpdateCompiler(xent).Compile(model));
}

// --- Context distillation (plan v28) ---------------------------------------

UpdateConfig CtxKlConfig(int64_t batch, LossKind loss, uint32_t k, float T) {
  UpdateConfig c = BaseConfig(batch);
  c.loss = loss;
  c.soft_k = k;  // no corpus: the compile seam set directly
  c.temperature = T;
  c.distill_weight = 0.25f;
  return c;
}

TEST(UpdateCompiler, CtxKlLowersThePairOverTheSoftTeacherSlot) {
  // The pair 59 / 60 over the label slot: label_kind 3, label_bytes =
  // batch (8 + 8k), the words N<<32|C, T^2<<32|T and k on both; the soft
  // operand is label_ref itself, the forward's q the backward's input; v28.
  const int64_t vocab = 13, dim = 8, heads = 2, seq = 4, ffn = 12, batch = 8;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, dim, heads, seq, ffn, 51);
  const uint32_t k = 4;
  const float T = 2.0f;
  const auto bits = [](float f) {
    return uint64_t{std::bit_cast<uint32_t>(f)};
  };
  for (const LossKind loss : {LossKind::kCtxKl, LossKind::kXEntPlusCtxKl}) {
    ASSERT_OK_AND_ASSIGN(
        CompiledUpdate compiled,
        UpdateCompiler(CtxKlConfig(batch, loss, k, T)).Compile(model));
    const PlanHeader h = HeaderOf(compiled);
    EXPECT_EQ(h.version, kSeeuCtxKlVersion);
    EXPECT_EQ(h.label_kind, kLabelKindSoftTeacher);
    EXPECT_EQ(h.label_bytes, uint64_t{batch} * (8 + 8 * k));
    const auto train = TrainProgramOf(compiled);
    const auto eval = EvalProgramOf(compiled);
    EXPECT_EQ(CountOpcode(train, OpCode::kCtxKlFwd), 1u);
    EXPECT_EQ(CountOpcode(train, OpCode::kCtxKlBwd), 1u);
    EXPECT_EQ(CountOpcode(eval, OpCode::kCtxKlFwd), 1u);
    EXPECT_EQ(CountOpcode(eval, OpCode::kCtxKlBwd), 0u);
    const size_t xents = loss == LossKind::kXEntPlusCtxKl ? 1 : 0;
    EXPECT_EQ(CountOpcode(train, OpCode::kSoftmaxXEntFwd), xents);
    EXPECT_EQ(CountOpcode(eval, OpCode::kSoftmaxXEntFwd), xents);
    uint64_t q = kNullRef;
    for (const auto* program : {&train, &eval})
      for (const auto& ins : *program) {
        const auto op = static_cast<OpCode>(ins.opcode);
        if (op == OpCode::kCtxKlFwd || op == OpCode::kCtxKlBwd) {
          EXPECT_EQ(ins.in[1], h.label_ref);
          EXPECT_EQ(ins.out[0], (uint64_t{batch} << 32) | uint64_t{vocab});
          EXPECT_EQ(ins.out[1], (bits(T * T) << 32) | bits(T));
          EXPECT_EQ(ins.out[2], uint64_t{k});
          if (op == OpCode::kCtxKlFwd && program == &train) q = ins.in[3];
          if (op == OpCode::kCtxKlBwd) EXPECT_EQ(ins.in[0], q);
        }
        // xent + ctx-kl: the labels at the slot's offset 0.
        if (op == OpCode::kSoftmaxXEntFwd || op == OpCode::kSoftmaxXEntBwd)
          EXPECT_EQ(ins.in[1], h.label_ref);
      }
    // The plan the compiler emits is one the device loads.
    ASSERT_OK(seeml::update_rt::DecodePlan(compiled.plan.data(),
                                           compiled.plan.size()));
  }
  // Every other plan keeps its stamp: the same model under xent is v26.
  UpdateConfig xent = BaseConfig(batch);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate plain,
                       UpdateCompiler(xent).Compile(model));
  EXPECT_EQ(HeaderOf(plain).version, kSeeuPreInt8MomentsVersion);
  EXPECT_EQ(HeaderOf(plain).label_kind, 1u);
}

TEST(UpdateCompiler, CtxKlCompositeIsTheXentPlusKlFormula) {
  // xent + ctx-kl mirrors xent + kl (update_compiler.cc GraftLoss): loss =
  // (1 - w) * xent + w * ctx_kl, two kScale and one kAddEW after the pair
  // (unfused, so the program spells the formula out).
  const int64_t vocab = 11, batch = 8;
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, 4, 12, 52);
  UpdateConfig config = CtxKlConfig(batch, LossKind::kXEntPlusCtxKl, 3, 1.5f);
  config.fuse_elementwise = false;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(config).Compile(model));
  const auto eval = EvalProgramOf(compiled);
  std::vector<UpdateInstruction> scales;
  uint64_t xent_loss = kNullRef, ctx_loss = kNullRef;
  for (const auto& ins : eval) {
    const auto op = static_cast<OpCode>(ins.opcode);
    if (op == OpCode::kScale) scales.push_back(ins);
    if (op == OpCode::kSoftmaxXEntFwd) xent_loss = ins.in[2];
    if (op == OpCode::kCtxKlFwd) ctx_loss = ins.in[2];
  }
  ASSERT_EQ(scales.size(), 2u);
  const auto alpha = [](const UpdateInstruction& ins) {
    return std::bit_cast<float>(static_cast<uint32_t>(ins.in[2]));
  };
  EXPECT_EQ(scales[0].in[0], xent_loss);  // 1 - w on the cross-entropy
  EXPECT_EQ(alpha(scales[0]), 0.75f);
  EXPECT_EQ(scales[1].in[0], ctx_loss);  // w on the context KL
  EXPECT_EQ(alpha(scales[1]), 0.25f);
  const UpdateInstruction& total = eval.back();  // their sum, the loss slot
  EXPECT_EQ(total.opcode, static_cast<uint16_t>(OpCode::kAddEW));
  EXPECT_EQ(total.in[0], scales[0].in[1]);
  EXPECT_EQ(total.in[1], scales[1].in[1]);
  EXPECT_EQ(total.in[2], HeaderOf(compiled).loss_ref);
}

TEST(UpdateCompiler, CtxKlRefusesWhatCannotTrainOnASoftCorpus) {
  // What cannot train: no top-k (no corpus and no soft_k), a teacher model, a
  // feature model, a top-k past the head or the bound, a temperature out of
  // range, a loss mask — each refused by name. (The corpus refusals — a
  // masked or plain corpus, a contradicting --temperature — read SDS v4.)
  const int64_t batch = 8;
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(11, 8, 2, 4, 12, 53);
  SmfModel teacher = seeml::testing::MakeTinyTokenDecoder(11, 8, 2, 4, 12, 54);
  SmfModel wide = seeml::testing::MakeTinyTokenDecoder(300, 8, 2, 4, 12, 55);
  for (const LossKind loss : {LossKind::kCtxKl, LossKind::kXEntPlusCtxKl}) {
    UpdateConfig c = CtxKlConfig(batch, loss, 3, 2.0f);
    c.soft_k = 0;
    EXPECT_ERROR_CONTAINS(
        UpdateCompiler(c).Compile(model),
        "--loss ctx-kl needs a soft-labelled corpus (SDS v4) or a soft_k");
    c = CtxKlConfig(batch, loss, 3, 2.0f);
    EXPECT_ERROR_CONTAINS(UpdateCompiler(c).Compile(model, &teacher),
                          "the context teacher is offline");
    EXPECT_ERROR_CONTAINS(
        UpdateCompiler(c).Compile(MakeMlp(kInDim, kHidden, kOutDim, 55)),
        "applies to token models alone");
    c.soft_k = 12;  // of 11 classes
    EXPECT_ERROR_CONTAINS(UpdateCompiler(c).Compile(model),
                          "the teacher's top-k 12");
    c.soft_k = 257;  // of 300: the bound itself
    EXPECT_ERROR_CONTAINS(UpdateCompiler(c).Compile(wide),
                          "the teacher's top-k 257");
    c.soft_k = 256;
    EXPECT_OK(UpdateCompiler(c).Compile(wide));
    c = CtxKlConfig(batch, loss, 3, 0.0f);
    EXPECT_ERROR_CONTAINS(
        UpdateCompiler(c).Compile(model),
        "config temperature is not a finite value in its range (got 0.0");
    c = CtxKlConfig(batch, loss, 3, 2.0f);
    c.masked_loss = true;
    EXPECT_ERROR_CONTAINS(UpdateCompiler(c).Compile(model),
                          "a loss mask applies to the cross-entropy alone");
  }
  // A loss outside the enum is no objective (the recipe's mapping is the
  // one table both ways): refused by its number, never read as xent+kl.
  UpdateConfig unknown = BaseConfig(batch);
  unknown.loss = static_cast<LossKind>(9);
  EXPECT_ERROR_CONTAINS(UpdateCompiler(unknown).Compile(model),
                        "loss kind 9 is not a known objective");
}

// The SDS v4 corpora the driver's ctx-kl decisions read: `records` token
// records of seq + 1 ids below `vocab`, written as a soft-labelled corpus
// (top-k k at temperature T, MakeSoftTeacher's block), the same records with
// no teacher, and with a loss mask and no teacher.
struct CtxKlCorpora {
  std::string soft, plain, masked;
};
CtxKlCorpora WriteCtxKlCorpora(const seeml::testing::ScopedTempDir& dir,
                               int64_t vocab, int64_t seq, uint64_t records,
                               uint32_t k, float T) {
  std::vector<int32_t> tokens(records * static_cast<uint64_t>(seq + 1));
  for (size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<int32_t>((7 * i + 3) % static_cast<size_t>(vocab));
  const seeml::testing::SoftTeacherBlock b =
      seeml::testing::MakeSoftTeacher(records * static_cast<uint64_t>(seq),
                                      static_cast<uint64_t>(vocab), k, 59);
  seeml::update_rt::SoftLabels labels{k, std::bit_cast<uint32_t>(T), b.ids,
                                      b.probs, b.rest};
  CtxKlCorpora out{dir.File("soft.sds"), dir.File("plain.sds"),
                   dir.File("masked.sds")};
  auto soft = seeml::update_rt::Dataset::FromTokens(
      tokens, records, static_cast<uint64_t>(seq), {}, 0, std::move(labels));
  auto plain = seeml::update_rt::Dataset::FromTokens(
      tokens, records, static_cast<uint64_t>(seq));
  auto masked = seeml::update_rt::Dataset::FromTokens(
      tokens, records, static_cast<uint64_t>(seq),
      std::vector<uint8_t>(records * static_cast<uint64_t>(seq), 1));
  if (!soft || !plain || !masked || !soft->SaveToFile(out.soft) ||
      !plain->SaveToFile(out.plain) || !masked->SaveToFile(out.masked))
    return {};
  return out;
}

TEST(UpdateCompiler, CtxKlTakesItsTeacherFromASoftLabelledCorpus) {
  // Every branch of DecideSoftTeacher over real SDS v4 files (Dataset::
  // FromTokens with SoftLabels, SaveToFile): k and T filled from the corpus
  // — a T other than the config's default 2.0, so the corpus is what set it
  // — and the plan trains on that corpus; then each refusal, by the
  // driver's own message: a masked corpus, a contradicting --temperature, a
  // contradicting soft_k, a corpus with no teacher, a soft corpus under
  // another loss.
  seeml::testing::ScopedTempDir dir;
  const int64_t vocab = 11, seq = 4, batch = 8;
  const uint32_t k = 3;
  const float T = 1.5f;
  const SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, seq, 12, 57);
  const CtxKlCorpora corpora = WriteCtxKlCorpora(dir, vocab, seq, 6, k, T);
  ASSERT_FALSE(corpora.soft.empty());
  const auto bits = [](float f) {
    return uint64_t{std::bit_cast<uint32_t>(f)};
  };
  const auto config = [&](LossKind loss, const std::string& data) {
    UpdateConfig c = BaseConfig(batch);
    c.loss = loss;
    c.data_path = data;
    return c;
  };
  // Nothing set: the corpus decides k, and T over the default.
  EXPECT_EQ(BaseConfig(batch).soft_k, 0u);
  EXPECT_EQ(BaseConfig(batch).temperature, 2.0f);
  EXPECT_FALSE(BaseConfig(batch).temperature_given);
  for (const LossKind loss : {LossKind::kCtxKl, LossKind::kXEntPlusCtxKl}) {
    ASSERT_OK_AND_ASSIGN(
        CompiledUpdate compiled,
        UpdateCompiler(config(loss, corpora.soft)).Compile(model));
    const PlanHeader h = HeaderOf(compiled);
    EXPECT_EQ(h.label_kind, kLabelKindSoftTeacher);
    EXPECT_EQ(h.label_bytes, uint64_t{batch} * (8 + 8 * k));
    EXPECT_NE(h.data_flags & kDataFlagCorpusPinned, 0u);
    size_t pairs = 0;
    for (const auto& program :
         {TrainProgramOf(compiled), EvalProgramOf(compiled)})
      for (const UpdateInstruction& ins : program)
        if (ins.opcode == static_cast<uint16_t>(OpCode::kCtxKlFwd) ||
            ins.opcode == static_cast<uint16_t>(OpCode::kCtxKlBwd)) {
          ++pairs;
          EXPECT_EQ(ins.out[1], (bits(T * T) << 32) | bits(T));
          EXPECT_EQ(ins.out[2], uint64_t{k});
        }
    EXPECT_EQ(pairs, 3u);  // train fwd + bwd, eval fwd
    // The plan the corpus decided trains on that corpus: the device's
    // feeder contract (k, T, the pin) accepts it.
    seeml::update_rt::UpdateEngine engine;
    ASSERT_OK(
        engine.LoadFromMemory(compiled.plan.data(), compiled.plan.size()));
    ASSERT_OK_AND_ASSIGN(seeml::update_rt::Dataset data,
                         seeml::update_rt::Dataset::LoadFromFile(corpora.soft));
    seeml::update_rt::TrainOptions options;
    options.log_every = 0;
    ASSERT_OK(engine.Train(data, 2, options));
    // A config that names the corpus's own k and T (given) agrees with it.
    UpdateConfig same = config(loss, corpora.soft);
    same.soft_k = k;
    same.temperature = T;
    same.temperature_given = true;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate again,
                         UpdateCompiler(same).Compile(model));
    EXPECT_TRUE(again.plan == compiled.plan);
    // The refusals.
    EXPECT_ERROR_CONTAINS(
        UpdateCompiler(config(loss, corpora.masked)).Compile(model),
        "a soft-labelled corpus carries no loss mask (not yet)");
    UpdateConfig hot = config(loss, corpora.soft);
    hot.temperature_given = true;  // 2.0, as a recipe naming it would say
    EXPECT_ERROR_CONTAINS(UpdateCompiler(hot).Compile(model),
                          "the corpus was distilled at temperature 1.5");
    UpdateConfig wide = config(loss, corpora.soft);
    wide.soft_k = k + 1;
    EXPECT_ERROR_CONTAINS(UpdateCompiler(wide).Compile(model),
                          "config soft_k 4 contradicts the corpus's top-k 3");
    EXPECT_ERROR_CONTAINS(
        UpdateCompiler(config(loss, corpora.plain)).Compile(model),
        "the corpus carries no teacher distribution");
  }
  // A soft corpus under a loss that does not train on it: the plan would
  // refuse its own corpus. (The plain and masked corpora compile under
  // cross-entropy, so the refusal is the teacher block's.)
  EXPECT_ERROR_CONTAINS(
      UpdateCompiler(config(LossKind::kSoftmaxXEnt, corpora.soft))
          .Compile(model),
      "which only --loss ctx-kl or xent+ctx-kl trains on");
  ASSERT_OK(UpdateCompiler(config(LossKind::kSoftmaxXEnt, corpora.plain))
                .Compile(model));
  ASSERT_OK(UpdateCompiler(config(LossKind::kSoftmaxXEnt, corpora.masked))
                .Compile(model));
  // The recipe says what the plan is: two corpora that differ in the
  // teacher's top-k alone decide two plans — and two recipe hashes — under
  // one config that names no k.
  seeml::testing::ScopedTempDir other;
  const CtxKlCorpora narrow = WriteCtxKlCorpora(other, vocab, seq, 6, k - 1, T);
  ASSERT_FALSE(narrow.soft.empty());
  ASSERT_OK_AND_ASSIGN(
      CompiledUpdate k3,
      UpdateCompiler(config(LossKind::kCtxKl, corpora.soft)).Compile(model));
  ASSERT_OK_AND_ASSIGN(
      CompiledUpdate k2,
      UpdateCompiler(config(LossKind::kCtxKl, narrow.soft)).Compile(model));
  EXPECT_EQ(HeaderOf(k2).label_bytes, uint64_t{batch} * (8 + 8 * (k - 1)));
  EXPECT_NE(k3.recipe_hash, k2.recipe_hash);
}

TEST(UpdateCompiler, CtxKlHoldsTheTeachersIdsAtCompile) {
  // Review 2026-12-14: the compile narrowed the id bound for the soft
  // teacher block and then held only the class labels to it, so a corpus
  // whose teacher names a class the head does not have — or keeps every
  // class and still carries a rest mass — compiled, was pinned, and was
  // then refused by every Train and Evaluate. The device's rule for the
  // block (VerifySoftLabels), held at compile.
  seeml::testing::ScopedTempDir dir;
  const int64_t vocab = 11, seq = 4, batch = 8;
  const SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, seq, 12, 57);
  const uint64_t records = 6, rows = records * static_cast<uint64_t>(seq);
  std::vector<int32_t> tokens(records * static_cast<uint64_t>(seq + 1));
  for (size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<int32_t>((7 * i + 3) % static_cast<size_t>(vocab));
  const auto write = [&](const char* name, uint32_t k, std::vector<int32_t> ids,
                         std::vector<float> probs,
                         std::vector<float> rest) -> std::string {
    seeml::update_rt::SoftLabels labels{k, std::bit_cast<uint32_t>(1.0f),
                                        std::move(ids), std::move(probs),
                                        std::move(rest)};
    auto ds = seeml::update_rt::Dataset::FromTokens(
        tokens, records, static_cast<uint64_t>(seq), {}, 0, std::move(labels));
    if (!ds || !ds->SaveToFile(dir.File(name))) return {};
    return dir.File(name);
  };
  const auto config = [&](const std::string& data) {
    UpdateConfig c = BaseConfig(batch);
    c.loss = LossKind::kCtxKl;
    c.data_path = data;
    return c;
  };
  // A sound teacher at k = 2: ids {0, 1}, 0.5 and 0.25, a quarter left.
  const uint32_t k = 2;
  std::vector<int32_t> ids(rows * k);
  std::vector<float> probs(rows * k), rest(rows, 0.25f);
  for (uint64_t r = 0; r < rows; ++r) {
    ids[r * k] = 0;
    ids[r * k + 1] = 1;
    probs[r * k] = 0.5f;
    probs[r * k + 1] = 0.25f;
  }
  const std::string sound = write("sound.sds", k, ids, probs, rest);
  ASSERT_FALSE(sound.empty());
  ASSERT_OK(UpdateCompiler(config(sound)).Compile(model));
  // One teacher id at the head's width, in the last position of the corpus.
  std::vector<int32_t> wide = ids;
  wide[(rows - 1) * k + 1] = static_cast<int32_t>(vocab);
  const std::string past = write("past.sds", k, wide, probs, rest);
  ASSERT_FALSE(past.empty());
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config(past)).Compile(model),
                        "teacher id 11");
  // A teacher that keeps every class and still carries a rest mass.
  const uint32_t all = static_cast<uint32_t>(vocab);
  std::vector<int32_t> every(rows * all);
  std::vector<float> spread(rows * all, 0.9f / static_cast<float>(vocab));
  for (uint64_t r = 0; r < rows; ++r)
    for (uint32_t j = 0; j < all; ++j)
      every[r * all + j] = static_cast<int32_t>(j);
  const std::string full =
      write("full.sds", all, every, spread, std::vector<float>(rows, 0.1f));
  ASSERT_FALSE(full.empty());
  EXPECT_ERROR_CONTAINS(UpdateCompiler(config(full)).Compile(model),
                        "leaves no rest mass");
}

TEST(UpdateCompiler, CtxKlHoldsTheTokensToTheHeadAtCompile) {
  // The compile half of the rule the device holds (VerifyFeederContract;
  // review 2026-12-16): under ctx-kl the next-token labels sit beside the
  // teacher's ids and index the head as they do, so a head narrower than
  // the table bounds the tokens. The test above cannot tell the head from
  // the table (its head is the table's width); here the reviewer's case:
  // a 50-row table, a 10-class head, every teacher id below 10. A token 42
  // is refused, naming the head; lowered to 9, the corpus compiles. The
  // device's half runs the same case through Train (update_engine_test).
  seeml::testing::ScopedTempDir dir;
  const int64_t table_rows = 50, classes = 10, seq = 4, batch = 8;
  const SmfModel model = seeml::testing::MakeTinyTokenDecoder(
      table_rows, 8, 2, seq, 12, 57, /*head=*/classes);
  const uint64_t records = 4, rows = records * static_cast<uint64_t>(seq);
  const uint32_t k = 2;
  std::vector<int32_t> tokens(records * static_cast<uint64_t>(seq + 1));
  for (size_t i = 0; i < tokens.size(); ++i)
    tokens[i] =
        static_cast<int32_t>((7 * i + 3) % static_cast<size_t>(classes));
  std::vector<int32_t> ids(rows * k);
  std::vector<float> probs(rows * k), rest(rows, 0.25f);
  for (uint64_t r = 0; r < rows; ++r) {
    ids[r * k] = 0;
    ids[r * k + 1] = 1;
    probs[r * k] = 0.5f;
    probs[r * k + 1] = 0.25f;
  }
  // The corpus with `token` at position 1, compiled under ctx-kl.
  const auto compile = [&](int32_t token)
      -> std::expected<seeml::update::CompiledUpdate, std::string> {
    std::vector<int32_t> t = tokens;
    t[1] = token;
    seeml::update_rt::SoftLabels labels{k, std::bit_cast<uint32_t>(1.0f), ids,
                                        probs, rest};
    auto ds = seeml::update_rt::Dataset::FromTokens(std::move(t), records,
                                                    static_cast<uint64_t>(seq),
                                                    {}, 0, std::move(labels));
    const std::string path = dir.File("token" + std::to_string(token) + ".sds");
    if (!ds || !ds->SaveToFile(path))
      return std::unexpected(std::string("the test corpus was not written"));
    UpdateConfig c = BaseConfig(batch);
    c.loss = LossKind::kCtxKl;
    c.data_path = path;
    return UpdateCompiler(c).Compile(model);
  };
  const auto refused = compile(42);
  EXPECT_ERROR_CONTAINS(refused, "token id 42 at position 1 outside [0, 10)");
  EXPECT_ERROR_CONTAINS(refused, "the head [10 classes]");
  EXPECT_OK(compile(9));
}

TEST(UpdateCompiler, CtxKlStatesItsTeacherOnTheAnalysisScreen) {
  // The report's analysis screen carries the plan's soft_k and
  // soft_temperature — the values the plan trains against, the corpus's
  // when it took one (k = 3 at T = 1.5 over a config left at 2.0) and the
  // config's without — and no plan of any other loss gains a row, so every
  // existing report keeps its bytes.
  seeml::testing::ScopedTempDir dir;
  const int64_t vocab = 11, seq = 4, batch = 8;
  const SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, seq, 12, 57);
  const CtxKlCorpora corpora = WriteCtxKlCorpora(dir, vocab, seq, 6, 3, 1.5f);
  ASSERT_FALSE(corpora.soft.empty());
  const auto count = [](const Screen& s, const char* key) {
    const StatValue* v = s.Get(key);
    return v && std::holds_alternative<uint64_t>(*v) ? std::get<uint64_t>(*v)
                                                     : UINT64_MAX;
  };
  const auto real = [](const Screen& s, const char* key) {
    const StatValue* v = s.Get(key);
    return v && std::holds_alternative<double>(*v) ? std::get<double>(*v)
                                                   : -1.0;
  };
  UpdateConfig fed = BaseConfig(batch);
  fed.loss = LossKind::kCtxKl;
  fed.data_path = corpora.soft;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate from_corpus,
                       UpdateCompiler(fed).Compile(model));
  const Screen& an = from_corpus.screens.analysis;
  EXPECT_EQ(count(an, "soft_k"), 3u);
  EXPECT_EQ(real(an, "soft_temperature"), 1.5);
  EXPECT_STR_CONTAINS(an.Json(0), "\"soft_k\": 3");
  EXPECT_STR_CONTAINS(an.Json(0), "\"soft_temperature\": 1.5");
  EXPECT_TRUE(an.Problems().empty());
  ASSERT_OK_AND_ASSIGN(
      CompiledUpdate from_config,
      UpdateCompiler(CtxKlConfig(batch, LossKind::kXEntPlusCtxKl, 4, 2.0f))
          .Compile(model));
  EXPECT_EQ(count(from_config.screens.analysis, "soft_k"), 4u);
  EXPECT_EQ(real(from_config.screens.analysis, "soft_temperature"), 2.0);
  // Cross-entropy over the same records, and the in-plan KL: no row.
  UpdateConfig xent = BaseConfig(batch);
  xent.data_path = corpora.plain;
  SmfModel teacher =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, seq, 12, 58);
  UpdateConfig kl = BaseConfig(batch);
  kl.loss = LossKind::kXEntPlusKL;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate plain,
                       UpdateCompiler(xent).Compile(model));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate distilled,
                       UpdateCompiler(kl).Compile(model, &teacher));
  for (const CompiledUpdate* c : {&plain, &distilled}) {
    EXPECT_TRUE(c->screens.analysis.Get("soft_k") == nullptr);
    EXPECT_TRUE(c->screens.analysis.Get("soft_temperature") == nullptr);
    const std::string json = c->screens.analysis.Json(0);
    EXPECT_TRUE(json.find("soft_") == std::string::npos);
    EXPECT_TRUE(RenderCompileScreens(c->screens, true).find("teacher top-k") ==
                std::string::npos);
  }
  EXPECT_STR_CONTAINS(RenderCompileScreens(from_corpus.screens, false),
                      "teacher top-k");
}

TEST(UpdateCompiler, CtxKlFeedsTheResolvedRecipeTheTemperatureItTrainsAt) {
  // Two configs that compile the same plan share a recipe hash; the hash
  // moves with the temperature the plan trains at, and with k (the label
  // slot, so the bytes).
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(11, 8, 2, 4, 12, 56);
  const auto compile = [&](uint32_t k, float T) {
    return UpdateCompiler(CtxKlConfig(8, LossKind::kCtxKl, k, T))
        .Compile(model);
  };
  ASSERT_OK_AND_ASSIGN(CompiledUpdate a, compile(3, 2.0f));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate b, compile(3, 2.0f));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate hot, compile(3, 1.0f));
  ASSERT_OK_AND_ASSIGN(CompiledUpdate wide, compile(5, 2.0f));
  EXPECT_TRUE(a.plan == b.plan);
  EXPECT_EQ(a.recipe_hash, b.recipe_hash);
  EXPECT_NE(a.recipe_hash, hot.recipe_hash);
  EXPECT_FALSE(a.plan == wide.plan);
  EXPECT_NE(a.recipe_hash, wide.recipe_hash);  // two k, two recipes
  EXPECT_EQ(HeaderOf(wide).label_bytes, 8u * (8 + 8 * 5));
}

TEST(UpdateCompiler, ContextDistillationIsNeverSegmentMasked) {
  // A soft corpus's teacher read each window whole, so its targets after a
  // document boundary are conditioned on the documents before it; a masked
  // student would be trained on what it cannot see. Over a corpus whose
  // windows hold two documents — the corpus the cross-entropy compile
  // masks — `auto` compiles the ctx-kl plan unmasked and says why, `on` is
  // refused, and `off` compiles as it always did.
  const int64_t seq = 8, vocab = 16;
  const int32_t eos = 5;
  const uint32_t k = 3;
  SmfModel model =
      seeml::testing::MakeTinyTokenDecoder(vocab, 8, 2, seq, 16, 41);
  std::vector<uint8_t> head;
  for (uint32_t x :
       {0x4B544D53u, 1u, 1u, 1u, 0u, 16u, 0u, 0u, static_cast<uint32_t>(eos),
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u})
    for (int i = 0; i < 4; ++i) head.push_back((x >> (8 * i)) & 0xFF);
  model.tokenizer = head;
  seeml::testing::ScopedTempDir dir;
  // Six records of S + 1 ids, an EOS mid-window in record 2; written plain
  // and with a teacher.
  std::vector<int32_t> ids(6 * (seq + 1), 1);
  ids[2 * (seq + 1) + 3] = eos;
  const seeml::testing::SoftTeacherBlock block =
      seeml::testing::MakeSoftTeacher(6 * static_cast<uint64_t>(seq),
                                      static_cast<uint64_t>(vocab), k, 61);
  auto plain = seeml::update_rt::Dataset::FromTokens(ids, 6, seq, {},
                                                     model.TokenizerHash());
  auto soft = seeml::update_rt::Dataset::FromTokens(
      ids, 6, seq, {}, model.TokenizerHash(),
      seeml::update_rt::SoftLabels{k, std::bit_cast<uint32_t>(1.0f), block.ids,
                                   block.probs, block.rest});
  ASSERT_TRUE(plain.has_value() && soft.has_value());
  ASSERT_TRUE(plain->SaveToFile(dir.File("plain.sds")));
  ASSERT_TRUE(soft->SaveToFile(dir.File("soft.sds")));
  auto masked_ops = [](const CompiledUpdate& c) {
    size_t n = 0;
    for (const auto& program : {TrainProgramOf(c), EvalProgramOf(c)})
      n += CountOpcode(program, OpCode::kAttnFwdSeg) +
           CountOpcode(program, OpCode::kAttnFwdTiledSeg) +
           CountOpcode(program, OpCode::kSegmentStarts);
    return n;
  };
  auto row = [](const CompiledUpdate& c) { return c.screens.analysis.Json(0); };

  // The control: the same records under the cross-entropy are masked.
  UpdateConfig xent = BaseConfig(16);
  xent.data_path = dir.File("plain.sds");
  ASSERT_OK_AND_ASSIGN(CompiledUpdate control,
                       UpdateCompiler(xent).Compile(model));
  EXPECT_TRUE(masked_ops(control) > 0);
  EXPECT_STR_CONTAINS(row(control),
                      "1 of 6 window(s) hold more than one document");

  for (const LossKind loss : {LossKind::kCtxKl, LossKind::kXEntPlusCtxKl}) {
    UpdateConfig cfg = BaseConfig(16);
    cfg.loss = loss;
    cfg.data_path = dir.File("soft.sds");
    EXPECT_TRUE(cfg.segment_mask == SegmentMaskKind::kAuto);
    ASSERT_OK_AND_ASSIGN(CompiledUpdate automatic,
                         UpdateCompiler(cfg).Compile(model));
    EXPECT_EQ(masked_ops(automatic), 0u);
    EXPECT_TRUE(CountOpcode(TrainProgramOf(automatic), OpCode::kAttnFwd) > 0);
    EXPECT_STR_CONTAINS(row(automatic),
                        "1 of 6 window(s) hold more than one document, and "
                        "the corpus's teacher attended across them");
    // `on` is refused by name, for both attention families.
    for (const AttentionKind family :
         {AttentionKind::kCached, AttentionKind::kTiled}) {
      UpdateConfig on = cfg;
      on.segment_mask = SegmentMaskKind::kOn;
      on.attention = family;
      EXPECT_ERROR_CONTAINS(
          UpdateCompiler(on).Compile(model),
          "--segment-mask on with a context-distillation loss");
    }
    // `off` is the plan `auto` chose: the same four programs, word for word.
    UpdateConfig off = cfg;
    off.segment_mask = SegmentMaskKind::kOff;
    ASSERT_OK_AND_ASSIGN(CompiledUpdate forced_off,
                         UpdateCompiler(off).Compile(model));
    EXPECT_EQ(masked_ops(forced_off), 0u);
    using seeml::update_rt::DecodedPlan;
    using seeml::update_rt::DecodePlan;
    ASSERT_OK_AND_ASSIGN(
        const DecodedPlan a,
        DecodePlan(automatic.plan.data(), automatic.plan.size()));
    ASSERT_OK_AND_ASSIGN(
        const DecodedPlan b,
        DecodePlan(forced_off.plan.data(), forced_off.plan.size()));
    for (const auto program : {&DecodedPlan::train, &DecodedPlan::merge,
                               &DecodedPlan::eval, &DecodedPlan::step}) {
      ASSERT_EQ((a.*program).size(), (b.*program).size());
      EXPECT_TRUE(
          (a.*program).empty() ||
          std::memcmp((a.*program).data(), (b.*program).data(),
                      (a.*program).size() * sizeof(UpdateInstruction)) == 0);
    }
  }
}

}  // namespace
