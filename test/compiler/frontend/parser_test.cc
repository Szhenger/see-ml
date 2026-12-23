// =============================================================================
// ForwardBuilder tests: SMF -> forward SIR import, semantic analysis
// (rank / inner-dimension / bias-width checks), weight caching, and the
// teacher-prefix namespacing used by distillation.
// =============================================================================

#include <bit>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "compiler/frontend/computation/parser.h"
#include "compiler/frontend/topology/sema.h"
#include "compiler/frontend/representation/sir.h"
#include "source/language/model_format.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"

namespace {

using namespace seeml::update;
namespace sir = seeml::sir;
using seeml::testing::AsBytes;
using seeml::testing::AsPayload;
using seeml::testing::MakeMlp;
using seeml::testing::MakeTiedMlp;

constexpr int64_t kBatch = 4;

sir::Value* AddInput(sir::Block& block, int64_t in_dim) {
  return block.addArgument(sir::DataType::F32, sir::Shape{kBatch, in_dim});
}

size_t CountOps(sir::Block& block, std::string_view mnemonic) {
  size_t n = 0;
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() == mnemonic) ++n;
  });
  return n;
}

TEST(ForwardBuilder, BuildsMlpGraph) {
  SmfModel model = MakeMlp(6, 10, 3, 1);
  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 6);

  ASSERT_OK_AND_ASSIGN(
      sir::Value * out,
      BuildForward(block, model, "", build.input, kBatch, build));
  EXPECT_TRUE(out->shape() == sir::Shape({kBatch, 3}));
  EXPECT_EQ(out->id(), "logits");
  EXPECT_TRUE(block.validate());

  // 5 SMF ops import 1:1 plus one sc_mem.weight per constant tensor.
  EXPECT_EQ(CountOps(block, "sc_high.matmul"), 2u);
  EXPECT_EQ(CountOps(block, "sc_high.add_bias"), 2u);
  EXPECT_EQ(CountOps(block, "sc_high.relu"), 1u);
  EXPECT_EQ(CountOps(block, "sc_mem.weight"), 4u);
  EXPECT_EQ(build.weight_sources.size(), 4u);

  // Every materialized weight tracks its SMF tensor for rodata packing.
  for (const auto& [value, tensor] : build.weight_sources) {
    EXPECT_TRUE(tensor->is_const);
    EXPECT_EQ(value->id(), tensor->name);
  }
}

TEST(ForwardBuilder, CachesTiedWeights) {
  SmfModel model = MakeTiedMlp(4, 2);
  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);

  ASSERT_OK(BuildForward(block, model, "", build.input, kBatch, build));
  // Both MatMuls reference "w"; it must materialize exactly once so the
  // compiler emits one adapter / one rodata copy / one emit entry.
  EXPECT_EQ(CountOps(block, "sc_mem.weight"), 1u);
  EXPECT_EQ(build.weight_sources.size(), 1u);
}

TEST(ForwardBuilder, PrefixNamespacesValueIds) {
  SmfModel model = MakeMlp(6, 10, 3, 3);
  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 6);

  ASSERT_OK_AND_ASSIGN(
      sir::Value * out,
      BuildForward(block, model, "t::", build.input, kBatch, build));
  EXPECT_EQ(out->id(), "t::logits");
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() == "sc_mem.weight")
      EXPECT_TRUE(op->result(0)->id().starts_with("t::"));
  });
}

TEST(ForwardBuilder, SharedInputSupportsStudentPlusTeacher) {
  SmfModel student = MakeMlp(6, 10, 3, 4);
  SmfModel teacher = MakeMlp(6, 14, 3, 5);
  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 6);

  ASSERT_OK(BuildForward(block, student, "", build.input, kBatch, build));
  ASSERT_OK(BuildForward(block, teacher, "t::", build.input, kBatch, build));
  EXPECT_TRUE(block.validate());
  EXPECT_EQ(build.weight_sources.size(), 8u);
  EXPECT_EQ(build.input->users().size(), 2u);  // one MatMul per subgraph
}

TEST(ForwardBuilder, RejectsNonConstWeight) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  // "w" is present but not a constant — an activation-shaped tensor where
  // a weight must be (CR3 #144 F26: the old test left "w" out, and the
  // missing-tensor branch answered for the non-constant one).
  model.tensors.push_back({.name = "w", .dims = {4, 3}, .is_const = false});
  model.ops.push_back({SmfOpKind::kMatMul, "mm", {"x", "w"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "not a constant tensor");
}

TEST(ForwardBuilder, RejectsMissingWeightByName) {
  // The other branch: a weight the model does not carry at all says so,
  // apart from the non-constant case above.
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.ops.push_back({SmfOpKind::kMatMul, "mm", {"x", "w"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "not a tensor of the model");
}

TEST(ForwardBuilder, RejectsRank1MatMulOperand) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.tensors.push_back({.name = "w",
                           .dims = {4},
                           .is_const = true,
                           .data = AsPayload({1, 2, 3, 4})});
  model.tensors.back().byte_size = model.tensors.back().data.size();
  model.ops.push_back({SmfOpKind::kMatMul, "mm", {"x", "w"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build), "rank-2");
}

TEST(ForwardBuilder, RejectsInnerDimensionMismatch) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.tensors.push_back({.name = "w",
                           .dims = {3, 2},
                           .is_const = true,
                           .data = AsPayload({1, 2, 3, 4, 5, 6})});
  model.tensors.back().byte_size = model.tensors.back().data.size();
  model.ops.push_back({SmfOpKind::kMatMul, "mm", {"x", "w"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "inner dimensions disagree");
}

TEST(ForwardBuilder, RejectsBiasWidthMismatch) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.tensors.push_back({.name = "b",
                           .dims = {3},  // input's last dim is 4
                           .is_const = true,
                           .data = AsPayload({1, 2, 3})});
  model.tensors.back().byte_size = model.tensors.back().data.size();
  model.ops.push_back({SmfOpKind::kAddBias, "ab", {"x", "b"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build), "bias width");
}

TEST(ForwardBuilder, RejectsWrongOperandCount) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.ops.push_back({SmfOpKind::kMatMul, "mm", {"x"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "needs 2 inputs");
}

TEST(ForwardBuilder, RejectsMissingOutput) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "never_produced";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.ops.push_back({SmfOpKind::kRelu, "r", {"x"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "was never produced");
}

TEST(ForwardBuilder, RejectsAnOutputThatIsNotRankTwoWithAStaticWidth) {
  // The output proof (VerifyModel's last step): loss grafting reads the
  // output as [rows, classes], so a rank-1 output — an activation of a
  // rank-1 constant — and an output whose width is not a positive constant
  // are diagnostics here, not an out-of-range read later. Until 2026-11-19
  // no test asserted either: ignoring the proof's result passed every suite.
  auto model_over = [](std::vector<int64_t> dims, size_t floats) {
    SmfModel model;
    model.input_name = "x";
    model.output_name = "y";
    model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
    model.tensors.push_back(
        {.name = "w",
         .dims = std::move(dims),
         .is_const = true,
         .data = AsPayload(std::vector<float>(floats, 1.0f))});
    model.tensors.back().byte_size = model.tensors.back().data.size();
    model.ops.push_back({SmfOpKind::kRelu, "r", {"w"}, "y"});
    return model;
  };
  {
    sir::Block block;
    GraphBuild build;
    build.input = AddInput(block, 4);
    EXPECT_ERROR_CONTAINS(
        BuildForward(block, model_over({4}, 4), "", build.input, kBatch, build),
        "must be rank-2 [batch, classes], got rank 1");
  }
  {
    sir::Block block;
    GraphBuild build;
    build.input = AddInput(block, 4);
    EXPECT_ERROR_CONTAINS(BuildForward(block, model_over({2, 0}, 0), "",
                                       build.input, kBatch, build),
                          "width must be static and positive");
  }
}

TEST(ForwardBuilder, RejectsNonPositiveBatch) {
  SmfModel model = MakeMlp(6, 10, 3, 1);
  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 6);
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 0, build),
                        "batch must be at least 1");
}

TEST(ForwardBuilder, RejectsDuplicateOutputName) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.ops.push_back({SmfOpKind::kRelu, "r1", {"x"}, "y"});
  model.ops.push_back({SmfOpKind::kRelu, "r2", {"x"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "redefines an existing value");
}

TEST(ForwardBuilder, RejectsATensorDeclaringMoreThanItHolds) {
  // Review 2026-11-25: byte_size is what the passes sweep from the
  // payload's first byte; a model built in memory was never held to it.
  SmfModel model = seeml::testing::MakeMlp(4, 5, 3, 1);
  ASSERT_OK(seeml::update::sema::VerifyModel(model, kBatch));
  for (SmfTensor& t : model.tensors)
    if (t.is_const) {
      t.byte_size = t.data.size() + 64;
      break;
    }
  EXPECT_ERROR_CONTAINS(seeml::update::sema::VerifyModel(model, kBatch),
                        "bytes and holds");
}

TEST(ForwardBuilder, RejectsAnInputThatIsNeitherTokenIdsNorFeatureRows) {
  // Reviews 2026-12-08 (B4) and 2026-12-21 (S01-1): sema read the input's
  // last dim alone, so a rank-3 input, a static leading dim and a rank-1
  // static input each compiled as "4 features per row" at the compiled
  // batch — another model than the file declares, with no diagnostic.
  const std::vector<std::vector<int64_t>> shapes = {{-1, 3, 4}, {7, 4}, {4}};
  for (const std::vector<int64_t>& dims : shapes) {
    SmfModel model = seeml::testing::MakeMlp(4, 5, 3, 1);
    ASSERT_OK(seeml::update::sema::VerifyModel(model, kBatch));
    for (SmfTensor& t : model.tensors)
      if (t.name == model.input_name) t.dims = dims;
    EXPECT_ERROR_CONTAINS(seeml::update::sema::VerifyModel(model, kBatch),
                          "token ids [-1] or feature rows [-1, width]");
  }
}

TEST(ForwardBuilder, RejectsAConstantWhoseSizeIsNotItsPayloadAndItsDims) {
  // Reviews 2026-12-08 (B5) and 2026-12-21 (S03-1, S01-2): the door held
  // byte_size to the payload only when byte_size was not zero, and held dims
  // to neither. The backend packs a weight by byte_size and the instruction
  // stream reads it by dims, so a constant declaring nothing packed nothing:
  // with an int8 base a small model compiled to a plan the device accepts
  // whose weights were its own column scales.
  using Edit = void (*)(SmfTensor&);
  const Edit edits[] = {
      [](SmfTensor& t) { t.byte_size = 0; },  // declares nothing, holds all
      [](SmfTensor& t) {                      // holds more than its dims
    t.data.resize(t.data.size() + sizeof(float));
    t.byte_size = t.data.size();
  },
      [](SmfTensor& t) {  // holds less than its dims
    t.data.resize(t.data.size() - sizeof(float));
    t.byte_size = t.data.size();
  }};
  for (const Edit edit : edits) {
    SmfModel model = seeml::testing::MakeMlp(4, 5, 3, 1);
    ASSERT_OK(seeml::update::sema::VerifyModel(model, kBatch));
    for (SmfTensor& t : model.tensors)
      if (t.is_const) {
        edit(t);
        break;
      }
    EXPECT_ERROR_CONTAINS(seeml::update::sema::VerifyModel(model, kBatch),
                          "bytes and holds");
  }
}

TEST(ForwardBuilder, RejectsAnOperatorNothingReads) {
  // Review 2026-11-25: a dead MatMul over a frozen weight was an eligible
  // LoRA site, so the model failed three passes later with "no gradient
  // reached 'w3.lora_A'". The operator is named here instead.
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.ops.push_back({SmfOpKind::kRelu, "r1", {"x"}, "y"});
  model.ops.push_back({SmfOpKind::kRelu, "r2", {"x"}, "dead"});
  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "output 'dead' is never read");
}

TEST(ForwardBuilder, RejectsNamesTheCompilerDerives) {
  // Review 2026-11-25: a model value named like one the passes create
  // beside another model value collided in the SIR value table and was
  // reported as "SIR invariants violated after pass 'lora-graft'".
  auto build_with = [](const std::string& hidden,
                       const std::string& first = "w2") {
    SmfModel model;
    model.input_name = "x";
    model.output_name = "y";
    model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
    model.ops.push_back({SmfOpKind::kRelu, "r0", {"x"}, first});
    model.ops.push_back({SmfOpKind::kRelu, "r1", {first}, hidden});
    model.ops.push_back({SmfOpKind::kRelu, "r2", {hidden}, "y"});
    sir::Block block;
    GraphBuild build;
    build.input = AddInput(block, 4);
    return BuildForward(block, model, "", build.input, kBatch, build);
  };
  for (const char* derived :
       {"w2.lora_out", "w2.lora_A", "w2.lora_B.adam_m", "w2.d3", "w2.grad_acc",
        "w2.grad_acc2", "w2.remat"})
    EXPECT_ERROR_CONTAINS(build_with(derived), "compiler derives from 'w2'");
  EXPECT_ERROR_CONTAINS(build_with("grad_sqnorm"), "a value of its own");
  EXPECT_ERROR_CONTAINS(build_with("loss.total"), "namespace 'loss.'");
  // A suffix is only a collision beside the value it would be derived
  // from: these are a model's own names.
  for (const char* free_name : {"w2.d", "block.delta", "w9.lora_A", "w2.dx"})
    EXPECT_OK(build_with(free_name));
  // Every stem on the way down is a candidate, not only the shortest: a
  // model's own `block.delta` (no `block` exists) is a value the compiler
  // derives from like any other.
  EXPECT_ERROR_CONTAINS(build_with("block.delta.lora_A", "block.delta"),
                        "compiler derives from 'block.delta'");
  EXPECT_ERROR_CONTAINS(
      build_with("block.lora_B.lora_A.adam_m", "block.lora_B"),
      "compiler derives from 'block.lora_B'");
  EXPECT_OK(build_with("other", "block.delta"));
  // ... and so is a value the parser creates beside an operator's output:
  // autodiff names the adjoint of an RMSNorm's `<y>.rstd` after it.
  SmfModel normed;
  normed.input_name = "x";
  normed.output_name = "y";
  normed.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  normed.tensors.push_back({.name = "g", .dims = {4}, .is_const = true});
  normed.ops.push_back({SmfOpKind::kRmsNorm, "n0", {"x", "g"}, "h"});
  normed.ops.push_back({SmfOpKind::kRelu, "r1", {"h"}, "h.rstd.d3"});
  normed.ops.push_back({SmfOpKind::kRelu, "r2", {"h.rstd.d3"}, "y"});
  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, normed, "", build.input, kBatch, build),
      "compiler derives from 'h.rstd'");
}

TEST(ForwardBuilder, RejectsOutputShadowingTensorName) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "w";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.tensors.push_back({.name = "w", .dims = {4}, .is_const = true});
  model.ops.push_back({SmfOpKind::kRelu, "r1", {"x"}, "w"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "redefines an existing value");
}

TEST(ForwardBuilder, RejectsUseBeforeProduction) {
  // "h" is produced by the second op but consumed by the first: the parser
  // must name the topological-order violation, not claim "h" is missing.
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.ops.push_back({SmfOpKind::kRelu, "r1", {"h"}, "y"});
  model.ops.push_back({SmfOpKind::kRelu, "r2", {"x"}, "h"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "before it is produced");
}

TEST(ForwardBuilder, RejectsWeightAsModelOutput) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "w";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.tensors.push_back({.name = "w", .dims = {4}, .is_const = true});
  model.ops.push_back({SmfOpKind::kRelu, "r1", {"x"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "was never produced by an operation");
}

TEST(ForwardBuilder, RejectsInputAsModelOutput) {
  SmfModel model;
  model.input_name = "x";
  model.output_name = "x";
  model.tensors.push_back({.name = "x", .dims = {-1, 4}, .is_const = false});
  model.ops.push_back({SmfOpKind::kRelu, "r1", {"x"}, "y"});

  sir::Block block;
  GraphBuild build;
  build.input = AddInput(block, 4);
  EXPECT_ERROR_CONTAINS(
      BuildForward(block, model, "", build.input, kBatch, build),
      "was never produced by an operation");
}

TEST(ForwardBuilder, ConcurrentDisjointBuildsAreSafe) {
  // The documented contract: one shared const model, but each thread owns its
  // (block, build, input). Threads only record; assertions run after the
  // join (the test framework's recorders are not thread-safe).
  SmfModel model = MakeMlp(6, 10, 3, 1);
  constexpr size_t kThreads = 4;
  bool built[kThreads] = {};
  bool valid[kThreads] = {};
  size_t op_count[kThreads] = {};

  std::vector<std::thread> builders;
  for (size_t t = 0; t < kThreads; ++t)
    builders.emplace_back([&, t] {
      sir::Block block;
      GraphBuild build;
      build.input = AddInput(block, 6);
      auto out = BuildForward(block, model, "", build.input, kBatch, build);
      built[t] = out.has_value();
      valid[t] = block.validate();
      op_count[t] = block.numOps();
    });
  for (std::thread& t : builders) t.join();

  for (size_t t = 0; t < kThreads; ++t) {
    EXPECT_TRUE(built[t]);
    EXPECT_TRUE(valid[t]);
    EXPECT_EQ(op_count[t], op_count[0]);
  }
  EXPECT_TRUE(op_count[0] > 0);
}

// --- Transformer vocabulary (SMF v3) -----------------------------------------

TEST(ForwardBuilder, BuildsTransformerDecoder) {
  // batch 8 = 2 sequences of seq_len 4; dim 8, 2 heads (head width 4, even).
  SmfModel model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 7);
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{8, 8});

  ASSERT_OK_AND_ASSIGN(sir::Value * out,
                       BuildForward(block, model, "", build.input, 8, build));
  EXPECT_TRUE(out->shape() == sir::Shape({8, 3}));
  EXPECT_TRUE(block.validate());
  EXPECT_EQ(CountOps(block, "sc_high.rms_norm"), 3u);
  EXPECT_EQ(CountOps(block, "sc_high.rope"), 2u);
  EXPECT_EQ(CountOps(block, "sc_high.attention"), 1u);
  EXPECT_EQ(CountOps(block, "sc_high.add"), 2u);

  // The attention op carries the probability cache as a second result:
  // [rows * heads, seq_len] = [16, 4].
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() != "sc_high.attention") return;
    EXPECT_EQ(op->numResults(), 2u);
    EXPECT_TRUE(op->result(1)->shape() == sir::Shape({16, 4}));
    EXPECT_EQ(op->getAttrAs<int64_t>("heads").value_or(0), 2);
    EXPECT_EQ(op->getAttrAs<int64_t>("seq").value_or(0), 4);
  });
}

TEST(ForwardBuilder, RejectsAttentionWithIndivisibleHeads) {
  SmfModel model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 7);
  for (auto& op : model.ops)
    if (op.kind == SmfOpKind::kAttention) op.attr0 = 3;  // 3 does not divide 8
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{8, 8});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 8, build),
                        "not divisible by num_heads");
}

TEST(ForwardBuilder, RejectsSequenceOpsWithoutSeqLen) {
  SmfModel model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 7);
  model.seq_len = 0;  // the model forgot to declare its sequence geometry
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{8, 8});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 8, build),
                        "declares no seq_len");
}

TEST(ForwardBuilder, BuildsTokenDecoderThroughEmbedding) {
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, 4, 12, 7);
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::I32, sir::Shape{8});
  ASSERT_OK_AND_ASSIGN(sir::Value * out,
                       BuildForward(block, model, "", build.input, 8, build));
  EXPECT_TRUE(out->shape() == sir::Shape({8, 16}));  // [rows, vocab]
  EXPECT_TRUE(block.validate());
  EXPECT_EQ(CountOps(block, "sc_high.embedding"), 1u);
}

TEST(ForwardBuilder, RejectsFloatConsumerOfTokenInput) {
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, 4, 12, 7);
  // A residual add reading the raw token input would treat ids as floats.
  for (auto& op : model.ops)
    if (op.name == "res1") op.inputs[0] = "x";
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::I32, sir::Shape{8});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 8, build),
                        "only Embedding may read");
}

TEST(ForwardBuilder, RejectsEmbeddingTableThatIsNotAWeight) {
  // A computed-activation table (rank-2 F32) would compile clean — autodiff
  // skips the frozen embedding — then fail every load at the validator's
  // rodata check. Reject it at the model, not the plan.
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, 4, 12, 7);
  // Declare a non-const rank-2 tensor and point the table at it: bound up
  // front (so topological order passes), but not a frozen weight.
  model.tensors.push_back(
      {.name = "io_table", .dims = {16, 8}, .is_const = false});
  for (auto& op : model.ops)
    if (op.kind == SmfOpKind::kEmbedding) op.inputs[1] = "io_table";
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::I32, sir::Shape{8});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 8, build),
                        "must be a frozen weight");
}

TEST(ForwardBuilder, RejectsEmbeddingWithoutTokenInput) {
  SmfModel model = seeml::testing::MakeTinyTokenDecoder(16, 8, 2, 4, 12, 7);
  model.tensors[0].dims = {-1, 8};  // input demoted back to feature rows
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{8, 8});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 8, build),
                        "rank-1 dynamic");
}

TEST(ForwardBuilder, RejectsSeqLenPastInt64) {
  // Hostile u64 seq_len past INT64_MAX would wrap negative through the
  // int64 casts (rows % -1 == 0 accepts every batch) and reach the parser
  // as a negative probs dim; sema must refuse it in unsigned arithmetic.
  SmfModel model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 7);
  model.seq_len = ~0ULL;
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{8, 8});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 8, build),
                        "does not fit a signed 64-bit");
}

TEST(ForwardBuilder, RejectsBatchNotWholeSequences) {
  SmfModel model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 7);
  sir::Block block;
  GraphBuild build;
  // 6 rows cannot be sequences of 4.
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{6, 8});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 6, build),
                        "whole number of sequences");
}

TEST(ForwardBuilder, RopeBaseAttributeComesFromAttr1) {
  // v5 attr1 carries the rotary base as f32 bits; zero (every pre-v5 file)
  // means the classic 10000. Autodiff copies "base" onto the backward and
  // lowering packs it into kRopeFwd/kRopeBwd out[2] — so the whole θ path
  // starts here.
  SmfModel model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 7);
  for (SmfOp& op : model.ops)
    if (op.kind == SmfOpKind::kRope && op.name == "ropeq")
      op.attr1 = std::bit_cast<uint32_t>(500000.0f);
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{8, 8});
  ASSERT_OK(BuildForward(block, model, "", build.input, 8, build));
  size_t seen = 0;
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() != "sc_high.rope") return;
    ++seen;
    const float base = op->getAttrAs<float>("base").value_or(-1.0f);
    if (op->result(0)->id() == "qr")
      EXPECT_EQ(base, 500000.0f);
    else
      EXPECT_EQ(base, 10000.0f);
  });
  EXPECT_EQ(seen, 2u);
}

TEST(ForwardBuilder, RejectsRopeWithDegenerateBase) {
  SmfModel model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 7);
  for (SmfOp& op : model.ops)
    if (op.kind == SmfOpKind::kRope) op.attr1 = std::bit_cast<uint32_t>(1.0f);
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{8, 8});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 8, build),
                        "rotary base");
  SmfModel nan_model = seeml::testing::MakeTinyDecoder(8, 2, 4, 12, 3, 7);
  for (SmfOp& op : nan_model.ops)
    if (op.kind == SmfOpKind::kRope) op.attr1 = 0x7FC00000u;  // quiet NaN
  sir::Block block2;
  GraphBuild build2;
  build2.input = block2.addArgument(sir::DataType::F32, sir::Shape{8, 8});
  EXPECT_ERROR_CONTAINS(
      BuildForward(block2, nan_model, "", build2.input, 8, build2),
      "rotary base");
}

TEST(ForwardBuilder, RejectsRopeWithOddHeadWidth) {
  // dim 6 with 2 heads gives head width 3: attention would accept it, but
  // RoPE's rotation pairs cannot.
  SmfModel model;
  model.input_name = "x";
  model.output_name = "y";
  model.seq_len = 2;
  model.tensors.push_back({.name = "x", .dims = {-1, 6}, .is_const = false});
  model.ops.push_back({SmfOpKind::kRope, "r", {"x"}, "y", 2});
  sir::Block block;
  GraphBuild build;
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{4, 6});
  EXPECT_ERROR_CONTAINS(BuildForward(block, model, "", build.input, 4, build),
                        "head width must be even");
}

}  // namespace
