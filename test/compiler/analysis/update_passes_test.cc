// =============================================================================
// SIR-to-SIR pass tests: LoRA grafting (structure, filters, teacher
// exclusion), trainable-set reverse autodiff (pruning, fan-out accumulation,
// error paths), optimizer synthesis, and the merge-program builder.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

#include "compiler/frontend/computation/parser.h"
#include "compiler/frontend/representation/sir.h"
#include "compiler/analysis/update_passes.h"
#include "source/language/model_format.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"

namespace {

using namespace seeml::update;
namespace sir = seeml::sir;
using seeml::testing::MakeMlp;

constexpr int64_t kBatch = 4;

/// Imports the standard test MLP (6 -> 10 -> 3) into `block`.
sir::Value* BuildMlpGraph(sir::Block& block, GraphBuild& build,
                          uint64_t seed = 1) {
  SmfModel model = MakeMlp(6, 10, 3, seed);
  build.input = block.addArgument(sir::DataType::F32, sir::Shape{kBatch, 6});
  auto out = BuildForward(block, model, "", build.input, kBatch, build);
  if (!out) return nullptr;
  return *out;
}

size_t CountOps(sir::Block& block, std::string_view mnemonic) {
  size_t n = 0;
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() == mnemonic) ++n;
  });
  return n;
}

LoRASpec Spec(int64_t rank = 4, float alpha = 8.0f, uint64_t seed = 7) {
  LoRASpec spec;
  spec.rank = rank;
  spec.alpha = alpha;
  spec.seed = seed;
  return spec;
}

// =============================================================================
// AttentionTiling (E11)
// =============================================================================

TEST(AttentionTiling, AutoRechecksTheExactShapesAndOnlyEverTiles) {
  // The driver's gate decides first, from the SMF-level estimate; under
  // kAuto the pass re-checks the exact SIR cache shapes and tiles if either
  // says so (tiling only lowers memory). A forced kind is obeyed as given.
  const int64_t seq = 4, heads = 2, dim = 8, batch = 8;
  SmfModel model =
      seeml::testing::MakeDecoderStack(dim, heads, seq, 16, 11, 2, 5);
  auto build_block = [&](sir::Block& block) {
    GraphBuild build;
    build.input = block.addArgument(sir::DataType::F32, sir::Shape{batch, dim});
    ASSERT_TRUE(
        BuildForward(block, model, "", build.input, batch, build).has_value());
  };
  // Two layers of P [batch*heads, seq] f32.
  const uint64_t exact = 2ull * batch * heads * seq * sizeof(float);
  auto tiled_ops = [](sir::Block& block) {
    size_t n = 0;
    block.walk([&](sir::Operation* op) {
      if (op->mnemonic() == "sc_high.attention" && op->hasAttribute("tiled"))
        ++n;
    });
    return n;
  };
  struct Case {
    AttentionKind kind;
    bool gate_tiled;
    uint64_t budget;
    bool want_tiled;
  };
  for (const Case c : {
           Case{AttentionKind::kAuto, false, exact, false},  // fits
           // exact > budget
           Case{AttentionKind::kAuto, false, exact - 1, true},
           Case{AttentionKind::kAuto, true, exact * 4, true},  // gate said tile
           Case{AttentionKind::kCached, true, 0, false},       // forced
           Case{AttentionKind::kTiled, false, exact * 4, true},  // forced
       }) {
    sir::Block block;
    build_block(block);
    ASSERT_OK_AND_ASSIGN(
        AttilingDecision d,
        AttentionTiling(c.kind, c.gate_tiled, c.budget).Run(block));
    EXPECT_EQ(d.attention_ops, 2u);
    EXPECT_EQ(d.probs_cache_bytes, exact);
    EXPECT_EQ(d.tiled, c.want_tiled);
    EXPECT_EQ(tiled_ops(block), c.want_tiled ? 2u : 0u);
  }
}

// =============================================================================
// LoraGrafter
// =============================================================================

TEST(LoraGrafter, GraftsEveryEligibleMatMul) {
  sir::Block block;
  GraphBuild build;
  ASSERT_NE(BuildMlpGraph(block, build), nullptr);
  const size_t ops_before = block.numOps();

  ASSERT_OK_AND_ASSIGN(std::vector<GraftedAdapter> adapters,
                       LoraGrafter(Spec()).Run(block));
  ASSERT_EQ(adapters.size(), 2u);
  EXPECT_TRUE(block.validate());
  // 5 new ops per adapter: A, B, two matmuls, add. The scale alpha/r is
  // the second matmul's own alpha (plan v19, F7 #138): no scale op.
  EXPECT_EQ(block.numOps(), ops_before + 10);
  EXPECT_EQ(CountOps(block, "sc_high.scale"), 0u);
  size_t scaled = 0;
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() != "sc_high.matmul" ||
        !op->result(0)->id().ends_with(".lora_u"))
      return;
    EXPECT_NEAR(op->getAttrAs<float>("alpha").value_or(0.0f), 2.0f, 1e-6);
    ++scaled;
  });
  EXPECT_EQ(scaled, 2u);

  // Adapter 0 wraps w1 [6, 10]: A [6, r] randn-init, B [r, 10] zero-init.
  const GraftedAdapter& a0 = adapters[0];
  EXPECT_EQ(a0.frozen_weight->id(), "w1");
  EXPECT_TRUE(a0.A->shape() == sir::Shape({6, 4}));
  EXPECT_TRUE(a0.B->shape() == sir::Shape({4, 10}));
  EXPECT_NEAR(a0.scale, 8.0f / 4.0f, 1e-6);

  const sir::Operation* a_def = a0.A->definingOp();
  ASSERT_NE(a_def, nullptr);
  EXPECT_EQ(a_def->mnemonic(), "sc_mem.param");
  EXPECT_EQ(a_def->getAttrAs<int64_t>("trainable").value_or(0), 1);
  EXPECT_EQ(a_def->getAttrAs<std::string>("init").value_or(""), "randn");
  EXPECT_NEAR(a_def->getAttrAs<float>("std").value_or(0.0f),
              1.0f / std::sqrt(6.0f), 1e-6);

  const sir::Operation* b_def = a0.B->definingOp();
  ASSERT_NE(b_def, nullptr);
  EXPECT_EQ(b_def->getAttrAs<std::string>("init").value_or(""), "zeros");

  // Per-adapter seeds diverge so A matrices are not clones of each other.
  EXPECT_EQ(a_def->getAttrAs<int64_t>("seed").value_or(-1), 7);
  EXPECT_EQ(
      adapters[1].A->definingOp()->getAttrAs<int64_t>("seed").value_or(-1), 8);
}

TEST(LoraGrafter, TheSumRuleHandsTheNextSeedThisSeedsStreams) {
  // The rule of every plan before 2026-12-22, and still the default: the
  // key is seed + adapter index, so seed 43 keys adapter i as seed 42 keyed
  // adapter i + 1. Element j of A is a pure function of the key and j, so
  // on equal shapes the two matrices are the same bytes: three "starts" at
  // seeds 42, 43 and 44 are one set of matrices moved a site along each
  // time (review 2026-12-21, S02-2). Pinned so the rule that reproduces
  // every recorded run cannot drift while it is the default.
  LoRASpec s42, s43;
  s42.seed = 42;
  s43.seed = 43;
  ASSERT_TRUE(s42.streams == LoraStreams::kSum);
  for (uint64_t i = 0; i < 8; ++i)
    EXPECT_EQ(AdapterStreamSeed(s43, i), AdapterStreamSeed(s42, i + 1));
}

TEST(LoraGrafter, IndependentStreamsShareNoDrawAcrossSeedsOrAdapters) {
  // Element j of a stream keyed k draws at the splitmix64 states
  // k + G (2 j + 2) and k + G (2 j + 3), G the generator's increment
  // (CounterRandn, plan_assembly.cc). Two streams of n elements therefore
  // share a draw exactly when their keys differ by G d with |d| < 2 n. G is
  // odd, so it has an inverse mod 2^64, and u = k / G lays every stream on
  // one circle as the interval [u + 2, u + 2 n + 1]: no two share a draw
  // when every gap between neighbouring u's is at least 2 n.
  constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
  uint64_t inverse = kGolden;  // Newton's iteration: 3 bits, then doubling
  for (int i = 0; i < 6; ++i) inverse *= 2 - kGolden * inverse;
  ASSERT_EQ(inverse * kGolden, uint64_t{1});

  const auto narrowest_gap = [&](LoraStreams streams) {
    LoRASpec spec;
    spec.streams = streams;
    std::vector<uint64_t> u;
    for (uint64_t seed = 0; seed < 1024; ++seed) {
      spec.seed = seed;
      for (uint64_t index = 0; index < 256; ++index)
        u.push_back(AdapterStreamSeed(spec, index) * inverse);
    }
    std::sort(u.begin(), u.end());
    uint64_t narrowest = u.front() - u.back();  // across zero, mod 2^64
    for (size_t i = 1; i < u.size(); ++i)
      narrowest = std::min(narrowest, u[i] - u[i - 1]);
    return narrowest;
  };
  // 2^26 elements a stream: an A of 8,388,608 rows at rank 8.
  constexpr uint64_t kElements = uint64_t{1} << 26;
  const uint64_t independent = narrowest_gap(LoraStreams::kIndependent);
  std::printf(
      "  narrowest gap between two of 262,144 independent streams: "
      "%llu draws\n",
      static_cast<unsigned long long>(independent));
  EXPECT_GE(independent, 2 * kElements);
  // The sum rule on the same grid: equal sums are equal keys.
  EXPECT_EQ(narrowest_gap(LoraStreams::kSum), uint64_t{0});

  // The keys themselves, as tool/frontier_run.py's twin pins them.
  LoRASpec spec;
  spec.streams = LoraStreams::kIndependent;
  spec.seed = 42;
  EXPECT_EQ(AdapterStreamSeed(spec, 0), 0x57E1FABA65107204ULL);
  EXPECT_EQ(AdapterStreamSeed(spec, 1), 0xFA4F945599F9054AULL);
  spec.seed = 43;
  EXPECT_EQ(AdapterStreamSeed(spec, 0), 0xD8005CDD08A0D146ULL);
}

TEST(LoraGrafter, IndependentStreamsKeyEveryGraftedAdapter) {
  sir::Block block;
  GraphBuild build;
  ASSERT_NE(BuildMlpGraph(block, build), nullptr);
  LoRASpec spec = Spec();
  spec.streams = LoraStreams::kIndependent;
  ASSERT_OK_AND_ASSIGN(std::vector<GraftedAdapter> adapters,
                       LoraGrafter(spec).Run(block));
  ASSERT_EQ(adapters.size(), 2u);
  for (size_t i = 0; i < adapters.size(); ++i)
    EXPECT_EQ(
        adapters[i].A->definingOp()->getAttrAs<int64_t>("seed").value_or(-1),
        static_cast<int64_t>(AdapterStreamSeed(spec, i)));
}

TEST(LoraGrafter, RewiresConsumersOntoAdapterOutput) {
  sir::Block block;
  GraphBuild build;
  ASSERT_NE(BuildMlpGraph(block, build), nullptr);
  ASSERT_OK(LoraGrafter(Spec()).Run(block));

  // Every add_bias must now consume a ".lora_out" value instead of the raw
  // MatMul result — the graft is transparent to downstream consumers.
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() != "sc_high.add_bias") return;
    EXPECT_TRUE(op->operand(0)->id().ends_with(".lora_out"));
  });
}

TEST(LoraGrafter, TargetFiltersRestrictGrafting) {
  sir::Block block;
  GraphBuild build;
  ASSERT_NE(BuildMlpGraph(block, build), nullptr);

  LoRASpec spec = Spec();
  spec.target_filters = {"w2"};
  ASSERT_OK_AND_ASSIGN(std::vector<GraftedAdapter> adapters,
                       LoraGrafter(spec).Run(block));
  ASSERT_EQ(adapters.size(), 1u);
  EXPECT_EQ(adapters[0].frozen_weight->id(), "w2");
}

TEST(LoraGrafter, SkipsTeacherSubgraph) {
  sir::Block block;
  GraphBuild build;
  ASSERT_NE(BuildMlpGraph(block, build), nullptr);
  SmfModel teacher = MakeMlp(6, 14, 3, 9);
  ASSERT_OK(BuildForward(block, teacher, "t::", build.input, kBatch, build));

  ASSERT_OK_AND_ASSIGN(std::vector<GraftedAdapter> adapters,
                       LoraGrafter(Spec()).Run(block));
  ASSERT_EQ(adapters.size(), 2u);  // student only
  for (const GraftedAdapter& a : adapters)
    EXPECT_FALSE(a.frozen_weight->id().starts_with("t::"));
}

TEST(LoraGrafter, RejectsNonPositiveRank) {
  sir::Block block;
  GraphBuild build;
  ASSERT_NE(BuildMlpGraph(block, build), nullptr);
  EXPECT_ERROR_CONTAINS(LoraGrafter(Spec(/*rank=*/0)).Run(block),
                        "rank must be positive");
}

TEST(LoraGrafter, RejectsWhenNoTargetMatches) {
  sir::Block block;
  GraphBuild build;
  ASSERT_NE(BuildMlpGraph(block, build), nullptr);
  LoRASpec spec = Spec();
  spec.target_filters = {"no_such_weight"};
  EXPECT_ERROR_CONTAINS(LoraGrafter(spec).Run(block), "no eligible");
}

// =============================================================================
// TrainableAutodiff
// =============================================================================

/// Builds:  y = x @ W;  loss = mse(y, target)  with trainable W [3, 2].
struct TinyGraph {
  sir::Block block;
  sir::Value* x = nullptr;
  sir::Value* target = nullptr;
  sir::Value* w = nullptr;
  sir::Value* y = nullptr;
  sir::Value* loss = nullptr;
};

void BuildTinyGraph(TinyGraph& g) {
  g.x = g.block.addArgument(sir::DataType::F32, sir::Shape{2, 3});
  g.target = g.block.addArgument(sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* w_op = g.block.appendOp("sc_mem.param");
  w_op->setAttribute("trainable", int64_t{1});
  g.w = w_op->addResult("W", sir::DataType::F32, sir::Shape{3, 2});

  sir::Operation* mm = g.block.appendOp("sc_high.matmul");
  mm->addOperand(g.x);
  mm->addOperand(g.w);
  g.y = mm->addResult("y", sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* mse = g.block.appendOp("sc_high.mse");
  mse->addOperand(g.y);
  mse->addOperand(g.target);
  g.loss = mse->addResult("loss", sir::DataType::F32, sir::Shape{});
}

TEST(TrainableAutodiff, SynthesizesGradientForTrainable) {
  TinyGraph g;
  BuildTinyGraph(g);

  TrainableAutodiff ad;
  ASSERT_OK_AND_ASSIGN(auto grads, ad.Run(g.block, g.loss, {g.w}));
  ASSERT_EQ(grads.size(), 1u);
  ASSERT_TRUE(grads.contains(g.w));
  EXPECT_TRUE(grads[g.w]->shape() == g.w->shape());
  EXPECT_TRUE(g.block.validate());

  // dW = X^T @ dY lowers through the transposed-GEMM adjoint...
  EXPECT_EQ(CountOps(g.block, "sc_low.matmul_tn"), 1u);
  // ...but x is frozen, so no dX (matmul_nt) is ever synthesized.
  EXPECT_EQ(CountOps(g.block, "sc_low.matmul_nt"), 0u);
  // The dL/dL = 1 seed is materialized exactly once.
  EXPECT_EQ(CountOps(g.block, "sc_low.fill"), 1u);
}

TEST(TrainableAutodiff, MatmulAlphaRidesBothAdjointProducts) {
  // C = alpha * X @ W (v19): dX = alpha * dC @ W^T and dW = alpha * X^T @
  // dC carry the constant as their own alpha — no scale op anywhere.
  sir::Block block;
  sir::Value* x = block.addArgument(sir::DataType::F32, sir::Shape{2, 3});
  sir::Value* target = block.addArgument(sir::DataType::F32, sir::Shape{2, 2});
  sir::Operation* w1_op = block.appendOp("sc_mem.param");
  w1_op->setAttribute("trainable", int64_t{1});
  sir::Value* w1 = w1_op->addResult("W1", sir::DataType::F32, sir::Shape{3, 4});
  sir::Operation* w2_op = block.appendOp("sc_mem.param");
  w2_op->setAttribute("trainable", int64_t{1});
  sir::Value* w2 = w2_op->addResult("W2", sir::DataType::F32, sir::Shape{4, 2});
  sir::Operation* mm1 = block.appendOp("sc_high.matmul");
  mm1->addOperand(x);
  mm1->addOperand(w1);
  sir::Value* h = mm1->addResult("h", sir::DataType::F32, sir::Shape{2, 4});
  sir::Operation* mm2 = block.appendOp("sc_high.matmul");
  mm2->setAttribute("alpha", 2.0f);
  mm2->addOperand(h);
  mm2->addOperand(w2);
  sir::Value* y = mm2->addResult("y", sir::DataType::F32, sir::Shape{2, 2});
  sir::Operation* mse = block.appendOp("sc_high.mse");
  mse->addOperand(y);
  mse->addOperand(target);
  sir::Value* loss = mse->addResult("loss", sir::DataType::F32, sir::Shape{});

  TrainableAutodiff ad;
  ASSERT_OK_AND_ASSIGN(auto grads, ad.Run(block, loss, {w1, w2}));
  ASSERT_EQ(grads.size(), 2u);
  EXPECT_EQ(CountOps(block, "sc_high.scale"), 0u);
  EXPECT_EQ(CountOps(block, "sc_low.scale"), 0u);
  // dh (nt) and dW2 (tn) carry alpha = 2; dW1 (tn, from the plain matmul)
  // carries none.
  size_t nt = 0, tn_scaled = 0, tn_plain = 0;
  block.walk([&](sir::Operation* op) {
    const auto alpha = op->getAttrAs<float>("alpha");
    if (op->mnemonic() == "sc_low.matmul_nt") {
      EXPECT_NEAR(alpha.value_or(0.0f), 2.0f, 1e-6);
      ++nt;
    } else if (op->mnemonic() == "sc_low.matmul_tn") {
      if (alpha) {
        EXPECT_NEAR(*alpha, 2.0f, 1e-6);
        ++tn_scaled;
      } else
        ++tn_plain;
    }
  });
  EXPECT_EQ(nt, 1u);
  EXPECT_EQ(tn_scaled, 1u);
  EXPECT_EQ(tn_plain, 1u);
}

TEST(TrainableAutodiff, AccumulatesFanOutGradients) {
  // c = x @ W;  d = c + c;  loss = mse(d, target): the two adjoint paths
  // into c must be summed (multivariable chain rule).
  sir::Block block;
  sir::Value* x = block.addArgument(sir::DataType::F32, sir::Shape{2, 3});
  sir::Value* target = block.addArgument(sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* w_op = block.appendOp("sc_mem.param");
  w_op->setAttribute("trainable", int64_t{1});
  sir::Value* w = w_op->addResult("W", sir::DataType::F32, sir::Shape{3, 2});

  sir::Operation* mm = block.appendOp("sc_high.matmul");
  mm->addOperand(x);
  mm->addOperand(w);
  sir::Value* c = mm->addResult("c", sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* add = block.appendOp("sc_high.add");
  add->addOperand(c);
  add->addOperand(c);
  sir::Value* d = add->addResult("d", sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* mse = block.appendOp("sc_high.mse");
  mse->addOperand(d);
  mse->addOperand(target);
  sir::Value* loss = mse->addResult("loss", sir::DataType::F32, sir::Shape{});

  TrainableAutodiff ad;
  ASSERT_OK_AND_ASSIGN(auto grads, ad.Run(block, loss, {w}));
  ASSERT_TRUE(grads.contains(w));
  EXPECT_TRUE(block.validate());

  bool has_accumulation = false;
  block.walk([&](sir::Operation* op) {
    for (const auto& res : op->results())
      if (res->id().find(".grad_acc") != std::string_view::npos)
        has_accumulation = true;
  });
  EXPECT_TRUE(has_accumulation);
}

TEST(TrainableAutodiff, RejectsEmptyTrainableSet) {
  TinyGraph g;
  BuildTinyGraph(g);
  TrainableAutodiff ad;
  EXPECT_ERROR_CONTAINS(ad.Run(g.block, g.loss, {}), "empty trainable set");
}

TEST(TrainableAutodiff, RejectsNullLoss) {
  TinyGraph g;
  BuildTinyGraph(g);
  TrainableAutodiff ad;
  EXPECT_ERROR_CONTAINS(ad.Run(g.block, nullptr, {g.w}), "null loss");
}

TEST(TrainableAutodiff, RejectsLossDisconnectedFromTrainables) {
  // The loss is computed purely from block arguments; W never feeds it.
  sir::Block block;
  sir::Value* x = block.addArgument(sir::DataType::F32, sir::Shape{2, 2});
  sir::Value* target = block.addArgument(sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* w_op = block.appendOp("sc_mem.param");
  w_op->setAttribute("trainable", int64_t{1});
  sir::Value* w = w_op->addResult("W", sir::DataType::F32, sir::Shape{3, 2});

  sir::Operation* mse = block.appendOp("sc_high.mse");
  mse->addOperand(x);
  mse->addOperand(target);
  sir::Value* loss = mse->addResult("loss", sir::DataType::F32, sir::Shape{});

  TrainableAutodiff ad;
  EXPECT_ERROR_CONTAINS(ad.Run(block, loss, {w}),
                        "does not depend on any trainable");
}

TEST(TrainableAutodiff, RejectsOpWithoutVjpRule) {
  sir::Block block;
  sir::Value* target = block.addArgument(sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* w_op = block.appendOp("sc_mem.param");
  w_op->setAttribute("trainable", int64_t{1});
  sir::Value* w = w_op->addResult("W", sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* mystery = block.appendOp("sc_high.mystery");
  mystery->addOperand(w);
  sir::Value* y = mystery->addResult("y", sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* mse = block.appendOp("sc_high.mse");
  mse->addOperand(y);
  mse->addOperand(target);
  sir::Value* loss = mse->addResult("loss", sir::DataType::F32, sir::Shape{});

  TrainableAutodiff ad;
  EXPECT_ERROR_CONTAINS(ad.Run(block, loss, {w}), "no VJP rule");
}

// =============================================================================
// OptimizerSynthesizer
// =============================================================================

/// Appends a fake parameter + gradient pair to `block`.
std::pair<sir::Value*, sir::Value*> AddParamAndGrad(sir::Block& block,
                                                    const std::string& id) {
  sir::Operation* p_op = block.appendOp("sc_mem.param");
  p_op->setAttribute("trainable", int64_t{1});
  sir::Value* p = p_op->addResult(id, sir::DataType::F32, sir::Shape{4});
  sir::Operation* g_op = block.appendOp("sc_low.fill");
  g_op->setAttribute("value", 0.0f);
  sir::Value* g = g_op->addResult(id + ".d", sir::DataType::F32, sir::Shape{4});
  return {p, g};
}

TEST(OptimizerSynthesizer, AdamWDeclaresMomentStatePerParam) {
  sir::Block block;
  auto [p1, g1] = AddParamAndGrad(block, "a");
  auto [p2, g2] = AddParamAndGrad(block, "b");
  const size_t params_before = CountOps(block, "sc_mem.param");

  ASSERT_OK(OptimizerSynthesizer(OptimizerKind::kAdamW, 0.0f)
                .Run(block, {{p1, g1}, {p2, g2}}));

  // Two zero-initialized moment tensors per parameter, plus the fused step.
  EXPECT_EQ(CountOps(block, "sc_mem.param"), params_before + 4);
  EXPECT_EQ(CountOps(block, "sc_low.adamw_step"), 2u);
  EXPECT_TRUE(block.validate());

  // Emission is sorted by parameter id: "a" state precedes "b" state.
  std::vector<std::string> step_params;
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() == "sc_low.adamw_step")
      step_params.emplace_back(op->operand(0)->id());
  });
  ASSERT_EQ(step_params.size(), 2u);
  EXPECT_EQ(step_params[0], "a");
  EXPECT_EQ(step_params[1], "b");

  bool found_moment = false;
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() != "sc_mem.param") return;
    if (op->result(0)->id() == "a.adam_m") {
      found_moment = true;
      EXPECT_EQ(op->getAttrAs<int64_t>("trainable").value_or(-1), 0);
      EXPECT_EQ(op->getAttrAs<std::string>("init").value_or(""), "zeros");
    }
  });
  EXPECT_TRUE(found_moment);
}

TEST(OptimizerSynthesizer, SgdAddsNoState) {
  sir::Block block;
  auto [p, g] = AddParamAndGrad(block, "a");
  const size_t params_before = CountOps(block, "sc_mem.param");

  ASSERT_OK(
      OptimizerSynthesizer(OptimizerKind::kSgd, 0.0f).Run(block, {{p, g}}));

  EXPECT_EQ(CountOps(block, "sc_mem.param"), params_before);
  EXPECT_EQ(CountOps(block, "sc_low.sgd_step"), 1u);
  EXPECT_EQ(CountOps(block, "sc_low.adamw_step"), 0u);
}

// =============================================================================
// MergeBuilder
// =============================================================================

TEST(MergeBuilder, BuildsZeroedDeltaPlusGemmAccPerAdapter) {
  sir::Block train_block;
  GraphBuild build;
  ASSERT_NE(BuildMlpGraph(train_block, build), nullptr);
  ASSERT_OK_AND_ASSIGN(std::vector<GraftedAdapter> adapters,
                       LoraGrafter(Spec()).Run(train_block));

  ASSERT_OK_AND_ASSIGN(MergeProgram program, MergeBuilder().Run(adapters));
  ASSERT_NE(program.block, nullptr);
  EXPECT_TRUE(program.block->validate());
  ASSERT_EQ(program.outputs.size(), adapters.size());
  // Two storage mirrors (A, B) per adapter: the frozen base never enters the
  // merge — commit adds each delta onto the model file's own weights.
  EXPECT_EQ(program.aliases.size(), 2 * adapters.size());
  EXPECT_EQ(CountOps(*program.block, "sc_low.fill"), adapters.size());
  EXPECT_EQ(CountOps(*program.block, "sc_low.gemm_acc"), adapters.size());

  for (size_t i = 0; i < adapters.size(); ++i) {
    const auto& [delta, adapter_index] = program.outputs[i];
    EXPECT_EQ(adapter_index, i);
    // Δ has W's shape; the gemm_acc folds with the adapter's alpha/r scale.
    EXPECT_TRUE(delta->shape() == adapters[i].frozen_weight->shape());
  }

  program.block->walk([&](sir::Operation* op) {
    if (op->mnemonic() == "sc_low.gemm_acc")
      EXPECT_NEAR(op->getAttrAs<float>("alpha").value_or(0.0f),
                  adapters[0].scale, 1e-6);
    // Each delta buffer starts from exactly zero.
    if (op->mnemonic() == "sc_low.fill")
      EXPECT_NEAR(op->getAttrAs<float>("value").value_or(1.0f), 0.0f, 0.0f);
  });

  // Every alias mirror maps back to a value owned by the training block.
  for (const auto& [mirror, original] : program.aliases) {
    EXPECT_NE(mirror, original);
    EXPECT_TRUE(mirror->shape() == original->shape());
  }
}

// =============================================================================
// GemmEpilogueFuser
// =============================================================================

/// One layer as the parser emits it: weights materialized at first use, so
/// the bias declaration sits AFTER the matmul (the SSA-hoist case).
struct Chain {
  sir::Block block;
  sir::Value* x = nullptr;
  sir::Value* c = nullptr;  // matmul result
  sir::Value* z = nullptr;  // chain output (act, or bias sum)
  sir::Operation* gemm = nullptr;
  sir::Operation* add_bias = nullptr;
  sir::Operation* act = nullptr;
  sir::Value* consumer_out = nullptr;  // scale op reading the chain output
};

void BuildChain(Chain& g, const char* act_mnemonic /* nullptr = bias only */) {
  g.x = g.block.addArgument(sir::DataType::F32, sir::Shape{2, 3});

  sir::Operation* w_op = g.block.appendOp("sc_mem.weight");
  sir::Value* w = w_op->addResult("w", sir::DataType::F32, sir::Shape{3, 2});

  g.gemm = g.block.appendOp("sc_high.matmul");
  g.gemm->addOperand(g.x);
  g.gemm->addOperand(w);
  g.c = g.gemm->addResult("c", sir::DataType::F32, sir::Shape{2, 2});

  sir::Operation* b_op = g.block.appendOp("sc_mem.weight");
  sir::Value* b = b_op->addResult("b", sir::DataType::F32, sir::Shape{2});

  g.add_bias = g.block.appendOp("sc_high.add_bias");
  g.add_bias->addOperand(g.c);
  g.add_bias->addOperand(b);
  sir::Value* y =
      g.add_bias->addResult("y", sir::DataType::F32, sir::Shape{2, 2});
  g.z = y;

  if (act_mnemonic) {
    g.act = g.block.appendOp(act_mnemonic);
    g.act->addOperand(y);
    g.z = g.act->addResult("z", sir::DataType::F32, sir::Shape{2, 2});
  }

  sir::Operation* consumer = g.block.appendOp("sc_high.scale");
  consumer->setAttribute("alpha", 1.0f);
  consumer->addOperand(g.z);
  g.consumer_out =
      consumer->addResult("out", sir::DataType::F32, sir::Shape{2, 2});
}

TEST(GemmEpilogueFuser, FusesBiasAndActivationChain) {
  Chain g;
  BuildChain(g, "sc_high.relu");
  ASSERT_OK_AND_ASSIGN(EpilogueFusion fusion,
                       GemmEpilogueFuser().Run(g.block, {}, {}));
  EXPECT_EQ(fusion.fused_chains, 1u);
  EXPECT_EQ(fusion.fused_away.size(), 2u);

  // The GEMM absorbed the bias operand and the activation attribute, and
  // the chain output's identity migrated onto its result.
  EXPECT_EQ(g.gemm->numOperands(), 3u);
  const std::string act_attr =
      g.gemm->getAttrAs<std::string>("epilogue_act").value_or("");
  EXPECT_EQ(act_attr, "relu");
  EXPECT_TRUE(g.z->hasNoUses());
  ASSERT_EQ(g.consumer_out->definingOp()->operand(0), g.c);

  // The hoisted bias declaration keeps the block SSA-verifiable, and DCE
  // (with the live chain output rooted) sweeps exactly the orphaned
  // AddBias + activation.
  EXPECT_OK(g.block.verify());
  ASSERT_OK_AND_ASSIGN(size_t removed,
                       DeadCodeElimination().Run(g.block, {g.consumer_out}));
  EXPECT_EQ(removed, 2u);
  EXPECT_OK(g.block.verify());
  EXPECT_EQ(CountOps(g.block, "sc_high.add_bias"), 0u);
  EXPECT_EQ(CountOps(g.block, "sc_high.relu"), 0u);
}

TEST(GemmEpilogueFuser, FusesBiasOnlyWhenNoActivationFollows) {
  Chain g;
  BuildChain(g, nullptr);
  ASSERT_OK_AND_ASSIGN(EpilogueFusion fusion,
                       GemmEpilogueFuser().Run(g.block, {}, {}));
  EXPECT_EQ(fusion.fused_chains, 1u);
  EXPECT_EQ(fusion.fused_away.size(), 1u);
  EXPECT_EQ(g.gemm->numOperands(), 3u);
  EXPECT_FALSE(g.gemm->hasAttribute("epilogue_act"));
  EXPECT_OK(g.block.verify());
}

TEST(GemmEpilogueFuser, SkipsWhenIntermediateHasAnotherReader) {
  // A second reader of the pre-activation sum — exactly what a backward
  // relu_grad is — must block the activation fold; the bias still fuses
  // (the raw GEMM output has no other reader).
  Chain g;
  BuildChain(g, "sc_high.relu");
  sir::Operation* extra = g.block.appendOp("sc_high.scale");
  extra->setAttribute("alpha", 2.0f);
  extra->addOperand(g.add_bias->result(0));
  extra->addResult("extra", sir::DataType::F32, sir::Shape{2, 2});

  ASSERT_OK_AND_ASSIGN(EpilogueFusion fusion,
                       GemmEpilogueFuser().Run(g.block, {}, {}));
  EXPECT_EQ(fusion.fused_chains, 1u);
  EXPECT_EQ(fusion.fused_away.size(), 1u);  // AddBias only
  EXPECT_FALSE(g.gemm->hasAttribute("epilogue_act"));
  EXPECT_EQ(CountOps(g.block, "sc_high.relu"), 1u);  // act survives
  EXPECT_OK(g.block.verify());
}

TEST(GemmEpilogueFuser, SkipsBiasFusionOnQuantizedWeights) {
  // The q8 GEMM's in[3] carries the dequant scale — a fused bias has
  // nowhere to ride, so the chain must keep its standalone AddBias.
  Chain g;
  BuildChain(g, "sc_high.relu");
  std::unordered_set<const sir::Value*> quantized{g.gemm->operand(1)};
  ASSERT_OK_AND_ASSIGN(EpilogueFusion fusion,
                       GemmEpilogueFuser().Run(g.block, quantized, {}));
  EXPECT_EQ(fusion.fused_chains, 0u);
  EXPECT_EQ(g.gemm->numOperands(), 2u);
  EXPECT_OK(g.block.verify());
}

TEST(GemmEpilogueFuser, NeverRewiresProtectedValues) {
  Chain g;
  BuildChain(g, "sc_high.relu");
  std::unordered_set<const sir::Value*> protected_values{g.z};
  ASSERT_OK_AND_ASSIGN(EpilogueFusion fusion,
                       GemmEpilogueFuser().Run(g.block, {}, protected_values));
  // The activation output is read outside the program; the bias may still
  // fuse but z's producing op must survive with its identity intact.
  for (const sir::Operation* dead : fusion.fused_away)
    EXPECT_TRUE(dead != g.act);
  EXPECT_OK(g.block.verify());
}

TEST(GemmEpilogueFuser, ActOnlyChainFusesWithoutBias) {
  sir::Block block;
  sir::Value* x = block.addArgument(sir::DataType::F32, sir::Shape{2, 3});
  sir::Operation* w_op = block.appendOp("sc_mem.weight");
  sir::Value* w = w_op->addResult("w", sir::DataType::F32, sir::Shape{3, 2});
  sir::Operation* mm = block.appendOp("sc_high.matmul");
  mm->addOperand(x);
  mm->addOperand(w);
  sir::Value* c = mm->addResult("c", sir::DataType::F32, sir::Shape{2, 2});
  sir::Operation* act = block.appendOp("sc_high.gelu");
  act->addOperand(c);
  sir::Value* z = act->addResult("z", sir::DataType::F32, sir::Shape{2, 2});
  sir::Operation* consumer = block.appendOp("sc_high.scale");
  consumer->setAttribute("alpha", 1.0f);
  consumer->addOperand(z);
  consumer->addResult("out", sir::DataType::F32, sir::Shape{2, 2});

  ASSERT_OK_AND_ASSIGN(EpilogueFusion fusion,
                       GemmEpilogueFuser().Run(block, {}, {}));
  EXPECT_EQ(fusion.fused_chains, 1u);
  EXPECT_EQ(mm->numOperands(), 2u);  // no bias operand
  const std::string act_attr =
      mm->getAttrAs<std::string>("epilogue_act").value_or("");
  EXPECT_EQ(act_attr, "gelu");
  EXPECT_OK(block.verify());
}

TEST(MergeBuilder, RejectsEmptyAdapterSet) {
  EXPECT_ERROR_CONTAINS(MergeBuilder().Run({}), "no adapters");
}

}  // namespace
