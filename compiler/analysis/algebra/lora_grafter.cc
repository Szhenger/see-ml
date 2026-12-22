#include "compiler/analysis/algebra/lora_grafter.h"

#include <cmath>
#include <string_view>
#include <unordered_map>

#include "compiler/diagnostics/updating/error.h"

namespace seeml::update {

namespace sir = seeml::sir;
namespace updating = seeml::diag::updating;

namespace {

bool IsTeacherValue(const sir::Value* v) { return v->id().starts_with("t::"); }

int64_t Dim(const sir::Value* v, size_t i) { return v->shape().dims.at(i); }

/// The MatMuls to graft, in block order: every eligible site, narrowed by
/// --targets. An error when a filter names no eligible weight, or when
/// nothing is eligible at all.
[[nodiscard]] std::expected<std::vector<sir::Operation*>, std::string>
SelectTargets(sir::Block& block, const LoRASpec& spec) {
  // Every --targets substring must end up naming at least one weight LoRA
  // can adapt (P7, #96): a filter that matches nothing, or only weights
  // the eligibility rule skips — a tied embedding / LM head is the common
  // one — used to be silently unmet whenever another filter matched.
  auto matches = [&](std::string_view id, const std::string& f) {
    return id.find(f) != std::string_view::npos;
  };
  std::vector<size_t> eligible_hits(spec.target_filters.size(), 0);
  std::vector<std::string> ineligible_hits(spec.target_filters.size());

  // Snapshot the target ops first: grafting mutates the op list.
  std::vector<sir::Operation*> targets;
  block.walk([&](sir::Operation* op) {
    if (op->mnemonic() != "sc_high.matmul" || op->numOperands() != 2) return;
    sir::Value* w = op->operand(1);
    const sir::Operation* def = w->definingOp();
    // Eligible: multiplies a *frozen* base weight (not an adapter, not an
    // activation), and is part of the student graph.
    if (!def || def->mnemonic() != "sc_mem.weight") return;
    if (IsTeacherValue(w) || IsTeacherValue(op->result(0))) return;
    // Every use of W must itself be an eligible RHS-matmul site: commit
    // rewrites the file's W to W + Δ, so a site reading W any other way
    // (matmul LHS, Mul operand, W@W) would compute with pristine W during
    // training and the gate, then silently change meaning after commit.
    for (const sir::Operation* user : w->users())
      if (user->mnemonic() != "sc_high.matmul" || user->numOperands() != 2 ||
          user->operand(1) != w || user->operand(0) == w) {
        // Name the consumer: "a tied embedding / LM head" is what a user
        // needs to hear, not an opcode.
        const std::string_view um = user->mnemonic();
        const std::string reason =
            um == "sc_high.embedding"
                ? "it is also the embedding table (a tied embedding / LM "
                  "head): the gather reads its rows, so committing W+delta "
                  "would change every token's input, not just the head"
                : "it is consumed outside a MatMul weight slot (by " +
                      std::string(um) +
                      "), so committing W+delta would change that site";
        seeml::diag::Note(updating::kLoraGrafter,
                          "skipping '" + std::string(w->id()) + "': " + reason);
        for (size_t i = 0; i < spec.target_filters.size(); ++i)
          if (matches(w->id(), spec.target_filters[i]) &&
              ineligible_hits[i].find("'" + std::string(w->id()) + "'") ==
                  std::string::npos)
            ineligible_hits[i] += (ineligible_hits[i].empty() ? "" : "; ") +
                                  ("'" + std::string(w->id()) + "': " + reason);
        return;
      }
    if (!spec.target_filters.empty()) {
      bool matched = false;
      for (size_t i = 0; i < spec.target_filters.size(); ++i)
        if (matches(w->id(), spec.target_filters[i])) {
          matched = true;
          ++eligible_hits[i];
        }
      if (!matched) return;
    }
    targets.push_back(op);
  });

  for (size_t i = 0; i < spec.target_filters.size(); ++i) {
    if (eligible_hits[i] > 0) continue;
    const std::string& f = spec.target_filters[i];
    return updating::Error(updating::kLoraGrafter,
                           ineligible_hits[i].empty()
                               ? "--targets '" + f +
                                     "' matches no eligible weight: no MatMul "
                                     "weight's name contains it"
                               : "--targets '" + f +
                                     "' matches no eligible weight, only ones "
                                     "LoRA cannot adapt — " +
                                     ineligible_hits[i]);
  }

  if (targets.empty())
    return updating::Error(updating::kLoraGrafter,
                           "no eligible MatMul targets found");
  return targets;
}

/// What the graft sites share: the block, the spec, and the adapters made
/// so far.
struct GraftState {
  sir::Block& block;
  const LoRASpec& spec;
  const float scale;
  std::vector<GraftedAdapter> adapters{};
  std::unordered_map<std::string, size_t> graft_sites{};
  // One adapter pair per *unique* frozen weight. A tied weight consumed by
  // several MatMuls must share its A/B: per-site pairs would train fine but
  // commit W + ΣΔ_i to the single file weight, polluting every site with
  // every other site's delta. With a shared pair, each site computes
  // x_i @ (W + Δ) during training and the committed weight is exactly that.
  // Autodiff sums the pair's gradients across sites (Accumulate on fan-out).
  std::unordered_map<sir::Value*, size_t> adapter_for_weight{};
  size_t adapter_index = 0;
};

/// Grafts one site: C' = C + s * ((X @ A) @ B), its consumers rewired onto
/// C'. A new adapter pair for a weight seen first, the shared pair after.
void GraftSite(GraftState& state, sir::Operation* target) {
  sir::Block& block = state.block;
  const LoRASpec& spec = state.spec;
  const float scale = state.scale;
  std::vector<GraftedAdapter>& adapters = state.adapters;
  std::unordered_map<std::string, size_t>& graft_sites = state.graft_sites;
  std::unordered_map<sir::Value*, size_t>& adapter_for_weight =
      state.adapter_for_weight;
  size_t& adapter_index = state.adapter_index;
  sir::Value* x = target->operand(0);  // [N, K]
  sir::Value* w = target->operand(1);  // [K, M]
  sir::Value* c = target->result(0);   // [N, M]

  const int64_t n = Dim(x, 0);
  const int64_t k = Dim(w, 0);
  const int64_t m = Dim(w, 1);
  const int64_t r = spec.rank;

  // Record C's consumers *before* creating the add op, so the rewire step
  // below naturally excludes the new LoRA subgraph itself.
  std::vector<sir::Operation*> consumers(c->users().begin(), c->users().end());

  // Later graft sites of a tied weight get suffixed ids for their compute
  // subgraph — Block::verify enforces id uniqueness, and ambiguous ids
  // would make ParamDebugInfo and the SIR dump lie about which site is
  // which.
  std::string base = std::string(w->id());
  if (const size_t site = graft_sites[base]++; site > 0)
    base += "@" + std::to_string(site);

  std::vector<std::unique_ptr<sir::Operation>> new_ops;
  sir::Value* a = nullptr;
  sir::Value* b = nullptr;
  const auto existing = adapter_for_weight.find(w);
  const bool is_new_adapter = existing == adapter_for_weight.end();
  if (is_new_adapter) {
    // A ~ N(0, 1/sqrt(K)), B = 0  =>  delta starts at zero: the grafted
    // model is bit-identical to the source model until training moves B.
    auto a_op = std::make_unique<sir::Operation>("sc_mem.param");
    a_op->setAttribute("trainable", int64_t{1});
    a_op->setAttribute("init", std::string("randn"));
    a_op->setAttribute("std", 1.0f / std::sqrt(static_cast<float>(k)));
    a_op->setAttribute("seed",
                       static_cast<int64_t>(AdapterStreamSeed(
                           spec, static_cast<uint64_t>(adapter_index))));
    a = a_op->addResult(base + ".lora_A", sir::DataType::F32, sir::Shape{k, r});

    auto b_op = std::make_unique<sir::Operation>("sc_mem.param");
    b_op->setAttribute("trainable", int64_t{1});
    b_op->setAttribute("init", std::string("zeros"));
    b = b_op->addResult(base + ".lora_B", sir::DataType::F32, sir::Shape{r, m});
    new_ops.push_back(std::move(a_op));
    new_ops.push_back(std::move(b_op));
  } else {
    a = adapters[existing->second].A;
    b = adapters[existing->second].B;
  }

  auto t_op = std::make_unique<sir::Operation>("sc_high.matmul");
  t_op->addOperand(x);
  t_op->addOperand(a);
  sir::Value* t =
      t_op->addResult(base + ".lora_t", sir::DataType::F32, sir::Shape{n, r});

  // The scale is the GEMM's own alpha (F7 #138, carrying E10 #93 the
  // last inch): C' = C + s*(t@B), with s on the u = t@B matmul rather
  // than as a kScale over t. E10 moved the constant off the [N, M]
  // activation onto the rank-r one; the kScale that applied it there
  // was still a whole dispatch per site per pass (7,174 of them on the
  // SmolLM-135M profile) for a scalar the GEMM already multiplies by.
  // Autodiff carries alpha onto the adjoint products by itself:
  //   dB = s * (t^T @ dC),   dt = s * (dC @ B^T),   dA = X^T @ dt.
  // The CPU's NN and TN cores apply alpha to A's elements as they enter
  // the product and its NT core to the finished dot product — at each
  // site the multiply the kScale it replaces performed — so its bits are
  // unchanged for every s; Metal applies it to the finished product in
  // every form, identical when s is a power of two (the default alpha/r
  // is) and to rounding otherwise. s == 1 sets no attribute.
  auto u_op = std::make_unique<sir::Operation>("sc_high.matmul");
  if (scale != 1.0f) u_op->setAttribute("alpha", scale);
  u_op->addOperand(t);
  u_op->addOperand(b);
  sir::Value* u =
      u_op->addResult(base + ".lora_u", sir::DataType::F32, sir::Shape{n, m});

  auto add_op = std::make_unique<sir::Operation>("sc_high.add");
  add_op->addOperand(c);
  add_op->addOperand(u);
  sir::Value* c_prime = add_op->addResult(base + ".lora_out",
                                          sir::DataType::F32, sir::Shape{n, m});

  new_ops.push_back(std::move(t_op));
  new_ops.push_back(std::move(u_op));
  new_ops.push_back(std::move(add_op));
  block.insertOpsAfter(target, std::move(new_ops));

  // Rewire the original consumers of C onto C'.
  for (sir::Operation* consumer : consumers)
    for (size_t i = 0; i < consumer->numOperands(); ++i)
      if (consumer->operand(i) == c) consumer->setOperand(i, c_prime);

  if (is_new_adapter) {
    adapter_for_weight[w] = adapters.size();
    adapters.push_back(
        {.frozen_weight = w, .A = a, .B = b, .scale = scale, .id_base = base});
    ++adapter_index;
  }
}

}  // namespace

std::expected<std::vector<GraftedAdapter>, std::string> LoraGrafter::Run(
    sir::Block& block) {
  if (spec_.rank <= 0)
    return updating::Error(updating::kLoraGrafter, "rank must be positive");

  auto targets = SelectTargets(block, spec_);
  if (!targets) return std::unexpected(targets.error());

  GraftState state{.block = block, .spec = spec_, .scale = spec_.Scale()};
  state.adapters.reserve(targets->size());
  for (sir::Operation* target : *targets) GraftSite(state, target);

  seeml::diag::Note(updating::kLoraGrafter,
                    "grafted " + std::to_string(state.adapters.size()) +
                        " adapter(s), rank=" + std::to_string(spec_.rank));
  return std::move(state.adapters);
}

}  // namespace seeml::update
