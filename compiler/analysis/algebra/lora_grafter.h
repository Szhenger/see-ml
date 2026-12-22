#ifndef SEEML_COMPILER_ANALYSIS_ALGEBRA_LORA_GRAFTER_H_
#define SEEML_COMPILER_ANALYSIS_ALGEBRA_LORA_GRAFTER_H_

#include <expected>
#include <string>
#include <vector>

#include "compiler/frontend/representation/sir.h"
#include "source/contract/split.h"  // SplitMix64Next
#include "source/plan/update_types.h"

// =============================================================================
// LoraGrafter — the low-rank adapter algebra: rewrites C = X@W into
// C' = X@W + (α/r)·(X@A)@B, injecting randomized trainable adapters A, B.
// The scale α/r is the second matmul's own `alpha` attribute (plan v19):
// three ops per site — t = X@A, u = (α/r)·t@B, C' = C + u — and the add
// then rides its GEMM (GemmAddendFuser).
// Part of analysis/algebra/ — the matmul-structure rewrites whose merge
// counterpart (merge_builder.h) materializes Δ = (α/r)·A@B.
// =============================================================================

namespace seeml::update {

/// One grafted LoRA adapter and the frozen weight it updates.
struct GraftedAdapter {
  seeml::sir::Value* frozen_weight = nullptr;  // W  [K, M] (rodata)
  seeml::sir::Value* A = nullptr;              // A  [K, r] (randn init)
  seeml::sir::Value* B = nullptr;              // B  [r, M] (zeros init)
  float scale = 1.0f;                          // α / r
  // Unique per-site naming stem ("w", or "w@1" for the second graft onto a
  // tied weight); every value id derived from this adapter uses it, keeping
  // ids unique across the training AND merge programs (Block::verify
  // enforces uniqueness).
  std::string id_base;
};

/// The key of adapter `index`'s init stream: element j of its A is a pure
/// function of this key and j (SeedPersistentImage, plan_assembly.cc).
/// Under kSum the key is seed + index. Under kIndependent the seed goes
/// through splitmix64, the index is added, and the sum goes through it
/// again, so two pairs with one sum no longer meet: over seeds 0..1023 and
/// 256 adapters every key is distinct and no two streams of up to 2^26
/// elements share a draw (update_passes_test.cc proves both).
/// tool/frontier_run.py's seeml_stream_key is this function's twin.
[[nodiscard]] inline uint64_t AdapterStreamSeed(const LoRASpec& spec,
                                                uint64_t index) {
  if (spec.streams == LoraStreams::kSum) return spec.seed + index;
  uint64_t state = spec.seed;
  uint64_t keyed = SplitMix64Next(&state) + index;
  return SplitMix64Next(&keyed);
}

class LoraGrafter {
 public:
  explicit LoraGrafter(LoRASpec spec) : spec_(std::move(spec)) {}

  /// Grafts adapters onto every eligible MatMul: the second operand must be a
  /// frozen sc_mem.weight whose name passes the target filters, and the op
  /// must not belong to the teacher subgraph (ids prefixed "t::").
  /// Because B is zero-initialized, step 0 of the update is exactly the
  /// source model — the update starts from the identity.
  [[nodiscard]] std::expected<std::vector<GraftedAdapter>, std::string> Run(
      seeml::sir::Block& block);

 private:
  LoRASpec spec_;
};

}  // namespace seeml::update

#endif  // SEEML_COMPILER_ANALYSIS_ALGEBRA_LORA_GRAFTER_H_
