#ifndef SEEML_RUNTIME_LOADER_PLAN_LOADER_H_
#define SEEML_RUNTIME_LOADER_PLAN_LOADER_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "runtime/loader/contract.h"
#include "source/plan/metadata.h"
#include "source/plan/update_types.h"

// =============================================================================
// The loader (S7 #153, seeai.md §6) — the security boundary. From the plan
// bytes to a decoded, proven plan and its one arena: the seal hash, the
// version window, the plan contract (the header against the blob), the
// metadata section, the instruction streams, the executor contract (every
// operand bounds-proven; the staged slots, the label and token bindings, the
// segment starts), the relaxed permit (a relaxed plan is the one this binary
// was built for, F2 #206), the class-width and vocabulary scans the feeder
// enforces,
// and the arena the resource contract sized. Pure: nothing here touches an
// engine; UpdateEngine commits the result only after every rule has passed.
// =============================================================================

namespace seeml::update_rt {

/// How the eval loss excludes a final batch's wrapped duplicates (G13):
/// exactly for a lone cross-entropy (a = probs, b = labels, width =
/// classes) or MSE (a = pred, b = target, width = elements per row), by
/// real-row weight for a composite loss. The engine reads a named tail's
/// operands through its own pointers, so none of them is a source ref: a
/// loss with an operand in the source model is kWeighted.
/// kCtxKl (v28): a lone ctx-kl forward, a = q (its in[3]), b = the soft
/// teacher block (in[1], the label slot), logits = its in[0], width =
/// classes, with its top-k, its temperature and the loss scale its out[1]
/// word carries: a row is rescored from the logits as the forward scores
/// it (kernels::CtxKlRowsLoss).
struct EvalTail {
  enum Kind { kWeighted, kXent, kMse, kXentMasked, kCtxKl } kind = kWeighted;
  uint64_t a = seeml::update::kNullRef;
  uint64_t b = seeml::update::kNullRef;
  uint64_t width = 0;
  /// The cross-entropy's logits (its softmax's input), which a row whose
  /// probability underflowed is scored from (kernels::NegLogPicked).
  uint64_t logits = seeml::update::kNullRef;
  uint64_t soft_k = 0;       // kCtxKl: the teacher's top-k
  float loss_scale = 1.0f;   // kCtxKl: T^2, as the forward multiplies
  float temperature = 1.0f;  // kCtxKl: T, as the forward divides
};

/// A plan proven and decoded: its header and metadata, the four programs and
/// the emit table, and the facts the scans recovered.
struct DecodedPlan {
  seeml::update::PlanHeader header{};
  seeml::update::DecodedMetadata metadata;
  std::vector<seeml::update::UpdateInstruction> train, merge, eval, step;
  std::vector<seeml::update::EmitEntry> emit;
  uint64_t num_classes = 0;  // the narrowest softmax width, 0 = no class loss
  uint64_t vocab_bound = 0;  // the narrowest embedding table, 0 = none
  uint64_t eval_probs_ref = seeml::update::kNullRef;
  uint64_t eval_softmax_rows = 0;
  uint64_t eval_softmax_cols = 0;
  EvalTail eval_tail;
  uint64_t source_required = 0;  // bytes of the source model the programs read
  // Context distillation: the ctx-kl opcode's class count C (the bound on
  // the corpus's soft ids) and its temperature's f32 bits; 0 = none.
  uint64_t soft_classes = 0;
  uint32_t soft_temperature_bits = 0;
  bool train_reads_source = false;
  bool merge_reads_source = false;
};

/// Every container and executor rule over `plan`'s bytes, then the decode.
/// `permit` is which relaxed plans the caller may run (F2 #206; contract.h):
/// by default none, so a plan carrying a kFlagRelaxed instruction is refused
/// unless the caller names its certified seal or is a measuring instrument.
[[nodiscard]] std::expected<DecodedPlan, std::string> DecodePlan(
    const uint8_t* plan, size_t plan_size, RelaxedPlanPermit permit = {});

/// The one allocation of the update: the arena the header sized (bounded by
/// the address space and the host's memory first), zeroed, the persistent
/// segment's initial image copied in. The caller owns `data` (std::free).
struct Arena {
  uint8_t* data = nullptr;
  size_t bytes = 0;
};
[[nodiscard]] std::expected<Arena, std::string> AllocateArena(
    const seeml::update::PlanHeader& header, const uint8_t* plan);

}  // namespace seeml::update_rt

#endif  // SEEML_RUNTIME_LOADER_PLAN_LOADER_H_
