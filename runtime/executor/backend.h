#ifndef SEEML_RUNTIME_EXECUTOR_BACKEND_H_
#define SEEML_RUNTIME_EXECUTOR_BACKEND_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "runtime/executor/kernel_policy.h"
#include "source/plan/instruction.h"

// =============================================================================
// ExecutorBackend — the seam between the engine's instruction stream and the
// kernels that execute it (roadmap Project 5, G1b-1).
//
// The engine decodes, validates and sequences the plan; a backend executes
// one instruction at a time against the two address spaces the plan
// addresses (the mutable arena and the read-only rodata), and may defer the
// work — a GPU backend batches consecutive instructions into one command
// buffer — until Flush(), after which every byte of the arena is coherent
// for CPU reads. The CPU backend is the existing kernel library behind the
// same call sites, in the same argument order: zero behavioral change, the
// bitwise-deterministic reference every other backend is measured against.
//
// Determinism doctrine (docs/roadmap.md, Project 5): a backend must be
// bitwise-reproducible against itself at any thread or threadgroup count;
// different backends compare at tolerance (FMA contraction differs), and
// the backend name is recorded wherever results are compared.
// =============================================================================

namespace seeml::update_rt {

enum class BackendKind : uint8_t {
  kCpu = 0,    // the portable kernel library (default; builds anywhere)
  kMetal = 1,  // Apple GPU; an error where no device or no Metal build exists
  kAuto = 2,   // Metal when a device is present, else CPU (with a note)
};

const char* BackendKindName(BackendKind kind);
/// "cpu" | "metal" | "auto" (case-sensitive); nullopt for anything else.
std::optional<BackendKind> ParseBackendKind(std::string_view text);

/// The arena alignment every backend may rely on. Page alignment (16 KiB on
/// Apple Silicon, a multiple of every 4 KiB host page) lets a GPU backend
/// wrap the arena as a zero-copy shared buffer; on the CPU path it changes
/// the allocation's address, never a result bit.
inline constexpr size_t kArenaAlignment = 16384;

/// Per-execution scalars the optimizer instructions read from the engine:
/// the scheduled learning rate at this step and the header's AdamW
/// hyperparameters. Every other operand rides in the instruction word.
struct StepParams {
  float lr = 0.0f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float weight_decay = 0.0f;
  uint64_t step = 0;  // 1-indexed AdamW timestep
};

/// The one verdict both backends return for a gradient whose L2 norm is not
/// finite at a clip — the fused optimizer steps' and the standalone
/// kClipNorm's (CR1 #142 F09 / F11): the step is refused and nothing it
/// would have written is written. The CPU refuses at Execute; the Metal
/// backend's clip kernels raise a flag the parameter-writing kernels honor,
/// and Flush reports it. One string, so a twin test can hold the two
/// backends to the same words. The norms are not one number: the CPU sums
/// the squares in double, the Metal kernels in f32, so a finite norm above
/// sqrt(FLT_MAX), about 1.8e19, overflows on Metal and is refused there
/// where the CPU clips it.
inline constexpr const char* kNonFiniteNormRefusal =
    "gradient norm is not finite — the step was refused with this tensor's "
    "parameters and optimizer state untouched; the run ends here and "
    "nothing is committed";
/// The 8-bit moment step's verdict (v27, #192) for a new moment that is not
/// finite — or a stored block scale that is not a finite non-negative float
/// — which no clip measured: refused before anything is written, as above.
/// The Metal backend raises the refusal flag to 2 for it.
inline constexpr const char* kNonFiniteMomentRefusal =
    "optimizer moments are not finite — the 8-bit step was refused with the "
    "parameters and optimizer state untouched";
/// kClipNorm's threshold is a finite positive float: the validator refuses
/// any other, and a backend handed one anyway refuses the instruction
/// rather than scale by it (CR1 #142 F13 / F18).
inline constexpr const char* kClipThresholdRefusal =
    "clip threshold is not a finite positive float — the instruction was "
    "refused with the gradient untouched";

class ExecutorBackend {
 public:
  virtual ~ExecutorBackend() = default;

  virtual const char* name() const = 0;    // "cpu" | "metal"
  virtual std::string device() const = 0;  // human-readable device label

  /// Binds the address spaces for the plan about to execute. `arena` is
  /// kArenaAlignment-aligned and `arena_bytes` a multiple of it; both
  /// pointers stay valid until the next Bind or the backend's destruction.
  /// `rodata_mapped_bytes` is how much readable memory follows `rodata`
  /// inside the plan blob (>= rodata_bytes): a GPU backend may wrap the
  /// frozen weights zero-copy only if whole pages of the blob cover them.
  /// A backend that cannot bind (no device, a buffer wrap refused) reports
  /// why and leaves nothing half-bound: the PREVIOUS binding, if any,
  /// stays intact and executable — the engine relies on it to keep a
  /// loaded plan usable after a refused re-Load.
  [[nodiscard]] virtual std::expected<void, std::string> Bind(
      uint8_t* arena, uint64_t arena_bytes, const uint8_t* rodata,
      uint64_t rodata_bytes, uint64_t rodata_mapped_bytes) = 0;

  /// Binds the third, read-only address space (plan v17): the source model
  /// file, mapped by the engine, that the eval program's source refs read.
  /// `data` stays valid until the next BindSource or the backend's
  /// destruction; nullptr unbinds. A backend binds it wherever it binds
  /// rodata (a GPU backend wraps the mapping as a buffer).
  [[nodiscard]] virtual std::expected<void, std::string> BindSource(
      const uint8_t* data, uint64_t bytes) = 0;

  /// Tells the backend how the loaded plan wants its kernels run beyond
  /// what the instruction stream says — today the CPU GEMM tile geometry
  /// the compiler wrote into the header (v11). Called after every
  /// successful Bind, before any Execute. A backend whose kernels do not
  /// take the policy (the GPU: its own tiles) ignores it; results never
  /// depend on it on any backend.
  virtual void Configure(const kernels::KernelPolicy& /*policy*/) {}

  /// Executes (or enqueues) one validated instruction. The engine's
  /// validator proved every operand before dispatch; the backend trusts the
  /// instruction blindly, exactly as the pre-seam switch did.
  [[nodiscard]] virtual std::expected<void, std::string> Execute(
      const seeml::update::UpdateInstruction& ins,
      const StepParams& params) = 0;

  /// The engine is about to execute `program[begin, end)`, one program's
  /// instructions in order (ExecuteRange), and EndRange follows its Flush.
  /// The whole program comes with the range because a backend that plans
  /// across instructions must see what follows the range: the bench build
  /// runs the train program as three ranges (forward, backward, optimizer),
  /// and the Metal backend's low-rank fold (F7 #138 step 4) drops a store
  /// only when nothing in the PROGRAM reads it again. A backend that keeps
  /// the source model off its device (Metal, past the GPU's working set;
  /// F5 #133) runs the whole range on its CPU sub-backend when any
  /// instruction of it reads the source — draining the device around each
  /// such instruction cost eight times the CPU's own evaluation. The
  /// defaults do nothing: a backend that executes everything where it is
  /// told needs neither.
  virtual void BeginRange(
      std::span<const seeml::update::UpdateInstruction> /*program*/,
      size_t /*begin*/, size_t /*end*/) {}
  virtual void EndRange() {}

  /// Completes all deferred work. After a successful Flush the arena's
  /// bytes are what the instruction sequence so far computed, readable by
  /// the CPU (loss slot, eval probabilities, checkpoints, merge deltas).
  [[nodiscard]] virtual std::expected<void, std::string> Flush() = 0;

  /// How many instructions this backend has run on a RELAXED kernel since
  /// it was built (plan v18 / v20, kFlagRelaxed): the Accelerate SGEMM
  /// paths on the CPU, the tensor-op GEMMs and the matrix-tile tiled
  /// attention kernels on Metal. The bit is a permission, so a backend
  /// that never takes it (the reference build; a skinny shape or a head
  /// wider than 64 on Metal) reports fewer than the instructions carrying
  /// it — and the
  /// count is what tells "this run measured the certified kernel" from
  /// "this run measured the exact one and vouched for nothing" (review
  /// F42: seeml-plan-probe records it per instruction, the frontier diff
  /// report carries it, a certificate verify refuses a zero). Counted when
  /// the instruction is dispatched or encoded, so it is current after
  /// Execute returns on a deferring backend too.
  virtual uint64_t relaxed_executions() const { return 0; }
  /// F7 #138 step 4: instruction pairs this backend ran as one dispatch
  /// (the Metal backend's low-rank epilogue fold); 0 elsewhere.
  virtual uint64_t fused_dispatches() const { return 0; }
  /// Instructions a deferring backend ran on its CPU sub-backend since it
  /// was built — on Metal the MSE and KL losses, a shape past a kernel's
  /// limits, a reader of a source model the GPU does not hold — and, of
  /// those, the ones that first had to wait for pending GPU work they
  /// depend on (a drain: the command buffer committed and waited for in the
  /// middle of a range). Both are decided by the plan's instructions and
  /// the bound device, never by timing, so a program that drains twice
  /// drains twice on every execution after its first: the part of a GPU
  /// step's cost that FLOPs and operand traffic cannot see, counted instead
  /// of clocked (docs/benchmarks.md, "Cost before clock"). (The first
  /// execution can read one lower: a kernel's scratch buffer that grows on
  /// first use flushes once, uncounted, and a later instruction then finds
  /// nothing pending. Count after a warm-up, as seeml-plan-probe does.) 0
  /// on the CPU backend, which defers nothing.
  virtual uint64_t cpu_resident_executions() const { return 0; }
  virtual uint64_t cpu_resident_drains() const { return 0; }
};

/// The reference backend: the portable kernel library, thread-count
/// invariant by construction (kernel_policy.h).
std::unique_ptr<ExecutorBackend> CreateCpuBackend();

/// True when the CPU backend computes a relaxed (v18) instruction with the
/// exact portable kernel — every build but one with SEEML_ACCELERATE, where
/// the frozen-weight f32 GEMMs run on Accelerate's SGEMM instead.
bool CpuBackendRelaxedIsExact();

/// A resolved backend choice. `resolved` names what was actually built
/// (kAuto never survives resolution); `note` explains a fallback the
/// caller should log, and is empty otherwise.
struct BackendSelection {
  std::unique_ptr<ExecutorBackend> backend;
  BackendKind resolved = BackendKind::kCpu;
  std::string note;
};

/// Resolves `requested`: kCpu always succeeds; kMetal fails loudly where no
/// device or no Metal build exists; kAuto degrades to the CPU with a note —
/// exactly the behavior a Metal-less Mac (or a CI runner) needs.
[[nodiscard]] std::expected<BackendSelection, std::string> CreateBackend(
    BackendKind requested);

}  // namespace seeml::update_rt

#endif  // SEEML_RUNTIME_EXECUTOR_BACKEND_H_
