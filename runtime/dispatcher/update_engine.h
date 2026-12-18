#ifndef SEEML_RUNTIME_DISPATCHER_UPDATE_ENGINE_H_
#define SEEML_RUNTIME_DISPATCHER_UPDATE_ENGINE_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <string>
#include <vector>

#include "runtime/gating/gate.h"
#include "source/platform/file_map.h"
#include "runtime/loader/plan_loader.h"
#include "runtime/profiler/step_timings.h"
#include "source/plan/metadata.h"
#include "source/plan/update_types.h"
#include "runtime/executor/backend.h"
#include "runtime/pipeline/dataset.h"

// =============================================================================
// UpdateEngine — the bare-metal virtual machine that executes a compiled
// .seeu Update Plan on-device.
//
// Lifecycle (the ML analog of an OS software update):
//   Load       the plan is borrowed from the binary image (LoadFromMemory:
//              the package's .incbin blob, which a GPU backend may wrap
//              zero-copy), mapped from the file beside the binary
//              (LoadFromFileMapped: a private, page-aligned mapping the
//              page cache serves — the disk-resident package mode of
//              #158, the same (pointer, size) the embedded form hands over
//              and the same zero-copy residency), or read whole into one
//              heap buffer (LoadFromFile: a buffered read, for tools and
//              tests); then one aligned arena allocation. A loaded update
//              therefore holds the plan plus the arena — the figure the
//              final memory gate and the field reports' RSS / (arena +
//              plan) ratio both count.
//   Train      N steps of {feed batch → execute instruction stream}; each
//              step is forward + backward + optimizer, fully pre-compiled.
//              Interruptible: the persistent segment checkpoints atomically.
//   RunMerge   executes the merge program: W' = W + (α/r)·A@B.
//   Commit     patches the merged weights into a copy of the source model
//              file and atomically renames it into place. The source model
//              is never modified — a failed update leaves the device intact.
//
// The runtime is partitioned by role; the engine only abstracts the update
// process, verifying at every boundary that each subsystem was used
// correctly (contract.h):
//   pipeline/     SDS corpus decode and pipelined batch staging — gated by
//                 VerifyFeederContract
//   executor/     the kernel families the dispatcher executes — gated by
//                 VerifyExecutorContract (via verifier/) — behind the
//                 ExecutorBackend seam: the CPU library is the reference,
//                 a GPU backend (Metal) is opt-in per SelectBackend
//   verifier/     load-time bounds proof of every instruction operand
//   storage/      durable state: checkpoints and the atomic commit path
//   diagnostics/  every error crossing the engine's Train boundary must be
//                 attributable to a registered unit (WellFormedDiagnostic)
// =============================================================================

namespace seeml::update_rt {

struct DurableWriteStats;  // runtime/storage/durable_io.h
struct CheckpointRecord;   // runtime/storage/checkpoint.h

struct TrainOptions {
  std::string checkpoint_path;    // empty = no checkpointing
  uint64_t checkpoint_every = 0;  // steps between checkpoints (0 = off)
  // Keep every periodic checkpoint: the one at step N is also written as
  // `<checkpoint_path>.step-<N>` (KeptCheckpointPath), which no later save
  // to checkpoint_path replaces, so the run leaves its whole trajectory on
  // disk and not only its last state. The run itself is untouched — the
  // files are copies of states it passes through. A run is refused where
  // another's kept checkpoints stand: it would replace some and leave the
  // rest, one trajectory to look at and two in truth. To a resume, and to a
  // further Train of the same engine, "another" is one of another plan or
  // binding, and past the step it goes on from one of another horizon too
  // (`steps` given: the schedule is stretched).
  bool keep_checkpoints = false;
  uint64_t log_every = 100;  // steps between loss log lines (0 = quiet)
  // Load checkpoint_path before training. Strict (CR4 #221): no file at the
  // path is a fresh run; a file that is there and cannot be resumed — not a
  // checkpoint, corrupt, an older format, another plan's, another corpus's,
  // split's, seed's or backend's, or one whose stored losses the engine
  // does not re-measure to the bit — fails Train, and is left as it was.
  bool resume = false;

  // The LR schedule's horizon, in optimizer steps (E8, #91). 0 = derive it
  // from the run, which is what every ordinary caller wants:
  //   a fresh run of N steps anneals over N;
  //   a resumed run with no explicit step count trains the REMAINDER to
  //     the horizon its checkpoint recorded, on that same schedule — so an
  //     interrupted-and-resumed update is bit-identical to an
  //     uninterrupted one;
  //   a resumed run given an explicit step count anneals over
  //     (resumed step + that count): more steps were asked for, so the
  //     schedule is stretched to cover them rather than left to idle at
  //     the floor.
  // Set it to train the first k steps of a longer schedule deliberately.
  // Until E8 the horizon was the plan's compile-time default_steps whatever
  // the run did: a shorter run never annealed, a longer one sat at the
  // floor (LR 0 by the old default) for the excess, and --resume with no
  // step count ran a whole extra budget entirely past the horizon.
  uint64_t horizon_steps = 0;

  // Held-out validation set: evaluated with the plan's eval program (forward
  // + loss, no parameter mutation) before and after training. When present,
  // TrainReport::improved() gates on validation loss — the honest regression
  // gate — instead of the training-loss windows.
  Dataset* validation = nullptr;

  // Periodic evaluation and the best state (E9, #92). With a validation set
  // and eval_every > 0 the run evaluates every eval_every optimizer steps
  // (kEvalEveryAuto: max(1, steps / 10)) and keeps a copy of the persistent
  // segment at the best validation loss seen — the source model's own score
  // being the bar to beat. When training ends, THAT state is what the arena
  // holds, so merge and commit ship the best evaluated update rather than
  // the last one: on a small corpus the endpoint is often past the minimum,
  // and a state that is still better than step 0 used to be committed while
  // a better one was thrown away. The extra evaluation never touches a
  // training bit (the eval program writes transients only), and the copy is
  // one more persistent_size allocation, made at Train.
  // patience > 0 stops the run after that many consecutive evaluations
  // without a new best. eval_every == 0 is the pre-E9 loop: evaluate
  // before and after, commit the last state, bit for bit.
  static constexpr uint64_t kEvalEveryAuto = ~0ULL;
  uint64_t eval_every = 0;
  uint64_t patience = 0;

  // Cooperative cancellation, polled once per step. A long-running update on
  // a device must be interruptible; combined with checkpointing the update
  // resumes where it stopped.
  std::function<bool()> should_stop;

  // Record the per-step training loss into TrainReport::loss_curve
  // (one float per step, reserved up front).
  bool record_loss_curve = false;
};

/// One evaluation pass's results. Loss is the mean over compiled-batch
/// chunks (the final partial batch wraps, per the fixed-shape contract);
/// accuracy — available when the plan trains against class labels — is
/// exact: argmax-vs-label over every real sample once, with the wrapped
/// duplicates of the final batch excluded from the count.
struct EvalMetrics {
  float loss = 0.0f;
  float accuracy = 0.0f;
  bool has_accuracy = false;
};

struct TrainReport {
  uint64_t steps = 0;             // steps actually executed
  bool stopped_early = false;     // should_stop() interrupted the run
  float initial_avg_loss = 0.0f;  // mean training loss over the first window
  float final_avg_loss = 0.0f;    // mean training loss over the last window

  bool has_validation = false;
  float val_initial_loss = 0.0f;  // eval-program loss before training —
                                  // the SOURCE model's, also across resumes
  float val_final_loss = 0.0f;    // eval-program loss of the state the run
                                  // leaves in the arena (the best one when
                                  // tracked, else the last)

  // The best-state bookkeeping (E9). When best tracking ran, best_step is
  // the step whose state the arena holds and val_last_* score the state the
  // run actually ended on; they equal val_final_* whenever the endpoint was
  // the best. eval_every / patience are the values the run resolved.
  bool best_tracked = false;
  uint64_t best_step = 0;
  float val_last_loss = 0.0f;
  float val_last_accuracy = 0.0f;
  uint64_t evaluations = 0;  // periodic evaluations run (not the two
                             // bracketing ones)
  // Wall seconds of the optimizer steps themselves (S0 #146): staging each
  // batch, the train program G times, the step program — evaluations and
  // checkpoint saves excluded. The runtime screen's measured step is this
  // over `steps`.
  double step_seconds = 0.0;
  double eval_seconds = 0.0;  // wall seconds inside every evaluation of
                              // the run, bracketing ones included (F9
                              // #140: the gate's share of the update)
  // The storage role (CR4 #145): the periodic checkpoints the run saved,
  // and what they cost on disk in total — the bytes written and the fsyncs
  // that succeeded (each file's and its directory's).
  uint64_t checkpoints = 0;
  uint64_t checkpoint_bytes = 0;
  uint64_t checkpoint_fsyncs = 0;
  bool stopped_by_patience = false;
  // CR4 #221. A stopped run: whether the checkpoint file holds the state
  // the run stopped at (false with no checkpoint path, and for a fresh run
  // stopped before its first step, which wrote none). resumed_step is the
  // step the call resumed a checkpoint at (0 = it resumed none), and
  // resume_evaluations the validation passes that resume spent re-measuring
  // the gate's stored losses (the source model's, and the best state's).
  bool stop_checkpointed = false;
  uint64_t resumed_step = 0;
  uint64_t resume_evaluations = 0;
  uint64_t eval_every = 0;
  uint64_t patience = 0;

  // Task-level metric next to the loss the gate compares: exact held-out
  // argmax accuracy before/after, for plans trained on class labels. The
  // gate itself stays loss-driven — accuracy is reported so callers (and
  // the generated driver) can see what the update did to task quality.
  bool has_val_accuracy = false;
  float val_initial_accuracy = 0.0f;
  float val_final_accuracy = 0.0f;

  std::vector<float> loss_curve;  // per-step loss (record_loss_curve)

  /// The regression gate: validation loss when a held-out set was supplied,
  /// training-window trend otherwise.
  bool improved() const {
    return has_validation ? val_final_loss < val_initial_loss
                          : final_avg_loss < initial_avg_loss;
  }

  /// The gate with a margin (#67): the loss must fall by at least
  /// `min_fraction` of its initial value. Zero is exactly improved() —
  /// today's strict comparison — so a calibration-only drift of 1e-7 still
  /// passes at the default and is refused at any positive margin.
  bool ImprovedBy(float min_fraction) const {
    if (!improved()) return false;
    if (!(min_fraction > 0.0f)) return true;
    const float before = has_validation ? val_initial_loss : initial_avg_loss;
    const float after = has_validation ? val_final_loss : final_avg_loss;
    return after <= before * (1.0f - min_fraction);
  }

  /// The accuracy gate (#67): held-out argmax accuracy must not have
  /// dropped. Vacuously true when the plan reports no accuracy (MSE,
  /// distillation, no validation split) — callers that require it must
  /// check has_val_accuracy first and treat its absence as a usage error.
  bool AccuracyHeld() const {
    return !has_val_accuracy || val_final_accuracy >= val_initial_accuracy;
  }
};

class UpdateEngine {
 public:
  UpdateEngine();
  ~UpdateEngine();

  UpdateEngine(const UpdateEngine&) = delete;
  UpdateEngine& operator=(const UpdateEngine&) = delete;

  /// Chooses the executor backend (default: cpu). kAuto resolves to Metal
  /// when a device exists and to the CPU otherwise (backend_note() says
  /// which and why); kMetal is a hard error where unavailable. May be
  /// called before or after a Load — a loaded plan is re-bound, and a
  /// backend that cannot bind it is refused, leaving the current one.
  [[nodiscard]] std::expected<void, std::string> SelectBackend(
      BackendKind requested);
  /// The resolved backend: its name ("cpu" | "metal"), its device label,
  /// and the fallback note from an `auto` resolution (empty if none).
  BackendKind backend_kind() const { return backend_kind_; }
  /// The relaxed instructions this engine runs exact because the plan's
  /// certificate covers the CPU alone and the backend is another (0 on
  /// the CPU, under an all-backend certificate, or for an exact plan).
  uint64_t relaxed_declined() const { return relaxed_declined_; }
  const char* backend_name() const;
  std::string backend_device() const;
  /// Whether an evaluation counts accuracy: the label slot holds class
  /// labels — all of it (label_kind 1), or its first word a row beside a
  /// teacher's block (label_kind 3) — and the eval program runs a class
  /// softmax over the batch. The mixed objective has both; a lone ctx-kl
  /// has the labels and no such softmax.
  [[nodiscard]] bool MeasuresAccuracy() const;
  const std::string& backend_note() const { return backend_note_; }
  /// Instructions the backend has run on a relaxed kernel (plan v18) since
  /// it was selected — ExecutorBackend::relaxed_executions. Zero on the
  /// reference build whatever the plan says; the generated driver writes
  /// it into the run report so a measured row says which kernels it
  /// measured (review F42).
  uint64_t relaxed_executions() const;
  /// Instruction pairs the backend ran as one dispatch — the Metal
  /// backend's low-rank epilogue fold (F7 #138 step 4); zero elsewhere.
  uint64_t fused_dispatches() const;
  /// Instructions a GPU backend ran on its CPU sub-backend, and the waits
  /// for pending GPU work they forced — ExecutorBackend's counters: what a
  /// step costs that FLOPs and traffic do not show, counted, not clocked.
  uint64_t cpu_resident_executions() const;
  uint64_t cpu_resident_drains() const;
  /// The CPU GEMM tile geometry the loaded plan's header selects (v11;
  /// the runtime defaults for zero fields or a pre-v11 plan). A
  /// throughput knob the compiler decided; no result bit depends on it.
  kernels::GemmTiles gemm_tiles() const;

  /// Every load takes the caller's RelaxedPlanPermit (F2 #206,
  /// runtime/loader/contract.h) and by default admits no relaxed plan: a
  /// plan carrying a kFlagRelaxed instruction loads only for the caller that
  /// names its certified seal (the generated runner, from the hash its
  /// build compiled in) or that says it is a measuring instrument.
  ///
  /// Loads a plan the caller keeps alive (embedded object-file byte arrays).
  [[nodiscard]] std::expected<void, std::string> LoadFromMemory(
      const uint8_t* plan, size_t size, RelaxedPlanPermit permit = {});
  /// Reads the plan file whole into a heap buffer the engine owns.
  [[nodiscard]] std::expected<void, std::string> LoadFromFile(
      const std::string& path, RelaxedPlanPermit permit = {});
  /// Maps the plan file (#158): a private copy-on-write mapping, so the
  /// bytes are page-aligned, the page cache serves them (no copy, no
  /// second resident image), the file is never written through it, and
  /// the pages are writable in the sense the Metal backend's zero-copy
  /// residency requires — exactly the memory the `.incbin` embedding
  /// provides. Validated as every load is: magic, version gate, the seal
  /// (plan_hash), both contracts. A file that is absent, not a plan, or
  /// corrupt is refused and leaves any previously loaded plan usable.
  [[nodiscard]] std::expected<void, std::string> LoadFromFileMapped(
      const std::string& path, RelaxedPlanPermit permit = {});

  [[nodiscard]] std::expected<TrainReport, std::string> Train(
      Dataset& data, uint64_t steps, const TrainOptions& options = {});

  /// Runs the evaluation program (forward + loss, no parameter mutation)
  /// over `data`, one full pass in compiled-batch chunks, and returns the
  /// mean loss. The training state is untouched.
  [[nodiscard]] std::expected<float, std::string> Evaluate(Dataset& data);

  /// Evaluate(), plus exact argmax accuracy for class-label plans (the
  /// probabilities the eval program's softmax already materializes are
  /// compared against the staged labels; wrapped duplicate samples in the
  /// final batch are excluded, so every sample counts exactly once).
  [[nodiscard]] std::expected<EvalMetrics, std::string> EvaluateMetricsImpl(
      Dataset& data);
  [[nodiscard]] std::expected<EvalMetrics, std::string> EvaluateMetrics(
      Dataset& data);

  /// Executes the merge program (materializes each adapter's weight delta).
  [[nodiscard]] std::expected<void, std::string> RunMerge();

  /// Applies the emit table: copies the source model file — verifying it
  /// hashes to the plan's source_model_hash first — adds every adapter delta
  /// to its f32 weight range, and durably (fsync + atomic rename) writes
  /// `out_path`.
  [[nodiscard]] std::expected<void, std::string> CommitToModel(
      const std::string& source_model_path, const std::string& out_path) const;

  /// The report of a committed model (S4 #150): writes
  /// `out_path` + ".export.json" for the file CommitToModel just wrote, in
  /// the exporter's schema, so the committed model — which keeps the source's
  /// tokenizer section — compiles again. It carries the file's own hash, the
  /// section's hash, and the tokenizer parity the plan's metadata recorded
  /// for the source (the section is copied byte for byte, so that proof
  /// still describes it); the logits parity is marked not run: the weights
  /// are no longer the checkpoint's. A plan bound to no tokenizer writes
  /// nothing — such a model needs no report.
  [[nodiscard]] std::expected<void, std::string> WriteCommittedModelReport(
      const std::string& out_path) const;

  /// Checks that `source_model_path` hashes to the plan's source_model_hash,
  /// without training or writing anything. CommitToModel re-verifies the
  /// copy it patches (no TOCTOU window); calling this right after load
  /// merely fails fast — a mismatched model costs one file scan instead of
  /// a full training run. Plans with no hash binding (hash 0) always pass.
  /// Binds the source model file for the eval program (plan v17, E12 #95).
  /// A plan compiled with --quantize-base / --bf16-base from a model FILE
  /// scores what ships: its eval program reads the student's frozen weights
  /// as the f32 the commit patches, straight from this file, instead of the
  /// plan's narrow copies. The file is verified against source_model_hash,
  /// checked to cover every extent the eval program reads, and mapped
  /// read-only for the engine's lifetime (or the next plan load). Until it
  /// is bound such a plan refuses to evaluate. A plan that does not need it
  /// (scores_shipped() == false) accepts the call as VerifySourceModel.
  [[nodiscard]] std::expected<void, std::string> BindSourceModel(
      const std::string& source_model_path);
  /// The eval program reads the source model file (v17): its losses are
  /// the shipped function's, not the in-plan proxy's.
  bool scores_shipped() const { return source_required_ > 0; }

  [[nodiscard]] std::expected<void, std::string> VerifySourceModel(
      const std::string& source_model_path) const;

  /// `stats`, when given, receives what the checkpoint cost on disk.
  [[nodiscard]] std::expected<void, std::string> SaveCheckpoint(
      const std::string& path, DurableWriteStats* stats = nullptr) const;
  [[nodiscard]] std::expected<void, std::string> LoadCheckpoint(
      const std::string& path);

  // --- Introspection / test hooks -------------------------------------------
  const seeml::update::PlanHeader& header() const { return header_; }
  /// The plan's metadata section (v23): `present` is false for a plan
  /// without one.
  const seeml::update::DecodedMetadata& metadata() const { return metadata_; }
  /// The loaded plan's bytes and their count (borrowed, mapped or owned).
  const uint8_t* plan_data() const { return plan_; }
  size_t plan_size() const { return plan_size_; }
  float LossValue() const;
  uint8_t* arena() { return arena_; }
  uint64_t step() const { return step_; }
  void SetStep(uint64_t s) { step_ = s; }
  /// The horizon EffectiveLr anneals over: the current run's (set by
  /// Train, restored by LoadCheckpoint), or the plan's default_steps when
  /// no run has set one. SetHorizon is the test hook beside SetStep.
  uint64_t horizon() const {
    return horizon_ ? horizon_ : header_.default_steps;
  }
  void SetHorizon(uint64_t steps) { horizon_ = steps; }
  /// The scheduled learning rate at the current step — a pure function of
  /// (header_, step_). Public so the schedule's boundary behavior (warmup
  /// edges, horizon clamp, floor) is directly testable; it scales every
  /// optimizer step.
  float EffectiveLr() const;

  /// Executes the training instruction stream once against whatever is in the
  /// I/O slots right now (no data feeding). Used for gradient verification.
  /// Under gradient accumulation this is ONE grad execution: it folds the
  /// slots' micro-batch into the accumulators and never steps.
  void ExecuteTrainOnce();
  /// Micro-batches accumulated per optimizer step (1 = the classic step).
  uint64_t grad_accum_steps() const { return grad_accum_; }

  /// The step-latency accumulator (zeros unless built with
  /// -DSEEML_STEP_TIMING; reset by every successful Load).
  StepTimings step_timings() const { return profiler_.timings(); }
  void ResetStepTimings() { profiler_.Reset(); }

 private:
  /// Validates the candidate plan and commits engine state only if every
  /// contract passes: a rejected re-Load leaves the previous plan loaded
  /// and fully usable.
  [[nodiscard]] std::expected<void, std::string> Initialize(
      const uint8_t* plan, size_t plan_size, RelaxedPlanPermit permit);
  /// The resume of TrainOptions::checkpoint_path (CR4 #221): loads it, holds
  /// it to the run (step, binding, backend, corpus, split, horizon,
  /// patience), replays the feeder to its step and re-measures the gate's
  /// stored losses. Any refusal names its reason.
  [[nodiscard]] std::expected<void, std::string> ResumeFromCheckpoint(
      Dataset& data, const TrainOptions& options, bool explicit_steps);
  /// Scores the source state and the best state on `validation` and holds
  /// the checkpoint's stored losses and accuracies to those bits; the
  /// persistent segment is byte for byte what it was when this returns.
  [[nodiscard]] std::expected<void, std::string> RemeasureGate(
      Dataset& validation, const std::string& path);
  /// The training loop itself; Train wraps it with the diagnostics contract.
  [[nodiscard]] std::expected<TrainReport, std::string> TrainImpl(
      Dataset& data, uint64_t steps, const TrainOptions& options);
  /// keep_checkpoints: refuses a run whose kept checkpoints would stand among
  /// another's (TrainOptions). Reads headers alone and changes nothing, so it
  /// runs before anything is loaded.
  [[nodiscard]] std::expected<void, std::string> HoldKeptToRun(
      const Dataset& data, uint64_t steps, const TrainOptions& options) const;
  /// TrainImpl's phases, in the order it runs them (S8 #154). Whether a
  /// checkpoint was resumed; the step count of this call, with the run's
  /// horizon decided; the gate's baseline and the first best state; the
  /// steps, with their periodic evaluations and checkpoints; the bracketing
  /// evaluation and the best-state restore.
  [[nodiscard]] std::expected<bool, std::string> ResumeIfAsked(
      Dataset& data, const TrainOptions& options, bool explicit_steps);
  [[nodiscard]] std::expected<uint64_t, std::string> DecideStepsAndHorizon(
      uint64_t steps, bool explicit_steps, const TrainOptions& options);
  [[nodiscard]] std::expected<void, std::string> OpenValidation(
      const TrainOptions& options, bool track_best, TrainReport* report);
  [[nodiscard]] std::expected<void, std::string> RunSteps(
      Dataset& data, uint64_t steps, const TrainOptions& options,
      bool track_best, bool from_checkpoint, TrainReport* report);
  [[nodiscard]] std::expected<void, std::string> CloseValidation(
      const TrainOptions& options, bool track_best, TrainReport* report);
  [[nodiscard]] std::expected<void, std::string> ValidateDataset(
      Dataset& data) const;
  /// Dispatches [begin, end) of `program` through the backend and flushes
  /// it, so the arena is coherent when the range returns. A backend failure
  /// (a GPU command buffer that did not complete) is an executor error.
  [[nodiscard]] std::expected<void, std::string> Execute(
      const std::vector<seeml::update::UpdateInstruction>& program);
  [[nodiscard]] std::expected<void, std::string> ExecuteRange(
      const std::vector<seeml::update::UpdateInstruction>& program,
      size_t begin, size_t end);
  /// Execute(train_program_), phase-timed under SEEML_STEP_TIMING.
  [[nodiscard]] std::expected<void, std::string> ExecuteTrainProgram();
  /// Execute(step_program_) (gradient accumulation), timed as optimizer.
  [[nodiscard]] std::expected<void, std::string> ExecuteStepProgram();

  const float* ReadPtr(uint64_t ref) const;
  float* WritePtr(uint64_t ref);

  seeml::update::PlanHeader header_{};
  seeml::update::DecodedMetadata metadata_{};
  // Step-latency instrumentation (SEEML_STEP_TIMING): phase boundaries of
  // the training stream, scanned once at load; zeros/unused otherwise.
  // Unconditional members keep the class layout build-independent.
  // Every step-timing site (SEEML_STEP_TIMING) is the profiler's (#202).
  StepProfiler profiler_{};
  std::vector<uint8_t> owned_plan_;  // LoadFromFile: a heap copy
  // An mmap'd file region owned by the engine (the platform seam's,
  // source/platform/file_map.h): unmapped on Release, on destruction, or
  // when a move-assignment supersedes it.
  using Mapping = seeml::platform::FileMapping;
  // LoadFromFileMapped: the plan file's private mapping (#158), released
  // with the engine or when another load supersedes it.
  Mapping plan_map_;
  const uint8_t* plan_ = nullptr;  // borrowed, plan_map_.data, or owned
  size_t plan_size_ = 0;

  std::vector<seeml::update::UpdateInstruction> train_program_;
  std::vector<seeml::update::UpdateInstruction> merge_program_;
  std::vector<seeml::update::UpdateInstruction> eval_program_;
  // Gradient accumulation (v9): the optimizer program, run once per
  // grad_accum_ executions of train_program_; empty when grad_accum_ == 1.
  std::vector<seeml::update::UpdateInstruction> step_program_;
  uint64_t grad_accum_ = 1;
  std::vector<seeml::update::EmitEntry> emit_table_;

  uint8_t* arena_ = nullptr;         // single aligned allocation
  size_t arena_bytes_ = 0;           // its rounded-up length
  const uint8_t* rodata_ = nullptr;  // points into the plan blob
  // The executor behind the seam (backend.h); constructed as the CPU
  // reference, replaced by SelectBackend. Declared after the address
  // spaces it binds; the destructor still releases it explicitly first.
  std::unique_ptr<ExecutorBackend> backend_;
  BackendKind backend_kind_ = BackendKind::kCpu;
  // The loaded plan's permit is scoped to the CPU, and how many relaxed
  // instructions KeepRelaxedInScope cleared for another backend.
  bool relaxed_cpu_only_ = false;
  uint64_t relaxed_declined_ = 0;
  void KeepRelaxedInScope();
  std::string backend_note_;
  // The bound source model (v17): a read-only mmap of the file, the byte
  // extent the programs' source refs need from it (0 = none), and which
  // programs besides the eval one read it — the train / step programs and
  // the merge program of an adapter-only plan (v21) — so their entry
  // points refuse to run unbound the way Evaluate does.
  Mapping source_;
  uint64_t source_required_ = 0;
  bool train_reads_source_ = false;
  bool merge_reads_source_ = false;
  uint64_t step_ = 0;     // 1-indexed AdamW timestep
  uint64_t horizon_ = 0;  // run LR horizon; 0 = plan default

  // The run's identity and the best state (E9, #92), carried into every
  // checkpoint (SEKP v5) and restored from one. `binding_` is set from the
  // datasets at Train; a resume whose datasets disagree with the
  // checkpoint's is refused. best_state_ is empty until a tracked run
  // snapshots the persistent segment.
  struct RunBinding {
    bool bound = false;
    uint64_t shuffle_origin = 0;
    uint64_t train_samples = 0;
    uint64_t val_samples = 0;
    // v6 (CR4 #221): the corpus's and the split's identity as the datasets
    // name them (0 = unnamed), and the backend (kCkptBackend*).
    uint64_t corpus_hash = 0;
    uint64_t split_hash = 0;
    uint32_t backend = 0;
    /// Every field: what a checkpoint of this run is, and all it is.
    bool operator==(const RunBinding&) const = default;
  } binding_;
  /// The binding a run over these datasets on this backend carries.
  RunBinding BindingOf(const Dataset& data, const Dataset* validation) const;
  /// The binding a checkpoint carries.
  static RunBinding BindingOf(const CheckpointRecord& record);
  /// This engine's backend as a checkpoint names it.
  uint32_t CheckpointBackend() const;
  GateState gate_;       // the source model's score, the best state, patience
  LossWindows windows_;  // the train-loss gate's windows, the run's
  uint64_t resume_evaluations_ = 0;     // RemeasureGate's passes, this call
  double eval_seconds_ = 0.0;           // accumulated by EvaluateMetrics
  uint64_t num_classes_ = 0;            // softmax width, 0 = no class loss
  uint64_t vocab_bound_ = 0;            // narrowest embedding table, 0 = none
  uint64_t soft_classes_ = 0;           // the ctx-kl opcode's C, 0 = none
  uint32_t soft_temperature_bits_ = 0;  // its temperature's f32 bits
  bool merged_ = false;

  // Where the eval program materializes its softmax probabilities — the
  // basis of the accuracy metric. kNullRef when the eval program carries no
  // class-label softmax (MSE / pure-distillation plans).
  // How the eval loss excludes a final batch's wrapped duplicates (G13):
  // exactly for a lone cross-entropy (a = probs, b = labels, width =
  // classes) or MSE (a = pred, b = target, width = elements per row),
  // by real-row weight for a composite loss.
  EvalTail eval_tail_;  // the loader's (runtime/loader/plan_loader.h)
  double RealRowLoss(uint64_t real, const uint8_t* label_slot,
                     uint64_t* counted) const;
  uint64_t eval_probs_ref_ = seeml::update::kNullRef;
  uint64_t eval_softmax_rows_ = 0;
  uint64_t eval_softmax_cols_ = 0;
};

}  // namespace seeml::update_rt

#endif  // SEEML_RUNTIME_DISPATCHER_UPDATE_ENGINE_H_
