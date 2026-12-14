// =============================================================================
// seeml-plan-probe — the C++ half of the frontier executor's differential
// oracle (tool/frontier_exec.py, P4 #78). Usage:
//
//   seeml-plan-probe --plan update_plan.seeu
//                    --section train|eval|merge|step
//                    --arena-in arena.bin --arena-out arena.bin
//                    [--trace trace.bin | --time N | --profile N]
//                    [--lr-bits 0xHHHHHHHH]
//                    [--step N] [--backend cpu|metal|auto] [--threads N]
//                    [--source model.smf]
//                    [--relaxed-for-measurement]
//                    [--version]
//   seeml-plan-probe --plan update_plan.seeu --section S --cost
//                    [--relaxed-for-measurement]
//
// A pure function of its inputs: (plan, section, arena image, step scalars)
// -> (arena image, write trace). It binds one executor backend to the
// caller's arena image and the plan's rodata and dispatches one section's
// instruction stream through ExecutorBackend::Execute — the very call the
// engine makes — with no feeder, no schedule, no gate and no checkpoint in
// the way. Python stages the arena (the persistent image, a batch in the
// I/O slots), names the step scalars the optimizer instructions read, and
// compares what comes back against its own, independently written
// implementation of every opcode.
//
// --trace records, after EVERY instruction (the backend is flushed first,
// so a deferred GPU instruction is complete), each extent the validator
// says the instruction writes, and whether the backend ran the instruction
// on a relaxed kernel (plan v18, kFlagRelaxed; review F42 — an exact-vs-
// exact diff must not vouch for a certified site):
//
//   u32 magic "SEPT"; u32 version 2; u64 instruction_count
//   per instruction: u32 index; u16 opcode; u16 extent_count;
//                    u32 relaxed (relaxed-kernel executions: 1 or 0);
//                    per extent: u64 arena_offset; u64 bytes; the bytes
//
// --time N is the pricing mode: one warm-up execution of the section, then
// N timed ones (each flushed) against the same staged arena, and one JSON
// line on stdout with the median / min / max milliseconds — the C++ number
// frontier_exec.py sets beside PyTorch's and MLX's for the same plan. It
// measures the instruction stream alone (no feeder, no evaluation), which
// is also all the Python side times. The line (and --profile's object)
// also carries relaxed_executions, the relaxed-kernel executions over the
// N measured runs, so a priced number says which kernels it priced.
// Each timed execution is one range, as the engine runs it (BeginRange /
// EndRange over the whole program): the Metal backend fuses an adapter's
// low-rank product into its base GEMM (F7 #138 step 4), and a range that
// reads the source model off the device runs on its CPU sub-backend. The
// line's fused_dispatches counts the fused pairs over the N runs, and its
// cpu_resident and cpu_drains the instructions a GPU backend ran on its CPU
// sub-backend and the waits for pending GPU work they forced (both decided
// by the plan and the device, not the clock: backend.h). Until
// 2026-12-11 the probe priced the unfused stream: on SmolLM-135M's exact
// Metal plan 3 % slower than the runner (181 pairs a step fuse); a relaxed
// plan's base GEMMs take the tensor-op path, which the fold declines, and
// the CPU fuses nothing, so neither moved. Plain runs, --trace and
// --profile stay unfused, since a fused pair drops a store they read.
//
// --profile N is Tier B's question — why did Tier A move — asked of one
// plan: N executions (after a warm-up) with the backend flushed after every
// instruction, wall time accumulated per opcode and, for the GEMM family,
// per shape; one JSON object on stdout, largest first. Flushing per
// instruction serializes a GPU backend, so the numbers attribute time,
// they do not predict the unprofiled step. The object also states the
// section's work per execution (gemm_flops, attention_flops — plan_work.h,
// the unit of the compiler's analysis screen; S5 #151).
//
// --cost is the deterministic half of the performance question: the
// section's work as a pure function of the plan — no arena, no backend, no
// clock — so it reads the same on every run, thread count, power state and
// machine, and a test can hold a plan to it (test/tool/plan_cost_test.py).
// One JSON object on stdout: the instruction count, the GEMM and attention
// FLOPs (plan_work.h), and the operand traffic — bytes_read over every
// operand the validator proved read-only (rodata_bytes_read and
// source_bytes_read are its frozen-weight parts) and bytes_written over
// every operand it proved written — with one row per opcode, ascending. An
// operand an instruction both reads and writes (an accumulating GEMM's C,
// an optimizer step's parameter) counts once, as written. Traffic is the
// volume a step must move, not the passes a kernel makes over it: it bounds
// the bandwidth-bound opcodes (losses, adapters, elementwise) the way FLOPs
// bound the GEMMs. (2026-12-14: a wall-clock ratio on this host moves 30 %
// with the GPU's power cap; this number cannot.)
//
// The extents come from DescribeInstruction — the bounds proof itself — so
// the trace can never claim less than the instruction was allowed to write.
// Every instruction is validated before anything executes, and the plan's
// self-hash is verified: the probe refuses what the engine would refuse.
//
// --relaxed-for-measurement (F2 #206). A plan that carries relaxed
// instructions (kFlagRelaxed) runs on a device only in the package built
// beside its granted numerics certificate; the probe holds the same rule
// and, having no certificate compiled in, refuses such a plan — unless
// this flag says the run is a measurement. It is not a certificate and
// grants nothing to a package: it is how the certifier's own instruments
// (tool/frontier_exec.py's diff, price and profile, which
// tool/certify_numerics.py verifies against) run a relaxed plan before a
// certificate can exist. The generated runner has no such flag.
// Strict arguments, as in every SeeML tool: exit 2 for a bad command line,
// 1 for a bad input.
//
// Paths. This is a build-host tool run with its invoker's own privileges,
// so a path names whatever that user may already read or write; what the
// probe adds is that it never acts on a path it has not classified. Inputs
// must be existing REGULAR files (not a directory, FIFO or device that
// would block or stream forever). Outputs are staged beside their
// destination and renamed into place only when complete, the destination
// must be absent or a regular file, and a symlink there is refused rather
// than followed — a failed run leaves no truncated image a later step
// could mistake for a result (the discipline seeml-bench keeps for
// bench.json).
// =============================================================================

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "runtime/loader/contract.h"
#include "runtime/executor/backend.h"
#include "runtime/storage/durable_io.h"
#include "runtime/verifier/plan_validator.h"
#include "source/identity/hash.h"
#include "source/identity/version.h"
#include "source/parallel/parallel_for.h"
#include "source/contract/bounds.h"
#include "source/plan/opcode_names.h"
#include "source/plan/update_types.h"
#include "source/statistics/plan_work.h"
#include "tool/probe_trace.h"

namespace {

namespace fs = std::filesystem;
namespace up = seeml::update;
namespace rt = seeml::update_rt;

[[nodiscard]] int Usage(const std::string& msg) {
  std::fprintf(stderr, "seeml-plan-probe: %s\n", msg.c_str());
  return 2;
}
[[nodiscard]] int Fail(const std::string& msg) {
  std::fprintf(stderr, "seeml-plan-probe: %s\n", msg.c_str());
  return 1;
}

/// Strict argument cursor, the seeml-update-compile idiom: every flag must
/// be known and every value present; an argv slot no Take* call consumed
/// is an error, never a default.
class Args {
 public:
  Args(int argc, char** argv)
      : argc_(argc), argv_(argv), taken_(static_cast<size_t>(argc), false) {}

  [[nodiscard]] bool Take(const char* flag) {
    for (int i = 1; i < argc_; ++i)
      if (!taken_[i] && std::strcmp(argv_[i], flag) == 0) {
        taken_[i] = true;
        return true;
      }
    return false;
  }

  /// The value after `flag`, consuming both slots. A following "--flag" is
  /// a missing value, not a value.
  [[nodiscard]] std::optional<std::string> TakeValue(const char* flag) {
    for (int i = 1; i < argc_; ++i) {
      if (taken_[i] || std::strcmp(argv_[i], flag) != 0) continue;
      if (i + 1 >= argc_ || std::strncmp(argv_[i + 1], "--", 2) == 0) {
        if (!missing_value_) missing_value_ = flag;
        return std::nullopt;
      }
      taken_[i] = taken_[i + 1] = true;
      return std::string(argv_[i + 1]);
    }
    return std::nullopt;
  }

  const std::optional<std::string>& MissingValue() const {
    return missing_value_;
  }
  [[nodiscard]] std::optional<std::string> FirstUnknown() const {
    for (int i = 1; i < argc_; ++i)
      if (!taken_[i]) return std::string(argv_[i]);
    return std::nullopt;
  }

 private:
  int argc_;
  char** argv_;
  std::vector<bool> taken_;
  std::optional<std::string> missing_value_;
};

[[nodiscard]] bool ParseU64(const std::string& s, int base, uint64_t* out) {
  if (s.empty() || s[0] == '-' || s[0] == '+') return false;
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s.c_str(), &end, base);
  if (errno != 0 || end == s.c_str() || *end != '\0') return false;
  *out = v;
  return true;
}

/// Everything the command line says, parsed and range-checked.
struct Options {
  fs::path plan, arena_in, arena_out, trace;  // trace empty = no trace
  fs::path source;  // v17: the model file an eval program reads (E12)
  std::string section;
  rt::BackendKind backend = rt::BackendKind::kCpu;
  uint32_t lr_bits = 0;
  uint64_t step = 1, threads = 0, timed = 0, profiled = 0;
  bool cost = false;  // --cost: the static work of the section, nothing run
  // --relaxed-for-measurement: by default no relaxed plan, as on a device.
  rt::RelaxedPlanPermit relaxed_permit;
};

/// An input path the probe will read: it must name an existing regular
/// file. Returns the canonical path (symlinks resolved), so the file that
/// was classified is the file that is opened.
[[nodiscard]] std::optional<fs::path> InputFile(const std::string& arg,
                                                std::string* why) {
  std::error_code ec;
  const fs::path canonical = fs::canonical(fs::path(arg), ec);
  if (ec) {
    *why = "cannot resolve '" + arg + "': " + ec.message();
    return std::nullopt;
  }
  if (!fs::is_regular_file(canonical, ec) || ec) {
    *why = "'" + arg + "' is not a regular file";
    return std::nullopt;
  }
  return canonical;
}

/// An output path the probe will create or replace: its directory must
/// exist, and the destination must be absent or a regular file — never a
/// symlink (not followed), a directory or a device. Returns the path
/// inside the canonical directory.
[[nodiscard]] std::optional<fs::path> OutputFile(const std::string& arg,
                                                 std::string* why) {
  std::error_code ec;
  const fs::path given(arg);
  if (!given.has_filename()) {
    *why = "'" + arg + "' names no file";
    return std::nullopt;
  }
  const fs::path parent =
      given.has_parent_path() ? given.parent_path() : fs::path(".");
  const fs::path dir = fs::canonical(parent, ec);
  if (ec || !fs::is_directory(dir, ec) || ec) {
    *why = "the directory of '" + arg + "' does not exist";
    return std::nullopt;
  }
  const fs::path out = dir / given.filename();
  const fs::file_status st = fs::symlink_status(out, ec);
  if (fs::exists(st) && !fs::is_regular_file(st)) {
    *why = "'" + arg +
           "' exists and is not a regular file (a symlink is "
           "refused, not followed)";
    return std::nullopt;
  }
  return out;
}

/// Parses argv into `opts`. Returns 0, or the exit code after reporting.
[[nodiscard]] int ParseOptions(int argc, char** argv, Options* opts) {
  Args args(argc, argv);
  const auto plan = args.TakeValue("--plan");
  const auto section = args.TakeValue("--section");
  const auto arena_in = args.TakeValue("--arena-in");
  const auto arena_out = args.TakeValue("--arena-out");
  const auto trace = args.TakeValue("--trace");
  const auto backend = args.TakeValue("--backend");
  const auto lr_bits = args.TakeValue("--lr-bits");
  const auto step = args.TakeValue("--step");
  const auto threads = args.TakeValue("--threads");
  const auto timed = args.TakeValue("--time");
  const auto profiled = args.TakeValue("--profile");
  const auto source = args.TakeValue("--source");
  if (args.Take("--relaxed-for-measurement"))
    opts->relaxed_permit = rt::RelaxedPlanPermit::UncertifiedForMeasurement();
  opts->cost = args.Take("--cost");
  if (const auto& flag = args.MissingValue())
    return Usage(*flag + " is missing its value");
  if (const auto unknown = args.FirstUnknown())
    return Usage("unknown argument '" + *unknown + "'");
  if (opts->cost) {
    // The cost is read off the plan: nothing is staged, bound or run, so
    // every execution argument is refused rather than silently ignored.
    if (arena_in || arena_out || trace || backend || lr_bits || step ||
        threads || timed || profiled || source)
      return Usage(
          "--cost reads the plan alone: it takes --plan, --section "
          "and --relaxed-for-measurement, nothing else");
    if (!plan || !section) return Usage("--cost wants --plan and --section");
  } else if (!plan || !section || !arena_in || !arena_out) {
    return Usage("--plan, --section, --arena-in and --arena-out are required");
  }
  if (*section != "train" && *section != "eval" && *section != "merge" &&
      *section != "step")
    return Usage("--section wants train, eval, merge or step");
  opts->section = *section;
  if (backend) {
    const auto kind = rt::ParseBackendKind(*backend);
    if (!kind) return Usage("--backend wants cpu, metal or auto");
    opts->backend = *kind;
  }
  uint64_t bits = 0;
  if (lr_bits && (!ParseU64(*lr_bits, 16, &bits) || bits > 0xFFFFFFFFull))
    return Usage("--lr-bits wants the f32 bit pattern in hex");
  opts->lr_bits = static_cast<uint32_t>(bits);
  if (step && (!ParseU64(*step, 10, &opts->step) || opts->step == 0))
    return Usage("--step wants a 1-indexed optimizer step");
  if (threads &&
      (!ParseU64(*threads, 10, &opts->threads) || opts->threads == 0 ||
       opts->threads > up::kMaxParallelThreads))
    return Usage("--threads wants an integer in [1, " +
                 std::to_string(up::kMaxParallelThreads) + "]");
  if (timed && (!ParseU64(*timed, 10, &opts->timed) || opts->timed == 0 ||
                opts->timed > 1000000))
    return Usage("--time wants an execution count in [1, 1000000]");
  if (profiled && (!ParseU64(*profiled, 10, &opts->profiled) ||
                   opts->profiled == 0 || opts->profiled > 1000000))
    return Usage("--profile wants an execution count in [1, 1000000]");
  if ((timed ? 1 : 0) + (trace ? 1 : 0) + (profiled ? 1 : 0) > 1)
    return Usage("--time, --trace and --profile are mutually exclusive");

  // Classify every path before anything is opened (see the banner).
  std::string why;
  const auto in_plan = InputFile(*plan, &why);
  if (!in_plan) return Fail(why);
  if (opts->cost) {
    opts->plan = *in_plan;
    return 0;
  }
  const auto in_arena = InputFile(*arena_in, &why);
  if (!in_arena) return Fail(why);
  const auto out_arena = OutputFile(*arena_out, &why);
  if (!out_arena) return Fail(why);
  opts->plan = *in_plan;
  opts->arena_in = *in_arena;
  opts->arena_out = *out_arena;
  if (source) {
    // Any section may read the source model: the eval program's f32
    // weights (v17), every program's in an adapter-only plan (v21). The
    // file is read only where the section's extents need it.
    const auto in_source = InputFile(*source, &why);
    if (!in_source) return Fail(why);
    opts->source = *in_source;
  }
  if (trace) {
    const auto out_trace = OutputFile(*trace, &why);
    if (!out_trace) return Fail(why);
    opts->trace = *out_trace;
  }
  return 0;
}

[[nodiscard]] bool ReadFile(const fs::path& path, std::vector<uint8_t>* out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streamoff size = f.tellg();
  if (size < 0) return false;
  out->resize(static_cast<size_t>(size));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out->data()), size);
  return static_cast<bool>(f);
}

/// A file written beside its destination and renamed into place by
/// Commit(); destroyed uncommitted, it removes what it staged. The staging
/// file is the storage role's sidecar: a new file under a name of its own,
/// so nothing found beside the destination is written through or removed.
class StagedFile {
 public:
  explicit StagedFile(const fs::path& destination)
      : destination_(destination),
        stream_(rt::OpenSidecarStream(destination.string(), &staging_)),
        ok_(stream_ != nullptr) {}
  ~StagedFile() {
    if (stream_) std::fclose(stream_);
    if (committed_ || staging_.empty()) return;
    std::error_code ec;
    fs::remove(staging_, ec);
  }
  StagedFile(const StagedFile&) = delete;
  StagedFile& operator=(const StagedFile&) = delete;

  bool ok() const { return ok_; }
  void Write(const void* data, size_t bytes) {
    if (ok_ && bytes != 0) ok_ = std::fwrite(data, 1, bytes, stream_) == bytes;
  }
  template <typename T>
  void Put(T value) {
    Write(&value, sizeof(value));
  }
  /// Flushes, closes and renames; false if any byte failed to land.
  [[nodiscard]] bool Commit() {
    if (!stream_) return false;
    const bool closed = std::fclose(stream_) == 0;
    stream_ = nullptr;
    if (!closed || !ok_) return false;
    std::error_code ec;
    fs::rename(staging_, destination_, ec);
    committed_ = !ec;
    return committed_;
  }

 private:
  fs::path destination_;
  std::string staging_;
  std::FILE* stream_;
  bool ok_;
  bool committed_ = false;
};

/// One validated section of one plan, ready to dispatch.
struct Program {
  up::PlanHeader header;
  std::vector<up::UpdateInstruction> instructions;
  std::vector<rt::InstructionExtents> extents;  // what each may write
};

/// Verifies the plan as the engine's loader would (magic, version window,
/// self-hash, section bounds) and validates every instruction of `section`
/// before any of them runs. Returns an error message, or empty.
std::string LoadProgram(const std::vector<uint8_t>& plan,
                        const std::string& section,
                        rt::RelaxedPlanPermit permit, Program* out) {
  if (plan.size() < sizeof(up::PlanHeader)) return "plan is truncated";
  up::PlanHeader& h = out->header;
  std::memcpy(&h, plan.data(), sizeof(h));
  if (h.magic != up::kSeeuMagic) return "not a .seeu plan";
  if (h.version < up::kSeeuOldestReadable || h.version > up::kSeeuVersion)
    return "unsupported plan version " + std::to_string(h.version);
  if (up::PlanSelfHash(plan.data(), plan.size(),
                       offsetof(up::PlanHeader, plan_hash)) != h.plan_hash)
    return "plan integrity check failed (plan_hash)";
  // The engine's contracts, as the engine runs them (CR2 #143 F58): the
  // header's sections, arena relations, slots and hyperparameters, then
  // every instruction of every program — the staged slots unwritten, the
  // softmax and gather provenance, the column scales, the emit table. A
  // plan the device would refuse must not price or diff here as if it
  // ran. (The Python plane cannot re-seal a plan, so this refusal has no
  // Python test; the engine's own tests prove the contracts.)
  if (auto r = rt::VerifyPlanContract(h, plan.size()); !r) return r.error();
  {
    auto decode = [&](uint64_t off, uint64_t count, auto& out) {
      out.resize(static_cast<size_t>(count));
      if (count)
        std::memcpy(out.data(), plan.data() + off,
                    static_cast<size_t>(count) * sizeof(out[0]));
    };
    std::vector<up::UpdateInstruction> train, merge, eval, step;
    std::vector<up::EmitEntry> emit;
    decode(h.train_instr_offset, h.train_instr_count, train);
    decode(h.merge_instr_offset, h.merge_instr_count, merge);
    decode(h.eval_instr_offset, h.eval_instr_count, eval);
    decode(h.step_instr_offset, h.step_instr_count, step);
    decode(h.emit_table_offset, h.emit_count, emit);
    if (auto r = rt::VerifyExecutorContract(
            train, merge, eval, step, emit,
            std::span<const uint8_t>(plan.data() + h.rodata_offset,
                                     h.rodata_size),
            h);
        !r)
      return r.error();
    // The device's relaxed rule (F2 #206), under the probe's own permit:
    // none, or the measurement permission --relaxed-for-measurement names.
    if (auto r = rt::VerifyRelaxedPermit(h, train, merge, eval, step, permit);
        !r)
      return r.error() +
             " (seeml-plan-probe measures an uncertified "
             "relaxed plan only under --relaxed-for-measurement)";
  }

  uint64_t off = h.train_instr_offset, count = h.train_instr_count;
  if (section == "eval") off = h.eval_instr_offset, count = h.eval_instr_count;
  if (section == "merge")
    off = h.merge_instr_offset, count = h.merge_instr_count;
  if (section == "step") off = h.step_instr_offset, count = h.step_instr_count;
  uint64_t bytes = 0;
  if (!rt::MulOk(count, sizeof(up::UpdateInstruction), &bytes) ||
      !rt::RangeOk(off, bytes, plan.size()) ||
      !rt::RangeOk(h.rodata_offset, h.rodata_size, plan.size()))
    return "a plan section lies outside the file";
  out->instructions.resize(static_cast<size_t>(count));
  if (count) std::memcpy(out->instructions.data(), plan.data() + off, bytes);

  // The executor contract above decided, program by program, where a
  // source ref may stand; this pass only recovers the extents it proved.
  out->extents.reserve(out->instructions.size());
  for (size_t i = 0; i < out->instructions.size(); ++i) {
    auto e = rt::DescribeInstruction(out->instructions[i], h.arena_size,
                                     h.rodata_size, h.version,
                                     /*allow_source=*/true);
    if (!e) return "instruction " + std::to_string(i) + ": " + e.error();
    out->extents.push_back(*e);
  }
  return {};
}

/// Cost mode: the section's work read off its validated instructions and the
/// extents the validator proved — one JSON object on stdout, byte-identical
/// for a given plan and section wherever and whenever it is asked.
void PrintCost(const Program& program, const std::string& section) {
  struct Row {
    uint64_t count = 0, read = 0, written = 0;
  };
  std::map<uint16_t, Row> rows;  // by opcode, ascending
  uint64_t read = 0, written = 0, rodata = 0, source = 0;
  for (size_t i = 0; i < program.instructions.size(); ++i) {
    Row& row = rows[program.instructions[i].opcode];
    ++row.count;
    const rt::InstructionExtents& ex = program.extents[i];
    for (size_t j = 0; j < ex.count; ++j) {
      const rt::OperandExtent& operand = ex.ranges[j];
      if (operand.write) {
        row.written = up::SatAdd(row.written, operand.bytes);
        written = up::SatAdd(written, operand.bytes);
        continue;
      }
      row.read = up::SatAdd(row.read, operand.bytes);
      read = up::SatAdd(read, operand.bytes);
      if (operand.rodata) rodata = up::SatAdd(rodata, operand.bytes);
      if (operand.source) source = up::SatAdd(source, operand.bytes);
    }
  }
  const std::span<const up::UpdateInstruction> stream(program.instructions);
  std::printf(
      "{\"section\": \"%s\", \"plan_version\": %u, "
      "\"instructions\": %zu, \"gemm_flops\": %" PRIu64
      ", \"attention_flops\": %" PRIu64 ", \"bytes_read\": %" PRIu64
      ", \"rodata_bytes_read\": %" PRIu64 ", \"source_bytes_read\": %" PRIu64
      ", \"bytes_written\": %" PRIu64 ", \"rows\": [",
      section.c_str(), program.header.version, program.instructions.size(),
      up::GemmFlops(stream), up::AttentionFlops(stream), read, rodata, source,
      written);
  bool first = true;
  for (const auto& [opcode, row] : rows) {
    const char* name = up::OpCodeName(opcode);
    std::printf("%s{\"opcode\": %u, \"name\": \"%s\", \"count\": %" PRIu64
                ", \"bytes_read\": %" PRIu64 ", \"bytes_written\": %" PRIu64
                "}",
                first ? "" : ", ", static_cast<unsigned>(opcode),
                name ? name : "?", row.count, row.read, row.written);
    first = false;
  }
  std::printf("]}\n");
}

/// Pricing mode: one warm-up execution, then `timed` flushed executions
/// against the same arena, each one range as the engine runs it; one JSON
/// line on stdout.
std::string TimeProgram(rt::ExecutorBackend& backend, const Program& program,
                        const rt::StepParams& params,
                        const std::string& section, uint64_t timed) {
  using Clock = std::chrono::steady_clock;
  std::vector<double> ms;
  uint64_t relaxed_after_warmup = 0, fused_after_warmup = 0;
  uint64_t resident_after_warmup = 0, drains_after_warmup = 0;
  const std::span<const up::UpdateInstruction> all(program.instructions);
  for (uint64_t run = 0; run <= timed; ++run) {  // run 0 is the warm-up
    const auto t0 = Clock::now();
    backend.BeginRange(all, 0, all.size());
    for (size_t i = 0; i < all.size(); ++i)
      if (auto r = backend.Execute(all[i], params); !r) {
        backend.EndRange();
        return "instruction " + std::to_string(i) + ": " + r.error();
      }
    auto flushed = backend.Flush();
    backend.EndRange();
    if (!flushed) return "flush: " + flushed.error();
    if (run) {
      ms.push_back(
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    } else {
      relaxed_after_warmup = backend.relaxed_executions();
      fused_after_warmup = backend.fused_dispatches();
      resident_after_warmup = backend.cpu_resident_executions();
      drains_after_warmup = backend.cpu_resident_drains();
    }
  }
  std::sort(ms.begin(), ms.end());
  const size_t n = ms.size();
  std::printf(
      "{\"backend\": \"%s\", \"section\": \"%s\", "
      "\"executions\": %zu, \"ms_median\": %.4f, "
      "\"ms_min\": %.4f, \"ms_max\": %.4f, "
      "\"relaxed_executions\": %" PRIu64
      ", "
      "\"fused_dispatches\": %" PRIu64 ", \"cpu_resident\": %" PRIu64
      ", \"cpu_drains\": %" PRIu64 "}\n",
      backend.name(), section.c_str(), n,
      n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]), ms.front(),
      ms.back(), backend.relaxed_executions() - relaxed_after_warmup,
      backend.fused_dispatches() - fused_after_warmup,
      backend.cpu_resident_executions() - resident_after_warmup,
      backend.cpu_resident_drains() - drains_after_warmup);
  return {};
}

/// Profile mode: per-opcode (and per-GEMM-shape) wall time over `runs`
/// executions, each instruction flushed; one JSON object on stdout.
std::string ProfileProgram(rt::ExecutorBackend& backend, const Program& program,
                           const rt::StepParams& params, uint64_t runs) {
  using Clock = std::chrono::steady_clock;
  std::map<std::string, std::pair<double, uint64_t>> rows;  // ms, count
  auto key_of = [](const up::UpdateInstruction& ins) {
    std::string key = "op" + std::to_string(ins.opcode);
    const auto op = static_cast<up::OpCode>(ins.opcode);
    const bool gemm =
        op == up::OpCode::kGemmNN || op == up::OpCode::kGemmNT ||
        op == up::OpCode::kGemmTN || op == up::OpCode::kGemmAccNN ||
        op == up::OpCode::kGemmNNQ8 || op == up::OpCode::kGemmNTQ8 ||
        op == up::OpCode::kGemmNNBF16 || op == up::OpCode::kGemmNTBF16;
    if (gemm)
      key += " M" + std::to_string(ins.out[0]) + " N" +
             std::to_string(ins.out[1]) + " K" + std::to_string(ins.out[2]);
    return key;
  };
  double total = 0.0;
  uint64_t relaxed_after_warmup = 0;
  for (uint64_t run = 0; run <= runs; ++run) {  // run 0 is the warm-up
    if (run == 1) relaxed_after_warmup = backend.relaxed_executions();
    for (size_t i = 0; i < program.instructions.size(); ++i) {
      const auto t0 = Clock::now();
      if (auto r = backend.Execute(program.instructions[i], params); !r)
        return "instruction " + std::to_string(i) + ": " + r.error();
      if (auto r = backend.Flush(); !r) return "flush: " + r.error();
      if (run == 0) continue;
      const double ms =
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      auto& row = rows[key_of(program.instructions[i])];
      row.first += ms;
      ++row.second;
      total += ms;
    }
  }
  std::vector<std::pair<std::string, std::pair<double, uint64_t>>> sorted(
      rows.begin(), rows.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
    return a.second.first > b.second.first;
  });
  const double n = static_cast<double>(runs);
  // The section's work, per execution, in the unit the compiler's screens
  // use (S5 #151 acceptance 3): GEMM 2*M*N*K and attention FLOPs of the
  // instructions this probe just ran (source/statistics/plan_work.h).
  const std::span<const up::UpdateInstruction> stream(program.instructions);
  std::printf("{\"backend\": \"%s\", \"executions\": %" PRIu64
              ", \"ms_per_execution\": %.4f, \"relaxed_executions\": %" PRIu64
              ", \"gemm_flops\": %" PRIu64 ", \"attention_flops\": %" PRIu64
              ", \"rows\": [",
              backend.name(), runs, total / n,
              backend.relaxed_executions() - relaxed_after_warmup,
              up::GemmFlops(stream), up::AttentionFlops(stream));
  for (size_t i = 0; i < sorted.size(); ++i)
    std::printf("%s{\"key\": \"%s\", \"ms\": %.4f, \"calls\": %" PRIu64 "}",
                i ? ", " : "", sorted[i].first.c_str(),
                sorted[i].second.first / n, sorted[i].second.second / runs);
  std::printf("]}\n");
  return {};
}

/// Oracle mode: executes the section once; with `trace`, flushes after
/// every instruction and records each extent it was allowed to write and
/// whether a relaxed kernel ran it (trace v2).
std::string RunProgram(rt::ExecutorBackend& backend, const Program& program,
                       const rt::StepParams& params, const uint8_t* arena,
                       StagedFile* trace) {
  if (trace) {
    trace->Put<uint32_t>(seeml::tool::kProbeTraceMagic);
    trace->Put<uint32_t>(seeml::tool::kProbeTraceVersion);
    trace->Put<uint64_t>(program.instructions.size());
  }
  for (size_t i = 0; i < program.instructions.size(); ++i) {
    const uint64_t relaxed_before = backend.relaxed_executions();
    if (auto r = backend.Execute(program.instructions[i], params); !r)
      return "instruction " + std::to_string(i) + ": " + r.error();
    if (!trace) continue;
    if (auto r = backend.Flush(); !r) return "flush: " + r.error();
    const rt::InstructionExtents& ext = program.extents[i];
    uint16_t writes = 0;
    for (size_t k = 0; k < ext.count; ++k)
      writes += ext.ranges[k].write ? 1 : 0;
    trace->Put<uint32_t>(static_cast<uint32_t>(i));
    trace->Put<uint16_t>(program.instructions[i].opcode);
    trace->Put<uint16_t>(writes);
    trace->Put<uint32_t>(
        static_cast<uint32_t>(backend.relaxed_executions() - relaxed_before));
    for (size_t k = 0; k < ext.count; ++k) {
      const rt::OperandExtent& e = ext.ranges[k];
      if (!e.write) continue;
      trace->Put<uint64_t>(e.off);
      trace->Put<uint64_t>(e.bytes);
      trace->Write(arena + e.off, static_cast<size_t>(e.bytes));
    }
  }
  if (auto r = backend.Flush(); !r) return "flush: " + r.error();
  return {};
}

}  // namespace

int main(int argc, char** argv) {
  // --version short-circuits, as in every SeeML tool.
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--version") == 0) {
      std::printf("seeml-plan-probe %s\n", up::kSeemlVersion);
      return 0;
    }
  Options opts;
  if (const int rc = ParseOptions(argc, argv, &opts); rc != 0) return rc;
  if (opts.threads)
    up::SetParallelThreadCount(static_cast<size_t>(opts.threads));

  // The plan: verified and validated before anything executes.
  std::vector<uint8_t> plan;
  if (!ReadFile(opts.plan, &plan)) return Fail("cannot read the plan");
  Program program;
  if (const std::string err =
          LoadProgram(plan, opts.section, opts.relaxed_permit, &program);
      !err.empty())
    return Fail(err);
  if (opts.cost) {
    PrintCost(program, opts.section);
    return 0;
  }
  const up::PlanHeader& h = program.header;

  // The arena: the caller's image read straight into the backend-aligned
  // allocation — one resident copy, as the engine holds, not a staging
  // vector beside it (twice the arena: 17 GB for an 8.6 GB arena, which a
  // 16 GB host cannot hold at all and which skews a timing well before).
  std::error_code size_ec;
  const uintmax_t image_bytes = fs::file_size(opts.arena_in, size_ec);
  if (size_ec) return Fail("cannot read the arena image");
  if (image_bytes != h.arena_size)
    return Fail("the arena image is " + std::to_string(image_bytes) +
                " bytes; the plan declares " + std::to_string(h.arena_size));
  const size_t aligned =
      std::max<size_t>(
          1, (static_cast<size_t>(h.arena_size) + rt::kArenaAlignment - 1) /
                 rt::kArenaAlignment) *
      rt::kArenaAlignment;
  struct Free {
    void operator()(uint8_t* p) const { std::free(p); }
  };
  std::unique_ptr<uint8_t, Free> arena(
      static_cast<uint8_t*>(std::aligned_alloc(rt::kArenaAlignment, aligned)));
  if (!arena) return Fail("cannot allocate the arena");
  std::memset(arena.get() + h.arena_size, 0, aligned - h.arena_size);
  {
    std::ifstream f(opts.arena_in, std::ios::binary);
    f.read(reinterpret_cast<char*>(arena.get()),
           static_cast<std::streamsize>(h.arena_size));
    if (!f || static_cast<uint64_t>(f.gcount()) != h.arena_size)
      return Fail("cannot read the arena image");
  }

  // The backend: bound and configured exactly as the engine binds it.
  auto selected = rt::CreateBackend(opts.backend);
  if (!selected) return Fail(selected.error());
  rt::ExecutorBackend& backend = *selected->backend;
  if (auto r = backend.Bind(arena.get(), aligned, plan.data() + h.rodata_offset,
                            h.rodata_size, plan.size() - h.rodata_offset);
      !r)
    return Fail("bind: " + r.error());
  // v17: an eval program that reads the source model needs the file, and
  // the file must be the one the plan was compiled from and cover every
  // extent the program reads — the engine's BindSourceModel checks, here.
  std::vector<uint8_t> source_bytes;
  uint64_t source_needed = 0;
  for (const rt::InstructionExtents& ex : program.extents)
    for (size_t i = 0; i < ex.count; ++i)
      if (ex.ranges[i].source)
        source_needed =
            std::max(source_needed, ex.ranges[i].off + ex.ranges[i].bytes);
  if (source_needed > 0) {
    if (opts.source.empty())
      return Fail("the program reads the source model: pass --source");
    if (!ReadFile(opts.source, &source_bytes))
      return Fail("cannot read --source");
    if (up::ContentHash64(source_bytes.data(), source_bytes.size()) !=
        h.source_model_hash)
      return Fail("--source does not match the plan's source_model_hash");
    if (source_bytes.size() < source_needed)
      return Fail("--source is shorter than the program reads");
    if (auto r = backend.BindSource(source_bytes.data(), source_bytes.size());
        !r)
      return Fail("bind source: " + r.error());
  }
  rt::kernels::KernelPolicy policy;
  if (h.gemm_tile_k) policy.gemm_tiles.k = h.gemm_tile_k;
  if (h.gemm_tile_n) policy.gemm_tiles.n = h.gemm_tile_n;
  backend.Configure(policy);

  float lr = 0.0f;
  std::memcpy(&lr, &opts.lr_bits, sizeof(lr));
  const rt::StepParams params{.lr = lr,
                              .beta1 = h.beta1,
                              .beta2 = h.beta2,
                              .eps = h.eps,
                              .weight_decay = h.weight_decay,
                              .step = opts.step};

  if (opts.timed) {
    if (const std::string err =
            TimeProgram(backend, program, params, opts.section, opts.timed);
        !err.empty())
      return Fail(err);
  } else if (opts.profiled) {
    if (const std::string err =
            ProfileProgram(backend, program, params, opts.profiled);
        !err.empty())
      return Fail(err);
  } else {
    std::optional<StagedFile> trace;
    if (!opts.trace.empty()) {
      trace.emplace(opts.trace);
      if (!trace->ok()) return Fail("cannot stage the trace");
    }
    if (const std::string err = RunProgram(
            backend, program, params, arena.get(), trace ? &*trace : nullptr);
        !err.empty())
      return Fail(err);
    if (trace && !trace->Commit()) return Fail("short write to the trace");
  }

  // The arena image out — after a timed run too: the caller's contract is
  // that --arena-out always exists on exit 0.
  StagedFile out(opts.arena_out);
  if (!out.ok()) return Fail("cannot stage the arena image");
  out.Write(arena.get(), static_cast<size_t>(h.arena_size));
  if (!out.Commit()) return Fail("short write to the arena image");
  std::fprintf(stderr,
               "seeml-plan-probe: %s, %zu instruction(s), %s, %" PRIu64
               " relaxed-kernel execution(s)\n",
               opts.section.c_str(), program.instructions.size(),
               backend.name(), backend.relaxed_executions());
  return 0;
}
