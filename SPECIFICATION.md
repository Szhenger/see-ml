# SeeML Technical Documentation

This document enumerates every programming language, framework, library, system
interface, and piece of tooling used to build SeeML, and describes the compiler
and runtime architectures at the level a contributing (or forking) software
engineer needs. It is a technology specification, not a machine-learning
tutorial — for the concepts the system implements, see `docs/compiler.md` and
`docs/runtime.md`.

Repository shape: C++ sources and headers, Objective-C++, Python, POSIX
shell and three workflow files; the recorded runs under `docs/ledger/`
are most of the rest. Live counts by extension:
`git ls-files | sed -n 's/.*\.//p' | sort | uniq -c`. Top-level directories:
`compiler/`, `runtime/`, `source/`, `tool/`, `test/`, `build/`, `docs/`,
`.github/`.

---

## 1. Languages

### C++23 (ISO, no extensions)

The entire product — compiler, runtime, and the C++ tools — is C++23,
compiled with `-std=c++23 -O2 -Wall -Wextra -Wold-style-cast -Werror -pthread` (strict ISO:
`CMAKE_CXX_EXTENSIONS OFF`; MSVC arms use `/W4 /WX`). The standard was chosen
for exactly one feature: **`std::expected`**, which is the universal error
idiom — every fallible API returns `std::expected<T, std::string>`, and error
builders return `std::unexpected` (`compiler/diagnostics/diagnostic.h`).

| Standard | Features used |
|---|---|
| C++23 | `std::expected` / `std::unexpected` (pervasive; the reason for C++23) |
| C++20 | `std::span`, `std::source_location` (logging/diagnostics), `std::bit_cast`, `std::endian::native` static asserts (one per binary format), designated initializers, `starts_with`/`contains`, `std::erase_if`; exactly one `concept` (`Streamable`, in the test framework) |
| C++17 and earlier | `std::string_view`, `std::optional`, `std::variant`, `std::filesystem` (compiler/tools/tests only — **never** in the vendored runtime), `<thread>`/`<mutex>`/`<atomic>`/`<condition_variable>` |

Deliberately **not** used: `<ranges>`, `<format>`/`std::print` (formatting is
`printf`-family with `<cinttypes>` macros, or `ostringstream`), `<mdspan>`,
`std::jthread`, coroutines, `<=>`, SIMD intrinsics (no `<immintrin.h>` /
`<arm_neon.h>` — vectorization is left to the optimizer, aided by a
`SEEML_RESTRICT` macro wrapping `__restrict__`). Exceptions and RTTI are on;
the thread pool propagates exceptions via `std::exception_ptr`.

Naming and layout are Google-style (`STYLE.md`), with repo-root-relative
includes (`#include "compiler/frontend/..."`, enabled by `-I.`). A
discipline that spans several files is gathered by one façade header
(`sir.h`, `update_passes.h`, `update_types.h` and `seetest.h` re-export
with `// IWYU pragma: export`; `update_kernels.h` and `builders.h`
by plain include). A `.clangd` file sets `-std=c++23` for the language server.

### Objective-C++ and Metal Shading Language (Apple-only)

Two `.mm` files — `runtime/executor/metal_backend.mm` (the executor
backend, §7) and `runtime/executor/metal_gemm.mm` (a GEMM correctness
harness) — are built with ARC (`-fobjc-arc`) against
`-framework Metal -framework Foundation`, on Apple hosts only, by both
build drivers and the emitted package's `build.sh`. `SEEML_NO_METAL` (any
value but empty, 0, off, false, no or n) opts out; `metal_backend_stub.cc`
then takes the backend's place, as it does on every other host, so no non-Apple
translation unit references a Metal symbol. There are no `.metal` files:
the kernels are C++ string literals (`runtime/executor/metal_kernels.h`,
versioned with the CPU kernels; the harness's GEMMs come from
`test/support/metal_gemm_source.cc`), JIT-compiled via
`newLibraryWithSource:options:error:`, so no Metal toolchain is needed to
build anything.

### POSIX shell

Both build scripts are `#!/bin/sh` with `set -e` — POSIX, not bash: the
in-tree driver `build/build.sh` and the *generated* per-package `build.sh`
(emitted from a template in `compiler/backend/packaging/native_emitter.cc`,
which uses POSIX `${VAR-default}` expansion for the tile-flag override).

### Python 3

Build host only — the **Python plane** of the two-plane design
(`docs/next-project/README.md`): export, packaging, measurement,
autotuning, certification and reference execution. Nothing on the device
path touches Python. Three dependency tiers (`pyproject.toml`): the
standard library (`tool/pack_update.py`, `tool/autotune.py`,
`tool/bench_compare.py`, `certify_numerics.py verify`); NumPy
(`tool/frontier_exec.py`, `certify_numerics.py certify`,
`export_model.py --hf` / `--demo-decoder`); torch and optionally MLX
(`tool/export_model.py`'s `nn.Module` path, the frontier backends),
imported function-locally so every tool byte-compiles without them. The
gated stack is `tool/requirements-pinned.txt` — **CPython 3.14.7, torch
2.14.0, NumPy 2.5.3** — and the floors are `tool/requirements.txt`
(Python 3.9, NumPy 1.17, torch 1.7): no 3.10+ syntax in any tool, and CI
runs the tools on both interpreters (§9).

---

## 2. Dependencies

### C++: zero third-party dependencies

Every non-project include in `compiler/`, `runtime/`, `source/`, `tool/`, and
`test/` is a C++/C standard header, a POSIX header, a Win32 header, or an
Apple framework header. There is no vendored third-party code, no
`FetchContent`, no submodules, and the only `find_package` is
`Threads`. This is a design pillar: the emitted package must build on a
machine that has never seen this repository, so the runtime's dependency
surface is the C++23 standard library plus POSIX file I/O.

### Python: two required packages, build host only

`torch>=1.7` (bound set by `nn.SiLU`) and `numpy>=1.17` (bound set by
`np.random.Generator`). The exporter writes every multi-byte field
explicitly little-endian and streams both containers, so a model exports
at about its own size in memory and a corpus at constant memory;
`test/tool/export_model_test.py` holds it to byte oracles and pins the
default demos' digests (`test/tool/demo_digests.json`).

### System interfaces (all direct, no wrapper libraries)

| Interface | Where | Purpose |
|---|---|---|
| `std::thread` + `<mutex>`/`<condition_variable>`/`<atomic>` | `source/parallel/parallel_for.cc`, `runtime/pipeline/batch_pipeline.cc` | Worker pool and feeder thread. No direct `pthread_*` calls; `-pthread` at compile and link. |
| POSIX file I/O: `open`/`write`/`fsync` (`fcntl(F_FULLFSYNC)` on Darwin)/`close`, `rename`, directory fsync, `flock(LOCK_EX\|LOCK_NB)`, `fseeko`, `getpid` | `source/platform/durable.h` (every OS call); `runtime/storage/durable_io.cc` holds the durable sequences and makes none | Durable sidecar-then-atomic-rename writes, commit lock, random-access durable edits. Win32 branches (`CreateFileA`, `MoveFileExA`, …) exist but nothing builds them (§12). |
| `sysctlbyname("hw.l1dcachesize"/"hw.l2cachesize"/"hw.physicalcpu"/"hw.cachelinesize"/"hw.memsize")` | `compiler/backend/architecture/host_arch.cc`; `hw.memsize` in `source/platform/memory.h` | Apple host cache/memory detection for GEMM tiling and memory gating. |
| `sysconf(_SC_LEVEL*_CACHE*, _SC_NPROCESSORS_ONLN, _SC_PHYS_PAGES)` + sysfs `/sys/devices/system/cpu/*/topology/` scan | same | Linux equivalents (topology scan is Linux-only). Fallback: `std::thread::hardware_concurrency()`. |
| `std::aligned_alloc(kArenaAlignment, …)`, 16 KiB | `runtime/loader/plan_loader.cc` (`AllocateArena`) | The single arena allocation, page-aligned for the Metal backend (§7). |
| `isatty(1)`, `localtime_r`/`localtime_s` | test runner, logger | Color gating, timestamps. |

`mmap`: the compiler maps the source model read-only (`model_reader.cc`)
and gives large tensor payloads their own anonymous mappings
(`source/language/model_format.h`) so releasing one returns its pages;
both fall back to the heap off POSIX. The runtime maps a source
model its programs read (read-only, `UpdateEngine::BindSourceModel`) and,
in the disk mode, the plan (copy-on-write, `LoadFromFileMapped`, §3),
both through `source/platform/file_map.h`; an
embedded plan is borrowed from the binary image, and `LoadFromFile`
(tools, tests) reads one into a heap buffer. ISA detection is compile-time
(`__aarch64__`, `__AVX2__`, `__AVX512F__`, `__FMA__`), not runtime CPUID.

---

## 3. Build systems

Two coequal build paths produce identical artifacts; CI treats the shell
driver as canonical.

**CMake ≥ 3.20** (`CMakeLists.txt`): `LANGUAGES CXX` only — the `.mm` files
are compiled through the CXX driver by source property. The release version
is *extracted* from `source/identity/version.h` (`kSeemlVersion`, the single
source of truth) with `file(STRINGS …)` + regex, failing configuration if
unparseable. Targets: the static libraries `seeml_parallel`, `seeml_sir`,
`seeml_tokenizer`, `seeml_update`, `seeml_update_rt`; the C++ tools of §10;
the runner in its disk mode (`seeml-model-update`:
`runtime/host/update_main.cc` with no embedded plan, so the tree builds
and analyses the device's `main` too); a `seeml_testing` library; the 34
suites and the runner's end-to-end script under `add_test`. Switches:

- `SEEML_SANITIZE` (semicolon list → `-fsanitize=<list> -fno-omit-frame-pointer -g`),
  used as `"address;undefined"` and `"thread"` in CI.
- `SEEML_FUZZ=ON` → `seeml_fuzz_formats` under libFuzzer and ASan (clang only).
- `SEEML_BENCH=ON` → `seeml-bench`, and the runtime's per-phase step clock.
- `SEEML_ACCELERATE=ON` (Apple) → the CPU backend runs a relaxed plan's f32-
  and int8-weight GEMMs on Accelerate.
- `SEEML_NO_METAL=ON` → the Metal stub on Apple hosts too.
- `SEEML_SOURCE_DIR` (a definition) — repo path baked into test binaries so
  the emitter suite can vendor real runtime sources.

**`build/build.sh`**: pure POSIX sh, `CXX="${CXX:-c++}"`, compiles every
translation unit serially into `build/*.o` and links loose objects (no `ar`)
into the same tools and suites, reading `SEEML_BENCH`, `SEEML_ACCELERATE`
and `SEEML_NO_METAL` from the environment. It is the CI matrix's path and
CodeQL's traced build, and the only path on hosts without CMake.

**Toolchain floor** (documented in `README.md`, enforced by CI pins): GCC 13+,
Apple Clang 15+, or Clang 19+ with libstdc++ — libstdc++ hides `<expected>`
behind `__cpp_concepts >= 202002L`, a macro Clang only defines from 19.

**The generated package build** — the third, outward-facing build system:
`EmitNativePackage` writes `update_plan.seeu`, the same plan as an aligned
C-array TU (skipped by `--no-embed`), the driver `update_main.cc`, the
vendored runtime and `source/` files, and a `build.sh` that compiles them
with `-std=c++23 -O2 -Wall -Wextra -pthread` (no `-Werror` in the field).
The script takes the plan from whichever TU the package carries — the C
array or the packer's `.incbin` stub — or, with neither, compiles an
empty-plan TU: the disk mode, in which the driver maps `update_plan.seeu`
beside the executable (or `--plan FILE`) and validates it exactly as an
embedded plan. The packer picks that mode from 1 GiB: on macOS arm64 a
larger embedded image cannot be linked (the default linker segfaults at
1.85 GB) or loaded (a 2.72 GB image overlaps dyld's shared region). The
GEMM tile geometry travels in the plan header (v11); `SEEML_TILE_FLAGS`
(`-DSEEML_GEMM_TILE_K/N`) only moves the compiled-in defaults a plan with
zero fields falls back to. The Metal backend *is* vendored: compiled and
linked on Darwin, the stub elsewhere.

---

## 4. Compiler architecture (`compiler/`)

Layout is subsystems-by-role: `frontend/` → `analysis/` → `backend/` →
`driver/`, plus `diagnostics/`; `compiler/README.md` has the tree.

- **Frontend.** `ingressor/` reads the SMF model container with a
  never-trust-a-file discipline (bounds and arithmetic-overflow checks before
  any allocation); `egressor/` is its inverse, the SMF writer the test
  suites use; `tokenization/` is the training-data ingress (raw text →
  canonical SDS); `accountant/`'s `resource_analyzer` gates infeasible
  memory footprints against host RAM. `representation/` is **SIR**, the
  in-memory IR: typed values, operations with string mnemonics (e.g.
  `sc_high.conv2d`), attribute maps, and blocks; operator builders live in
  `operator/`. `topology/` performs the semantic checks (`sema`);
  `computation/` turns the checked op list into the verified SIR graph
  (`parser`, `value_resolver`).
- **Analysis.** A `pass_manager` re-verifies invariants between passes; the
  directories are named for the field of mathematics that studies what they
  do. `algebra/`: `epilogue_fuser` / `addend_fuser` / `chain_fuser`,
  `lora_grafter` (adapter insertion), `merge_builder` (the
  delta-materialization program), `rope_table`, `segment_mask` (attention
  kept inside each packed document). `calculus/`: `autodiff` (reverse-mode
  differentiation over SIR) and the `rematerializer`. `statistics/`:
  `quantization` (int8 frozen base), `attention_tiling` and `precision`
  (which train instructions are relaxed). `topology/`: `dce`.
  `optimization/`: `optimizer` synthesis (SGD/AdamW as instructions) and
  the `schedule` rules.
- **Backend.** `architecture/host_arch` detects cache sizes, core counts
  and the CPU model (§2), forms the host key, and derives the analytic GEMM
  tiling (a measured arm, not a decision) and its GPU half
  (`GpuTilingFromHost`);
  `architecture/kernel_policy_table` reads the host-keyed table the offline
  tuner (`tool/autotune.py`) wrote and resolves the CPU GEMM tiles the
  driver writes into the plan header: `--gemm-tiles`, then the table, then
  the runtime defaults. `allocation/arena_binder` binds every tensor to a
  compile-time arena layout; `assembly/plan_assembly` seeds the persistent
  image, builds the emit table, lays the sections out, assembles the blob
  and seals it; `selection/instruction_lowering`
  lowers SIR to the fixed 61-opcode instruction ISA;
  `packaging/native_emitter` emits the self-contained package.
- **Driver.** `update_compiler.cc` orchestrates the phases under explicit
  checked contracts (`contract.cc`).
- **Diagnostics.** Six header-only process modules (`tokenizing`, `parsing`,
  `passing`, `updating`, `architecting`, `generating`); every failure is one
  line, `"<unit>: <message>"`, returned as `std::unexpected` — plus the one
  stateful `logger` (atomic level, ANSI color, mutex only around the write).

## 5. Runtime architecture (`runtime/`)

A zero-dependency virtual machine executing the compiled plan, one
directory per role, in lifecycle order (`docs/next-project/seeai.md` §6;
`docs/runtime.md` walks through them):

- **host/** — the package entry point: `update_main.cc`, the generated
  runner (flags, exit codes, cancellation, the raw-text feeder), and
  `no_embedded_plan.cc`, the empty-plan TU of the disk mode.
- **loader/** — `plan_loader` (`DecodePlan`, seal hash first;
  `AllocateArena`, the one 16 KiB-aligned allocation, bounded by the
  host's memory) and `contract` (the plan, executor and feeder contracts,
  the relaxed-plan permit).
- **verifier/** — load-time proof: every instruction operand is
  bounds-checked against arena/rodata geometry, and every immediate float
  (clip thresholds, the distillation temperature, int8 dequant scales, the
  accumulating GEMM's alpha) is proven finite and in range, *before*
  execution; `Execute()` then runs unchecked by contract.
- **pipeline/** — `dataset` (SDS validation, seeded per-epoch permutation)
  and `batch_pipeline` (a producer thread stages batch *s+1* during step
  *s*; provably the serial batch sequence; no thread at width 1).
- **dispatcher/** — `update_engine`, the spine: it calls the loader, binds
  the backend, executes the four straight-line programs (train, eval,
  merge, and the optimizer step program of a plan with gradient
  accumulation) and orchestrates gate → merge → commit.
- **executor/** — the kernel library (`gemm`, `elementwise`, `activation`,
  `normalization`, `loss`, `optimizer`, `attention`) behind the
  `ExecutorBackend` seam (`cpu_backend`, `metal_backend`), parallelized
  over `ParallelFor` with shape-derived chunking (`kernel_policy.h`:
  `kGrainCheap=32768`, `kGrainMath=4096`, `RowGrain`). The CPU GEMM tiles
  (`GemmTiles`) arrive per plan from the header through
  `ExecutorBackend::Configure`; zero fields select the
  compiled-in defaults (`-DSEEML_GEMM_TILE_K/N`, 64 and 256), which the NN
  core fits to its 8,192-float packed panel (`FitToPanel`: N = 128). The
  transposed product's K tiling (`NtKTiles`) is a compiled-in policy, not a
  plan field. Tiles change throughput only, never bits.
- **gating/** — `gate` (`GateState`): the source model's held-out score,
  the best evaluated state and patience; the engine runs the evaluations,
  the gate decides what each one means.
- **storage/** — `durable_io` (fsync'd sidecar + atomic rename, commit
  lock, durable random-access edit) and `checkpoint` (hash-bound, resumable).
- **profiler/** — `runtime_screen`, `step_timings` (the clock of
  `SEEML_STEP_TIMING` builds), `kernel_profile` (the Metal profile tables),
  `energy_meter` (IOReport, Apple only).
- **diagnostics/** — a runtime-local mirror of the compiler's process-module
  idiom, so vendored packages never include compiler headers.

### The concurrency substrate (`source/parallel/`)

`ParallelFor(n, grain, body)` is shared by both halves and defines the
determinism contract: chunk boundaries are a pure function of `(n, grain)` —
never thread count — capped at `kMaxParallelChunks = 256` so reductions use
fixed stack arrays; partials are folded in chunk order. Thread count comes
from `SetParallelThreadCount` (the runner's `--threads N`, at most 4096) >
`SEEML_THREADS` (parsed with `strtoll` to reject negatives that `strtoul`
would wrap) > `hardware_concurrency()`. The pool is a persistent,
intentionally leaked singleton; the calling thread participates; chunks are
claimed by atomic counter; nested calls run inline via `thread_local`
flags; a failed worker spawn
degrades width rather than aborting. `SEEML_THREADS=1` never creates a
thread.

The C++ reads two more environment variables, `SEEML_BACKEND` (§7) and
`SEEML_METAL_WORKING_SET` (a test override of the GPU working set), and
the Metal diagnostic switches `SEEML_METAL_PROFILE`, `SEEML_METAL_SPANS`,
`SEEML_METAL_UNFUSED_LOWRANK` and `SEEML_METAL_UNSTAGED_ROWS`
(`docs/runtime.md`). The build switches of §3 are not read at run time.

### Shared vocabulary (`source/`)

`source/` exists so the halves agree on bytes without depending on each
other: `identity/` (release version; the FNV-1a hash family of §6, the plan
seal included), `language/` (SMF container structs), `plan/` (the SEEU
ABI: `#pragma pack(1)` structs with size static-asserts), `parallel/`
(above), `platform/` (the OS seam: `durable.h`, `file_map.h`, `memory.h`),
and `contract/`, `recipe/`, `statistics/`, `tokenizer/`.

---

## 6. Binary formats and integrity

Four little-endian formats, each with a four-byte ASCII magic and an explicit
version-negotiation policy (additive changes bump the version; semantic breaks
raise the oldest-readable floor; newer-than-reader is always rejected). Byte
layouts: `docs/formats.md`.

| Format | Magic | Current version | Implemented in |
|---|---|---|---|
| SMF (model container) | `"SMF1"` | v7 (readers accept v1–v7; v7 carries the tokenizer section; the Python exporter writes the lowest version the model needs, the C++ test writer v6, or v7 with a tokenizer) | `source/language/model_format.*`, `compiler/frontend/ingressor/model_reader.cc`, `compiler/frontend/egressor/model_writer.cc`, Python writer in `tool/export_model.py` |
| SDS (dataset) | `"SDS1"` | v1 (feature rows) / v2 (token records) / v3 (tokenizer hash, loss mask) / v4 (a sparse teacher per position) | `runtime/pipeline/dataset.{h,cc}`, Python writer |
| SEEU (update plan) | `"SEEU"` | v28, oldest-readable v4 | written by `compiler/backend/*` + driver; read by `runtime/loader`, validated by `runtime/verifier`; disassembled by `seeml-seeu-dump` |
| SEKP (checkpoint) | `"SEKP"` | v6, oldest-readable v6 | `runtime/storage/checkpoint_format.h`, `runtime/storage/checkpoint.cc` |

The Python plane restates these layouts exactly once, in
`tool/seeml/formats.py`, held to the headers by machine: `seeml-abi`
prints every magic, version, enum and packed-struct offset from the C++
side into `tool/seeml/abi.json`, CI regenerates it and fails on a diff, and
`test/tool/formats_test.py` compares the Python declarations — and this
table's versions — against it. Golden SMF/SDS files
(`test/fixtures/golden/`) are read value-for-value by a C++ suite and
byte-compared against a fresh export by the Python one; plans, whose
persist-init bytes depend on the host's libm, are compiled on the spot and
decoded twice (`seeml-seeu-dump --json` and `frontier_exec.Plan`).

Integrity is 64-bit FNV-1a (`source/identity/hash.h`): plain incremental;
`StripedFnv1a64` (8 interleaved lanes to break the serial multiply chain);
and `ContentHash64` (1 MiB chunks over `ParallelFor`, folded in chunk
order — bitwise-identical at any thread count). The plan seal is
`PlanSelfHash`, `ContentHash64`'s chunked fold with the seal field zeroed;
`HashFileContent` (`runtime/storage/durable_io.h`) streams a file with
one-chunk peak memory. Explicitly non-cryptographic: corruption/mismatch
detection only; authentication belongs to the update transport.

---

## 7. GPU status (Apple Metal)

The Metal integration is an opt-in **executor backend** behind the
`ExecutorBackend` seam (`runtime/executor/backend.h`): `model_update
--backend cpu|metal|auto` (or `$SEEML_BACKEND`; default `cpu`). The engine
decodes, validates and sequences the plan; the backend executes it.
`docs/runtime.md` explains the kernels and their limits.

- **Residency.** The 16 KiB-aligned arena is wrapped once as a shared
  `MTLBuffer`: CPU and GPU read and write the same pages. The plan's
  rodata starts on a page boundary and the blob is page-padded
  (`kSeeuRodataAlignment`, a layout property, no version bump), so a
  page-aligned, writable plan (the `.incbin` stub, `__DATA,__data` on
  Apple, or the disk mode's copy-on-write mapping) is wrapped zero-copy too;
  a heap-resident plan is copied once at load, and the device label says
  which.
- **Batching.** Consecutive GPU instructions encode into one command
  buffer. Some run on the backend's CPU sub-backend instead: the MSE and KL
  loss families, any whose dimensions or dispatch grid would overflow 32
  bits, and any that reads a source model the GPU does not hold. Each waits
  only for the pending GPU work it depends on, decided from the validator's
  operand extents (`DescribeInstruction`), so dependency tracking is never
  looser than the bounds proof. A command buffer that ends in
  any state but Completed is an executor diagnostic, never a silent
  fallback.
- **Coverage.** The GEMM family (NN/NT/TN/accumulate, the int8 and bf16
  variants, fused bias+activation epilogues) runs as `simdgroup_matrix`
  64×64 tiles, K split across threadgroups when a shape has too few tiles
  (partials summed in a fixed order), or as a skinny kernel when a
  dimension is 8 or less. The kernels are strided and batched, so
  attention's `Q Kᵀ`, `P V`, `dO Vᵀ`, `Pᵀ dO`, `dS K` and `dSᵀ Q` are
  batched GEMMs over the `[B·S, H·d]` activations, around a causal
  row-softmax pair.
  Elementwise, RoPE, the norms, ReduceRows, ClipNorm (the CPU's chunk
  geometry, partials combined in chunk order), SGD, AdamW, the
  embedding gather and the softmax cross-entropy losses complete the
  library.
- **Determinism is per-backend.** A backend is bitwise-reproducible against
  itself (tested run-to-run); CPU and GPU compare at tolerance (tested on
  every program family the compiler emits), and the backend is recorded in
  the banner, the gate line, `--report`, and `bench.json`. `--backend cpu`
  is the reference. Two differences are pinned by tests: the Metal clip
  kernels sum squares in f32, so a finite gradient norm above about 1.8e19
  is refused on Metal where the CPU, summing in double, clips it; and an
  instruction whose dispatch grid would not fit 32 bits runs on the CPU
  backend.

The copy-in/copy-out harness (`metal_gemm.mm`) tests the GEMM source of
`test/support/metal_gemm_source.cc` on the hardware.

---

## 8. Testing and quality tooling

`test/README.md` owns the test tree. The tooling:

- **SeeTest** (`test/framework/`) — the in-tree, few-hundred-line test
  framework: static-object registration, GoogleTest-shaped output,
  `EXPECT_*` / `ASSERT_*` with `std::expected`-aware `_OK` / `_ERROR`
  variants and `ASSERT_OK_AND_ASSIGN`, a wildcard/substring `--filter`, and
  `SKIP(reason)` for a test the host cannot run: counted as
  `[  SKIPPED ]`, never a failure. Exit codes: 0 no test failed / 1 fail /
  2 usage or empty selection. 34 suite executables (one replays the fuzz
  seeds) hold 685 tests, and the 23 Python test files of `test/tool/` 308
  more on the full pinned stack; the live counts are each suite's `--list`
  and what `unittest discover` reports.
- **Fixtures** (`test/support/`) — seeded in-process builders for models,
  corpora and arena probes; a RAII temp-dir. The checked-in binary inputs
  are the four SMF / SDS goldens of `test/fixtures/golden/` (written by its
  `make_golden.py`) and the fuzz seed corpus `test/fuzz/seeds/` (written by
  `test/fuzz/make_seeds.py`; one valid input per arm and one sealed plan per
  fixture family, the only checked-in plans). Determinism is tested as
  serial-vs-parallel bitwise equality; autodiff against central finite
  differences.
- **Sanitizers** — ASan+UBSan per-PR, TSan nightly (the mechanical proof the
  pool and feeder are race-free), via `SEEML_SANITIZE`.
- **Fuzzing** — one libFuzzer target (`test/fuzz/binary_formats.cc`) whose
  first input byte selects among nine arms: SMF loader; SEEU
  loader+validator (re-sealing the mutated blob so the integrity gate
  doesn't starve the deeper validators) with an accepted plan executed —
  one training step, the eval program, the merge; SDS loader;
  compile-of-loaded-SMF with the plan executed; the plan as sealed; the
  tokenizer section with JSONL / text ingest; the recipe file; the
  exporter's report beside its model; and the compile over a recipe and a
  corpus. Every unit's work is bounded first. Contract: hostile bytes may
  be rejected, never crash. `seeml_fuzz_replay_test` runs the seed corpus
  through the same entry point in every build, failing when an arm is not
  reached.
- **CodeQL** — `security-and-quality` C/C++ queries over a manual-mode traced
  `build/build.sh`, per-PR and weekly.

## 9. Continuous integration (GitHub Actions)

`ci.yml` (PR + main, cancel-in-progress) runs nine jobs: `build-and-test`
{ubuntu/g++-14, ubuntu/clang++-19, macOS/clang++}; `determinism` (full
suites at `SEEML_THREADS` ∈ {1, 3, 8}); `asan-ubsan`; `fuzz-smoke` (90 s, a
gate on what the fuzzer must reach, crash artifacts uploaded);
`e2e-package` (the pinned stack: export → compile → package → device run →
bitwise re-run, then the `pack_update.py` stub and disk-mode routes, which
must commit the same bytes); `python-tools` (`compileall`, the dependency
tiers and the tool suites, on 3.9 and 3.14.7); `seam` (the ABI manifest,
the golden bytes, the two plan decoders); `e2e-package-macos` (a package
with the Metal backend vendored); `exporter-compat` (the NumPy-only exporter
suite on NumPy 1.x / 3.9 and 2.5 / 3.14.7). Linux jobs install clang 19
from apt.llvm.org (§3). `nightly.yml`: `tsan`; `fuzz-extended` (900 s over
an ever-accumulating corpus via `actions/cache`, with no reach gate);
`bench` (the Tier A regression gate); the opt-in `frontier` rows on hosted
Apple silicon. `codeql.yml`: §8. Job by job: `docs/workflows.md`. There is
no release automation; versioning is a manual edit of
`source/identity/version.h`, from which everything else derives.

## 10. Command-line tools

The C++ tools, `pack_update.py` and `autotune.py` exit 0 when the work is
done, 1 when it failed and 2 on a bad command line (`STYLE.md` §4 names
`seeml-bench`'s gap; `autotune.py` exits 1, not 2, for an out-of-range
`--rounds`, `--steps-lo`/`--steps-hi` or `--min-gain`).

- **`seeml-update-compile`** — the compiler driver. Strict argument cursor
  (unknown flag, missing value, trailing garbage, or numeric overflow is a
  hard error, never a default), optional JSON `--report` (`ferror` +
  `fclose` checked, so a truncated report cannot exit 0), and `--build`,
  which runs the package script through `std::system`, the C++'s only
  process spawn.
- **`seeml-seeu-dump`** — plan disassembler: verifies the seal, prints
  header and sections, and with `--instrs` disassembles the four programs
  with symbolic opcode names. Links only `source/` and the parallel
  library, so it builds anywhere. A flag where the plan file belongs is
  exit 2; a plan it cannot read or whose seal fails, exit 1.
- **`seeml-plan-probe`** — runs one plan section (`--section
  train|eval|merge|step`) over a caller's arena image through one backend,
  optionally tracing every write: the C++ half of `frontier_exec.py`'s
  differential oracle.
- **`seeml-tokenize`** — a model's tokenizer section: its summary
  (`--info`), or a text file's token ids.
- **`seeml-abi`** — prints the ABI manifest, `tool/seeml/abi.json` (§6).
- **`seeml-bench`** — the benchmark harness (built under `SEEML_BENCH`):
  times training steps over fixtures and thread widths into `bench.json`
  (`docs/benchmarks.md`).
- **`tool/pack_update.py`** — the package assembler (§3): for a package
  compiled with `--no-embed` it writes the plan as a page-aligned `.incbin`
  stub (`update_plan_embedded.S`), or, from its 1 GiB `EMBED_LIMIT`, leaves
  it beside the binary; `--embed` / `--no-embed` force either way, and
  `--build` drives the package's `build.sh`. Stdlib only; atomic writes.
- **`tool/autotune.py`** — the offline autotuner: sweeps CPU GEMM tile arms
  through `seeml-bench --gemm-tiles` and keeps the winner — or the
  defaults, unless an arm beats them by `--min-gain` — in a JSON table
  keyed on the host key; `show` prints a table.
- **`tool/bench_compare.py`** — the bench gate: fails a `seeml-bench` run
  whose rows/s regressed past `--max-regression` (default 10 %) against a
  stored baseline.
- **`tool/frontier_exec.py`** — an interpreter of the plan
  instruction set in NumPy (or PyTorch / MLX): `info`, `diff` against
  `seeml-plan-probe`, `run`, `price`.
- **`tool/certify_numerics.py`** — `certify` runs a relaxed plan exact and
  relaxed over its own operands and writes a numerics certificate;
  `verify` re-derives the verdict from the certificate's evidence. The
  packer refuses a relaxed plan without one (`docs/formats.md`).
- **`tool/export_model.py`** — PyTorch/NumPy → SMF/SDS exporters
  (`export_smf`, `export_decoder_smf`, `export_token_decoder_smf`,
  `export_sds`, `export_token_sds`) plus `--demo` / `--demo-decoder`
  generators; an unsupported module raises a loud `ValueError`.

## 11. On-device contract (what an emitted package guarantees)

The generated `model_update` binary encodes the update lifecycle: load +
hash-verify + validate → split/shuffle (seeded, thread-count-invariant) →
train (interruptible; hash-bound fsync-durable checkpoints; bitwise-identical
resume) → regression gate → merge + atomic commit. Exit codes are the
orchestration API: `0` committed, `1` failed (model untouched), `2` bad
arguments, `3` rejected by the gate (model untouched), `4` committed but
`--report` / `--loss-log` could not be written, `5` stopped by SIGINT or
SIGTERM at a step boundary (resumable). Determinism across `SEEML_THREADS`
is a tested contract, not an aspiration.

## 12. Platform support matrix

| Component | Platforms |
|---|---|
| Compiler + runtime + tools | macOS (Apple Clang 15+), Linux (GCC 13+ / Clang 19+ with libstdc++) — both CI-tested |
| Metal executor backend (`--backend metal|auto`), Metal GEMM harness, `sysctlbyname` detection | Apple only |
| sysfs core-topology scan, `_SC_LEVEL*` cache queries | Linux only |
| Windows | Unsupported, and the tree does not build there: Win32 branches exist (`source/platform/durable.h`, the CMake MSVC flags), but `source/platform/file_map.h` is POSIX-only and MSVC lacks `std::aligned_alloc`; no CI job tries |
| Emitted packages | Any C++23 toolchain + POSIX I/O; cross-compile with `CXX=` and `SEEML_TILE_FLAGS=` |
