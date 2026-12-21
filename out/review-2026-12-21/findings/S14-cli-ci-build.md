# S14-cli-ci-build — findings (tree 46fd26c)

Time-boxed review. 0 HIGH, 2 MEDIUM, 8 LOW. No memory-safety finding in the two file-reading tools.
Scratch: `out/review-2026-12-21/scratch/S14-cli-ci-build/`.

## Findings

### S14-1 — MEDIUM — the Metal-gated Python tool tests run in no CI job
- Where: `.github/workflows/ci.yml:531-563` (e2e allow-list; lines 541-546 allow every Metal skip reason),
  `ci.yml:195-205` (the only test/tool files the macOS test cell runs: `bench_runtime_test.py`,
  `cli_exit_codes_test.py`), `ci.yml:889-942` (e2e-package-macos runs no test/tool suite); `nightly.yml` runs
  test/tool in no job.
- Claim: every Python test that needs a Metal device is skipped on Linux (allow-listed as expected) and is never
  executed on the macOS runner, which has the device (`nightly.yml:77-78` says the Metal backend runs there on
  every pull request).
- Tests that therefore never execute: `test/tool/certify_numerics_test.py:1713-1724` (the metal subtest of the
  measured diff), `frontier_exec_test.py:2081-2090` (fused vs unfused Metal dispatch, the arena's bit-identity),
  `plan_cost_test.py:551-590` (three Metal counter tests), `relaxed_gate_test.py:122-137` (the relaxed gate on
  Metal), `runner_stop_test.py:161-164` (stop + resume commits the same bytes on Metal),
  `torch_step_test.py:414-425` (decoder on Metal against autograd).
- Trigger: a change that breaks the Metal low-rank fusion's bit-identity with the unfused stream, or Metal
  stop/resume: the C++ suites pass and every CI job is green.
- Why tests miss it: the skip is allow-listed where the suite runs, and the suite does not run where the device is.
- Evidence: READ (both workflows in full; the skip sites above).
- Invariant: every allow-listed skip reason names a capability another CI job has AND that job runs the test
  (true for `seeml-bench absent`: `ci.yml:195-205` runs both files that carry it, "nothing skipped").

### S14-2 — MEDIUM — the fuzz builds carry no UBSan, so fuzz-found undefined behaviour is not a finding
- Where: `CMakeLists.txt:39-43` (`SEEML_FUZZ` adds `-fsanitize=fuzzer-no-link,address` only), `ci.yml:365` and
  `nightly.yml:313` (configured with `-DSEEML_FUZZ=ON` alone; `-DSEEML_SANITIZE=undefined` would compose, lines
  28-33).
- Claim: the 90 s smoke and the 15 min nightly report memory errors, timeouts, OOMs and leaks only; signed
  overflow, float-cast-overflow, bad shifts and misaligned loads reached by a mutated plan/SMF/SDS run silently
  unless they also corrupt memory.
- Trigger: a mutated plan whose operand makes a kernel evaluate `static_cast<int8_t>(NaN)` or overflow a signed
  product — the class `ci.yml:266-269` says UBSan exists to turn red; libFuzzer exits 0.
- Why tests miss it: UBSan runs only over the fixed suites (asan-ubsan job, `ctest`): the checked-in seeds and
  the replay suite's fixed mutation count (`fuzz_replay_test.cc:721`, default 128), never what libFuzzer generates.
- Evidence: READ.
- Invariant: the build that executes untrusted, machine-generated inputs is a build that reports UB.

### S14-3 — LOW — the determinism job compares nothing across widths; its "same bits" tests ignore its variable
- Where: `ci.yml:207-264`; `source/parallel/parallel_for.h:25-29` (`SetParallelThreadCount` outranks
  `SEEML_THREADS`).
- Claim: the job reads exit codes of three passes (widths 1/3/8) and diffs no output between them. The tests
  that assert "same bits at any width" set the width themselves (`SetParallelThreadCount` in 7 suite files, e.g.
  `test/source/identity/hash_test.cc:51`, `test/runtime/dispatcher/update_engine_test.cc:1249, 1387, 1931,
  2032`), which overrides the variable: for exactly those tests the three passes are one test run three times.
  Every other test is only self-consistent at its width, so a width-dependent result that no golden value pins
  passes all three. `ci.yml:8-10` ("every same-bits assertion executes against genuinely different pool shapes")
  states more than the job does.
- What does hold: `ci.yml:614-624` compares a width-1 package run with the default-width run by `cmp` (one MLP
  plan, CPU).
- Evidence: READ. Invariant: a cross-width claim is checked by a cross-width comparison (hash each suite's
  artifacts per width and diff, or drop the header's claim).

### S14-4 — LOW — seeml-bench exits 2 for every failure, including failed work and failed writes
- Where: `tool/seeml_bench.cc:482-485` (`Fail` returns 2), used for runtime failures at 808, 819, 826, 958, 964,
  1007, 1018, 1023, 1027, 1134, 1168, 1170 and for an unreadable `--kernel-policy` (618). The attention sweep's
  write failure returns 1 (399-411): the two modes of one tool disagree.
- Contract: `test/tool/cli_exit_codes_test.py:3-7` — 1 = the work failed (an input that cannot be read, a
  refusal, a failed write), 2 = a bad command line; `ci.yml:199-205` gates it for "all six" tools.
- Evidence: REPRODUCED with the tree's build:
  `build/seeml-bench --out <scratch>/no-such-dir/bench.json --fixtures tok_v64_d64_s16 --threads 1 --repeats 1
  --steps-lo 1 --steps-hi 2` → exit 2 ("cannot open … for writing");
  `build/seeml-bench --out <scratch>/b.json --kernel-policy <scratch>/absent.json` → exit 2 ("cannot read
  kernel-policy table"). Both are exit 1 under the contract.
- Why tests miss it: `cli_exit_codes_test.py:262-338` asserts only exit-2 cases and `--version` for the bench.

### S14-5 — LOW — seeml-seeu-dump (text mode) exits 0 for a sealed plan whose sections lie outside the file
- Where: `tool/seeml_seeu_dump.cc:522-535` (emit table: a message, no exit code), `550-566` (an instruction
  section out of bounds is skipped silently under `--instrs`), `570` (`return sealed ? 0 : 1`); the banner
  (`21-25`) promises exit 1 for "a section out of bounds". `--json` does return 1 (177-182, 200-204).
- Trigger: a plan with `train_instr_count` raised past the file and the seal recomputed (PlanSelfHash is
  unkeyed, `source/identity/hash.h:129-160`): `seeml-seeu-dump p.seeu --instrs` prints "(verified)", no train
  section, exit 0. `ci.yml:570-575` reads only "(verified)".
- Why tests miss it: the exit-code suite feeds garbage and absent files, not a re-sealed plan.
- Evidence: READ (not reproduced: needs a re-sealed plan). Invariant: the banner's exit table in both modes.

### S14-6 — LOW — a skipped C++ test is acted on in one CI cell; silent non-SKIP branches are invisible to it
- Where: `test/framework/registry.cc:218` (exit 0 with any number of skips, pinned by
  `test/tool/seetest_skip_test.py:62-66`); the gate is `ci.yml:163-174`, macOS test cell only.
- Linux cells (both compilers, determinism, ASan/UBSan and TSan through ctest) never read skips:
  `test/compiler/backend/native_emitter_test.cc:425` (`SKIP("no shasum or sha256sum on this host")`) is green on
  an image without those tools.
- `test/runtime/dispatcher/update_engine_test.cc:1559-1560` (`continue` when `SelectBackend(kMetal)` fails, for
  any reason) and `:1159` are not SKIPs: on the macOS cell a Metal bind that fails there passes with the CPU half
  alone, and the gate cannot see it.
- Evidence: READ.

### S14-7 — LOW — nightly fuzz corpus: the save key ignores the attempt, and the corpus only grows
- Where: `nightly.yml:306-311, 378-384` (`fuzz-corpus-v2-${{ github.run_id }}`; the bench job adds
  `run_attempt` for this reason, 491-500): a re-run of a night cannot save (an existing key is skipped).
- The corpus is restored, extended by the seeds (329-330) and saved whole; nothing minimises it (`-merge=1`).
  PLAUSIBLE (check: the corpus size and the time of libFuzzer's `INITED` line in a recent fuzz-tail.log):
  libFuzzer runs every restored unit before it consults `-max_total_time`, so once the seed pass nears the
  step's 18 minutes the step times out nightly and `Save corpus` (always()) re-saves the same corpus.

### S14-8 — LOW — ScopedTempDir reuses a crashed run's directory
- Where: `test/support/scoped_temp_dir.cc:10-17` (`seeml_test_<pid>_<n>`; `create_directories` succeeds on an
  existing directory). A suite killed mid-test leaves its directory; a later process with the same pid starts
  its n-th test among the earlier run's files (a stale checkpoint or sidecar). Evidence: READ.

### S14-9 — LOW — the "seeded, identical bytes" fixtures are identical only within one standard library
- Where: `test/support/models.cc:33-39, 43-44` (every builder), `test/support/corpora.cc:18-19, 42-43`:
  `std::normal_distribution`'s algorithm is implementation-defined; libstdc++ (Linux cells) and libc++ (macOS)
  draw different weights and data from one seed. `test/support/builders.h:28-29` and `tool/seeml_bench.cc:216-218`
  ("seeds fixed forever") state more than holds; a bench row on macOS and one on Linux train different models.
- Evidence: PLAUSIBLE (check: print `RandnVector(4, 1)` under both libraries).

### S14-10 — LOW — the nightly Tier A gate measures -O3 -DNDEBUG; every package and the canonical build are -O2 with assertions
- Where: `nightly.yml:452-458` (`-DCMAKE_BUILD_TYPE=Release`), against
  `compiler/backend/packaging/native_emitter.cc:336` (`-std=c++23 -O2 -Wall -Wextra -pthread`) and
  `build/build.sh:7` (`-O2`, no NDEBUG). 33 `assert(` sites in runtime/compiler/source are live in a package and
  compiled out in the gate's build (and in the RelWithDebInfo sanitizer builds, `ci.yml:309-313`,
  `nightly.yml:255-259`).
- Trigger: a hot loop that -O3 still vectorises and -O2 no longer does, or an assertion added to a kernel's
  inner loop: packages slow down, the gate's numbers do not move. `seeml_bench.cc:17-20` ("the harness measures
  the geometry a package would ship with") holds for the tiles, not for the flags.
- Evidence: READ. How to measure: `SEEML_BENCH=1 sh build/build.sh` against the CMake Release harness, same host.

## Performance (algorithmic) / benchmark methodology in code

seeml-bench (tool/seeml_bench.cc):
- What is timed: `engine.Train(data, N)` wall time on `steady_clock` (813-846), after a 4-step warm-up per width
  (806-810). Per repeat ONE lo run then ONE hi run; step = the two-point slope `(wall_hi - wall_lo)/(hi - lo)`,
  lifecycle = the intercept; the statistic is the median over `--repeats` (default 3). The calibration kernel
  brackets the sweep (160-214, 1144-1161).
- 830-845: one hiccup in either single run moves that repeat's slope; with `--repeats` 1 or 2 nothing absorbs
  it. A negative median slope is printed as a negative `step_ms` with `rows_per_s` forced to 0 (866-872) and the
  report is committed, exit 0. Win: refuse (exit 1) a non-positive slope; fit the slope over ≥3 step counts.
- lo always precedes hi inside a repeat, so thermal or frequency drift biases the slope one way; alternate.
- `compile_ms`, `load_ms`, `merge_ms`, `checkpoint_save_ms` are single cold samples (1005-1024, 956-965).
- Attention sweep: `MedianMs` (287-299) has no warm-up and returns the upper-middle for an even count, unlike
  `Median` (149-158); with `--repeats 1` the one cold run after `SetParallelThreadCount` is the number reported.

seeml-plan-probe (tool/seeml_plan_probe.cc):
- `--time N` (545-591): the arena is not restored between executions, so run k prices the state run k-1 left
  (N+1 optimizer steps at one frozen `step` scalar) and `--arena-out` is that state; the banner's "against the
  same staged arena" (38-39) reads as an identical input each time. `BeginRange` (fusion planning) is inside the
  timed region, as in the engine. Statistic: median/min/max of N, `steady_clock`, one warm-up.
- `--profile` flushes per instruction (616-628): attribution only, as the banner says.

No algorithmic cost finding in the build drivers (build.sh compiles serially by design).

## Tests that cannot fail / coverage holes

Wiring (checked by script against `git ls-files`):
- Every `test/**/*_test.cc` (34 suites) is registered in BOTH CMakeLists.txt (300-335) and build/build.sh
  (209-231); the two suite sets are identical. Every test header is included by a suite; `test/fuzz/make_seeds.py`,
  `test/fixtures/golden/make_*.py`, `demo_digests.json`, `plan_cost_ledger.json`, `adversarial.txt` and
  `test/system/runner_disk_mode.sh` are each referenced by a test or a job. No orphan test file.
- Every `test/tool/*_test.py` is reached by discovery (`-p '*_test.py'`) in python-tools and e2e-package. The
  orphans are by SKIP, not by wiring: S14-1 (Metal), and the documented tier-2 tests (`tokenizer_test.py:264`,
  `frontier_run_test.py:719`), which no job runs.
- `tool/create_next_project.sh` is exercised by no test and no job.

CMake vs build.sh:
- Product sources: identical lists (77 `.cc`/`.mm` paths; the only tracked source in neither is
  `docs/ledger/f6-2026-11-03/ioreport_probe.mm`).
- Flags: neither build, nor the emitted package, sets `-ffast-math`, `-ffp-contract` or `-march` — no numeric
  divergence between the two builds comes from flags. They differ in optimisation and NDEBUG only: build.sh
  `-O2`; CMake `-O0` where no build type is given (fuzz jobs, the macOS ASan step `ci.yml:188`), `-O2 -g
  -DNDEBUG` (ASan/UBSan, TSan), `-O3 -DNDEBUG` (bench; S14-10). Not checked against the spec: contraction is left
  to compiler defaults (clang fuses `a*b+c` on arm64, not on baseline x86-64), so any cross-architecture
  bit-identity claim rests on those defaults.
- `SEEML_STEP_TIMING`: build.sh defines it for every TU (`build.sh:21-23`); CMake defines it PRIVATE to
  `seeml_update_rt` (`CMakeLists.txt:280`). `runtime/profiler/step_timings.h:72-125` has macro-dependent inline
  member bodies, so under CMake + SEEML_BENCH the TUs outside the runtime library see other definitions of the
  same inline functions (a formal ODR violation). Benign today: only `update_engine.cc` calls them and the layout
  is unconditional. Latent if a header-inline caller appears.
- The macOS test cell builds with `SEEML_BENCH=1 SEEML_ACCELERATE=1` (`ci.yml:87-95`): the C++ suites never run
  on macOS in the default configuration (no Accelerate), which is what an exact-plan package builds there.

Acknowledged in the workflows, restated because they are holes:
- The relaxed Metal GEMM tests skip on the hosted macOS GPU (no Metal 4 tensor-op library) and the gate allows
  exactly that reason (`ci.yml:157-174`): the relaxed Metal kernels execute in no CI job.
- CodeQL builds on Linux only (`codeql.yml:72-75`): `runtime/executor/metal_backend.mm` and `metal_gemm.mm` are
  never analysed; the banner's "exactly the translation units the product ships" holds for Linux.
- seeml-bench's exit-1 paths are untested (S14-4).

Gates checked and found sound:
- Suite loops (`ci.yml:146-156`, `251-264`): pipefail and `|| fail=1`; an unmatched glob runs the literal
  pattern and fails. A binary with zero registered tests, or a filter matching nothing, exits 2
  (`registry.cc:151-155`), so `--filter=PlanOperandEdits` (`ci.yml:422-423`; the test exists,
  `fuzz_replay_test.cc:853`, and reads `SEEML_FUZZ_MUTATIONS`, 861) cannot pass vacuously.
- Every `! grep` is its step's last command (`ci.yml:198, 205`); the other negative greps are `if grep …; then
  exit 1`. No `continue-on-error`; `|| true` only on log collection (166, 392, 426, 550, 559; nightly 345, 362).
- Fuzz reach gate (`ci.yml:388-408`, `nightly.yml:341-359`): ten functions must print COVERED_FUNC with non-zero
  hits; a crash fails the step by pipefail before the gate; findings upload on failure/cancel (PR) and always
  (nightly); the nightly step's 18 minutes sit inside the job's 30.
- e2e skip allow-list: every pattern is end-anchored, the heredoc has no empty line, and the judged count is
  compared with unittest's own `skipped=` count.
- Framework: an uncaught exception fails the test (`registry.cc:168-175`); an ASSERT in a void helper records
  the failure (the test fails, the helper alone returns); a failure before a SKIP still fails; NaN fails
  EXPECT_NEAR / LE / GE (`matcher.h:104-144`, `assert.h:105-115`).
- seeml-seeu-dump and seeml-plan-probe on malformed files: every section walk sits behind an overflow-checked
  bounds test (`seeml_seeu_dump.cc:380-385`) or the engine's own loader (`seeml_plan_probe.cc:449-491`);
  `kActs[act]` is indexed by a 2-bit field; ledger text is NUL-terminated printable ASCII before it is printed
  (`source/plan/metadata.h:140-152`); source extents are bounded by `kSourceSpaceLimit`, so `off + bytes`
  (`seeml_plan_probe.cc:768`) cannot wrap. `build/seeml-seeu-dump <a directory>` exits 1 on this host.

## Coverage

Product and test-framework files of the slice: 23 FULL, 1 PARTIAL, 0 NOT READ.

| File | Read |
|---|---|
| .github/workflows/ci.yml | FULL |
| .github/workflows/codeql.yml | FULL |
| .github/workflows/nightly.yml | FULL |
| CMakeLists.txt | FULL |
| build/build.sh | FULL |
| test/framework/assert.h | FULL |
| test/framework/matcher.h | FULL |
| test/framework/registry.cc | FULL |
| test/framework/registry.h | FULL |
| test/framework/seetest.h | FULL |
| test/framework/seetest_main.cc | FULL |
| test/support/builders.h | FULL |
| test/support/child_process.h | FULL |
| test/support/corpora.cc | FULL |
| test/support/models.cc | FULL |
| test/support/probes.cc | FULL |
| test/support/scoped_temp_dir.cc | FULL |
| test/support/scoped_temp_dir.h | FULL |
| test/tool/seetest_skip_test.py | FULL |
| tool/create_next_project.sh | PARTIAL (lines 1-45 and its command skeleton by grep; 46-490 not read — a gh/jq issue-board reconciler, outside the compile/run path) |
| tool/probe_trace.h | FULL |
| tool/seeml_bench.cc | FULL |
| tool/seeml_plan_probe.cc | FULL |
| tool/seeml_seeu_dump.cc | FULL |

Read outside the slice, to settle a point: `source/plan/metadata.h` and `runtime/profiler/step_timings.h` in
full; `source/identity/hash.h:40-164`; sampled `test/tool/cli_exit_codes_test.py` (1-60, 255-345),
`test/runtime/executor/metal_backend_test.cc` (30-75), `test/runtime/dispatcher/update_engine_test.cc`
(1535-1575), and the skip sites of test/tool and test/**/*.cc by grep. Not done for lack of time: a re-sealed
plan for S14-5, a libstdc++/libc++ run for S14-9, and `test/support/ctx_kl_vectors.h` /
`metal_gemm_source.{h,cc}` (in test/support but not in this slice's list).
