# Workflows — An Introduction from First Principles

*This is SeeML's continuous integration. Let's take it from the top.*

You've just changed some code. It compiles on your machine; the tests pass
on your machine. Someone merges it, and three days later a teammate on
Linux finds the build broken, a kernel producing different bits at eight
threads than at one, and the model loader crashed by a file your tests
never imagined.

Every one of those failures was *detectable at the moment of the merge*.
Nobody detected them, because detection was a human's job, and humans
forget. The idea of this document is one sentence:

> **A workflow is a program whose job is to run your other programs'
> checks, every time, so that no human has to remember to.**

---

## Part 0 — What problem are we actually solving?

SeeML makes three promises:

1. **Correctness** — a compiled update plan does what the math says: the
   gradients match calculus, the bounds checks hold against hostile
   bytes, the committed model is the trained model.
2. **Determinism** — the same plan, data, and seed produce the *same
   bits* at any thread count, on any run. Not "approximately" — bitwise.
3. **Boundedness** — where behavior genuinely varies (writers racing to a
   file, a fuzzer throwing garbage, threads interleaving), the *envelope*
   of outcomes is guaranteed: one complete file wins, the loader rejects
   instead of crashing, races never corrupt.

Promises decay: every diff can silently break one. The suites in `test/`
are their *assertions* — 34 suite executables holding 685 tests at this
writing (the live count is each suite's `--list`) — but a test nobody runs
is documentation, not verification. So we need a machine that runs them on
every change, on computers that are *not* your laptop. That machine is
GitHub Actions, and its programs are called **workflows**.

---

## Part 1 — What is a workflow, mechanically?

A workflow is a YAML file in `.github/workflows/`. When an **event**
happens — a pull request is opened, `main` is pushed, a scheduled time
arrives — GitHub runs it. SeeML has three:

```
.github/workflows/
  ci.yml        every pull request and push to main
  nightly.yml   every night, and on demand
  codeql.yml    every pull request, push to main, and weekly
```

A simplified excerpt from `ci.yml`:

```yaml
on:                             # WHEN does this run?
  pull_request:
  push:
    branches: [main]
jobs:                           # WHAT runs? A set of named jobs...
  build-and-test:
    runs-on: ubuntu-24.04       #   ...each on a fresh virtual machine
    steps:                      #   as a sequence of steps
      - uses: actions/checkout@v4      # a packaged action: clone the repo
      - name: Build
        run: sh build/build.sh         # a shell command
      - name: Run every suite
        run: |
          for t in build/seeml_*_test; do "$t" || exit 1; done
```

Five concepts, each one you know in another form:

- An **event** (`on:`) is a trigger, like an interrupt handler.
- A **job** gets its own **runner** — a disposable virtual machine, born
  clean, destroyed after — and jobs run *in parallel*. That's why `ci.yml`
  has nine jobs instead of one long script: when one fails, its name tells
  you *which promise* broke.
- A **step** is one command or one reusable **action** inside a job.
  Steps run *in sequence*, and the job stops at the first failure.
- A **matrix** is a for-loop over jobs: write the job once, run it per
  operating system × compiler.
- The **exit code** is the entire verdict: zero passes, anything else
  fails the step, the job and the checkmark. Every test binary, `cmp` and
  `grep -q` here is a proposition, and its exit code is the proof or the
  counterexample. (`ci.yml` and `nightly.yml` name `bash` as the steps'
  shell, which GitHub runs as `bash -eo pipefail`, so a failure inside a
  step's pipeline counts too.)

One more idea:

```yaml
concurrency:
  group: ci-${{ github.event_name == 'pull_request' && github.ref || github.sha }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}
```

Push twice to a pull request and the first run is testing dead code; this
cancels it (`${{ ... }}` is the workflow's interpolation). A push to
`main` is the exception: its group is its own commit, so no later push
cancels or displaces it (a group holds one running and one *pending* run,
and a third replaces the pending one), and every commit on `main` keeps a
verdict. Nothing here *requires* that
verdict before a merge; that is branch protection, a repository setting.

---

## Part 2 — Mapping promises to jobs

One row per job; each guards a named promise, except the nightly's two
measurement jobs, which say so:

| workflow | job | what it guards |
|---|---|---|
| ci.yml | `build-and-test` (×3 toolchains) | correctness, everywhere |
| ci.yml | `determinism` (widths 1/3/8) | determinism |
| ci.yml | `asan-ubsan` | correctness (memory / UB) |
| ci.yml | `fuzz-smoke` | boundedness (hostile input) |
| ci.yml | `e2e-package` | correctness + determinism of the *product* |
| ci.yml | `python-tools` (3.9, 3.14.7) | the Python plane: syntax, dependency tiers, tool suites |
| ci.yml | `seam` | the bytes the two planes share |
| ci.yml | `e2e-package-macos` | the package on an Apple host, Metal vendored |
| ci.yml | `exporter-compat` (NumPy 1.x / 2.5) | the exporter's bytes across the NumPy floor |
| nightly.yml | `tsan` | boundedness (races) |
| nightly.yml | `fuzz-extended` | boundedness (hostile input, deeper) |
| nightly.yml | `bench` | throughput: the Tier A regression gate |
| nightly.yml | `frontier` (opt-in) | nothing — a trend row, never a gate |
| codeql.yml | `analyze` | correctness (paths the tests never run) |

---

## Part 3 — `ci.yml`: the per-diff gate

### 3.1 `build-and-test` — does it even work, everywhere?

```yaml
matrix:
  include:
    - { os: ubuntu-24.04, cxx: g++-14 }
    - { os: ubuntu-24.04, cxx: clang++-19 }
    - { os: macos-latest, cxx: clang++ }
```

A promise of "clang or gcc" on two operating systems cannot be kept by
testing one. So the matrix makes three fresh machines, each running the
canonical build (`build/build.sh`, with `SEEML_BENCH=1` and
`SEEML_ACCELERATE=1`) and then every suite; the Linux compilers are pinned
by version. Compilers disagree about exactly what hides bugs — which
warnings fire (the build uses `-Werror`), how undefined behavior is
exploited — and code that merely *happens to work* on clang often fails on
gcc.

The macOS cell also compiles the Objective-C++ Metal code
(`runtime/executor/metal_gemm.mm`, `metal_backend.mm`) and runs the Metal
suites on the runner's GPU. A test the host cannot run calls `SKIP("why")`
and is counted as `[  SKIPPED ]` with its reason — a skipped check that
pretends to be a passed check is how CI lies to you. And something reads
the skips: the next step fails on any macOS skip whose reason is not "no
Metal 4 tensor-op library", the one reason this runner is known to skip
for (its paravirtual GPU lacks the library the relaxed-GEMM kernels need).
A runner that lost its Metal device turns this job red, not green.

More steps run code no other check would:

- **The runner end to end.** `test/system/runner_disk_mode.sh` compiles
  the golden model, runs the device's `main` (`runtime/host/update_main.cc`)
  as the tree builds it, `build/seeml-model-update`, and holds its exit
  codes to the table. It is a `ctest` test too, so the sanitizer job runs
  it as well.
- **Metal under the sanitizers.** No `.mm` compiles on Linux, so the macOS
  cell builds the Metal backend and update-engine suites with ASan and
  UBSan (the sanitizers of 3.3) and runs them on the GPU.
- **The tools' exit codes.** The exit-code test of the six built tools —
  0 done, 1 failed, 2 a bad command line — with no skip allowed.
- **The house style.** The clang cell runs
  `clang-format-19 --dry-run -Werror` over every tracked `.cc`, `.h` and
  `.mm` (`STYLE.md`); it must be release 19, the one the tree was laid out
  with.

### 3.2 `determinism` — same bits at every width

Build once, then run **every suite three times**, at `SEEML_THREADS=1`,
`=3` and `=8`, reporting every failure at every width.

Parallel work in SeeML is chunked by *problem shape*, never by thread
count ([runtime.md](runtime.md)), so results must be bitwise identical at
any width. Many tests assert exactly that, but an assertion can only test
the configuration its program ran in. This job supplies three: serial
(width 1 — no worker thread is ever created), *odd* (3 — chunk counts that
don't divide evenly) and wide (8 — real contention). Why not 2 and 4? Even
widths divide neatly; oddness exercises the remainders. Sample the awkward
points.

### 3.3 `asan-ubsan` — the bugs that don't crash

A read one byte past a buffer usually *works*; casting `NaN` to `int8_t`
is undefined behavior that usually *produces some number*. The tests pass;
the corruption ships. **Sanitizers** plant tripwires: AddressSanitizer
(ASan) faults on the first out-of-bounds touch; UndefinedBehaviorSanitizer
(UBSan) reports each undefined operation as it happens. They cost a few×
in speed, hence a job of their own: CMake with
`-DSEEML_SANITIZE="address;undefined"`, every suite through `ctest`.
`UBSAN_OPTIONS: halt_on_error=1` is load-bearing: by default UBSan *warns
and continues*, and a warning nobody reads is the lying-CI problem again.
A review here once found a real `int8_t(std::clamp(NaN, ...))`, invisible
to every test — exactly what UBSan turns red.

### 3.4 `fuzz-smoke` — the inputs you didn't think of

Every test you write is an input you thought of, but the loaders parse
*files*, which come from outside. A **fuzzer** generates inputs by
mutation, guided by coverage: it keeps the inputs that reached new
branches and mutates those. SeeML's harness (`test/fuzz/binary_formats.cc`)
has nine arms over every reader of outside bytes — model, plan (re-sealed,
and as sealed), dataset, tokenizer section and text, recipe, export report
— and the compiler, with what they accept compiled and executed. The
contract: *arbitrary bytes may be rejected but must never crash, overflow,
or over-read.*

A fuzzer can run green for months without one input getting past a seal,
covering the refusal paths and nothing behind them. Two defences:

- The job starts from the checked-in seeds (`test/fuzz/seeds/`) and ends
  with a **reach gate** over libFuzzer's coverage report: the execution of
  an accepted plan, the validator, the train loop, the instruction
  dispatch, a completed compile and each text-facing parser must show
  non-zero hits.
- `seeml_fuzz_replay_test`, an ordinary suite, runs the seeds through the
  harness in *every* job that runs the suites, and fails, naming the seed,
  when an arm is not reached.

The job fuzzes for **90 seconds**: a smoke test for *shallow*
regressions, not an audit; depth is the nightly's. It is also too short to
find one opcode's missing bounds rule reliably, so the job ends with an
**operand sweep**: the replay suite's plan-aware edit
(`test/fuzz/plan_mutate.h`) at `SEEML_FUZZ_MUTATIONS=2048` over the plan
seeds, in the sanitizer build. A failed or cancelled run uploads its input
under libFuzzer's name for the finding (`crash-`, `timeout-`, `oom-`,
`slow-unit-`, `leak-`) with the log's tail.

### 3.5 `e2e-package` — the product contract, literally

SeeML's product is a package that must build and run **with no access to
this repository** (the vendoring contract, [runtime.md](runtime.md)). This
job performs the user journey for real:

1. **Export.** Install the pinned build-host stack
   (`tool/requirements-pinned.txt`: CPython 3.14.7, torch 2.14, NumPy 2.5)
   and run `tool/export_model.py --demo`. Once the compiler is built, the
   Python suites run (the `transformers` and `tokenizers` parity tests
   among them, with no download); a skip fails unless its reason is one of
   the few the job lists, each for something the job does not have.
2. **Compile and build.** `seeml-update-compile ... --build` emits the
   package and compiles it with *its own generated `build.sh`*.
3. **The seal.** The disassembler must print `(verified)` (`grep -q`).
4. **The device run.** `model_update` loads, validates, trains, gates,
   merges and commits. (A run whose `--report` cannot be written must exit
   4, after committing the same bytes.)
5. **Serial re-run.** Again with `SEEML_THREADS=1`, then `cmp` the two
   committed models: *bitwise identical*, the determinism promise on the
   artifact a user deploys.
6. **The `.incbin` route.** Compile with `--no-embed`;
   `tool/pack_update.py --build` embeds the plan as an `.incbin` stub. The
   `.seeu` is byte-identical to the default emission; no packaged script
   invokes Python, no packaged source embeds it, the binary does not name
   it (nothing Python ships on the device); and the binary commits the
   *same bytes*.
7. **The disk mode.** `pack_update.py --no-embed`: no plan TU at all. The
   binary finds `update_plan.seeu` beside itself (not in the working
   directory) and commits the same bytes; away from it, it fails closed —
   exit 1, the mode named, nothing written; it honours `--plan`; and a
   `--plan` naming a file that is not a plan is refused before anything
   runs. This is the form for plans the macOS arm64 linker and loader
   cannot carry embedded.

One design decision deserves a highlight. The demo's gate might
(deterministically) decline to commit — exit 3, *correct behavior*. So
exit 0 proceeds, exit 3 retries with `--force` (and every later run takes
`--force`: the invariant under test is build/run/commit/determinism, not
the demo's convergence), and anything else fails. Decide up front which
outcomes are failures and which are merely *answers*; conflating them
makes flaky CI, and flaky CI trains people to ignore red.

### 3.6 The Python plane, the seam, and the Mac

**`python-tools`** runs `python -m compileall` over `tool`, `test/tool`
and `test/fixtures`: seconds, for one class of regression, a file that no
longer parses. A check needs to be *proportionate*, not deep. It runs on
the pinned 3.14.7 and the 3.9 floor. Nothing is installed: the compile-
and gate-path tools are *tier 0*, standard library only, and a step fails
if importing them pulls in NumPy, torch or MLX. Then every suite under
`test/tool/` runs (most of what needs more skips here and runs in the e2e
job);
the packer's suite assembles the `.incbin` stub with the runner's `g++`,
so its ELF spelling is checked, not only the Mach-O one.

**`seam`**, with NumPy and no torch: `tool/seeml/abi.json` must equal what
`build/seeml-abi` prints; the C++ readers accept the golden fixtures;
`formats_test.py` runs with nothing skipped, including its check that the
C++ decode of a plan (`seeml-seeu-dump --json`) and the Python decode
agree; and a NumPy-only export compiles to a plan whose hash the compile
report states.

**`e2e-package-macos`** builds a package with the Metal backend vendored:
`--backend auto` runs and names its backend, `--backend cpu` always works,
an invalid value is exit 2, and a `SEEML_NO_METAL=1` build degrades `auto`
to the CPU with a note.

**`exporter-compat`**: the exporter streams and vectorizes for speed, but
its bytes are a contract, so the suite keeps the *original* per-row and
whole-blob algorithms as oracles and asserts equality on NumPy 1.x under
Python 3.9 and on NumPy 2.5 under 3.14.7, with the demos' digests pinned in
`test/tool/demo_digests.json` — "byte for byte" as a test, not a sentence.

---

## Part 4 — `nightly.yml`: what's too slow for every diff

These run on `cron: "17 7 * * *"` (07:17 UTC daily) and on
`workflow_dispatch` ("run now").

**`tsan`** rebuilds under **ThreadSanitizer**, which reports *data
races*: two threads touching one location, at least one writing, with no
synchronization. The tree holds real race scenarios — engines training on
the shared pool, writers racing one durable file, a pipeline torn down
mid-stream — and TSan turns "the assertions held this time" into "no race
on any interleaving TSan observed." At ~10× slowdown, it's a nightly.

**`fuzz-extended`** is 3.4's harness for fifteen minutes, with the
**corpus** (the interesting inputs found so far) carried between nights in
`actions/cache` and the checked-in seeds added each night, so coverage
compounds. A step of its own saves the corpus whether the job passed,
failed or was cancelled; the fuzz step's limit sits below the job's, with
25 seconds a unit, so a slow unit ends the job **failed** with the unit
uploaded, not cancelled with nothing. A crash, a slow unit or an
out-of-memory unit fails it, and so does a night that never reached what
`fuzz-smoke`'s gate names: an accepted plan executed, the validator, a
completed compile, each parser.

**`bench`** is the Tier A throughput gate ([benchmarks.md](benchmarks.md)):
`seeml-bench` against the last green night on the same CPU model,
normalized by a frozen reference kernel. A key's first regression past
10 % warns, its second consecutive one fails; a fixture the baseline
measured and tonight did not fails; only a fully green night becomes the
baseline. A host may also have a committed epoch under
`docs/ledger/bench-epochs/`. Bumping `BENCH_GENERATION` re-seeds every
host — that is how the nightly says a fixture was removed on purpose, with
each host's epoch re-pinned from a night without it; a `reseed_baseline`
dispatch re-seeds only the host it lands on, and every other CPU model
fails on the night it rotates in.

**`frontier`** runs `tool/frontier_run.py` on GitHub's hosted Apple-silicon
runner: SeeML against torch.compile and MLX-LM on SmolLM-135M and the
synthesized `dec_wide`. It is hosted because the repository is public, and
a self-hosted runner would run whatever a fork's pull request brings. It
runs on a dispatch with the `frontier` input, and nightly while the
repository variable `SEEML_FRONTIER_NIGHTLY` is `true` — a trend, never a
gate, since a VM's absolute numbers are not a developer machine's. With the
variable unset nothing in the nightly runs `tool/frontier_run.py`, so its
command line is held only by the per-PR Python suites
(`frontier_run_test.py`): a merge that lands before its pull request's
run finishes can break it unseen until the next pull request.

A nightly failure has no pull request attached: **main itself** regressed.
Treat it with red-PR severity.

---

## Part 5 — `codeql.yml`: checking the paths nothing executes

Everything above is **dynamic** analysis, and sees only the paths that
execute. **CodeQL** is **static**: it traces the same `build/build.sh`,
builds a database of every function, call and dataflow edge, and runs the
`security-and-quality` queries — "does an attacker-influenced length reach
an allocation unchecked?" — across *all* paths, with findings in the
repository's Security tab. It runs per pull request,
per push to main and weekly, because the queries themselves improve.
Sanitizers prove facts about real executions; CodeQL reasons about
hypothetical ones. You want both.

---

## Part 6 — Reading a red build

1. **The job name is the diagnosis.** `determinism` red? A
   scheduling-dependent numeric. `asan-ubsan` red, `build-and-test` green?
   A memory or UB bug that happens not to crash. `e2e-package` alone? The
   package or the CLI seam. Only gcc? Clang-flavored C++.
2. **Reproduce locally with the same knob:** `SEEML_THREADS=3
   ./build/seeml_kernels_test`, or `cmake -DSEEML_SANITIZE="address;undefined"`.
   Only the gating around those commands is CI's own.
3. **Artifacts are your counterexample.** Feed an uploaded fuzz input back
   to the harness and you have a deterministic reproducer.
4. **Never retry your way to green.** The suites are seeded and
   deterministic, so a rerun that changes their verdict is a determinism
   bug; file it. The fuzzer is the exception: libFuzzer runs unseeded, so
   a red fuzz job that a rerun turns green still found a real input.
5. **A job that ran no step has no verdict.** On the hosted macOS
   runners a job sometimes ends `cancelled` after about fifteen minutes
   with no step run, most often while two pull requests' macOS jobs wait
   together. Its log shows no step; re-running it alone is not a retry.
   A job that ran even one step is read before anything is re-run.

---

## Part 7 — Takeaways

- A workflow runs your checks on every change, because humans forget.
- Structure follows promises: a red job names what broke before you read
  a log.
- Exit codes are propositions; never let a check that couldn't run
  impersonate one that passed.
- Sample the awkward points: odd widths, hostile bytes, missing devices,
  both compilers.
- Split by cost: cheap, deterministic gates every diff; slow runs nightly;
  static analysis for what execution can't reach.
- Determinism makes the CI itself trustworthy. An ignored red is worse
  than no check at all.

Where to go next: the invariants are specified in
[compiler.md](compiler.md) and [runtime.md](runtime.md); the test tree is
mapped in [test/README.md](../test/README.md); the formats the fuzzer
attacks are in [formats.md](formats.md).

*This was workflows.*
