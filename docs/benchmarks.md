# Benchmarks — The Metrics That Gate Frontier Development

Is SeeML fast? Faster than yesterday? Faster than PyTorch? You cannot answer
any of these by eye. A step that takes 400 ms today and 410 ms tomorrow may
be a regression, or a warmer laptop, or a noisier neighbour on a cloud
runner. A number only answers a question when you know how it was taken.

This document is the metric program: what we measure, which decision each
metric gates, and the discipline that keeps numbers comparable across
commits and frameworks. It ends with the current results.

## Measurement discipline (non-negotiable)

These rules are normative. A number taken any other way is not a benchmark.

- **Fixed seeds, fixed inputs, pinned `SEEML_THREADS`.** Every benchmark
  is a compiled plan plus a seeded corpus. SeeML is deterministic, so the
  median of `--repeats` runs (default 3, which the nightly uses) is tight
  enough that a delta above 3 % is signal, not noise.
- **Medians, not means; report the machine.** Apple M-series and x86 AVX2
  are different regimes. A number without its host string is not a
  benchmark.
- **Per-commit trend, not absolutes.** The gate is regression against an
  earlier commit's number on the same host.
- **Measure what ships, and say what ran.** The CPU GEMM tiles travel in
  the plan (header v11), so the harness compiles every fixture with the
  policy a package would carry — the runtime defaults, or `--gemm-tiles` /
  `--kernel-policy` as `seeml-update-compile` takes them — and records the
  policy, the host key and the host description. `bench_compare.py`
  refuses to compare runs whose policies differ: that delta is a tuning
  result, not a regression.
- **External definitions, not house units.** Every headline number uses
  the definition an outside harness already prints (next section), so it
  can sit beside an MLX-LM or llama.cpp log and answer the question the
  program exists for: how far behind the frontier are we?
- **Same CPU model, or no comparison.** The nightly gate divides each
  runner's speed out of every delta (calibration, below), and that
  transfers within one CPU model only: between an AMD EPYC 7763 and an
  Intel Xeon 8573C the calibration kernel reads 0.99–1.15× while the
  decoder fixtures read 0.62–0.73×, so a normalized delta across models
  measures the microarchitecture, not the commit. `bench_compare.py`
  refuses a baseline from another model; the nightly keeps a rolling
  baseline and a gate state per host and measuring setup, and one
  committed epoch per host. A red is cleared by a green on the same host,
  and the gate names both commits: a clear at the same commit is variance
  on record, a clear at a later one is a fix.
- **Name the step clock.** A step time is only comparable with one taken
  by the same clock:
  - `seeml-bench` and `frontier_exec.py price` time by **steps-regression**:
    run `--steps-lo` steps, then `--steps-hi`, and take the slope as the
    per-step cost and the intercept as the fixed lifecycle cost, so start-up
    never pollutes the step.
  - `frontier_run.py`'s SeeML rows report the **runner's own step clock**:
    the median of `runtime.measured_step_ms` over every lo, hi and quality
    run. The slope is recorded beside it as a cross-check, with a `NOTE`
    when the two differ by more than 10 %: at few repeats the slope carries
    the runs' lifecycle variance (load, evaluation, commit), which is not
    steps. The slope is the step only for a runner that reports no clock.
- **Record the GPU's clock, and compare rows at the same power state.**
  On battery in Low Power Mode a busy Apple GPU is power-capped, and one
  left idle part of the time is not, so a ratio between rows that load the
  GPU differently measures the cap as well as the code. On an M5
  (2026-12-11) the SeeML runner trained SmolLM-135M at about 1.2 GHz while
  compiled PyTorch MPS ran at about 1.41–1.45 GHz, of a 1.62 GHz peak, and
  serialized profiles ran at the peak: the 1.33 clock ratio was the whole
  gap between the pipelined step and the sum of its kernels. Every Metal
  row of `tool/frontier_run.py` therefore carries `gpu_state` (IOReport's
  performance-state residency, the mean clock while active, the power
  source and Low Power Mode; `tool/seeml/gpu_state.py`) and prints a NOTE
  when the GPU ran capped. Headline ratios come from AC power with Low
  Power Mode off.
- **Decide on the right object.** Kernel decisions are taken on the
  train-only Metal profile (`SEEML_METAL_PROFILE=1 --val-frac 0
  --eval-every 0`): with validation on, the evaluations' forward passes
  outnumber the backward ones and every share reads too forward-heavy (the
  profile's header counts the passes it saw). CPU decisions are gated on
  the real-package row (`model_update --backend cpu` on an imported
  model); the `tok_smollm135m_q8` bench fixture is a regression canary that
  moves when the kernels move, not a baseline. The gate's share of an
  update is a reported number: every package's `--report` carries a
  `lifecycle` object (load and validate, dataset, training, the seconds
  inside every evaluation, merge, commit, the whole wall).
- **Cost before clock.** Before two plans are timed against each other,
  `tool/plan_cost.py compare A B` must show that they differ in the rows
  under test and nowhere else. A plan's cost — its instruction count, its
  GEMM and attention FLOPs, the bytes its operands read and write, from
  `seeml-plan-probe --cost` — is a function of the plan alone, the same on
  every run, thread count, power state and host; a clock is none of those.
  The rule was paid for (2026-12-14): the first timing of the
  context-distillation loss against the cross-entropy read 1.070, and the
  cost showed the two plans also differed in thirty attention instructions
  — `--data`, which one compile needed and the other did not have, had
  turned the segment mask on. And the compiler's own performance is held
  that way: `test/tool/plan_cost_ledger.json` pins the cost of ten
  fixture plans, and a change that moves one fails
  `test/tool/plan_cost_test.py` with the numbers, or commits
  `plan_cost.py ledger --update`'s diff to be reviewed as a number. What
  the cost cannot see — which instructions a GPU backend runs on the CPU,
  and how often they make it wait — the backend counts
  (`ExecutorBackend::cpu_resident_executions` / `cpu_resident_drains`,
  printed by `seeml-plan-probe --time`), also without a clock: the
  cross-entropy and context-distillation plans count (0, 0) an execution on
  Metal, a plan whose loss stays on the CPU (2, 2).
- **The ledger beside the document.** A run writes to an `out/` directory,
  which git ignores and which lives on one machine, so the summaries a
  dated result is read from — the harness JSON, the compile reports, the
  profiles, the identity hashes — are committed under
  [`docs/ledger/`](ledger/README.md), whose table maps each dated section
  to its directory. A number that cannot be found in the ledger is a claim,
  not a measurement. (The 2026-12-10 run under "Current results" is not yet
  committed there.)

## External standards the harness reports in

`seeml-bench` emits each Tier A and Tier C cell twice: once under the
internal key the regression gate compares (`rows_per_s`), and once under
the key and definition the external tool uses. Where the definitions
coincide the numbers are identical by construction; the point is that a
reader of an `mlx_lm.lora` log or a `llama-bench` table needs no unit
translation.

| field | external standard | definition here | note |
|---|---|---|---|
| `tokens_per_s` (token and decoder fixtures), `samples_per_s` (feature fixtures) | MLX-LM `lora` **Tokens/sec** | loss-target rows per wall second of training | every row of a SeeML batch is a target, so this is exactly `rows_per_s` |
| `it_per_s` | MLX-LM **It/sec** | optimizer steps per second, `1000 / step_ms` | from the steps-regression slope, so lifecycle cost is excluded as MLX's warm iterations exclude it |
| `step_ms_min` / `step_ms_max` | `llama-bench` **t/s ± σ** | spread of the per-step slope across `--repeats` | medians stay the headline; the spread says whether a delta is signal |
| `train_loss_first` / `train_loss_last`, `trained_tokens` | MLX-LM **Train loss**, **Trained Tokens** | first and last windowed mean training loss over the sweep; rows trained | proof that the timed work was real training, not a stalled loop |
| `peak_rss_bytes`, `rss_over_planned` | MLX-LM **Peak mem**; Tier C "peak RSS vs arena" | OS-observed peak resident set (`getrusage`); its ratio to `arena + plan` | process-cumulative, so it rises across fixtures; the ~20 MB process floor dominates small fixtures, so read it at model scale (where audits found 1.00–1.13×) |
| `mfu` (only with `--peak-gflops F`) | PaLM / Megatron **model-FLOPs utilization** | achieved GEMM FLOP/s ÷ the host peak you pass | the harness never guesses a peak. Published anchors (arXiv 2502.05317): Apple M4 GPU ≈ 2.9 TFLOP/s measured, M-series CPU AMX ≈ 1.49, NEON-only ≈ 0.84 |
| `gemm_gflops` | (internal) | `gemm_flops_per_step / step_ms`, FLOPs summed as 2·M·N·K over the plan's own GEMM instructions | the numerator of `mfu`; needs no external input |
| `attention_flops_per_step` | (internal) | the attention instructions' model FLOPs per step: 4·B·H·S²·d forward, 8·B·H·S²·d backward | kept beside `gemm_flops_per_step`, never folded in, so stored baselines and `mfu` keep their GEMM-only unit |
| `predicted_step_ms` (only with `--peak-gflops F`) | (internal) | (GEMM + attention work per step) ÷ the peak you pass | the step the plan's own work predicts, beside the measured `step_ms` |
| `runtime` (every thread row) | (internal) | the runtime screen `model_update` prints, filled by the same function (`runtime/profiler/runtime_screen.cc`) from that width's last timed run | its `measured_step_ms` is that run's own step clock, not the slope; its `verdict` is `measured`, since the bench gates nothing |
| `energy_j_per_step`, `energy_j_per_token` (macOS) | `powermetrics` **Power** × time | SoC energy counters (IOReport's "Energy Model" group, no root) over the hi run less the lo run, per extra step; per loss-target row from there | whole-SoC, so meaningful only on a quiet machine. On macOS 26 only the GPU counter advances steadily (CPU, DRAM and ANE arrive in bursts), so a Metal row is GPU-scoped and a CPU row says `unavailable`; `energy.scope` names the domains counted, `energy.burst` those seen but not counted. `frontier_run.py` rows carry the same `energy` fields |
| `host` | every standard's "report the machine" rule | `uname` sysname + machine | the JSON is self-describing |

What is deliberately *not* reported: a validation perplexity. The fixtures
train on seeded synthetic corpora, so a validation loss there would be an
internal number dressed as lm-eval output. Quality against a real model is
measured where the corpus is real text — the frontier rows and the twin
runs below.

## Tier A — Training throughput (the headline numbers)

| metric | definition | what it gates |
|---|---|---|
| **tokens/sec** (token plans) | `batch × steps / wall` on the token fixtures and a mid-size decoder | every kernel, GPU and fusion decision rolls up here; the frontier comparison number against MLX and llama.cpp |
| **step latency breakdown** | wall time of one `ExecuteTrainOnce`, split forward / backward / optimizer at the train stream's phase boundaries | where the next kernel dollar goes: if backward ≫ 2× forward, attention backward or GEMM-TN is the target |
| **samples/sec** (feature plans) | the same for MLP-class plans | a regression canary for the classic path while transformer work churns shared kernels |
| **scaling efficiency** | tokens/sec at `SEEML_THREADS=1,2,4,8` vs ideal | the thread pool's chunking and the feeder's overlap; a flat curve says the grain constants (`kGrainCheap`, `kGrainMath`, `RowGrain`) need retuning |

## Tier B — Kernel-level (why Tier A moved)

| metric | definition | what it gates |
|---|---|---|
| **GEMM GFLOP/s vs peak** | the blocked cores at the shapes the decoders emit (projections, SwiGLU, LM head) | whether hand-written SIMD is worth it: below 30 % of peak it is, above 60 % it is not |
| **attention μs and bytes** | forward and backward attention per (B, H, S, d) over S ∈ {64, 256, 1024, 2048} — `seeml-bench --attention-sweep` | the tiled attention family; measured, it is a memory decision, not a speed one |
| **EmbedFwd GB/s** | gather bandwidth vs `memcpy` bandwidth | it should be memory-bound; if not, the row grain is wrong |
| **softmax-xent μs at vocab ∈ {1k, 32k, 128k}** | forward + backward per row | chunked cross-entropy: this curve is its justification |
| **q8 dequant overhead** | q8 GEMM time ÷ f32 GEMM time | 4-bit design: if int8 dequantization already costs > 15 %, block-wise 4-bit needs a fused design, not a naive port |
| **Metal vs CPU GEMM** | both backends at real shapes | the dispatch-overhead crossover: at which M×N×K does the GPU win? |
| **backend split** | `seeml-bench --backend metal` vs `cpu` on the same fixtures; `bench.json` carries `"backend"` and the gate keys rows by it | where the GPU pays: tiny fixtures run at Metal's dispatch floor, model-scale ones do not |

## Tier C — Memory (the gate that refuses compiles)

| metric | definition | what it gates |
|---|---|---|
| **arena bytes / model bytes** | header `arena_size` vs source `.smf` size across model scales | the honest cost of training; gradient accumulation and rematerialization succeed when this ratio falls |
| **arena breakdown** | persistent / IO / transient split (the compile report knows it) | which memory project fires first: transients ⇒ rematerialization; persistent ⇒ 8-bit optimizer states |
| **probs-cache share** | attention probability-cache bytes ÷ arena bytes as S grows | the same attention decision, from the memory side |
| **estimator honesty ratio** | step-0 estimate ÷ exact final gate value | must stay ≤ 1 and near it: the step-0 bound is a lower bound, measured, not asserted |
| **peak RSS vs arena** | OS-observed peak ÷ (arena + plan) | the "one allocation" doctrine, verified: a drifting ratio means hidden allocation crept in |

## Tier D — Lifecycle latencies (the product feel)

| metric | definition | what it gates |
|---|---|---|
| **compile wall time** | `seeml-update-compile` end to end, per model scale | the developer loop; autodiff and fusion passes are quadratic risks as models deepen |
| **load + validate ms** | `LoadFromMemory` (hash, contracts, validator over every instruction) | on-device start-up; the validator is linear in instructions and must stay trivial next to training |
| **plan size / delta size** | `.seeu` bytes; the adapter-only package's bytes | the delta-only package: this number collapsing from model scale to adapter scale |
| **gate (eval) time share** | the evaluations' wall ÷ the whole update's wall, from the runner's `lifecycle` object | if the gate costs more than 20 % of the update, eval batching or fused evaluation is justified |
| **merge + commit ms/MB** | `RunMerge` + `CommitToModel` per model MB | the streamed copy-on-write commit stays linear in chunks under load, and the delta-finiteness scan on that path stays invisible |
| **checkpoint save/load ms** | per persistent-segment MB | resume UX; 8-bit optimizer states change it |

## Tier E — Development-velocity metrics (speeding up the project itself)

| metric | definition | what it gates |
|---|---|---|
| **CI wall time per job** | each `ci.yml` job's duration trend | the per-diff feedback loop; when build-and-test crosses ~10 min, precompiled headers or unity builds pay |
| **full local build time** | `build/build.sh` from clean | the same loop locally |
| **suite runtime top-10** | the slowest tests' trend | one 60 s test taxes every diff forever |
| **fuzz corpus coverage** | edges covered nightly (libFuzzer `-print_final_stats`) | whether the fuzzer still finds new ground or needs structure-aware mutators |

## The harness

Four tools take the measurements: `seeml-bench` and `frontier_run.py`
here, then `frontier_exec.py` and `autotune.py`. Their full command lines
are in [tool/README.md](../tool/README.md).

**`seeml-bench`** (`tool/seeml_bench.cc`) compiles the standard fixture
set in-process from the seeded builders the test suites share — the MLP
stacks `mlp_64x512x3` and `mlp_128x1024x2`, the decoders
`dec_v256_d128_s32`, `dec_v256_d128_s128` and `dec_v512_d192_s32`, and the
token-native `tok_v64_d64_s16` — plus `tok_smollm135m_q8`, a
SmolLM-135M-shaped token decoder (30 blocks of D = 576, 9 heads, FFN 1536,
a 49,152 vocabulary, q8 base, 512 tokens a step) that runs only when
`--fixtures` names it, because a CPU sweep of it takes the better part of
an hour. It trains each plan at every requested
thread width and writes one JSON report:

```bash
cmake -B build -DSEEML_BENCH=ON && cmake --build build --target seeml-bench
# or: SEEML_BENCH=1 sh build/build.sh
./build/seeml-bench --out bench.json --threads 1,2,4,8
# the geometry a package ships with: --gemm-tiles K,N or
# --kernel-policy table.json [--target-host KEY], as the compiler takes them
```

Per fixture and width it records the steps-regression step and lifecycle
intercept (`--steps-lo` 20, `--steps-hi` 80), Tier A `rows_per_s`, GEMM
GFLOP/s from the plan's own instruction stream, the forward / backward /
optimizer split, the Tier D lifecycle numbers (compile, load and validate,
merge, checkpoint save) and the external-standard fields above. Medians of
`--repeats` (default 3); `--threads` defaults to `1,8`; `--backend
cpu|metal|auto` picks the executor. `--attention-sweep` times the two
attention families' kernels alone and accepts only `--out`, `--threads`
and `--repeats`. The CLI is strict: an unknown flag, a value that cannot
parse, or a `--threads` width outside [1, 4096] is exit 2, never a
default. The report schema is 4; every earlier key is unchanged, so stored
baselines stay comparable.

The step split comes from the engine itself. Built with
`-DSEEML_STEP_TIMING` (which `SEEML_BENCH` sets), the engine finds the
train stream's phase boundaries once at load — after the last loss-forward
instruction, and at the first clip or optimizer instruction — and splits
each step's wall clock across them into `UpdateEngine::step_timings()`.
Default builds, and every emitted package, compile the untouched dispatch
loop.

**`frontier_run.py`** is the frontier harness: real `torch.compile` and
MLX-LM LoRA runs on the same host, model, corpus, split, adapted set and
tokens per step as SeeML's emitted package, with the parity rules
(records, adapted set, optimizer, precision, step-0 loss, timing) checked
on every report. Its SeeML rows use the runner's step clock, as above.

## Pricing the frontier on a plan (`tool/frontier_exec.py`)

`frontier_run.py` needs a model every framework can load. `frontier_exec.py
price` prices **any compiled plan** on the frontier frameworks instead, by
interpreting the plan's own instruction stream through them:

```sh
python3 tool/frontier_exec.py price out/pkg/update_plan.seeu \
    --backends torch,torch-mps --probe build/seeml-plan-probe \
    --cpp-backends cpu,metal --peak-gflops 1490 --report frontier.json
```

Each backend's cell carries `seeml-bench`'s fields under the same
definitions, plus `peak_rss_bytes` and the device string; the C++ numbers
come from `seeml-plan-probe --time` (the instruction stream alone — no
feeder, no evaluation — which is all the Python side times too). Read it
with two rules. **It is a floor on the frontier, not the frontier:** the
interpreter dispatches one opcode at a time, with no `torch.compile`, no
`mx.compile` and no fusion, so a hand-written program on the same
framework is faster. **MLX's default is not f32:** on recent Apple GPUs
MLX's matmul runs a reduced-precision mode (~1e-3 relative error against
f64; the tool measures and prints it). `mlx` prices true f32
(`MLX_ENABLE_TF32=0`) and `mlx-tf32` the shipped default, one per process
because MLX latches the switch. An MLX throughput quoted without naming
the mode is quoting the reduced-precision one. The same tool is the
runtime's differential oracle, `frontier_exec.py diff`.

## Tuning the kernel policy (`tool/autotune.py`)

The one knob the CPU kernels expose — the blocked GEMM's K and N tiles — is
measured offline, per host, by the Python plane, never inside the compiler
(the design is in [compiler.md](compiler.md)). One command tunes a host:

```bash
python3 tool/autotune.py tune --bench build/seeml-bench --out kernel_policy.json \
    --fixtures mlp_128x1024x2,dec_v256_d128_s128,dec_v512_d192_s32 --threads 10
python3 tool/autotune.py show kernel_policy.json
seeml-update-compile ... --kernel-policy kernel_policy.json   # consumes it
```

Every arm is one `seeml-bench --gemm-tiles K,N` run under this document's
discipline. Arms are visited round-robin for `--rounds` (3) rounds and each
arm's result per key is the median over rounds — medians of medians. The
score is the geometric mean, over (fixture, threads) keys, of rows/s
relative to the kernel-default arm, which is always swept, as is the
compiler's analytic tiling (`analytic_gemm_tiles` in the report). The
winner is recorded only if it beats the defaults by `--min-gain` (3 %);
otherwise the table records that the defaults are best. Either way every
arm's numbers are kept beside the decision (`tuned.arms`), so the table is
an audit trail, not just an answer. The table is keyed on the host key the
bench printed; the compiler recomputes the same key and writes the tiles
into the plan header. On the development host (Apple M5) no arm beat the
defaults (64 × 256) by the margin and the analytic tiling ran 9.7 %
slower, so what that host gets is the measurement that says so.

## The nightly gate

How do you catch a 12 % slowdown that nobody noticed in review? You run
the harness every night and compare. The nightly `bench` job runs
`seeml-bench`, restores the last green night of the same host and
measuring setup from the actions cache (key
`bench-rolling-<BENCH_GENERATION>--` + `bench_compare.py --cache-key`) and
gates through `tool/bench_compare.py`:

- **Two consecutive reds fail.** A key's first Tier A `rows_per_s`
  regression beyond `--max-regression` (0.10) is a warning (a `::warning::`
  annotation and the uploaded `bench-gate.log`); the job fails when the
  same key regresses against the same reference on the next run too
  (`--state` carries that memory between runs).
- **Only green rolls the baseline.** `--promote` rolls it on a fully green
  gate only, so a warned run is never the next reference, and not while a
  red key goes unmeasured. The cache is saved after every gate, failed ones
  included.
- **New and missing fixtures.** A host's first night seeds the baseline. A
  fixture only the night's report holds is skipped, so adding one cannot
  fail the night it lands. A fixture the reference holds and the night's
  report does not **fails at once** and is never promoted over; removing
  one on purpose is `--allow-removed` by hand and, in the nightly, a
  `BENCH_GENERATION` bump plus a re-pinned epoch.
- **Zero overlapping keys is an error**: a renamed metric must re-seed
  deliberately, not pass silently.
- **Not a rate, not a gate.** A cell whose `rows_per_s` is missing, zero,
  NaN or infinite is refused by name, on either side of a comparison: a NaN
  fails every comparison and a zero has no delta, so either would read as
  green. `--max-regression` and `--max-epoch-regression` must be fractions
  in [0, 1); anything else would switch the gate off.
- **A pinned epoch.** `--epoch-baseline` (the host's report committed at
  `docs/ledger/bench-epochs/<host slug>.json`, never rolled forward and
  never evicted) is diffed at `--max-epoch-regression` (0.15), so a drift
  of under 10 % a night cannot compound unnoticed. The nightly never writes
  an epoch (`--seed-epoch` is for hand runs); pinning one is a commit. An
  epoch measured under another kernel policy or calibration kernel than
  the night's report is set aside with a notice until it is re-pinned; an
  epoch from another host still fails closed.
- **Re-seeding.** A `reseed_baseline` dispatch re-seeds the host it lands
  on; bumping `BENCH_GENERATION` in the job re-seeds every host.

**Calibration.** Cloud runners of one class differ by 15–35 % on identical
work, and a rolling baseline that only a green night replaces turns that
into a high-water trap: one fast runner sets it and every ordinary runner
fails. So `seeml-bench` also times a frozen, single-threaded reference
kernel — a naive f32 i-k-j product over 64 KiB matrices that shares no code
with `runtime/executor`, so a SeeML kernel regression cannot slow its own
yardstick — before and after the fixtures, and records
`calibration.calib_rows_per_s` (the median of both brackets), the two
sides and their `spread`. `bench_compare.py` divides the current run's
rows/s by the ratio of the two calibration rates before applying the
thresholds. A schema-4 report without the block, two different
calibration kernels, or a ratio outside [⅓, 3] are errors; a reference
older than schema 4 compares un-normalized, with a note. The kernel's name
(`sgemm_ikj_128_f32_v1`) is its identity: changing the loop bumps it.

The epochs are the files in `docs/ledger/bench-epochs/`, each a calibrated
green night. `test/tool/bench_compare_test.py` replays the high-water
incidents (all green), an injected regression (warned, then failed), and
the un-calibrated replay reproducing the red nights.

## Current results (2026-12-10)

So how does SeeML compare? Here is the latest statistical run. Read the
setting before the numbers.

- **What ran:** commit `4eb1138` on an Apple M5, **on battery in Low Power
  Mode**, where a busy GPU is power-capped: the SeeML and MLX rows ran near
  1.2 GHz and the PyTorch MPS rows near 1.45 GHz (measured 2026-12-11; see
  Measurement discipline), so the GPU ratios below likely understate SeeML
  against PyTorch. An AC rerun is owed. One LoRA step, rank 8, 4 × 128 tokens. Comparators PyTorch
  2.14.0 and MLX 0.32.2.
- **Corpus:** `cat docs/*.md` **at commit `4eb1138`** — these documents as
  they stood before they were rewritten. Rewriting them changes the corpus,
  so a rerun names its commit.
- **What a cell is:** SeeML throughput ÷ the comparator's, in the same
  session, with its 95 % confidence interval. Above 1, SeeML is faster.

| | SmolLM-135M | Qwen2.5-0.5B |
|---|---|---|
| Metal exact ÷ PyTorch MPS compiled | 1.197 [1.179, 1.215] | 0.998 [0.985, 1.011] (equivalent within 5 %) |
| same, PyTorch at equal adapter work | 1.249 [1.233, 1.265] | 1.065 [1.028, 1.103] |
| Metal exact ÷ MLX f32 | 1.037 [1.030, 1.044] | 1.102 [1.074, 1.131] |
| Metal half precision ÷ PyTorch MPS bf16 | 2.051 [2.018, 2.085] | 1.102 [1.083, 1.121] |
| Metal half precision ÷ MLX bf16 | 0.801 [0.754, 0.850] | 0.768 [0.742, 0.796] |
| CPU exact ÷ PyTorch CPU compiled | 0.381 [0.367, 0.395] | 0.266 [0.262, 0.270] |
| CPU via Accelerate ÷ PyTorch CPU compiled | 0.964 [0.949, 0.979] | 0.995 [0.973, 1.017] (equivalent within 5 %) |

Caveats that travel with every row:

- **Same-session ratios only.** The intervals describe this machine, in
  this power state, in one session. They are not absolute speeds and do
  not transfer to other days or to AC power.
- **The half-precision and Accelerate rows time uncertified plans**,
  through the probe (`seeml-plan-probe --relaxed-for-measurement`). A
  device runs a relaxed plan only with a numerics certificate, and
  SmolLM-135M's relaxed plan was **refused** a default (20-step)
  certificate on this corpus on 2026-12-09 (relaxed-GEMM error 8.15e-3
  against the 2⁻⁷ ceiling); it was granted at 2 steps. A 2026-12-11
  rerun reproduced 8.147e-3 exactly: one instance in 8,380, at step 6,
  with no growth over the run (`docs/roadmap.md`).
- **Equal adapter work.** PyTorch trains the checkpoints' grouped-query
  attention natively, while SeeML repeats the key and value heads to full
  multi-head, so by default PyTorch does slightly less work. The second
  row gives PyTorch the same expanded heads.
- **No iPhone or iPad measurement exists.**

**How the intervals were made.** Each model ran six interleaved blocks in
randomized row order, and each ratio is the mean of its per-block
log-ratios with a Student-t 95 % interval; the tests' p-values are
Holm-corrected across the comparisons. For every ratio that differs from
1, a bootstrap interval and an exact sign-flip test agree on its side.

**What the numbers mean.** On the GPU, SeeML's exact (f32) path is about
20 % faster than compiled PyTorch on SmolLM-135M (25 % at equal work), level
with it on Qwen2.5-0.5B, and 4 % and 10 % faster than MLX in f32. In half
precision SeeML is twice PyTorch's bf16 on SmolLM and 10 % ahead on Qwen,
but about 0.8 of MLX's bf16 on both models: MLX is the one comparator SeeML
trails on the GPU. On
the CPU, the exact portable kernels reach only 0.27–0.38 of compiled
PyTorch — the largest gap — while the Accelerate path is within a few
percent of it. On the exact GPU path, speed is not bought with different arithmetic:
for SmolLM-135M a PyTorch twin run matches SeeML's per-step training loss
within 2.5e-5 over 300 steps (Qwen was not measured; the relaxed rows use
other arithmetic). Qwen's relaxed plans hold no certificate on that
corpus either: they were not certified in that run.

## Context distillation, measured (2026-12-14)

- **Conditions:** the same Apple M5, **on battery, Low Power Mode on**, and
  in interactive use; SmolLM-135M only, one LoRA step, rank 8, 4 × 128
  tokens over 49,152 classes; the runner's step clock. The protocol was
  written before the first timing and amended three times
  (`docs/ledger/ctx-distill-2026-12-14/protocol.md`). The second amendment,
  the GPU-state rule below, was written after blocks A and B and applied to
  them as well: without it the CPU sub-backend's 1.074 reads 1.078 (5 quads),
  the mixed objective's 1.047 stands on three quads, the mask's 1.001 reads
  0.984 on two (still not established), and the other established medians do
  not move.
- **Corpus and teacher:** the 2026-12-10 corpus's 1,062 records; the
  teacher is SmolLM-135M reading each record behind the first 6,000
  characters of `SPECIFICATION.md` (1,896 tokens), k = 32, T = 1. It left a
  mean rest mass of 0.27.
- **What a cell is:** step time ÷ step time, ABBA quads. A run is discarded
  when a foreign process is above 50 % CPU or the GPU's mean active state
  is 0.45 below its arm's median; a quad with a discarded run is dropped;
  the cell is the median of the kept quads, with their range. Fewer than
  three kept quads is *not established*. `blocks/analyze.py` applies the
  rules; nothing was reduced by hand.
- **Cost before clock:** every pair was first compared by
  `tool/plan_cost.py` (`cost/`): the ctx-kl and cross-entropy plans are the
  same 2,799 instructions, 310.9 G GEMM FLOPs and 9.9 GB of traffic a step,
  the ctx-kl plan reading 266,240 bytes more — the teacher block.

| step time, B ÷ A | Metal | CPU |
|---|---|---|
| this branch's runtime ÷ main's, one cross-entropy plan | 1.0006 (4 quads, 0.996–1.002) | 0.999 (4 quads, 0.924–1.028) |
| ctx-kl ÷ cross-entropy, the loss on the CPU sub-backend | 1.074 (4 quads, 1.062–1.082) | — |
| ctx-kl ÷ cross-entropy, the loss on the GPU | 1.009 (3 quads) and 1.012 (4 quads, 1.004–1.023) | 0.999 (4 quads, 0.980–1.006) |
| xent+ctx-kl ÷ cross-entropy | 1.047, *not established* (2 quads) | 1.014 (3 quads) |
| cross-entropy with the segment mask ÷ without | 1.001, *not established* (1 quad) | — |

**What the numbers mean.** The objective costs a step nothing the plan can
show — the same instructions, FLOPs and traffic — so what it cost on Metal
was where its loss ran: on the CPU sub-backend the pair made the GPU wait
twice a step (`cpu_resident`, `cpu_drains` = 2, 2 an execution; the forward
for the logits, the backward for the seed), 7.4 % of the step. With its own
kernels it counts (0, 0), as the cross-entropy does, and the step is within
about 1 % of it; a serialized profile at the peak clock puts the remaining
difference at two extra reads of the probabilities (5.8 against 4.7 ms
forward, 3.0 against 1.6 ms backward). The mixed objective runs both loss
pairs and adds their gradients: +7 instructions and +0.7 GB of traffic, and
the 4.7 % its two clean quads read. `distill_corpus.py --distill-weight`
stores the mix in the corpus instead, and the step is then the ctx-kl step.
Nothing on the existing path moved: the branch's runtime and main's, on one
plan, differ by less than the run-to-run spread and commit the same bits.

**Beside PyTorch** (one round of eight runs, MPS, compiled, f32, the same
records; `blocks/Q3_metal.txt`): SeeML's step is 1.21× faster on the
cross-entropy (222.9 against 270.4 ms; 1.197 on 2026-12-10) and 1.34× on
the sparse objective (226.6 against 303.3 ms). PyTorch pays 12 % for the
objective, written as two log-sum-exps and a scatter; SeeML 1.7 %. One of
the round's two SeeML runs of the sparse objective had `launchd` at 50.4 %
CPU, which the rule above would discard; without it SeeML's step is 225.7 ms,
the ratio the same 1.34× and SeeML's cost 1.2 %. One round is an indication,
not an interval, and the CPU round was not run.

**The same arithmetic** (`twin/`). A PyTorch twin — the same adapter draw,
record order and teacher — and SeeML's Metal run agree on the training loss
within 5.2e-5 relative over all 120 steps, with no separation, and on the
held-out loss to 6e-7 relative before training and 2.3e-6 after (0.44537941
against 0.44537966; 0.16838062 against 0.16838024). The protocol's first-step line,
1e-5 relative, was **missed** at 1.22e-5 (3.8e-6 absolute on a loss of
0.31). It was put down that day to the line's scale. That was wrong: the
miss was a defect in the Metal loss kernels, found and fixed the next day
(the next section).

**Does it distill?** (`e2e/`; 120 steps, one adapter draw, the same
records; 106 held-out records, each student scored on both objectives.)

| student | divergence from the teacher-with-context | next-token loss, no context |
|---|---|---|
| the base model | 0.445 | 4.669 |
| trained on ctx-kl | 0.168 | 4.537 |
| trained on the cross-entropy | 0.400 | 4.216 |

The cross-entropy student learns the corpus — its own loss falls furthest —
and moves a tenth of the way toward the teacher; the ctx-kl student moves
62 % of the way. They are different objectives, and the held-out records
say so. (The teacher's own next-token loss on these 106 records was not
measured; on a 96-record sample it was 4.569 against the base's 4.680.)

On Qwen2.5-0.5B (2026-12-16, `docs/ledger/ctx-distill-2026-12-16/`; the
same procedure, settings and adapter draw over the 2026-12-15 teacher pass,
whose 1,002 records are the cross-entropy corpus's tokens exactly; 100
held-out records):

| student | divergence from the teacher-with-context | next-token loss, no context |
|---|---|---|
| the base model | 0.530 | 4.467 |
| trained on ctx-kl | 0.122 | 4.281 |
| trained on the cross-entropy | 0.614 | 3.777 |

The ctx-kl student moves 77 % of the way to the teacher; the cross-entropy
student moves away from it while its own loss falls furthest. One adapter
draw and one corpus on each model: an indication, not an interval.

**The teacher pass** (`teacher/`): 286 s for the 1,062 records before its
post-processing was vectorized, 80 s after, on the same device and batch;
the two corpora are the same bytes.

**Owed.** The same table on AC power with Low Power Mode off; three clean
quads for the two cells marked *not established*; the step table on
Qwen2.5-0.5B (its twin is below); a CPU round beside PyTorch; and more than
one round on Metal.

## Context distillation, the twin on two models (2026-12-15)

Raw records: [`docs/ledger/ctx-distill-2026-12-15/`](ledger/ctx-distill-2026-12-15/README.md).
The same host and power state as the day before, so ratios only.

**What the twin was hiding.** On Qwen2.5-0.5B, whose vocabulary is three
times SmolLM's, the twin missed both of its lines — 2.1e-5 at the first
step, 1.2e-4 over the first 50 — and SeeML sat *below* PyTorch on every one
of those 50 steps, by a steady 1.1e-5. A difference that keeps its sign is
neither rounding nor divergence. The first step on four more arithmetic
paths placed it: PyTorch on the CPU in f32, PyTorch on MPS and SeeML's
CPU backend agree with PyTorch's f64 within 5.1e-7 on SmolLM (1.3e-6 on
Qwen, where it is PyTorch's MPS path that strays); SeeML on Metal alone
read 4.2e-6 and 1.25e-5 low.

The cause was the one fixed in the CPU kernels on 2026-11-30, at a
thirty-second of its size: a running f32 sum near 2^k drops every term
below 2^(k−25), each GPU lane summed its share of the row's exponentials
plainly, and the lane holding the largest one lost the rest of its tail.
The softmax denominator read low by 4e-6 at 49,152 classes and up to 2e-5
at 151,936; every probability was high by that fraction and the loss low
by it. The ctx-kl kernels now sum the denominator and the rest mass with
compensated sums ([runtime.md](runtime.md)), and agree with the CPU to
f32's last bits.

| twin, 120 steps, Metal against PyTorch MPS | first step (line 1e-5) | first 50 steps, worst (line 1e-4) | all 120, worst |
|---|---|---|---|
| SmolLM-135M, before | 1.22e-5 | 1.31e-5 | 5.2e-5 |
| SmolLM-135M, after | 7.3e-7 | 4.8e-6 | 5.4e-6 |
| Qwen2.5-0.5B, before | 2.10e-5 | 1.23e-4 | 1.7e-4 |
| Qwen2.5-0.5B, after | 1.7e-6 | 1.5e-5 | 5.0e-5 |

Both lines are met on both models. What remains on Qwen is 1.5e-6 the
other way, and belongs to PyTorch's f32 path on MPS, which sits 1.3e-6
below the f64 reference there.

**What it costs.** Asked before any run, with a line of 1.005 and four
quads a model: the step after ÷ before, one plan under both runtimes.
Neither registered block established a ratio (two kept quads each, three of
the four above the line). SmolLM-135M with four more quads, which no amendment
covered: 1.0021 (five kept of eight, 1.0007–1.0069). Qwen2.5-0.5B with six
more in a balanced order, written down first: 0.9952 (four kept of six,
0.9753–1.0083), and all ten quads together 1.0011. The first blocks ran
every quad in one order and read the new runtime slower in eleven quads of
twelve; the order effect that was blamed for it did not show in the
balanced block, so that is unexplained. Together the blocks show no cost,
and cannot resolve one below about a percent of a step: a single quad
spreads 3 % on this host. Beside that, and outside the question asked
beforehand:
the pair alone takes 7.45 → 7.40 ms at 49,152 classes and 22.70 → 22.78 ms
at 151,936, and is 3.3 % of a step.

**The cross-entropy's Metal forwards** (`k_xent_fwd`, `k_xent_masked_fwd`)
summed their denominator the way the ctx-kl kernels did, and are repaired
the same way ([ledger](ledger/metal-softmax-sum-2026-12-15/README.md)). On
rows with a language model's tail the loss read 5e-6 low at 49,152 classes
and 1e-5 at 151,936; on the first training step of real data it sat 5.0e-6
(SmolLM-135M) and 1.4e-5 (Qwen2.5-0.5B) below the CPU backend's, and now
1.0e-6 and 0 — the loss log's last digit. The pair alone, minima of four
runs a side: 0.999 at both vocabulary sizes (the medians, in a noisy hour,
1.015 and 1.003); no step-level timing was taken. Every committed Metal
cross-entropy bit moves with it; the CPU's, and every plan's bytes, do not.

## Context distillation at cold temperatures, and the teacher pass (2026-12-17)

Raw records: [`docs/ledger/ctx-function-2026-12-17/`](ledger/ctx-function-2026-12-17/README.md).
The same host on battery in Low Power Mode, so ratios only.

**Cold temperatures train.** With a teacher at T = 0.1, the base SmolLM-135M
leaves the rest bucket less than 2⁻⁸⁰ of its mass at 21,944 of the corpus's
135,936 positions, and less than f32 can hold at 522: an infinite loss, which
stopped the update at step 1 on both backends. Scored in the log domain
([compiler.md](compiler.md)), the same run trains, bit for bit the same at 3
and 10 threads, run to run on Metal and across a resume, and the two backends
agree to seven digits on the held-out loss. At T = 1 no position is near the
floor, and the committed bytes are main's.

**The teacher pass is 1.4 and 1.9 times faster on the GPU** (SmolLM-135M:
76 → 55 s for 1,062 records; Qwen2.5-0.5B: 227 → 118 s for 1,002; on the CPU,
its default device, 1.2 times), and writes the same bytes. Half of it was the softmax and the rest sums in float64 on one thread,
while the GPU waited; they now run on four threads while the GPU computes the
next batch. The device is then what the pass waits for, and more threads gain
nothing. The gain is less than the two halves promise: the forward itself took
longer beside the threads (496 → 716 ms a batch on SmolLM), for a reason not
established. On AC power nothing was measured.

## LoRA dynamics, a first look (2026-12-17)

Raw records: [`docs/ledger/lora-dynamics-2026-12-17/`](ledger/lora-dynamics-2026-12-17/README.md).
SmolLM-135M, rank 8 on all 211 linear weights, AdamW at 1e-4, 120 steps, a
checkpoint kept every 10 and read back by `tool/lora_dynamics.py`. One run an
arm, with two pairs of reruns as the yardstick: a first look, not a result
with an interval.

**What to hold fixed.** Two runs that differ only in the order of their
records drift together: the cosine of their updates rises from 0.6 at step 10
to 0.95 at step 120. Two that differ only in `--lora-seed` stay nearly at
right angles (0.17), though they score the same: an update lives in the
random input subspace A started with, and A moved 14 % of its length. So a
comparison of two objectives in weight space needs one `--lora-seed`, and a
pair of orders to say how close "the same" is.

**What temperature changes.** The four distillation arms each closed most of
their own objective's gap, the colder the more: 71, 67, 62 and 54 % at
T = 0.1, 0.5, 1 and 2. On the yardstick that favours none of them, agreement
with the teacher's first choice, they went from 0.614 to 0.694, 0.711, 0.716
and 0.686: the middle two apart by about twice what a rerun moves it, the
outer two well behind. In weight space the layers of the T = 0.5 arm are as
near the T = 1 arm's as another record order's are (cosine 0.92), those at
T = 0.1 a little farther (0.83). The LM head moves away much faster, and not
only in its idle columns: over the tokens the data named 0.83 and 0.17, where
another order gives 0.92. T = 2 changes both about alike.

**Where the norm is, the effect is not.** Under the cross-entropy 83 % of the
update's energy is in the head, and 98 % of that in the columns of tokens the
training records never named. AdamW's normalization would do this, giving an
entry a step of nearly full size however small its gradient: theirs moved 0.90
of the learning rate times the steps. Undoing those columns costs 13 % of the
gain in next-token loss, and the same columns 0.3 % of the ctx-kl student's
gain. Trained without the head (`--targets .w`) the two objectives keep 80 %
and 98 % of their gains. A norm or a cosine over every adapter is mostly about
that tail: read the layers and the head apart (`lora_dynamics.py --targets
.w`).

## LoRA dynamics: the leads under independent starts (2026-12-22)

Raw records: [`docs/ledger/ri-2026-12-22/control-a1/`](ledger/ri-2026-12-22/control-a1/RESULTS.md).
The 2026-12-18 round ([its protocol and leads](ledger/lora-dynamics-2026-12-18/README.md)) drew its
three starts under the default `--lora-streams sum`, where seed 43's start matrices are seed 42's moved
one adapter along. Its 18 arms ran again with `--lora-streams independent` and nothing else changed;
the protocol was written before the first run.

| Lead | Quantity (its line) | `sum` (12-18) | `independent` |
|---|---|---|---|
| L1 | layers' cosine across starts (at most 0.5) | 0.1247 [0.1235, 0.1257] | 0.1254 [0.1232, 0.1267] |
| L1 | layers' cosine, two record orders (at least 0.8) | 0.9179 [0.9163, 0.9201] | 0.9172 [0.9168, 0.9179] |
| L2 | gap, layers minus the head's named columns (at least 0.3) | 0.6335 [0.6228, 0.6406] | 0.6213 [0.6175, 0.6263] |
| L3 | never-named share under cross-entropy (at least 0.5) | 0.7854 [0.7472, 0.8146] | 0.8024 [0.8002, 0.8051] |

**The leads hold.** No mean moved by more than 0.017, and none came near its line. That is n = 3
starts, one run an arm, on one model (SmolLM-135M) and one corpus; it says the 12-18 leads do not
depend on the stream rule there, and nothing about another model or objective.

**What moved is the head's part, not the layers'.** The layers' energy, a part's squared norm, is the
same under both rules in every start and objective. The head's falls from start 42 to 43 to 44 under
all five recorded objectives, by a factor of 1.11 to 1.91; under independent starts it keeps no common
order and spreads by 2 % under cross-entropy, 3 % at T = 1 and 25 % at T = 2. A start's five objectives
begin from the same start matrices, byte for byte, so its five rows are one draw seen five times:
three draws against three, and no cause is claimed for either pattern.

**Before it was believed.** Under the default rule today's binary gave the recorded plan byte for byte
and 12 of the arm's 12 kept files; a second run of one arm wrote the same files; and every arm, old and
new, committed its last kept step. The control also found that `tool/lora_dynamics.py` drew step 0's
start under the default rule whatever the package said; it now reads the package's rule.

## History

Every earlier measurement — the first GEMM and GPU rows, the frontier rows
from 2026-09-22 on, the relaxed kernels, the scale ladder, the defaults —
is kept verbatim, in order, in
[ledger/benchmarks-history-to-2026-12.md](ledger/benchmarks-history-to-2026-12.md).
Sections other files cite by title ("The frontier row, measured
(2026-09-22)", "Rematerialization at three rungs (F5 #133 step 2,
2026-10-20)", and the rest) live there under those exact titles; each
number in it was taken at the commit and in the power state its section
names. Where an archived number and the table above disagree, the table
is current. The same file quotes the measured figures that `compiler.md`
and `runtime.md` no longer carry.

### The best-practice defaults, measured (S5 #151, 2026-11-12)

Archived: [the section, verbatim](ledger/benchmarks-history-to-2026-12.md#the-best-practice-defaults-measured-s5-151-2026-11-12), including "The segment mask, measured".
