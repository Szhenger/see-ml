# The SeeML Tools

## The human-facing edge of the pipeline

Everything else in the repository is a library. `tool/` is where a person
actually stands: how a model *gets into* SeeML, how the update plan is
*produced*, how you *look inside* one when something seems wrong, and how a
plan is measured and certified. Each is a thin, strict shell around the
tree's libraries.

The doctrine in one sentence: **the emitted package and the runtime are
dependency-free C++; the build host carries a Python frontier plane** —
export, packaging, measurement, autotuning, certification and reference
execution. Nothing Python ships on a device: CI greps the emitted package
and its binary for an interpreter reference and fails on one.

```
tool/
  export_model.py          PyTorch / Hugging Face model + data -> SMF / SDS
  distill_corpus.py        the context-distillation teacher pass -> SDS v4
  seeml_update_compile.cc  the compiler CLI -> a .seeu plan, a package
  seeml_tokenize.cc        the core's tokenizer as a command
  pack_update.py           the package assembler -> .incbin-embedded plan
  seeml_seeu_dump.cc       the plan disassembler (--instrs, --json)
  seeml_abi.cc             the ABI manifest -> tool/seeml/abi.json
  seeml/                   the shared package: formats.py, abi.json,
                           tokenizer_section.py, content_hash.py, energy.py,
                           gpu_state.py, plan_cost.py
  seeml_bench.cc           the benchmark harness -> one JSON per run
  bench_compare.py         the nightly Tier A regression gate
  autotune.py              the offline tuner -> a kernel-policy table
  frontier_exec.py         runs a .seeu on NumPy / PyTorch / MLX
  seeml_plan_probe.cc      its C++ oracle half (every write traced)
  plan_cost.py             a plan's cost without a clock; the cost ledger
  probe_trace.h            the probe's trace format
  frontier_run.py          torch.compile and MLX-LM beside SeeML
  certify_numerics.py      the certifier -> numerics_certificate.json
  lora_dynamics.py         a run's adapters over time, from kept checkpoints
  lora_arms.py             the arms of a sweep side by side, from kept checkpoints
  gen_unicode_tables.py    regenerates source/tokenizer/unicode_tables.h
  create_next_project.sh   syncs docs/next-project/issues/ with GitHub
  requirements.txt         the floors; requirements-pinned.txt the gated stack
```

## What each one is for

**`export_model.py`** is the on-ramp: a PyTorch `nn.Sequential` or decoder
stack (`export_decoder_smf`; token-native, `export_token_decoder_smf` +
`export_token_sds`) becomes an SMF model, NumPy arrays an SDS corpus
(`--corpus`). `--hf` imports a Llama-class Hugging Face
checkpoint with NumPy alone; `--hf-parity` (the written file's own graph
against `transformers`, on the checkpoint's vocabulary and the export's
`--seq-len`: an export whose file cannot be run, disagrees with either or
misses the bound is withdrawn) and `--text-corpus` are tier-2 extras.
`--text-corpus` never truncates or pads: a `tokenizer.json` storing
either is refused when its tokenizer section is built, and under
`--no-tokenizer` both are switched off. The demo generators take `--width`,
`--depth`, `--vocab`, `--seq-len`, `--blocks`, `--seed`, `--samples` and
`--corpus-kind`; a flag that cannot apply to the mode is a hard error. It
streams, so export memory is about the model's size, whatever the corpus's.

**`seeml_update_compile.cc`** is the compiler as a command. Its parsing is
*strict* — an unknown flag, a missing value or a number with trailing
garbage is a hard error — because a fine-tune you didn't mean to configure
is worse than one that refuses to start.

**`pack_update.py`** finishes a package compiled with `--no-embed`: it
embeds the plan as a page-aligned `.incbin` stub (`update_plan_embedded.S`)
instead of the decimal C-array translation unit, so the host compiler never
parses weight bytes and a 135M-parameter package builds in seconds, not
minutes; `--build` runs the package's `build.sh`. From 1 GiB (`EMBED_LIMIT`),
which macOS arm64 cannot link or load as an image, it embeds nothing: the
driver maps the plan beside the binary, validated exactly as an embedded
one. `--embed` / `--no-embed` force either mode. Strict CLI (exit 2 on any
unknown flag), atomic writes.

**`seeml_seeu_dump.cc`** verifies a plan's seal and prints its header;
`--instrs` disassembles the streams — what the compiler emitted.

**`seeml_bench.cc`** runs the metric program of
[docs/benchmarks.md](../docs/benchmarks.md): it compiles the
seeded fixture set in-process, measures per-step latency by steps-regression
at each thread width (with the forward / backward / optimizer split when
built with `-DSEEML_BENCH=ON` or `SEEML_BENCH=1 sh build/build.sh`), and
emits one JSON per run; `--attention-sweep` times the attention families.

**`bench_compare.py`**, the nightly `bench` gate, fails on a Tier A
regression above `--max-regression` (0.10). It is runner-normalized (each
report carries a frozen calibration kernel's rate, divided out of every
delta) and, with `--state`, two-consecutive-red: a key's first regression
warns, its second fails. A Tier A value that is not a positive finite
number (a NaN would read as green), in any report it reads, is refused by
name (exit 1); a threshold outside [0, 1) is a usage error (exit 2). A
rolling baseline from another `seeml_version` is refused (re-seed, or
`--across-releases`); the pinned epoch baseline spans releases, with a
NOTE. A baseline taken on another CPU model is refused too (exit 1)
unless `--across-hosts` is passed.

**`autotune.py`** sweeps CPU GEMM tile arms through `seeml-bench
--gemm-tiles` — round-robin over rounds, **medians of medians**, each arm
scored by the geometric mean of its rows/s relative to the kernel defaults,
always swept beside the compiler's analytic tiling — and writes the winner,
or "the defaults are best" when nothing clears `--min-gain` (3 % by
default), into a JSON table keyed on the host. `seeml-update-compile
--kernel-policy table.json` puts this host's tiles in the plan header (v11).
Every geometry computes the same bits, so the table only chooses among
equivalent schedules, and the compiler never measures
([compiler.md](../docs/compiler.md#the-kernel-policy-measured-offline-decided-at-compile-time)).
Strict CLI, atomic writes; `show` prints a table.

**`frontier_exec.py`** interprets the whole instruction set, written a
second time from the documented mathematics: a bit-exact self-comparison
reproduces a kernel bug faithfully, an independent implementation does not.
`diff` replays a plan against `seeml-plan-probe --trace` one instruction at
a time, each opcode on exactly the bytes the C++ runtime had and judged on
its own writes (integer outputs exactly), so a disagreement names its
instruction — on either backend, in every program, adapter-only plans
included. `price` answers "what would Accelerate/AMX or the GPU buy on THIS
plan" in `seeml-bench`'s fields (`step_ms`, `tokens_per_s`, `it_per_s`,
`gemm_gflops`, `mfu`) beside `seeml-plan-probe --time` (`--profile`: per
opcode and GEMM shape) — a floor, since it dispatches op by op. `run`
trains with the feeder's split and shuffle. It needs NumPy; `torch`,
`torch-mps`, `mlx` and `mlx-tf32` report unavailable, not failed, where
absent.

**`plan_cost.py`** states what a compiled plan costs, as a function of
the plan alone. `seeml-plan-probe --cost` reads one program's validated
instructions and prints its instruction count, its GEMM and attention
FLOPs, and its operand traffic — the bytes every instruction reads and
writes, from the extents the validator proved — per opcode; nothing is
staged, bound or run, so the number is the same on every run, thread
count, power state and host. `show PLAN` prints the four programs;
`compare A B` prints the totals and rows on which two plans differ and
exits 1 when they do. Run it before timing one plan against another: a
ratio between two plans means what their cost difference says, and the
clock cannot tell a slower kernel from thirty instructions one plan has
and the other lacks. `ledger` compiles the fixture plans (`FIXTURES`: one
decoder, the compile paths that change what a step costs) and holds their cost
to `test/tool/plan_cost_ledger.json`: a compiler change that adds an
instruction, a FLOP or a byte of traffic fails
`test/tool/plan_cost_test.py` with the numbers that moved, and a change
meant to move them commits `ledger --update`'s diff. FLOPs bound the
GEMM-bound part of a step and traffic the bandwidth-bound part; neither
is a time, and what they cannot see — which side of a GPU backend an
instruction runs on — the backend counts: `seeml-plan-probe --time`
prints `cpu_resident` and `cpu_drains`, the instructions a Metal range
ran on the CPU and the waits for the GPU they forced.

**`distill_corpus.py`** is context distillation's teacher pass
([docs/compiler.md](../docs/compiler.md)): a Hugging Face causal model
reads `[context ; record]` for every record of a corpus and its
next-token distribution at each position — at `--temperature`, in
float64 — is cut to the `--k` most probable tokens and the rest mass,
and written as an SDS v4 corpus for `--loss ctx-kl`; `--distill-weight`
stores the mixed target instead ([docs/usage.md](../docs/usage.md), "The
mixed objective, without its cost"). The context is the same for every
record, so its keys and values are computed once and
each batch starts from a copy of that cache; a sample of records also
runs uncached, and the largest logit difference is reported and held to
`--cache-tolerance` (a NaN on either path is a refusal, not a zero).
A batch's rows are cut on four threads while the device computes the next
batch's logits; the corpus is the same bytes at any thread count.
`<out>.distill.json` (schema 2) records the provenance: the hashes of the
teacher's files and of the context, the dtypes stored, k, T, the device,
the records' digest and the library versions; a corpus never stands beside
another's. A `--sds` corpus that names its tokenizer must name the
teacher's, and `--out` may not be a file the pass reads. Tier 2.

**`frontier_run.py`** is the frontier harness: `torch.compile` (eager or
compiled, CPU or MPS, f32 or bf16) and MLX-LM LoRA (bf16 or true f32) on the
host, model, records, split, adapted set and tokens per step of a SeeML
package. Each row is a JSON in `seeml-bench`'s units, with validation loss
and accuracy before and after, peak memory, warm-up and `energy` (joules per
step and token, or `unavailable` with the reason). A Metal row carries the
GPU's clock state while it ran (`seeml/gpu_state.py`), or `unavailable`
with the reason: a probe that fails, or prints bytes that are not UTF-8,
never fails the row. A SeeML row's `step_ms`
is the median of the runner's own step clocks, the steps-regression slope
beside it (`step_ms_slope`). The torch and SeeML rows take `--threads`,
else `$SEEML_THREADS`, else every core. `matrix` runs rows serially, then
checks parity (rules: the module docstring): records by hash, tokens per
step, the adapter parameter count (a wrong rank refused by name), and the
step-0 validation loss the f32 / bf16 rows share — a row with no finite one
is refused by name, a `--skip-eval` row excluded with a NOTE.
`synth --shape dec_wide --corpus TEXT --out DIR` writes a seeded Llama, with
a BPE tokenizer trained on TEXT, for a shape that exists only as a SeeML
fixture (`--kv-heads N` groups its key/value heads, for tests).

**`generate`** reads a SeeML-trained model as text: `generate --model-dir
HF_DIR --seeml-package PKG --seeml-checkpoint FILE --lora-seed N --prompt
TEXT [--max-new-tokens 32] [--save DIR]` merges the checkpoint's adapters
into the Hugging Face checkpoint the package was imported from (each at the
place and scale the package's `report.json` gives it, checked against the
plan's start values for `--lora-seed` under the stream rule the report
names — compile with `--report PKG/report.json`), decodes greedily (the
argmax at every step,
whatever the checkpoint's `generation_config` asks of sampling) and prints
the prompt with its continuation; `--save` writes the merged model as a
Hugging Face checkpoint any stack loads, never over the base itself. The
state is the checkpoint's: the committed model when the
run used `--eval-every 0` and checkpointed its last step (`--checkpoint-every`
dividing `--steps`), not a best evaluated state. The model takes SeeML's
shape: grouped key/value heads repeated, a tied head untied (its adapter
never reaches the embedding). Merged, it scores the held-out records at the
loss SeeML recorded for that state (`frontier_run_test.py`'s
`GenerateTest`, within 1e-6; on SmolLM-135M — 30 layers, 3 key/value heads
repeated to 9, a tied 49,152-class head — 5.8e-7 after 12 steps, where the
untouched base model already differs by 6.2e-7). Tier 2.

A `torch` row can be a **twin** of a SeeML run, its per-step loss laid
beside the runner's `--loss-log` until arithmetic, not setup, parts them
(options all off by default): `--expand-kv-heads` (multi-head k/v, as `--hf`
makes them), `--order seeml` (SeeML's batch order for `--seed`),
`--lora-init seeml` (the `--lora-seed` starts, bit for bit, under
`--lora-streams` if given, else the rule `--seeml-package`'s report names,
else `sum`; a report that names none means `sum`, and a package whose
report is missing, unreadable or names a rule this tool does not know is
refused, not guessed), `--eval-at
100,200` (`val_curve` in one run). `--seeml-checkpoint FILE --seeml-package
DIR` starts from a SeeML checkpoint's adapters, checked against the plan's
start image (`seeml_b_columns`: q and k change column order); `--dtype f64
--device cpu --skip-eval --steps 1` scores a batch in reference arithmetic;
`--dump-adapters-at` writes the row's adapters in SeeML's layout. Tier 2
for the framework rows and `synth`; `seeml` and `check` are standard
library.

**`lora_arms.py SPEC.json`** lays the arms of a sweep side by side, from their
kept checkpoints: per arm |D|, the layers' |D|, the head's share and the
share in head columns of tokens the run's own records never named (labels,
or the teacher's top-k), A's drift, the effective rank and the loss closed;
per pair, the layers' cosine at chosen steps and the head's over all,
named and unnamed columns. The records are those the checkpoint binds — the
corpus by hash, the runner's tail split, the shuffle of the arm's `--seed`
— and a spec naming another corpus or seed is refused. Runs from different
`--lora-seed` starts are nearly orthogonal, so compare objectives within one
start and report the spread over starts
(docs/ledger/lora-dynamics-2026-12-18). Under the default `--lora-streams
sum`, consecutive seeds share start matrices one adapter along;
`independent` gives each start its own, and the 12-18 leads hold under both
at n = 3 starts on one model (docs/ledger/ri-2026-12-22).

**`lora_dynamics.py`** reads the trajectory of a run's adapters from the
checkpoints `model_update --keep-checkpoints` left behind. A and B are only
defined up to a change of basis between them, so it measures the update
itself, `D = scale·A·B`, per adapter and kept step: its norm, its singular
values and effective rank, how far it moved since the step before, how
straight its path was, and how far A has left its random start. Step 0 is
the plan's start, drawn under the stream rule the package's report names.
`--against
PACKAGE CHECKPOINT` lays a second run beside the first — another objective,
temperature, seed or learning rate over the same weights — with the cosine
of the two updates and the overlap of their input and output subspaces,
beside the overlap chance would give. Every number comes through r × r
factors, so the k × m products are never formed; the tests hold it to dense
matrices and to the weights the runner merged. `--json` writes it all for a
plot. Needs NumPy.

**`certify_numerics.py`** is the gate in front of any relaxed plan: *no
certificate, no relaxed plan*. Relaxed arithmetic changes bits, so the
certifier prices the change on the plan's own operands, training it twice
through the frontier executor: every reduction exact, then every reduction
in a float64-reducing opcode recomputed in float32 over W strided lanes.
Every opcode is classified as such a site (norms, losses, softmaxes, attention
scores, the clip norms, the global clip's sum) or named as not one. It
records the worst per-site error on identical inputs (a non-finite one is
kept, and refuses), the rounding bound that holds for *any* summation order
(surviving any kernel's schedule), and the free-run loss and validation
deviation with the gate's verdict in both arms. The `gemm.relaxed` site —
the frozen-weight GEMMs `--precision certified-bf16` marks — is modelled as
Metal computes it (the activation rounded to bfloat16, the weight exact);
relaxed tiled attention has `attn.*.tiled` sites.

| plan | contract | enforced | loss default |
|---|---|---|---|
| marks instructions relaxed | `relaxed-flagged-instructions` | those sites, relaxed alone in the free run | 1e-3 |
| exact | `relaxed-reductions-f32` | every reduction site | 1e-4 |

Unenforced sites are evidence only. `certify`, `verify` and
`pack_update.py` hold the same rules:

- Tolerances (`--max-site-error`, `--max-relaxed-gemm-error`,
  `--max-loss-deviation`) of zero are refused, as is one above its ceiling
  (site 1e-4, relaxed GEMM 2⁻⁷, loss 1e-2) or a free run under 2 steps.
- The certificate binds plan and corpus by SHA-256 and, with `--source
  model.smf`, the model the programs read (a v17 plan's eval program, every
  program of a v21 adapter-only plan); `verify --source` refuses another.
  It carries the worst error per site and per opcode within a site.
- The verdict is re-derived from the recorded evidence: "granted" over
  measurements that refuse, or over none, is refused, as is a certificate
  leaving one of its plan's relaxed sites uncovered.
- `verify --observed` holds a `frontier_exec.py diff` report of the same
  plan bytes to the tolerances: agreement outside the certified sites, an
  output compared at every certified site, and, for `gemm.relaxed`, a C++
  arm that ran a relaxed kernel against an exact reference
  (`cpp_relaxed_executed`): an exact-vs-exact diff vouches for nothing.

A grant also writes `numerics_certificate.attest`, the line the package's
`build.sh` checks before binding the runner to the plan's seal.
`pack_update.py` refuses a relaxed plan without a certificate, so a
recompile voids one loudly; the compiler refuses `--build` for one.
`seeml-plan-probe` holds the load rule unless run with
`--relaxed-for-measurement`, as `frontier_exec.py` runs it. Neither file is
keyed: a check against accident, not forgery
([docs/formats.md](../docs/formats.md)).

## The seam between the planes

The Python tools read and write files the C++ core owns, so every byte
layout exists twice — *exactly* twice: `tool/seeml/formats.py` is the only
Python statement of the SMF, SDS, SEEU, SEKP and probe-trace layouts (no
script restates a magic, a version or a header layout), held to the headers
by machine, not by review:

- **`seeml-abi`** takes no arguments and prints, from the headers, every
  magic and version, the SMF op kinds, the opcode names
  (`source/plan/opcode_names.h`), the flag and fused-stage encodings,
  `sizeof`/`offsetof` for `PlanHeader`, `UpdateInstruction`, `EmitEntry` and
  the checkpoint headers, and the recipe and screen schemas, committed as
  `tool/seeml/abi.json`. CI regenerates it and fails on a diff;
  `test/tool/formats_test.py` holds `formats.py` to it. A format change is
  three edits — the header, `formats.py`,
  `build/seeml-abi > tool/seeml/abi.json` — and a missing one fails a named
  check.
- **`seeml-seeu-dump --json`** is the C++ decode as data: every header field
  by struct name (a float only as `<name>_bits`), the four programs as
  `{opcode, name, flags, in[4], out[3]}`, the emit table. A bad seal yields
  no JSON and exit 1. The seam test requires this decode and
  `frontier_exec.Plan` to agree on every field.
- **Golden files** in `test/fixtures/golden/` (`make_golden.py` writes them
  through the exporter): a C++ suite reads them value for value, the Python
  suite byte-compares them with a fresh export.
- The compiler's **`--report`** (`"schema": 1`) carries, beside the pass
  timings, `seeml_version`, `plan_version`, `plan_hash`,
  `source_model_hash`, `plan_bytes`, `kernel_policy`, `host_arch` and
  `vendored_sources`.
- **Dependency tiers** (`pyproject.toml`, enforced in CI): tier 0, the
  standard library (`seeml/formats.py`, `pack_update.py`,
  `bench_compare.py`, `autotune.py`), imports under a bare interpreter that
  asserts no NumPy/torch/MLX came in; tier 1 adds NumPy (enough for the
  token-native path and `--demo-decoder`); tier 2 torch or MLX.
  `pip install -r tool/requirements-pinned.txt` is the gated stack (CPython
  3.14.7, torch 2.14, NumPy 2.5); `tool/requirements.txt` states the floors,
  down to Python 3.9. `ruff` checks the tree, `mypy --strict` `tool/seeml`.

## Where to go next

The workflow, with **every flag of the compiler and the runner and every
exit code**, is in **[docs/usage.md](../docs/usage.md)**. The
compile step is in [docs/compiler.md](../docs/compiler.md), the formats in
[docs/formats.md](../docs/formats.md). The tools' command lines are tested
by [test/tool/cli_exit_codes_test.py](../test/tool/cli_exit_codes_test.py),
the packer by [test/tool/pack_update_test.py](../test/tool/pack_update_test.py)
(`python3 -m unittest discover -s test/tool -p '*_test.py'`).
