# The SeeML Test Tree

## How do you trust a compiler?

SeeML claims it differentiates your model correctly, plans every byte of memory without collisions, survives power cuts, and produces identical bits at any thread count. Each claim is *checkable* — which is what this tree is for. **A suite lives where its subject lives**: if you can find the code, you can find its tests. Each C++ suite is one executable, `seeml_<name>`; the line beside it says what it proves.

```
test/
  framework/            SeeTest, the in-tree harness (façade: seetest.h)
    registry.{h,cc}     test registration + the runner (--list, --filter)
    matcher.h           value formatting, safe comparisons, failure messages
    assert.h            the TEST / EXPECT_* / ASSERT_* / SKIP macro surface
    seetest_main.cc     the runner main linked into every suite
  support/              shared fixtures (façade: builders.h)
    models.cc           seeded SMF model builders + BaseConfig
    corpora.cc          synthetic datasets
    probes.cc           engine-arena introspection + the test-run environment
    scoped_temp_dir     filesystem sandbox for I/O suites
    ctx_kl_vectors.h    reader of the ctx-kl conformance vectors (fixtures/golden), with the bound they are held to
    child_process.h     a test body in a forked child under a file-size limit (POSIX)
    metal_gemm_source   the Metal source the GEMM hardware harness compiles
  fixtures/
    golden/             four SMF / SDS files (make_golden.py), read by both planes; screens/ the screens' golden text;
                        ctx_kl_vectors.txt (make_ctx_kl_vectors.py): 45 rows of the ctx-kl objective, loss and gradient
                        to 60 digits — one reference for the CPU kernels, the Metal kernels and the Python oracle
    tokenizer/          adversarial.txt, the tokenizer parity corpus
  source/
    parallel/parallel_for_test  chunk geometry depends on the shape, never the thread count
    identity/hash_test          ContentHash64: the same digest at any worker count
    statistics/screen_test      a screen's four renderings agree
    tokenizer/bpe_test          the byte-level BPE, against hand-sized cases
    tokenizer/ingest_test       text and chat ingest into the SDS
    contract/split_test         the held-out split matches the Python mirror
    recipe/recipe_test          every recipe field held to its bound
  compiler/
    frontend/model_io_test           SMF round trips; malformed files refused
    frontend/golden_fixture_test     the exporter's golden files, value for value
    frontend/resource_analyzer_test  the training-footprint lower bound
    frontend/sir_test                Block::verify() catches each corruption it claims to
    frontend/operator_test           operator shape inference
    frontend/parser_test             SMF → forward SIR, with its semantic checks
    analysis/update_passes_test      LoRA grafting, autodiff, optimizer, merge program
    analysis/pass_manager_test       pass order, the per-pass verify gate, DCE
    analysis/statistics_test         int8 quantization selection
    backend/architecture_test        host key, kernel-policy table, tiling model
    backend/lowering_test            arena reuse, instruction lowering
    backend/native_emitter_test      the package's plan round-trips through the loader
    driver/update_compiler_test      plan assembly and the compile-time errors
    driver/driver_test               a correct compile crosses every phase gate
    driver/screens_test              every number on a screen is the plan's own
    diagnostics/diagnostics_test     the diagnostic form; what SeeTest prints for a SKIP
  runtime/
    pipeline/dataset_test            SDS reading; malformed files refused
    pipeline/batch_pipeline_test     the pipelined batches are exactly the serial ones
    executor/kernels_test            every kernel against a reference; thread invariance
    executor/metal_gemm_test         GPU GEMMs against the CPU, at tolerance
    executor/metal_backend_test      Metal agrees with the CPU at tolerance, with itself bitwise
    verifier/verifier_test           every operand of every opcode bounded; every emitted instruction valid (below)
    storage/storage_test             the durable write's order; bad checkpoints refused (below)
    dispatcher/engine_test           the engine's plan / executor / feeder contracts
    dispatcher/update_engine_test    corrupt plans refused, checkpoints, merge before commit
  system/
    update_system_test  the whole update: step-0 identity, gradient check, train → gate → merge → commit
    runner_disk_mode.sh build/seeml-model-update run against the exit-code table (ctest, sanitizers too)
  fuzz/
    binary_formats.cc   the harness: nine arms behind one entry point (libFuzzer under -DSEEML_FUZZ=ON)
    fuzz_reach.h        the input framing, and counters of what inputs reached
    plan_mutate.h       the plan-aware edit: one operand field of one instruction
    fuzz_replay_test    every seed through the harness in every build, its reach asserted
    make_seeds.py       writes seeds/ (needs the built seeml-update-compile)
    seeds/              one input per arm, one sealed plan per fixture family; regressions/
  tool/                 the Python plane (unittest)
    autotune_test.py          autotune's sweep and decision rule, against a fake seeml-bench
    bench_compare_test.py     the Tier A regression gate on synthetic and recorded reports
    bench_runtime_test.py     seeml-bench rows carry model_update's runtime screen
    certify_numerics_test.py  what a certificate binds to; certificates over compiled plans
    cli_exit_codes_test.py    the six built C++ tools exit 0 done, 1 failed, 2 bad command line
    ctx_kl_corpus_test.py     the soft-labelled corpus (SDS v4): written, read, split, staged, refused
    ctx_kl_reference_test.py  the oracle's ctx-kl loss and gradient against its mathematics, at every temperature
    ctx_kl_run_test.py        what a ctx-kl run reports: accuracy for the mixed objective, a refusal for the lone one
    ctx_kl_vectors_test.py    the ctx-kl conformance vectors: the committed file is its generator's output; the oracle against it
    distill_corpus_test.py    the teacher pass against the teacher run uncached; its corpus, sidecar and refusals
    docs_map_test.py          the reference documents in bijection with the flags, options, tools, suites, opcodes, versions and CI jobs
    driver_shape_test.py      no function in compiler/driver/ over 150 lines
    energy_test.py            the energy meter never raises
    export_model_test.py      the exporter's writers against the original algorithms, byte for byte
    file_mode_test.py         no file created with fopen: the platform seam states the mode (CWE-732)
    formats_test.py           formats.py against abi.json, seeml-abi, the goldens, both plan decoders
    frontier_exec_test.py     the reference executor: finite differences, then against the C++ runtime
    frontier_run_test.py      the frontier harness's rules and report
    function_length_test.py   no function over 200 lines in compiler/, runtime/ or tool/
    fuzz_seeds_test.py        seeds/ is what make_seeds.py writes today
    gpu_state_test.py         the GPU clock meter never raises
    lora_arms_test.py         a sweep's arms side by side, against the dense matrices and what each checkpoint binds
    lora_dynamics_test.py     a run's adapters over time, every number against the dense matrices
    masked_loss_test.py       masked cross-entropy against PyTorch's ignore_index=-1
    pack_update_test.py       the package assembler, on fabricated packages
    plan_cost_test.py         the cost of the fixture plans, in FLOPs and bytes, against the committed ledger
    recipe_test.py            a recipe file compiles to the plan its flags do
    relaxed_gate_test.py      a device refuses a relaxed plan without its certificate
    runner_stop_test.py       SIGTERM stops at a step boundary: exit 5, resumable; --threads
    runner_text_test.py       a run on .txt / .jsonl commits what a run on the SDS commits
    seetest_skip_test.py      SKIP() is counted as skipped, never a pass or a failure
    tokenizer_test.py         the tokenizer section and encoder; parity with the reference
    torch_step_test.py        compiled plans and train steps against transformers and torch
```

## Why an in-tree harness?

GoogleTest exists, but the runtime is *zero-dependency*, and the project prizes knowing what every byte of its code does. SeeTest is a few hundred lines: a `TEST` macro that self-registers (a static registrar object constructed before `main` runs, the classic trick); `EXPECT_*` (record the failure, keep going) versus `ASSERT_*` (this test can't continue); matchers that print both sides of a failed comparison; `SKIP("why")` for a test the host cannot run (no Metal device, say), counted as `[  SKIPPED ]` with its reason, apart from the passes, so a hardware-gated test never reports green for zero work; and a runner with `--list` and `--filter`. The `support/` fixtures are **seeded**, so a failure reproduces exactly, and `scoped_temp_dir` sandboxes every I/O suite: tests that touch the filesystem must not touch *yours*.

## What the suites actually prove

- **Bounds.** `verifier_test` places every operand of every opcode flush against the end of its space (accepted) and one element past it (refused, naming the instruction), and puts written operands in rodata and rodata-only ones in the arena (refused); a second test fails if an opcode has no row.
- **Durability.** `storage_test` traces the durable write and asserts its order — every byte written, file fsync, rename, directory fsync (where the host syncs directories) — for a write, a checkpoint save and an edit commit.
- **Calculus.** Autodiff is checked by **finite differences**: nudge a parameter by ε and compare `(L(θ+ε) − L(θ−ε)) / 2ε` with the gradient the compiled backward pass computes. Calculus, cross-examined by arithmetic. (This is why the compiler can emit a plan *without* the optimizer step.)
- **Hostile bytes.** The fuzz harness *runs* what its parsers accept — an accepted plan executed, an accepted model compiled — 90 seconds per pull request and fifteen minutes a night ([docs/workflows.md](../docs/workflows.md)). A fuzzer that never gets past a seal looks like one that does, so the harness counts what its inputs reach, and `fuzz_replay_test` fails, naming the seed, when an arm is not reached. A byte-level mutator almost never writes an operand, so `plan_mutate.h` makes that edit: for three in four mutations of a re-sealed plan in the libFuzzer build (`LLVMFuzzerCustomMutator`), and a few thousand times in the replay suite, where a bounds rule that stopped refusing ends in a crash.

## Running things

Every suite is built by both `build/build.sh` and CMake/CTest; run one directly:

```bash
./build/seeml_pass_manager_test --filter=DeadCodeElimination
```

Suites include only the façades (`test/framework/seetest.h`, `test/support/builders.h`); `fuzz_replay_test` also links the harness, its subject.

The seed corpus is generated, never edited:

```bash
python3 test/fuzz/make_seeds.py            # after a build: rewrite test/fuzz/seeds/
python3 test/fuzz/make_seeds.py --check    # what test/tool/fuzz_seeds_test.py runs
```

A change that makes the loader refuse yesterday's plans turns `fuzz_replay_test` red, naming each stale seed; regenerate in the same commit. Plans are held to being *accepted and executed*; everything else is byte-compared. `seeds/regressions/` keeps inputs that once hung or crashed the harness, under libFuzzer's prefixes (`slow-unit-`, `crash-`, `oom-`, `timeout-`); a plan reproducer is *derived* in `make_seeds.py` (`build_regressions`), so add it there, with its fix.

The mutation pass reads `SEEML_FUZZ_MUTATIONS` (inputs per seed, default 128), `SEEML_FUZZ_MUTATION_SEED`, and `SEEML_FUZZ_KEEP=1`, which writes each input before it runs to `seeml_fuzz_keep.unit` in the temp directory (a switch, not a path: the suite opens no file the environment names):

```bash
SEEML_FUZZ_MUTATIONS=5000 SEEML_FUZZ_KEEP=1 ./build/seeml_fuzz_replay_test --filter=MutatedSeeds
```

The Python suites run with `python3 -m unittest discover -s test/tool -p '*_test.py'`. Under a bare interpreter most skip, each naming what it lacks: NumPy, PyTorch, `transformers`, the built tools (`SEEML_BUILD_DIR`, else `build/`), a C++ toolchain or a Metal device.
