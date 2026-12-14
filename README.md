# SeeML: An ML Update Compiler (How to Train a Model)

## This is Machine Learning

Odds are, some device of yours updated an app this week. You barely noticed, and that's the point: the update arrived as a self-contained package, was verified before a single byte was trusted, applied atomically, and — had anything gone wrong — your device would have been left exactly as it was, as though nothing had happened at all.

Now consider the neural networks that increasingly live on those same devices. Suppose you'd like one of them to *learn* — to train, right there on the device, on the device's own data. Training is ordinarily a messy, dynamic affair: a Python interpreter, a framework of a few hundred megabytes, memory allocated on the fly, results that vary run to run. Nothing about it resembles the disciplined little package that updated your app.

So, a question: **how might we make training a model as safe, as small, and as boring as a software update?**

It turns out the answer is a compiler.

## Prerequisites of Machine Learning

- **Build and run:** a C++23 compiler with `std::expected` — GCC 13+,
  Apple Clang 15+, or Clang 19+ with libstdc++
  ([SPECIFICATION.md](SPECIFICATION.md) says why). CMake is optional:
  `build/build.sh` builds everything with `sh` alone.
- **Build host, optional:** Python 3.9+ (the Python plane): PyTorch to
  export an `nn.Module`, NumPy to import a Hugging Face checkpoint or certify
  a plan; `pip install -r tool/requirements.txt`. None of it reaches a
  package.
- **On-device:** nothing. The runtime is zero-dependency and vendored into
  every emitted package, which builds without this repository.

```bash
# 0. Build the tools (any C++23 compiler)
cmake -S . -B build && cmake --build build -j
# or, without CMake:
sh build/build.sh

# 1. Export a demo model, teacher, and corpus (build host, PyTorch)
python3 tool/export_model.py --demo out/

# 2. Compile an update plan and a self-contained native package
./build/seeml-update-compile \
  --source out/model.smf --out pkg/ \
  --data-batch 32 --loss xent --lora-rank 8 --lora-alpha 16 \
  --optimizer adamw --lr 1e-3 --steps 1000 --build

# 3. Run the update (this is what would run on the device)
./pkg/model_update --model out/model.smf --data out/corpus.sds \
  --out out/updated.smf --val-frac 0.1 --seed 7
```

Exit code `0` means the model improved and was committed. Exit code `3` means it didn't — and the device was left untouched. That, in miniature, is the entire philosophy.

## How to Read these Documents

These documents aim to be educational as well as descriptive. SeeML happens to be a small, complete instance of several of computer science's greatest hits — compilers, virtual machines, calculus done by a program, cache-aware algorithms, crash-safe storage — and the docs teach each idea from first principles before showing you SeeML's implementation of it. That includes the machine learning: if you've completed CS50x (or equivalent), you have every prerequisite; the ML itself is taught here, with the compiler as the textbook. Unfamiliar terms are in the [glossary](#glossary).

Read them in this order:

| Document | What it teaches |
|---|---|
| [docs/usage.md](docs/usage.md) | The three-step workflow: every flag, default, exit code and screen. Start here. |
| [docs/compiler.md](docs/compiler.md) | The compiler, and most of the ML: an intermediate representation, LoRA's linear algebra, a program that differentiates a program, AdamW, quantization, memory planning as register allocation, cache-aware matrix multiplication. |
| [docs/runtime.md](docs/runtime.md) | What actually happens when you run an update: the on-device virtual machine, validation as a safety proof, the gate, stable kernels, deterministic parallelism, the GPU, storage that survives a power cut. |
| [docs/formats.md](docs/formats.md) | The four binary formats and the numerics certificate, byte by byte, and why each field is there. |
| [SPECIFICATION.md](SPECIFICATION.md) | The architecture map: languages, dependencies, builds, platforms. |
| [tool/README.md](tool/README.md) | The Python plane's tools. |
| [test/README.md](test/README.md) | How the tests mirror the code, and how you test calculus with arithmetic. |
| [STYLE.md](STYLE.md) | The house style the code keeps. |
| [docs/workflows.md](docs/workflows.md) | How continuous integration checks each promise. |
| [docs/benchmarks.md](docs/benchmarks.md) | The numbers against PyTorch and MLX, and how to reproduce them. |
| [docs/roadmap.md](docs/roadmap.md), [docs/journey.md](docs/journey.md) | What is next, and how the project got here. |

## Design Principles of Software Systems

If you remember nothing else, remember these five, because every file in this repository is an application of one of them:

- **Decide early.** Anything decidable at compile time — shapes, offsets, instruction order, memory size — is decided at compile time. The device executes; it does not plan.
- **Verify at every boundary.** Each subsystem hands its output to the next only through an explicit contract that is checked, both in the compiler and again on the device. A plan is proven safe before it is run.
- **Same bits, any thread count.** Work is chunked by problem shape, never by thread count, so parallelism never changes results.
- **No improvement, no change.** Every update must prove itself on data it never trained on; a failed update leaves the device exactly as it was.
- **Power cuts are ordinary.** Every durable write is a synced sidecar file plus an atomic rename — `fcntl(F_FULLFSYNC)` on macOS, where `fsync` alone stops at the drive's cache, `fsync` elsewhere. There is no torn state.

## Scope and Limitations

What SeeML can train today, stated up front:

- **Models.** Feed-forward and decoder-transformer graphs of `MatMul`,
  `AddBias`, `Relu`, `Gelu`, `Silu`, `Mul`, `LayerNorm`, `Add`, `RmsNorm`,
  `Rope`, causal `Attention` and `Embedding`; token-native decoders train
  end to end. The exporter takes PyTorch `nn.Sequential` MLPs, hand-built
  decoders and Llama-class Hugging Face checkpoints (`--hf`: llama, qwen2,
  SmolLM2); a Qwen2 checkpoint's tokenizer is refused for its NFC
  normalizer, so it imports only with `--no-tokenizer`. The IR's 2-D
  convolution builders are unreachable: nothing lowers them, and SMF cannot
  carry a convolution.
- **Training method.** LoRA adapters on frozen `MatMul` weights only; SGD
  or AdamW, one parameter group; cross-entropy, MSE, KL distillation from a
  teacher, or cross-entropy + KL; and context distillation (`--loss
  ctx-kl`): a KL against what the same model predicts behind a context the
  student never sees, the teacher run once on the build host and stored
  with the corpus as each position's top-k probabilities and rest mass.
- **Numerics.** Exact f32 by default. `--quantize-base` (int8) and
  `--bf16-base` narrow the stored frozen weights, never the committed model:
  the commit patches the pristine f32 file. `--precision certified-bf16`
  permits faster, differently rounded frozen-weight products, and only with
  a numerics certificate — which SmolLM-135M's relaxed plan was refused at
  the default length on the docs corpus.
- **Shapes.** The batch is fixed at compile time and the dataset must
  match it; `--grad-accum G` sums `G` micro-batches per optimizer step.
- **Machines.** CPU GEMM tiles travel in the plan: the runtime's defaults,
  or this host's entry from the tuner's table (`--kernel-policy`); the package
  cross-compiles (set `CXX`). The CPU backend is the default and the
  bitwise reference; on Apple hosts `--backend metal|auto` trains on the
  GPU, bitwise run to run and within tolerance of the CPU. macOS and Linux
  are supported, Windows is not, and no iPhone or iPad run has been
  measured.
- **Speed.** The exact Metal step matches or beats compiled PyTorch MPS;
  the exact CPU step runs at 0.27–0.38× of compiled PyTorch CPU (Apple M5,
  on battery; [docs/benchmarks.md](docs/benchmarks.md)).
- **Integrity, not authenticity.** The seals and file hashes are FNV-1a
  family and nothing is keyed: they detect corruption, not forgery.
  Authenticate plans in your update transport.

## Glossary

One line per shared term; the linked document teaches it.

- **Adapter** — the trainable pair `A`, `B` that LoRA attaches to one frozen weight. ([compiler.md](docs/compiler.md))
- **Arena** — a plan's one block of working memory, laid out at compile time and allocated once. ([compiler.md](docs/compiler.md))
- **Attestation** — `numerics_certificate.attest`, one line tying a granted certificate to its plan; the package's `build.sh` checks it. ([formats.md](docs/formats.md))
- **Backend** — the executor: `cpu`, the reference, or `metal`. ([runtime.md](docs/runtime.md))
- **Certificate** — `numerics_certificate.json`: a relaxed plan measured against the exact one, granted or refused. ([formats.md](docs/formats.md))
- **Epilogue** — work done in a GEMM's write-back: a bias and activation, or on Metal a LoRA site's low-rank product. ([usage.md](docs/usage.md))
- **Exact, relaxed** — exact kernels reproduce a backend's own bits; *relaxed* (`--precision certified-bf16`) permits faster, differently rounded products, given a certificate. ([usage.md](docs/usage.md))
- **Gate** — commit only if the held-out loss strictly improved; otherwise exit 3, model untouched. ([runtime.md](docs/runtime.md))
- **GEMM** — general matrix multiply, `C = α·A@B`: most of a step's arithmetic. ([runtime.md](docs/runtime.md))
- **LoRA** — low-rank adaptation: learn `ΔW = (α/r)·A@B` beside a frozen `W`. ([compiler.md](docs/compiler.md))
- **Package** — what `--build` emits: the plan, the vendored runtime and a `build.sh`. ([usage.md](docs/usage.md))
- **Plan (`.seeu`)** — the compiled update: four programs, the arena layout, rodata and the emit table, sealed. ([formats.md](docs/formats.md))
- **Planes** — the core plane (dependency-free C++ that ships) and the Python plane (build-host tools), held to one statement of the formats by machine. ([tool/README.md](tool/README.md#the-seam-between-the-planes))
- **Programs** — *train*, *step* (the optimizer alone, under gradient accumulation), *eval* (for the gate) and *merge* (each adapter's Δ). ([runtime.md](docs/runtime.md))
- **Rodata** — the plan's read-only frozen weights and constants. ([compiler.md](docs/compiler.md))
- **Seal** — the plan's hash of itself, `PlanSelfHash`; it detects accident, not forgery. ([formats.md](docs/formats.md))
- **SIR** — the compiler's SSA intermediate representation. ([compiler.md](docs/compiler.md))
- **SMF, SDS, SEKP** — the model, dataset and checkpoint files. ([formats.md](docs/formats.md))
- **Source model** — the `.smf` a plan is compiled from and bound to by hash; the commit patches a copy. ([runtime.md](docs/runtime.md))
- **Tile** — a cache- or register-sized block: the CPU GEMM's tile geometry, Metal's 64×64 tiles, and tiled attention, which recomputes probabilities instead of caching them. ([compiler.md](docs/compiler.md))
- **Validator** — the load-time proof that every operand is in bounds and no write aliases another. ([runtime.md](docs/runtime.md))
- **VJP** — vector-Jacobian product: one op's backward rule. ([compiler.md](docs/compiler.md))
