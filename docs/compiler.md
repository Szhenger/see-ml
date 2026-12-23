# The SeeML Update Compiler

## What is a compiler, anyway?

Recall that a compiler is a program that translates a *source language* into a *target language* — classically, C into machine code. But nothing about that definition requires the source to be C. A compiler is really just a promise: give me something declarative, and I will hand you back something executable, having made every decision that could possibly be made early, so that nothing is left to chance later.

SeeML's compiler makes exactly that promise about *training a neural network*. Its source language is a frozen model (an `.smf` file) plus a configuration — "adapt this model with rank-8 LoRA, cross-entropy loss, AdamW, 1,000 steps." Its target language is a `.seeu` **update plan**: four flat streams of 64-byte instructions (train, evaluate, merge, and — under gradient accumulation — the optimizer step on its own), plus every constant and every byte of memory layout the job will ever need. The device that runs the plan doesn't plan anything. It just executes.

Why go to all this trouble? Because everything a compiler decides ahead of time is something that *cannot go wrong on the device*. A shape mismatch, an out-of-memory surprise, a difference between the graph you trained and the graph you evaluated — all become compile-time errors on your build machine instead of runtime failures in the field.

Here is the plan of attack, stage by stage:

```
SMF ingest ──▶ topology (verify, shape every value) ──▶ corpus ingest (--data)
           ──▶ feasibility gate (the accountant's step-0 bound)
           ──▶ forward SIR (+ frozen teacher) ──▶ loss grafting
           ──▶ phase A: attention tiling, LoRA graft, RoPE table, segment mask
           ──▶ primal snapshot (becomes the eval program)
           ──▶ phase B: autodiff, optimizer synthesis
           ──▶ merge program (Δ = (α/r)·A@B) ──▶ int8 / bf16 storage review
           ──▶ phase C: epilogue, addend and elementwise-chain fusion, DCE
           ──▶ arena binding (+ rodata layout) ──▶ rematerialization (when chosen)
           ──▶ lowering (train / step / eval / merge) ──▶ plan assembly ──▶ package
```

## How the code is organized

`compiler/` has a subsystem per role, each split into folders named for the discipline of the work inside; a folder's *façade header* is the only include consumers need. [compiler/README.md](../compiler/README.md) has the file map.

```
compiler/
  driver/        orchestrates the process, verifies every boundary
  frontend/      SMF bytes -> forward SIR
    ingressor/ accountant/ topology/ computation/ egressor/ tokenization/ operator/ representation/
  analysis/      forward SIR -> complete training program
    pass_manager algebra/ calculus/ statistics/ topology/ optimization/
  backend/       training program -> .seeu plan + native package
    architecture/ allocation/ selection/ assembly/ packaging/
  diagnostics/   error handling, partitioned by process
```

`source/` is deliberately *not* under `compiler/`: it holds what both halves of the product share (the SMF structs, the plan ABI, deterministic parallelism, hashing), which the compiler consumes but does not own.

## The frontend: from untrusted bytes to a verified graph

### Ingestion, or: never trust a file

The first thing the compiler touches is a file, and files can lie. A header can claim four billion tensors; an offset can point past the end; a length can be chosen so that `offset + length` overflows and wraps to something small. So `model_reader.cc` (`frontend/ingressor/`) reads SMF through a bounded `Reader` that checks every read against the file size, rejects duplicate tensor names, range-checks every op kind, and asks its questions in a form that *cannot* wrap: `data_offset > size || byte_size > size - data_offset`. It also proves where payloads *sit*: each on a 64-byte boundary, after the metadata, no two overlapping — two tensors sharing bytes would be committed twice. The file is mapped, not read (POSIX), and from 4 MiB of payload the copy is split across threads by bytes, not tensors, because one embedding table usually dominates.

Then `SweepWeights` refuses the first weight element that is not finite, by tensor and index — a NaN weight would poison every product it enters. Finally the loader fingerprints the file with `ContentHash64` (a parallel variant of FNV-1a). That hash is the model's *identity*: the plan carries it, and the device refuses to patch any file that doesn't match — a checksum before a software update.

### The feasibility gate: fail in one second, not one hour

A **batch** is the small group of training samples processed together in one step, its size fixed at compile time; **activations** are the intermediate outputs the network produces along the way, some of which the backward pass will need. Before any real work, the **accountant** (`frontend/accountant/resource_analyzer.cc`) computes a *lower bound* on what training must hold:

```
weights     = Σ bytes of every constant tensor some op reads     (at its stored width)
activations = Σ bytes of every forward value the backward reads  (+ the norms' row statistics)
deltas      = Σ K·M·4 bytes over the adapted weights              (the merged Δ, always f32)
caches      = attention's probability caches, or the tiled family's stats rows
```

and refuses any model whose bound exceeds the budget (`--memory-budget-mib`, by default the machine's physical RAM). Better to fail in one second on the build host than after an hour on the device — and if even a lower bound doesn't fit, nothing will.

**The step-0 bound counts what the backward reads, and nothing it does not.** A residual add, a bias add and a rotation read nothing of their forward (their adjoints are the incoming one, reduced or rotated), so their inputs die in the forward. The VJP rules below decide what *is* read, and `--targets` decides which products are adapted. Every counted value is alive when the backward begins — that is what makes the sum a lower bound. Weights count at their stored width (none for an adapter-only plan); a teacher, a frozen forward, is priced at its peak under the attention family the plan will run; activations that rematerialization would recompute are dropped where it may run. The report's `footprint_estimate` states the terms beside the exact `arena_bytes + plan_bytes`, and `TheEstimateNeverExceedsTheExactFootprint` pins their ratio at ≤ 1.

### SIR: the intermediate representation

Why do compilers bother with an *intermediate* representation at all? Why not translate input directly to output instructions?

Because an IR is the one data structure every stage can agree on. The parser produces it, autodiff rewrites it, the memory planner walks it, the lowerer consumes it — and each can be written, tested and verified against the IR's invariants alone, in blissful ignorance of the others. SeeML's IR is **SIR** (`frontend/representation/`, façade `sir.h`).

SIR is in **SSA form** — *static single assignment*: every value is defined exactly once and used any number of times. Think of a spreadsheet where each cell is computed once from earlier cells and never overwritten. That one rule buys a lot:

- A `Value` knows the `Operation` that defines it and keeps a **use-list** of every operation that reads it, so rewiring consumers is a walk over that list (`replaceAllUsesWith`).
- "Defined before used" becomes a checkable invariant rather than a hope.
- A value's *lifetime* — definition to last use — is a well-defined interval, exactly what the memory planner needs.

Dialect prefixes say which layer of the story you're in: `sc_mem.*` are storage declarations (frozen weights, trainable parameters), `sc_high.*` the differentiable forward ops, `sc_low.*` the synthesized adjoints, optimizer steps and merge kernels; `sc_ctrl.*` is reserved for control flow.

The invariant gate the whole compiler leans on is `Block::verify()`: no duplicate value ids; consistent parent-block pointers; every operand defined *before* its user; and — the paranoid one — every stored use-list equal, as a multiset, to the one you'd derive by scanning all operands, which catches the classic silent corruption where a rewrite updates one side of the def-use bookkeeping but not the other. A block is built by one thread, then read by many.

### Topology, then computation

**Topology** (`frontend/topology/sema.cc`) verifies the whole model and shapes every value before **computation** (`frontend/computation/parser.cc`) builds any SIR, so the accountant walks a verified model and the build is a mechanical translation. `sema::VerifyModel` asks the whole-graph questions first:

- **Is the op list topologically ordered?** SMF requires dependency order — like a course catalog where every prerequisite is listed before the course that needs it. The check is cheap: walk the ops keeping a set of names *bound so far*; consuming a name not yet bound but produced later is a use-before-produce error. O(tensors + ops).
- **Does any op redefine a name?** (SSA's "assigned once," enforced at the source.)
- **Is the declared output produced by some op?**
- **Is the input one the compiler can bind, and is every constant the size its dims say?** The input is token ids, `[-1]`, or feature rows, `[-1, width]`: the dynamic leading dim is what the compiler binds to the compiled batch, and any other rank or a static leading dim is refused rather than read by its last dim alone. A constant's declared byte size, its payload and its dims must agree. The reader holds a file to that; a model built in memory reaches the compiler through this check alone.

Then the per-op *shape semantics* — the type checking of this little language. `MatMul(x, W)` demands `x:[N,K] @ W:[K,M] → [N,M]`; `AddBias` a rank-1 bias matching the last dimension; `Mul` identical shapes; `LayerNorm(x, γ, β)` γ and β matching the last dimension — and LayerNorm gets two extra results, the per-row `.mean` and `.rstd`, because the backward wants statistics the forward already computed: a few bytes per row instead of recomputation. The result, a `Topology`, is the shape of every value; `BuildForward` recomputes none.

What no single model can answer, `sema::VerifyCrossInputs` checks once both are verified: the output rows must be the compiled batch; a token model takes no MSE loss (its labels are classes); every `--targets` filter must name some tensor (a typo is refused here); no student name may start with `t::`, the teacher's namespace; and a teacher must share the input kind and width, a sequential student's seq_len, and the output shape. The parser then emits each SMF op directly (the typed constructors of `operator/`, `OpBuilder`, are used only by tests), and `value_resolver.cc` materializes each frozen weight on first reference as an `sc_mem.weight` carrying its file offset — a breadcrumb that survives to the emit table, telling the device *which bytes of the original file* to patch.

**Distillation** trains the student to imitate a *teacher* model's output probabilities instead of (or alongside) hard labels. Why is that better than the label? The label says "cat." The teacher says "cat 0.90, dog 0.09, car 0.0001" — it also says a cat looks far more like a dog than a car. That weighting of the wrong answers is the teacher's "dark knowledge," and dividing both models' logits by a temperature `T > 1` softens the distributions to expose more of it. The teacher's graph is built by the same `BuildForward` with every value id prefixed `t::`, sharing the student's input; the prefix is how LoRA, autodiff and quantization recognize it and leave it alone.

**Context distillation** (`--loss ctx-kl`) is distillation with one twist: the teacher is *the same model*, reading each record behind a **context** — a system prompt, a manual, a set of facts — that the student never sees. Train the student to answer as the teacher does, and the context's effect moves out of the prompt and into the adapter: the model behaves as if it had read the context, with none of it in the window. Here the teacher cannot ride in the plan. Its input is not the student's (the context stands in front of every record), and running it on the device would cost the long forward the method exists to remove. So the teacher runs **offline, once**, on the build host (`tool/distill_corpus.py`), and what it said is stored in the corpus beside the tokens.

What it said, exactly, is a probability for every vocabulary entry at every position — far too much to store. The corpus keeps each position's `k` most probable next tokens `i₁..i_k` with their probabilities `p₁..p_k`, and one number for all the rest, `r = 1 − Σ pⱼ` (SDS v4, [formats.md](formats.md)). The objective is the KL divergence between the two distributions *as seen through those k + 1 buckets*. With the student's `q = softmax(z/T)` and its own mass on the rest bucket, `q_R = Σ_{c ∉ top-k} q_c`:

```
L = T² · mean over positions of  [ Σⱼ pⱼ·(log pⱼ − log q_{iⱼ})  +  r·(log r − log q_R) ]
```

Three facts make this the right thing to minimize. It is a true divergence — non-negative, zero exactly when the student puts `pⱼ` on each kept token and `r` on the rest. It never exceeds the dense KL it stands in for (merging outcomes can only lose information), and the gap is `r` times the divergence *inside* the rest bucket — small precisely where the teacher is confident. And at `k = C`, `r = 0` it *is* the dense KL. The student is not told how to spread the rest mass among the tokens the teacher did not name; it is told how much to put there in total.

The gradient has the shape every softmax loss has, prediction minus target:

```
dL/dz_c = (T/N) · (q_c − p*_c)      p*_c = pⱼ           for c = iⱼ, a kept token
                                    p*_c = r·q_c / q_R   otherwise
```

On a kept token the target is the teacher's probability. On the rest, the target is the student's *own* distribution, rescaled so the bucket holds `r`: within the bucket the student is pushed nowhere, only the bucket's total is corrected. The targets sum to one, so the gradient sums to zero along each row, as a softmax gradient must. `--loss xent+ctx-kl` mixes this with the next-token cross-entropy, `(1 − w)·xent + w·L` (`--distill-weight`).

The compiler takes `k` and `T` from the corpus `--data` names — they decide the staged block's layout, so the plan and the corpus cannot disagree — and refuses what could not train ([usage.md](usage.md), "Context distillation"). The label slot becomes the **soft block** (`label_kind` 3), sized for a batch; the plan is v28.

Three numerical decisions are part of the contract ([runtime.md](runtime.md) has the kernels). `q_R` is a *sum over the complement*, never `1 − Σ q_{iⱼ}`: when the student agrees with a confident teacher the top-k holds nearly all the mass, and the subtraction would leave rounding noise where the rest mass should be — in a term that is then divided by. `log q_{iⱼ}` is taken from the logits (`z/T − logsumexp`), not from the stored probability, so a kept token the student has all but ruled out (`q` underflowed to zero in f32) still scores its true, finite, large loss and pulls back. And a rest bucket too small for f32 is taken in the **log domain**. Below a rest mass of 2⁻⁸⁰ (`kCtxKlRestFloor`), `log q_R` is the rest's own log-sum-exp less the row's, finite at any distance below the row's maximum, and the row's rest classes are stored in their true proportions at a mass of 2⁻⁸¹, which f32 holds on every backend. The backward reads only what was stored, so it divides by a normal float; the substitution, and the rest classes too small to store at that mass, move no gradient entry by more than `(2⁻⁸⁰ + r·C·2⁻⁴⁵)·T/N` — 2⁻²⁶ of `r` at half a million classes, below f32's own rounding. Above the floor every bit is what the plain sum gives. So the loss and its gradient are finite wherever the logits are: only a rest of `−∞` logits against a teacher that put mass there scores `+∞`, and the engine stops the update at it with nothing committed.

So a run trains at any temperature, and each end of the range asks for something different. `T` divides both models' logits. Large `T` flattens both distributions until the loss compares the logits themselves, on the kept tokens and on the rest as one bucket; as `T → 0` both sharpen until it compares only which token each ranks first, and where they agree the gradient vanishes. (That limit is not supervised fine-tuning on the teacher's greedy answers: there the target is one-hot but the student still answers at `T = 1`.) One caution when comparing temperatures: the scale `T²` leaves the gradient proportional to `T·(q − p*)`. Under SGD a colder run at the same learning rate therefore takes smaller steps too. AdamW divides the gradient's size back out, but for its epsilon; a global clip threshold, and the balance against the cross-entropy in `xent+ctx-kl`, still see it.

**At hot temperatures, do not trust the printed loss.** It is `T²` times a divergence that shrinks as `1/T²`, so what f32 rounds off the stored teacher, some 10⁻⁷ of a row's mass, comes back multiplied by `T²`. At `T = 30` a row's loss is off by a few percent, at `T = 100` by more than half, and past `T = 300` even a held-out set's mean can move the wrong way — and the gate reads that number. The gradient is a difference of probabilities, not of their logarithms' sums, and stays good (3·10⁻⁵ of its largest entry at `T = 1000`). Above about `T = 30`, judge a run on another yardstick.

### The data path: the corpus is an input too

The frontend's second input ([`frontend/tokenization/`](../compiler/frontend/tokenization/README.md)) is the training data. A v7 model carries its **tokenizer section** — byte-level BPE with the GPT-2 split pattern ([formats.md](formats.md)) — so with `--data` the compiler runs the pipeline itself: raw text (`.txt`, one document; `.jsonl`, one `{"text": ...}` per line) is sanitized, deduplicated, encoded, joined by the document separator (the EOS, or `<|endoftext|>` when the EOS is the ChatML turn end `<|im_end|>`) and cut into `S + 1` windows (never padded: every position is a loss target), then written beside the plan as canonical SDS. A pre-tokenized `.sds` is held to the model instead: its tokenizer identity, its record width, and every id below the narrowest embedding table the plan gathers from (the student's or, under distillation, the teacher's) and below the head's width when the labels are next tokens — the bound the device will enforce, held here so no corpus is pinned that every run would refuse. Either way the plan is **pinned** to the corpus by `ContentHash64` (`corpus_hash`, `kDataFlagCorpusPinned`, plan v22) and the device refuses any other file: the records the accountant counted are the records that train.

## The analysis phase: deriving the training program

This is the heart of the compiler, and its most mathematical part (façade: `update_passes.h`). We take the passes in the order the driver runs them.

### The pass manager: trust, but re-verify

A **pass** is a named graph-to-graph transformation. `PassManager` runs them in order and, after *every* pass, re-runs `Block::verify()`. Why so paranoid? Attribution: if a pass corrupts the graph, the error names *that pass*, at the moment of the crime — not some innocent later stage that tripped over the wreckage. It also times every pass, into the compile report's `"passes"` array. Phase C's dead-code elimination marks whole dead chains, then removes them in one compaction (`Block::removeOps`) rather than one quadratic removal at a time. `--dump-sir out.txt` writes the IR without changing a byte of the plan.

### LoRA grafting: the linear algebra of small updates

Now for the idea that makes on-device training feasible at all. Suppose a frozen weight `W` is `[K, M]` — say 1024×1024, a million parameters. Fine-tuning `W` directly means a million gradients plus (for AdamW) two million optimizer-state floats. On a phone, that's the whole budget gone.

**LoRA** (Low-Rank Adaptation) observes that the *change* you need is usually far simpler than the weight — it has low *rank*. Rank measures how much genuinely independent information a matrix carries: a spreadsheet with a thousand columns, each a blend of the same eight underlying columns, has rank 8 however wide it looks. And here's the key fact, checkable with dimensions alone: a `[K, r]` matrix times an `[r, M]` matrix can never have rank above `r` — so any rank-r change can be *stored* as two skinny factors. Instead of a full ΔW, learn:

```
A: [K, r]      B: [r, M]      with r ≪ K, M   (default r = 8)
ΔW = (α/r) · A @ B
```

Count the parameters: `r·(K + M)` instead of `K·M`. For 1024×1024 at r = 8, that's 16,384 instead of 1,048,576 — a **64× reduction** — and `W` never needs a gradient. The scale `α/r` (defaults α = 16, r = 8, so 2.0) decouples learning-rate tuning from the choice of rank; `--lora-scaling alpha_over_sqrt_r` swaps in rank-stabilized LoRA's `α/√r` (read `α/r` below as whichever scale is chosen).

`LoraGrafter` (`analysis/algebra/`) applies this to every eligible site — an `sc_high.matmul` whose weight operand is a frozen student `sc_mem.weight` — narrowed by `--targets` substring match; every filter must then match at least one weight LoRA can adapt, or the compile fails and says which rule each named weight failed. Where the graph computed `C = X @ W`, it splices in

```
t  = X @ A              [N, r]     ← project down to rank r
C' = C + (α/r)·(t @ B)  [N, M]     ← project back up, scaled by the GEMM's own alpha
```

and every former consumer of `C` now reads `C'`. Note the order: `(X@A)@B` costs `O(N·r·(K+M))`, while forming `A@B` first would cost `O(K·r·M)` and build a full-size matrix — the whole point is never to form ΔW during training.

The scale is the `t@B` matmul's own alpha (the instruction's `imm` word, plan v19), not an instruction of its own — which would be an extra pass over an `[N, M]` activation, forward and backward — and autodiff carries it onto the adjoint products: `dB = (α/r)·(tᵀ @ dC)`, `dt = (α/r)·(dC @ Bᵀ)`. The CPU applies alpha exactly where a separate scale would have, so its bits are the same for every `α/r`; Metal applies it to the finished product, the same floats when `α/r` is a power of two (the default is).

Initialization is where the elegance shows. `A` is Gaussian with standard deviation `1/√K` (seeded per adapter as `seed + adapter_index`, or under `--lora-streams independent` as a mix of the two, so that another seed is another set of matrices and not this one moved a site along); `B` is **zeros**. So `ΔW = 0` at step 0 and the grafted model is *bit-identical* to the original: training can only move away from a known-good start. (`1/√K` is the variance-preserving choice: a dot product of K terms of variance 1/K has variance about 1.)

One subtlety: a weight *tied* across several matmuls gets **one** adapter pair. Per-site pairs would train fine and commit wrongly — the file holds one `W`, so commit would write `W + ΣΔᵢ`, every site inheriting every other's correction. With a shared pair, autodiff sums its gradient across sites, and the committed weight is exactly the function that was trained and gated (the merge builder refuses a duplicate emit target). A weight read any other way than as a MatMul's right operand — an embedding table doubling as the LM head — is not adapted, with a note: committing `W + Δ` would silently change the other reader.

### Automatic differentiation: the chain rule, run in reverse, by a compiler

Here is the pass that earns the word "calculus" in its folder name. Training needs gradients — the direction in which each trainable parameter should move to reduce the loss. Frameworks like PyTorch compute these by taping operations at runtime. SeeML cannot afford a tape (the device executes a *fixed* instruction stream), so `TrainableAutodiff` (`analysis/calculus/autodiff.cc`) does something more interesting: it **synthesizes the backward pass as more SIR**, at compile time. Differentiation becomes a graph rewrite.

First, the math. Recall the chain rule: if `L = f(g(h(x)))`, then `dL/dx = f′·g′·h′`. For a network, `L` is a scalar loss and the object of interest is `∂L/∂v` for every value `v` — the **adjoint** of `v`. Reverse-mode autodiff starts from `∂L/∂L = 1` and walks the graph *backward*, applying to each op a **VJP** (vector-Jacobian product) rule that turns its output's adjoint into contributions for its inputs. (The *Jacobian* is the matrix of every partial derivative of an op's outputs with respect to its inputs; a VJP multiplies through it without building it.) One forward and one backward pass give *every* parameter's gradient, however many there are — why reverse mode powers all of deep learning.

The implementation reads exactly like that description:

1. **Mark what needs gradients.** Seed a set with the trainables (the LoRA A's and B's) and sweep forward: an op with a marked operand marks its results. Everything outside — the frozen base, the teacher — generates **zero backward compute**: the compile-time `requires_grad`, and why adapting a model is so much cheaper than training one. (An unmarked loss is a nonsense configuration, and the pass says so.)
2. **Seed.** Emit `fill(1.0)` as the loss's adjoint.
3. **Sweep backward.** Reverse SSA order visits every consumer before its producer. Skip storage, dead and frozen ops; apply each op's rule from a registry. A live adjoint with no rule is a hard error — "no VJP rule for …" — never a silent zero.
4. **Accumulate on fan-out.** A value feeding two consumers receives two contributions, and the multivariate chain rule says *add them*: each later one splices in an `sc_high.add`.

Some vocabulary for the loss rows. **Logits** are a classifier's raw scores; **softmax** turns them into probabilities (exponentiate, normalize — [runtime.md](runtime.md) shows how to do it without overflow); `onehot(y)` is 1 at the correct class, 0 elsewhere. **Cross-entropy** scores a prediction as `−log p(correct class)`: nearly free when confidently right, ruinous when confidently wrong — exactly the incentive a loss should create. **mse** is mean squared error; **KL** divergence measures how far one distribution strays from another (zero exactly when they agree); `σ` is the sigmoid `1/(1+e⁻ˣ)`. The rules worth knowing by heart:

| Forward | Backward (the VJP) | Emitted as |
|---|---|---|
| `C = X @ W` | `dX = dC @ Wᵀ`, `dW = Xᵀ @ dC` | `sc_low.matmul_nt`, `sc_low.matmul_tn` |
| `C = A + B` | `dA = dC`, `dB = dC` | (adjoint reused) |
| `Y = X + b` (bias) | `dX = dY`, `db = Σ_rows dY` | `sc_low.reduce_rows` |
| `Y = relu(X)` | `dX = (X ≤ 0) ? 0 : dY`, per element (a NaN `X` passes `dY`) | `sc_low.relu_grad` |
| `Y = gelu(X)` | `dX = dY ⊙ gelu′(X)` (same tanh approximation as forward) | `sc_low.gelu_grad` |
| `Y = silu(X)` | `dX = dY ⊙ (σ(X)·(1 + X·(1 − σ(X))))` | `sc_low.silu_grad` |
| `C = X ⊙ Y` | `dX = dC ⊙ Y`, `dY = dC ⊙ X` | `sc_low.mul` |
| `Y = LN(X; γ, β)` | `dX` from cached mean/rstd (γ, β frozen by design) | `sc_low.layer_norm_grad` |
| `loss = xent(logits, y)` | `dlogits = seed·(softmax(logits) − onehot(y))/N` | `sc_low.softmax_xent_grad` |
| `loss = mse(p, t)` | `dp = seed·2(p − t)/count` | `sc_low.mse_grad` |
| `loss = T²·KL(teacher ∥ student)` | `dlogits = seed·T·(p_s − p_t)/N` | `sc_low.kl_grad` |
| `loss = T²·KL_{k+1 buckets}(teacher ∥ student)` | `dlogits = seed·T·(q − p*)/N` (above) | `sc_low.ctx_kl_grad` |

Two remarks. The softmax-cross-entropy gradient `probs − onehot` is one of the loveliest results in the field — the messy derivative of a log of a softmax collapses into a subtraction — and it's why the forward keeps its probabilities. And the matmul rules explain the runtime's GEMM variants: training needs `NT` (`dC @ Wᵀ`) and `TN` (`Xᵀ @ dC`) as first-class citizens, not just `NN`. (The `T²` keeps the soft-target gradient commensurate with a hard-label term at any temperature.)

Each backward rule is the exact derivative of *its own forward's expression* — the GELU backward differentiates the tanh approximation the forward uses, not the erf GELU. That discipline is what makes finite-difference gradient checking meaningful. And the pass ends by checking that every trainable *received* a gradient: an adapter the loss can't see is a configuration bug.

**Attention has two VJP rules.** The cached rule keeps the probability matrix `P` `[B·H·S, S]` from forward to backward and materializes `dP` and `dS` at that size — quadratic in sequence length, the sequence-length ceiling on a device. The tiled rule (plan v15) keeps four floats per query row (the score max, the inverse softmax denominator, the backward rowsum `δ`, the row's document start under a segment mask) and recomputes the probabilities it needs in three passes: `dQ = (P∘(dP − δ))K/√d` (which writes `δ`), then `dK` and `dV`. Both evaluate the same expressions in the same order, so they compute *identical bits*: the choice trades time for memory alone ([benchmarks.md](benchmarks.md) measures the trade). `AttentionTiling` (`analysis/statistics/`) makes it before the primal snapshot, so evaluation runs the same family. `--attention auto` keeps the caches while they fit `--attention-cache-budget-mib` (256 by default) and, given `--memory-budget-mib`, the step-0 footprint fits with them — never the compiling host's memory: a choice that changes the plan's bytes depends on the plan's inputs alone. (The memory gate still refuses what the host cannot hold, and says when `--attention tiled` would fit.)

A LoRA site's sums — `C + (α/r)·t@B` forward, `dX = dC@Wᵀ + dt@Aᵀ` backward — are activation-sized adds whose second operand is a rank-r GEMM with no other reader. After autodiff, `GemmAddendFuser` (`analysis/algebra/`) folds that shape (a plain f32 GEMM, one reader) into the add, lowered as the GEMM with `kFlagGemmAddend` (plan v14): `C = D + A@B`, the addend applied to each cell while it is still in cache. Each element is `d + s` over the complete dot product — the two instructions' own expression — so the fold never changes a bit (`--no-fuse-addend` compiles the unfolded program).

### Optimizer synthesis: the update step is just more instructions

A training step isn't finished when gradients exist; the parameters must move. `OptimizerSynthesizer` (`analysis/optimization/optimizer.cc`) appends that movement as ordinary SIR, so *one execution of the program is one complete training step*.

**Gradient accumulation** (`--grad-accum G`, plan v9) splits that shape in two. The plan compiles at the *micro-batch* `b`, so activation memory scales with `b`, while the effective batch is `b·G`. Autodiff seeds `dL/dL = 1/G` (each micro-batch loss is a mean over its rows, so `G` folded gradients sum to the mean over `b·G`). Each parameter gets a persistent accumulator, `p.grad_acc`; `sc_low.accumulate` ends the **grad program**, and the clip, the step and `sc_low.zero(acc)` form the **step program**, which the runtime runs after every `G` grad executions. With `G = 1` there is no step program.

For each (parameter, gradient) pair — sorted by id, so emission order is deterministic — it appends:

- **Clipping**, if `--clip-norm` > 0: `g ← g · min(1, max_norm/‖g‖₂)`, where `‖g‖₂` is the *L2 norm*, the square root of the sum of squares. One pathological batch must not blow up the parameters — or poison AdamW's moments, which have a long memory. By default the clip is per tensor and *rides the step*: the step instruction carries the threshold and consumes the clipped gradient (`--no-fuse-clip` emits a separate `sc_low.clip_norm` instead). `--clip-mode global` measures one norm over *all* trainable gradients: `sc_low.sqnorm_accum` sums every gradient's squares into one float, then `sc_low.clip_global` scales each gradient by the one factor it implies.
- **The step.** **SGD** (*stochastic gradient descent*, the plainest nudge) is one op: `p ← p − lr·(g + λ·p)`, with λ the weight decay. **AdamW** declares two persistent, checkpointed state tensors per parameter, `p.adam_m` and `p.adam_v` (one byte per value plus block scales under `--moments int8`), and emits `sc_low.adamw_step(p, g, m, v)`, which the runtime executes as:

```
m ← β₁·m + (1−β₁)·g                 (first moment: a running mean of gradients)
v ← β₂·v + (1−β₂)·g²                (second moment: a running mean of squares)
m̂ = m / (1 − β₁ᵗ)                   (bias correction: early on, m and v are
v̂ = v / (1 − β₂ᵗ)                    biased toward their zero init; divide it out)
p ← p − lr·( m̂/(√v̂ + ε) + λ·p )     (adaptive step + decoupled weight decay)
```

with defaults `lr = 2·10⁻³, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, λ = 0.01`, and `t` the 1-indexed step. `lr`, the **learning rate**, is the base step size — the most consequential knob in training — and by default follows a cosine schedule with warm-up. The `√v̂` denominator gives each parameter its own effective step size, and the *decoupled* weight decay — added to the update, not folded into the gradient — is what distinguishes AdamW from Adam.

Note what the synthesizer does *not* bake in: the **hyperparameters** (the knobs *you* choose, as distinct from the parameters training learns). Learning rate, betas, epsilon, weight decay and the schedule travel in the plan *header*, read by the runtime at dispatch; only what changes the program's *structure* — which optimizer, which clip instructions exist — lives in the stream. One source of truth per fact.

### The merge program: materializing Δ

Training moves A and B; it never touches W. So how does the update reach the model file? A tiny program built by `MergeBuilder` (`analysis/algebra/`): per adapter, `fill(Δ, 0)` then one `sc_low.gemm_acc` computing `Δ += (α/r)·A@B` — the *one* place `A@B` is materialized at full size. The device runs it once, after training and the improvement gate, and the commit adds each Δ onto the pristine f32 weights of the source file. (Keep "pristine weights" in mind.)

### Quantization review: shrinking the frozen base to int8

The frozen weights dominate the plan's size, and during training they are only ever *read* — by matmuls. Can we store them smaller? `--quantize-base` says yes, carefully, as **per-column symmetric int8** (plan v17). For `W [K, M]`, each output column `m` gets its own scale:

```
scale[m] = max_k |W[k, m]| / 127     (1.0 for an all-zero column)
q[k, m]  = clamp(round(W[k, m] / scale[m]), −127, +127)     stored as int8
```

Two stages do it. `SelectQuantizedWeights` (`analysis/statistics/quantization.cc`) decides *which* tensors qualify: the eligibility rule below, and a whole-tensor max-abs sweep that leaves out a tensor with a non-finite element or a subnormal scale. The binder (`ColumnScales`, `backend/allocation/arena_binder.cc`) computes the column scales, and `PackRodata` writes the levels with the scales after them, which the GEMM reads (`kFlagQ8ColScale`). Why per column? LLM projections carry a few outlier columns many times the bulk, and one scale for the whole tensor lets them set the step for every column, collapsing the bulk to a handful of levels. Each float becomes one byte, 4× smaller, and dequantization rides the widening the kernels do anyway. Why 127 and not 128? `[−127, +127]` keeps zero exact and the two directions balanced; the extra −128 slot isn't worth breaking that symmetry. Both sweeps are chunked reductions (65,536 elements per chunk) combined in fixed chunk order, so the scales never depend on the thread count.

**Eligibility is strict:** *every* user of the tensor must be a matmul reading it as the weight. One other use disqualifies it — that consumer would need floats, and there's nowhere to put them. Adapters, gradients and activations stay f32; quantizing what you're *training* would be a different, lossier design. The teacher is never narrowed: it is the target the student is scored against.

**bf16 storage** (`--bf16-base`) is the same review with gentler rounding: each eligible weight's f32 bits rounded to nearest-even at 16 bits (bfloat16 keeps float32's exponent, so no range condition), and the widening GEMMs (`kGemmNNBF16`, `kGemmNTBF16`, plan v10) put the bits back in the high half of an f32. Widening is exact, so a bf16 GEMM is bit-for-bit the f32 GEMM over the rounded matrix. Compute stays f32; the two storages are mutually exclusive. Int8 buys 4× at some outlier sensitivity, bf16 2× at a relative rounding of at most 2⁻⁸ (8 significant bits, round to nearest).

And the punchline: the emit table maps each **delta** onto the *original file's f32 bytes*. Commit computes `W′ = W + Δ` from the pristine weights, so quantization error affects training slightly but is **never baked into the committed model**. You ship the exact model you started with, plus exactly what was learned. That is also what the gate scores: a plan compiled from a model file lowers its *eval* program against the f32 weights, read from the source file at run time, so every evaluation measures `W_f32 + Δ`, not `W_q + Δ`. (`--validation-scores plan` keeps evaluation on the narrow copies, a proxy for a device that cannot hold the file beside the arena; the report's `validation_scores` says which.)

## The backend: from program to plan

### Arena binding: memory planning as a compile-time problem

What does `malloc` cost you on a device? Not just cycles — *unpredictability*: fragmentation, allocation failure at step 900 of 1,000. SeeML compiles memory away: `arena_binder.cc` (`backend/allocation/`) gives every tensor a fixed byte offset in one **arena**, sized at compile time, allocated once on the device:

```
[ PERSISTENT | IO | TRANSIENT ]
```

- **PERSISTENT**, at offset 0, holds what survives across steps and is checkpointed — the LoRA A's and B's and optimizer state — so a checkpoint is literally "the first `persistent_size` bytes of the arena."
- **IO** holds the input and label slots the feeder writes.
- **TRANSIENT** holds everything else — activations, adjoints, temporaries — and here the interesting algorithm lives.

The frozen weights are *not* in the arena: they're packed into a read-only section of the plan, **rodata**, in a separate address space. Mutable and immutable bytes never share a segment, and the validator exploits that.

The transient problem should ring a bell if you've seen register allocation: many values, one pool, and values whose lifetimes don't overlap can share bytes. SSA gives every value a **liveness interval**, from its definition to its last reader, so the binder can:

1. Walk the block once, numbering ops with a tick counter, recording each transient value's `[birth, last_use]`.
2. Bind the **pinned** values — read outside the program: the loss slot, the parameter gradients — first, back to back, so a tiny slot never lands in (and splits) a huge freed hole.
3. Sort the remaining intervals by start — a *stable* sort, so ties keep discovery order and the offsets (hence the plan hash) are the same on every standard library.
4. Linear-scan with **first-fit**: expire the allocations whose lifetimes ended, take the first gap large enough in address order, else extend past the end.

Think of a hotel front desk: guests with known check-in and check-out ticks, rooms reused the moment a guest leaves. The high-water mark *is* the transient segment's size, a compile-time constant in the report (`persistent_bytes`, `io_bytes`, `transient_bytes`). Everything is 64-byte aligned (`AlignUp(v) = (v + 63) & ~63`), one cache line.

The merge program shares the arena with one twist: its deltas sit *above* the training high-water mark. The engine permits Train → Merge → **Evaluate** → Commit, and evaluation reuses transient memory freely; above the mark, no evaluation can scribble over a delta, by construction.

**Rematerialization** — recompute instead of store. Most of a decoder's arena is transient because every activation the backward reads stays resident across the *whole* forward. `Rematerializer` (`analysis/calculus/`) re-emits a cheap forward op — a norm, an activation function, elementwise arithmetic, a folded chain, the embedding gather; never a GEMM, attention or a loss — just before the first backward instruction that reads it, and points the backward at the copy, which computes the original's bits; the original now dies in the forward. Recomputing keeps the op's own inputs alive longer, so it happens only where the bytes freed exceed the bytes newly kept (on a decoder: the RMSNorm outputs and SwiGLU activations, not the RoPE outputs). Then the transient segment alone is rescanned (`RebindTransients`) and the deltas re-pinned. `--remat auto` (the default) runs it only when the plain plan would fail a configured `--memory-budget-mib`, never the host's memory; `on` forces it, `off` never runs it. The report's `remat: {policy, applied, recomputed_values, bytes_saved}` records the measured saving.

**The adapter-only plan** (`--adapter-only`, plan v21) carries no frozen weights: every `sc_mem.weight` becomes a *source ref* into the model file the plan is bound to by hash. It needs a model loaded from a file, the f32 base (no `--quantize-base` or `--bf16-base`) and exact arithmetic; the driver refuses other combinations by name. Same f32 bits, same results (`AnAdapterOnlyPlanTrainsThePlainPlansBits`).

### Instruction lowering: designing an ISA for training

`instruction_lowering.cc` (`backend/selection/`) turns each SIR op into exactly one `UpdateInstruction`, a fixed **64-byte** record — one cache line, not a coincidence:

```
u16 opcode | u16 flags | u32 imm | u64 in[4] | u64 out[3]
```

`imm` is an opcode-defined immediate — a norm's epsilon, a GEMM's alpha — and zero on every other opcode. The set has 61 opcodes, among them the GEMM variants (`NN`, `NT`, `TN`, accumulating `NN`, two int8 and two bf16 forms); `source/plan/instruction.h` enumerates them and [formats.md](formats.md) walks the encoding.

The addressing scheme is worth savoring. A tensor reference is one 64-bit word: **bit 63 selects the address space** (0 = mutable arena, 1 = read-only rodata), bit 62 marks the source model file — read by the eval program of a narrow-base plan (v17) and by every program of an adapter-only plan (v21) — and the bits below are a byte offset. That's the entire memory model: flat spaces and an offset. No pointers, no relocation, and one branchless test tells the validator which bounds to check. Scalars ride bit-cast in `imm` or a spare operand slot; dimensions pack into `out[]` (a GEMM carries M, N, K; LayerNorm `(N << 32) | D`).

### Precision: the relaxed family is a permission the compiler grants

Everything the compiler emits is exact by default. `--precision certified-bf16` (plan v18) sets `kFlagRelaxed` on the training program's frozen-weight GEMMs — `kGemmNN`, `kGemmNT` and their int8 and bf16 forms whose B operand is rodata — and (v20) on its tiled attention instructions, the segment-masked forward (`kAttnFwdTiledSeg`) included. Nothing else: adapter products, cached attention, norms, losses and the optimizer stay exact, and the eval program carries no flag, so the gate scores what ships in reference arithmetic. The flag is a *permission* — the exact kernel is always legal — bounded by a numerics certificate bound to the plan's hash (`numerics_certificate.json`, from `tool/certify_numerics.py`): `tool/pack_update.py` refuses to package a relaxed plan without one, the compiler refuses `--build` for one, and the emitted `build.sh` will not compile unless an attestation matches its own plan bytes. Both are unkeyed — a guard against accident, not an adversary ([formats.md](formats.md)). The report carries `precision`, `relaxed_gemms` and `relaxed_attention`.

### Host architecture and GEMM tiling: respecting the memory hierarchy

Recall the memory hierarchy: registers in a cycle, L1 in a few, L2 in a dozen or two, DRAM in hundreds. A naive triple-loop matmul thrashes: by the time you need a row again, the cache has evicted it. The fix, from the BLIS/GotoBLAS line of work, is **blocking**: choose tile sizes so the pieces you reuse most *stay* close to the core.

`DetectHostArch` (`backend/architecture/`) first learns the machine. The ISA, SIMD width (*single instruction, multiple data* — floats per vector register) and FMA support (*fused multiply-add*) are compile-time facts, since host = target for this ahead-of-time compiler; cache sizes, cores and line size are runtime probes (`sysctlbyname` on Apple, `sysconf` elsewhere). Probes can fail, so detection **never hard-fails**: it warns and assumes 32 KiB L1 and 512 KiB L2. Contract violations — a tiling that lies about the caches — are hard errors.

`SuggestGemmTiling` then derives `{mc, kc, nc}` as a *pure function* of that description:

```
panel = min(L1/2 ÷ 4 bytes, 8192 floats)     the runtime's packed B panel (kDefaultGemmPanelFloats)
nc    = largest power of two ≤ √(2·panel)     the vectorized sweep: a LONG unit-stride loop
kc    = fit(panel ÷ nc)                       the rest of the panel, a multiple of the k-quad
mc    = fit(L2/2 ÷ kc)                        the band of A rows a task sweeps the panel across
```

where `fit` rounds down to a SIMD-width multiple. This is the geometry of the kernel that exists ([runtime.md](runtime.md)): each `kc × nc` tile of B is packed once into an L1-resident panel and swept by a four-row register block of C, so the panel must fit in half of L1, the sweep wants to be long, and `kc` must not be starved. On a 64 KiB L1 the model says 64 × 128, where the runtime's defaults (64 × 256) land after the panel clamp (one constant in `source/plan/schema.h`, read by both planes). `ValidateGemmTiling` holds an outside tiling to the contract: nonzero, SIMD-multiple, and `kc·nc·4 ≤ L1/2`, `mc·kc·4 ≤ L2/2` when the cache sizes are trustworthy.

The lesson behind the model: a cost model must describe the kernel that actually exists (an earlier one derived `nc` as a microkernel's *register* width, which the runtime read as its *cache* tile). So the analytic tiling is a **hypothesis**, not a decision — one candidate in the offline tuner's sweep, measured rather than trusted.

### The kernel policy: measured offline, decided at compile time

Measurements beat models, but a measurement made *inside* the compiler is one it cannot reproduce or explain. So **the compiler never measures.** `tool/autotune.py` tunes offline on the build host; the compiler consumes one decided fact per host: the CPU GEMM **tile geometry**, the K panel and the N sweep width (`runtime/executor/kernel_policy.h`). It is *only* a throughput knob. The N tile picks traversal order, not reduction grouping, and a K tile that is a multiple of 4 keeps the kernel's 4-wide unroll groups aligned, so every geometry the kernels accept computes **bit-identical** results (`kernels_test` and `update_engine_test` prove it), so a table can choose among them without touching determinism.

The tuner times each geometry with `seeml-bench`, round-robin so thermal drift lands on all alike, scores each by the geometric mean of its speed relative to the kernel defaults over every fixture and thread count (no fixture outvotes another by being larger), and adopts a winner only if it beats the defaults by a margin (`--min-gain`, 3 % by default). Its table is keyed on `HostKey` (`backend/architecture/host_arch.h`: ISA, CPU model, physical cores, L1d and L2 bytes, SIMD width) — everything that changes the fastest tiling, nothing else — computed by one function on both planes, so they cannot disagree about who a host is. The compiler's side, `kernel_policy_table.cc`, is a strict JSON reader (a reader that guesses misreads) resolving three sources in order: `--gemm-tiles K,N` (explicit; the table is then not read at all), `--kernel-policy table.json` (this host's entry, or `--target-host KEY`'s when cross-compiling), else the defaults. A table with no entry for the host is a note and the defaults; a table that cannot be read or parsed, or names a geometry the kernels reject, is a hard error, because a bad policy silently costs every training step. The decision goes into the **plan** — header fields `gemm_tile_k` and `gemm_tile_n` (v11; zero means the runtime's default) — where the runtime's load contract proves it and `seeml-seeu-dump` shows it.

### Emission: the plan, and a package that builds anywhere

`backend/assembly/plan_assembly.cc` assembles the plan: header, instruction streams, rodata, the persistent segment's initial image (zeros, except that each `randn` element is a pure function of its seed and index — splitmix64 into Box–Muller — the same bits at any thread count) and the emit table, each section 64-byte aligned (rodata on 16 KiB), the whole sealed with a hash.

`native_emitter.cc` (`backend/packaging/`) writes a **self-contained package**: the plan as bytes and as an embedded C array, the driver `main` (`runtime/host/update_main.cc`), the whole runtime vendored file by file, and a `build.sh` needing nothing but a C++23 compiler. It builds without this repository: that's the deliverable you hand a device vendor. The plan reaches the binary as the C array, as the `.incbin` stub `tool/pack_update.py` writes, or — above the packer's 1 GiB embed limit — not at all: the runner maps `update_plan.seeu` beside itself (`--plan FILE` names another) and validates it exactly like an embedded plan. An embedded plan makes the binary the plan's size, and macOS scans a new executable on its first launch (XProtect, about 110 MB/s on an M5): the 748 MB SmolLM-135M binary's first start took 6.7 s, all before `main()`, and later starts 0.02 s. A plan kept beside the binary (`--no-embed`) is data, not scanned.

A compile holds about one copy of the weights: `BindArena` only records where each goes (`RodataPack`), `PackRodata` writes each once from the mapped model into the plan, and the CLI's consuming `Compile(SmfModel&&)` releases each payload after its last pack.

## Diagnostics: errors as a designed surface

Every compiler diagnostic is one line, `"<unit>: <message>"`, and errors travel as `std::expected<T, std::string>`, never as exceptions across subsystems. `diagnostics/diagnostic.h` provides three verbs over the thread-safe `Logger` — `Fail`, `Note` (progress), `Fallback` (degraded but continuing) — and each *process* has a header-only module owning its unit names:

| module | process | units |
|---|---|---|
| `tokenizing/` | SMF decode/encode, the weight sweep, the corpus | `SMF`, `Ingressor`, `Corpus` |
| `parsing/` | SMF graph → forward SIR | `Parser` |
| `passing/` | pass orchestration | `PassManager` |
| `updating/` | the analysis passes | `TrainableAutodiff`, `LoraGrafter`, `MergeBuilder`, `OptimizerSynthesizer`, `GemmEpilogueFuser`, `GemmAddendFuser`, `ElementwiseChainFuser`, `RopeTableHoister`, `AttentionTiling`, `Rematerializer`, `SegmentMasker` |
| `architecting/` | host analysis and the tuner's table | `HostArch`, `KernelPolicy` |
| `generating/` | code generation and the driver | `UpdateCompiler`, `ArenaBinder`, `InstructionLowering`, `NativeEmitter` |

## The driver: orchestration under contract

`UpdateCompiler::Compile` (`compiler/driver/update_compiler.h`) owns the compilation *process* — the sequence at the top of this document. Sequencing is the boring half of its job. The interesting half is **design by contract**: at every subsystem boundary, the driver *verifies* the subsystem was used correctly (`contract.h`):

- `VerifyFrontendContract` — the graph build has an input and output, the SIR verifies, every weight source is a constant SMF tensor declared `sc_mem.weight`.
- `VerifyAnalysisContract` — adapters exist; every A and B is an `sc_mem.param` with a gradient reaching it (exactly two gradients per adapter); the merge program verifies and covers every adapter.
- `VerifyGeneratedPlan` — the plan passes the device's own load (the header contract, then `DecodePlan`, which puts every instruction of every program through the validator); then the programs' shapes: train, eval and merge non-empty, eval no larger than train (it is the *primal* snapshot), a merge instruction per adapter, a step program exactly when the plan accumulates, an arena holding its persistent segment, rodata absent only for adapter-only, debug hooks covering the trainable set.
- `WellFormedDiagnostic` — any error escaping `Compile` must name a unit registered in `diagnostics/`. Even the *error messages* have a checked contract.

Why bother, when each subsystem has its own tests? Because contracts catch *integration* bugs — stage A's output wired into stage B wrongly — and report them under the driver's own unit, as driver bugs, never the user's. The runtime re-proves on the device, at load, what the driver proved here ([runtime.md](runtime.md)). Trust, but verify — twice.

## To recap

- The **frontend** turns untrusted bytes into a verified SSA graph, catching every shape error at the door, and proves a lower bound on memory before any work begins.
- The **analysis** phase is compile-time mathematics: LoRA grafts rank-r adapters (`r(K+M)` parameters instead of `K·M`), autodiff synthesizes the backward pass by reverse-mode VJP rewriting pruned to the trainable set, the optimizer becomes instructions, the merge program materializes `Δ = (α/r)·A@B`, and the frozen base may be stored as int8 or bf16.
- The **backend** binds every value to a byte offset (liveness and first-fit: register allocation for tensors), lowers to a 61-opcode ISA of 64-byte instructions over three address spaces, writes the host's measured tile geometry into the plan, and emits a package that builds anywhere.
- The **driver** sequences it all and verifies a contract at every seam.

## tool/ — the command-line surface

`seeml_update_compile.cc` is the compiler CLI ([usage.md](usage.md) documents every flag); its parsing is strict — an unknown flag, a missing value or a number with trailing garbage is a hard error, never a silent default. `seeml_seeu_dump.cc` disassembles a plan (`--instrs` decodes the streams). The Python tools ([tool/README.md](../tool/README.md)) run on the build host only: the compiler, the runtime and every package are dependency-free C++, and nothing Python ships on a device.

## Testing

The compiler suites mirror this partition under `test/compiler/<subsystem>/`, with the end-to-end suite in `test/system/` — see [test/README.md](../test/README.md).
