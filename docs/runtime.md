# The SeeML Update Runtime

## A virtual machine, of all things

Think back to how a CPU works: fetch an instruction, decode it, execute it, repeat. Nothing says the "machine" must be hardware. A program that loops over instructions and dispatches on an opcode is a **virtual machine**, and you've used dozens without noticing — the Python interpreter is one, the JVM is another.

SeeML's runtime (`runtime/`) is a virtual machine whose instruction set happens to be *training*. It is the zero-dependency half of the product: the code vendored into every emitted package and executed on the device. No framework, no graph library — the compiler ([compiler.md](compiler.md)) already decided everything. What remains is deliberately boring: one pre-planned arena, one thread pool, four fixed instruction streams, and a dispatch loop.

But "boring" has to be *earned*. The runtime's real job, beyond executing, is refusing to execute anything it cannot first prove safe. Keep that lens as we go. The sections follow the directories of `runtime/` ([its README](../runtime/README.md) has the map); the runner's flags and exit codes are in [usage.md](usage.md).

## The update process, end to end

`UpdateEngine` (`runtime/dispatcher/update_engine.h`) runs the ML analog of an OS software update:

```
Load    ──▶ header identity + integrity (magic, version, the plan's seal)
        ──▶ plan contract ──▶ decode ──▶ executor contract ──▶ the arena
Train   ──▶ feeder contract ──▶ N steps of {stage batch → execute stream}
Gate    ──▶ eval program before/after; no improvement → device untouched
Merge   ──▶ merge program materializes each Δ = (α/r)·A@B
Commit  ──▶ hash-checked source copy + deltas, fsync'd, atomically renamed
```

A plan carries **four programs**: *train*, *step* (the optimizer alone, under gradient accumulation), *eval* (forward and loss, no mutation) and *merge*. The **source model** is the `.smf` file the plan was compiled from: the commit patches a copy of it, and some plans read frozen weights straight from it.

## dispatcher/ — orchestration and verification

### Loading: paranoia as a protocol

What could a hostile — or merely corrupted — plan file do to a naive loader? Claim a section that extends past the file. Claim counts that overflow when multiplied. Reference memory outside the arena. The load path (`runtime/loader/`) expects all of it:

1. **Identity.** Check the magic and version, then recompute the plan's seal: `PlanSelfHash`, a chunked hash of the FNV-1a family over the whole blob with the seal field zeroed. A flipped bit is "refused at load," not "mysterious crash later." The seal is not cryptographic: it catches accident, not an adversary.
2. **`VerifyPlanContract`.** The header must agree with the blob and with itself — the rules are the format's ([formats.md](formats.md), the SEEU header) — so the device *re-proves what the compiler promised*. One consequence is worth knowing here: no byte of the plan file or of a checkpoint ever stands in a slot the feeder stages, so the merge program, which runs with nothing staged, reads zeros there.
3. **Decode**, then **`VerifyExecutorContract`.** The validator (below) bounds-checks every operand of every instruction in all four programs. No program writes the staged input or label slot; optimizer steps and relaxed instructions appear only in the train and step programs; an int8 GEMM's column scales are finite and positive; every emit-table entry targets the arena. After this, `Execute()` dispatches *blindly*: everything was proven once.
4. **The relaxed permit.** A plan with relaxed instructions loads only in the binary built for it (see the relaxed family).
5. **The arena.** One zeroed allocation of the compiler-computed size, aligned to 16 KiB (`kArenaAlignment`) so a GPU can wrap it without a copy, seeded with the persistent segment's initial image. A size the host cannot hold is refused first.

The arena is the only memory the *plan* writes (it also reads rodata and, in some plans, the source model), and it is not the only allocation: the engine also holds the decoded programs, the gate's best-state copy, and the scratch some kernels own.

A plan may be embedded in the binary, read into a buffer, or mapped copy-on-write (`LoadFromFileMapped`); the checks are the same, and a failed load leaves the previous plan usable.

### Training: the loop that is barely a loop

Each optimizer step:

1. Take the next batch from the feeder (staged *during* the previous step).
2. Execute the train program: forward, loss, backward, clip, optimizer — one pass over a fixed stream.
3. Read the loss from its arena slot and check `isfinite(loss)`. A NaN or infinity aborts the update at once — better than 900 more steps of garbage — and the model on disk is untouched. The loss kernels let a NaN probability propagate rather than clamp it away (except a NaN in a masked loss's *ignored* row, which surfaces a step later).
4. Optionally log, evaluate, checkpoint.

The step counter starts at 1, as AdamW's bias correction needs. Under **gradient accumulation** (`grad_accum_steps = G > 1`, plan v9) a step is `G` executions of the train program, one micro-batch each, then one of the step program. The reported loss is their mean; the timestep, the schedule and checkpoints advance once per optimizer step.

`EffectiveLr()` computes the **learning rate** each step from header fields — constant, or cosine with warm-up:

```
warmup   (step ≤ W):  lr = base · step / W                    (ramp in linearly)
decay    (t = (step − W)/horizon):  lr = floor + (base − floor)·½·(1 + cos(π·t))
beyond horizon:       lr = floor = base · min_lr_factor
```

Why warm up? Early AdamW steps use moment estimates built from almost no data; a few gentle steps let them settle. Why cosine? It spends most of the budget at useful rates and glides to the floor.

The cosine spans the **run's horizon**, not the plan's compile-time budget: a fresh run of N steps anneals over N. The checkpoint records the horizon, so `--resume` with no step count trains exactly the remainder and commits the bits the uninterrupted run would have; an explicit count stretches the schedule. `TrainOptions::horizon_steps` sets it directly. A horizon no longer than the warm-up is refused.

### The gate: no improvement, no change

Would you install a software update that made your phone worse? Neither would SeeML. With a validation split, the engine runs the **eval program** — the compiler's snapshot of the adapted forward pass and loss, taken *before* autodiff touched the graph — over the held-out set before training and after, on the identical samples. The update is accepted only if `val_final < val_initial`, strictly. Three refinements keep the comparison honest (`runtime/gating/`).

**The best state, not the last.** On a small corpus the held-out loss often bottoms out early and climbs. So the engine also evaluates every `eval_every` steps (the runner's default: a tenth of the run) and keeps a copy of the persistent segment at the best loss seen, the source model's own score being the bar to beat. Merge and commit ship that copy. The eval program writes transients only, and the train program writes every transient it reads, so no training bit changes. `--patience K` stops after K evaluations without a new best; `eval_every = 0` evaluates before and after only and commits the last state. Evaluations are keyed on the run's own step count, so a run continued from a checkpoint evaluates where the uninterrupted run does. A call that ends on such a step scores it before writing that step's checkpoint, so the file carries the verdict and the step counts toward `--patience`: a run trained further from that checkpoint never commits worse than the call did, and calls that cut one run under one schedule commit what the uninterrupted run commits (`--resume --steps N` stretches the schedule, so it trains another run). A call that ends between evaluations is scored once more as it closes, after its checkpoint is written, so a run trained further from it can commit a state worse than the one that call committed.

**The ragged last batch.** The batch shape is fixed, so a set that is not a whole number of batches ends with rows that wrap around to samples already scored. Those duplicates should not count:

- A lone cross-entropy, MSE or context-distillation KL *whose operands the engine can read* (arena or rodata): the final batch's per-row losses are recomputed over the real rows, and the reported loss is exactly the mean over the real samples. The KL's rows are rescored as its forward scores them — from the logits, in double — so a row is worth the same in a full batch and in the tail.
- Anything else — a composite loss (cross-entropy + KL, pure KL), which keeps no per-row values, or a loss with an operand in the source model, which only the kernels read: the final batch's mean is weighted by its real-row count. The duplicates still shape that one mean.
- A set of whole batches reports the plain mean of the batch losses; a masked-loss plan is always scored over its target rows.

**No validation split.** The fallback compares the mean training loss over the run's first and last windows (a fifth of the run each, at most 20 steps). The windows ride in every checkpoint, so a resumed run gates on the whole run.

A rejected update leaves the device untouched and the runner exits 3; `--force`, `--min-improvement` and `--require-accuracy` adjust the verdict ([usage.md](usage.md)).

### Merge and commit

`RunMerge` re-checks the plan's seal (a stray write since load must fail here, not ship), executes the merge program — each adapter's `Δ = (α/r)·A@B` into its arena slot — and refuses if any delta is not finite. Then `CommitToModel`:

1. Lock the output path, so two updates cannot race at the rename.
2. Stream the source `.smf` into a sidecar and hash *the copy* (`ContentHash64`). If the plan carries a source hash, a mismatch **refuses the commit**: you cannot patch the wrong file, or a modified one.
3. For each emit-table entry, bounds-checked against the real file, add the delta onto the file's pristine f32 weights: `W′ᵢ = Wᵢ + Δᵢ`. The *file's* weights, not a quantized copy — quantization error never reaches the committed model.
4. Sync and atomically rename (see storage). The source file is only ever read.

## verifier/ — the load-time proof

Here's the mindset shift that makes the executor simple: instead of checking bounds *during* execution, millions of times, prove the whole program safe *once*. `ValidateInstruction` (`runtime/verifier/plan_validator.cc`) is that proof, run per instruction at load.

The validator knows, per opcode, which operands are read, which are written, and how many elements each spans — derived *exactly as the kernels derive their loop bounds* (a GEMM with dims M, N, K implies M·K, K·N, M·N). An operand names one of three address spaces: the **arena**, the plan's read-only **rodata**, or the **source model** file.

- Null refs and zero-extent operands are rejected (a zero-size claim is an unchecked pointer).
- Count × element size goes through `MulOk`, which fails on overflow instead of wrapping; `RangeOk(offset, bytes, size)` likewise. Plan bounds math is written *only* with these two.
- Offsets are element-aligned and extents lie inside their address space.
- **Writes target the arena only.**
- Source-model reads are admitted in the eval program from plan v17 (a plan with a narrow base scores the f32 weights it ships), and in every program from v21 (an adapter-only plan, whose frozen weights stay in the model file).
- Unknown opcodes and flag bits are load errors, never silent skips.
- Every float an instruction carries — a scale, a fill value, a clip threshold, an epsilon, a temperature — is finite and in range.
- An int8 or bf16 GEMM weight lives in rodata: quantized bytes are frozen bytes.
- The **aliasing proof**: within an instruction, a written extent overlaps no other operand. This licenses the kernels' `restrict` pointers and the vectorization they enable — a checked theorem, not an assumption.

## executor/ — the kernel library

`update_kernels.h` is the façade; the families share `kernel_policy.h`. One seam sits between engine and kernels, `ExecutorBackend` (`backend.h`): `Bind` the address spaces, `Execute` one validated instruction, `Flush` deferred work. **cpu** (`cpu_backend.cc`) is the reference; **metal** (`metal_backend.mm`, Apple only) has its own section.

Determinism is **per backend**: each is bitwise-reproducible against itself; CPU and GPU agree at tolerance (the GPU contracts multiply-adds and has no double accumulators). The backend's name travels with every number it produced. `--backend auto` takes the GPU when a device exists and says which it chose.

### Determinism: same bits, any thread count

Floating-point addition is not associative: `(a + b) + c` and `a + (b + c)` can differ in the last bit. Split a sum across threads, combine "whenever threads finish," and the result depends on scheduling. SeeML forbids this with one policy (`kernel_policy.h` + `source/parallel/`):

- Chunk boundaries are a **pure function of the problem shape**: grain `g = max(caller_grain, ceil(n/256))`, chunk `c` covering `[c·g, min((c+1)·g, n))`. The thread count appears nowhere; 256 is the fixed chunk ceiling (`kMaxParallelChunks`).
- Each chunk writes only its own output slice or partial slot — one writer per element, so no data races.
- Reductions keep per-chunk partials in `double` and combine them **in chunk order**.

Threads *claim* chunks dynamically, but chunks and combination order are fixed, so the bits are identical on 1 core or 8. Thread count is a throughput knob, not a numerics knob: "the dev board's loss curve reproduces on the target" is a guarantee, not a hope. The width is `--threads`, else `SEEML_THREADS`, else the hardware's; at 1, no thread is created.

Two grains set the cost model — `kGrainCheap = 32768` elements for arithmetic, `kGrainMath = 4096` for transcendentals — so small tensors never leave the calling thread.

### gemm — the workhorse

Matrix multiplication is `O(M·N·K)` arithmetic over `O(MN + NK + MK)` data — the rare kernel where compute can outrun memory, *if* you don't thrash the cache. `gemm.cc` answers with cache-blocked cores.

**BlockedNN** computes `C += α·A@B`. Each element's reduction is fixed: `c += a0·b0 + a1·b1 + a2·b2 + a3·b3` over k-quads aligned to `k = 0`, then the `K % 4` tail. The rest is traversal and changes no bit: tiles of K and N from the plan header (v11), the active tile of B **packed once into a 32 KiB stack panel**, and a **four-row register block** sweeping C.

**BlockedNT** computes dot products of A rows with B rows, in eight fixed lanes by `k mod 8`. At a vocabulary-wide inner dimension (`K ≥ 16,384`; `NtKTiles`, a compiled-in policy) it walks K in tiles so a slab of B serves a block of outputs while cached; a unit test holds tiled and untiled bitwise equal.

They run under a **2D task grid** of row and column bands — a pure function of the shape — in which each task owns a disjoint cell of C.

The public variants are thin wrappers: `NN`, `NT`, `TN`, accumulating `NN`, the int8 forms `NNQ8`/`NTQ8` and the bf16 forms `NNBF16`/`NTBF16`. Narrow storage is **not free**: every int8 or bf16 element is widened to f32 before it is multiplied — once per packed tile or slab, never per sweep. A per-tensor int8 scale rides the α multiply; a per-column scale is applied as the weight widens (NN) or to the A row (NT).

Kernel-owned scratch is never a source of bits: per-thread buffers for the K-tiled core (640 KiB at the defaults) and the per-column `NTQ8` form, and the attention kernels' row scratch (`attention.cc`). Each grows once and is reused.

### The relaxed GEMM family — a permission, and what it buys

Exact f32 arithmetic is the default. From plan v18 the compiler (`--precision certified-bf16`) may mark a frozen-weight GEMM `kFlagRelaxed`; v20 extends the mark to tiled attention. The bit is a *permission*, never a demand: the exact kernel is always a valid execution.

- **cpu** takes it for a GEMM with an f32 or int8 weight, and only when built with `SEEML_ACCELERATE` (the emitted `build.sh` sets it on Apple hosts for a relaxed plan): the product runs on Accelerate's SGEMM, int8 widened a panel at a time (4 MiB, or 256 output columns if larger) into a backend-owned buffer. A bf16 base, and attention, stay on the portable kernels.
- **metal** takes it for an unbatched GEMM whose every dimension exceeds 16, where Metal 4 tensor ops exist (macOS 26 or later): `k_to_bf16` rounds the activation to bfloat16, and a tensor-op tile multiplies it against the *exact* stored weight. Without Metal 4 the device line says so and the exact kernels run. A long K is split into slabs of at least 1,024 columns, in a private workspace bounded at 128 MiB.
- **metal** runs relaxed tiled attention as `k_attn_{fwd,dq,dk,dv}_tiled_mma` at head widths up to 64; wider heads run exact. This needs no Metal 4.

A relaxed dispatch is still bitwise run-to-run on its device. Its bits differ from the exact kernels' — by about one bf16 rounding of the activation for a GEMM, by f32 summation order for attention — and the plan's numerics certificate prices that difference ([formats.md](formats.md)).

**Whether a relaxed plan runs at all is the loader's rule.** `DecodePlan` refuses one unless the caller's `RelaxedPlanPermit` names the plan's seal. The generated runner's permit is the hash its `build.sh` compiled in after the certificate gate (`SEEML_CERTIFIED_PLAN_HASH`, zero in an exact package). So an exact package handed a relaxed plan — embedded, beside the binary, or by `--plan` — exits 1 at load, and a certified package runs its own plan and no other relaxed one. No runner flag widens this. The other permit, `UncertifiedForMeasurement`, is for instruments that run before a certificate can exist: `seeml-plan-probe --relaxed-for-measurement`, the fuzzer, the tests. The check is bound by a 64-bit seal, not a signature.

Both backends count the instructions they ran relaxed (`ExecutorBackend::relaxed_executions`), and the run report carries the count.

### loss — where numerical stability lives

A classifier's raw scores are its **logits**; **softmax** turns a row of them into probabilities, `pᵢ = exp(zᵢ)/Σⱼ exp(zⱼ)`. Compute that naively with a logit of 800: `exp(800)` overflows to infinity and your probabilities become NaN. The classic fix (the **log-sum-exp trick**) is to subtract the row maximum first. Softmax is invariant to shifting all logits, so `exp(zᵢ − max)/Σexp(zⱼ − max)` is identical and never overflows. Every softmax in `loss.cc` does this. The backward rules are in [compiler.md](compiler.md); what the kernels add is care:

- **Softmax cross-entropy**, `L = −(1/N)·Σₙ log p(yₙ)`, accumulates in double, in chunk order. An f32 probability holds a row's loss only down to its own underflow, so below 10⁻¹² the loss is read from the logits instead — `log Σ exp(z − max) − (z_y − max)`, in double — and a confidently wrong row reports its true loss. The masked form averages over target rows only. On Metal, which has no double, a row's denominator is a compensated f32 sum, as the context-distillation kernels' are (below): a plain f32 lane sum dropped the tail behind the row's largest exponential and read the loss 5·10⁻⁶ low at 49,152 classes and 10⁻⁵ at 151,936, every probability high by that fraction.
- **MSE** is `L = (1/n)·Σ(pᵢ − tᵢ)²`.
- **KL distillation** softmaxes student and teacher logits at temperature T and takes `(1/N)·Σₙ Σ_c p_t·(log p_t − log p_s)` times a scale the compiler writes into the plan (v8): `T²`, which keeps the soft-target gradient commensurate with a hard-label term at any temperature.
- **Context distillation** (v28) reads no teacher logits: the label slot holds, per row, the teacher's k ids, their probabilities and its rest mass, and the loss is the KL over those k + 1 buckets ([compiler.md](compiler.md)). Per row, the kernels carry out the objective's three numerical decisions ([compiler.md](compiler.md): `q_R` over the complement, `log q` from the logits, the log domain below `kCtxKlRestFloor`): one softmax of the student's logits; `log q` of each kept id in double; and `q_R` as a double sum, in class order, of the stored probabilities over every class not kept — a walk beside the row's sorted ids. The backward recomputes `q_R` from the same stored values, so after a row's rest classes are stored again below the floor it divides by a normal float; and the eval tail, finding the held mass below the floor, scores the row as the forward did, bit for bit. On Metal, which has no double, the two sums over the classes — the softmax's denominator and `q_R` — are compensated f32 sums (each lane keeps its additions' rounding errors, and the tree that joins the lanes carries them): a plain f32 lane sum drops the tail behind a row's largest exponential, and read the denominator 4·10⁻⁶ low at 49,152 classes and up to 2·10⁻⁵ at 151,936, every probability high by that fraction. Compensated, they agree with the CPU's to f32's last bits. Both backends use one floor, set well above f32's least normal value because the GPU flushes subnormal probabilities to zero: a rest class below 2⁻⁴⁵ of the bucket may be stored as 0, and all such classes of a row together hold less than C·2⁻⁴⁵ of it, 2⁻²⁶ at the widest row the GPU takes. A row whose teacher left no rest mass skips the bucket and divides by nothing.

### activation, normalization, optimizer

Each backward differentiates *exactly its forward's expression* — which is what makes gradient checking meaningful. ReLU is `x ≤ 0 ? 0 : x`; its backward passes `dy` unless `x ≤ 0`. GELU is the tanh approximation `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`. SiLU is `x·σ(x)`, `σ` the sigmoid `1/(1+e⁻ˣ)`.

**LayerNorm**, per row: mean μ, biased variance, `rstd = 1/√(var + ε)` (ε from the plan; 10⁻⁵ by default), output `(x − μ)·rstd·γ + β`. The row's μ and rstd are **cached** in two slots the compiler allocated, and backward uses them: with `x̂ = (x − μ)·rstd` and `g = dy·γ`,

```
dx = rstd · (g − mean(g) − x̂·mean(g·x̂))
```

The two subtractions come from differentiating through a row's own statistics. Row sums accumulate in double. Only `dx` is computed; γ and β are frozen. RMSNorm lives beside it.

**The optimizer.** `SgdStep` and `AdamWStep` apply the update equations of [compiler.md](compiler.md) in place; the moments live in the persistent segment, so a checkpoint keeps Adam's memory. `ClipNorm` computes a tensor's L2 norm, `√(Σgᵢ²)`, with double partials in chunk order, so even the *decision* to clip is deterministic. From plan v12 the clip rides the step: the instruction carries the threshold and consumes `g·min(1, max_norm/‖g‖)` without rewriting the gradient. A step can refuse: a non-finite norm is an error before that tensor's parameters or moments are touched.

Some kernels cut memory traffic, never bits: `FusedMap` (plan v13) runs an elementwise chain a block at a time, each stage its own loop; RoPE reads a `kRopeTable` result built once per program execution.

### metal — the same programs on a GPU

The Metal backend wraps the arena as a shared GPU buffer — zero-copy, which is what the 16 KiB alignment is for — and the frozen weights too when the plan's bytes are page-aligned and writable (an embedded or mapped plan). Consecutive GPU instructions share one command buffer. Some instructions run on its CPU sub-backend instead: the MSE and KL losses, any whose dimensions or dispatch grid would overflow 32 bits, a context-distillation loss over more than 2¹⁹ classes, and any that reads a source model the GPU does not hold. Which side an instruction runs on is a rule of its shape, never of the data in its operands, so a plan takes the same path every step. Each waits for the pending GPU work it depends on, decided from the extents the validator proved. Every range ends with a `Flush`, so the arena is coherent whenever the engine reads it.

**What the GPU can hold is a contract.** `Bind` refuses an arena above the device's largest buffer (`maxBufferLength`), and an arena plus rodata above its working set (`recommendedMaxWorkingSetSize`), with the numbers and the remedy: the CPU, or a smaller plan (`--grad-accum`, `--remat on`, `--attention tiled`). The source model joins them on the GPU only if it fits; otherwise the device line says `source model on the CPU` and every program that reads it runs on the CPU whole (`--validation-scores plan` keeps evaluation on the GPU). Why so strict? Past its working set, the GPU completes command buffers without executing them and reports no error — every loss reads zero. So `Bind` runs a one-dispatch self-test, and `Flush` refuses a command buffer that completes with no execution time.

**The kernels** (`metal_kernels.h`) are built around one GEMM on 64 × 64 `simdgroup_matrix` tiles; a product with a dimension of 8 or less takes a skinny form. A shape with few tiles, or a very long K, splits K across threadgroups and sums the partials in split order — in private memory `Bind` does not count, of which only the long-K term is held to 128 MiB. The GEMM kernels are strided and batched, so attention's products dispatch as batched GEMMs with a causal row-softmax kernel between.

**Two instructions can be one dispatch.** At a LoRA site the plan computes the base product into C, then the rank-r product with C as its addend. Where nothing between the two touches C, `PlanLowRank` runs the pair as one tile kernel with a low-rank epilogue (`k_gemm_nn_lr`, `k_gemm_nn_q8_lr`) — bit-identical wherever the arena is read. `UpdateEngine::fused_dispatches` counts them.

**The context-distillation loss on the GPU** is one simdgroup per row, as the cross-entropy is. "Is class c one of this row's k ids?" must be answered exactly and cheaply for any ids, so the 32 lanes first sort a copy of the row's ids into threadgroup memory (each lane places its slots at their rank; the ranks are a permutation, so no two lanes write one element) and then each lane walks that sorted list beside its own classes with a cursor that only moves forward. The rest mass is summed by the lanes in class order, each addition's rounding error kept beside the sum, and folded by the fixed shuffle tree, which carries those errors (the softmax's denominator is summed the same way); forward and backward both read it back from the stored probabilities with the same lanes, order and tree, so the two agree to the bit (summed inside the normalizing pass, a multiply-add could contract to one rounding in one kernel and not the other). Rows are folded in order by a compensated sum. No atomics, no two writers of one element: bitwise run to run on a device, and equal to the CPU kernels to f32 rounding (the CPU sums in double).

**One refusal differs.** The GPU's clip kernels sum the squared gradient in f32, so a finite norm above about 1.8e19 overflows and takes the non-finite-norm refusal — nothing written, nothing committed — where the CPU, summing in double, clips it.

Diagnostic environment switches: `SEEML_METAL_PROFILE=1` (one command buffer per instruction; GPU time per kernel at exit), `SEEML_METAL_SPANS=1` (GPU busy against CPU wall time), `SEEML_METAL_UNFUSED_LOWRANK=1` and `SEEML_METAL_UNSTAGED_ROWS=1` (same-session controls: no low-rank fusion; no staged skinny-rows kernel), `SEEML_METAL_WORKING_SET=<bytes>` (overrides the working set, for tests).

## pipeline/ — the corpus

### dataset — validation, then randomness done right

The SDS container is fully validated before the first sample is served. Before training, the feeder contract holds the corpus to the plan: the geometry matches the batch, class labels index inside the narrowest softmax, token ids inside the narrowest embedding table and, as next-token labels, the head (the narrowest softmax, or the ctx-kl loss's classes) — corrupt data can't index out of bounds mid-training.

How do you shuffle *reproducibly, on every platform*? Not with `std::shuffle` — the standard doesn't pin its algorithms across implementations. SeeML uses two classical pieces:

- **SplitMix64**, a tiny PRNG (*pseudorandom number generator*) with a fully specified, platform-independent output sequence.
- **Fisher–Yates**: for `i` from n−1 down to 1, swap element `i` with a random element in `[0, i]`. One pass, every permutation equally likely.

Each **epoch** — one full pass through the dataset — ends by reshuffling with the PRNG's *advancing* state: a fresh permutation every epoch, yet the whole sequence is a pure function of the seed. The validation split is carved out before shuffling starts — held-out means held out.

### batch_pipeline — overlapping I/O with compute

While step s computes, a feeder thread is already gathering batch s+1. The coordination is the classic **producer-consumer** pattern: one staging buffer, one mutex, one condition variable, one boolean `full`. The feeder fills the buffer while `full == false` and flips it true; `NextBatch` waits for `full == true`, copies out, flips it false and wakes the feeder. Each side touches the buffer only in its own phase of the flag — that alternation *is* the correctness argument.

The staged sequence is **exactly the serial sequence**: pipelining changes *when* batches are materialized, never *which*. The destructor joins the thread on every exit path. With `SEEML_THREADS=1` no thread is created and `NextBatch` fills synchronously — the same code with the overlap removed.

## storage/ — durable state

### Why "just write the file" is a bug

Suppose the device loses power halfway through writing the updated model. What's on disk? Half a file. Worse: even a *completed* `write()` may still sit in OS caches. Crash-safe persistence has a standard liturgy, and `durable_io.cc` follows it:

1. Write everything to a **sidecar** file, looping on partial writes and retrying `EINTR`. The writer creates the sidecar itself, under a name no other writer has (`<path>.tmp.<pid>.<n>`), and the create refuses whatever already holds that name: an existing file is never truncated, a symlink never followed, and a failed write removes only its own sidecar.
2. Sync the sidecar — force the bytes out of the cache onto the medium. A failed sync fails the operation. On macOS this is `fcntl(F_FULLFSYNC)`, because `fsync` there may return while the bytes sit in the drive's own cache; elsewhere, `fsync`.
3. `rename(sidecar, path)` — POSIX guarantees this is **atomic**: any observer sees the old file or the new file, never a mixture.
4. Sync the *directory*, best-effort — the rename is a directory entry that must reach the medium too.

A power cut at any instant leaves the complete old file or the complete new file, never a torn one. Every staged write follows this sequence: checkpoints (`WriteFileDurable`), the model commit (`DurableFileEdit`, which patches ranges of the sidecar) and the runner's `--report`. A writer killed before its rename leaves a sidecar behind; the next checkpoint, commit or report to that path collects it — only a sidecar whose process is gone.

### checkpoint — resumable, but never confusable

A checkpoint (the SEKP container — [formats.md](formats.md)) is the arena's persistent segment — adapters plus optimizer moments — with the step counter, the run's horizon and the gate's state. Its header refuses confusion at every level:

- a **header hash**, field bounds and an exact file length, checked before anything is used;
- the **plan hash** (offsets are meaningless under any other layout) and the persistent **size**;
- a **payload hash**: a bit-flipped checkpoint is rejected before a byte reaches the arena;
- the **run binding**: the corpus, the split, the shuffle seed and the backend the run started on.

On resume the engine also re-measures the gate's stored losses and requires them to the bit. `--resume` is strict. No file at the path is a fresh run, said so. A file that is there and cannot be resumed is **refused** — exit 1, the file left as it was — because training from scratch would overwrite it and hand you a run you did not ask for.

## diagnostics/ — errors by process

Mirrors `compiler/diagnostics/`: one-line `"<unit>: <message>"` diagnostics formed by header-only modules — message formation only, since the zero-dependency runtime has no logger. Every error leaving `Train` must have this form (`WellFormedDiagnostic`). Each module names its units: `feeding/` (`Dataset`, `BatchPipeline`), `validating/` (`PlanValidator`), `executing/` (`UpdateEngine`) and `persisting/` (`DurableIO`, `Checkpoint`).

## Vendoring

Every unit above, with the parts of `source/` it depends on (the plan ABI, hashing, bounds and contracts, the parallel substrate, the platform seam, the dataset and tokenizer formats), is vendored into the emitted package by the compiler's `native_emitter`. Its generated `build.sh` compiles them and links `model_update`: the package builds with no access to this repository. The runtime is not a library installed on the device; it is source that travels *with each update*.

## To recap

- The runtime is a small VM executing four compiler-fixed instruction streams over **one** pre-planned arena.
- Safety is front-loaded: check the seal, prove the header, validate every operand's bounds *and* the no-aliasing theorem once at load — then dispatch blindly.
- Kernels are numerically careful and **bitwise-deterministic** at any thread count, by chunking on problem shape and combining in fixed order.
- Nothing durable is half-written (sync + atomic rename), nothing that fails to improve is committed (the gate), nothing foreign is trusted (hash-bound plans, commits and checkpoints).

## Testing

The runtime suites mirror this partition under `test/runtime/<subsystem>/` — see [test/README.md](../test/README.md).
