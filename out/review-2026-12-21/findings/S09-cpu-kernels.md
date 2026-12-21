# S09-cpu-kernels — findings

Tree 46fd26c. Every PRODUCT file of the slice was read in full and each kernel's math derived by hand;
the kernel sources were then compiled standalone (`clang++ -std=c++23 -O2`, the product's flags) into
`out/review-2026-12-21/scratch/S09-cpu-kernels/libkernels.a` and driven by four scratch programs.

**Verdict: no HIGH and no MEDIUM finding. The slice is clean on correctness; six LOW items.**
Counts: HIGH 0 · MEDIUM 0 · LOW 6 (3 REPRODUCED, 2 READ, 1 PLAUSIBLE).

To rebuild any scratch program:
`cd out/review-2026-12-21/scratch/S09-cpu-kernels && clang++ -std=c++23 -O2 -pthread -I../../../.. <name>.cc libkernels.a -o <name> && ./<name>`

## Findings

### S09-1 (LOW, REPRODUCED) — the masked tiled attention family is not bit-identical to the masked cached family on finite operands (sign of a zero)
- runtime/executor/attention.cc:554 and :581 (the `continue` that skips a masked query row in AttnDKTiled
  / AttnDVTiled) against :277-281 and :336-340 (the cached AttnDV / AttnDK add the masked term). The
  claim: attention.cc:370-378 and source/plan/instruction.h:256-259 — "a skipped term is the exact +/-0
  the cached family adds, and an accumulator that starts at +0 never holds -0, so over finite operands
  the masked tiled family still computes the masked cached family's bits".
- The second half is false. An f32 accumulator at +0 becomes -0 when a nonzero negative product
  underflows (`dvj[c] += p * doi[c]`, p ~ 1e-38, dO ~ -1e-10). The cached kernel then adds a later
  masked row's `+0 * dO = +0` and lands on +0; the tiled kernel skips that row and keeps -0.
- Trigger (attn_zero.cc): B=1 S=3 H=1 d=1, starts {0,0,2}, q {0,1,0}, k {-87.5,0,0}, dO {0,-1e-10,1}:
  `dV[0]` cached = 0x00000000, tiled = 0x80000000. dK has the same shape (`dkj[c] += g * qi[c]`); dQ
  does not (its masked terms come first, while the accumulator is still +0).
- Reach: needs a probability below FLT_MIN in a row (a score gap of ~87) ahead of a later document in
  the same window. The two values are equal as numbers, so nothing downstream changes; what breaks is
  the stated equivalence — the compiler "may pick either by memory alone", and two plans of one model
  can then commit different bytes.
- Tests miss it: SegmentMask.TheTiledFamilyComputesTheCachedFamilysMaskedBits draws random normal
  operands, where no product underflows.
- Invariant: the tiled kernels add the masked term's zero instead of skipping it, or the claim reads
  "equal as numbers; the sign of a zero may differ where a product underflows".

### S09-2 (LOW, REPRODUCED) — the global clip refuses a finite gradient the per-tensor clip clips, and backend.h says otherwise
- runtime/executor/optimizer.cc:73-75 (SqNormAccum rounds the joint squared norm into one f32) and
  :77-80 (ClipGlobal refuses a non-finite norm); runtime/executor/backend.h:71-74 states "the CPU sums
  the squares in double ... a finite norm above sqrt(FLT_MAX), about 1.8e19, overflows on Metal and is
  refused there where the CPU clips it".
- Trigger (misc_check.cc, case 1): g = {2e19, 1}, cap 1. `ClipNorm` clips it to norm 1; `SqNormAccum`
  leaves acc = +inf and `ClipGlobal` returns false, which the backend turns into kNonFiniteNormRefusal
  ("the run ends here and nothing is committed"). So under kClipGlobal (plan v24) the CPU behaves as
  backend.h says only Metal does: the clip ends the run on the gradient it exists to tame.
- Tests miss it: the per-tensor rule is pinned — KernelBatch.FusedClipRefusesANonFiniteNormAndTouchesNothing
  (kernels_test.cc:2617-2619) feeds 3e38 and expects "a huge gradient is clipped, not refused" — but the
  global clip's test (kernels_test.cc:2254-2290) uses ordinary magnitudes, a bad accumulator and bad
  caps, never a finite gradient whose joint square overflows f32.
- Invariant: the joint norm is finite whenever every per-tensor norm is (carry the accumulator in f64,
  two floats of the slot, or accumulate norms scaled), or the doc states the f32 bound for the CPU too.

### S09-3 (LOW, REPRODUCED) — the cross-entropy backward's label entry is `scale*p - scale`, not the stated `scale*(p - 1)`
- runtime/executor/loss.cc:217-219 (SoftmaxXEntBwd) and :252-254 (SoftmaxXEntMaskedBwd); the header
  states `dlogits = seed * (probs - onehot(labels)) / N` (update_kernels.h:286).
- `scale * p` is rounded before `scale` is subtracted, so the label entry carries an absolute error of
  up to ulp(scale)/2 whatever its size: as p -> 1 the relative error is unbounded and the row no longer
  sums to zero. Trigger (misc_check.cc, case 2): N=3, C=2, logits row {16.5, 0}, label 0:
  p = 0.99999988, dlogits[label] = -2.98e-8 where the f64 value is -2.28e-8 (31 % high), row sum -7e-9.
- Harmless in magnitude (1e-8 of a typical entry), which is why SoftmaxXEnt.BackwardIsScaledProbsMinusOneHot
  (moderate p, tolerance) passes. `scale * (p - 1.0f)` is exact in the subtraction and costs nothing;
  KLDistillBwd and CtxKlBwd already use that form (`scale * (p_s - p_t)`).
- Invariant: the label entry is computed as the header states it.

### S09-4 (LOW, PLAUSIBLE) — two bit-identity claims hold only while the compiler does not contract across statements; GCC's C++ default does
- runtime/executor/optimizer.cc:89-100 (SgdStep: "round g[i] * s to f32 in a statement of its own ...
  it must not be contracted into the step's arithmetic") and runtime/executor/attention.cc:422-423,
  :433-434 (ProbRow / Prob: `s = float(dot) * inv_sqrt_d; e = std::exp(s - m);`, which must equal the
  forward's `exp(prow[j] - row_max)` over a score that was stored to memory first).
- A statement boundary stops contraction under clang's default (-ffp-contract=on) only. GCC keeps
  -ffp-contract=fast for C++ at any -std (the ISO-mode `off` default is C-only), and `fast` fuses a
  product into an add in a later statement. The build passes no -ffp-contract flag (CMakeLists.txt:17-22,
  build/build.sh:7, the emitted package's build.sh: `-std=c++23 -O2`), and the README promises gcc.
  On an FMA target (every aarch64; x86-64 at -march=haswell or later) GCC may then emit
  `fma(g[i], s, wd*p[i])` in SgdStep and `fma(float(dot), inv_sqrt_d, -m)` in ProbRow / Prob: the fused
  clip step no longer equals clip-then-step, and the tiled backward's recomputed probabilities no longer
  equal the ones the forward used ("recomputed is not approximated").
- Why tests miss it: the CI's g++-14 leg is ubuntu x86-64 at the baseline ISA (no FMA), and both clang
  legs do not contract across statements, so KernelBatch.FusedClipStepsEqualClipThenStep ("SGD: g * s
  feeds an add directly — the contraction hazard") is never run where the hazard exists.
- Evidence: PLAUSIBLE — no GCC on this host. Check: build runtime/executor with `g++ -std=c++23 -O2` on
  aarch64 (or `-mfma` on x86-64) and run seeml_kernels_test; expect the SGD half of
  KernelBatch.FusedClipStepsEqualClipThenStep and Attention.TheTiledFamilyIsTheCachedFamilyBitForBit to
  fail. Values stay correct to rounding either way; thread-count and tile invariance are unaffected
  (same machine code at every width).
- Invariant: the build pins contraction (`-ffp-contract=on`, or `off`) on every supported compiler.

### S09-5 (LOW, READ) — the reference NT int8 per-column kernel does not compute the expression the ABI states
- runtime/executor/gemm.cc:717-727 (K-tiled) and :925-938 (row-chunk path); stated at
  source/plan/instruction.h:595-597 ("applied as each int8 element widens —
  C[m, n] = sum_k A[m, k] * (q[n, k] * s[k])") and runtime/executor/update_kernels.h:96-99.
- The portable kernel rounds `A[m,k] * s[k]` to f32 and multiplies that by q — `(A*s)*q`. The stated
  form rounds `q*s` first; that is what the Accelerate path (cpu_backend.cc:145-147) and the Python
  oracle (tool/frontier_exec.py:1793-1797) compute. Equal to rounding, different bits, for any
  kGemmNTQ8 with kFlagQ8ColScale and a scale that is not a power of two. No test compares the kernel
  to the stated expression bit for bit (Gemm.PerColumnInt8ScalesAgainstADoubleReference is at tolerance).
- Invariant: one written expression per opcode, and the reference kernel is that expression.

### S09-6 (LOW, READ) — CpuBackend::Execute returns success for an opcode outside the enum
- runtime/executor/cpu_backend.cc:789-865. The outer switch has no default (for -Wswitch) and falls out
  to `return {};`, so opcode 61 or above is a silent no-op, where the comment at :268-271 promises "never
  a skipped instruction". Reachable only past the validator (which refuses unknown opcodes): defence in
  depth. Invariant: the fall-through returns the NotInFamily error.

## Verified, no defect found

Numerically:
- **gemm_check.cc** — 266 shapes (M in {1..9, 65, 67}, N in {1..17, 129, 131}, K in {0, 1, 3, ..., 203}
  at random, plus six grid shapes that force column bands, thin row bands and odd leftover rows), twelve
  entry-point variants (NN with alpha+addend and with bias, TN, AccNN, NT with alpha+addend, NNQ8
  per-tensor and per-column, NTQ8 per-tensor and per-k, NNBF16, NTBF16), six GemmTiles settings, seven
  NtKTiles settings (k=8 with 1x1 blocks, odd rows/cols, blocks wider than the cell, min_k=9), threads
  1/3/8, guard words around C: 3,137,100 checks, 0 failures. Every configuration is bit-identical to
  (threads=1, default tiles), which is within 2e-5 * sum|a||b| of an f64 naive product; no write outside
  a cell.
- **fd_check.cc** — LayerNormFwd against the f64 formula (3.3e-7); LayerNormBwd, the segment-masked
  attention's dQ / dK / dV, and the masked cross-entropy backward against central differences (worst
  error under 1 % of tolerance); masked P exactly zero outside a row's document; the masked tiled O, dQ,
  dK, dV bit-identical to the cached family on ordinary operands; masked mean over target rows.
- **misc_check.cc** — RoPE at B=2, S=5, H=3, d=6 against s * base^(-2p/d) (1.7e-7); AdamW at eps = 1e-2
  matches the f64 reference with epsilon outside the square root (the inside form differs by 0.033).

By derivation:
- GEMM NN/TN/AccNN core (gemm.cc:76-189): quad reduction aligned to k=0, K%4 tail, row-block and one-row
  forms one expression; tile_k * tile_n <= kGemmPanelFloats through FitToPanel; alpha folded into A.
- GEMM NT cores (gemm.cc:343-529, 651-771): lane l takes k = l mod 8 in increasing k in the untiled,
  paired and K-tiled forms, the tail after the last full block, the lanes combined in lane order.
- PlanGemmGrid (gemm.cc:231-273): cells disjoint and covering; ParallelFor regroups any task count.
- Attention forward and backward (attention.cc:187-343): 1/sqrt(d), max-subtracted softmax, causal and
  segment masks with the start clamped into [0, i]; dP = dO V^T, dV = P^T dO, dS = P*(dP - rowsum(dP*P)),
  dQ = dS K / sqrt(d), dK = dS^T Q / sqrt(d). The f64 products of two floats are exact, so DotRun's
  eight chains and the one-row loop agree bit for bit.
- RoPE (attention.cc:103-174): the rotation and its transpose; the table layout matches its reader.
- LayerNorm / RMSNorm: eps inside the sqrt; dx = rstd*(g - mean(g) - xhat*mean(g*xhat)) and
  dx = r*(g - x*r^2*mean(g*x)).
- GELU (tanh form) and SiLU derivatives; ReLU backward keyed on the forward's input.
- Cross-entropy, masked (denominator = target rows, 0 for none), MSE (mean over elements), KL
  (loss_scale / (N*T)), ctx-kl forward, held-rest path and gradient (q - p*, p* = r*q_c/q_R off the top-k).
- AdamW: decoupled decay on the old p, bias correction, eps outside the sqrt. SGD: torch's coupled L2
  form, no momentum (none is claimed in SPECIFICATION.md or docs/).
- 8-bit moments (instruction.h:371-491): level and threshold tables, the bracket, the 24-bit dither,
  code/value round trip, refusal before any write.
- bf16 narrowing rounds to nearest even with NaN kept quiet; widening is exact (source/plan/bf16.h).
- ParallelFor's chunk geometry is a function of (n, grain) alone; every reduction (SumOver, L2Squared,
  the 8-bit step's verdicts) combines per-chunk slots in chunk order.
- cpu_backend.cc's dispatch: every opcode's operand order and packed words against instruction.h's
  table (all 60 opcodes).
- Kernel preconditions the validator must hold, spot-checked in runtime/verifier/plan_validator.cc and
  runtime/pipeline/dataset.cc (not reviewed beyond these lines): RoPE d even (:755, :784), fused-map
  stage arguments (:25-54), ctx-kl k in [1, 256] (:230-239), alpha refused beside kFlagRelaxed (:380, so
  AccelerateGemm ignoring alpha is sound), clip thresholds finite and positive (:244-267), negative
  token / label / soft ids refused by the feeder (dataset.cc:79, :381, :466, :504).

## Performance (algorithmic)

- **attention.cc:398-443 (ScoreRow, ProbRow, Prob, DProb)** — the tiled family's f64 dot products are
  one dependency chain each, the loop DotRun (attention.cc:49-83) replaced in the cached family because
  "the double adds stop being latency-bound ... the score loops were the CPU step's largest family".
  The tiled forward and all three backward passes still run it: four score-class passes and two dP
  passes a layer. Routing them through DotRun (key-row units: `DotRun(kj, q + (b*S+j)*D + h*d, D, S-j, d, ...)`)
  keeps every bit. Expected: the factor DotRun gave the cached score loops (up to the chain count on
  d >= 64). Measure: seeml-bench per-instruction profile of opcodes 47-50 at S >= 512, with
  Attention.TheTiledFamilyIsTheCachedFamilyBitForBit as the guard.
- **attention.cc:534-587 (AttnDKTiled + AttnDVTiled)** — both walk the same (key j, query i >= j)
  pairs and each recomputes the same p(i, j) (a d-wide f64 dot and an exp). One pass producing dK and
  dV removes one of the backward's three probability recomputations — about a quarter of the tiled
  backward's arithmetic. Measure as above.
- **attention.cc:214** — AttnFwd with a segment mask computes DotRun over [0, i] and discards the dots
  for keys before the row's start; the tiled ScoreRow starts at j0. In packed windows that is the share
  of each row lying in earlier documents (half the scores for two equal documents). Measure: opcode 56
  against opcode 35 on the same window.
- **attention.cc:266-284, 325-343 (cached AttnDV / AttnDK)** — each key-row unit reads P (or dS) down
  a column, one float every S floats: S^2/2 cache lines per head where a row-order walk touches a
  sixteenth of that. An (b, h)-unit form with i outer, j inner gives every dV[j] / dK[j] element its
  terms in the same ascending i, so the same bits. Measure: opcodes 37 and 40 at S = 512 and 1024.
- **attention.cc:387-393 (ChunkScratch)** — every tiled call heap-allocates and zero-fills
  chunks * width floats (up to 256 * 2S: 4 MB at S = 2048 for the dQ pass), against the header's "every
  kernel is allocation-free" (update_kernels.h:25-27). A per-thread buffer, as DotScratch is, needs
  threads * 2S floats once. Measure: allocations per step and page faults under Instruments or
  `/usr/bin/time -l`.
- **optimizer.cc:73-87 with the step** — the global clip costs each gradient three passes
  (SqNormAccum, ClipGlobal's read-modify-write, the step) where the v12 fused clip costs two; the step
  could take the joint factor from the acc slot as it takes the per-tensor one. Small on adapters.
- **optimizer.cc:169-189** — AdamW8Step's first pass dequantizes and blends every element only to
  test finiteness, then the second pass does it again. A per-block bound (the block's scale and max |g|
  give |m|, v upper bounds) proves the same finiteness from one vectorizable max over g. Expected: about
  a third of opcode 58. Measure: per-instruction profile.

## Tests that cannot fail / coverage holes

- **AdamW epsilon placement is unpinned.** Every kernel test passes eps = 1e-8 with |g| >= 0.2 at a
  tolerance of 1e-5 / 1e-6 (kernels_test.cc:1075, 1092; 1e-8 again at 1654, 2594, 3250, where the
  kernel is compared with itself or its 8-bit twin): `m_hat / sqrt(v_hat + eps)` differs from the
  kernel's `m_hat / (sqrt(v_hat) + eps)` by 1e-9 there and would pass both value tests. At eps = 1e-2
  the two differ by 0.033 after three steps (misc_check.cc, case 4; the kernel is correct).
- **The RoPE golden pins B = 1, H = 1, S = 2, d = 4 only** (kernels_test.cc:2407-2438). A wrong position
  index at H > 1 or B > 1 (`s = u % S`), or an error in the recurrence past pair 1, passes it; the
  adjoint, table and thread tests compare the kernel with itself and are blind to it by construction.
  (The kernel is correct at B=2, H=3, d=6: misc_check.cc, case 3.)
- **LayerNorm has no value reference in the kernel test**: LayerNormBwd appears once, in the
  thread-count comparison (kernels_test.cc:1682), and LayerNormFwd is checked only on a constant row and
  for the epsilon's direction. The system-level finite-difference test (test/system/update_system_test.cc:648)
  and test/tool/torch_step_test.py are the backstop.
- **The masked tiled-against-cached bit test** uses random normal operands only: S09-1.
- **The contraction hazard the fused-clip test names** is exercised by no CI leg: S09-4.
- **The global clip above sqrt(FLT_MAX)** and **the label entry near p = 1** have no test: S09-2, S09-3.

## Coverage

| File | Status |
|---|---|
| runtime/executor/activation.cc | FULL |
| runtime/executor/attention.cc | FULL |
| runtime/executor/backend.cc | FULL |
| runtime/executor/backend.h | FULL |
| runtime/executor/cpu_backend.cc | FULL |
| runtime/executor/elementwise.cc | FULL |
| runtime/executor/gemm.cc | FULL |
| runtime/executor/kernel_policy.h | FULL |
| runtime/executor/loss.cc | FULL |
| runtime/executor/normalization.cc | FULL |
| runtime/executor/optimizer.cc | FULL |
| runtime/executor/update_kernels.h | FULL |
| test/runtime/executor/kernels_test.cc | PARTIAL — every TEST name and per-kernel call count by grep; read lines 410-428, 1064-1113, 1278-1326, 1486-1702, 1721-1756, 2324-2336, 2407-2440, 2579-2632 (about 470 of 3594) |

Product files: 12 of 12 FULL. Test files: 0 FULL, 1 PARTIAL.
The built suite passes on this host: `build/seeml_kernels_test` — 103 tests, 0 failures (log in the
scratch dir, kernels_test.log) — so each finding above is something the suite does not see.
Read in full outside the slice because the kernels' math lives there: source/parallel/parallel_for.{h,cc},
source/plan/bf16.h, source/plan/instruction.h. Not exercised: the SEEML_ACCELERATE branches of
cpu_backend.cc were read but not run (the scratch library is the portable build).
