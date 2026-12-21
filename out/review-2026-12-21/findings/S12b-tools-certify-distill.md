# S12b-tools-certify-distill — findings (review 2026-12-21, tree 46fd26c)

Time-boxed review. Both product files and the certifier's test module were read in full; the other test files were only
grepped (see Coverage). Reference reading (not this slice's to judge): `tool/frontier_exec.py` (interpreter, backends, memory,
executor, corpus), `tool/seeml/formats.py`, `tool/pack_update.py:360-481`, `tool/export_model.py:1238-1438`,
`compiler/backend/packaging/native_emitter.cc:213-321`, `runtime/loader/contract.{h,cc}` (RelaxedPlanPermit),
`runtime/dispatcher/update_engine.cc:136-152`, `runtime/host/update_main.cc:57-71,765-790`,
`runtime/executor/metal_kernels.h:3033-3176`, `docs/formats.md:50-59`, `docs/runtime.md:138-150`, `docs/compiler.md:291`.

Reproductions: `out/review-2026-12-21/scratch/S12b-tools-certify-distill/repro_certify.py`, run as
`PYTHONDONTWRITEBYTECODE=1 /Users/szhenger/SeeAI/see-ai/.venv/bin/python out/review-2026-12-21/scratch/S12b-tools-certify-distill/repro_certify.py`
(real `certify_numerics.py certify` runs over hand-assembled plans with one kFlagRelaxed GEMM `C[1,1] = A[1,4096] @ ones`;
outputs under `scratch/S12b-tools-certify-distill/work/`).

## What the certificate actually is (answer to the slice question)

- **Not a bound.** The verdict (`refusal_reasons`, certify_numerics.py:905-966) reads only *observed* numbers: per enforced site
  `observed_rel <= tolerance`, the free run's `loss_max_rel_dev` / `val_rel_dev <= loss_rel`, and equal gate verdicts. The a-priori
  "any-order bound" (`bound_rel`) is computed, printed and stored, and no verdict, `verify` or `pack_update` path reads it
  (the source says so itself at :224-225).
- **Which norm / tensors:** per site instruction, `max|relaxed - exact| / max|exact|` over each *whole written tensor* (:665-672) —
  a max-norm error relative to the tensor's largest element, worst over instances; small elements may be wrong by 100 % inside a
  2^-7 certificate.
- **Which inputs / steps:** the operands the *reference* arm produces on the certifying corpus, batches drawn with `--seed`
  (default 0), optimizer steps 1..`--steps` from the plan's initial state (default 20, floor 2). Nothing binds the device's corpus,
  its step count or its later trajectory (pack_update checks the plan hash only; documented, docs/formats.md:54).
- **Which arithmetic:** a *model* (`LaneBackend`): bf16 round-to-nearest-even of a flagged GEMM's activation (matches
  `to_bf16_rne`, metal_kernels.h:3070-3080, and the int8 NT column-scale fold), then f32 products in `--lanes` strided accumulators +
  a pairwise tree; flagged tiled attention = the same lane reductions. The real kernels (Metal `matmul2d`, its split-K slabs,
  Accelerate SGEMM, the MMA attention tiles) sum in other orders; only `verify --observed` measures them, and it is optional (not
  required by pack_update or build.sh).
- **Error terms of the recorded bound (evidence only):** summation `gamma(n)·Σ|x|` (>= Higham's gamma_{n-1}); GEMM
  `gamma(K+1) + u_bf16·(1+gamma)` over `|bf16(A)|·|B|` with u_bf16 = 2^-8, u = 2^-24 — both valid for the bare reduction against
  f32 operands; evaluated in float64 with enough slack. Not included: the epilogue (admitted at :221-224) and any propagation to the
  instruction's output (S12b-1). int8/bf16 *weights* enter exact in both arms, as on the device.
- **Binding:** plan SHA-256 in the certificate, re-checked by `check_certificate`; attestation = plan SHA-256 + 64-bit seal +
  certificate SHA-256 (+ ` scope=cpu`), recomputed whole by build.sh; the runner admits a relaxed plan only when its seal equals the
  compiled-in one (contract.cc:446-472) and clears the bit off-CPU under a cpu scope (update_engine.cc:136-152). Read as coherent,
  with the hole in S12b-2. Worker threads: blocks are disjoint output rows, same adds per element — deterministic at any count
  (and tested bit-for-bit).

## Findings

### S12b-1 — MEDIUM — the grant is decided by one modelled summation order; the any-order bound never enters the verdict
- **Where:** tool/certify_numerics.py:905-966 (`refusal_reasons` reads `observed_rel` only); :365-369, :387-394, :400-436 (the bound
  is only `_note`d); the claim at :28-33 ("...so the certificate does not depend on the modelled schedule being the one a kernel
  author eventually picks") and docs/runtime.md:146 ("the plan's numerics certificate prices that difference").
- **Claim:** a site whose any-order bound is thousands of times the tolerance is granted — and attested — whenever the W-lane
  strided schedule happens to round well; the verdict flips with `--lanes` and says nothing about a kernel that sums in another order.
- **Triggering input (REPRODUCED):** flagged `gemm.nn` 1x1x4096, `A` = `+1e8` at rows 0,16,32,..., `-1e8` at rows 8,24,..., `1.0`
  elsewhere, `B` = ones. Same plan, same corpus, `--scope cpu --steps 2`:
  `--lanes 8` -> exit 0 **granted**, observed 0.0, any-order bound 3.5e+03 (tolerance 7.8e-03);
  `--lanes 1/2/4/16/32` -> exit 3 refused, observed 0.43 / 0.43 / 0.14 / 1.0 / 0.14. Default scope (bf16 model), `--lanes 8`:
  granted, bound 5.9e+04, attestation written. The tree's own test (certify_numerics_test.py:962-981) builds a vacuous bound, comments
  "vacuous: refuse-worthy", and asserts only that it exists.
- **Two further defects of the recorded bound (same reproduction):**
  (a) `_note` normalises by the *relaxed* result and drops the bound when that is zero (:366-367): at `--lanes 16` the line reads
  "observed 1.00e+00  any-order bound 0.00e+00" — a 100 % error beside a bound of zero;
  (b) it is per reduction, relative to that reduction's own result, never propagated to the instruction's output (softmax
  denominators, norm means, the GEMM epilogue), so `observed_rel <= bound_rel` is not a property the code keeps.
- **Why tests miss it:** every test asserts `observed_rel <= bound_rel` or `bound_rel > x` on benign fixtures; none asserts a refusal
  caused by the bound, none certifies one plan under two schedules, none has a zero relaxed result.
- **Evidence:** REPRODUCED (`repro_certify.py`, section "S12b-1").
- **Invariant:** for an order-only relaxation a grant must imply `bound <= tolerance` (bound relative to the exact output, never
  dropped), or the claim of schedule independence goes and a measured run of the shipping kernels (`verify --observed`) becomes a
  packing requirement.

### S12b-2 — MEDIUM (narrow) — the certificate hashes the plan and corpus files after the runs, not the bytes it measured
- **Where:** tool/certify_numerics.py:712 (`fx.Plan.load` reads the plan once, into `plan.blob`), :774-787 (both arms run — minutes
  to a quarter of an hour on a real model), :823 and :829 (`sha256_file(plan_path)` / `sha256_file(args.corpus)` re-read the files
  afterwards), :975 (`uncovered_sites` re-reads the file), :1057-1068 (`attestation_line` hashes file and seal again). The corpus is
  also parsed once per arm (`feed()`, :775), so the two arms need not see the same bytes; the source model is hashed at :719-721
  before the executors read it.
- **Claim:** a plan file replaced while `certify` runs gets a granted certificate and an attestation naming the *new* plan's SHA-256
  and seal over evidence measured on the *old* instructions; `check_certificate` passes and build.sh would compile the new seal in.
- **Scenario (REPRODUCED, replacement simulated in-process after optimizer step 1):** `hostile.seeu` certified alone -> exit 3
  (observed 1.0). `pkg_plan.seeu` (benign) certified while the file is overwritten with the hostile bytes -> exit 0 granted;
  `cert.plan.sha256 == sha256(hostile)`; recorded `plan_hash` `...1010` (old plan) against file seal `...2222`;
  `check_certificate(cert, file) == []`; attestation `... plan-seal=0000000000002222 ... scope=cpu` written. No check compares the
  recorded `plan_hash` with the file (`check_certificate` never reads it; only `check_observed` does, :1234-1237).
- **Why tests miss it:** no test changes a file during a run (`test_certify_verify_pack_and_void` recompiles after certify returns).
- **Evidence:** REPRODUCED (`repro_certify.py`, section "S12b-2").
- **Invariant:** hash the bytes executed (`plan.blob`, the corpus bytes the feeder parsed, read once for both arms), and hold the
  recorded `plan_hash` to the file's seal in `check_certificate`.

### S12b-3 — LOW — an all-zero exact output is skipped, whatever the relaxed result is
- **Where:** tool/certify_numerics.py:668-670 (`if scale == 0.0: if math.isfinite(worst): continue`).
- **Claim:** when the exact output tensor is exactly zero and the relaxed one is finite and non-zero, the instance contributes no
  error and the site is granted with `observed_rel` 0.0.
- **Triggering input (REPRODUCED):** flagged GEMM with `A` = `1e8, 1, -1e8, -1` at rows 0, 8, 16, 24 (one lane of 8), zeros
  elsewhere: exact product 0, relaxed product -1.0; `certify --scope cpu --lanes 8` -> exit 0 granted, 2 instances,
  `observed_rel 0.0`.
- **Why tests miss it:** `test_the_worst_instance_is_the_first_of_the_worst_errors` covers zero *error*, never a zero exact output
  with a non-zero relaxed one.
- **Evidence:** REPRODUCED (`repro_certify.py`, section "S12b-3").
- **Invariant:** a non-zero relaxed result against a zero exact one is an unbounded relative error: record inf (refuse) or hold an
  absolute floor.

### S12b-4 — LOW — distill_corpus: refusals raised below `distill()` as `ValueError` / torch errors escape `main`
- **Where:** tool/distill_corpus.py:612-619 (`except (DistillError, OSError)`), against the writer's refusals
  (tool/export_model.py:1281-1326, 1393-1438: every one a `ValueError`) and distill_corpus.py:325 (only `records.max() >= vocab`;
  a negative id is never checked before the teacher's embedding).
- **Claim:** these paths end in a traceback instead of the documented one-line refusal (the exit status is still 1).
- **Scenario:** `--sds` corpus holding a token id of -1 (`frontier_exec.Corpus` bounds ids only against a plan).
- **Evidence:** READ. **Invariant:** every refusal of the pass is one `distill_corpus: ...` line.

## distill_corpus.py — checked and found sound (READ; no numerical defect found)
- Position alignment: teacher input `[context ; record[:-1]]`, logits taken at the S record positions (cached: positions
  `ctx..ctx+S-1`, :283-293; uncached: `logits[:, ctx:]`, :296-302); mix labels `record[1:]` (:426), row-major like the logits
  reshape (:430) — the student's shifted-label view.
- Temperature: the f32-rounded T (:510) divides float64 logits (:246-247); the header stores the same bits.
- Top-k: `torch.topk(k+1)` + boundary-tie detection (:201-207) + `_canonical_rows` for tied rows (:171-183); `k == V` path
  (:197-199). Rest = direct float64 sum over the non-kept classes (:259-260), never `1 - kept`; no renormalisation is applied
  (kept + rest = 1 by construction).
- Mixed target (`--distill-weight`): mixed before the cut, T = 1 enforced (:601-604); equals the composite objective's gradient
  only when the label is in the teacher's own top-k — the docstring says so (:35-37).
- Storage: f32 probabilities/rest re-checked by the writer (finite, in [0,1], sum within (k+2)·2^-22, canonical order on the stored
  values); float64 -> f32 rounding stays far inside that.
- Threads: blocks write disjoint rows, exceptions surface in block order (:261); the cache is deep-copied per batch and re-verified
  on the last batch (:376-389). The corpus bytes depend on `--batch` and `--device` (recorded in the sidecar).
- Not checkable here: HuggingFace cache semantics (`batch_repeat_interleave`, `position_ids` with a cache) — the built-in cache
  check is the guard. `--cache-tolerance` is absolute on logits (1e-3 by default) whatever T is: at T = 1e-3 it admits a shift of
  1.0 in z/T.

## Performance (algorithmic)
- certify_numerics.py:427-435 — every relaxed GEMM also computes `|A| @ |B|` in float64 for a bound no verdict reads: two float64
  copies of the frozen weight per instance per step (about 2 GB transient at an 896 x 151,936 head) plus a dgemm of the same shape;
  the `swapaxes` at :427 and :434 cancel each other. Win: cache `|W|` per frozen ref, or skip when the bound is not enforced;
  measure peak RSS and wall time of one certify at the head's shape.
- certify_numerics.py:635-640 — under the flagged family every evidence-only site (softmax over the vocabulary, norms) is still run
  twice per instance (lane + exact). Win: skip or sample the dry pass for sites that are neither enforced nor flagged; measure the
  per-opcode time split.
- certify_numerics.py:382 — `np.cumsum(...)[..., -1, :]` materialises the whole prefix-sum array to keep its last row; a sequential
  per-lane `np.add.reduce(..., dtype=float32)` over a strided view (to be checked for the same order) would halve the traffic.
- certify_numerics.py:774-787, :823, :829, :975, :1061-1062, :1121 — the corpus is parsed and checked twice and the plan file is
  read or hashed five times; one read + hashing the loaded bytes also closes S12b-2.
- distill_corpus.py:246-260 — nothing to report: 32-row float64 blocks, `topk(k+1)` is O(V) a row.

## Tests that cannot fail / coverage holes
- certify_numerics_test.py (read in FULL):
  - `certificate()` / `granted()` (:53-81) build every positive-path certificate with `cn.conclude`, so "a granted certificate
    verifies" (:100-102) compares `refusal_reasons` with itself; the negative paths (:125-239) do pin expected messages.
  - `test_lockstep_sees_cancellation_at_the_site_that_owns_it` (:962-981) and
    `test_the_any_order_bound_bounds_every_schedule` (:878-897, "every schedule" = lane counts of one strided family) leave S12b-1
    untested; every `observed_rel <= bound_rel` assertion in `CertifyPlansTest` is on toy fixtures.
  - `RelaxedModelTest` skips without NumPy; `CertifyPlansTest` — every end-to-end certify/verify/pack/build.sh test (:1093-1821) —
    skips without built C++ tools (`fixtures.HAVE_CPP`); the Metal sub-test skips without a device (:1720-1724). On a bare
    interpreter only `CertificateTest` and `WorkerCountTest` run.
  - `check_observed` holds `cpp_relaxed_executed > 0` report-wide only (tool :1256-1278; tests :365-367, :402-403 pin "one is
    enough" and "a certified site that ran exact is a valid observation"): a CPU+Accelerate diff verifies a scope-all certificate
    whose attention sites and Metal bf16 kernel never ran relaxed.
  - No test replaces a plan/corpus during a run (S12b-2) or feeds an all-zero exact output (S12b-3).
- From greps only (files not read):
  - distill_corpus_test.py:106 — the one class testing `tool/distill_corpus.py` (18 tests) is skipped whole without torch,
    transformers and tokenizers, and `canonical_top_k` itself imports torch, so the top-k cut has no tier-0/1 test
    (ctx_kl_reference_test.py also names `distill_corpus`; how it uses it was not read).
  - ctx_kl_reference_test.py:488-491 — `try: backends.append(fx.TorchBackend("cpu")) except ImportError: pass`: the torch arm of
    that comparison disappears silently (the test passes on numpy32 alone, no skip reported).
  - masked_loss_test.py:121-122 and torch_step_test.py:283-294, :437-438 skip (visibly) without torch / transformers / built tools.
  - Golden vectors: `make_ctx_kl_vectors.py` is standard library only (`decimal`, 60 digits; imports nothing from `tool/`), so the
    reference is independent of the implementation; its docstring says the committed file is byte-compared with a fresh run
    (ctx_kl_vectors_test.py) — not verified by reading.

## Coverage
| File | Read |
|---|---|
| tool/certify_numerics.py | FULL |
| tool/distill_corpus.py | FULL |
| test/tool/certify_numerics_test.py | FULL |
| test/fixtures/golden/make_ctx_kl_vectors.py | PARTIAL (lines 1-46, imports) |
| test/tool/ctx_kl_reference_test.py | PARTIAL (lines 484-496; grep of skips/imports) |
| test/tool/distill_corpus_test.py | PARTIAL (lines 100-112; grep of test names, skips) |
| test/tool/torch_step_test.py | PARTIAL (lines 283-294, 430-437; grep of skips) |
| test/tool/relaxed_gate_test.py | NOT READ (grep of skips/imports only) |
| test/tool/ctx_kl_corpus_test.py | NOT READ (grep of skips/imports only) |
| test/tool/ctx_kl_run_test.py | NOT READ (grep of skips/imports only) |
| test/tool/ctx_kl_vectors_test.py | NOT READ (grep of skips/imports only) |
| test/tool/masked_loss_test.py | NOT READ (grep of skips/imports only) |
| test/fixtures/golden/ctx_kl_vectors.txt | NOT READ |
| test/support/ctx_kl_vectors.h | NOT READ |

Totals: 3 FULL, 4 PARTIAL, 7 NOT READ of 14. Findings: 0 HIGH, 2 MEDIUM, 2 LOW (3 reproduced, 1 read).
