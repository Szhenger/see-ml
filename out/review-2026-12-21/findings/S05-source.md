# S05-source — findings

Tree 46fd26c. Slice: source/ (contract, identity, language, parallel, plan, recipe, statistics) and their
tests. Every PRODUCT file of the slice was read in full; three of the six test files were read in full and
three were sampled (time box — see Coverage). No HIGH or MEDIUM defect was found in the product code: the
slice is close to clean, and the four findings below are all LOW. What was checked and held is listed
under "Checked and found correct" so the absence of findings can be weighed.

## Findings

### S05-source-1 — LOW — source/parallel/parallel_for.h:55-67, source/parallel/parallel_for.cc:241-248
**Claim.** The chunk count `(n + g - 1) / g` wraps for a large grain, so `ParallelFor(n, grain, body)`
with `grain > SIZE_MAX - n + 1` computes ZERO chunks and returns without ever running `body`, silently.
`ParallelChunkGrain`'s `n + kMaxParallelChunks - 1` wraps the same way for n within 255 of SIZE_MAX,
which breaks the 256-chunk cap (`ParallelChunkCount(SIZE_MAX, 1)` = SIZE_MAX); that one needs an
impossible n.
**Trigger.** `ParallelFor(100, SIZE_MAX, body)` — the natural spelling of "never split this loop".
Both the inline path (`for c < 0`) and the pooled path (`job.chunks = 0`; the wait predicate
`done == chunks` holds at once) skip the body.
**Reach.** None today: all 58 call sites pass a constant or `RowGrain(cols, kGrain*)`. It is an API edge
that turns a caller's "serial" into a no-op with no error, in the substrate every kernel stands on.
**Why tests miss it.** `ChunkCountNeverExceedsTheCap` probes n up to SIZE_MAX/2 with grain 1; the only
grain above n any test passes is `ParallelChunkCount(1, 100)`.
**Evidence.** REPRODUCED — `out/review-2026-12-21/scratch/S05-source/chunk_overflow.cc`
(`clang++ -std=c++20 -I. -O1 chunk_overflow.cc source/parallel/parallel_for.cc`): prints
`ParallelFor(100, SIZE_MAX): body calls = 0 (expected 1)` and
`ParallelChunkCount(SIZE_MAX, 1) = 18446744073709551615 (cap 256)`; the static_asserts pin the boundary
(`ParallelChunkCount(100, SIZE_MAX - 99) == 1`, `(100, SIZE_MAX - 98) == 0`).
**Invariant.** For n > 0 and every grain, ParallelChunkCount(n, grain) is in [1, 256] and every index of
[0, n) is visited once. (`n / g + (n % g != 0)`, and `n / 256 + (n % 256 != 0)` for the cap.)

### S05-source-2 — LOW — source/parallel/parallel_for.cc:29-42 vs source/parallel/parallel_for.h:69-74
**Claim.** `kMaxParallelThreads` (4096) is documented as "the one bound" every `--threads` is held to, but
the `SEEML_THREADS` environment variable goes around it: any positive `long long` becomes the pool width,
and `SpawnWorkersLocked` then creates threads until `std::thread` throws.
**Trigger.** `SEEML_THREADS=1000000 <runner> ...`: the first multi-chunk ParallelFor spawns workers up to
the process's thread limit; every later `Run()` retries the spawn (one failed thread creation per job —
the top-up loop's design), and whatever else needs a thread afterwards fails instead of the pool.
**Why tests miss it.** No test sets `SEEML_THREADS` (parallel_for_test.cc only uses
`SetParallelThreadCount`).
**Evidence.** READ.
**Invariant.** Every source of the pool width is held to the same bound.

### S05-source-3 — LOW — source/recipe/recipe.h:601-721 (ResolvedText / RecipeHash)
**Claim.** The recipe hash does not cover four `UpdateConfig` inputs that change the plan:
`optimizer.beta1`, `optimizer.beta2`, `optimizer.eps` (header bytes and the step arithmetic) and
`emit_optimizer` (whether the program steps at all). source/plan/metadata.h:26-32 says the recipe hash
with the header's hashes "is every input of the fine-tune, hashed".
**Trigger.** Library use only — none of the four is a recipe field or a flag, so no command line reaches
it: two configs that differ in `beta2` compile two different plans that carry one `recipe_hash`.
**Why tests miss it.** `EachFieldMovesItsOwnLineOfTheResolvedTextAndNoOther` (recipe_test.cc:458) walks
`kFields` only; no test changes a config member outside the table and asks whether the text moved
(grep: no `beta1`, `beta2`, `eps` or `emit_optimizer` in recipe_test.cc).
**Evidence.** READ.
**Invariant.** Two configs with one resolved text compile one plan (same model and corpus) — or
`ConfigViolation` refuses a config whose untabled members left their defaults.

### S05-source-4 — LOW — source/contract/plan_contract.h:159-164, 222-235 (with runtime/loader/plan_loader.cc:288)
**Claim.** No rule refuses an unknown `PlanHeader::label_kind`. The shared header contract holds the
label slot for every nonzero kind and the slot's size only for kind 1; the loader refuses the sibling
words (`input_kind > 1` runtime/loader/plan_loader.cc:288, `optimizer_kind` and `lr_schedule`
runtime/loader/contract.cc:55-64), but a
grep of runtime/ and source/ for a `label_kind` range check finds only the dataset's own.
**Trigger.** A sealed plan with `label_kind = 7` and an otherwise valid label slot passes
`PlanHeaderViolation`. Reach is small: a fed run is refused later by `CorpusGeometryViolation`
(plan_contract.h:386-388 / 401), and an unfed slot is the loader's zeros — no memory-safety consequence
was found; the defect is that a corrupt header word is reported late (as a dataset mismatch) or not at
all on a run that stages nothing.
**Why tests miss it.** There is no rule to pin; not searched further in the fuzz corpus (time box).
**Evidence.** READ (for the header contract and the grep); PLAUSIBLE for "loads end to end" — the check
is to flip the word in a valid plan, reseal, and run `seeml-plan-probe` on it.
**Invariant.** Every enumerated header word is refused at load when it holds a value outside its enum.

## Performance (algorithmic)

- source/parallel/parallel_for.cc:135, 188-214 — every job wakes the whole pool (`notify_all`) whatever
  its chunk count. A 2-chunk job on a T-wide pool wakes T-1 workers; each reacquires `mutex_` to register
  as a holder, finds no chunk, and the last one out takes `mutex_` again to notify; the submitter cannot
  return until every registered holder has detached. Per-job cost is O(T) lock acquisitions and context
  switches, independent of the work, and the CPU kernels issue one ParallelFor per instruction (58 call
  sites, several over small n such as `ParallelFor(K, 16, ...)`). Expected win: wake
  `min(chunks - 1, T - 1)` workers. Measure (on AC power) wall time and mutex acquisitions per job for a
  2-chunk job at T = 10 against a 256-chunk job, and a small-model step's time at T = 10 vs T = 2.
- source/contract/split.h:62-78 — `HeldOutIndices` materialises the full permutation (8·n bytes) and runs
  the whole Fisher–Yates to keep k indices; the device repeats it at each load of a split plan. Linear;
  at 10^7 records an 80 MB transient. The function is frozen by the plan contract (the header's hash
  names its output), so this is a note, not a proposal.
- source/identity/hash.h:142 — the one chunk overlapping the seal is copied whole to be patched (1 MiB;
  size/256 above 256 MiB). Negligible beside the hash pass itself.

## Tests that cannot fail / coverage holes

- test/source/identity/hash_test.cc:31-55 — `SerialReference` is built from the primitives under test
  (`StripedFnv1a64`, `FnvMixWord`, `ParallelChunkGrain`), so `MatchesSerialDefinitionAcrossThreadCounts`
  proves thread-count invariance and nothing else: a wrong prime, lane seed, tail rule or fold order
  passes. The only literal known-answer for ContentHash64 in the slice is the 24-byte split fixture
  (split_test.cc:76) — one chunk, no striped tail. No literal pins a multi-chunk digest or a size with
  `size % 8 != 0`. `Fnv1a64` has no caller in the tree and no test.
- No test reaches the grain raise above 256 MiB (`ParallelChunkGrain` cap > 1 MiB), the one place the
  three implementations of the geometry (hash.h, `runtime/storage/durable_io.cc:HashFileContent`,
  `tool/seeml/content_hash.py`) could part. All three compute it by the same formula (READ).
- test/source/parallel/parallel_for_test.cc:158-179 — the exception test throws from chunk 0 only, which
  the submitting thread claims (it starts draining before a worker can wake), so the worker-side capture
  (an exception on a pool thread; `std::terminate` if it escaped `DrainJob`) is effectively never run.
  It pins no thread count either: on a 1-core host it exercises the inline path alone.
- parallel_for: no test of `SEEML_THREADS` parsing, of a grain above n (finding 1), or of two failing
  chunks.
- recipe: the `soft_k=` line of the resolved text has no test in the slice's two recipe test files; the
  five pass-switch lines are covered through the CLI only (test/tool/recipe_test.py:94-102).

## Checked and found correct

- bf16.h: round-to-nearest-even by the bias trick, NaN kept quiet (bit 6), ±FLT_MAX → ±inf, ±inf and ±0
  preserved, subnormals, no u32 wrap for any non-NaN input; `tool/frontier_exec.py:round_bf16` is the same
  rule. hash.h: FNV-1a 64 constants, low-byte-first folds (endianness-free), striped tail, size mixed at
  both levels, size 0, the seal straddling a chunk boundary or the blob's end.
- split.h vs `tool/frontier_exec.py:held_out_*` (seeding, modulo, f32 fraction, sort); both C++ callers
  guard the fraction before `HeldOutCount`'s float→u64 conversion (corpus_ingress.cc:228, the header
  contract), so its undefined behaviour for NaN / out-of-range is unreachable.
- bounds.h; schema.h (PlanHeader sums to 320 bytes with every u64 naturally aligned; EmitEntry 24);
  instruction.h (64-byte packed instruction, ref predicates on kNullRef, the 8-bit moment code/decode
  round trip and its float→u32 conversions, `AttnStatsStart`); opcode_names.h (0..60 all named);
  metadata.h bounds and ledger rules; smf_preamble.h bounds.
- parallel_for.cc park/wake protocol: publication and holder registration under one mutex, the
  last-holder notify, late and stale workers, nested calls on owner and worker threads, the
  release/acquire chain that orders `job.error` and chunk results before the submitter reads them — no
  lost wakeup or race found by reading.
- recipe.h / recipe_file.h: digit-only integers, strict floats (hex, whitespace, NaN/inf, f32 underflow,
  double rounding, -0), duplicate / unknown / nested keys, trailing content. The cross-field rules `Apply`
  does not hold are held by the driver (zero cosine floor: compiler/analysis/optimization/schedule.cc:31;
  a distillation loss without a teacher: compiler/driver/update_compiler.cc:302; masked loss off
  cross-entropy: :545), and the hash is taken over the RESOLVED config, after the ctx-kl temperature and
  top-k are the corpus's (:1912-1930).
- model_format.h `DefaultInitAllocator`: the one sizing call (model_reader.cc:212) is overwritten whole.
- plan_work.h and screen.h arithmetic (saturation, the binary-prefix carry, JSON escaping).

## Coverage

| File | Read |
|---|---|
| source/contract/bounds.h | FULL |
| source/contract/plan_contract.h | FULL |
| source/contract/split.h | FULL |
| source/identity/hash.h | FULL |
| source/identity/version.h | FULL |
| source/language/model_format.cc | FULL |
| source/language/model_format.h | FULL |
| source/language/smf_preamble.h | FULL |
| source/parallel/parallel_for.cc | FULL |
| source/parallel/parallel_for.h | FULL |
| source/plan/bf16.h | FULL |
| source/plan/config.h | FULL |
| source/plan/instruction.h | FULL |
| source/plan/metadata.h | FULL |
| source/plan/opcode_names.h | FULL |
| source/plan/schema.h | FULL |
| source/plan/update_types.h | FULL |
| source/recipe/recipe.h | FULL |
| source/recipe/recipe_file.h | FULL |
| source/recipe/run_flags.h | FULL |
| source/statistics/plan_work.h | FULL |
| source/statistics/screen.h | FULL |
| source/statistics/screens.h | FULL |
| test/source/contract/split_test.cc | FULL |
| test/source/identity/hash_test.cc | FULL |
| test/source/parallel/parallel_for_test.cc | FULL |
| test/source/recipe/recipe_test.cc | PARTIAL (lines 458-500, 536-568; the TEST names; grep for the cases named above) |
| test/source/statistics/screen_test.cc | PARTIAL (the TEST names; grep for the Bytes carry, saturation and the segment opcodes) |
| test/tool/recipe_test.py | PARTIAL (the test names; grep for the recipe_hash assertions) |

Outside the slice, read only as far as a suspicion needed: tool/seeml/content_hash.py (full),
tool/frontier_exec.py:135-160 and 900-950, runtime/storage/durable_io.cc:196-231,
compiler/frontend/ingressor/model_reader.cc:196-236, compiler/driver/update_compiler.cc:424-462 and
1906-1932, compiler/frontend/tokenization/corpus_ingress.cc:222-233, runtime/loader/contract.cc:96-112,
runtime/loader/plan_loader.cc:284-300.
