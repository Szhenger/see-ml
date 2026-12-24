# Reviewer brief — SeeML from-scratch code review, 2026-12-21

Tree: /Users/szhenger/SeeAI/see-ai/.claude/worktrees/review-2026-12-21 at commit 46fd26c (origin/main).
Work ONLY in this directory. Never read or grep /Users/szhenger/SeeAI/see-ai/.claude/worktrees/* other
than this one, nor the parent checkout (it is a stale October branch).

SeeML is a compiler + runtime for on-device model updates (training steps): a compiler (compiler/) lowers
a model (.smf) + dataset (.sds) + recipe into an update plan (instructions over an arena), a runtime
(runtime/) validates, loads and executes the plan on CPU or Metal with checkpoints, and Python tools (tool/)
export models, certify numerics, pack and run experiments. source/ is shared between compiler and runtime.
SPECIFICATION.md and docs/{compiler,runtime,formats,usage,workflows}.md are the CLAIMED contract: read the
parts relevant to your slice and hold the code to them.

## Rules
- FROM SCRATCH: do not read out/ (other than your own files below), docs/ledger/, docs/journey.md,
  docs/next-project/, git log messages, or any memory/notes. Judge the code as it is.
- READ-ONLY on tracked files. Do not build, do not touch build/ (a build is running there). You MAY write
  scratch programs under out/review-2026-12-21/scratch/<slice>/ and compile them standalone (clang++ -std=c++20 -I.
  for header-only pieces) or run python3 tools with outputs directed to that scratch dir, to REPRODUCE a
  suspected defect. Reproduction beats argument.
  (Erratum, 2026-12-23: -std=c++20 cannot compile the tree's headers, which use std::expected; build.sh
  uses -std=c++23. The line above is left as the reviewers received it.)
- No timing measurements (the host is on battery). Performance review is algorithmic: complexity, redundant
  passes/copies, dispatch counts, memory traffic, false sharing, allocation in hot loops, missed vectorization.
- Read every PRODUCT file in your slice IN FULL (lines are long; page through with offset/limit if needed).
  For TEST files: read enough to answer "what defect in the product code could these tests NOT fail on?" and
  say which you read in full and which you sampled.

## What to hunt (correctness first)
1. Bounds, sizes, integer overflow/truncation (size_t vs u32, products of dims), slot/arena overlap, aliasing.
2. Rounding and remainder handling in tiling, splits, chunking, thread partitioning; off-by-one at edges
   (0, 1, non-multiples, max).
3. Asymmetry between planes: an input the compiler refuses but the runtime/validator accepts (or the
   reverse); a rule stated in one place and enforced in another differently; python tool vs C++ disagreement
   on a format.
4. Numerical algorithm errors: wrong gradient, wrong reduction/normalization, order-of-summation claims
   (bit-identity) that the code cannot keep, bias-correction, epsilon placement, masks, NaN/Inf handling.
5. Durability/resume: write order, fsync, partial files, checkpoint/plan identity mismatch, state not restored.
6. Determinism: unordered containers, thread-count dependence, uninitialised memory, time/addr dependence.
7. Error handling: unchecked return values, exceptions across boundaries, exit codes, silent fallbacks.
8. Gates/tests that cannot fail: assertions that are vacuous, skipped silently, compare a value with itself,
   or tolerances so wide that a real defect passes.
9. Undefined behaviour: signed overflow, misaligned/aliasing reads, lifetime, data races.

## Deliverable
Write out/review-2026-12-21/findings/<SLICE>.md with:
- `## Findings` — each: ID (<SLICE>-N), severity HIGH (wrong results / memory unsafety / data loss reachable
  from supported use) | MEDIUM (reachable but narrow, or a gate that cannot fail on a real defect class) |
  LOW; file:line; the claim in one sentence; a CONCRETE triggering input or scenario; why existing tests miss
  it; evidence level: REPRODUCED (give the command/scratch file) | READ (certain from the code) | PLAUSIBLE
  (needs checking — say what check); the invariant that should hold.
- `## Performance (algorithmic)` — each: file:line, what is redundant or super-linear, the expected win and
  how one would measure it.
- `## Tests that cannot fail / coverage holes`
- `## Coverage` — table: every file of the slice → FULL | PARTIAL (which lines) | NOT READ.
Do not pad: no style nits, no speculative findings without a named input. Fewer true findings beat many
doubtful ones. If the slice is clean, say so and say what you checked.
Reply to the caller with a ≤300-word summary: counts by severity, the top findings with file:line and
evidence level, and the coverage totals.
