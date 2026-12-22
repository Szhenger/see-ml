# Compaction summary — the Research Instrument subproject (RI)

State on 2026-12-22: the from-scratch review of main 46fd26c is complete, the subproject is designed, and
four of its items have been taken through the loop and are open as draft pull requests #284–#287.
Nothing is merged. No accepted model's plan or committed bits move: #285 newly refuses malformed inputs
the compiler used to accept, #287 adds a rule behind a flag, #286 is tests, #284 is a Python tool. The review's own files (`REPORT.md`,
`SUBPROJECT.md`, `findings/`, this file) are committed locally on `worktree-review-2026-12-21` and were
not pushed.

## 1. The procedure that produced the design (input → procedure → check → result)

1. **Pin.** `origin/main` 46fd26c → a fresh worktree → `git log -1` → reviewed there only.
2. **Baseline.** `SEEML_BENCH=1 SEEML_ACCELERATE=1 sh build/build.sh` → 34 C++ suites, 747 tests, 0
   failures; Python under the project venv 427 tests, 8 errors, all one defect (B-1).
3. **Partition.** `slice.py` → every tracked file in exactly one of 18 slices; it prints `UNASSIGNED []`.
4. **Review.** One independent reviewer per slice and one for the PR #282 diff, given `BRIEF.md` only →
   `findings/<SLICE>.md`. Reported: 0 HIGH, 27 MEDIUM, 91 LOW, plus B-1 from the baseline. Twelve of
   the nineteen reviews were time-boxed to about a quarter of an hour each after a usage-limit
   interruption; step 5 shows what that cost.
5. **Coverage.** `coverage_diff.py` diffs each reviewer's table against its manifest → 202 of 205 product
   files read in full (the three others are two generated files, machine-compared, and one shell script);
   of 98 test and test-support files, 38 in full, 23 in part, 37 not read.
6. **Verify.** Every MEDIUM read by me at its cited lines; two reproductions re-run; one finding checked
   against the reference → 1 downgraded (S06-1), 2 merged into one root cause, 1 already on the roadmap.
7. **Reconcile.** Search of the 77 files of seven earlier reviews, with a control pattern that must hit →
   seven MEDIUMs were known and still open, the rest new (`REPORT.md`, "Reconciliation"). The first search,
   on 2026-12-21, searched nothing and its "none reported before" was wrong.
8. **Design.** `SUBPROJECT.md`: four root-cause classes, one loop, stages A–D with a close condition per
   item, five decisions for the owner.

## 2. The loop every item runs

```
RI-LOOP(item):
  1 STATE     the violated invariant, with file:line and the triggering input
  2 WITNESS   the smallest test that is red on main because of it; for a guard, a mutant that survives
  3 CLASSIFY  B0 bit-preserving · B1 plan-moving · T test-only · P Python plane
  4 CHANGE    the smallest patch; B1 keeps the old behaviour reachable and named
  5 GATE      a witness green, red again when the change is reverted
              b 34 C++ suites and the Python suite under the pinned stack, 0 failures, 0 new skips
              c B0: fixture plan digests and commits at 1, 3, 8 threads equal the baseline
                B1: the old flag reproduces the old digests   T: the mutants die   P: a teeth test
              d cost: the item's counter did not rise
  6 RECORD    the commands and their outputs
  7 CONTROL   (validity and measurement items) again under a second seed or order, with n
  CLOSE when 5a–5d hold and 6 is written; otherwise the item says which gate failed
```

## 3. Executed loops, 2026-12-22

Three things were put right before the first change, on the advisor's check of the plan.

- **The reconciliation was redone** (step 7 above).
- **Fix work is cut from `origin/main`** in its own worktree, `ri-exec`. The review branch, which carries
  the findings, stays local.
- **Gate 5c got its baseline first.** `ri-2026-12-22/gate.sh` exports the two demo models, compiles 14 plan
  variants (8 MLP, 6 decoder) and runs each at 1, 3 and 8 threads: 60 digest lines
  (`baseline-digests-46fd26c.txt`). A second run printed the same 60 lines. Four decoder variants
  (cached, tiled, rematerialized, adapter-only) commit one hash, as the documents claim.

One row per pass of the loop. Every gate ran on this host with the pinned Python stack (CPython 3.14.7,
NumPy 2.5.3, torch 2.14.0); the build is the shell driver with `-Werror`.

| Item | Class | Witness, red on 46fd26c | Change | Gate outputs | Pull request |
|---|---|---|---|---|---|
| **C1** a probe cannot fail its run (B-1, S08b-8) | P | three tests in `gpu_state_test.py`: `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe4` from a real child process; `TypeError` in `describe`; the guard's reason | `_run` decodes with replacement; `stop()` turns anything a probe raises into an unavailable reading; `describe()` handles a reading with no numbered state | witness green, red again with `gpu_state.py` reverted; 34 C++ suites / 747 tests; Python 431 tests, 0 skips; ruff, mypy clean; 60 of 60 digest lines equal | #284 (draft) |
| **A7** the input contract (S01-1, S03-1 = S01-2) | B0 | two tests in `parser_test.cc`, six cases, all accepted by `sema::VerifyModel`: inputs `[-1,3,4]`, `[7,4]`, `[4]`; a constant with `byte_size 0`, one holding 4 bytes more than its dims, one 4 fewer | `SeedShapes` refuses an input that is not `[-1]` or `[-1, width]`; a constant's `byte_size`, payload and dims' bytes must be equal | witness green; full build; 34 suites / 749 tests; Python 427; clang-format 19 clean; 60 of 60 digest lines equal | #285 (draft) |
| **B1**, and B2 in part (S07-2, S07-3, S07-4) | T | the mutants: 24 of 39 `Disjoint()` sites, both label-bound mutants and the emit-entry bound survive every suite | three tests, no product byte: every written operand laid over each sibling; emit entries at, past and wrapping the arena's end; a one-class backward softmax planted in each program | the same mutants again (`b-mutation-gate.log`): 35 of 39 killed, the 4 survivors are the one-operand opcodes; label-bound (both), emit bound and emit alignment killed; 34 suites / 750 tests; the two suites at 1, 3, 8 threads; Python 427; 60 of 60 digest lines equal. B2's two missing rules (no eval or merge write into the persistent segment; an unknown `label_kind` refused) are not written | #286 (draft) |
| **A1** independent starts, opt-in (S02-2) | B1 | the real compiler at seeds 42 and 43 on the demo decoder: under the current rule more than half of seed 43's start matrices are seed 42's bytes; over seeds 0..1023 × 256 adapters the current rule's narrowest gap between two streams is 0 draws | `--lora-streams sum\|independent`: `AdapterStreamSeed` mixes seed and index through splitmix64 twice; the recipe line is written only off the default; the compile report names the rule off the default and `frontier_run.py` reads it from the package; Python twin `seeml_stream_key`; ABI manifest and documents. The plan itself carries the rule only inside its recipe hash | independent keys all distinct, narrowest gap 249,223,804 draws (no two streams of up to 2^26 elements share a draw); plans at seeds 42 / 43 share no start matrix; the twin accepts the plan's own rule and refuses the other; naming `sum` gives the plan and recipe hash of naming nothing; 60 of 60 baseline digest lines equal; the new rule's plans commit one hash at 1, 3, 8 threads (`a1-stream-digests.txt`); 34 suites / 751 tests; Python 429; clang-format, ruff, mypy clean | #287 (draft) |

What the loop caught in its own run:

- **A1's default is not flipped.** The witness for an opt-in rule cannot be "red on main, green after" on
  the default path: the default still has the defect, on purpose, until decision E1. The item is recorded
  as executed, not closed.
- **A7's rule was shaped by an existing test.** `RejectsAnOutputThatIsNotRankTwoWithAStaticWidth` builds
  a zero-width constant that must still reach the output proof, so the rule is "declared size = payload
  = dims' bytes", not "dims positive".
- **A1 skipped a step of the loop, and the advisor's check caught it.** The first commit recorded the
  rule nowhere but the recipe hash. The follow-up names it in the compile report. Its own gate then
  failed once, correctly: the ABI manifest lists the report's rows and the committed one was a line
  short.
- **B1/B2 is the one class where the witness is not a test.** On main the three new tests pass; what is
  red on main is the mutant, and the gate is the mutant run repeated.
- **CI reds were read, not explained away.** Every red job on the four pull requests was a runner
  failure, none a test: macOS jobs cancelled after fifteen minutes with zero steps run, and one Linux
  job that failed installing its toolchain from an apt mirror. After reruns, at 12:00 on 2026-12-22:
  #284 and #285 are 15 of 15 green; #286 and #287 are 14 of 15. The one job that never ran on either is
  `e2e package (macOS, Metal backend vendored)`, cancelled before its first step on four attempts and
  on two.
- **The shell slip recurred twice.** An unquoted variable holding a list is one word in this shell. It
  emptied the 2026-12-21 search silently. In this pass it hit a formatter call, which failed loudly, and
  a merge-conflict check, which reported a conflict for every pair until a control (a branch against
  itself) was added. Lists now go through `xargs` or explicit arguments, and a check gets a control.

### Where the items stand against the design

| Stage | Closed | Executed, waiting on a decision or a merge | Not started |
|---|---|---|---|
| A validity | — | A7 (#285), A1 opt-in (#287; default = E1) | A2 (E2), A3, A4, A5, A6, A8 |
| B guards | — | B1 and half of B2 (#286) | B2's two missing rules, B3, B4, B5, B6, B7 (E3), B8 |
| C measurement | — | C1 (#284) | C2, C3, C4 |
| D scale | — | — | D1 … D5 |

Held on purpose: A3, A5, A6 and the runner LOWs touch `update_engine.cc`, `update_main.cc` and the
frontier tests that PR #282 also edits; they go after it merges. B5's CMake half cannot be checked on
this host (no CMake, no libFuzzer), so it was not sent to CI unverified.

Merge overlap, checked with `git merge-tree` and a control: the four branches merge cleanly with each
other and with PR #282. #284, #285 and #286 merge cleanly with PR #283; #287 conflicts with it in
`tool/frontier_run.py`, where both edit option help texts.

## 4. Not done

- No item is closed: the four are draft pull requests and nothing is merged. On #286 and #287 one macOS
  CI job has not run. The local gate on this Apple-silicon host builds and runs emitted packages, Metal
  included, but it is not that job's script.
- B2 is half done: its two missing load rules are not written, and the first (no eval or merge write
  into the persistent segment) needs a check against plans of older versions before it is enforced.
- No control run (loop step 7) for A1: the 2026-12-18 sweep's three starts were not rerun with
  independent streams, so whether its leads hold is unknown.
- Step 5d was not exercised: none of the four items has a cost counter.
- No timing anywhere: the host was on battery on both days.
- Not reproduced by me: the two S13b simulations, S13a-2, S13a-3. The S07 mutants were re-run only after
  the guard tests were added; the "before" numbers are the reviewer's.
- The mutation gate is a script in this folder (`mutation_gate.py`), not a tool in the tree (item B8).
- The roughly ninety LOW findings are untouched.

## 5. Decisions that are the owner's

- **E1 — the seed default.** Flip `--lora-streams` to `independent` (the old rule stays named, so recorded
  runs regenerate), and say whether the three 2026-12-18 starts are rerun before they are quoted.
- **E2 — accumulation under a mask.** The exact effective-batch mean, or the mean of means with the claim
  narrowed.
- **E3 — the certificate.** The any-order bound enters the verdict, or the schedule-independence claim is
  withdrawn.
- **E4 — file modes.** A durable replace keeps the destination's mode, or 0644 is documented.
- **E5 — the review's artifacts.** They are local; pushing them was blocked as a possible leak of unfixed
  findings.

## 6. Next

In the design's order: A4 (exporter parity measured on the written file; it needs a Python SMF reader,
which the tree does not have), then A3 and A6 once PR #282 has merged, then B3 and B4. C2 and every
timing wait for AC power.
