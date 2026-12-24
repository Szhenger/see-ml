## Executed loops, 2026-12-22

> **First pass only, superseded.** This file was written with the first four loops and not corrected
> afterwards; `../COMPACTION-SUMMARY.md`, sections 3 to 7, is the record. What is wrong below:
> B2 is half done, not done (its two missing load rules are not written); A3 and A4 were executed later
> the same day (#288, #289) and are neither "not started" nor held until PR #282 merges; A1's rule is
> also named in the compile report; the red CI jobs were macOS runners and one Linux toolchain install;
> and B1/B2's "before" is S07's own measurement (M2 = the emit bound and alignment deleted together,
> against all 34 suites; each `Disjoint()` site against five suites, and the 24 surviving sites
> dropped together against 34, `../findings/S07-verifier-loader.md`),
> which leaves out the separate emit-alignment mutant: it also survives at 46fd26c
> (`b-mutation-gate-before-46fd26c.log`, 28 survivors). The "after" is not the same mutants:
> `mutation_gate.py` splits M2 in two and runs each mutant against the one suite that owns its rule
> (`../COMPACTION-SUMMARY.md`, section 3).

Three things were put right before the first change, on the advisor's check of the plan.

- **The reconciliation was redone.** The 2026-12-21 search of earlier reports had searched nothing: the shell
  passed the file list as one word, and every pattern came back empty, control included had there been one.
  Redone over 77 files with a control pattern that must hit: seven MEDIUMs were known and still open
  (REPORT.md, "Reconciliation"). The summary's earlier "none reported before" was wrong and is corrected.
- **Fix work is cut from `origin/main`** in its own worktree, `ri-exec`; the review branch, which carries the
  findings, stays local.
- **Gate 5c got its baseline first.** `gate.sh` exports the two demo models, compiles 14 plan variants
  (8 MLP, 6 decoder) and runs each at 1, 3 and 8 threads: 60 digest lines. Taken at 46fd26c; a second run
  printed the same 60 lines. Four decoder variants (cached, tiled, rematerialized, adapter-only) commit one
  hash, as the documents claim.

One row per pass of RI-LOOP. Every gate ran on this host with the pinned Python stack
(CPython 3.14.7, NumPy 2.5.3, torch 2.14.0); the build is the shell driver with `-Werror`.

| Item | Class | Witness, red on 46fd26c | Change | Gate outputs | Pull request |
|---|---|---|---|---|---|
| **C1** a probe cannot fail its run (B-1, S08b-8) | P | three tests in `gpu_state_test.py`: `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe4` from a real child process; `TypeError` in `describe`; the guard's reason | `_run` decodes with replacement; `stop()` turns anything a probe raises into an unavailable reading; `describe()` handles a reading with no numbered state | witness green, red again with `gpu_state.py` reverted; 34 C++ suites / 747 tests; Python 431 tests, 0 skips; ruff, mypy clean; 60 of 60 digest lines equal | #284 (draft) |
| **A7** the input contract (S01-1, S03-1 = S01-2) | B0 | two tests in `parser_test.cc`, six cases, all accepted by `sema::VerifyModel`: inputs `[-1,3,4]`, `[7,4]`, `[4]`; a constant with `byte_size 0`, one holding 4 bytes more than its dims, one 4 fewer | `SeedShapes` refuses an input that is not `[-1]` or `[-1, width]`; a constant's `byte_size`, payload and dims' bytes must be equal | witness green; full build; 34 suites / 749 tests; Python 427; clang-format 19 clean; 60 of 60 digest lines equal | #285 (draft) |
| **B1/B2** guard tests (S07-2, S07-3, S07-4) | T | the mutants: 24 of 39 `Disjoint()` sites, both label-bound mutants and the emit-entry bound survive every suite | three tests, no product byte: every written operand laid over each sibling; emit entries at, past and wrapping the arena's end; a one-class backward softmax planted in each program | the same mutants again: 35 of 39 killed, the 4 survivors are the one-operand opcodes; label-bound (both), emit bound and emit alignment killed; 34 suites / 750 tests; the two suites at 1, 3, 8 threads; Python 427; 60 of 60 digest lines equal | #286 (draft) |
| **A1** independent starts, opt-in (S02-2) | B1 | the real compiler at seeds 42 and 43 on the demo decoder: under the current rule more than half of seed 43's start matrices are seed 42's bytes; over seeds 0..1023 × 256 adapters the current rule's narrowest gap between two streams is 0 draws | `--lora-streams sum\|independent`: `AdapterStreamSeed` mixes seed and index through splitmix64 twice; the recipe line is written only off the default; Python twin `seeml_stream_key`; ABI manifest and documents | independent keys all distinct, narrowest gap 249,223,804 draws (no two streams of up to 2^26 elements share a draw); plans at seeds 42 / 43 share no start matrix; the twin accepts the plan's own rule and refuses the other; naming `sum` gives the plan and recipe hash of naming nothing; 60 of 60 baseline digest lines equal; the new rule's plans commit one hash at 1, 3, 8 threads; 34 suites / 751 tests; Python 429; clang-format, ruff, mypy clean | #287 (draft) |

What the loop caught in its own run:

- A1's default is **not** flipped. The witness for an opt-in rule cannot be "red on main, green after" on the
  default path: the default still has the defect, on purpose, until decision E1. The record says so instead of
  claiming the item closed.
- A7's second witness case changed the fix. A zero-width constant that an existing test relies on would have
  been refused by a stricter rule; the rule became "declared size = payload = dims' bytes", not "dims positive".
- B1/B2 is the one class where the witness is not a test. On main the three new tests pass; what is red on
  main is the mutant, and the gate is the mutant run repeated.
- Two CI jobs showed red on the first two pull requests. Both were macOS jobs cancelled before any step ran
  (no runner took them); they were re-run, not explained away.
- The search slip of 2026-12-21 (a shell that does not split an unquoted variable) recurred once in this
  pass, in a formatter call, and failed loudly there. File lists now go through `xargs`.

### Where the items stand against the design

| Stage | Closed | Executed, waiting on a decision or a merge | Not started |
|---|---|---|---|
| A validity | — | A7 (#285), A1 opt-in (#287; default = E1) | A2 (E2), A3, A4, A5, A6, A8 |
| B guards | — | B1, B2 (#286) | B3, B4, B5, B6, B7 (E3), B8 |
| C measurement | — | C1 (#284) | C2, C3, C4 |
| D scale | — | — | D1 … D5 |

Held on purpose: A3, A5, A6 and the runner LOWs touch `update_engine.cc`, `update_main.cc` and the frontier
tests that PR #282 also edits; they go after it merges. B5's CMake half cannot be checked on this host (no
CMake, no libFuzzer), so it was not sent to CI unverified.
