# Compaction summary: the Research Instrument subproject (RI)

State on 2026-12-24. The from-scratch review of main 46fd26c is complete, the subproject is designed,
and six of its items have been taken through the loop as pull requests #284–#289. One of them (A1) has
had its control run. The owner merged all six on 2026-12-23, with #282 and #283; main is b9db6a4. No
item is closed: step 6's ledger entry and documentation rows are in draft pull request #292, not yet
merged. After the merge, main's CI was red from a merge
resolution, fixed by draft pull request #290, and a second code review of this folder found defects in
the merged code of A1, A3 and A4, taken through the loop as draft pull request #291 (section 3,
"After the merge").

For an uninterrupted run, no accepted model's plan or committed bits move. What does move:

- #285 refuses malformed inputs the compiler used to accept.
- #287 adds a rule behind a flag.
- #288 changes which state a continued run commits, when a continuation stops for patience, and the
  bytes of a call's last-step checkpoint.
- #286 is tests; #284 and #289 are Python tools.
- #291, not merged: `--hf-parity` withdraws exports it used to leave on disk or certify, and the tools
  refuse a package that cannot name its stream rule where they used to assume `sum`.

The review's own files (`REPORT.md`, `SUBPROJECT.md`, `findings/`, this file) are committed on
`worktree-review-2026-12-21`, pushed to the repository on 2026-12-24 at the owner's word (E5).

## 1. The procedure that produced the design

1. **Pin.** `origin/main` at 46fd26c was checked out into a fresh worktree, confirmed with `git log -1`,
   and reviewed only there.
2. **Baseline.** `SEEML_BENCH=1 SEEML_ACCELERATE=1 sh build/build.sh` gave 34 C++ suites, 747 tests and
   0 failures. Python under the project venv ran 427 tests with 8 errors, all one defect (B-1).
3. **Partition.** `slice.py` matched each of the 857 tracked files to one rule (it prints
   `UNASSIGNED []`): 312 into 18 manifests (17 slices to review, plus `REF-docs`, the 9 contract
   documents) and 545 into an excluded bucket (`docs/ledger/` 429, `docs/next-project/` 47,
   `test/fuzz/seeds/` 43, and 26 READMEs, dot-files, `LICENSE`, `STYLE.md`, an empty root file `md`,
   `pyproject.toml` and the two `tool/requirements` files).
4. **Review.** One independent reviewer for each of the 17 slices and one for the PR #282 diff, each
   given `BRIEF.md` only, wrote `findings/<SLICE>.md`. They reported 0 HIGH, 27 MEDIUM and 91 LOW, plus
   B-1 from the baseline. Twelve of the eighteen reviews were time-boxed to about a quarter of an hour
   each after a usage-limit interruption; step 5 shows what that cost.
5. **Coverage.** `coverage_diff.py` diffs each reviewer's table against its manifest. 202 of 205 product
   files were read in full; the three others are two generated files, machine-compared, and one shell
   script. Of 98 test and test-support files, 38 were read in full, 23 in part and 37 not at all.
6. **Verify.** I read every MEDIUM at its cited lines, re-ran two reproductions and checked one finding
   against the reference. One was downgraded (S06-1), two merged into one root cause, and one was
   already on the roadmap.
7. **Reconcile.** A search of the 77 files of seven earlier reviews, with a control pattern that must
   hit, showed seven MEDIUMs were known and still open and the rest new (`REPORT.md`,
   "Reconciliation"). The first search, on 2026-12-21, searched nothing and its "none reported before"
   was wrong.
8. **Design.** `SUBPROJECT.md` holds four root-cause classes, one loop, stages A to D with a close
   condition per item, and the decisions for the owner.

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
  the findings, stayed local until the owner had it pushed on 2026-12-24 (E5).
- **Gate 5c got its baseline first.** `ri-2026-12-22/gate.sh` exports the two demo models, compiles 14 plan
  variants (8 MLP, 6 decoder) and runs each at 1, 3 and 8 threads: 60 digest lines
  (`baseline-digests-46fd26c.txt`). A second run printed the same 60 lines. Four decoder variants
  (cached, tiled, rematerialized, adapter-only) commit one hash, as the documents claim.

Every gate ran on this host with the pinned Python stack (CPython 3.14.7, NumPy 2.5.3, torch 2.14.0);
the build is the shell driver with `-Werror`. What each step of the loop returned, per item:

| Step | C1 | A7 | B1, half of B2 | A1 | A3 | A4 |
|---|---|---|---|---|---|---|
| 3 class | P | B0 | T | B1 | B0 | P |
| 2 witness on 46fd26c | 2 tests red, a third only on its reason | 6 cases accepted | 28 mutants survive | starts shared | 3 tests red | wrong file passes |
| 5a after the change | green, red on revert | 6 refused | 4 survive | none shared (opt-in) | green, red on revert | refused, red on revert |
| 5b C++ tests / Python tests | 747 / 431 | 749 / 427 | 750 / 427 | 751 / 429 | 750 / 427 | 747 / 432 |
| 5c digest lines equal | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 |
| 5d cost counter | none | none | none | none | evaluations per run equal | none |
| 7 control | none | none | not required | run, n = 3 starts | not run (two sweeps are its gate) | not run (two real models beyond the gate) |
| Pull request | #284 | #285 | #286 | #287 | #288 | #289 |
| CI checks green | 15 of 15 | 15 of 15 | 15 of 15 | 15 of 15 | 15 of 15 | 15 of 15 |

Step 6 was done in part for every item: the commands and their outputs are in each pull request's
description and in `ri-2026-12-22/`. The design also asks for an entry under `docs/ledger/` and the
roadmap line struck; both are in draft pull request #292 (2026-12-24): the ledger entry
`docs/ledger/ri-2026-12-22/`, the reference documents brought in line, and the roadmap's open items.

### C1: a probe cannot fail its run (findings B-1, S08b-8)

- **Witness.** Two tests in `test/tool/gpu_state_test.py` are red on 46fd26c because of the defect:
  `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe4` from a real child process, and `TypeError`
  in `describe` (`c1-witness-red.log`). A third, the guard's test, is red there only on its reason
  string: it injects the failure through `_read`, a seam 46fd26c does not have, so on main nothing
  raises. On the branch it has teeth: it errors with the guard removed.
- **Change.** `_run` decodes with replacement; `stop()` turns anything a probe raises into an
  unavailable reading; `describe()` handles a reading with no numbered state.
- **Gate.** Green, and red again with `gpu_state.py` reverted. Python 431 tests with 0 failures and 0
  skips: the baseline's 8 errors were this defect. ruff and mypy clean.
- **Control.** None: no seed or order enters a decoding rule.

### A7: the input contract (S01-1, S03-1 = S01-2)

- **Witness.** Two tests in `parser_test.cc`, six cases, all accepted by `sema::VerifyModel`: inputs
  `[-1,3,4]`, `[7,4]`, `[4]`; a constant with `byte_size 0`, one holding 4 bytes more than its dims, one
  4 fewer (`a7-witness-red.log`).
- **Change.** `SeedShapes` refuses an input that is not `[-1]` or `[-1, width]`; a constant's
  `byte_size`, payload and dims' bytes must be equal. One line in `docs/compiler.md`.
- **Gate.** All six refused. Full build, clang-format 19 clean. No fixture's digest moves.
- **Control.** None run.

### B1 and half of B2: guard rules a test can fail on (S07-2, S07-3, S07-4)

- **Witness.** The mutants. At 46fd26c, 24 of 39 `Disjoint()` sites and all four load-rule mutants
  (both label-bound mutants, the emit-entry bound, the emit alignment) survive the suite that owns
  them (`b-mutation-gate-before-46fd26c.log`). I ran this from this folder after the code review fixed
  the script's paths; it reproduces the reviewer's 24 of 39.
- **Change.** Three tests and no product byte: every written operand laid over each sibling; emit
  entries at, past and wrapping the arena's end; a one-class backward softmax planted in each program.
- **Gate.** The same mutants with the tests built (`b-mutation-gate.log`): 35 of 39 sites killed, and
  the four survivors are the one-operand opcodes, which have no sibling to overlap. All four load-rule
  mutants killed. The two suites pass at 1, 3 and 8 threads.
- **Not in it.** B2's two missing load rules are not written.

### A1: independent starts, opt-in (S02-2)

- **Witness.** The real compiler at seeds 42 and 43 on the demo decoder: under the current rule more
  than half of seed 43's start matrices are seed 42's bytes. Over seeds 0..1023 × 256 adapters the
  current rule's narrowest gap between two streams is 0 draws.
- **Change.** `--lora-streams sum|independent`. `AdapterStreamSeed` mixes seed and index through
  splitmix64 twice. The recipe line is written only off the default; the compile report names the rule
  off the default and `frontier_run.py` reads it from the package's `report.json`. Python twin
  `seeml_stream_key`, ABI manifest, documents. The plan itself carries the rule only inside its recipe
  hash, so a package compiled without `--report PKG/report.json` names no rule: `package_streams` then
  returns `sum` without a word, and `frontier_run.py torch --lora-init seeml` draws every start A of an
  independent package under the wrong rule (all 2,176 elements of a 15-adapter demo package differ; found
  by the code review of this folder, 2026-12-23). Only `--seeml-checkpoint` holds the draw to the plan.
  #287 does not fix this; #291 does.
- **Gate, new rule.** Keys all distinct, narrowest gap 249,223,804 draws, so no two streams of up to
  2^26 elements share a draw. Plans at seeds 42 and 43 share no start matrix. The twin accepts the
  plan's own rule and refuses the other. The new rule's plans commit one hash at 1, 3 and 8 threads
  (`a1-stream-digests.txt`).
- **Gate, old rule.** Naming `sum` gives the plan and recipe hash of naming nothing. Under the default
  the defect is still there, on purpose, until decision E1.
- **Re-measured after the code review.** The exit-code column of those digest lines was not the
  runner's. With the script fixed, on a fresh full build of the branch, the twelve runs exit 0 and the
  sixteen hashes are the recorded ones (`a1-stream-digests-rc.txt`).
- **Control.** Section 4.

### A3: a continued run knows its last step's score, on the cadence (S08a-1)

- **Witness.** Three tests in `update_engine_test.cc`, red on main's engine (`a3-witness-red.log`,
  `a3-patience-red.log`):
  - a 12-step run cut at step 6 commits step 8 at 0.827674508 where the uninterrupted run commits step
    6 at 0.826422691;
  - a run trained six steps further commits worse than its first leg;
  - after a leg that ends on the evaluation that spends the patience, the continuation trains on.
- **Change.** The call's last step is scored inside the loop when it falls on the evaluation cadence,
  through the gate's `Observe`, before its checkpoint. `CloseValidation` takes that score. A call's
  own report is unchanged but for two fields. The runner's `runtime.checkpoint_bytes`, the mean bytes
  per checkpoint, falls when the last step is on both cadences and is the best, because that checkpoint
  loses its best payload (below; a 60-step decoder run checkpointing every 10 steps: 84,624 bytes per
  checkpoint on main and 75,248 on #288's build, measured, with the same committed model:
  `a3-checkpoint-bytes.txt`). The engine's `val_last_*` of a call stopped by
  `should_stop` now holds the last periodic score instead of 0 (read from the code, not run; the runner
  writes NaN there for a stopped run).
- **Gate.** At the first commit (4d86cb6): 85 engine tests green, also at 1, 3 and 8 threads, 749 tests
  in all (`a3-suites.txt`). At the second (ae6dd0e), which adds only the patience test: all 34 suites
  once, at the default thread count, 750 tests with 86 of the engine's, 0 failing
  (`a3-second-suites.txt`). The engine suite at that commit, patience test included, also passes at 1, 3 and
  8 threads (`a3-second-threads.txt`, 2026-12-24; run on 2026-12-22 too, but without a kept log). The four run reports
  of uninterrupted runs, at the first commit, equal main's in every field but timings, memory and the
  plan's path, 57 fields each and 51 for the run with no evaluation (`a3-report-fields-all.txt`; the
  script's own print had skipped that run). None of the four writes a checkpoint, so the report's
  checkpoint rows were not compared.
- **Cost.** Evaluations per run are unchanged: the four reports, and 5 against 5 on the recorded
  SmolLM-135M arm.
- **Control.** Not run: A3 has not been repeated under a second seed or record order. The review's
  stop/resume sweep (66 cuts, six decoder plans) and kill sweep (133 kill points, nine gate settings),
  0 discrepancies on CPU and Metal, are its regression gate (`SUBPROJECT.md`, A3's row), not a control:
  both read 0 discrepancies on 46fd26c too, since neither ends a leg on its step budget mid-horizon, the
  path A3 changes. Their sources are in `scratch/S08a-engine/`, which is not committed. Merged locally
  with #282, #287 and #288's first commit only (4d86cb6, in `local/ri-control` at 77cfb56): 86 engine
  tests pass, which is 83 + 1 (#282) + 2, so the patience test was not in the merge (a merge with
  ae6dd0e has 87). The kept copy of a call's last step equals the main checkpoint byte for byte, and a
  two-leg run commits the uninterrupted run's model (same hash), but neither line tells A3 from its
  absence: the two files are one state saved twice, and 46fd26c's binaries print the same legs and
  hashes, because that run's best step (10) lies inside the second leg. In the merge only A3's two
  witness tests discriminate. The kept step-6 file's own header does too (best step 6 and one payload
  in the merge's file on disk; best step 4 and a best payload in 46fd26c's: `a3-kept-header.txt`), and
  `a3-with-pr282-check.sh` now prints it; not re-run.
- **What else moves.** The bytes of a call's last-step checkpoint (and with them the report's
  `runtime.checkpoint_bytes`), and patience; section 5 has both.

### A4: parity measured on the written file (S12a-1, known since 2026-11-25)

- **Witness.** On the unmodified exporter a file written with its RoPE base 64 times the model's
  reports parity at 2.67e-06 (`a4-witness-red.log`).
- **Change.** `read_smf_graph`, `smf_decoder_logits` (the forward of the file's own op list) and
  `hf_parity(model_dir, smf_path)`. One sentence in `docs/usage.md`.
- **Gate.** The witness is refused. On a file written right the file forward equals the array forward
  bit for bit. Four emission defects with the arrays right each move the logits more than five times
  past the bound. Six tests fail with `export_model.py` reverted, as errors: the functions they call are
  new, so the revert breaks them before any assertion (the red-on-main evidence is the witness above).
  Python 432 tests, 0 skips; ruff and mypy clean.
- **Control.** Not run in the design's sense (a second seed or order). Beyond the gate: two real models
  through their files, SmolLM-135M 6.39e-05 and Qwen2.5-0.5B 2.17e-04.
  Four imported shapes reproduce `transformers` through their files. The file forward took about 9 s
  and 30 s of wall clock on battery, which is not a measurement.

### After the merge, 2026-12-24

All on main b9db6a4, in the fix worktree; evidence in `ri-2026-12-22/followup-2026-12-24/`.

- **Main's baseline.** 34 suites, 761 tests, 0 failing; the engine suite's 87 tests at 1, 3 and 8
  threads, which is #282 and both #288 commits together, the merge this record still owed; the 60
  fixture digest lines equal the 46fd26c baseline; main's runner writes the kept step-6 checkpoint of the
  merge check's run with best step 6 and one payload (`main-b9db6a4-baseline.txt`).
- **Main was red, and not from runners** (`main-ci-red.txt`). From #287's merge on, the two Python-tools
  jobs (461 tests, 13 errors) and e2e's tool suites (443 tests, 19 errors) failed on one exception,
  `argparse.ArgumentError: argument --lora-seed: conflicting option string`. The merge of main into
  #287's branch (efadf22) kept both sides of its two conflict hunks in `tool/frontier_run.py`, so five
  options were defined twice; `git merge-tree` on its parents reproduces the hunks, and outside them the
  file is git's own merge. The merge of main into #283's branch (55e013f) did the same to one hunk of
  `docs/usage.md`: two `--report` paragraphs. The fix keeps each hunk's two meanings once: draft pull
  request #290, which runs the parser's 52 tests, and the Python suite's 473, green; its CI is 15 of 15
  (one macOS job, cancelled with zero steps, re-run alone).
- **Follow-up A4 (#289's code).** Six defects planted as the reader would see them in a written file
  and run through the command line (`a4-followup-cli.txt`, `plant_all.py`). On main, one of them exits
  2 and three raise, all four leaving the file, and the other two (a table 8 rows short, a header's
  `seq_len` wrong) exit 0 certified. (#291's first commit message says "2 of the 6 exit 2 and 3 raise,
  all 5"; that count is wrong.) With the change all six exit 2 and withdraw the export; the
  unplanted control is parity at 2.67e-06 on both. The file forward checks each op before running it and
  turns any other arithmetic failure into a refusal; the parity takes its vocabulary from the checkpoint
  and its length from `--seq-len`. Its test is red with each of three parts reverted. A seventh defect,
  an embedding reading one value, escaped as an `IndexError` until a last commit checked it first (the
  advisor's catch); the two real models of #289's gate pass unchanged (`real-models.txt`).
- **Follow-up A1 (#287's and #282's code).** `package_streams` answered `sum` for a package with no
  report, and `lora_dynamics` drew step 0 under `sum` whatever the package said. Witnesses, red on main's
  tools: `'sum' is not None`; an independent run's step-0 A differs from its plan's start image in every
  element of `l0.wq`. Now a tool that draws SeeML's start values never guesses the rule. This includes
  the one-line `lora_dynamics` fix the A1 control found, which no pull request held when #282 merged.
- **Follow-up A3 (#288's code).** Its comment said a call's report is unchanged; it now names the two
  fields that move, and `docs/usage.md` says a run's last kept file differs across #288 while its
  adapters do not.
- **Gate of the follow-up.** Full build; 34 suites, 761 tests, 0 failing (the C++ change is a
  comment); 60 digest lines equal the baseline; the Python suite 476 tests, no skip (main's 473 and
  the three witnesses); ruff, mypy, clang-format clean (`followup-gate.txt`). At #291's last commit
  (5a3a8d4) the Python suite again, 476 tests, and CI 15 of 15.

## 4. The control for A1 (loop step 7)

The 2026-12-18 sweep's three starts again, with `--lora-streams independent`, in a local merge of #282
and #287 that was never pushed: `local/ri-control` at bdd1840 (#282's 001a9b7, #287's 4a650c9 and the
local `lora_dynamics.py` commit). Three minutes after the control finished, A3's first commit was merged
into that branch (77cfb56, 13:45:35) and its worktree's `build/` was rebuilt for the merge check, so
`run_control.sh` now refuses any other HEAD than bdd1840 and builds before it runs; at 77cfb56 step R
would stop at 11 of 12 kept files (section 5). The protocol was written before any run
(`control-a1/PROTOCOL.md`); the result is `control-a1/RESULTS.md`.

| Step | Result |
|---|---|
| Reproduction under the default rule | today's plan is the recorded plan byte for byte; 12 of 12 kept files of arm `t1` equal the recorded arm's |
| The sweep under the new rule | 18 arms |
| Determinism | a second run of arm `t1` wrote the same 12 kept files |
| One state per row | 18 of 18 arms committed step 120, their last kept step, as did the 18 recorded arms (`control-a1/b-one-state.txt`) |
| The recorded analysis, unchanged | 474 numbers, none non-finite |

| Lead | Quantity (its line) | Recorded, `sum` | Control, `independent` |
|---|---|---|---|
| L1 | layers' cosine across starts (at most 0.5) | 0.1247 [0.1235, 0.1257] | 0.1254 [0.1232, 0.1267] |
| L1 | layers' cosine, two record orders (at least 0.8) | 0.9179 [0.9163, 0.9201] | 0.9172 [0.9168, 0.9179] |
| L2 | gap, layers minus the head's named columns (at least 0.3) | 0.6335 [0.6228, 0.6406] | 0.6213 [0.6175, 0.6263] |
| L3 | never-named share under cross-entropy (at least 0.5) | 0.7854 [0.7472, 0.8146] | 0.8024 [0.8002, 0.8051] |

**All three leads hold with independent starts**, n = 3 starts, one run per arm, one model
(SmolLM-135M) and one corpus. No mean moved by more than 0.017 and none came near its line.

What did move is the head's part of the update, not the layers'. The layers' energy is the same under
both rules, in every start and objective. The head's energy falls from start 42 to 43 to 44 under all
five recorded objectives (largest over smallest: 1.11 to 1.91); in the control it has no common order
and spreads by 2 % under cross-entropy, 3 % at T = 1 and 25 % at T = 2 (`control-a1/RESULTS.md` has the
table; energy there is a part's squared norm, not its share). The five objectives of a start begin from
the same start matrices (all 211 A, the head's included, byte for byte), so a start's five rows are one
draw seen five times, not five replications: three draws against three, and no cause is claimed for
either pattern.

## 5. What the checks caught

### In the pull requests

- **A1's default is not flipped.** The witness for an opt-in rule cannot be "red on main, green after" on
  the default path: the default still has the defect, on purpose, until decision E1.
- **A1 skipped a step of the loop, and the advisor's check caught it.** The first commit recorded the
  rule nowhere but the recipe hash. The follow-up names it in the compile report. Its own gate then
  failed once, correctly: the ABI manifest lists the report's rows and the committed one was a line
  short.
- **The control found a claim of mine that was wrong.** I wrote in #287 that PR #282's tools would read
  an independent-stream run unchanged. `tool/lora_dynamics.py` draws a run's step-0 A itself, with the
  default rule: on the real 211-adapter package every element would have been wrong. The fix is one
  argument; the file existed only on #282, so it was in no pull request when #282 merged. #287 says so,
  and #291 carries the fix.
- **A3's invariant has two halves, and off the cadence they part.** A call that ends on a step the
  evaluation cadence does not name scores a state the uninterrupted run never scores. Over nine distinct
  (cadence, cut) cases of one training trajectory under four evaluation cadences (`offcadence.cc` lists
  ten, two of them the same case: the checkpoint cadence does not enter), the two legs commit the
  uninterrupted run's state in all nine, and in three of the eight off-cadence cases that is worse than
  what the first leg had committed. The on-cadence case is fixed; the other is decision E6.
- **A3 moved more than its first description said, and the advisor's check caught it.** Scoring the
  last step in the loop also makes it count toward patience, and changes the bytes of that step's
  checkpoint. On the recorded SmolLM-135M arm 11 of 12 kept files are the recorded bytes and the last
  is half the size: one payload, not two, because it now knows it is the best. Its 211 adapters are
  equal bit for bit, and the report's best state and validation loss are the recorded ones. PR #282's
  "reproduction first" rule compares kept files byte for byte and would fail on that last file. #288
  now says both and tests the patience half.
- **"Hold A3 until #282 merges" was replaced by a test.** `git merge-tree` with a control showed a clean
  merge, and a local three-way build ran both sets of tests together, with #288's first commit only.
  The patience test (ae6dd0e) ran against #282's kept-checkpoint code once both had merged: main's engine
  suite, 87 tests at 1, 3 and 8 threads (section 3, "After the merge").
- **A7's rule was shaped by an existing test.** A zero-width constant that an existing test builds must
  still reach the output proof, so the rule is "declared size = payload = dims' bytes", not "dims
  positive".
- **A4's teeth test needed a model that attends.** On the demo decoder, whose queries and keys are
  small, three of four emission defects stay inside the parity bound. A parity bound cannot see a
  rotation defect on a model whose attention is almost uniform; the test scales queries and keys by ten.
- **B1/B2 is the one class where the witness is not a test.** On main the three new tests pass; what is
  red on main is the mutant, and the gate is the mutant run repeated.
- **CI reds were read, not explained away.** Every red job was a runner failure, none a test: macOS jobs
  cancelled after fifteen minutes with zero steps run, and one Linux toolchain install. They starve when
  more than one is queued and pass when re-run one at a time; #288's macOS test job took four attempts.

### In this record: the owner's code review

`/code-review high --fix`, run by the owner on 2026-12-22, covered this branch's diff, which is this
folder. It found eight defects, all in the record's scripts and status files and none in a pull
request. Its fixes are in the files; where a finding meant a recorded value had not been measured, I
measured it.

| Finding | What it put in doubt | Now |
|---|---|---|
| `gate_a1.sh` printed the hash step's status as the runner's exit code | the `rc=0` on A1's twelve digest lines | re-run with the fix: twelve runs exit 0, sixteen hashes equal the recorded ones |
| `gate_report.sh` printed no field for the run with no evaluation | "four reports unchanged field for field" held for three | all four reports compared in full: only timings, memory and the path differ; the fixed script prints the missing lines |
| `mutation_gate.py`, `link.sh` and `rebuild.sh` could not run from this folder | whether the committed gate is the gate that ran | paths fixed; the gate run here at 46fd26c gives 28 survivors, the "before" of B1 |
| the control's step B was checked by hand and its output not kept | the "one state per row" line | output kept (`b-one-state.txt`); the driver runs the step |
| a rerun of the control would count arms left by an aborted attempt | nothing in the 2026-12-22 run (18 `done` lines) | the driver refuses an existing arms folder |
| the merge check could print an earlier run's result | nothing in the 2026-12-22 run (its files are newer than its build) | it clears its outputs and stops on a failed run; not re-run |
| `EXECUTED.md` and `CHECKPOINT.md` were stale | a session resuming from them | both marked superseded by this file |
| the kept patch scripts were earlier drafts | whether they reproduce the pull requests | three give their branches' files byte for byte (`patch-scripts-check.txt`; `a3_engine.py` has no tests); `a1_streams.py` is labelled a draft |

After the fixes I ran every changed script but one from this folder (`scripts-exercised.txt`):
`gate_a1.sh`, `gate_report.sh`, `mutation_gate.py` with `link.sh`, `rebuild.sh`, and the control
driver's new guard and its step B on the existing arms. The merge check was only syntax-checked,
because running it rebuilds the merge tree; the control itself was not run again.

The B1 row of an earlier version of this file said the emit-alignment mutant was only killed after the
change; the run above shows it survived at 46fd26c like the other three.

### In this record: the owner's second code review

`/code-review max --fix`, run by the owner on 2026-12-23, ran as two agents splitting this folder; each
listed 15 findings, with overlap. In this folder they fixed false or untested claims and gates that
could pass falsely, and I verified each fix and re-ran what could be run here
(`scripts-exercised-2026-12-24.txt`, `b-mutation-gate-control-46fd26c.log`). Where a finding left a
value derived or unlogged, I measured it: the checkpoint bytes, the patience test at three thread
counts, the kept checkpoint's header, the shared start matrices. Five findings were defects in merged
code; four are fixed in #291 and the file forward's memory growth is open (section 7).

### In my own procedure

- **The shell slip recurred twice.** An unquoted variable holding a list is one word in this shell. It
  emptied the 2026-12-21 search silently, then hit a formatter call (loudly) and a merge-conflict check
  (every pair a conflict, until a control was added). Lists now go through `xargs` or explicit
  arguments, and a check gets a control.
- **A removal was stopped.** A safety check refused `rm` on a path built from a shell variable; the two
  exported model files were removed by literal path afterwards.

## 6. Where the items stand

| Stage | Closed | Merged 2026-12-23, open on a decision, a defect or step 6 | Not started |
|---|---|---|---|
| A validity | none | A7 (#285); A1 opt-in, control run (#287; default = E1; its tools' guessed rule fixed in #291); A3 on the cadence (#288; off it = E6; comment in #291); A4 (#289; two defects fixed in #291, its memory growth open) | A2 (E2), A5, A6, A8 |
| B guards | none | B1 and half of B2 (#286) | B2's two missing rules, B3, B4, B5, B6, B7 (E3), B8 |
| C measurement | none | C1 (#284) | C2, C3, C4 |
| D scale | none | none | D1 to D5 |

Merge overlap, checked with `git merge-tree` and a control: the six branches merge cleanly with each
other and with PR #282. All but #287 merge cleanly with PR #283; #287 conflicts with it in
`tool/frontier_run.py`, where both edit option help texts. That conflict's resolution, keeping both
sides, is what broke main on 2026-12-23 (section 3, "After the merge").

## 7. Not done

- No item is closed: on 2026-12-22 all six were draft pull requests and nothing was merged (all six
  merged on 2026-12-23), and step 6's ledger entry and roadmap lines are in #292, not merged.
- Of the six pull requests' diffs, the second code review read the product code the patch scripts in
  this folder carry (#286's tests, #288's engine change, #289's exporter, #287's first commit) and,
  where a finding led it, #287's second commit; #284's and #285's diffs had no review beyond the gate
  and the advisor's checks of the plan and this record.
- A second code review of this folder (2026-12-23, `/code-review max`, after all six pull requests had
  merged) read the merged pull requests' code and found these defects. All but the third are fixed in
  draft pull request #291 (section 3, "After the merge"), not yet merged:
  - #289: `--hf-parity` withdraws an export only for a delta over the bound. A file its reader refuses
    (an op it cannot run, an input nothing produced) or crashes on (a head count of 0, swapped
    embedding operands) stays on disk beside its "not run" report.
  - #289: it draws the vocabulary and sequence length from the file it certifies, so a truncated
    embedding table or a wrong header `seq_len` passes.
  - #289: its file forward keeps every activation live, so memory grows with depth (about 23 GB against
    10-11 GB for Qwen2.5-1.5B at `--seq-len 1024`, arithmetic).
  - #287: `package_streams` reads `sum` from a package that has no `report.json`.

  The advisor's check of #291's first version found one more escape, an embedding with one operand
  (`IndexError` before any check), fixed in #291's last commit. The two real models of #289's gate,
  through #291's exporter with #289's settings, are not refused and give its figures (SmolLM-135M
  6.39e-05, Qwen2.5-0.5B 2.17e-04; `followup-2026-12-24/real-models.txt`).

  Not a defect, noted for the owner beside E6: under #288 a call whose last evaluation spends the
  patience reports no stop (it ended anyway), while its checkpoint carries the spent patience, so a
  0-step resume of it reports `stopped_by_patience` and `--resume --steps 6` trains nothing. That is
  what the uninterrupted run does: on the offcadence fixture with patience 3, an 18-step run stops at
  step 12 on both engines, where main's resume trains on to step 14. Only the finishing call's own
  report says nothing of the spent patience.
- The control stands on three starts, one model and one corpus. It says the 2026-12-18 leads do not
  depend on the stream rule there; it says nothing about another model or objective.
- A5 for #282's tools is unwritten (a row's numbers describe one state; a pre-registered line holds
  only on finite numbers). The other known fix to them, the step-0 draw under the package's rule, is in
  #291.
- A3 leaves the off-cadence case (E6) and the runner's other LOWs alone: loss windows sized by the
  horizon, patience at one width, `--steps` bounded before the reserve, the late stop signal.
- A4 measures the file the compiler reads, not the plan it writes.
- B2 is half done: its two missing load rules are not written, and the first (no eval or merge write
  into the persistent segment) needs a check against plans of older versions before it is enforced.
- Step 5d has a counter for one item of six (A3). No timing anywhere: the host was on battery on both
  days.
- Not reproduced by me: the two S13b simulations, S13a-2, S13a-3.
- The mutation gate is a script in this folder (`mutation_gate.py`), not a tool in the tree (item B8).
- Owed from the second code review and still open: `gate_report.sh` has no `--checkpoint` variant
  (the checkpoint bytes were measured by hand, `a3-checkpoint-bytes.txt`); the edited merge check
  `a3-with-pr282-check.sh` was never run (main's baseline replaces what it checked); the A3 and A4
  controls.
- Main's nightly could not see the merge break: its frontier job, the only one that runs
  `tool/frontier_run.py`, is opt-in and was skipped at b9db6a4. `ci.yml`'s Python suites reach the
  parser, on pull requests and on main after each merge; #287 merged five seconds after its last
  commit's run began, so the break showed only in main's own run, after the fact.
- The roughly ninety LOW findings are untouched.

## 8. Decisions that are the owner's

- **E1, the seed default.** Recommended: flip `--lora-streams` to `independent`. The old rule stays
  named, so every recorded run regenerates: 60 digest lines, and the recorded arm byte for byte with
  #287 alone (#288 then changes that arm's last kept file, as section 5 says). The 2026-12-18 leads
  hold under the new rule. The limit of that evidence is n = 3 starts on one model and one corpus.
  A flip keeps new packages distinguishable from old `sum` ones: the recipe line and the report row are
  written when the rule is `independent`, not when it is off the default. It also has to move three
  other places that say `sum`: the recipe comment that calls the line "off the default", the tools'
  no-package default (`twin_streams` answers `sum` when no package is named), and the `streams="sum"`
  parameter defaults of `seeml_stream_key` and `seeml_lora_a`. And a recipe file stored before the flip
  has no `lora_streams` line, which means the default: a bare flip would compile every such recipe to
  `independent`. The flip must read a line-less recipe as `sum`, or old recipes stop giving their plans
  (their hash moves, so a plan comparison would catch it).
- **E2, accumulation under a mask.** The exact effective-batch mean, or the mean of means with the claim
  narrowed.
- **E3, the certificate.** The any-order bound enters the verdict, or the schedule-independence claim is
  withdrawn.
- **E4, file modes.** A durable replace keeps the destination's mode, or 0644 is documented.
- **E5, the review's artifacts.** Decided on 2026-12-24: pushed at the owner's word, as the branch
  `worktree-review-2026-12-21` of the public repository. An automated check had blocked the first push,
  on 2026-12-21, as a possible leak of unfixed findings.
- **E6, a call that ends off the evaluation cadence.** Keep "a continued run commits what the
  uninterrupted run commits" (today's behaviour), or carry the first leg's closing score so that a
  continued run never commits worse than its first leg, at the price of depending on where calls ended.

## 9. Next

After #290, #291 and #292: the file forward's memory as its own item with a counter, then, in the design's
order, A5 and A6 (now on main with #282), B4 (the differential oracle's tolerance on optimizer writes),
B2's two rules, and D1 (a sweep manifest with job identity, which the control's hand-written driver
stood in for). C2 and every timing wait for AC power.
