# Compaction summary — the Research Instrument subproject (RI)

State on 2026-12-22, 14:30: the from-scratch review of main 46fd26c is complete, the subproject is
designed, and six of its items have been taken through the loop and are open as draft pull requests
#284–#289. One of them (A1) has had its control run. Nothing is merged. For an uninterrupted run, no
accepted model's plan or committed bits move. What does move: #285 newly refuses malformed inputs the
compiler used to accept; #287 adds a rule behind a flag; #288 changes which state a continued run
commits, when a continuation stops for patience, and the bytes of a call's last-step checkpoint; #286
is tests; #284 and #289 are Python tools. The review's own files (`REPORT.md`, `SUBPROJECT.md`, `findings/`, this file) are committed
locally on `worktree-review-2026-12-21` and were not pushed.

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
   item, decisions for the owner.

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

| Item | Class | Witness, red on 46fd26c | Change | Gate outputs | Pull request, CI |
|---|---|---|---|---|---|
| **C1** a probe cannot fail its run (B-1, S08b-8) | P | three tests in `gpu_state_test.py`: `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe4` from a real child process; `TypeError` in `describe`; the guard's reason | `_run` decodes with replacement; `stop()` turns anything a probe raises into an unavailable reading; `describe()` handles a reading with no numbered state | witness green, red again with `gpu_state.py` reverted; 34 C++ suites / 747 tests; Python 431 tests, 0 skips; ruff, mypy clean; 60 of 60 digest lines equal | #284, 15 of 15 |
| **A7** the input contract (S01-1, S03-1 = S01-2) | B0 | two tests in `parser_test.cc`, six cases, all accepted by `sema::VerifyModel`: inputs `[-1,3,4]`, `[7,4]`, `[4]`; a constant with `byte_size 0`, one holding 4 bytes more than its dims, one 4 fewer | `SeedShapes` refuses an input that is not `[-1]` or `[-1, width]`; a constant's `byte_size`, payload and dims' bytes must be equal | witness green; full build; 34 suites / 749 tests; Python 427; clang-format 19 clean; 60 of 60 digest lines equal | #285, 15 of 15 |
| **B1**, and B2 in part (S07-2, S07-3, S07-4) | T | the mutants: 24 of 39 `Disjoint()` sites, both label-bound mutants and the emit-entry bound survive every suite | three tests, no product byte: every written operand laid over each sibling; emit entries at, past and wrapping the arena's end; a one-class backward softmax planted in each program | the same mutants again (`b-mutation-gate.log`): 35 of 39 killed, the 4 survivors are the one-operand opcodes; label-bound (both), emit bound and emit alignment killed; 34 suites / 750 tests; the two suites at 1, 3, 8 threads; Python 427; 60 of 60 digest lines equal. B2's two missing rules are not written | #286, 15 of 15 |
| **A1** independent starts, opt-in (S02-2) | B1 | the real compiler at seeds 42 and 43 on the demo decoder: under the current rule more than half of seed 43's start matrices are seed 42's bytes; over seeds 0..1023 × 256 adapters the current rule's narrowest gap between two streams is 0 draws | `--lora-streams sum\|independent`: `AdapterStreamSeed` mixes seed and index through splitmix64 twice; the recipe line is written only off the default; the compile report names the rule off the default and `frontier_run.py` reads it from the package; Python twin `seeml_stream_key`; ABI manifest and documents. The plan itself carries the rule only inside its recipe hash | independent keys all distinct, narrowest gap 249,223,804 draws (no two streams of up to 2^26 elements share a draw); plans at seeds 42 / 43 share no start matrix; the twin accepts the plan's own rule and refuses the other; naming `sum` gives the plan and recipe hash of naming nothing; 60 of 60 baseline digest lines equal; the new rule's plans commit one hash at 1, 3, 8 threads; 34 suites / 751 tests; Python 429; clang-format, ruff, mypy clean. **Control run: section 4** | #287, 15 of 15 |
| **A3** a continued run knows its last step's score, on the cadence (S08a-1) | B0 for training | two tests in `update_engine_test.cc`: a 12-step run cut at step 6 commits step 8 at 0.827674508 where the uninterrupted run commits step 6 at 0.826422691; a run trained six steps further commits worse than its first leg | the call's last step is scored inside the loop when it falls on the evaluation cadence, through the gate's `Observe`, before its checkpoint; `CloseValidation` takes that score; a call's own report is unchanged | witnesses green; the review's stop/resume sweep (66 cuts, six decoder plans) and kill sweep (133 kill points, nine gate settings) at 0 discrepancies on CPU and Metal; 60 of 60 digest lines equal; the runner's report for four uninterrupted runs unchanged field for field; 34 suites / 749 tests, engine and system suites at 1, 3, 8 threads; Python 427; clang-format clean. Merged locally with #282 and #287: 86 engine tests pass, the kept copy of a call's last step equals the main checkpoint byte for byte, and a two-leg run commits the uninterrupted run's model (same hash). Second commit: a third witness (a leg ending on the evaluation that spends the patience leaves it spent; red on the unmodified engine) and two disclosures, below | #288 |
| **A4** parity measured on the written file (S12a-1; known since 2026-11-25) | P | on the unmodified exporter a file written with its RoPE base 64 times the model's reports parity at 2.67e-06 | `read_smf_graph`, `smf_decoder_logits` (the forward of the file's own op list) and `hf_parity(model_dir, smf_path)` | the witness is refused; on a file written right the file forward equals the array forward bit for bit; four emission defects with the arrays right each move the logits more than five times past the bound; four imported shapes reproduce `transformers` through their files; SmolLM-135M 6.39e-05 (9 s) and Qwen2.5-0.5B 2.17e-04 (30 s) through their files; six tests fail with `export_model.py` reverted; Python 432, 0 skips; 34 suites / 747 tests; 60 of 60 digest lines equal; ruff, mypy clean | #289, CI running when this was written |

## 4. The control for A1 (loop step 7)

The 2026-12-18 sweep's three starts again, with `--lora-streams independent`, in a local merge of #282
and #287 that was never pushed. The protocol was written before any run (`control-a1/PROTOCOL.md`); the
result is `control-a1/RESULTS.md`.

| Step | Result |
|---|---|
| Reproduction under the default rule | today's plan is the recorded plan byte for byte; 12 of 12 kept files of arm `t1` equal the recorded arm's |
| The sweep under the new rule | 18 arms, each committing step 120, its last kept step (as did the 18 recorded arms) |
| Determinism | a second run of arm `t1` wrote the same 12 kept files |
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
table). Three starts against three: no cause is claimed for either pattern.

## 5. What the loop caught in its own run

- **A1's default is not flipped.** The witness for an opt-in rule cannot be "red on main, green after" on
  the default path: the default still has the defect, on purpose, until decision E1.
- **A1 skipped a step of the loop, and the advisor's check caught it.** The first commit recorded the
  rule nowhere but the recipe hash. The follow-up names it in the compile report. Its own gate then
  failed once, correctly: the ABI manifest lists the report's rows and the committed one was a line
  short.
- **The control found a claim of mine that was wrong.** I wrote in #287 that PR #282's tools would read
  an independent-stream run unchanged. `tool/lora_dynamics.py` draws a run's step-0 A itself, with the
  default rule: on the real 211-adapter package every element would have been wrong. The fix is one
  argument; the file exists only on #282, so it is in neither pull request. #287 now says so.
- **A3's invariant has two halves, and off the cadence they part.** A call that ends on a step the
  evaluation cadence does not name scores a state the uninterrupted run never scores. Over ten cuts of
  one run the two legs commit the uninterrupted run's state in all ten, and in four of the nine
  off-cadence cuts that is worse than what the first leg had committed. The on-cadence case is fixed;
  the other is decision E6.
- **A3 moved more than its first description said, and the advisor's check caught it.** Scoring the
  last step in the loop also makes it count toward patience, and changes the bytes of that step's
  checkpoint: on the recorded SmolLM-135M arm 11 of 12 kept files are the recorded bytes and the last
  is half the size (one payload, not two, because it now knows it is the best), with all 211 adapters
  equal bit for bit. PR #282's "reproduction first" rule compares kept files byte for byte and would
  fail on that last file. #288 now says both and tests the patience half.
- **"Hold A3 until #282 merges" was replaced by a test.** `git merge-tree` with a control showed a clean
  merge, and a local three-way build ran both sets of tests together.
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
  two of these pull requests queue at once and pass when re-run one at a time.
- **The shell slip recurred twice.** An unquoted variable holding a list is one word in this shell. It
  emptied the 2026-12-21 search silently, then hit a formatter call (loudly) and a merge-conflict check
  (every pair a conflict, until a control was added). Lists now go through `xargs` or explicit
  arguments, and a check gets a control.
- **A removal was stopped.** A safety check refused `rm` on a path built from a shell variable; the two
  exported model files were removed by literal path afterwards.

## 6. Where the items stand

| Stage | Closed | Executed, waiting on a decision or a merge | Not started |
|---|---|---|---|
| A validity | — | A7 (#285); A1 opt-in, control run (#287; default = E1); A3 on the cadence (#288; off it = E6); A4 (#289) | A2 (E2), A5, A6, A8 |
| B guards | — | B1 and half of B2 (#286) | B2's two missing rules, B3, B4, B5, B6, B7 (E3), B8 |
| C measurement | — | C1 (#284) | C2, C3, C4 |
| D scale | — | — | D1 … D5 |

Merge overlap, checked with `git merge-tree` and a control: the six branches merge cleanly with each
other and with PR #282. All but #287 merge cleanly with PR #283; #287 conflicts with it in
`tool/frontier_run.py`, where both edit option help texts.

## 7. Not done

- No item is closed: all six are draft pull requests and nothing is merged.
- The control stands on three starts, one model and one corpus. It says the 2026-12-18 leads do not
  depend on the stream rule there; it says nothing about another model or objective.
- Two fixes for PR #282's tools are known and unwritten as a pull request: the step-0 draw under the
  package's rule (one line), and A5 (a row's numbers describe one state; a pre-registered line holds
  only on finite numbers). Both edit files that exist only on #282.
- A3 leaves the off-cadence case (E6) and the runner's other LOWs alone: loss windows sized by the
  horizon, patience at one width, `--steps` bounded before the reserve, the late stop signal.
- A4 measures the file the compiler reads, not the plan it writes.
- B2 is half done: its two missing load rules are not written, and the first (no eval or merge write
  into the persistent segment) needs a check against plans of older versions before it is enforced.
- Step 5d was not exercised: none of the six items has a cost counter. No timing anywhere: the host was
  on battery on both days.
- Not reproduced by me: the two S13b simulations, S13a-2, S13a-3.
- The mutation gate is a script in this folder (`mutation_gate.py`), not a tool in the tree (item B8).
- The roughly ninety LOW findings are untouched.

## 8. Decisions that are the owner's

- **E1 — the seed default.** Flip `--lora-streams` to `independent`. The evidence is now in: the old rule
  stays named, so every recorded run regenerates (60 digest lines and the recorded arm, byte for byte),
  and the 2026-12-18 leads hold under the new rule.
- **E2 — accumulation under a mask.** The exact effective-batch mean, or the mean of means with the claim
  narrowed.
- **E3 — the certificate.** The any-order bound enters the verdict, or the schedule-independence claim is
  withdrawn.
- **E4 — file modes.** A durable replace keeps the destination's mode, or 0644 is documented.
- **E5 — the review's artifacts.** They are local; pushing them was blocked as a possible leak of unfixed
  findings.
- **E6 — a call that ends off the evaluation cadence.** Keep "a continued run commits what the
  uninterrupted run commits" (today's behaviour), or carry the first leg's closing score so that a
  continued run never commits worse than its first leg, at the price of depending on where calls ended.

## 9. Next

In the design's order: A6 (the comparison harness's rules) and A5 with the one-line fix once PR #282
has merged or as a branch on top of it; then B4 (the differential oracle's tolerance on optimizer
writes), B2's two rules, and D1 (a sweep manifest with job identity, which the control's hand-written
driver stood in for). C2 and every timing wait for AC power.
