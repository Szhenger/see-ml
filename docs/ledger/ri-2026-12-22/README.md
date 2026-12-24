# The Research Instrument loop (2026-12-21 to 2026-12-24)

The record of the development loop that took six findings of the from-scratch review of main 46fd26c
(2026-12-21) to pull requests #284–#289, merged on 2026-12-23. It also covers the loop's two
follow-ups after the merge, #290 and #291. For each item it keeps what the loop's step 6 asks for:
the witness, the commands and their outputs. The review itself (its slices, findings, coverage table
and report) is on the branch `worktree-review-2026-12-21`, under `out/review-2026-12-21/` (pushed
2026-12-24).

The loop's design, with every item's close condition and the decisions left to the owner, is
[`SUBPROJECT.md`](SUBPROJECT.md), as the review wrote it.

The scripts are the loop's, as the two code reviews of 2026-12-22 and 2026-12-23 left them. Those
reviews fixed how the gates capture an exit code, check that they start from fresh folders, and run a
control before counting kills. Their Python is then laid out for the tree's `ruff check .`, statements
one to a line, with the logic unchanged, and `offcadence.cc` is in `.clang-format-ignore` as evidence.
Three caveats follow:

- **Some kept outputs predate those fixes.** The `rc` column of `a1-stream-digests.txt` is the hash
  step's status, not the runner's; `a1-stream-digests-rc.txt` is the run with the fix. `RESULT.txt`
  has no line for the control's step B; `b-one-state.txt` holds that check. And `b-mutation-gate.log`
  was made before the gate ran a control; `b-mutation-gate-control-46fd26c.log` shows the control
  passing, on the base.
- **`control-a1/run_control.sh` pins a local branch.** It runs only on `local/ri-control` at bdd1840,
  a merge of #282 and #287 that was never pushed.
- **Paths.** The scripts name the paths of the machine they ran on, with the home directory written
  `~`.

## The loop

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

How each step was configured:

| Step | How it ran | Files here |
|---|---|---|
| Baseline | Every gate below run on the base commit before any change, and the base's CI read job by job | `baseline-digests-46fd26c.txt`, `followup-2026-12-24/main-b9db6a4-baseline.txt` |
| 2, witness | A test red on the base because of the defect. For a guard, a mutant no test kills. For a command line, a defect planted as the reader would see it in a written file. Each witness is run on the base first: a check the base also passes is a regression gate, not evidence | `*-witness-red.log`, `b-mutation-gate-before-46fd26c.log`, `followup-2026-12-24/plant_all.py` |
| 5a | The witness green, and red again with each part of the change reverted | per item, below |
| 5b | `SEEML_BENCH=1 SEEML_ACCELERATE=1 sh build/build.sh`, every `build/seeml_*_test`, and `python -m unittest discover -s test/tool -p '*_test.py'` under the pinned stack (CPython 3.14.7, NumPy 2.5.3, torch 2.14.0); clang-format 19, `ruff check .`, `mypy` | `*-suites.txt` |
| 5c | `gate.sh BUILD WORK` on the base and on the branch: the two demo models, 14 plan variants (8 MLP, 6 decoder), each committed at `SEEML_THREADS` 1, 3 and 8. The 60 lines must be equal | `baseline-digests-46fd26c.txt` |
| 5c, B1 | `gate_a1.sh`: naming the old rule gives the old plan, and the new rule's plans commit one hash at 1, 3 and 8 threads | `a1-stream-digests.txt`, `a1-stream-digests-rc.txt` |
| 5c, T | `mutation_gate.py`: one-rule mutants, each relinked by `link.sh` into the suite that owns its rule, once that suite passes unmutated | `b-mutation-gate*.log` |
| 5d | The item's own counter. For the runner, `gate_report.sh` compares every field of four run shapes' reports | `a3-report-fields-all.txt` |
| 7, control | The result again under a second seed or record order, with its n | `control-a1/` |
| While writing a witness | `rebuild.sh` recompiles the named sources and suites with `build.sh`'s own lines; the gate is always the full build | none |

Around each pull request:

- **CI.** One pull request's run at a time. A macOS job cancelled with no step run has no verdict and
  was re-run alone; a job that ran a step was read before anything was re-run.
- **Reviews.** Before each pass and before each report, a second model, consulted as an adviser by
  the session that did the work, checked the plan and the record. The owner's `/code-review` read the
  record at high effort on 2026-12-22 and at max effort on 2026-12-23, and the latter's findings in
  merged code became #291.
- **Merges.** `git merge-tree --write-tree` on a merge's two parents reproduces its conflict hunks.
  #287 was merged five seconds after CI began on its last commit, efadf22, which merged main into the
  branch. That merge kept both sides of two hunks in `tool/frontier_run.py` and defined five options
  twice, so the parser could not be built; the run failed after the merge, and #290 undid it.

## The items

| Item | Finding | Class | Witness, red on 46fd26c | Gate | Pull request |
|---|---|---|---|---|---|
| C1 | B-1, S08b-8: a probe could fail the run it measures | P | `c1-witness-red.log`: `UnicodeDecodeError` from a real child process, `TypeError` in `describe` | Python 431 tests, no skip (from #284's description; no kept file) | #284 |
| A7 | S01-1, S03-1: inputs and constants not held to their declared shapes | B0 | `a7-witness-red.log`: two tests, six cases accepted | 749 C++ tests (from #285's description); 60 digest lines equal | #285 |
| B1, half of B2 | S07-2 to S07-4: guard rules no test could fail on | T | `b-mutation-gate-before-46fd26c.log`: 28 mutants survive | `b-mutation-gate.log`: 4 survive (kFill, kClipNorm, kRopeTable, kNop, whose one operand has nothing to overlap); 750 tests (from #286's description) | #286 |
| A1 | S02-2: seed S + 1's start matrices were seed S's, one adapter along | B1 | the compiler at seeds 42 and 43 | `a1-stream-digests.txt`, `a1-stream-digests-rc.txt`; 751 tests and Python 429 (from #287's description) | #287 |
| A3 | S08a-1: a continued run did not know its last step's score | B0 | `a3-witness-red.log`, `a3-patience-red.log` | `a3-suites.txt` (749), `a3-second-suites.txt` (750), `a3-second-threads.txt` (86 engine tests at 1, 3, 8 threads), `a3-report-fields-all.txt`, `a3-checkpoint-bytes.txt`, `a3-kept-header.txt` | #288 |
| A4 | S12a-1: `--hf-parity` measured the arrays, not the written file | P | `a4-witness-red.log` (`a4_red_on_main.py`): a file with its RoPE base ×64 certified at 2.67e-06 | `a4-suites.txt` (747 C++ tests); `a4-real-models.txt` (SmolLM-135M 6.39e-05, Qwen2.5-0.5B 2.17e-04) | #289 |

All six were 15 of 15 on CI at the commit their author last pushed.

None is closed. The loop closes an item when 5a–5d hold, its record is written and, for a validity or
measurement item, its control has run. Here an item with no cost counter is counted as passing 5d,
and a control is not owed where no seed or record order enters the rule. Against the design's close
conditions (`SUBPROJECT.md`), each item still lacks the following:

| Item | What keeps it open |
|---|---|
| C1 | Its record only: this entry, until it merges |
| A7 | Its record only |
| B1 | Its record only. The four survivors are the equivalent mutants its close condition names |
| B2 | Its two missing load rules: no eval or merge write into the persistent segment, and an unknown `label_kind` refused. The first needs a check against plans of older versions |
| A1 | Its close condition names the rule in the plan's metadata, but #287 names it in the compile report and the recipe hash only. So a package without its report cannot say its rule, which #291 refuses rather than guesses. The default is decision E1 |
| A3 | Its gate's four companions: loss windows sized by the horizon, patience at one width, `--steps` bounded before the reserve, and the late stop signal. Also the off-cadence case (E6) and its control |
| A4 | #291's fixes, until #291 merges. Also the export report naming what was measured (it has no such field), the file forward's memory, and its control |

`a3-offcadence.txt` (from `offcadence.cc`) records A3's off-cadence case. It lists ten cuts, which are
nine distinct cases. In all nine the two legs commit the uninterrupted run's state, and in three of
the eight off-cadence cases that state is worse than what the first leg committed. Whether to keep
that is left to the owner (E6 below).

## The control for A1

`control-a1/` holds the control's protocol, written before the run, its driver and its results: the
2026-12-18 sweep's three starts again, under `--lora-streams independent`. The 12-18 leads hold. The
section "LoRA dynamics: the leads under independent starts (2026-12-22)" in `docs/benchmarks.md`
gives the numbers and their limits. `a1-start-matrices.txt` shows that a start's five objective plans
share their start matrices, so a start's five rows are one draw.

## After the merge

`followup-2026-12-24/` holds three things:

- **Main b9db6a4's baseline:** 34 suites and 761 tests; the engine suite's 87 at 1, 3 and 8 threads;
  the 60 digest lines equal; the kept checkpoint's header.
- **Why main's CI was red:** `main-ci-red.txt`; #290 fixed it.
- **#291:** seven defects planted at the command line of main's exporter and of #291's
  (`a4-followup-cli.txt`, `plant_all.py`), the two real models through #291's exporter
  (`real-models.txt`), and its gate (`followup-gate.txt`).

## Notes

- **Reproducing a run's kept files.** The 2026-12-18 protocol (`../lora-dynamics-2026-12-18/`)
  reproduces an arm by its kept files, byte for byte. Since #288, a call whose last step falls on the
  evaluation cadence and is the best writes that step's checkpoint with one payload, not two. On the
  recorded SmolLM-135M arm 11 of 12 kept files equal the recorded ones, and the last is half their
  size, with its 211 adapters equal bit for bit. To reproduce such a run, compare its adapters, or
  every kept file but the last.
- **Trimmed log.** `a3-witness-red.log` keeps only the two witness tests' lines.
- **Open when this was written.** The owner's decisions:
  - E1: flip the default stream rule (recommended, on n = 3 starts of one model);
  - E2: accumulation under a mask;
  - E3: the certificate's any-order bound;
  - E4: file modes on a durable replace;
  - E6: the off-cadence case.

  Also open: the file forward's memory growth with depth, A5, A6, B2's two missing load rules, and
  the controls of A3 and A4.
