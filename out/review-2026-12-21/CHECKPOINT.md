# Review 2026-12-21 — checkpoint (from scratch, main 46fd26c)

> **Superseded: the state below is that of 2026-12-21, about 16:00.** Steps 4 to 7 were finished after it
> (`REPORT.md`, `SUBPROJECT.md`), and step 8's `COMPACTION-SUMMARY.md` is written and committed locally;
> nothing was pushed (decision E5 there). Resume from `COMPACTION-SUMMARY.md`, not from this file.

Worktree: .claude/worktrees/review-2026-12-21 (branch worktree-review-2026-12-21), at origin/main 46fd26c.
Task: exhaustive from-scratch review → design a development subproject (reliable + scalable research
systems) → return the compaction summary of that subproject. No fixes before the design is returned.

## Procedure (state)
1. [done] Pin target: fresh worktree at 46fd26c; open PRs #282 (lora-dynamics, READY), #283 (docs-bijection, DRAFT); no open issues.
2. [done] Baseline: `SEEML_BENCH=1 SEEML_ACCELERATE=1 sh build/build.sh` exit 0; 34 C++ suites, 747 tests passed, 0 failures
   (logs out/review-2026-12-21/seeml_*_test.log). Python: system python3 415 tests / 218 skipped (no NumPy) / 7 errors;
   project venv (/Users/szhenger/SeeAI/see-ai/.venv, py 3.14.7, numpy 2.5.3, torch 2.14.0) 427 tests / 0 skipped / 8 errors
   (logs tools.log, tools-venv.log). All errors are ONE defect: B-1 below.
3. [done] Manifest + partition: slice.py assigns every tracked file to exactly one slice (18 slices, slices/*.txt);
   excluded: out/, docs/ledger/, docs/next-project/, test/fuzz/seeds/, READMEs, config dotfiles.
4. [in progress] 18 slice reviewers + 1 for the PR #282 diff (BRIEF.md). First launch 12:05 hit the usage limit
   before any findings file was written; resumed 15:55 in three priority waves, findings written incrementally to findings/<SLICE>.md.
5. [owed] Verify every HIGH/MEDIUM at the cited lines myself; reproduce HIGHs.
6. [owed] Reconcile with earlier reports (out/review-2026-12-08 etc. in the review-2026-12-08 worktree, memory): new / regressed / known.
7. [owed] Read docs/next-project + docs/roadmap.md, then design the subproject (defect → invariant → failing test first → change → gate → evidence).
8. [owed] COMPACTION-SUMMARY.md (the deliverable), commit (git add -f out/review-2026-12-21/*.md slices findings), push, memory pointer, advisor check.

## Findings from the baseline itself
- B-1 (MEDIUM, REPRODUCED twice 2026-12-21 ~12:07 and ~12:10, intermittent): tool/seeml/gpu_state.py:141-146 `_run` runs
  `ioreg -l -w0` with text=True and catches only OSError/SubprocessError; when the registry holds a non-UTF-8 byte
  (0xe4 at offset ~2.38 MB of 6.49 MB today) the UnicodeDecodeError (a ValueError) escapes through
  GpuStateMeter.stop() (gpu_state.py:280) into frontier_run.py:1351 (cmd_seeml) and :1061 (cmd_torch) AFTER the run
  finished, so the measured row is lost. At 15:50 the same command decoded cleanly. 8 tests error on it
  (frontier_run_test.SeemlRowTest x6, SoftLabelsTest x1, gpu_state_test.MeterTest x1).
  Invariant: a meter is best-effort — no failure of a host probe may fail the run it measures.

## Power
Host on battery all day (38 % at 12:00, 22 % at 15:49): no absolute timing is quotable from this session.
