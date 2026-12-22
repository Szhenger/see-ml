# Compaction summary — the Research Instrument subproject (RI), 2026-12-21

State: review done (18 of 19 reviewer files final, S07 was finishing its mutation sweep), design written,
nothing fixed, nothing pushed. Everything is in `out/review-2026-12-21/` of the worktree
`review-2026-12-21`, committed locally on branch `worktree-review-2026-12-21`.

## The procedure that was run (input → procedure → check → result)

1. Pin. `origin/main` 46fd26c → a fresh worktree → `git log -1` → reviewed there only.
2. Baseline. `SEEML_BENCH=1 SEEML_ACCELERATE=1 sh build/build.sh` → 34 C++ suites, 747 tests, 0 failures;
   Python under the project venv 427 tests, 8 errors, all one defect (B-1, `tool/seeml/gpu_state.py:141`).
3. Partition. `slice.py` → every tracked file in exactly one of 18 slices; the script prints
   `UNASSIGNED []`; exclusions listed in REPORT.md.
4. Review. One independent reviewer per slice plus one for the PR #282 diff, given BRIEF.md only →
   `findings/<SLICE>.md`, each with trigger, evidence level, invariant and a coverage table.
   Result as reported: 0 HIGH, 27 MEDIUM, about 90 LOW.
5. Verify. Every MEDIUM read by me at its cited lines; `seed_shift` and `masked_accum` re-run; S06-1
   checked against `tokenizers` 0.23.2 → 1 downgraded, 2 merged into one root cause, 1 already on the roadmap.
6. Reconcile. Search of the 77 files of seven earlier review reports, with a control pattern → seven
   MEDIUMs were known and still open (S12a-1, S01-1, S03-1, S13b-1, S12b-1, S13b-2, S14-1), the rest are
   new. The first search (2026-12-21) searched nothing and its "none reported before" was wrong.
7. Design. SUBPROJECT.md: four root-cause classes (V validity, G guard, M measurement, S scale), the
   RI-LOOP (state → witness red on main → classify B0/B1/T/P → change → gate → record → control),
   stages A–D with a close condition per item, five owner decisions.

## What the subproject is

- Stage A, validity, blocks the next research round: A1 independent LoRA starts (`seed + adapter_index`
  makes seed 43 a one-site shift of seed 42; the 12-18 sweep used 42/43/44), A2 accumulation under a
  mask (mean of means, ratio 1.5), A3 a continued run keeps its best state, A4 exporter parity measured
  on the file, A5 one state per row in PR #282, A6 the harness's rules, A7 the input contract, A8 the SFT
  mask boundary.
- Stage B, guards: 20 real validator overlap rules, the emit-entry bound and the class-label bound have
  no test that fails without them; the oracle cannot fail on a dropped weight decay; fuzz builds lack UBSan; the certificate's
  bound never enters its verdict. B8 turns the mutation sweep into a tool so an item closes on a printed 0.
- Stage C, measurement: probes best-effort (B-1), power source travels with numbers, gate statistics.
- Stage D, scale: sweep manifest with job identity, writes above 2 GiB, checkpoint copy and hash,
  resume peak, tiled attention backward, compile and ingest passes.

## Not done

- No RI item was executed; no code changed.
- The coverage tables were not diffed mechanically against the slice manifests.
- S07's final counts; the final advisor check; any timing (battery all day).
- Not reproduced by me: the overlap sweep, the two S13b simulations, S13a-2, S13a-3.
- Nothing was pushed: auto mode blocked pushing the findings as a possible leak.

## Next

Decide E1 (seed default) and E2 (accumulation under a mask); then run RI-LOOP on C1 (smallest, makes the
Python suite green on this host) and A1.
