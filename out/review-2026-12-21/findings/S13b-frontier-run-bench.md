# S13b-frontier-run-bench — findings

Tree 46fd26c. Time-boxed review: the five PRODUCT files were read in full; the test files were mostly NOT read
(see Coverage — only test names and targeted greps were used to answer "do tests cover this"). Not done: the probe's
`--cost` arithmetic against the kernels (source/statistics/plan_work.h, outside the slice) and seeml-bench's own
report writer. Counts: HIGH 0, MEDIUM 4, LOW 11.

Reproduction script for everything marked REPRODUCED (standard library only, writes only under the scratch dir):
`python3 -B out/review-2026-12-21/scratch/S13b-frontier-run-bench/repro.py` (sections A–D).

## Findings

### S13b-1 — MEDIUM — `tool/frontier_run.py:1587-1591` — `matrix` takes any existing `row_NN.json` as this plan's row NN
Claim: `cmd_matrix` reuses `<dir of --out>/row_NN.json` whenever it exists (no `--force`), keyed by row index and
directory only; it never checks that the file came from this plan's job NN and prints nothing about the reuse.
Trigger: (a) rebuild a package (or edit a row's args: dtype, backend, steps) and rerun the same `matrix` command —
the old measurements are reported as the new run's; (b) `matrix planA.json --out out/a.json` then
`matrix planB.json --out out/b.json` — b.json holds A's rows under `"plan": planB.json`.
Evidence: REPRODUCED (repro.py A): a hand-written `row_00.json` ("torch eager") plus a plan whose only row is a
`seeml` job on `/nonexistent/pkg` → exit 0, "wrote b.json (1 rows)", `rows[0].system == "torch eager"`, no parity
problem; the job was never launched (it would have exited 1).
Why tests miss it: `grep matrix test/tool/frontier_run_test.py` finds no test of row reuse or of `--force` on matrix.
Invariant: a reused row is this job's (kind + args, and the package's plan_hash, recorded in the row and compared),
and every reuse is printed.

### S13b-2 — MEDIUM — `tool/bench_compare.py:376-400, 631-656, 662-696` + `.github/workflows/nightly.yml:484-489` — a loss under the epoch margin is absorbed with exit 0, and without an epoch the baseline ratchets down unbounded
Claim: a first red is a WARN (exit 0), a key that reads green the next night is "forgotten", and that green night's
report is promoted. So a persistent regression that reads just over 10 % one night and just under the next becomes
the rolling baseline; from then on only the pinned epoch (15 %) can see it. The epoch is optional and fails open:
a missing file (:631-642) and an epoch set aside after a policy / calibration-kernel change (:643-656) are NOTEs, and
the nightly drops `--epoch-baseline` on a reseed night. With no epoch every night may lose < 10 % forever.
Evidence: REPRODUCED (repro.py D, the test module's own `Gate` / `report` helpers, noise 0):
with an epoch — factors 0.88, 0.905, 0.88, 0.88 on one fixture → statuses 0, 0, 0, 0 (WARN; CLEARED + promoted;
promoted; promoted) and the baseline ends at 0.88 of the seed; without an epoch — ten nights at ×0.905 each → exit 0
and "promoted" every night, baseline at 0.37 of the seed.
Live configuration: the nightly passes `--epoch-baseline docs/ledger/bench-epochs/$BENCH_HOST.json --state --promote`;
`git ls-files docs/ledger/bench-epochs | wc -l` is 2 (count only — contents not read, per the brief) while the tool's
own docstring says the hosted runners rotate across six CPU models. Which two are pinned was not checked.
Why tests miss it: `test_a_red_that_recovers_is_forgotten` (bench_compare_test.py:214) asserts the alternating
bad / good sequence is exit 0 — it pins the absorption as intended; `test_compounding_drift_trips_the_epoch` covers
only the case where an epoch exists.
Invariant: a red that clears at the SAME commit is not promoted over (the state already carries both shas), and a
host with no usable epoch does not promote a slower report silently night after night (seed one, or fail).

### S13b-3 — MEDIUM (statistical) — `tool/autotune.py:202-212, 256, 281-306` — the winner is the maximum of 17 noisy scores and is never re-measured
Claim: `choose` applies the 3 % `--min-gain` to the best of the default grid's 16 arms + the analytic arm from one
sweep, with no confirmation run of winner vs default, so selection bias alone can clear the margin; `--rounds 1` is
accepted (each arm one bench run, the default arm the session's first).
Evidence: REPRODUCED by simulation on the tool's own `score_arms` / `choose` (repro.py C; 17 identical arms, 12
keys, 1000 sweeps): a tuned entry is written under the null in 0.0 % of sweeps with 2 % independent per-key noise,
but in 29 % with an added 2 % per-run common factor (56.7 % at 3 % + 3 %), and at `--rounds 1` in 23.8 % / 63 % /
78.7 % (1 % / 2 % / 3 % per-run). The noise model is my assumption; per-run common noise is what this repo's own
notes describe (a neighbouring build, power state). Impact is speed only (arms are claimed bit-identical — the tool
does not check that claim: no digest or loss is compared across arms), plus a re-seed of the bench gate.
Why tests miss it: autotune_test.py's twelve tests (names read) use a deterministic fake bench.
Invariant: a tuned entry is confirmed by a fresh winner-vs-default measurement, or the margin grows with the arm count.

### S13b-4 — MEDIUM (fails closed) — `tool/frontier_run.py:1533-1539` — the adapter-count rule refuses the documented torch twin
Claim: `parity_problems` expects the framework count unless `system == "SeeML"` and ignores a torch row's own
`config.expand_kv_heads`; a torch row run with `--expand-kv-heads` has SeeML's D→D k/v adapters (:922, :1089), so
on a grouped-attention model it is REFUSED (exit 3) although it is exactly the twin the `--lora-init` help describes.
Evidence: REPRODUCED (repro.py B, SmolLM-135M geometry 9 heads / 3 kv heads, rank 8):
`['torch eager / cpu / f32: 3024384 adapter parameters, expected 2840064 at rank 8']`.
Why tests miss it: `expand_kv` appears in frontier_run_test.py only for `expand_kv_heads(model)` itself (:377, :388).
Invariant: the expected count follows the row's k/v shape (`system == "SeeML" or config.expand_kv_heads`).

### S13b-5 — LOW — `tool/autotune.py:155-161, 171-174, 191-198` — the sweep's inputs are not validated
(a) `geometric_mean([])` is 0.0 and ties prefer the default: reports with no (fixture, threads) cell give
`default-is-best`, a table entry and exit 0 on zero measurements; (b) an arm with FEWER keys than the default is
scored over its subset and can win (`{"a@1": 120}` vs default `{"a@1": 100, "b@1": 100}` → "tuned: gains 20.0%");
only the reverse (a key the default lacks) is refused; (c) `tier_a` takes any float: 0 or a negative rate on a
non-default arm is a `math.log` traceback, `Infinity` wins. Evidence: (a), (b) REPRODUCED on the pure functions
(repro.py C); whether seeml-bench can emit such a report with exit 0 is PLAUSIBLE — check its writer for an empty
`threads` map and a non-positive steps-regression slope. Invariant: bench_compare's rule (`tier_a`, :130-152):
every arm, the same non-empty key set, every value a positive finite rate.

### S13b-6 — LOW (gate hole, documented) — `tool/frontier_run.py:1557` — rule 5 puts no bound on an int8-base row
Rows whose precision contains "int8" are dropped from the step-0 loss comparison and nothing else bounds them.
REPRODUCED (repro.py B): int8 rows at 99.0 and at 0.01 beside an f32 row at 4.4 → no problem. The tests pin the
exemption (frontier_run_test.py:89-91); only a non-finite value is refused (:923-927). Invariant: "expected to sit
above" is a checked band.

### S13b-7 — LOW — `tool/frontier_run.py:369, 378-383` — the Python checkpoint reader ignores both SEKP hashes
`read_seeml_adapters` unpacks `payload_hash` into `_` and never reads the v6 `header_hash`
(tool/seeml/formats.py:369-371, 389-392); it checks magic, version, plan hash and size, then reads only the
adapters' bytes. A checkpoint with a damaged payload or header is merged by `generate` / scored by
`torch --seeml-checkpoint` without a refusal. Evidence: READ. (Whether the runtime refuses the same file was not
checked here.) Invariant: the tool accepts only what the loader accepts.

### S13b-8 — LOW — `tool/frontier_run.py:403-411` — `torch_order` never yields when training records < batch
`range(0, n - batch + 1, batch)` is empty and the enclosing `while True` permutes forever: `next(order)` (:1031,
or :1007) spins at 100 % CPU instead of refusing. Trigger: `torch --batch 4` on a corpus with fewer than 4 training
records. Evidence: READ.

### S13b-9 — LOW — `tool/frontier_run.py:1097, 1245` — `peak_rss_bytes` is kilobytes on Linux
`ru_maxrss` is bytes on macOS, kilobytes on Linux; `_timed` (:1269) scales the SeeML child's figure by platform,
the torch / mlx rows do not. Evidence: READ.

### S13b-10 — LOW — `tool/frontier_run.py:1519-1521, 1533` — two parity rules skip without a word
A row with no `records_digest` (`sds_records_digest` returns None for a non-token corpus, :508-509) is left out of
the records rule; the adapter-count rule runs only when the plan names `model_dir` AND `rank` (`check`: both
flags). Neither omission is printed (compare `loss_rule_exclusions`). Evidence: READ.

### S13b-11 — LOW — `tool/frontier_run.py:776-791, 820-822` — greedy decoding edges
The end token is appended and decoded with special tokens kept, so the text and the report end in the EOS string;
`--prompt ""` with a tokenizer that adds no BOS gives ids [1, 0] and a traceback; the prompt is tokenized with
special tokens while rule 1's records are not. No sampling exists (argmax only: temperature / top-k / top-p are not
applicable) and no context-window check (rotary models; none needed for correctness). Evidence: READ.

### S13b-12 — LOW — `tool/autotune.py:294-306, 322-323, 353, 398` — what a table entry pins
`default-is-best` writes the default's VALUES as `hosts.<key>.cpu`, keyed by host alone, so a release that changes
the compiled-in defaults keeps the old ones for a tuned host; `--backend metal` still writes a `cpu` entry;
rounds ≥ 2 measure the default arm through explicit `--gemm-tiles` and round 1 through no flag (same schedule?
PLAUSIBLE — check runtime/executor/kernel_policy.h); the existing table is validated only after the sweep.

### S13b-13 — LOW — `tool/bench_compare.py:279-284` — a reference without calibration compares raw
A schema < 4 reference (an old pinned epoch) is compared un-normalized with a NOTE: on runners 15–35 % apart (the
file's figure) a faster runner hides a regression of that size. Evidence: READ.

### S13b-14 — LOW — `tool/bench_compare.py:573-580, 658-665` — a refusal in the epoch comparison drops tonight's rolling reds
`red` is written only at :662; a GateError from the epoch (wrong host, unreadable file) exits 1 with the previous
state file, so a first red against the rolling baseline that night is not recorded. Evidence: READ.

### S13b-15 — LOW (gate hole) — `tool/plan_cost.py:52, 194-201, 224-244` — the ledger pins section totals at one tiny geometry
Instructions replaced by others of equal count / FLOPs / operand extents pass (rows are left out by design), and all
16 fixtures share DECODER (dim 24, seq 6), so a cost that moves only at a real size class cannot move the ledger.
The ledger tests skip when the built tools are absent (plan_cost_test.py:227-228, 381-382, 520-521, 609-610); whether
a CI job asserts they ran was not checked. Evidence: READ.

Checked and clean: the segment-mask opcodes 56 / 57 (:158) match tool/seeml/formats.py:257; bench_compare's refusals
(non-rate values, zero overlap, missing key, host / release / policy / calibration mismatch, threshold range) read
correct and are covered by named tests; the nightly keeps the gate's exit code through `tee` (PIPESTATUS).
Recorded elsewhere, not re-derived: tool/seeml/gpu_state.py `_run` UnicodeDecodeError reaching frontier_run.

## Performance (algorithmic)
- `tool/plan_cost.py:215-221` + `tool/seeml/plan_cost.py:77-79` — one probe process per section: 64 launches and 64
  plan validations per ledger check for 16 fixtures; one call printing all four sections would be 16. Measure by
  process count.
- `tool/autotune.py:353` — table validity checked after (arms × rounds) bench runs; a bad `--out` wastes the sweep.
- Nothing super-linear found in the five files.

## Tests that cannot fail / coverage holes
- No test of `matrix` row reuse or `--force` (S13b-1); none of a twin row through `parity_problems` (S13b-4).
- bench_compare_test.py pins the absorption (S13b-2) as intended behaviour and has no no-epoch drift case.
- autotune_test.py (names only): no empty report, no arm with a different key set, no non-positive rate, no noise.
- plan_cost ledger tests skip without binaries; not established whether CI would notice an all-skipped run.
- Not assessed: frontier_run_test.py's torch-tier tests, bench_runtime_test.py, plan_cost_test.py's relations.

## Coverage
| File | Status |
|---|---|
| tool/bench_compare.py | FULL |
| tool/autotune.py | FULL |
| tool/frontier_run.py | FULL |
| tool/plan_cost.py | FULL |
| tool/seeml/plan_cost.py | FULL |
| test/tool/bench_compare_test.py | PARTIAL (1–250 read; 251–681 test names only) |
| test/tool/autotune_test.py | NOT READ (test names grepped) |
| test/tool/frontier_run_test.py | NOT READ (grep for matrix / force / expand_kv / int8) |
| test/tool/plan_cost_test.py | NOT READ (skip conditions grepped) |
| test/tool/bench_runtime_test.py | NOT READ |
| test/tool/plan_cost_ledger.json | NOT READ |
| test/tool/demo_digests.json | NOT READ |
