# Context distillation — performance protocol (written 2026-12-14, before any ctx-kl timing)

Host: Apple M5, on battery, Low Power Mode ON (GPU power-capped: see
docs/benchmarks.md "Record the GPU's clock"). Every timed row records
`gpu_state`; ratios are only taken between rows of one session, interleaved.

## Questions and pre-stated lines

Q1 — no regression on what existed. The eight perf plans' bytes and the
SmolLM-135M committed bits are the gate's (identity). Timing: the SmolLM-135M
exact Metal step and exact CPU step, this branch against main 4a6b232, ABBA
quads. Line: equivalent within ±3 % (90 % CI inside [0.97, 1.03]), as the
2026-12-10 H1 test. The CPU cross-entropy path matters most: its RowSoftmax
was refactored to return (max, sum).

Q2 — what the new loss costs. Same model, same records, same rank/batch:
step(ctx-kl) ÷ step(xent), SeeML against itself, on CPU and on Metal.
Prediction (written before measuring): CPU ≤ 1.03 (one extra pass over q per
row); Metal 1.05–1.10 on SmolLM-135M (49,152 classes) and more on
Qwen2.5-0.5B (151,936), because the pair is CPU-resident on Metal while
cross-entropy runs on the GPU.
Line: ctx-kl within 3 % of xent on each backend. Above the line on Metal →
build the deterministic GPU kernel pair and re-measure; above it on the CPU →
profile the kernel first.

Q3 — against the frontier, as the earlier evaluations did. The same sparse
objective in PyTorch (top-k gather + rest bucket, f32, compiled) on MPS and on
CPU, same records and adapters: SeeML throughput ÷ PyTorch's. Reference
points from 2026-12-10 for the xent step: Metal exact ÷ compiled MPS 1.197
(SmolLM) and 0.998 (Qwen); CPU exact ÷ compiled CPU 0.381 / 0.266. Line: the
ctx-kl ratios are not below the xent ratios of the same session by more than
5 % (the feature must not be where SeeML falls behind).

Q4 — the teacher pass. Records per second on SmolLM-135M with the context's
KV cache reused against recomputing the context per batch (the tool's own
uncached path), same device. Line: reuse is faster whenever the context is
longer than the record; report the factor.

## Method
- Packages built from this tree with tool/pack_update.py; rows through
  tool/frontier_run.py (runner clock, gpu_state recorded, first launch taken
  untimed); ABBA order within a pair; ≥ 4 quads for Q1, ≥ 4 interleaved pairs
  for Q2/Q3; medians and min–max reported; no row dropped silently.
- Nothing else running (no builds, no agents) during a timed block.
- Deterministic companions (no clock): per-plan instruction counts, GEMM and
  attention FLOPs, bytes read and written per step from the validator's own
  extents, Metal dispatches after fusion — the cost model of the new test
  framework — recorded for every timed plan.

## Stop rules
Battery ≤ 25 %: stop timing, report what was measured. A result outside its
line is investigated and reported as found; no line is moved after the data.

## Amendment 1 — 2026-12-14, before any further timing

**The first Q2 readings are withdrawn (Metal 1.070, CPU 1.006).** They compared
`pkg_xent` with `pkg_ctx`, and those two plans differ in more than the loss:
`--loss ctx-kl` needs `--data`, and with `--data` the compiler's default
`--segment-mask auto` turned the segment mask on (6 of 1,062 windows hold more
than one document), so `pkg_ctx` runs 30 `attn.fwd.seg` + 1 `segment.starts`
where `pkg_xent` (compiled without `--data`, as the 12-10 benchmark was) runs 30
plain `attn.fwd`. Found by `seeml-plan-probe --cost` (commit 2b4a594), not by the
clock. One undisturbed matched pair (xent+mask 220.8 ms, ctx-kl+mask 237.2 ms)
suggests the loss is the gap, but it is one pair taken while three builds ran.
There is no valid Q2 baseline until the 2×2 below is timed on a quiet machine.

**New rule (all questions).** Before two plans are timed against each other,
`python3 tool/plan_cost.py compare A B` must show that they differ only in the
rows under test; the comparison's output is saved beside the timing.

**Q2, restated as a 2×2** (loss {xent, ctx-kl} × attention {plain, masked}), all
four compiled from the same tree with the same flags, from fresh package
directories (a re-pack keeps the old vendored runtime):
  - pkg_xent (plain), pkg_xent_seg (masked, `--data smollm.sds`),
    pkg_ctx_noseg (`--segment-mask off`), pkg_ctx (masked).
  - Q2a (the loss): ctx-kl ÷ xent within each attention kind. Line 3 %.
  - Q2b (the mask, a finding of its own): masked ÷ plain within each loss.
    No line pre-set; reported.
  - Interleaved in one quiet block (no build running: every run records the
    busiest foreign process's %CPU and the GPU's mean active state; a run with
    a foreign process above 50 % CPU is discarded and repeated).
  - If Q2a on Metal is ≤ 1.03 before the GPU kernels, the protocol never asked
    for them: say so, and judge the kernels on their own measurement.

**Deterministic companion for Q2a (owed).** The traffic of the two plans is
equal to 0.003 %, so traffic cannot see a CPU-resident loss. The metric that
can: the count of instructions a Metal range runs on the CPU (each a drain of
the pending GPU work). To be added to the backend as a counter and to the
probe's output, and held by a test: a ctx-kl plan runs no more CPU-resident
instructions per step than the xent plan.

**Q3 and the twin.** tool/frontier_run.py's torch row has no segment mask, so
every SeeML plan compared with PyTorch is compiled with `--segment-mask off`.

**xent+ctx-kl** (added). The mixed objective runs both loss pairs and one extra
N×C add (cost: +7 train instructions on the fixture; on SmolLM about +0.9 GB of
traffic a step). Timed as its own row against xent; if above the 3 % line, the
candidate is one fused kernel at equal temperature (one softmax, mixed targets).

## Amendment 2 — 2026-12-14, after blocks A and B, before any further block

Seen in A and B: the machine is in interactive use (WebKit, WindowServer, an
XProtect scan of each newly built binary). Two things follow.

**Discard rule, completed.** A run is discarded when (a) a foreign process is
above 50 % CPU at the mid-run sample (as before), or (b) its GPU mean active
state is more than 0.45 below the median of its arm's runs in the block (the
GPU was contended or capped harder). A quad with a discarded run is dropped
whole. The block's ratio is the median of the kept quads' ratios; fewer than
three kept quads is reported as "not established". Applied to A and B as they
stand (nothing already measured is re-interpreted to pass a line).

**The arms run at different GPU clocks, and the wall-clock ratio is what is
reported.** In clean runs the ctx-kl arm's mean active state is about 0.3
above the cross-entropy arm's (7.37 vs 7.06). Under the Low Power Mode cap the
governor sets the clock by power, so the wall-clock ratio on this host is the
ratio under the cap; the ratio at a pinned clock (AC power) is owed with the
AC rerun already owed for the 12-10 numbers. K's serialized profile (peak
clock) puts the pair's extra kernel time at +2.4 ms a step.

**Lifecycle finding (not a step-time question).** The runner's lifecycle split
showed the ctx-kl package spending 0.33 s more per evaluation than the
cross-entropy package (21 held-out records): the ragged-set rescoring ran every
batch's rows on one core. Fixed (commit a5ad58d): 2.00 s → 1.48 s for two
evaluations against 1.43 s; held-out losses unchanged to eight digits. The
step-path code is untouched, so block A (run on pkg2) stands; later blocks use
pkg3 (the same plans, the runtime with the fix).

## Amendment 3 — 2026-12-14, before the twin and Q3 are run

**Twin (correctness against PyTorch, not a timing).** SmolLM-135M, the ctx-kl
package compiled with `--lora-seed 42` over smollm_ctx.sds, the runner at
`--val-frac 0.1 --seed 7`, 120 steps on Metal with `--loss-log`; the torch row
with `--soft-labels smollm_ctx.sds --lora-init seeml --order seeml
--expand-kv-heads --lora-seed 42 --seed 7`, MPS, f32, compiled. Criteria, set
by the cross-entropy twin's own record (2026-11-30: agreement to 3e-5 for 66–78
steps, then the usual chaotic separation):
  (i) validity: the first step's loss agrees within 1e-5 relative;
  (ii) the first 50 steps agree within 1e-4 relative;
  (iii) reported, no line: the first step past 1e-4, the largest difference
       over all steps, and the held-out loss at step 0 on both sides.
The earlier wish ("1e-5 for 100+ steps") was stricter than the cross-entropy
path itself achieves and is withdrawn before any data.

**Q3.** `out/ctx/q3.sh metal 2` then `cpu 1` if the battery allows (floor
30 %): arms Sx, Sc (SeeML runner clock) and Tx, Tc (frontier_run torch,
compiled, f32; Tc with `--soft-labels`), order Sx Tx Tc Sc Sc Tc Tx Sx a round.
R = torch step ÷ SeeML step for each objective; the line: R(ctx-kl) is not
more than 5 % below R(xent).
