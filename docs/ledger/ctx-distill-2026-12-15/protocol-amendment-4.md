## Amendment 4 — 2026-12-15, before the compensated sums are timed

The ctx-kl Metal kernels now sum the softmax denominator and the rest mass with
compensated f32 sums (commit ea46807): a few more additions a class in three of
the pair's passes. One question, asked before any run:

**Q5.** step(after) ÷ step(before) on Metal, the same plan and records, the
runner of d51d7de (A) against the runner of ea46807 (B), re-vendored onto one
package: SmolLM-135M (pkg_twin_ctx) and Qwen2.5-0.5B (pkg_twin_qwen). ABBA
quads, 60 steps (SmolLM) and 30 steps (Qwen) a run, four quads each, the discard
rules of Amendment 2, the median of the kept quads, fewer than three kept is
"not established".
**Line:** the ratio is not above 1.005 on either model. If it is, the cost is
reported beside the accuracy it buys and the fix stays — a loss 1e-5 low is a
correctness defect, half a percent of a step is a price — and the rest-mass
passes become the first place to win it back.
Host: battery, Low Power Mode on (as every block of 2026-12-14); ratios only.
