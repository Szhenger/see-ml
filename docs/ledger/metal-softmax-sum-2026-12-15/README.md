# The cross-entropy's Metal forward: a compensated denominator (2026-12-15)

Found while placing the context-distillation twin's first-step miss
([the ledger of that day](../ctx-distill-2026-12-15/README.md)): the Metal
softmax kernels summed a row's exponentials plainly in f32, one lane at a
time, and a running f32 sum near 2^k drops every term below 2^(k−25). The
lane holding the row's largest exponential lost the rest of its tail. The
cross-entropy forwards (`k_xent_fwd`, `k_xent_masked_fwd`, on main since
the loss moved to the GPU) had the same sum.

Host: Apple M5, on battery with Low Power Mode on; ratios only.

## The defect

Rows with a language model's logits (a bulk of N(0, 3), one class 20 above
it), Metal against the f64 value:

| | 49,152 classes | 151,936 classes |
|---|---|---|
| loss, the label in the bulk | −5.3e-6 | −1.0e-5 |
| loss, the label the largest class (the committed test's rows) | −1.6e-6 | −8.0e-6 |
| a row's probabilities, worst (sum − 1) | +3.9e-6 | +1.9e-5 |
| the CPU backend (f64 sums), loss | within 5e-8 | within 5e-9 |

Real data, the first training steps (`*_cpu.csv`, `*_metal_before.csv`,
`*_metal_after.csv`; the loss log prints six decimals). Step 1 depends on
no update; later steps also carry the two backends' ordinary divergence.

| | CPU | Metal before | Metal after |
|---|---|---|---|
| SmolLM-135M, step 1 | 3.974143 | 3.974138 (−5.0e-6) | 3.974142 (−1.0e-6) |
| SmolLM-135M, step 2 | 4.159184 | 4.159179 (−5.0e-6) | 4.159183 (−1.0e-6) |
| SmolLM-135M, step 3 | 4.355031 | 4.355025 (−6.0e-6) | 4.355030 (−1.0e-6) |
| Qwen2.5-0.5B, step 1 | 4.445738 | 4.445724 (−1.4e-5) | 4.445738 (0) |
| Qwen2.5-0.5B, step 2 | 3.978723 | 3.978705 (−1.8e-5) | 3.978719 (−4.0e-6) |
| Qwen2.5-0.5B, step 3 | 4.767707 | 4.767701 (−6.0e-6) | 4.767715 (+8.0e-6) |

## The repair

The two helpers the ctx-kl kernels use (`comp_add`, `simd_sum_tree_comp`):
each lane keeps its additions' rounding errors and the shuffle tree carries
them. Compensated, the committed test's rows read within 5e-8 of the f64
loss on Metal as on the CPU, and a row's probabilities sum within 8e-8 of 1.

## What it costs (`pair_alone.txt`)

The pair alone — forward, backward and flush, 512 rows, 40 pairs a run,
A B B A twice. Minima of the four runs a side: 5.812 → 5.806 ms at 49,152
classes and 17.641 → 17.625 ms at 151,936 (0.999 both). The medians were
noisier that hour (1.015 and 1.003). The pair is under 3 % of a step.

## What moves

Every Metal cross-entropy run's bits. The local gate's three committed
Metal checks, before → after: the demo `599d1643` → `860d0e9f`; SmolLM-135M,
12 steps `a4a13443` → `209a6c81`; 40 steps `33ed292a` → `5096b74a`. The CPU
checks and all eight plan-byte checks are unchanged, and all 34 suites pass
at three thread widths.
