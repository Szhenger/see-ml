# Context distillation, 2026-12-15: the twin against PyTorch on two models

Raw records behind [benchmarks.md](../../benchmarks.md), "Context
distillation, the twin on two models (2026-12-15)". Host: Apple M5, on
battery with Low Power Mode on, as on 2026-12-14 — so every timing here is
a ratio taken within one session, and no absolute number is a claim.
Local paths are written from `~`.

## What was asked

The 2026-12-14 twin (SmolLM-135M) met its 50-step line and missed its
first-step line, 1.22e-5 against 1e-5 relative, and the miss was put down
to the line's scale. The same twin on Qwen2.5-0.5B, whose vocabulary is
three times wider, was owed. It was run first with the kernels of
`d9538e3`, unchanged.

## What was found

**Both lines missed on Qwen, one-signed** (`twin/qwen_seeml_before.csv`
against `twin/qwen_torch.json`): first step 2.10e-5 relative, 1.23e-4 over
the first 50 steps (first step past 1e-4: 41), SeeML *below* PyTorch on 50
steps of 50 by a steady 1.1e-5 — and, read again, below it on 46 of
SmolLM's first 50 by 2e-6 to 4e-6. A difference that keeps its sign is not
rounding and not divergence.

**The first step on five arithmetic paths** (`points/`; the loss of step 1,
which depends on no update):

| path | SmolLM-135M | minus the reference | Qwen2.5-0.5B | minus the reference |
|---|---|---|---|---|
| PyTorch, CPU, f64 (the reference) | 0.310261193 | | 0.529005536 | |
| PyTorch, CPU, f32 | 0.310261130 | −6.3e-8 | 0.529004812 | −7.2e-7 |
| PyTorch, MPS, f32 (not compiled) | 0.310260683 | −5.1e-7 | 0.529004216 | −1.3e-6 |
| SeeML, CPU | 0.310261 | −1.9e-7 | 0.529006 | +4.6e-7 |
| SeeML, Metal, kernels of `d9538e3` | 0.310257 | **−4.2e-6** | 0.528993 | **−1.25e-5** |
| SeeML, Metal, compensated sums | 0.310261 | −1.9e-7 | 0.529005 | −5.4e-7 |

(SeeML's loss log prints six decimals, so its rows resolve 5e-7.) Four
paths agree; SeeML's Metal loss alone was low.

**The cause** is the one fixed in the CPU kernels on 2026-11-30, at a
thirty-second of its size. A running f32 sum near 2^k drops every term
below 2^(k−25), and each of a row's 32 GPU lanes summed its exponentials
plainly: the lane holding the row's largest one lost the rest of its tail.
On rows with a language model's logits (a bulk of N(0, 3) and one class 20
above it; a temporary test case) the softmax denominator read low, every
stored probability high and the loss low by the same fraction:

| | 49,152 classes | 151,936 classes |
|---|---|---|
| ctx-kl loss, Metal minus f64 | −3.8e-6 | −8.2e-6 |
| mean of (sum of a row's stored q) − 1, Metal | +3.9e-6 | +9.8e-6 |
| the same on the CPU (f64 sums) | −3.9e-9 | −2.5e-10 |
| cross-entropy loss, Metal minus f64 (`k_xent_fwd`, on main) | −5.3e-6 | −1.0e-5 |

**The fix** (`ea46807`): the softmax denominator and the rest mass of the
ctx-kl kernels are compensated sums — each lane keeps its additions'
rounding errors, and the tree that joins the lanes carries them. On the
same rows, with a teacher cut from the student (KL = 0), Metal's KL reads
within 5e-8 of zero and a row's probabilities sum within 8e-8 of 1, as the
CPU's do (`tail.txt` has the test cases' own lines, before and after). The
cross-entropy forwards — `k_xent_fwd` and `k_xent_masked_fwd` — are not
changed here: that moves the committed Metal bits of every cross-entropy
run, and a plan with the composite objective keeps the bias in its
cross-entropy half until then.

## The twin, before and after

120 steps, Metal against PyTorch MPS (compiled, f32); the same records,
adapter draw, order and teacher; the criteria of the protocol's third
amendment. `twin/` (SmolLM's PyTorch curve is the 2026-12-14 ledger's
`twin/torch_twin.json`).

| | first step | first 50 steps, worst | all 120, worst | below PyTorch, of 50 |
|---|---|---|---|---|
| line | ≤ 1e-5 | ≤ 1e-4 | reported | |
| SmolLM-135M, before | 1.22e-5 | 1.31e-5 | 5.18e-5 | 46 |
| SmolLM-135M, after | **7.3e-7** | 4.8e-6 | 5.4e-6 | 10 |
| Qwen2.5-0.5B, before | 2.10e-5 | 1.23e-4 | 1.73e-4 | 50 |
| Qwen2.5-0.5B, after | **1.7e-6** | 1.5e-5 | 5.0e-5 | 0 |

Held-out loss before and after training (SeeML | PyTorch): SmolLM
0.44537994, 0.16838033 | 0.44537966, 0.16838024; Qwen 0.53012609,
0.12166785 | 0.53012470, 0.12166579. What is left on Qwen is one-signed
the other way, SeeML 1.5e-6 *above* PyTorch on MPS — and by the table
above it is PyTorch's MPS path that sits 1.3e-6 below the f64 reference
there.

Qwen's teacher pass (`teacher/qwen_distill.json`): 1,002 records of 128
positions, k = 32, T = 1, a context of 1,626 tokens, 217 s on MPS; the mean
rest mass is 0.255.

## What the fix costs

Asked before any run (`protocol-amendment-4.md`): the step after ÷ before
on Metal, one plan, the two runtimes re-vendored onto one package, four
quads a model; the line, not above 1.005. What was then run, in order:

| block | quads (kept) | median of the kept | by the rule |
|---|---|---|---|
| SmolLM-135M, the registered four (`Q5_smollm_metal.txt`) | 4 (2: 1.0049, 1.0069) | 1.0059 | not established |
| SmolLM-135M, four more, run without an amendment (`Q5_smollm_metal_2.txt`) | 4 (3) | 1.0019 | established |
| SmolLM-135M, the eight together | 8 (5) | **1.0021** | established |
| Qwen2.5-0.5B, the registered four (`Q5_qwen_metal.txt`) | 4 (2: 1.0055, 1.0106) | 1.0081 | not established |
| Qwen2.5-0.5B, six more in a balanced order (`Q5_qwen_metal_balanced.txt`; `protocol-amendment-5.md`, written first) | 6 (4) | **0.9952** | established |
| Qwen2.5-0.5B, the ten together | 10 (6) | 1.0011 | established |

- Against the line: Qwen meets it in the balanced block. SmolLM's
  registered block did not establish a ratio; with four more quads, which no
  amendment covered, it reads 1.0021.
- The first three blocks ran every quad A B B A, and eleven of their twelve
  quads read B slower. Amendment 5 put that down to A holding the first slot
  of every quad, where it said the GPU clock is highest (and counted ten).
  The first slot had its quad's highest GPU clock in six of those twelve
  quads and ran 0.7 to 1.0 % faster than the other three on average; in
  the balanced block it had the highest clock in one quad of six and ran
  1.0 % slower. So the premise did not replicate, and whether it explains
  the one-sided blocks is not known. What the blocks say together: no cost
  shows, and with single quads spreading 3 % and four to six of them kept
  a block, nothing below about a percent of a step can be resolved here.
- Beside the step ratio, not in place of it — the pair alone
  (`blocks/pair_alone.txt`; forward, backward and flush, 512 rows, 40 pairs
  a run, A B B A twice; not part of the question asked beforehand): 7.45 →
  7.40 ms at 49,152 classes (0.993) and 22.70 → 22.78 ms at 151,936
  (1.004). The pair is 3.3 % of a SmolLM step and 3.4 % of a Qwen step.

Reduced with the 2026-12-14 ledger's `blocks/analyze.py` and its rules.

## Where the rest bucket is lost (`ladder.txt`)

A stored probability on the GPU equals the CPU's to an ulp down to FLT_MIN
and is exactly 0 below it; the CPU keeps subnormals to 2^−149. So Metal
loses a rest bucket about 87·T below the row's best logit and the CPU about
104·T. The review's finding that `rest / q_R` could overflow in the Metal
backward needs a subnormal `q_R`, which this GPU never stores; the backward
now scales the pair before dividing for a device that would. It does not
reach subnormal q written by a CPU-resident forward and summed by this GPU,
which flushes them: `q_R` reads 0 there and the rest gradients are not
finite beside the CPU's finite loss — a pairing only the step-timing
builds' phase split can make (the kernel's comment says the same).

## Bits

The runtime of `ea46807` and of `07503db` (the review follow-ups) write the
same bytes after six Metal steps of the SmolLM twin plan. Every
cross-entropy configuration's committed bits are unchanged (the gate).
