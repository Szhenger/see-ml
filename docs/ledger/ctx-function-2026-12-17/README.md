# Context distillation below f32, and the teacher pass (2026-12-17)

Host: Apple M5 (4 + 6 cores, 16 GB), **on battery, Low Power Mode on**, so
only ratios within one session are quoted. SmolLM-135M (49,152 classes) and
Qwen2.5-0.5B (151,936) with the corpora of
[ctx-distill-2026-12-14](../ctx-distill-2026-12-14/) and
[ctx-distill-2026-12-15](../ctx-distill-2026-12-15/README.md): 1,062 and
1,002 records of 128 positions, the same 1,896-token context, k = 32.

## 1. Where a real student leaves f32

The base student (no context) over every position of the SmolLM corpus, its
rest mass `q_R` in the log domain, against teachers at two temperatures.

| | T = 1 | T = 0.1 |
|---|---|---|
| positions | 135,936 | 135,936 |
| the teacher left mass on the rest (r > 0 as f32) | 135,936 | 131,332 |
| of them, `q_R` < 2^-80 (the floor: scored in the log domain) | 0 | 21,944 |
| of them, `q_R` < 2^-149 (0 in f32: was an infinite loss) | 0 | 522 |
| the least `q_R` | 2^-24 | 2^-268 |

Training at T = 0.1 (rank 8, AdamW 1e-4, 4 x 128 tokens, seed 7, 10 % held
out), main at `5d8221e` against this branch, hashes of the committed model:

| run | result |
|---|---|
| main, Metal and CPU | `loss became non-finite at step 1`, exit 1 |
| this branch, Metal, 4 steps, twice | `0f472d33d57577a0`, both |
| this branch, CPU, 4 steps, 10 and 3 threads | `a9cf2ca81b866db8`, both |
| 2 steps, a checkpoint, a resume for 2 more | the same two hashes |

The four training losses (0.051625, 0.075847, 0.059979, 0.076140) are equal
on both backends to the log's six decimals; the held-out loss falls from
0.0765389 to 0.0718016 on both, 8e-9 apart.

At T = 1 nothing moved: `ctx-kl` and `xent+ctx-kl` on Metal (12 steps) and
`ctx-kl` on the CPU (4 steps) commit the bytes main commits, loss logs
included.

## 2. The teacher pass

Where a batch of 16 records went, `distill_corpus.py` at main's `5d8221e`, MPS:

| | SmolLM | Qwen |
|---|---|---|
| a batch | 1,057 ms | 3,354 ms |
| the model's forward | 43.6 % | 42.4 % |
| `exp` in float64, one thread | 30.4 % | 29.7 % |
| the rest of the float64 post-processing | 22.3 % | 22.4 % |
| logits to the CPU; the context's cache copied and widened | 3.2 % | 5.3 % |
| the writer's checks | 0.4 % | 0.1 % |

The float64 half is row-wise, so it was tried on threads, in turn with the
device and beside it (the next batch's forward running meanwhile). Medians
of interleaved rounds, ms a batch:

| | SmolLM, 4 rounds of 8 | Qwen, 3 rounds of 3 |
|---|---|---|
| one thread, in turn (as committed) | 1,074 | 3,100 |
| 4 threads, in turn | 801 (1.34x) | 1,921 (1.61x) |
| 2 threads, beside the device | 753 (1.43x) | 1,880 (1.65x) |
| **4 threads, beside the device** | **743 (1.45x)** | **1,713 (1.81x)** |

Eight threads (an earlier block, SmolLM) gave 748 against four threads' 741.
Blocks of 32, 128 and 256 rows took the same time within the rounds' spread;
32 was kept, because four of them in flight hold 128 rows in float64 where
one block of 256 was held before. The device's own share grew as the CPU
worked: 496 ms a batch alone, 600 in turn with four threads, 716 beside them.
The cause was not established (Low Power Mode, where CPU and GPU share one
power budget, is a candidate). Nothing was measured on AC power.

End to end, the old tool (A) and the new one (B), A B B A, every corpus the
bytes recorded on 2026-12-16:

| | A | B | B | A | A / B | peak footprint, A and B |
|---|---|---|---|---|---|---|
| SmolLM | 75.8 s | 54.8 s | 55.1 s | 77.0 s | 1.39 | 7.4 and 7.2 GB |
| Qwen | 249.8 s | 123.7 s | 113.1 s | 204.9 s | 1.92 | 12.6 and 12.1 GB |

The two Qwen baselines differ by 20 %; pair by pair the ratio is 2.02 and
1.81.

With the model on the CPU, the tool's default device, the forward and the four
threads want the same cores and there is less to gain: SmolLM, 115 records, A
28.2 s, B 24.2 s, B 20.4 s, A 23.6 s, 1.17 and 1.16 pair by pair, the same
bytes.
