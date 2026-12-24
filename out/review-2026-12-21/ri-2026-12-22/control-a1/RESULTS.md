# Control for A1: result (2026-12-22, 13:04 to 13:43)

The protocol (`PROTOCOL.md`) was written before any run. Every acceptance line holds.

The tree was `local/ri-control` at bdd1840 (PR #282 + PR #287 + the local `lora_dynamics` fix) for the
whole run. At 13:45:35, after it, the branch moved to 77cfb56 (A3 merged; its last kept checkpoint is
not the recorded arm's), so a rerun checks out bdd1840 first; `run_control.sh` refuses any other HEAD.

| Step | Result |
|---|---|
| R, reproduction under the default rule | today's plan is the recorded plan byte for byte; 12 of 12 kept files of arm `t1` equal the recorded arm's |
| S, the sweep under `--lora-streams independent` | 18 arms |
| D, determinism | a second run of arm `t1` wrote the same 12 kept files |
| B, one state per row | every arm committed step 120, its last kept step (the 18 recorded arms too); `b-one-state.txt`, taken after `RESULT.txt`, which has no B line |
| A, the recorded analysis, unchanged | exit 0; 474 numbers, none non-finite |

## The leads, n = 3 starts, one run per arm

| Lead | Quantity (its line) | Recorded, `sum` rule | Control, `independent` | Verdict |
|---|---|---|---|---|
| L1 | layers' cosine across starts (at most 0.5) | 0.1247 [0.1235, 0.1257] | 0.1254 [0.1232, 0.1267] | holds |
| L1 | layers' cosine, two record orders (at least 0.8) | 0.9179 [0.9163, 0.9201] | 0.9172 [0.9168, 0.9179] | holds |
| L2 | layers' cosine, T = 1 against T = 0.1 | 0.8224 [0.8171, 0.8258] | 0.8218 [0.8212, 0.8221] | |
| L2 | head's named columns, same pair | 0.1889 [0.1853, 0.1942] | 0.2004 [0.1958, 0.2037] | |
| L2 | the gap between them (at least 0.3) | 0.6335 [0.6228, 0.6406] | 0.6213 [0.6175, 0.6263] | holds |
| L3 | never-named share under cross-entropy (at least 0.5) | 0.7854 [0.7472, 0.8146] | 0.8024 [0.8002, 0.8051] | holds |

No lead's mean moved by more than 0.017, and none came near its line.

## What else moved

The head's part of the update, not the layers'. Energy is a part's squared norm, not its share: the
head's is the update's squared norm times the head's share (`results.json`, each arm's `norm`² ×
`head_share`), the layers' is `layers_norm`²; per start (42, 43, 44):

| Objective | Head's energy, recorded | max ÷ min | Head's energy, control | max ÷ min | Layers' energy, recorded | Layers' energy, control |
|---|---|---|---|---|---|---|
| cross-entropy | 225, 197, 149 | 1.51 | 205, 210, 209 | 1.02 | 45.3, 45.5, 45.0 | 45.4, 45.1, 45.8 |
| T = 0.1 | 0.268, 0.247, 0.242 | 1.11 | 0.266, 0.247, 0.271 | 1.10 | 44.7, 44.4, 43.7 | 44.0, 44.0, 45.0 |
| T = 0.5 | 11.2, 9.87, 9.06 | 1.24 | 10.4, 9.25, 11.1 | 1.20 | 50.9, 50.7, 50.2 | 50.3, 50.6, 51.3 |
| T = 1 | 77.5, 62.0, 40.5 | 1.91 | 51.2, 51.5, 52.9 | 1.03 | 52.5, 52.2, 51.9 | 52.2, 52.2, 53.1 |
| T = 2 | 45.6, 35.9, 23.8 | 1.91 | 29.5, 29.7, 36.9 | 1.25 | 31.9, 31.8, 31.7 | 31.6, 31.7, 32.4 |

The layers' energy is the same under both rules, in every start and objective. The head's energy falls
from start 42 to 43 to 44 under all five recorded objectives; in the control it has no common order,
and its spread runs from 2 % (cross-entropy) to 25 % (T = 2). The five objectives of a start begin from
the same start matrices (all 211 A, the head's included, byte for byte), so a start's five rows are one
draw seen five times, not five replications: three draws against three, and no cause is claimed for
either pattern.

## What the control found in the tools

- PR #282's `tool/lora_dynamics.py` draws a run's step-0 A itself, with the default rule, in
  `Run.adapters(0)`. On an independent-stream package every element would be wrong (checked on the real
  211-adapter package: the twin's draw equals the plan's start A under `independent` exactly and differs
  in 100 % of elements under `sum`). The scratch tree carries a one-line fix (`package_streams`); neither
  pull request has it, because the file exists only on #282.
- Everything else read the package's own rule from its report, as #287 intends.
