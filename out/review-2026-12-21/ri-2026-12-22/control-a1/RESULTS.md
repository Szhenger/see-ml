# Control for A1: result (2026-12-22, 13:04 to 13:43)

The protocol (`PROTOCOL.md`) was written before any run. Every acceptance line holds.

| Step | Result |
|---|---|
| R, reproduction under the default rule | today's plan is the recorded plan byte for byte; 12 of 12 kept files of arm `t1` equal the recorded arm's |
| S, the sweep under `--lora-streams independent` | 18 arms |
| D, determinism | a second run of arm `t1` wrote the same 12 kept files |
| B, one state per row | every arm committed step 120, its last kept step (the 18 recorded arms too) |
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

The head's part of the update. Per start (42, 43, 44), the update's norm and the head's share of its
square at T = 1:

| | norm | head share | layers' energy | head's energy |
|---|---|---|---|---|
| recorded, `sum` | 11.40, 10.69, 9.62 | 0.597, 0.543, 0.438 | 52.4, 52.2, 52.0 | 77.5, 62.0, 40.5 |
| control, `independent` | 10.17, 10.18, 10.30 | 0.495, 0.496, 0.499 | 52.2, 52.2, 53.1 | 51.2, 51.5, 52.9 |

The layers' energy is the same under both rules and in every start. The head's energy spans a factor of
1.9 over the recorded starts and 3 % over the control's. All arms of one start share one head matrix, so
this is three draws against three draws: it shows that a start's head matrix can move the head's share
a great deal, not that either rule does. It is reported, with no conclusion.

## What the control found in the tools

- PR #282's `tool/lora_dynamics.py` draws a run's step-0 A itself, with the default rule, in
  `Run.adapters(0)`. On an independent-stream package every element would be wrong (checked on the real
  211-adapter package: the twin's draw equals the plan's start A under `independent` exactly and differs
  in 100 % of elements under `sum`). The scratch tree carries a one-line fix (`package_streams`); neither
  pull request has it, because the file exists only on #282.
- Everything else read the package's own rule from its report, as #287 intends.
