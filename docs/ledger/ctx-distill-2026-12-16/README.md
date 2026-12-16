# Context distillation, 2026-12-16: does it distill on Qwen2.5-0.5B?

Raw records behind [benchmarks.md](../../benchmarks.md), "Context
distillation, measured (2026-12-14)", the Qwen table under "Does it
distill?". Host: Apple M5, on battery (71 % to 69 % over the six minutes the
runs took). Nothing here is a timing: every number is a held-out loss, which
the power state does not enter. Local paths are written from `~`, in the
script and in the four reports' plan paths.

## What was asked

The 2026-12-14 table answered for SmolLM-135M alone: a student trained on
ctx-kl moved 62 % of the way to the teacher-with-context, a student trained
on the cross-entropy a tenth. Does the objective do the same on a model
three times wider in vocabulary?

## What was run

`e2e/students.sh`: the SmolLM procedure line for line, on Qwen2.5-0.5B.

- The corpora: the 2026-12-15 teacher pass (`ctx-distill-2026-12-15`:
  1,002 records of 128 positions, k = 32, T = 1, behind the same 1,626-token
  context) and the 2026-12-10 cross-entropy corpus. Their token records are
  identical (checked before the run: 1,002 x 129 ids, equal).
- Two students from the same model and adapter draw (`--lora-seed 42`):
  rank 8, alpha 16, AdamW at a constant 1e-4, 512 rows a step, 120 steps,
  `--val-frac 0.1 --seed 7` (100 held-out records, the positional tail),
  `--eval-every 0`, on Metal.
- Each committed student scored on the other's objective over the same 100
  records: a plan compiled from the student, its step-0 validation loss.
- Build `f62677c` (the token-limit commit on #271's head; no kernel or
  plan change against `a2282a1`).

## What it says

| student | divergence from the teacher-with-context | next-token loss, no context |
|---|---|---|
| the base model | 0.530 | 4.467 |
| trained on ctx-kl | 0.122 | 4.281 |
| trained on the cross-entropy | 0.614 | 3.777 |

(`e2e/RESULTS.txt`: each report's `validation_loss` is [before, after];
the base row is the two students' step-0 values.)

- The ctx-kl student moves 77 % of the way to the teacher (0.530 to 0.122);
  on SmolLM, 62 %.
- The cross-entropy student moves *away* from the teacher (0.530 to 0.614)
  while its own loss falls furthest (4.467 to 3.777): it learns the corpus.
- The ctx-kl student's next-token loss falls too (4.467 to 4.281), by a
  quarter of the cross-entropy student's fall.
- The ctx-kl run's held-out losses before and after, 0.53012609 and
  0.12166785, are the 2026-12-15 twin's SeeML values after the compensated
  sums to every printed digit (`ctx-distill-2026-12-15/README.md`): the
  same package settings rerun at another commit.

## What it does not say

One adapter draw, one corpus and one context on each model: an indication
of how the two objectives differ, not an interval. The teacher's own
next-token loss on these records was not measured.
