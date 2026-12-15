## Amendment 5 — 2026-12-15, after Q5's first blocks, before any further run

Seen in Q5's blocks: every quad ran A B B A, so A held every first slot, and the
first run after the pause between quads has the highest GPU clock of its quad
(SmolLM block 2, quad 1: 7.12 against 6.92, 6.93, 6.90). An order that always
favours one arm is not cancelled by A B B A when the effect is in the first slot
alone. Ten of the twelve quads read B slower; that is what this bias predicts as
well as what a real cost would.

**Q5 on Qwen2.5-0.5B, continued.** Six more quads, alternating A B B A and
B A A B, the same packages rebuilt from the same two commits (A = d51d7de's
runtime, B = the branch tip's, whose Metal bits are ea46807's), 30 steps a run,
the discard rules unchanged. Reported: the median of the kept quads of this
block alone (the balanced one), and of all ten Qwen quads together; fewer than
three kept is "not established". The line stays 1.005 and the consequence stays
the one Amendment 4 wrote: the fix is kept either way.
The pair-alone timing (blocks/pair_alone.txt) was not part of Amendment 4; it is
reported beside the step ratio, not in place of it.
