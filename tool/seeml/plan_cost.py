"""The cost of a plan, read off the plan: performance without a clock.

Why (2026-12-14). A wall-clock ratio on a laptop measures the machine as
well as the code: under Low Power Mode a busy GPU is clocked 30 % below its
peak, a build in another terminal moves a step by 10 %, and a claim needs
ABBA quads and a quiet hour to hold. The work a plan asks for has none of
that: `seeml-plan-probe --cost` reads a sealed plan's validated instruction
stream and states, section by section, the instruction count, the GEMM and
attention FLOPs (source/statistics/plan_work.h) and the operand traffic —
the bytes every instruction reads and writes, from the extents the
validator proved. It is a function of the plan's bytes alone: the same on
every run, thread count, power state and host. So it can be held by a test.

This module is the Python side: run the probe over a plan's four programs,
reduce a section to the totals a ledger pins, and name the rows on which
two plans differ. Its first use is the rule it was written for: before two
plans are timed against each other, their cost must differ only in the rows
under test. (The first context-distillation timing compared a ctx-kl plan
with an xent plan and read 1.070; the cost showed the two also differed in
thirty attention instructions — `--data` had turned the segment mask on in
one of them. The clock cannot say that. The cost says it in a second.)

What the numbers bound. FLOPs bound the GEMM-bound part of a step; traffic
bounds the bandwidth-bound part (losses, elementwise maps, optimizer
steps) from above: the bytes its operands span, not the passes a kernel
makes over them. Two opcodes read less than they span, so a plan that has
more of either is billed more than it moves: embed.fwd its whole table,
whatever the batch (113 MB at SmolLM-135M's 49,152 by 576, a gather;
--remat on runs it again), and attn.dv.tiled a v it never reads. Neither
number is a time. A change that lowers a cost and not the clock has
found work that was free; a change that moves the clock and not a cost has
changed a kernel, not the plan.

Standard library only (subprocess, json): tier 0.
"""
import json
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

# The four programs of a plan, in the header's order.
SECTIONS: Sequence[str] = ("train", "step", "eval", "merge")
# A section's totals: what a ledger pins and a comparison reports first.
TOTALS: Sequence[str] = ("instructions", "gemm_flops", "attention_flops",
                         "bytes_read", "rodata_bytes_read",
                         "source_bytes_read", "bytes_written")
Cost = Dict[str, Any]            # one section, as the probe prints it
Row = Tuple[int, int, int]       # count, bytes read, bytes written


class CostError(Exception):
    """The probe refused the plan, or printed something that is not a cost."""


def section_cost(probe: str, plan: str, section: str,
                 relaxed: bool = False) -> Cost:
    """`seeml-plan-probe --cost` for one section of `plan`. `relaxed` names
    the measurement permission an uncertified relaxed plan needs
    (--relaxed-for-measurement); nothing is executed either way."""
    cmd = [probe, "--plan", plan, "--section", section, "--cost"]
    if relaxed:
        cmd.append("--relaxed-for-measurement")
    done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True)
    if done.returncode != 0:
        raise CostError("%s: %s" % (plan, done.stderr.strip() or
                                    "seeml-plan-probe exit %d" % done.returncode))
    try:
        cost = json.loads(done.stdout)
    except ValueError as err:
        raise CostError("%s: the probe printed no cost (%s)" % (plan, err))
    if not isinstance(cost, dict) or \
            any(key not in cost for key in TOTALS) or "rows" not in cost:
        raise CostError("%s: the probe printed no cost" % plan)
    return cost


def plan_cost(probe: str, plan: str, relaxed: bool = False) -> Dict[str, Cost]:
    """Every section's cost, keyed by section name."""
    return {s: section_cost(probe, plan, s, relaxed) for s in SECTIONS}


def totals(cost: Cost) -> Dict[str, int]:
    """A section's totals — the ledger's unit."""
    return {key: int(cost[key]) for key in TOTALS}


def rows(cost: Cost) -> Dict[str, Row]:
    """A section's per-opcode rows, by opcode name."""
    return {str(r["name"]): (int(r["count"]), int(r["bytes_read"]),
                             int(r["bytes_written"]))
            for r in cost["rows"]}


def differing_rows(a: Cost, b: Cost) -> Dict[str, Tuple[Optional[Row],
                                                        Optional[Row]]]:
    """The opcodes whose rows differ between two sections: name -> (a's row,
    b's row), None where a section has no such instruction."""
    ra, rb = rows(a), rows(b)
    return {name: (ra.get(name), rb.get(name))
            for name in sorted(set(ra) | set(rb))
            if ra.get(name) != rb.get(name)}


def compare(a: Dict[str, Cost], b: Dict[str, Cost]) -> List[str]:
    """What differs between two plans' costs, as lines; empty when nothing
    does. Totals first, then the rows, section by section."""
    lines: List[str] = []
    for section in SECTIONS:
        ta, tb = totals(a[section]), totals(b[section])
        moved = [key for key in TOTALS if ta[key] != tb[key]]
        diff = differing_rows(a[section], b[section])
        if not moved and not diff:
            continue
        lines.append("%s:" % section)
        for key in moved:
            lines.append("  %-18s %d -> %d (%+d)" %
                         (key, ta[key], tb[key], tb[key] - ta[key]))
        for name, (ra, rb) in diff.items():
            lines.append("  %-18s %s -> %s" % (name, _row_text(ra), _row_text(rb)))
    return lines


def _row_text(row: Optional[Row]) -> str:
    if row is None:
        return "absent"
    return "%d x, %d B read, %d B written" % row
