#!/usr/bin/env python3
"""The 2026-12-18 sweep against its protocol (protocol.md): every number
from the runs' kept checkpoints through tool/lora_arms.py, each lead held to
the line written before the runs, every interval over the three adapter
starts (n = 3).

    analyze.py ARMS MATERIALS TEACHERS [--json results.json]

ARMS is the folder the sweep's runs wrote (the packages p_<name>, the
checkpoints <name>.step-<N>, the reports <name>.json); MATERIALS holds the
cross-entropy corpus smollm.sds; TEACHERS the ctx-kl corpora
smollm_t<T>.sds. The arms' names are those of the 12-17 and 12-18 scripts
(docs/ledger/lora-dynamics-2026-12-17, sweep.sh here).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tool"))

import lora_arms as la  # noqa: E402

TEMPERATURES = ("0.1", "0.5", "1", "2")
STARTS = (42, 43, 44)
STEPS = (10, 60, 120)


def arm_names(start):
    """{objective: (run, package, record order)} of one adapter start: the
    12-17 arms for 42 (and its T = 1 arm from start 43), 12-18's otherwise."""
    if start == 42:
        names = {"ce": ("ce", "ce"), **{t: ("t" + t, "t" + t)
                                        for t in TEMPERATURES},
                 "1@8": ("t1_order8", "t1")}
    else:
        s = f"s{start}_"
        names = {"ce": (s + "ce", s + "ce"),
                 **{t: (s + "t" + t, s + "t" + t) for t in TEMPERATURES},
                 "1@8": (s + "t1_order8", s + "t1")}
        if start == 43:  # the 12-17 control from start 43 is its T = 1 arm
            names["1"] = ("t1_init43", "t1_init43")
            names["1@8"] = ("s43_t1_order8", "t1_init43")
    return {k: (run, pkg, 8 if k == "1@8" else 7)
            for k, (run, pkg) in names.items()}


def interval(values):
    return {"n": len(values), "mean": sum(values) / len(values),
            "min": min(values), "max": max(values), "values": values}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("arms")
    p.add_argument("materials")
    p.add_argument("teachers")
    p.add_argument("--json", default=os.path.join(HERE, "results.json"))
    args = p.parse_args(argv)
    import numpy as np

    def corpus(objective):
        if objective == "ce":
            return os.path.join(args.materials, "smollm.sds")
        t = objective.split("@")[0]
        return os.path.join(args.teachers, f"smollm_t{t}.sds")

    arms = {}
    for start in STARTS:
        for objective, (run, pkg, order) in arm_names(start).items():
            arms[start, objective] = la.Arm(
                np, run, os.path.join(args.arms, "p_" + pkg),
                os.path.join(args.arms, run), start, order, corpus(objective))
    rows = {f"{s}/{o}": la.arm_row(np, a) for (s, o), a in arms.items()}

    def pair(one, other):
        return la.pair_row(np, arms[one], arms[other], list(STEPS))

    out = {"arms": rows, "pairs": {}}
    # L1: the T = 1 runs of two starts; the two orders of one start.
    starts = [(a, b) for i, a in enumerate(STARTS) for b in STARTS[i + 1:]]
    across = {f"{a}~{b}": pair((a, "1"), (b, "1")) for a, b in starts}
    orders = {str(s): pair((s, "1"), (s, "1@8")) for s in STARTS}
    out["pairs"]["T1 across starts"] = across
    out["pairs"]["T1 two orders"] = orders
    l1_across = [r["layers"][120] for r in across.values()]
    l1_orders = [r["layers"][120] for r in orders.values()]
    # L2 and the rest: objectives against T = 1, within each start.
    within = {}
    for other in ("0.1", "0.5", "2", "ce"):
        within[other] = {str(s): pair((s, "1"), (s, other)) for s in STARTS}
    out["pairs"]["T1 against, within a start"] = within
    head_named = [within["0.1"][str(s)]["head"]["named"] for s in STARTS]
    layers_01 = [within["0.1"][str(s)]["layers"][120] for s in STARTS]
    gap = [a - b for a, b in zip(layers_01, head_named)]
    # L3: the cross-entropy arm's update in columns no record named.
    unnamed = [rows[f"{s}/ce"]["unnamed_share"] for s in STARTS]
    out["leads"] = {
        "L1": {"across_starts": interval(l1_across),
               "two_orders": interval(l1_orders),
               "refuted": max(l1_across) > 0.5 or min(l1_orders) < 0.8},
        "L2": {"layers": interval(layers_01),
               "head_named": interval(head_named), "gap": interval(gap),
               "refuted": any(h >= lay for h, lay in zip(head_named,
                                                         layers_01))
               or sum(gap) / len(gap) < 0.3},
        "L3": {"unnamed_share": interval(unnamed),
               "refuted": min(unnamed) < 0.5}}
    out["scalars"] = {
        key: {o: interval([rows[f"{s}/{o}"][key] for s in STARTS])
              for o in ("ce",) + TEMPERATURES}
        for key in ("closed", "a_drift", "rank", "norm", "head_share")}
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")

    def fmt(i, digits=3):
        return (f"{i['mean']:.{digits}f} [{i['min']:.{digits}f}, "
                f"{i['max']:.{digits}f}] (n = {i['n']})")
    for lead, r in out["leads"].items():
        print(f"{lead}: {'REFUTED' if r['refuted'] else 'holds'}")
        for key, value in r.items():
            if key != "refuted":
                print(f"  {key:14s} {fmt(value)}")
    print("\nshare of its own held-out loss each arm closed; A's drift; "
          "median effective rank; |D|; the head's share of |D|^2")
    for o in ("ce",) + TEMPERATURES:
        print(f"  {'ce' if o == 'ce' else 'T = ' + o:8s} " + "  ".join(
            fmt(out["scalars"][k][o], 2 if k in ("rank", "norm") else 3)
            for k in ("closed", "a_drift", "rank", "norm", "head_share")))
    print("\nlayers' cosine at steps 10, 60, 120, and the head's (all, "
          "named, unnamed) at 120, against T = 1 within each start")
    for other, by_start in within.items():
        for s, r in by_start.items():
            h = r["head"]
            print(f"  T = 1 ~ {other:4s} start {s}: layers " +
                  " ".join(f"{r['layers'][k]:.3f}" for k in STEPS) +
                  f"; head {h['all']:.3f} {h['named']:.3f} "
                  f"{h['unnamed'] if h['unnamed'] is None else round(h['unnamed'], 3)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
