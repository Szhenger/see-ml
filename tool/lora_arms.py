#!/usr/bin/env python3
"""The arms of a LoRA sweep side by side: what each run's update is, and how
two runs' updates relate, read from the checkpoints the runner kept
(model_update --keep-checkpoints; tool/lora_dynamics.py measures one run).

An arm is one run: its package, its --checkpoint FILE, its --lora-seed and
the --seed that ordered its records, and the corpus it trained on. Per arm,
at its last kept step:

  norm      |D| over every adapter, and over the layers alone (all but the
            LM head)
  head      the head's share of |D|^2
  unnamed   the share of |D|^2 in head columns of tokens the run's own
            training records never named: as a label, or, for a corpus
            with a teacher, among the teacher's top-k ids at those records.
            AdamW gives every column whose gradient clears its epsilon a
            step of full size, so these columns can hold much of the
            update and little of its effect (docs/benchmarks.md)
  a_drift   |A - A0| / |A0|, the median adapter's
  rank      the effective rank of D, the median adapter's
  closed    the share of its held-out loss the run removed, from the
            runner's report (1 - after / before)

Per pair of arms that adapt the same weights, at the steps both kept:

  layers    the cosine of the two updates over the layers, taken as one
            vector
  head      the cosine over the head's columns: all of them, those either
            run's records named, and the rest
  output    the overlap of the two updates' output subspaces, the median
            adapter's (tool/lora_dynamics.py: 1 where one holds the other)

Two runs from different --lora-seed starts are nearly orthogonal whatever
they learned, so a comparison of objectives is made within one start, and a
claim over starts is the spread of the within-start numbers, never a cosine
between them pooled (docs/ledger/lora-dynamics-2026-12-18).

Usage:
    lora_arms.py SPEC.json [--json OUT.json]

SPEC.json: {"arms": {NAME: {"package": DIR, "checkpoint": FILE,
"lora_seed": N, "order_seed": N, "corpus": SDS, "report": JSON}}, "pairs":
[[NAME, NAME], ...], "steps": [N, ...]} — relative paths are the spec's
directory's; "report" (the runner's --report, for "closed") defaults to
FILE.json beside the checkpoint and may be absent; the pair cosines are at
"steps" (the last kept step if absent). The records a run trained on are
read from what its checkpoint binds — the corpus by hash, the training
part of the runner's tail split, the shuffle for --seed — and a spec that
names another corpus or seed, or a run on a split the plan compiled, is
refused. Needs NumPy. Exit 0 done, 1 refused, 2 usage.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import frontier_exec  # noqa: E402
import frontier_run  # noqa: E402
import lora_dynamics  # noqa: E402

HEAD = "w_head"


class ArmsError(Exception):
    """A spec, run or corpus this tool refuses (exit 1)."""


class Arm:
    """One run of the sweep, and the head columns its records named."""

    def __init__(self, np, name, package, checkpoint, lora_seed, order_seed,
                 corpus, report=None):
        self.np, self.name = np, name
        try:
            self.run = lora_dynamics.Run(np, package, checkpoint, lora_seed)
        except lora_dynamics.DynamicsError as e:
            raise ArmsError(f"{name}: {e}") from e
        self.package, self.checkpoint = package, checkpoint
        self.order_seed = order_seed
        weights = [s["weight"] for s in self.run.sites.values()]
        self.head = weights.index(HEAD) if HEAD in weights else None
        self.last = self.run.steps[-1]
        self.loss = _held_out_loss(report or checkpoint + ".json",
                                   given=report is not None)
        self.corpus_path = corpus
        self.corpus = frontier_exec.Corpus(np, corpus)
        self.records = self.trained_records()
        self.named = named_tokens(np, self.corpus, self.records,
                                  self.vocab()) if self.head is not None \
            else None

    def vocab(self):
        return list(self.run.sites.values())[self.head]["m"]

    def trained_records(self):
        """The indices, into the corpus, of the records the run trained on
        through its last kept step, from what its checkpoint binds: the
        corpus (by hash), the training part of the runner's tail split (its
        size), and the feeder's order (the shuffle's origin, which the
        spec's --seed must reproduce)."""
        np = self.np
        (_, origin, train, held, corpus_hash, split_hash,
         _) = lora_dynamics.binding(self.run.files[self.last])
        if corpus_hash != self.corpus_hash():
            raise ArmsError(f"{self.name}: the run trained on another corpus "
                            "than the spec names")
        if split_hash or train + held != self.corpus.num_samples:
            raise ArmsError(f"{self.name}: the run held out its records by a "
                            "split the plan compiled; this tool knows the "
                            "runner's tail split alone")
        if origin != shuffle_origin(self.order_seed):
            raise ArmsError(f"{self.name}: the run's records were ordered by "
                            f"another --seed than {self.order_seed}")
        plan = frontier_exec.Plan.load(os.path.join(self.package,
                                                    "update_plan.seeu"))
        per_step = plan.batch // plan.seq_len * plan.grad_accum
        order = frontier_run.seeml_order(train, self.order_seed)
        return np.array([next(order) for _ in range(self.last * per_step)])

    def corpus_hash(self):
        """ContentHash64 of the corpus file, as the runner binds it."""
        from seeml import content_hash
        with open(self.corpus_path, "rb") as f:
            return content_hash.content_hash64_np(self.np, f.read())


def shuffle_origin(seed):
    """The feeder's shuffle state after Dataset::EnableShuffle(seed): one
    splitmix64 step, odd (frontier_exec.Corpus.enable_shuffle)."""
    return frontier_exec._splitmix64(seed & (2 ** 64 - 1))[1] | 1


def _held_out_loss(path, given):
    """The runner's held-out loss before and after, from its --report; None
    where there is no report and none was named."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("validation_loss")
    except FileNotFoundError:
        if given:
            raise ArmsError(f"no run report at {path}")
        return None
    except (OSError, ValueError) as e:
        raise ArmsError(f"cannot read the run's report {path}: {e}") from e


def named_tokens(np, corpus, records, vocab):
    """[vocab] bool: the tokens the given records name as a label (every id
    after a record's first), and, for a corpus with a teacher, among the
    teacher's top-k at those records."""
    named = np.zeros(vocab, bool)
    tokens = corpus.tokens[records]
    named[np.unique(tokens[:, 1:])] = True
    if corpus.soft_k:
        named[np.unique(corpus.soft_ids[records])] = True
    return named


def head_columns(np, arm, step):
    """The head's update D = scale * A B, per vocabulary column c: the r x r
    Gram A^T A makes |D[:, c]|^2 = scale^2 b_c^T (A^T A) b_c without forming
    D. Returns (A, B, scale)."""
    a, b = arm.run.adapters(step)[arm.head]
    return a, b, list(arm.run.sites.values())[arm.head]["scale"]


def column_inner(np, one, other):
    """<D[:, c], E[:, c]> for every column c of two heads (A, B, scale)."""
    (a, b, s), (a1, b1, s1) = one, other
    return s * s1 * np.einsum("ic,ij,jc->c", b, a.T @ a1, b1)


def arm_row(np, arm):
    """The per-arm numbers at the arm's last kept step."""
    m = lora_dynamics.measure(np, arm.run)
    norm = np.array(m["norm"][-1])
    total = float(norm @ norm)
    row = {"step": arm.last, "norm": float(np.sqrt(total)),
           "a_drift": float(np.median(m["a_drift"][-1])),
           "rank": float(np.median(m["rank"][-1]))}
    layers = np.delete(norm, arm.head) if arm.head is not None else norm
    row["layers_norm"] = float(np.linalg.norm(layers))
    if arm.head is not None and total:
        h = head_columns(np, arm, arm.last)
        energy = column_inner(np, h, h)
        row["head_share"] = float(norm[arm.head] ** 2 / total)
        row["unnamed_share"] = float(energy[~arm.named].sum() / total)
        row["named_tokens"] = int(arm.named.sum())
    val = arm.loss
    if val and len(val) == 2 and val[0]:
        row["closed"] = 1.0 - val[1] / val[0]
    return row


def pair_row(np, one, other, steps):
    """The two runs' updates against each other at `steps`."""
    if [s["weight"] for s in one.run.sites.values()] != \
            [s["weight"] for s in other.run.sites.values()]:
        raise ArmsError(f"{one.name} and {other.name} do not adapt the same "
                        "weights")
    try:
        m = lora_dynamics.measure(np, one.run, other.run)
    except lora_dynamics.DynamicsError as e:
        raise ArmsError(f"{one.name} ~ {other.name}: {e}") from e
    row = {"layers": {}, "output": {}}
    keep = [i for i in range(len(m["sites"])) if i != one.head]
    for step in steps:
        if step not in m["steps"]:
            raise ArmsError(f"{one.name} kept no step {step}")
        at = m["steps"].index(step)
        cos, a, b = (np.array([x if x is not None else np.nan for x in
                               m[key][at]], float)
                     for key in ("cosine", "norm", "other_norm"))
        if np.isnan(b).any():
            raise ArmsError(f"{other.name} kept no step {step}")
        dot = np.nansum((cos * a * b)[keep])
        row["layers"][step] = float(dot / (np.linalg.norm(a[keep]) *
                                           np.linalg.norm(b[keep])))
        row["output"][step] = lora_dynamics.median(
            np, [m["output"][at][i] for i in keep])
    if one.head is not None:
        step = steps[-1]
        x, y = (head_columns(np, arm, step) for arm in (one, other))
        both, mine, theirs = column_inner(np, x, y), column_inner(np, x, x), \
            column_inner(np, y, y)
        named = one.named | other.named

        def cosine(cols):
            """None over no column, or columns neither run moved."""
            size = float(np.sqrt(mine[cols].sum() * theirs[cols].sum()))
            return float(both[cols].sum()) / size if size else None
        row["head"] = {"step": step, "all": cosine(slice(None)),
                       "named": cosine(named), "unnamed": cosine(~named)}
    return row


def load_spec(np, path):
    """(arms by name, pairs, steps) of a SPEC.json, paths relative to it."""
    try:
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
    except (OSError, ValueError) as e:
        raise ArmsError(f"cannot read {path}: {e}") from e
    here = os.path.dirname(os.path.abspath(path))

    def at(p):
        return os.path.join(here, os.path.expanduser(p))
    arms = {}
    for name, a in spec.get("arms", {}).items():
        missing = {"package", "checkpoint", "lora_seed", "order_seed",
                   "corpus"} - set(a)
        if missing:
            raise ArmsError(f"arm {name} names no {', '.join(sorted(missing))}")
        arms[name] = Arm(np, name, at(a["package"]), at(a["checkpoint"]),
                         int(a["lora_seed"]), int(a["order_seed"]),
                         at(a["corpus"]),
                         at(a["report"]) if "report" in a else None)
    pairs = [tuple(p) for p in spec.get("pairs", [])]
    for p in pairs:
        if len(p) != 2 or not set(p) <= set(arms):
            raise ArmsError(f"the pair {list(p)} does not name two arms")
    return arms, pairs, [int(s) for s in spec.get("steps", [])]


def build_parser():
    p = argparse.ArgumentParser(prog="lora_arms.py",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("spec", metavar="SPEC.json",
                   help="the arms, the pairs and the steps (the module's "
                        "docstring gives the form)")
    p.add_argument("--json", metavar="OUT.json",
                   help="also write every number, per arm and pair")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        import numpy as np
    except ImportError:
        print("lora_arms: needs NumPy", file=sys.stderr)
        return 1
    try:
        arms, pairs, steps = load_spec(np, args.spec)
        out = {"arms": {n: arm_row(np, a) for n, a in arms.items()},
               "pairs": []}
        for one, other in pairs:
            at = steps or [arms[one].last]
            row = pair_row(np, arms[one], arms[other], at)
            out["pairs"].append(dict(row, arms=[one, other]))
    except (ArmsError, frontier_exec.PlanError, OSError) as e:
        print(f"lora_arms: {e}", file=sys.stderr)
        return 1
    print(f"{'arm':16s} {'|D|':>7s} {'layers':>7s} {'head':>6s} "
          f"{'unnamed':>8s} {'A drift':>8s} {'rank':>5s} {'closed':>7s}")
    for name, r in out["arms"].items():
        print(f"{name:16s} {r['norm']:7.3f} {r['layers_norm']:7.3f} "
              f"{100 * r.get('head_share', 0):5.1f}% "
              f"{100 * r.get('unnamed_share', 0):7.1f}% "
              f"{100 * r['a_drift']:7.1f}% {r['rank']:5.2f} "
              f"{100 * r.get('closed', float('nan')):6.1f}%")
    for r in out["pairs"]:
        head = r.get("head")
        layers = " ".join(f"{s}: {c:.3f}" for s, c in r["layers"].items())
        print(f"{r['arms'][0]} ~ {r['arms'][1]}: layers {layers}" +
              ("; head " + ", ".join(
                  f"{'-' if head[k] is None else format(head[k], '.3f')} {k}"
                  for k in ("all", "named", "unnamed")) if head else ""))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
