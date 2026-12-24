#!/usr/bin/env python3
"""How a LoRA run moves: the trajectory of its adapters, read from the
checkpoints the runner kept (model_update --keep-checkpoints).

A run's model is W0 + D at every adapted weight, D = scale * A B with
A [k, r] and B [r, m]. A and B by themselves say little: A M and M^-1 B are
the same model for every invertible r x r matrix M. So what is measured here
is D, and it is measured exactly without ever forming the k x m product —
the thin QR of each factor leaves an r x r core with D's singular values.

Per kept step, for each adapter and over all of them:

  norm      |D|, the Frobenius norm: how far the run is from the base model
  rank      D's effective rank, exp(entropy of its energy): 1 when one
            direction holds everything, r when r hold it equally
  moved     |D - D'|, D' the kept step before (the base model for the first)
  straight  |D| over the sum of `moved` so far: 1 for a run that went one
            way, toward 0 for one that wandered or turned back. The path is
            measured through the kept steps, so it is at most the true one
  A drift   |A - A0| / |A0|, the one number about a factor: near 0, A is
            still the random projection it started as and B alone has learned

and against another run of the same weights (--against), at the steps both
kept:

  cosine    <D, E> / (|D| |E|): the same update, or an unrelated one at 0
  input     the overlap of the two updates' input subspaces (A's columns),
  output    and of their output subspaces (B's rows): the mean squared
            cosine of the principal angles, 1 where one holds the other.
            Two random ones overlap by r / k and r / m, r the larger rank,
            printed as the chance level. Two runs from one --lora-seed
            share A0, so a high input overlap says first that neither run
            moved A far.

--targets SUBSTR,... keeps the weights whose name contains one, as the
compiler's flag does. An adapted LM head is a reason to use it: AdamW gives
every vocabulary column whose gradient clears its epsilon a step of full
size, so the columns of tokens the corpus never named can hold most of |D|
and little of its effect (docs/benchmarks.md). `.w` names the layers' weights
and leaves the head out; a run that adapted the head can then be compared
with one that did not.

Usage:
    lora_dynamics.py PACKAGE CHECKPOINT [--lora-seed 42]
                     [--targets SUBSTR,...]
                     [--against PACKAGE CHECKPOINT] [--json OUT.json]

PACKAGE is the emitted package (update_plan.seeu and report.json, the
compiler's --report) and CHECKPOINT the run's --checkpoint FILE; the kept
files are FILE.step-<N>. --json writes every number per adapter and step,
singular values included. Needs NumPy. Exit 0 done, 1 refused, 2 usage.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frontier_run  # noqa: E402
from seeml import formats  # noqa: E402
from seeml.content_hash import content_hash64_np  # noqa: E402


class DynamicsError(Exception):
    """An input this tool refuses (exit 1)."""


def sites(package):
    """The plan's adapters in its own order: the report's entries."""
    path = os.path.join(package, "report.json")
    try:
        with open(path, encoding="utf-8") as f:
            adapters = json.load(f)["adapters"]
    except (OSError, ValueError, KeyError) as e:
        raise DynamicsError(f"{path}: not a compile report ({e})") from e
    if not adapters:
        raise DynamicsError(f"{path}: the plan adapts no weight")
    return adapters


def kept_steps(checkpoint):
    """{step: file} of the checkpoints kept beside `checkpoint`."""
    found = {}
    for path in glob.glob(glob.escape(checkpoint) + ".step-*"):
        step = re.fullmatch(r"\.step-([0-9]+)", path[len(checkpoint):])
        if step:
            found[int(step.group(1))] = path
    if not found:
        raise DynamicsError(
            f"no checkpoints kept at {checkpoint}.step-<N>: run the update "
            "with --checkpoint FILE --checkpoint-every N --keep-checkpoints")
    return dict(sorted(found.items()))


def binding(path):
    """What ties a checkpoint to its run: the shuffle's origin, the split,
    the corpus and the backend, from its header (docs/formats.md)."""
    layouts = (formats.CKPT_HEADER, formats.CKPT_HEADER_V4_TAIL,
               formats.CKPT_HEADER_V5_TAIL, formats.CKPT_HEADER_V6_TAIL)
    with open(path, "rb") as f:
        head = f.read(formats.SEKP_HEADER_BYTES)
    if len(head) < formats.SEKP_HEADER_BYTES:
        raise DynamicsError(f"{path}: not a checkpoint (no header)")
    fields, at = {}, 0
    for layout in layouts:  # the last one's array is past every field read
        fields.update(zip(layout.names, layout.unpack_from(head, at)))
        at += layout.size
    return tuple(fields[key] for key in (
        "plan_hash", "shuffle_origin", "train_samples", "val_samples",
        "corpus_hash", "split_hash", "backend"))


def verify_payload(np, path):
    """Hold a checkpoint's segment to the hash its header carries, as the
    runner does before it resumes one: a damaged file is refused, not
    measured."""
    with open(path, "rb") as f:
        head = f.read(formats.SEKP_HEADER_BYTES)
        if len(head) < formats.SEKP_HEADER_BYTES:
            raise DynamicsError(f"{path}: not a checkpoint (no header)")
        fields = dict(zip(formats.CKPT_HEADER.names,
                          formats.CKPT_HEADER.unpack_from(head)))
        size = os.fstat(f.fileno()).st_size - formats.SEKP_HEADER_BYTES
        if size < fields["persistent_size"]:
            raise DynamicsError(f"{path}: truncated checkpoint")
        payload = f.read(fields["persistent_size"])
    if content_hash64_np(np, payload) != fields["payload_hash"]:
        raise DynamicsError(f"{path}: its payload is corrupt")


class Run:
    """One run's trajectory: its kept steps, and the adapters at any —
    those on the weights `targets` names, all where it names none."""

    def __init__(self, np, package, checkpoint, lora_seed, targets=()):
        self.np, self.package, self.checkpoint = np, package, checkpoint
        self.lora_seed = lora_seed
        # An adapter is known to the plan by its place in the whole list.
        self.sites = {i: s for i, s in enumerate(sites(package))
                      if not targets or any(t in s["weight"] for t in targets)}
        if not self.sites:
            raise DynamicsError(f"{package}: no adapted weight's name "
                                f"contains any of {', '.join(targets)}")
        # The rule the compiler drew the start values by, as the package's
        # report names it (`sum` when it names none). Step 0 used to be
        # drawn under `sum` whatever the package said, so an independent-
        # stream run's start, and every number measured from it, was
        # another run's (review of the RI record, 2026-12-22).
        self.streams = frontier_run.package_streams(package)
        if self.streams is None:
            raise DynamicsError(f"{package}: its report names a stream rule "
                                "this tool does not know")
        self.files = kept_steps(checkpoint)
        self.steps = list(self.files)
        # The runner refuses to keep a fresh run's checkpoints among an
        # earlier one's; files put together by hand are caught here.
        first = binding(self.files[self.steps[0]])
        for step, path in self.files.items():
            if binding(path) != first:
                raise DynamicsError(
                    f"the checkpoints kept at {checkpoint} are of two runs: "
                    f"step {step} is bound to another plan, corpus, split, "
                    f"seed or backend than step {self.steps[0]}")

    def adapters(self, step):
        """[(A, B)] in float64 at a kept step, or at step 0: the compiler's
        draw for every A, and B zero."""
        np = self.np
        if step == 0:
            return [(frontier_run.seeml_lora_a(
                        np, self.lora_seed, i, s["k"], s["rank"],
                        self.streams).astype(np.float64),
                     np.zeros((s["rank"], s["m"])))
                    for i, s in self.sites.items()]
        at, pairs = frontier_run.read_seeml_adapters(
            np, self.package, self.files[step], self.lora_seed, self.streams)
        if at != step:
            raise DynamicsError(f"{self.files[step]} holds step {at}")
        verify_payload(np, self.files[step])
        return [tuple(x.astype(np.float64) for x in pairs[i])
                for i in self.sites]


def singular_values(np, a, b, scale=1.0):
    """The singular values of scale * a @ b, largest first, through the thin
    QR of each factor: a = Qa Ra and b' = Qb Rb leave scale * Ra Rb'."""
    ra = np.linalg.qr(a, mode="r")
    rb = np.linalg.qr(b.T, mode="r")
    return np.linalg.svd(scale * ra @ rb.T, compute_uv=False)


def effective_rank(np, sigma):
    """exp of the entropy of sigma^2 / sum sigma^2; 0 for a zero matrix."""
    energy = sigma ** 2
    total = energy.sum()
    if total == 0.0:
        return 0.0
    share = energy[energy > 0.0] / total
    return float(np.exp(-(share * np.log(share)).sum()))


def distance(np, now, before, scale):
    """|scale * (A B - A' B')| from the factors' own differences, (A - A') B
    + A' (B - B'), so a small step is not the difference of two large
    products."""
    (a, b), (a0, b0) = now, before
    left = np.concatenate([a - a0, a0], axis=1)
    right = np.concatenate([b, b - b0], axis=0)
    return float(np.linalg.norm(singular_values(np, left, right, scale)))


def inner(np, one, other, scale, other_scale):
    """<D, E> of D = scale * A B and E = other_scale * A' B', through the
    r x r' products."""
    (a, b), (a1, b1) = one, other
    return float(scale * other_scale * ((a.T @ a1) * (b @ b1.T)).sum())


def basis(np, x):
    """An orthonormal basis of x's column space: the left singular vectors
    of the singular values f32 factors can tell from zero. (A QR would hand
    back as many columns as x has, the surplus in arbitrary directions.)"""
    u, sigma, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, sigma > 1e-6 * sigma[0]]


def overlap(np, one, other):
    """The mean squared cosine of the principal angles between the column
    spaces of two matrices, over the smaller one's directions; None where
    either has none yet."""
    q, q1 = basis(np, one), basis(np, other)
    if not q.shape[1] or not q1.shape[1]:
        return None
    return float(((q.T @ q1) ** 2).sum() / min(q.shape[1], q1.shape[1]))


def measure(np, run, other=None):
    """Every number, per kept step and adapter (the JSON report's shape)."""
    here = list(run.sites.values())
    if other:
        there = list(other.sites.values())
        if [(s["weight"], s["k"], s["m"]) for s in here] != \
                [(s["weight"], s["k"], s["m"]) for s in there]:
            raise DynamicsError("the two runs do not adapt the same weights "
                                "(--targets can name the ones they share)")
        if not set(run.steps) & set(other.steps):
            raise DynamicsError("the two runs kept no step in common")
    scale = [s["scale"] for s in here]
    start = run.adapters(0)
    out = {"steps": run.steps, "sites": here, "sigma": [], "norm": [],
           "rank": [], "moved": [], "straight": [], "a_drift": []}
    if other:
        out.update(cosine=[], input=[], output=[], other_norm=[], chance={
            side: [min(1.0, max(s["rank"], t["rank"]) / s[key])
                   for s, t in zip(here, there)]
            for side, key in (("input", "k"), ("output", "m"))})
        other_scale = [s["scale"] for s in there]
    before, path = start, [0.0] * len(scale)
    for step in run.steps:
        now = run.adapters(step)
        sigma = [singular_values(np, a, b, s)
                 for (a, b), s in zip(now, scale)]
        norm = [float(np.linalg.norm(x)) for x in sigma]
        moved = [distance(np, x, y, s) for x, y, s in zip(now, before, scale)]
        path = [p + m for p, m in zip(path, moved)]
        out["sigma"].append([x.tolist() for x in sigma])
        out["norm"].append(norm)
        out["rank"].append([effective_rank(np, x) for x in sigma])
        out["moved"].append(moved)
        out["straight"].append([n / p if p else None
                                for n, p in zip(norm, path)])
        out["a_drift"].append([
            float(np.linalg.norm(a - a0) / np.linalg.norm(a0))
            for (a, _), (a0, _) in zip(now, start)])
        before = now
        if not other:
            continue
        if step not in other.files:  # the path is this run's own, at any step
            for key in ("other_norm", "cosine", "input", "output"):
                out[key].append([None] * len(scale))
        else:
            theirs = other.adapters(step)
            size = [float(np.linalg.norm(singular_values(np, a, b, s)))
                    for (a, b), s in zip(theirs, other_scale)]
            dots = [inner(np, x, y, s, t) for x, y, s, t in
                    zip(now, theirs, scale, other_scale)]
            out["other_norm"].append(size)
            out["cosine"].append([d / (n * m) if n and m else None
                                  for d, n, m in zip(dots, norm, size)])
            out["input"].append([overlap(np, x[0], y[0])
                                 for x, y in zip(now, theirs)])
            out["output"].append([overlap(np, x[1].T, y[1].T)
                                  for x, y in zip(now, theirs)])
    return out


def over_all(np, rows):
    """The root of the sum of squares over the adapters, a step a row: the
    norm of every adapter's update taken as one vector."""
    return [float(np.linalg.norm(row)) for row in rows]


def whole_cosine(np, m):
    """The cosine of the two runs' updates taken as one vector each; None at
    a step the other run did not keep."""
    out = []
    for cos, norm, size in zip(m["cosine"], m["norm"], m["other_norm"]):
        if None in size:
            out.append(None)
            continue
        dot = sum((c or 0.0) * n * s for c, n, s in zip(cos, norm, size))
        out.append(dot / (np.linalg.norm(norm) * np.linalg.norm(size)))
    return out


def median(np, values):
    held = [v for v in values if v is not None]
    return float(np.median(held)) if held else None


def cell(value, width, digits):
    """A number in its column, or a dash where there is none."""
    return "-".rjust(width) if value is None else f"{value:{width}.{digits}f}"


def table(np, m):
    """The report's two tables: the run by step, then its last step by the
    kind of weight (its name without the layer)."""
    against = "cosine" in m
    norm, moved = over_all(np, m["norm"]), over_all(np, m["moved"])
    path = np.cumsum(moved)
    lines = [f"{len(m['sites'])} adapters; norm, moved, straight"
             f"{' and cosine' if against else ''} over all of them as one "
             "vector, the rest the median adapter's",
             "   step       norm      moved  straight   rank  A drift" +
             ("  cosine  input  output" if against else "")]
    cosine = whole_cosine(np, m) if against else None
    for i, step in enumerate(m["steps"]):
        straight = norm[i] / path[i] if path[i] else None
        line = (f"{step:7d} {norm[i]:10.4g} {moved[i]:10.4g} "
                f"{cell(straight, 9, 3)} "
                f"{cell(median(np, m['rank'][i]), 6, 2)} "
                f"{cell(median(np, m['a_drift'][i]), 8, 4)}")
        if against:
            line += (f" {cell(cosine[i], 7, 3)} "
                     f"{cell(median(np, m['input'][i]), 6, 3)} "
                     f"{cell(median(np, m['output'][i]), 7, 3)}")
        lines.append(line)
    if against:
        lines.append("chance: " + ", ".join(
            f"{side} {median(np, m['chance'][side]):.3f}"
            for side in ("input", "output")))
    kinds = {}
    for i, s in enumerate(m["sites"]):
        kinds.setdefault(re.sub(r"^l[0-9]+\.", "", s["weight"]), []).append(i)
    # The last step, or the last both runs kept.
    last = max(i for i in range(len(m["steps"]))
               if not against or cosine[i] is not None)
    energy = np.square(m["norm"][last])
    lines += ["", f"at step {m['steps'][last]}, by weight",
              "weight     adapters  share of |D|^2   rank  A drift" +
              ("  cosine" if against else "")]
    for kind, at in kinds.items():
        def middle(key, width, digits):
            return cell(median(np, [m[key][last][i] for i in at]), width,
                        digits)
        line = (f"{kind:10s} {len(at):8d} "
                f"{100.0 * energy[at].sum() / energy.sum():13.1f} % "
                f"{middle('rank', 6, 2)} {middle('a_drift', 8, 4)}")
        lines.append(line + (" " + middle("cosine", 7, 3) if against else ""))
    return "\n".join(lines)


def build_parser():
    p = argparse.ArgumentParser(
        prog="lora_dynamics.py",
        description="The trajectory of a run's LoRA adapters, from the "
                    "checkpoints it kept.")
    p.add_argument("package", metavar="PACKAGE")
    p.add_argument("checkpoint", metavar="CHECKPOINT")
    p.add_argument("--lora-seed", type=int, default=42,
                   help="the compile's --lora-seed (default 42)")
    p.add_argument("--targets", type=lambda text: [t for t in text.split(",")
                                                  if t], default=[],
                   metavar="SUBSTR,...",
                   help="only the weights whose name contains one of these")
    p.add_argument("--against", nargs=2, metavar=("PACKAGE", "CHECKPOINT"),
                   help="another run that adapts the same weights")
    p.add_argument("--against-seed", type=int, metavar="S",
                   help="that run's --lora-seed (default: this one's)")
    p.add_argument("--json", metavar="OUT",
                   help="also write every number per adapter and kept step, "
                        "singular values included")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.against_seed is not None and not args.against:
        parser.error("--against-seed needs --against")
    import numpy as np
    try:
        run = Run(np, args.package, args.checkpoint, args.lora_seed,
                  args.targets)
        other = None
        if args.against:
            seed = (args.lora_seed if args.against_seed is None
                    else args.against_seed)
            other = Run(np, *args.against, seed, args.targets)
        m = measure(np, run, other)
    except (DynamicsError, OSError) as e:
        print(f"lora_dynamics: {e}", file=sys.stderr)
        return 1
    print(table(np, m))
    if args.json:
        m.update(schema=1, tool="tool/lora_dynamics.py", package=args.package,
                 checkpoint=args.checkpoint, lora_seed=args.lora_seed,
                 targets=args.targets, against=args.against)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
