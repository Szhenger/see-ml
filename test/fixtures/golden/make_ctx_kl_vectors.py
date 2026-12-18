#!/usr/bin/env python3
"""Writes the context-distillation conformance vectors: rows of the ctx-kl
objective (docs/compiler.md, "Context distillation") with their loss and
gradient computed to 60 decimal digits, for every implementation to be held
to — the CPU kernels and the Metal kernels (test/runtime/executor), and the
Python oracle (test/tool/ctx_kl_vectors_test.py).

    python3 test/fixtures/golden/make_ctx_kl_vectors.py [out_file]

One row a case. Inputs are float32 values, written as hex floats, so every
reader starts from the same bits; expectations are float64, correctly
rounded from the 60-digit result:

    case NAME C k T r          the row's shape, temperature and rest mass
    ids   i_1 ... i_k          the teacher's kept classes
    probs p_1 ... p_k          their probabilities
    z     z_1 ... z_C          the student's logits
    loss  L                    sum_j p_j (ln p_j - ln q_j) + r (ln r - ln q_R),
                               q = softmax(z / T); no T^2 applied
    rest  q_R                  the student's mass off the kept classes
    g     g_1 ... g_C          q_c - p*_c: p*_c = p_j on a kept class, and
                               r q_c / q_R off them (0 when r = 0)

A kernel's loss is T^2 L for a batch of this one row, and its gradient
seed * T * g. Temperatures are powers of two, so z / T is exact in float32
and the reference does not depend on how a kernel forms it.

What the cases cover is in CASES below; what they leave out, on purpose:
rows as long as a language model's head (the dedicated Metal cases generate
those). Every case here has one answer.

Standard library only, and only operations that give the same bits on
every platform and every Python: the stream is random.Random.random()
(the one method Python keeps stable across versions), the arithmetic on it
is IEEE addition, multiplication and division in a stated order (not the
builtin sum(), which changed in 3.12), and every exponential and logarithm
is decimal's, which is correctly rounded. So the file is the same bytes
wherever it is written, and the committed copy is byte-compared against a
fresh run by test/tool/ctx_kl_vectors_test.py.
"""

import os
import random
import struct
import sys
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ctx_kl_vectors.txt")
# 60 digits, in a context of this module's own: importing it (the currency
# test does) must not change the precision other code computes at.
PRECISION = Context(prec=60, rounding=ROUND_HALF_EVEN)


def f32(x):
    """`x` rounded to float32 (as a Python float holding that value)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def total_of(values):
    """Floats added left to right. The builtin sum() is not this on every
    Python: from 3.12 it compensates, and may differ in the last bit."""
    total = 0.0
    for v in values:
        total += v
    return total


def normal(rng, sigma):
    """About N(0, sigma): twelve uniforms summed (Irwin-Hall). Only
    additions and one multiply, so the same double on every platform — a
    library log or cos may differ in its last bit from one to the next."""
    return sigma * (total_of(rng.random() for _ in range(12)) - 6.0)


def teacher(rng, k, rest, zeros=()):
    """k float32 probabilities and a float32 rest mass near `rest`; the
    slots in `zeros` are 0. Sums to 1 within float32 rounding."""
    w = [0.0 if j in zeros else float(Decimal(normal(rng, 1.0)).exp())
         for j in range(k)]
    total = total_of(w)
    probs = [f32((1.0 - rest) * x / total) for x in w]
    return probs, f32(rest)


def shuffled(rng, items):
    """Fisher-Yates over random() alone (shuffle and sample draw bits in
    ways Python does not promise to keep)."""
    items = list(items)
    for i in range(len(items) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        items[i], items[j] = items[j], items[i]
    return items


def ids_random(rng, c, k):
    return shuffled(rng, range(c))[:k]


def reference(c, k, t, rest, ids, probs, z):
    """(loss, q_rest, q, g) in Decimal from the float32 inputs."""
    d = [Decimal(x) / Decimal(t) for x in z]
    m = max(d)
    e = [(x - m).exp() for x in d]
    total = sum(e)
    q = [x / total for x in e]
    lse = m + total.ln()
    member = {i: j for j, i in enumerate(ids)}
    q_rest = sum(q[i] for i in range(c) if i not in member)
    loss = Decimal(0)
    for j, i in enumerate(ids):
        p = Decimal(probs[j])
        if p > 0:
            loss += p * (p.ln() - (d[i] - lse))
    r = Decimal(rest)
    if r > 0:
        loss += r * (r.ln() - q_rest.ln())
    g = []
    for i in range(c):
        if i in member:
            g.append(q[i] - Decimal(probs[member[i]]))
        else:
            g.append(q[i] - (r * q[i] / q_rest if r > 0 else Decimal(0)))
    return loss, q_rest, q, g


def matched(c, k, t, ids, z):
    """The teacher cut from the student: probabilities and rest mass that
    are the student's own, rounded to float32 (KL of about 0)."""
    d = [Decimal(x) / Decimal(t) for x in z]
    m = max(d)
    e = [(x - m).exp() for x in d]
    total = sum(e)
    q = [x / total for x in e]
    kept = set(ids)
    rest = sum(q[i] for i in range(c) if i not in kept)
    return [f32(float(q[i])) for i in ids], f32(float(rest))


def cases():
    rng = random.Random(20261215)
    out = []

    def add(name, c, k, t, rest, ids, probs, z):
        z = [f32(x) for x in z]
        assert len(ids) == k == len(probs) and len(z) == c
        assert len(set(ids)) == k and all(0 <= i < c for i in ids)
        out.append((name, c, k, t, rest, ids, probs, z))

    def logits(c, sigma=2.5):
        return [normal(rng, sigma) for _ in range(c)]

    # Ordinary rows: widths that are and are not a multiple of the GPU's 32
    # lanes, k from 1 to the widest a row holds, three temperatures.
    for c, k in ((33, 1), (33, 4), (64, 8), (64, 32), (97, 4), (97, 32)):
        for t in (0.5, 1.0, 2.0):
            probs, rest = teacher(rng, k, 0.3)
            add(f"ordinary_c{c}_k{k}_t{t:g}", c, k, t, rest,
                ids_random(rng, c, k), probs, logits(c))
    # The widest top-k an instruction carries.
    probs, rest = teacher(rng, 256, 0.3)
    add("ordinary_c300_k256_t1", 300, 256, 1.0, rest, ids_random(rng, 300, 256),
        probs, logits(300))
    # No rest mass, most of the mass in the rest, and a tiny rest mass
    # (1e-30, still well inside float32's normal range).
    for name, rest in (("rest_none", 0.0), ("rest_heavy", 0.95),
                       ("rest_tiny", 1e-30)):
        probs, r = teacher(rng, 8, rest)
        add(name, 64, 8, 1.0, r, ids_random(rng, 64, 8), probs, logits(64))
    # The teacher kept every class: no rest bucket, the dense KL.
    for c in (33, 64):
        ids = shuffled(rng, range(c))
        probs, r = teacher(rng, c, 0.0)
        add(f"kept_all_c{c}", c, c, 2.0, r, ids, probs, logits(c))
    # Kept slots of probability 0 (0 ln 0 = 0), alone and in a run.
    probs, r = teacher(rng, 8, 0.2, zeros=(1, 4, 5))
    add("zero_slots", 64, 8, 1.0, r, ids_random(rng, 64, 8), probs, logits(64))
    # Ids as a GPU lane sees them: all congruent mod 32, descending; the
    # top of the vocabulary, descending; ascending from 0.
    probs, r = teacher(rng, 6, 0.25)
    add("ids_one_lane", 197, 6, 1.0, r,
        [5 + 32 * j for j in range(5, -1, -1)], probs, logits(197))
    probs, r = teacher(rng, 8, 0.1)
    add("ids_top_descending", 97, 8, 1.0, r, list(range(96, 88, -1)), probs,
        logits(97))
    probs, r = teacher(rng, 8, 0.1)
    add("ids_from_zero", 97, 8, 1.0, r, list(range(8)), probs, logits(97))
    # The teacher cut from the student: the KL is 0 but for the teacher's
    # own rounding to float32.
    for c, k, t in ((64, 8, 1.0), (97, 32, 2.0), (33, 4, 0.5)):
        z = [f32(x) for x in logits(c)]
        ids = ids_random(rng, c, k)
        probs, r = matched(c, k, t, ids, z)
        add(f"matched_c{c}_k{k}_t{t:g}", c, k, t, r, ids, probs, z)
    # A confident student: the kept classes far above the rest, whose
    # probabilities stay well inside float32's normal range (the largest
    # gap leaves each near 1e-27), and a kept class the student has all but
    # ruled out (its loss is read from the logits).
    for gap in (10.0, 30.0, 60.0):
        ids = ids_random(rng, 64, 4)
        probs, r = teacher(rng, 4, 0.3)
        z = [normal(rng, 0.5) - (0.0 if i in ids else gap) for i in range(64)]
        add(f"rest_far_below_{gap:g}", 64, 4, 1.0, r, ids, probs, z)
    ids = ids_random(rng, 64, 4)
    probs, r = teacher(rng, 4, 0.3)
    z = logits(64)
    z[ids[2]] = -70.0
    add("kept_class_ruled_out", 64, 4, 1.0, r, ids, probs, z)
    # Ties at the maximum, and the whole row moved far from 0 (softmax does
    # not see the shift; float32 arithmetic on the logits must not either).
    probs, r = teacher(rng, 4, 0.3)
    z = logits(64)
    top = max(z)
    for i in (3, 17, 40, 63):
        z[i] = top
    add("ties_at_the_maximum", 64, 4, 1.0, r, ids_random(rng, 64, 4), probs, z)
    for shift in (-1000.0, 1000.0):
        probs, r = teacher(rng, 8, 0.3)
        add(f"shifted_{shift:g}", 64, 8, 1.0, r, ids_random(rng, 64, 8), probs,
            [x + shift for x in logits(64)])
    # A rest bucket no float32 sum holds: past 2^-80, where the kernels go to
    # the log domain, through float32's least normal and subnormal values,
    # and far past them; then ordinary logits, the kept classes 8 above the
    # rest, at temperatures that stretch that to 32, 128 and 512.
    for gap in (70.0, 95.0, 200.0, 600.0):
        ids = ids_random(rng, 64, 4)
        probs, r = teacher(rng, 4, 0.3)
        z = [normal(rng, 0.5) - (0.0 if i in ids else gap) for i in range(64)]
        add(f"rest_lost_{gap:g}", 64, 4, 1.0, r, ids, probs, z)
    for t in (0.25, 0.0625, 0.015625):
        ids = ids_random(rng, 97, 8)
        probs, r = teacher(rng, 8, 0.4)
        z = logits(97, 1.0)
        top = max(z)
        for i in ids:
            z[i] = top + 8.0 + normal(rng, 0.25)
        add(f"rest_cold_t{t:g}", 97, 8, t, r, ids, probs, z)
    return out


def hexes(values):
    return " ".join(float(v).hex() for v in values)


def render():
    lines = ["# SeeML ctx-kl conformance vectors, format 1. Generated by",
             "# test/fixtures/golden/make_ctx_kl_vectors.py; do not edit."]
    with localcontext(PRECISION):
        for name, c, k, t, rest, ids, probs, z in cases():
            loss, q_rest, _, g = reference(c, k, t, rest, ids, probs, z)
            lines += [
                f"case {name} {c} {k} {float(t).hex()} {float(rest).hex()}",
                "ids " + " ".join(str(i) for i in ids),
                "probs " + hexes(probs),
                "z " + hexes(z),
                "loss " + float(loss).hex(),
                "rest " + float(q_rest).hex(),
                "g " + hexes(g)]
    return "\n".join(lines) + "\n"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else OUT
    text = render()
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(text)
    print(f"wrote {path} ({text.count(chr(10) + 'case ')} cases)")


if __name__ == "__main__":
    main()
