#!/usr/bin/env python3
"""The context-distillation loss of tool/frontier_exec.py, held to its own
mathematics (docs/compiler.md, "Context distillation") before anything is
checked against it.

The bucket KL compares the student's q = softmax(z / T) with a teacher
stored sparsely — top-k ids, their probabilities, the rest mass — on k + 1
buckets. Its properties are facts of the mathematics, so they are asserted
on the float64 reference alone: non-negative, zero exactly when the
buckets match, below T^2 times the dense KL (data processing) with
equality when the rest bucket is empty or the student's rest is the
teacher's up to scale, the dense KL of opcodes 15/16 at k = C, the gradient
the central difference of the loss, summing to zero, and the temperature
entering as the Hinton scale says.

Run: python3 -m unittest discover -s test/tool -p '*_test.py'
"""

import math
import os
import sys
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import frontier_exec as fx  # noqa: E402

try:
    import numpy as np
except ImportError:  # the stdlib tier
    np = None


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def canonical(p, k):
    """Each row's k most probable ids, probability descending, ties by
    ascending id — the writers' order."""
    ids = np.arange(p.shape[1])
    return np.stack([np.lexsort((ids, -row))[:k] for row in p])


def sparse(p, k):
    """(ids, probs, rest) of a dense teacher: the rest summed directly over
    the classes not kept."""
    ids = canonical(p, k)
    rows = np.arange(p.shape[0])[:, None]
    kept = np.zeros(p.shape, bool)
    kept[rows, ids] = True
    return ids, p[rows, ids], np.where(kept, 0.0, p).sum(axis=1)


def dense_kl(p, q):
    """mean over rows of KL(P || Q), 0 log 0 = 0."""
    terms = np.where(p > 0, p * (np.log(np.where(p > 0, p, 1.0)) -
                                 np.log(q)), 0.0)
    return terms.sum(axis=1).mean()


@unittest.skipIf(np is None, "NumPy not installed")
class CtxKlReference(unittest.TestCase):
    def setUp(self):
        self.x = fx.NumpyBackend("float64")

    def loss(self, z, ids, probs, rest, t, scale=None):
        scale = t * t if scale is None else scale
        loss, q, brackets = fx.ctx_kl_forward(self.x, z, ids, probs, rest, t,
                                              scale)
        return float(loss[0]), q, brackets

    def grad(self, z, ids, probs, rest, t, scale=None, seed=1.0):
        scale = t * t if scale is None else scale
        _, q, _ = self.loss(z, ids, probs, rest, t, scale)
        return fx.ctx_kl_backward(self.x, q, ids, probs, rest, t, scale,
                                  np.array([seed]))

    def cases(self):
        """(z, P) pairs: a sharp teacher, a flat one (rest-heavy), a wide
        vocabulary — at several k, k = C among them."""
        rng = np.random.default_rng(29)
        for n, c, spread in ((4, 9, 3.0), (3, 12, 0.3), (2, 40, 2.0)):
            p = softmax(rng.standard_normal((n, c)) * spread)
            z = rng.standard_normal((n, c)) * 2.0
            for k in (1, 3, c):
                for t in (0.5, 1.0, 2.5):
                    yield z, p, k, t

    def test_non_negative_and_below_the_dense_kl(self):
        for z, p, k, t in self.cases():
            ids, probs, rest = sparse(p, k)
            with np.errstate(divide="raise", invalid="raise"):  # nothing undefined is evaluated
                loss, q, brackets = self.loss(z, ids, probs, rest, t)
            self.assertGreaterEqual(brackets.min(), -1e-12)
            bound = t * t * dense_kl(p, q)
            self.assertLessEqual(loss, bound * (1 + 1e-12) + 1e-15)
            if k == p.shape[1]:  # the rest is empty: the dense KL itself
                self.assertAlmostEqual(loss, bound, delta=1e-12 * bound)

    def test_zero_exactly_when_the_buckets_match(self):
        rng = np.random.default_rng(31)
        n, c, k, t = 3, 10, 3, 1.5
        p = softmax(rng.standard_normal((n, c)) * 2.0)
        ids, probs, rest = sparse(p, k)
        # The student is the teacher: zero.
        loss, _, brackets = self.loss(t * np.log(p), ids, probs, rest, t)
        self.assertLess(np.abs(brackets).max(), 1e-12)
        # The buckets match but the rest is shared out differently: still
        # zero, while the dense KL is not — the loss sees buckets only.
        rows = np.arange(n)[:, None]
        other = rng.random((n, c))
        other[rows, ids] = 0.0
        other *= (rest / other.sum(axis=1))[:, None]
        other[rows, ids] = probs
        loss, q, _ = self.loss(t * np.log(other), ids, probs, rest, t)
        self.assertLess(abs(loss), 1e-12)
        self.assertGreater(dense_kl(p, q), 1e-3)
        # The student's rest proportional to the teacher's, its bucket
        # masses not: equality with T^2 times the dense KL.
        q = np.where(np.isin(np.arange(c), ids[0]), 0.0, p[0])[None] * 0.5
        q[0, ids[0]] = probs[0] * (1 - 0.5 * rest[0]) / probs[0].sum()
        loss, q2, _ = self.loss(t * np.log(q), ids[:1], probs[:1], rest[:1], t)
        self.assertAlmostEqual(loss, t * t * dense_kl(p[:1], q2),
                               delta=1e-12)
        self.assertGreater(loss, 1e-3)

    def test_k_equal_c_is_the_dense_kl_of_opcodes_15_and_16(self):
        # The existing oracle's dense KL (teacher logits in the arena) and
        # the sparse one with every class kept and r = 0, on the same rows.
        from frontier_exec_test import assemble
        rng = np.random.default_rng(37)
        rows, classes, t = 3, 6, 1.7
        n = rows * classes
        student = rng.standard_normal(n)
        teacher = rng.standard_normal(n) * 2.0
        word = fx.f32_bits(t * t) << 32 | fx.f32_bits(t)
        nc = rows << 32 | classes
        x, y, loss, ps, pt, seed, d = 0, n, 2 * n, 2 * n + 4, 3 * n + 4, \
            4 * n + 4, 4 * n + 8
        plan = fx.Plan(assemble(4 * (5 * n + 8), train=[
            (15, 0, (4 * x, 4 * y, 4 * loss, 4 * ps), (4 * pt, nc, word)),
            (16, 0, (4 * ps, 4 * pt, 4 * seed, 4 * d), (nc, word, 0))]))
        ex = fx.Executor(plan, fx.NumpyBackend("float64"))
        for off, values in ((x, student), (y, teacher), (seed, [1.0])):
            ex.mem.stage(4 * off, np.asarray(values, "<f4").tobytes())
        ex.execute("train")
        out = np.frombuffer(ex.mem.export(), "<f4").astype(np.float64)
        z = student.astype(np.float32).astype(np.float64).reshape(rows,
                                                                  classes)
        p = softmax(teacher.astype(np.float32).astype(np.float64).reshape(
            rows, classes) / t)
        ids, probs, rest = sparse(p, classes)
        self.assertEqual(float(rest.max()), 0.0)
        ref, _, _ = self.loss(z, ids, probs, rest, t)
        self.assertAlmostEqual(out[loss], ref, delta=2e-7 * abs(ref))
        grad = self.grad(z, ids, probs, rest, t).reshape(-1)
        np.testing.assert_allclose(out[d:d + n], grad,
                                   atol=1e-6 * np.abs(grad).max())

    def test_the_gradient_is_the_central_difference(self):
        rng = np.random.default_rng(41)
        n, c, k, t = 3, 7, 3, 1.7
        p = softmax(rng.standard_normal((n, c)) * 2.0)
        p[1] = softmax(rng.standard_normal(c) * 0.1)  # a rest-heavy row
        # A row the teacher puts on two classes: r = 0, one kept slot 0.
        p[2] = 0.0
        p[2, [4, 1]] = [0.7, 0.3]
        ids, probs, rest = sparse(p, k)
        self.assertEqual((rest[2], probs[2, 2]), (0.0, 0.0))
        z = rng.standard_normal((n, c))
        for seed in (1.0, 0.25):
            grad = self.grad(z, ids, probs, rest, t, seed=seed)
            eps, numeric = 1e-6, np.zeros_like(z)
            for i in np.ndindex(z.shape):
                hi, lo = z.copy(), z.copy()
                hi[i] += eps
                lo[i] -= eps
                numeric[i] = seed * (self.loss(hi, ids, probs, rest, t)[0] -
                                     self.loss(lo, ids, probs, rest, t)[0]) \
                    / (2 * eps)
            np.testing.assert_allclose(grad, numeric,
                                       atol=1e-7 * np.abs(numeric).max())
            # Every row's gradient sums to zero (sum p + r = 1).
            self.assertLess(np.abs(grad.sum(axis=1)).max(), 1e-15)

    def test_the_temperature_is_the_hinton_scale(self):
        # L_T(z) = T^2 L_1(z / T) and dL_T/dz = T dL_1/dz' at z' = z / T.
        for z, p, k, t in self.cases():
            ids, probs, rest = sparse(p, k)
            hot = self.loss(z, ids, probs, rest, t)[0]
            cold = self.loss(z / t, ids, probs, rest, 1.0)[0]
            self.assertAlmostEqual(hot, t * t * cold,
                                   delta=1e-12 * max(1.0, hot))
            np.testing.assert_allclose(
                self.grad(z, ids, probs, rest, t),
                t * self.grad(z / t, ids, probs, rest, 1.0), rtol=1e-12,
                atol=1e-15)

    def test_the_rest_is_summed_not_subtracted(self):
        # The kept ids hold all but ~1e-25 of the student's mass: 1 - sum
        # q_j cancels to 0 in float64 (log 0 = -inf, an infinite loss);
        # summed over the rest's classes, q_R is what it is.
        c, k, t = 8, 2, 1.0
        z = np.full((1, c), -60.0)
        z[0, :k] = 0.0
        ids = np.array([[0, 1]])
        probs, rest = np.array([[0.5, 0.25]]), np.array([0.25])
        lse = math.log(math.fsum(math.exp(v) for v in z[0]))
        q_rest = math.fsum(math.exp(v - lse) for v in z[0, k:])
        want = (0.5 * (math.log(0.5) - (0.0 - lse)) +
                0.25 * (math.log(0.25) - (0.0 - lse)) +
                0.25 * (math.log(0.25) - math.log(q_rest)))
        loss = self.loss(z, ids, probs, rest, t)[0]
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(loss, want, delta=1e-12 * want)

    def test_an_empty_rest_is_never_logged(self):
        # r = 0 skips the rest term: k = C (no rest classes at all), and a
        # rest the student has driven to an underflowed 0.
        c = 5
        p = softmax(np.arange(c, dtype=np.float64))[None]
        ids, probs, rest = sparse(p, c)
        far = np.array([[0.0, 0.0, -1e4, -1e4, -1e4]])
        with np.errstate(divide="raise", invalid="raise"):
            self.assertTrue(math.isfinite(self.loss(
                np.zeros((1, c)), ids[:1], probs[:1], rest[:1], 1.0)[0]))
            self.assertTrue(math.isfinite(self.loss(
                far, np.array([[0, 1]]), np.array([[0.5, 0.5]]),
                np.array([0.0]), 1.0)[0]))
            self.assertTrue(np.isfinite(self.grad(
                far, np.array([[0, 1]]), np.array([[0.5, 0.5]]),
                np.array([0.0]), 1.0)).all())

    def test_a_rest_the_student_all_but_rules_out_is_exact(self):
        # r > 0 where q_R is far past float64's underflow (e^-1e4): the rest
        # bucket is scored in the log domain, log q_R = -1e4 + log 2 - log 2,
        # and the gradient shares r out over the rest as the student does.
        # Only a rest of -inf logits has no finite score.
        far = np.array([[0.0, 0.0, -1e4, -1e4 - 1.0]])
        ids, probs = np.array([[0, 1]]), np.array([[0.4, 0.4]])
        rest = np.array([0.2])
        share = np.array([1.0, math.exp(-1.0)]) / (1.0 + math.exp(-1.0))
        log_rest = -1e4 + math.log1p(math.exp(-1.0)) - math.log(2.0)
        want = 0.8 * (math.log(0.4) - math.log(0.5)) + \
            0.2 * (math.log(0.2) - log_rest)
        for t in (1.0, 0.05):
            with np.errstate(divide="raise", invalid="raise"):
                loss = self.loss(t * far, ids, probs, rest, t)[0]
                grad = self.grad(t * far, ids, probs, rest, t)
            self.assertAlmostEqual(loss, t * t * want, delta=1e-12 * want)
            np.testing.assert_allclose(
                grad, t * np.concatenate([[0.1, 0.1], -0.2 * share])[None],
                rtol=1e-12)
            self.assertLess(abs(grad.sum()), 1e-15)
        gone = np.array([[0.0, 0.0, -math.inf, -math.inf]])
        with np.errstate(divide="ignore"):
            loss, q, _ = self.loss(gone, ids, probs, rest, 1.0)
        self.assertEqual(loss, math.inf)
        np.testing.assert_array_equal(q, [[0.5, 0.5, 0.0, 0.0]])

    def test_a_mixed_teacher_is_the_composite_objective(self):
        """(1 - w) xent + w ctx-kl at T = 1, and ctx-kl alone against the
        mixed teacher w p + (1 - w) onehot(y) with the label among the kept
        ids (tool/distill_corpus.py --distill-weight): the same gradient,
        and losses that differ by a constant of the teacher — its entropy
        terms — whatever the logits. So the composite's training signal can
        be stored in the corpus and trained at the ctx-kl step's cost."""
        rng = np.random.default_rng(71)
        n, c, k, w = 5, 9, 4, 0.3
        ids, probs, rest = sparse(softmax(rng.standard_normal((n, c)) * 2), k)
        slot = rng.integers(0, k, n)           # which kept id is the label
        y = ids[np.arange(n), slot]
        mixed = w * probs
        mixed[np.arange(n), slot] += 1.0 - w
        onehot = np.zeros((n, c))
        onehot[np.arange(n), y] = 1.0

        def both(z):
            alone, q, _ = fx.ctx_kl_forward(self.x, z, ids, mixed, w * rest,
                                            1.0, 1.0)
            soft, _, _ = fx.ctx_kl_forward(self.x, z, ids, probs, rest, 1.0,
                                           1.0)
            hard = -np.log(q[np.arange(n), y]).mean()
            composite = (1.0 - w) * hard + w * float(soft[0])
            g_alone = fx.ctx_kl_backward(self.x, q, ids, mixed, w * rest, 1.0,
                                         1.0, np.array([1.0]))
            g_soft = fx.ctx_kl_backward(self.x, q, ids, probs, rest, 1.0, 1.0,
                                        np.array([1.0]))
            g_composite = (1.0 - w) * (q - onehot) / n + w * g_soft
            return float(alone[0]), composite, g_alone, g_composite
        offsets = []
        for _ in range(3):
            alone, composite, g_alone, g_composite = both(
                rng.standard_normal((n, c)) * 3)
            np.testing.assert_allclose(g_alone, g_composite, atol=1e-13)
            offsets.append(alone - composite)
        self.assertLess(max(offsets) - min(offsets), 1e-12)
        self.assertNotAlmostEqual(offsets[0], 0.0, places=3)  # a constant, not 0

    def test_an_unproven_block_is_refused_not_indexed(self):
        z = np.zeros((1, 4))
        for ids, says in (([[0, 4]], "outside"), ([[-1, 2]], "outside"),
                          ([[2, 2]], "repeats")):
            with self.subTest(ids=ids), \
                    self.assertRaisesRegex(fx.PlanError, says):
                self.loss(z, np.array(ids), np.array([[0.5, 0.5]]),
                          np.array([0.0]), 1.0)



@unittest.skipIf(np is None, "NumPy not installed")
class CtxKlInterpreter(unittest.TestCase):
    """Opcodes 59/60 in the interpreter: the reference above, reading the
    staged block (labels, ids, probs, rest — structure of arrays)."""

    ROWS, CLASSES, T = 3, 6, 1.7

    def plan_and_block(self, k, rng):
        """A train program of 59 then 60 over one random batch, and the
        values to stage: logits at 0, the block at `soft`, the seed."""
        from frontier_exec_test import assemble
        n, c, t = self.ROWS, self.CLASSES, self.T
        p = softmax(rng.standard_normal((n, c)) * 2.0)
        ids, probs, rest = sparse(p, k)
        block = np.concatenate([
            np.zeros(n, "<i4").view("<f4"), ids.astype("<i4").view("<f4")
            .ravel(), probs.astype("<f4").ravel(), rest.astype("<f4")])
        nc, word = n << 32 | c, fx.f32_bits(t * t) << 32 | fx.f32_bits(t)
        # logits | q | dlogits | loss | seed | the block (bytes)
        q, d, loss = 4 * n * c, 8 * n * c, 12 * n * c
        seed, soft = loss + 4, loss + 8
        size = soft + block.nbytes
        fwd = (59, 0, (0, soft, loss, q), (nc, word, k))
        plan = fx.Plan(assemble(
            size, train=[fwd, (60, 0, (q, soft, seed, d), (nc, word, k))],
            programs={"eval": [fwd]}, label_kind=fx.LABEL_KIND_SOFT_TEACHER,
            label_ref=soft, label_bytes=block.nbytes, batch=n))
        values = {0: rng.standard_normal(n * c).astype("<f4").tobytes(),
                  soft: block.tobytes(), seed: np.float32(1.0).tobytes()}
        return plan, values, (loss, d), (ids, probs, rest)

    def run_plan(self, plan, values, backend):
        ex = fx.Executor(plan, backend)
        for off, raw in values.items():
            ex.mem.stage(off, raw)
        ex.execute("train")
        return np.frombuffer(ex.mem.export(), "<f4").astype(np.float64)

    def test_59_and_60_are_the_reference(self):
        rng = np.random.default_rng(43)
        n, c, t = self.ROWS, self.CLASSES, self.T
        for k in (2, c):
            plan, values, (loss, d), (ids, probs, rest) = \
                self.plan_and_block(k, rng)
            out = self.run_plan(plan, values, fx.NumpyBackend("float64"))
            z = np.frombuffer(values[0], "<f4").astype(np.float64).reshape(
                n, c)
            x = fx.NumpyBackend("float64")
            want, q, _ = fx.ctx_kl_forward(
                x, z, ids, probs.astype("<f4"), rest.astype("<f4"), t, t * t)
            self.assertAlmostEqual(out[loss // 4], float(want[0]),
                                   delta=1e-6 * float(want[0]))
            # The backward reads the STORED (f32) q, as the kernel does.
            grad = fx.ctx_kl_backward(
                x, q.astype("<f4").astype(np.float64), ids,
                probs.astype("<f4"), rest.astype("<f4"), t, t * t,
                np.array([1.0]))
            np.testing.assert_allclose(out[d // 4:d // 4 + n * c],
                                       grad.ravel(),
                                       atol=1e-7 * np.abs(grad).max())

    def test_59_holds_the_rest_that_f32_cannot_store(self):
        """The rest mass is the stored f32 q's — the kernels' rule, and what
        the backward reads back — down to 2^-80. Below it the instruction
        scores the rest in the log domain, the mathematics' value, and
        stores its classes in shape at 2^-81, where the stored q (the
        softmax itself above the floor) is a normal float for the backward
        to divide by. A kept id that far down has no such floor: its log q
        is read off the logits."""
        from frontier_exec_test import assemble
        n, c, k, t = 1, 6, 2, 1.0
        ids, rest = np.array([[0, 1]]), np.array([0.1], "<f4")
        probs = np.array([[0.45, 0.45]], "<f4")
        nc, word = n << 32 | c, fx.f32_bits(t * t) << 32 | fx.f32_bits(t)
        q, loss = 4 * n * c, 8 * n * c
        soft = loss + 4
        block = np.concatenate([
            np.zeros(n, "<i4").view("<f4"), ids.astype("<i4").view("<f4")
            .ravel(), probs.ravel(), rest])
        fwd = (59, 0, (0, soft, loss, q), (nc, word, k))
        plan = fx.Plan(assemble(
            soft + block.nbytes, train=[fwd], programs={"eval": [fwd]},
            label_kind=fx.LABEL_KIND_SOFT_TEACHER, label_ref=soft,
            label_bytes=block.nbytes, batch=n))

        def instruction(z):
            with np.errstate(divide="ignore", invalid="ignore"):
                out = self.run_plan(plan, {0: z.astype("<f4").tobytes(),
                                           soft: block.tobytes()},
                                    fx.NumpyBackend("float64"))
            return out[loss // 4], out[q // 4:q // 4 + c]
        for gap, f32_holds in ((50.0, True), (70.0, False), (110.0, False),
                               (800.0, False)):
            far = np.full((1, c), -gap)
            far[0, :k] = 0.0
            far[0, 3] -= 1.0  # so the rest has a shape to keep
            got, stored_q = instruction(far)
            exact = float(fx.ctx_kl_forward(fx.NumpyBackend("float64"), far,
                                            ids, probs, rest, t, t * t)[0][0])
            share = np.exp(far[0, k:] + gap)
            log_rest = -gap + math.log(share.sum()) - math.log(2.0)
            self.assertAlmostEqual(
                exact, 2 * 0.45 * (math.log(0.45) - math.log(0.5)) +
                float(rest[0]) * (math.log(float(rest[0])) - log_rest),
                delta=1e-6)
            self.assertAlmostEqual(got, exact, delta=2e-7 * exact)
            mass = math.exp(log_rest) if f32_holds else 2.0 ** -81
            np.testing.assert_allclose(stored_q[k:],
                                       mass * share / share.sum(), rtol=1e-6)
        # The same distance on a KEPT id is finite through the instruction.
        kept_far = np.array([[0.0, -110.0, 0.0, 0.0, 0.0, 0.0]])
        got, stored_q = instruction(kept_far)
        self.assertEqual(stored_q[1], 0.0)
        self.assertTrue(math.isfinite(got))
        self.assertGreater(got, 0.45 * 110.0)

    def test_a_nan_in_the_staged_block_is_not_masked(self):
        """The kernels skip a slot when `p <= 0` and the rest term when
        `r <= 0`: a NaN fails both comparisons and reaches the loss and the
        gradient. No corpus can stage one (the readers refuse it), but the
        oracle must not turn a device NaN into a number: it tested `p > 0`,
        which a NaN also fails, and skipped it."""
        rng = np.random.default_rng(53)
        n, c = self.ROWS, self.CLASSES
        for poison in ("prob", "rest"):
            plan, values, (loss, d), (ids, probs, rest) = self.plan_and_block(
                2, rng)
            soft = max(values)  # the block is the last staged range
            block = np.frombuffer(values[soft], "<f4").copy()
            # The block in floats: labels n | ids n*k | probs n*k | rest n
            # (k = 2): row 0's first probability, or row 0's rest mass.
            at = n + n * 2 if poison == "prob" else n + 2 * n * 2
            self.assertTrue(0.0 <= block[at] <= 1.0)
            block[at] = np.nan
            values[soft] = block.tobytes()
            with np.errstate(invalid="ignore", divide="ignore"):
                out = self.run_plan(plan, values, fx.NumpyBackend("float64"))
            with self.subTest(poison=poison):
                self.assertTrue(math.isnan(out[loss // 4]))
                self.assertTrue(np.isnan(out[d // 4:d // 4 + c]).any())

    def test_k_equal_c_through_the_interpreter_is_15_and_16(self):
        from frontier_exec_test import assemble
        rng = np.random.default_rng(47)
        n, c, t = self.ROWS, self.CLASSES, self.T
        plan, values, (loss, d), (ids, probs, rest) = self.plan_and_block(
            c, rng)
        sparse_out = self.run_plan(plan, values, fx.NumpyBackend("float64"))
        # The same teacher as logits: log p, whose softmax at T is p ** (1/T)
        # renormalized — so stage T log p, whose softmax at T is p.
        p = np.zeros((n, c))
        p[np.arange(n)[:, None], ids] = probs
        nc, word = n << 32 | c, fx.f32_bits(t * t) << 32 | fx.f32_bits(t)
        size = 4 * (6 * n * c + 2)
        y, ps, pt = 4 * n * c, 4 * (2 * n * c + 1), 4 * (3 * n * c + 1)
        lo, seed, dd = 4 * (2 * n * c), 4 * (4 * n * c + 1), 4 * (5 * n * c + 2)
        dense = fx.Plan(assemble(size, train=[
            (15, 0, (0, y, lo, ps), (pt, nc, word)),
            (16, 0, (ps, pt, seed, dd), (nc, word, 0))]))
        dense_out = self.run_plan(dense, {
            0: values[0], y: (t * np.log(p)).astype("<f4").tobytes(),
            seed: np.float32(1.0).tobytes()}, fx.NumpyBackend("float64"))
        self.assertAlmostEqual(sparse_out[loss // 4], dense_out[lo // 4],
                               delta=1e-5 * dense_out[lo // 4])
        grad = sparse_out[d // 4:d // 4 + n * c]
        np.testing.assert_allclose(grad, dense_out[dd // 4:dd // 4 + n * c],
                                   atol=1e-5 * np.abs(grad).max())

    def test_float32_and_torch_agree_with_float64(self):
        rng = np.random.default_rng(53)
        plan, values, (loss, d), _ = self.plan_and_block(2, rng)
        exact = self.run_plan(plan, values, fx.NumpyBackend("float64"))
        backends = [fx.NumpyBackend("float32")]
        try:
            backends.append(fx.TorchBackend("cpu"))
        except ImportError:
            pass
        span = self.ROWS * self.CLASSES
        for backend in backends:
            with self.subTest(backend=backend.name):
                out = self.run_plan(plan, values, backend)
                self.assertAlmostEqual(out[loss // 4], exact[loss // 4],
                                       delta=1e-5 * exact[loss // 4])
                np.testing.assert_allclose(
                    out[d // 4:d // 4 + span], exact[d // 4:d // 4 + span],
                    atol=1e-5 * np.abs(exact[d // 4:d // 4 + span]).max())

    def test_the_certifier_measures_the_pair_as_sites(self):
        # The relaxed arm dispatches a site on its DryMemory: 59 reads the
        # block through it and is measured under its own name. So is 60 —
        # unlike the other loss backwards it does not only scale: it sums
        # each row's rest mass again in float64 (loss.cc, RestOf), which is
        # the table's rule for a site.
        import certify_numerics as cn
        worst = {"ctx_kl.fwd": 0.0, "ctx_kl.bwd": 0.0}
        for seed in range(59, 67):
            plan, values, _, _ = self.plan_and_block(
                2, np.random.default_rng(seed))
            ex = cn.LockstepExecutor(plan, 8)
            for off, raw in values.items():
                ex.mem.stage(off, raw)
            ex.execute("train")
            for site in worst:
                stat = ex.sites[site]
                self.assertEqual(stat["instances"], 1)
                self.assertLessEqual(stat["observed_rel"], stat["bound_rel"])
                self.assertLess(stat["observed_rel"], 1e-5)
                worst[site] = max(worst[site], stat["observed_rel"])
        # Something was relaxed: an arm that reduces exactly measures 0 on
        # every block (one of a few rows can round to the exact sum).
        for site, observed in worst.items():
            self.assertGreater(observed, 0.0, site)
        self.assertIn(60, cn.SITES)
        self.assertNotIn(60, cn.NOT_SITES)


if __name__ == "__main__":
    unittest.main()
