#!/usr/bin/env python3
"""The context-distillation conformance vectors on the Python plane
(test/fixtures/golden/ctx_kl_vectors.txt; the generator beside it states
the format and what the cases cover):

  * the committed file is the generator's output, byte for byte — standard
    library only, so it holds in the tier that has no NumPy;
  * the oracle's ctx-kl pair (tool/frontier_exec.py, ctx_kl_forward and
    ctx_kl_backward) reproduces every vector's loss and gradient, in
    float64 to the reference's own digits and in float32 within the bound
    the kernels are held to.

The C++ suites read the same file (test/runtime/executor/kernels_test.cc
for the CPU kernels, metal_backend_test.cc for both backends), so the
three implementations answer to one reference instead of to each other.

Run: python3 -m unittest discover -s test/tool -p '*_test.py'
"""

import itertools
import math
import os
import sys
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GOLDEN = os.path.join(REPO, "test", "fixtures", "golden")
sys.path.insert(0, os.path.join(REPO, "tool"))
sys.path.insert(0, GOLDEN)

import make_ctx_kl_vectors as gen  # noqa: E402

try:
    import numpy as np
    import frontier_exec as fx
except ImportError:  # the stdlib tier
    np = None

VECTORS = os.path.join(GOLDEN, "ctx_kl_vectors.txt")


def read_vectors(path):
    """The file's cases as dicts (the C++ reader's fields)."""
    cases = []
    with open(path, encoding="ascii") as f:
        for line in f:
            words = line.split()
            if not words or words[0].startswith("#"):
                continue
            key, rest = words[0], words[1:]
            if key == "case":
                cases.append(dict(name=rest[0], c=int(rest[1]), k=int(rest[2]),
                                  t=float.fromhex(rest[3]),
                                  rest=float.fromhex(rest[4])))
            elif key == "ids":
                cases[-1]["ids"] = [int(w) for w in rest]
            elif key in ("loss", "rest"):
                cases[-1]["loss" if key == "loss" else "q_rest"] = \
                    float.fromhex(rest[0])
            else:
                cases[-1][key] = [float.fromhex(w) for w in rest]
    return cases


class TheCommittedFile(unittest.TestCase):
    def test_is_the_generators_output(self):
        with open(VECTORS, "rb") as f:
            committed = f.read()
        self.assertEqual(
            committed, gen.render().encode("ascii"),
            "test/fixtures/golden/ctx_kl_vectors.txt is not what "
            "make_ctx_kl_vectors.py writes: regenerate it, and expect the "
            "C++ suites to be held to the new values")

    def test_every_case_is_whole_and_inside_the_contract(self):
        cases = read_vectors(VECTORS)
        self.assertGreaterEqual(len(cases), 30)
        # Rest buckets on both sides of the kernels' floor (2^-80), and past
        # what float32 holds at all.
        masses = [c["q_rest"] for c in cases if c["rest"] > 0.0]
        self.assertTrue(any(m > 2.0 ** -80 for m in masses))
        self.assertGreaterEqual(sum(m < 2.0 ** -80 for m in masses), 6)
        self.assertGreaterEqual(sum(m < 2.0 ** -149 for m in masses), 3)
        self.assertEqual(len({c["name"] for c in cases}), len(cases))
        for c in cases:
            with self.subTest(case=c["name"]):
                self.assertEqual(len(c["ids"]), c["k"])
                self.assertEqual(len(c["probs"]), c["k"])
                self.assertEqual(len(c["z"]), c["c"])
                self.assertEqual(len(c["g"]), c["c"])
                self.assertEqual(len(set(c["ids"])), c["k"])
                self.assertTrue(all(0 <= i < c["c"] for i in c["ids"]))
                # A finite, positive power-of-two temperature: z / T is
                # exact in float32. frexp's mantissa is 0.5 for exactly
                # those, and 0, negative, inf or NaN for a temperature of
                # 0, below 0, inf or NaN — a bad file fails, never hangs.
                self.assertEqual(math.frexp(c["t"])[0], 0.5, c["t"])
                # A gradient row sums to q's total less the teacher's: 0
                # when the teacher's mass is whole.
                mass = sum(c["probs"]) + c["rest"]
                self.assertAlmostEqual(sum(c["g"]), 1.0 - mass, delta=1e-12)


@unittest.skipIf(np is None, "NumPy not installed")
class TheOracle(unittest.TestCase):
    SEED = 0.75

    def pair(self, backend, case):
        """(loss, gradient) of the oracle's pair for one vector."""
        z = backend.host(np.asarray([case["z"]], np.float64))
        ids = np.asarray([case["ids"]], np.int64)
        probs = np.asarray([case["probs"]], np.float32)
        rest = np.asarray([case["rest"]], np.float32)
        t = case["t"]
        loss, q, _ = fx.ctx_kl_forward(backend, z, ids, probs, rest, t, t * t)
        grad = fx.ctx_kl_backward(backend, q, ids, probs, rest, t, t * t,
                                  backend.host(np.array([self.SEED])))
        return (float(backend.to_numpy(loss)[0]),
                np.asarray(backend.to_numpy(grad), np.float64)[0])

    def test_float64_reproduces_the_reference(self):
        backend = fx.NumpyBackend("float64")
        for case in read_vectors(VECTORS):
            with self.subTest(case=case["name"]):
                t = case["t"]
                loss, grad = self.pair(backend, case)
                want = t * t * case["loss"]
                self.assertAlmostEqual(loss, want,
                                       delta=1e-11 * abs(want) + 1e-13)
                np.testing.assert_allclose(
                    grad, self.SEED * t * np.asarray(case["g"]), rtol=1e-9,
                    atol=1e-15)

    def float32_backends(self):
        """Every float32 backend this host has: each masks, selects and
        reduces with its own library's operators."""
        backends = [fx.NumpyBackend("float32")]
        for make in (lambda: fx.TorchBackend("cpu"),
                     lambda: fx.MlxBackend(tf32=False)):
            try:
                backends.append(make())
            except (ImportError, fx.PlanError):
                pass
        return backends

    def test_float32_is_inside_the_kernels_bound(self):
        for backend, case in itertools.product(self.float32_backends(),
                                               read_vectors(VECTORS)):
            with self.subTest(case=case["name"], backend=backend.name):
                t = case["t"]
                loss, grad = self.pair(backend, case)
                want = t * t * case["loss"]
                self.assertAlmostEqual(loss, want,
                                       delta=1e-5 * abs(want) + 1e-6 * t * t)
                # The C++ reader's bound (CtxKlVector::GradientBound).
                z = np.asarray(case["z"], np.float64) / t
                q = np.exp(z - z.max())
                q /= q.sum()
                scale = self.SEED * t
                ratio = (case["rest"] / case["q_rest"]
                         if case["rest"] > 0.0 else 0.0)
                exact = scale * np.asarray(case["g"])
                kept = np.zeros(case["c"], bool)
                kept[case["ids"]] = True
                teacher = np.zeros(case["c"])
                teacher[case["ids"]] = case["probs"]
                entry = 1e-4 * np.abs(exact) + 1e-30
                stored = scale * case["rest"] * 2.0 ** -45
                bound = np.where(kept,
                                 entry + 2e-6 * scale * (q + teacher),
                                 entry + 1e-5 * scale * q * (1.0 + ratio) +
                                 stored)
                self.assertTrue(np.all(np.abs(grad - exact) <= bound),
                                f"{np.max(np.abs(grad - exact) / bound):.3f} "
                                "of the bound")


if __name__ == "__main__":
    unittest.main()
