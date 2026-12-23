"""tool/lora_arms.py, held to the dense matrices its numbers stand for (which
the tool never forms) and to what a real run's checkpoint binds: three tiny
decoder runs — the cross-entropy in two record orders, and ctx-kl against a
sparse teacher — eight steps each, kept every four.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tool"))
sys.path.insert(0, HERE)
import lora_arms as la  # noqa: E402

BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
COMPILER = os.path.join(BUILD, "seeml-update-compile")
RUNNER = os.path.join(BUILD, "seeml-model-update")
try:
    import numpy as np
except ImportError:
    np = None

STEPS, EVERY, SEED = 8, 4, 11


@unittest.skipUnless(np is not None and os.path.isfile(COMPILER) and
                     os.path.isfile(RUNNER),
                     "needs NumPy and the built compiler and runner")
class Arms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import export_model as em
        from frontier_exec_test import _soft_decoder_corpus
        cls.dir = tempfile.mkdtemp(prefix="seeml-arms-")
        with contextlib.redirect_stdout(io.StringIO()):
            # 200 tokens, of which 16 records of 6 labels name at most 96:
            # the head has columns no record named.
            em._demo_decoder(cls.dir, vocab=200, dim=24, heads=4, seq=6,
                             blocks_n=2, samples=96, seed=3)
            _soft_decoder_corpus(cls.file("decoder_corpus.sds"),
                                 cls.file("soft.sds"))
        cls.model = cls.file("decoder.smf")
        cls.compile("xent_pkg")
        cls.compile("ctx_pkg", "--loss", "ctx-kl", "--data", cls.file("soft.sds"))
        cls.compile("layers_pkg", "--targets", ".w")
        cls.train("xent5", "xent_pkg", "decoder_corpus.sds", 5)
        cls.train("xent6", "xent_pkg", "decoder_corpus.sds", 6)
        cls.train("ctx5", "ctx_pkg", "soft.sds", 5)
        cls.train("layers5", "layers_pkg", "decoder_corpus.sds", 5)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, True)

    @classmethod
    def file(cls, name):
        return os.path.join(cls.dir, name)

    @classmethod
    def compile(cls, name, *flags):
        subprocess.run(
            [COMPILER, "--source", cls.model, "--out", cls.file(name),
             "--no-embed", "--data-batch", "12", "--steps", str(STEPS),
             "--lora-rank", "4", "--lora-seed", str(SEED),
             "--segment-mask", "off", "--report",
             cls.file(name + "/report.json"), *flags],
            check=True, capture_output=True, text=True)

    @classmethod
    def train(cls, name, package, corpus, order):
        subprocess.run(
            [RUNNER, "--plan", cls.file(package + "/update_plan.seeu"),
             "--model", cls.model, "--data", cls.file(corpus),
             "--out", cls.file(name + ".smf"), "--seed", str(order),
             "--val-frac", "0.1", "--eval-every", "0", "--force",
             "--checkpoint", cls.file(name), "--checkpoint-every", str(EVERY),
             "--keep-checkpoints", "--report", cls.file(name + ".json")],
            check=True, capture_output=True, text=True)

    def arm(self, name, package, data, order, **over):
        args = dict(package=self.file(package), checkpoint=self.file(name),
                    lora_seed=SEED, order_seed=order, corpus=self.file(data))
        args.update(over)
        return la.Arm(np, name, **args)

    def dense(self, arm, step):
        """Every adapter's D = scale * A @ B, formed: [(weight, D)]."""
        pairs = arm.run.adapters(step)
        return [(s["weight"], s["scale"] * a @ b)
                for s, (a, b) in zip(arm.run.sites.values(), pairs)]

    def test_the_records_and_the_columns_they_name(self):
        """The trained records are the first 8 steps x 2 records of the
        feeder's order over the training part of the tail split, and a
        column is named by their labels, plus the teacher's ids for ctx-kl."""
        import frontier_exec as fx
        import frontier_run as fr
        xent = self.arm("xent5", "xent_pkg", "decoder_corpus.sds", 5)
        corpus = fx.Corpus(np, self.file("decoder_corpus.sds"))
        train = len(fr.split_tail(np.arange(corpus.num_samples), 0.1)[0])
        order = fr.seeml_order(train, 5)
        records = [next(order) for _ in range(STEPS * 2)]
        np.testing.assert_array_equal(xent.records, records)
        self.assertTrue(max(records) < train)  # never a held-out record
        named = np.zeros(200, bool)
        named[corpus.tokens[records][:, 1:].ravel()] = True
        np.testing.assert_array_equal(xent.named, named)
        ctx = self.arm("ctx5", "ctx_pkg", "soft.sds", 5)
        soft = fx.Corpus(np, self.file("soft.sds"))
        named[soft.soft_ids[records].ravel()] = True
        np.testing.assert_array_equal(ctx.named, named)
        self.assertGreater(ctx.named.sum(), xent.named.sum())

    def test_an_arms_numbers_are_the_dense_matrices(self):
        arm = self.arm("ctx5", "ctx_pkg", "soft.sds", 5)
        row = la.arm_row(np, arm)
        d = self.dense(arm, STEPS)
        total = sum(float((x ** 2).sum()) for _, x in d)
        head = dict(d)[la.HEAD]
        self.assertAlmostEqual(row["norm"], np.sqrt(total), places=10)
        self.assertAlmostEqual(
            row["layers_norm"] ** 2,
            sum(float((x ** 2).sum()) for w, x in d if w != la.HEAD),
            places=10)
        self.assertAlmostEqual(row["head_share"],
                               float((head ** 2).sum()) / total, places=10)
        self.assertAlmostEqual(
            row["unnamed_share"],
            float((head[:, ~arm.named] ** 2).sum()) / total, places=10)
        with open(self.file("ctx5.json")) as f:
            before, after = json.load(f)["validation_loss"]
        self.assertAlmostEqual(row["closed"], 1 - after / before, places=12)
        self.assertEqual(row["step"], STEPS)

    def test_a_pairs_cosines_are_the_dense_matrices(self):
        one = self.arm("xent5", "xent_pkg", "decoder_corpus.sds", 5)
        other = self.arm("xent6", "xent_pkg", "decoder_corpus.sds", 6)
        row = la.pair_row(np, one, other, [EVERY, STEPS])

        def cos(x, y):
            return float((x * y).sum() / np.sqrt((x * x).sum() *
                                                 (y * y).sum()))
        for step in (EVERY, STEPS):
            a, b = self.dense(one, step), self.dense(other, step)
            layers = [np.concatenate([x.ravel() for w, x in d
                                      if w != la.HEAD]) for d in (a, b)]
            self.assertAlmostEqual(row["layers"][step], cos(*layers),
                                   places=10)
        x, y = dict(self.dense(one, STEPS))[la.HEAD], \
            dict(self.dense(other, STEPS))[la.HEAD]
        named = one.named | other.named
        self.assertTrue(named.any() and (~named).any())
        for key, cols in (("all", slice(None)), ("named", named),
                          ("unnamed", ~named)):
            self.assertAlmostEqual(row["head"][key], cos(x[:, cols],
                                                         y[:, cols]),
                                   places=10, msg=key)
        # Over no column there is no cosine.
        every = la.Arm.__new__(la.Arm)
        every.__dict__.update(other.__dict__, named=np.ones(200, bool))
        self.assertIsNone(la.pair_row(np, one, every, [STEPS])["head"][
            "unnamed"])
        # A run against itself.
        same = la.pair_row(np, one, one, [STEPS])
        self.assertAlmostEqual(same["layers"][STEPS], 1.0, places=12)
        self.assertAlmostEqual(same["head"]["named"], 1.0, places=12)

    def test_what_is_not_this_run_is_refused(self):
        for over, says in (
                (dict(order_seed=6), "ordered by another --seed than 6"),
                (dict(corpus=self.file("soft.sds")), "another corpus"),
                (dict(report=self.file("absent.json")), "no run report")):
            with self.subTest(says=says), \
                    self.assertRaisesRegex(la.ArmsError, says):
                self.arm("xent5", "xent_pkg", "decoder_corpus.sds", 5, **over)
        # Two runs that adapt other weights are no pair.
        full = self.arm("xent5", "xent_pkg", "decoder_corpus.sds", 5)
        layers = self.arm("layers5", "layers_pkg", "decoder_corpus.sds", 5)
        self.assertIsNone(layers.head)
        with self.assertRaisesRegex(la.ArmsError, "the same weights"):
            la.pair_row(np, full, layers, [STEPS])
        with self.assertRaisesRegex(la.ArmsError, "kept no step 3"):
            la.pair_row(np, full, full, [3])

    def test_the_command_line(self):
        spec = {"arms": {
            "a": {"package": "xent_pkg", "checkpoint": "xent5",
                  "lora_seed": SEED, "order_seed": 5,
                  "corpus": "decoder_corpus.sds"},
            "b": {"package": "xent_pkg", "checkpoint": "xent6",
                  "lora_seed": SEED, "order_seed": 6,
                  "corpus": "decoder_corpus.sds"}},
            "pairs": [["a", "b"]], "steps": [EVERY, STEPS]}
        path, out = self.file("spec.json"), self.file("out.json")
        with open(path, "w") as f:
            json.dump(spec, f)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(la.main([path, "--json", out]), 0)
        with open(out) as f:
            got = json.load(f)
        self.assertEqual(set(got["arms"]), {"a", "b"})
        self.assertEqual(got["pairs"][0]["arms"], ["a", "b"])
        self.assertIn("a ~ b: layers 4:", printed.getvalue())
        for bad, says in ((dict(spec, pairs=[["a", "z"]]), "does not name"),
                          ({"arms": {"a": {"package": "xent_pkg"}}},
                           "names no checkpoint")):
            with open(path, "w") as f:
                json.dump(bad, f)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(la.main([path]), 1)
            self.assertIn(says, err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as e:
            la.main([])
        self.assertEqual(e.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
