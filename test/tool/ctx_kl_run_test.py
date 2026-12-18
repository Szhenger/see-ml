"""The two context-distillation objectives through the built compiler and
runner, over a small soft-labelled corpus: what a run of each says about
accuracy. xent+ctx-kl scores the next token, reports it and can be held to it
(--require-accuracy); ctx-kl alone scores no class, reports none, and the flag
is a usage error.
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

BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
COMPILER = os.path.join(BUILD, "seeml-update-compile")
RUNNER = os.path.join(BUILD, "seeml-model-update")
try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None and os.path.isfile(COMPILER) and
                     os.path.isfile(RUNNER),
                     "needs NumPy and the built compiler and runner")
class CtxKlRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import export_model as em
        import frontier_exec as fx
        cls.dir = tempfile.mkdtemp(prefix="seeml-ctx-kl-run-")
        with contextlib.redirect_stdout(io.StringIO()):
            em._demo_decoder(cls.dir, vocab=40, dim=24, heads=4, seq=6,
                             blocks_n=2, samples=96, seed=3)
            tokens = np.asarray(fx.Corpus(
                np, os.path.join(cls.dir, "decoder_corpus.sds")).tokens)
            # A teacher that half knows the language: the next token first,
            # three others, and a tenth of its mass on the rest.
            n, s = tokens.shape[0], tokens.shape[1] - 1
            ids = (tokens[:, 1:, None] + np.array([0, 5, 11, 17])) % 40
            probs = np.tile([0.6, 0.1, 0.1, 0.1], (n, s, 1))
            em.export_token_sds(
                tokens, os.path.join(cls.dir, "soft.sds"),
                soft=(ids, probs, np.full((n, s), 0.1), 1.0))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, True)

    def run_loss(self, loss, *flags):
        package = os.path.join(self.dir, loss)
        soft = os.path.join(self.dir, "soft.sds")
        model = os.path.join(self.dir, "decoder.smf")
        if not os.path.isdir(package):
            subprocess.run(
                [COMPILER, "--source", model, "--out", package, "--no-embed",
                 "--data-batch", "12", "--steps", "30", "--lr", "1e-2",
                 "--loss", loss, "--data", soft],
                check=True, capture_output=True, text=True)
        report = os.path.join(self.dir, loss + ".json")
        r = subprocess.run(
            [RUNNER, "--plan", os.path.join(package, "update_plan.seeu"),
             "--model", model, "--data", soft, "--out",
             os.path.join(self.dir, loss + ".smf"), "--val-frac", "0.25",
             "--seed", "5", "--report", report, *flags],
            capture_output=True, text=True)
        if r.returncode:
            return r, None
        with open(report, encoding="utf-8") as f:
            return r, json.load(f)

    def test_the_mixed_objective_reports_and_holds_accuracy(self):
        r, report = self.run_loss("xent+ctx-kl", "--require-accuracy")
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertTrue(report["gate"]["accuracy_measured"])
        self.assertTrue(report["gate"]["accuracy_ok"])
        before, after = report["validation_accuracy"]
        self.assertTrue(0.0 <= before < after <= 1.0, (before, after))

    def test_the_lone_objective_scores_no_class(self):
        r, report = self.run_loss("ctx-kl")
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertFalse(report["gate"]["accuracy_measured"])
        r, _ = self.run_loss("ctx-kl", "--require-accuracy")
        self.assertEqual(r.returncode, 2, r.stderr[-800:])
        self.assertIn("scores no class", r.stderr)


if __name__ == "__main__":
    unittest.main()
