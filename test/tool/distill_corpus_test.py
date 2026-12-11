#!/usr/bin/env python3
"""tool/distill_corpus.py, the context-distillation teacher pass, on a tiny
synthetic Llama (tool/frontier_run.py synth): the records are
export_model.py --text-corpus's (by digest); each stored position is the
teacher's distribution over [context ; record] at T — recomputed here
uncached and independently — in canonical order with the rest summed
directly; the reused context cache agrees with the uncached pass within
1e-5; the corpus loads in the oracle; the provenance is complete; and the
refusals refuse. Tier 2 (torch, transformers, tokenizers): skipped
without them.

Run: python3 -m unittest discover -s test/tool -p '*_test.py'
"""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool"))

try:
    import numpy as np
    import tokenizers  # noqa: F401
    import torch
    import transformers  # noqa: F401
    import distill_corpus as dc
    import export_model as em
    import frontier_exec as fx
    import frontier_run as fr
except ImportError:  # tiers 0 and 1
    torch = None

S, K, T = 12, 6, 1.5


@unittest.skipIf(torch is None, "needs torch, transformers and tokenizers")
class TeacherPass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="seeml-distill-")
        with open(os.path.join(REPO, "docs", "usage.md"),
                  encoding="utf-8") as f:
            usage = f.read()
        with open(os.path.join(REPO, "docs", "formats.md"),
                  encoding="utf-8") as f:
            formats_md = f.read()
        cls.corpus = os.path.join(cls.tmp, "train.txt")
        with open(cls.corpus, "w", encoding="utf-8") as f:
            f.write(usage)
        cls.text = os.path.join(cls.tmp, "records.txt")
        with open(cls.text, "w", encoding="utf-8") as f:
            f.write(usage[2000:3400])
        cls.context = os.path.join(cls.tmp, "context.txt")
        with open(cls.context, "w", encoding="utf-8") as f:
            f.write(formats_md[:900])
        cls.model = os.path.join(cls.tmp, "teacher")
        with contextlib.redirect_stdout(io.StringIO()):
            assert fr.main(["synth", "--shape", "dec_wide", "--corpus",
                            cls.corpus, "--out", cls.model, "--vocab", "320",
                            "--hidden", "32", "--ffn", "64", "--layers", "2",
                            "--heads", "4"]) == 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_pass(self, *extra, out="soft.sds", source=None, code=0):
        out = os.path.join(self.tmp, out)
        argv = ["--teacher", self.model, "--context", self.context,
                "--out", out, "--k", str(K), "--temperature", str(T),
                "--batch", "3", *(source or ["--text", self.text,
                                             "--seq-len", str(S)]), *extra]
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(err):
            try:
                got = dc.main(argv)
            except SystemExit as e:  # argparse: a bad command line
                got = e.code
        self.assertEqual(got, code, err.getvalue())
        return out, err.getvalue()

    def test_the_corpus_is_the_teacher_with_the_context(self):
        out, _ = self.run_pass()
        corpus = fx.Corpus(np, out)
        self.assertEqual((corpus.soft_k, corpus.soft_temperature_bits),
                         (K, fx.f32_bits(T)))
        # The records are --text-corpus's, by digest and by value.
        sds = os.path.join(self.tmp, "plain.sds")
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            em.export_text_corpus(self.model, self.text, sds, S, 320)
        with open(out + ".distill.json", encoding="utf-8") as f:
            prov = json.load(f)
        self.assertEqual(prov["records"]["digest"], fr.sds_records_digest(sds))
        # ... and by frontier_run's own reading of the text (a second
        # implementation: the exporter and this pass share theirs).
        self.assertEqual(prov["records"]["digest"], fr.records_digest(
            fr.load_records(self.model, self.text, S)))
        np.testing.assert_array_equal(corpus.tokens, fx.Corpus(np, sds).tokens)
        n = corpus.num_samples
        self.assertGreaterEqual(n, 4)
        # Canonical order and the sums, on the stored values.
        p, ids = corpus.soft_probs, corpus.soft_ids
        self.assertTrue((p[..., :-1] >= p[..., 1:]).all())
        tie = p[..., :-1] == p[..., 1:]
        self.assertTrue((ids[..., :-1][tie] < ids[..., 1:][tie]).all())
        total = p.astype(np.float64).sum(-1) + corpus.soft_rest
        self.assertLess(np.abs(total - 1).max(), (K + 2) * 2.0 ** -22)
        # Every position against the teacher run here, uncached, over
        # [context ; record]: the same top-k and probabilities, and the
        # rest as the direct sum of the others.
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            self.model, dtype=torch.float32).eval()
        tok, _ = dc.encoder(self.model)
        with open(self.context, encoding="utf-8") as f:
            ctx = tok.encode(f.read()).ids
        with torch.no_grad():
            full = torch.tensor([ctx + row[:S] for row in
                                 corpus.tokens.tolist()])
            logits = model(input_ids=full).logits[:, len(ctx):].double()
        want = torch.softmax(logits / T, -1).numpy().reshape(n * S, -1)
        got_ids = ids.reshape(n * S, K)
        rows = np.arange(n * S)[:, None]
        np.testing.assert_allclose(p.reshape(n * S, K), want[rows, got_ids],
                                   rtol=1e-5, atol=1e-7)
        kth = np.sort(want, axis=1)[:, -K]
        self.assertTrue((want[rows, got_ids].min(axis=1) >=
                         kth - 1e-6).all())
        others = np.ones(want.shape, bool)
        others[rows, got_ids] = False
        np.testing.assert_allclose(corpus.soft_rest.reshape(-1),
                                   np.where(others, want, 0).sum(1),
                                   rtol=1e-5, atol=1e-7)
        # The reused cache agrees with the uncached pass.
        self.assertGreaterEqual(prov["cache_check"]["records"], 2)
        self.assertLess(prov["cache_check"]["max_abs_delta"], 1e-5)
        # The provenance names what made the corpus.
        for key in ("config_sha256", "weights_sha256", "tokenizer_sha256"):
            self.assertTrue(prov["teacher"][key], key)
        self.assertEqual(set(prov["teacher"]["weights_sha256"]),
                         {"model.safetensors"})
        self.assertEqual(prov["context"]["tokens"], len(ctx))
        self.assertEqual((prov["k"], prov["temperature"], prov["device"]),
                         (K, T, "cpu"))
        self.assertEqual(prov["records"]["count"], n)
        self.assertEqual(prov["records"]["positions"], n * S)
        self.assertEqual(set(prov["versions"]), {"python", "torch",
                                                 "transformers", "tokenizers",
                                                 "numpy"})
        self.assertEqual(prov["corpus"]["sha256"], dc.sha256_file(out))

    def test_a_token_corpus_takes_the_same_pass(self):
        sds = os.path.join(self.tmp, "tokens.sds")
        records, _ = em.text_corpus_records(
            os.path.join(self.model, "tokenizer.json"), self.text, S, 320)
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(records, sds, tokenizer_hash=0xABC)
        out, _ = self.run_pass(source=["--sds", sds], out="from_sds.sds")
        again, _ = self.run_pass(out="from_text.sds")
        a, b = fx.Corpus(np, out), fx.Corpus(np, again)
        self.assertEqual(a.tokenizer_hash, 0xABC)
        np.testing.assert_array_equal(a.tokens, b.tokens)
        np.testing.assert_array_equal(a.soft_ids, b.soft_ids)
        np.testing.assert_array_equal(a.soft_probs, b.soft_probs)

    def test_canonical_top_k_breaks_ties_by_id(self):
        p = np.array([[0.1, 0.3, 0.1, 0.3, 0.2], [0.2] * 5])
        np.testing.assert_array_equal(dc.canonical_top_k(np, p, 3),
                                      [[1, 3, 4], [0, 1, 2]])
        ids, probs, rest = dc.sparse_teacher(
            np, np.log(np.array([[1.0, 1.0, 2.0]], np.float32)), 1.0, 1)
        self.assertEqual(ids.tolist(), [[2]])
        self.assertAlmostEqual(float(probs[0, 0] + rest[0]), 1.0, places=15)
        # The kept class holds all but ~1e-26: 1 - p cancels to 0 in
        # float64, the direct sum over the others does not.
        _, _, rest = dc.sparse_teacher(
            np, np.array([[0.0, -60.0, -60.0, -60.0]], np.float32), 1.0, 1)
        e = np.exp(np.float64(-60.0))
        self.assertAlmostEqual(float(rest[0]) / (3 * e / (1 + 3 * e)), 1.0,
                               places=12)

    def test_refusals(self):
        small = os.path.join(self.tmp, "short-teacher")
        shutil.copytree(self.model, small, dirs_exist_ok=True)
        with open(os.path.join(small, "config.json")) as f:
            cfg = json.load(f)
        cfg["max_position_embeddings"] = 64
        with open(os.path.join(small, "config.json"), "w") as f:
            json.dump(cfg, f)
        masked = os.path.join(self.tmp, "masked.sds")
        records, _ = em.text_corpus_records(
            os.path.join(self.model, "tokenizer.json"), self.text, S, 320)
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(records, masked,
                                mask=np.ones((len(records), S)))
        _, err = self.run_pass("--teacher", small, code=1)
        self.assertIn("exceed the teacher's 64 positions", err)
        _, err = self.run_pass(source=["--sds", masked], code=1)
        self.assertIn("unmasked token corpus", err)
        # A teacher narrower than k, or than the records' ids (a stated
        # vocabulary on the loaded model; synth's are all >= 256).
        sds = os.path.join(self.tmp, "ids.sds")
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(records, sds)
        real = dc.load_teacher
        for vocab, says in ((K - 1, f"--k {K} exceeds the teacher's {K - 1} "
                             "classes"), (100, "lies outside the teacher's "
                                         "100-token vocabulary")):
            def narrow(*args, vocab=vocab):
                model = real(*args)
                model.config.vocab_size = vocab
                return model
            dc.load_teacher = narrow
            try:
                _, err = self.run_pass(source=["--sds", sds], code=1)
            finally:
                dc.load_teacher = real
            self.assertIn(says, err)
        # --sds takes no soft corpus; a teacher needs its tokenizer.json.
        soft, _ = self.run_pass(out="soft-input.sds")
        _, err = self.run_pass(source=["--sds", soft], code=1)
        self.assertIn("without soft labels", err)
        bare = os.path.join(self.tmp, "no-tokenizer")
        shutil.copytree(self.model, bare, dirs_exist_ok=True)
        os.remove(os.path.join(bare, "tokenizer.json"))
        _, err = self.run_pass("--teacher", bare, code=1)
        self.assertIn("no tokenizer.json", err)
        empty = os.path.join(self.tmp, "empty.txt")
        open(empty, "w").close()
        _, err = self.run_pass("--context", empty, code=1)
        self.assertIn("encodes to no tokens", err)
        for argv in (["--k", "0"], ["--k", "257"], ["--temperature", "0"],
                     ["--batch", "0"], ["--cache-tolerance", "-1"],
                     ["--seq-len", "0"]):
            self.run_pass(*argv, code=2)

    def test_a_cache_that_moves_the_logits_is_refused(self):
        real = dc.cached_logits

        def shifted(*args):
            return real(*args) + 1e-2

        def poisoned(*args):
            logits = real(*args)
            logits[0, 1, 2] = float("nan")
            return logits
        for fake, out, says in ((shifted, "moved.sds",
                                 "moved the logits by 0.01"),
                                (poisoned, "nan.sds", "not finite")):
            dc.cached_logits = fake
            try:
                out, err = self.run_pass("--verify-records", "1", out=out,
                                         code=1)
            finally:
                dc.cached_logits = real
            self.assertIn(says, err)
            self.assertFalse(os.path.exists(out))
            self.assertFalse(os.path.exists(out + ".distill.json"))


if __name__ == "__main__":
    unittest.main()
