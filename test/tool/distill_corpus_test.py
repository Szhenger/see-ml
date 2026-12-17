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

import concurrent.futures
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


# --- The teacher's post-processing as first merged (2026-12-11), kept as the
# reference the vectorized pass must reproduce byte for byte: a Python loop
# over the rows, a full np.partition, the rest as a masked copy's sum.

def reference_canonical_top_k(p, k):
    n, v = p.shape
    kth = np.partition(p, v - k, axis=1)[:, v - k]
    out = np.empty((n, k), np.int64)
    for r in range(n):
        above = np.flatnonzero(p[r] > kth[r])
        ties = np.flatnonzero(p[r] == kth[r])[:k - above.size]
        kept = np.concatenate([above, ties])
        out[r] = kept[np.lexsort((kept, -p[r, kept]))]
    return out


def reference_sparse_teacher(logits, temperature, k):
    z = np.asarray(logits, np.float64) / temperature
    if not np.isfinite(z).all():
        raise dc.DistillError("the teacher's logits are not finite")
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    ids = reference_canonical_top_k(p, k)
    rows = np.arange(p.shape[0])[:, None]
    others = np.ones(p.shape, bool)
    others[rows, ids] = False
    return ids, p[rows, ids], np.where(others, p, 0.0).sum(axis=1)


def reference_corpus(model_dir, context_path, text, out, k, temperature,
                     batch):
    """The merged distill()'s corpus, end to end: every batch's teacher
    held in RAM (probs and rest in float64), then one export_token_sds."""
    import export_model
    tok, tok_path = dc.encoder(model_dir)
    model = dc.load_teacher(torch, model_dir, "cpu")
    records, tokenizer_hash = dc.text_records(
        model_dir, tok_path, text, S, int(model.config.vocab_size))
    with open(context_path, "rb") as f:
        context_ids = tok.encode(f.read().decode("utf-8")).ids
    context = torch.tensor([context_ids])
    with torch.no_grad():
        cache = model(input_ids=context, use_cache=True).past_key_values
    n = records.shape[0]
    ids = np.empty((n, S, k), np.int32)
    probs, rest = np.empty((n, S, k)), np.empty((n, S))
    for lo in range(0, n, batch):
        hi = min(n, lo + batch)
        logits = dc.cached_logits(torch, model, cache, len(context_ids),
                                  torch.tensor(records[lo:hi, :S]))
        i, p, r = reference_sparse_teacher(
            logits.reshape(-1, logits.shape[-1]).numpy(), temperature, k)
        ids[lo:hi] = i.reshape(hi - lo, S, k)
        probs[lo:hi] = p.reshape(hi - lo, S, k)
        rest[lo:hi] = r.reshape(hi - lo, S)
    with contextlib.redirect_stdout(io.StringIO()):
        export_model.export_token_sds(records, out,
                                      tokenizer_hash=tokenizer_hash,
                                      soft=(ids, probs, rest, temperature))
    return n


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
        # What the teacher left out, as the corpus holds it (in f32 there).
        rest = corpus.soft_rest.astype(np.float64)
        for key, value in (("min", rest.min()), ("max", rest.max()),
                           ("mean", rest.mean())):
            self.assertAlmostEqual(prov["rest"][key], value, delta=1e-7)
        self.assertLess(prov["rest"]["min"], prov["rest"]["mean"])
        self.assertLess(prov["rest"]["mean"], prov["rest"]["max"])
        self.assertEqual((prov["teacher"]["stored_dtypes"],
                          prov["teacher"]["config_dtype"]),
                         (["F32"], "float32"))

    def test_a_distill_weight_stores_the_mixed_target(self):
        """--distill-weight W: every position's stored block is the top-k
        and rest of W * teacher + (1 - W) * onehot(next token), mixed before
        the cut — so the label is kept, with at least 1 - W, for every W up
        to k / (k + 1) — and the sidecar says so. W = 1 is the pass without the flag, byte for
        byte. Below 1 the temperature must be 1."""
        plain, _ = self.run_pass("--temperature", "1", out="t1.sds")
        same, _ = self.run_pass("--temperature", "1", "--distill-weight",
                                "1", out="t1w1.sds")
        with open(plain, "rb") as a, open(same, "rb") as b:
            self.assertEqual(a.read(), b.read())
        w = 0.25
        mixed, _ = self.run_pass("--temperature", "1", "--distill-weight",
                                 str(w), out="mix.sds")
        corpus = fx.Corpus(np, mixed)
        n = corpus.num_samples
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
        want = w * torch.softmax(logits, -1).numpy().reshape(n * S, -1)
        labels = np.asarray(corpus.tokens)[:, 1:].reshape(-1)
        want[np.arange(n * S), labels] += 1.0 - w
        got_ids = corpus.soft_ids.reshape(n * S, K)
        rows = np.arange(n * S)[:, None]
        p = corpus.soft_probs.reshape(n * S, K)
        np.testing.assert_allclose(p, want[rows, got_ids], rtol=1e-5,
                                   atol=1e-7)
        kth = np.sort(want, axis=1)[:, -K]
        self.assertTrue((want[rows, got_ids].min(axis=1) >= kth - 1e-6).all())
        others = np.ones(want.shape, bool)
        others[rows, got_ids] = False
        np.testing.assert_allclose(corpus.soft_rest.reshape(-1),
                                   np.where(others, want, 0).sum(1),
                                   rtol=1e-5, atol=1e-7)
        # The label is the first kept id (1 - W = 0.75 is the largest
        # share a row can hold) and holds at least its share.
        np.testing.assert_array_equal(got_ids[:, 0], labels)
        self.assertGreaterEqual(float(p[:, 0].min()), 1.0 - w - 1e-6)
        # The unmixed corpus of the same records is another teacher.
        self.assertFalse(np.array_equal(fx.Corpus(np, plain).soft_probs,
                                        corpus.soft_probs))
        with open(mixed + ".distill.json", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["distill_weight"], w)
        with open(plain + ".distill.json", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["distill_weight"], 1.0)
        # Out of (0, 1], or below 1 at another temperature (T is 1.5 here).
        for extra in (("--temperature", "1", "--distill-weight", "0"),
                      ("--temperature", "1", "--distill-weight", "1.5"),
                      ("--temperature", "1", "--distill-weight", "nan"),
                      ("--distill-weight", "0.5")):
            with self.subTest(extra=extra):
                self.run_pass(*extra, out="refused.sds", code=2)
                self.assertFalse(os.path.exists(
                    os.path.join(self.tmp, "refused.sds")))

    def test_a_token_corpus_takes_the_same_pass(self):
        sds = os.path.join(self.tmp, "tokens.sds")
        records, _ = em.text_corpus_records(
            os.path.join(self.model, "tokenizer.json"), self.text, S, 320)
        # The corpus names the teacher's own tokenizer (another's is
        # refused, below).
        named = dc.teacher_tokenizer_hash(self.model)
        self.assertTrue(named)
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(records, sds, tokenizer_hash=named)
        out, _ = self.run_pass(source=["--sds", sds], out="from_sds.sds")
        again, _ = self.run_pass(out="from_text.sds")
        a, b = fx.Corpus(np, out), fx.Corpus(np, again)
        self.assertEqual(a.tokenizer_hash, named)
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

    def test_a_cache_that_goes_wrong_after_the_first_batch_is_refused(self):
        """The check samples the last batch too: a cache copy that stopped
        isolating one batch from the next (here, every batch after the
        first shifted) moved no logit the first batch's sample could see."""
        real, calls = dc.cached_logits, []

        def later_batches_shifted(*args):
            calls.append(1)
            return real(*args) + (1e-2 if len(calls) > 1 else 0.0)
        dc.cached_logits = later_batches_shifted
        try:
            out, err = self.run_pass("--verify-records", "1",
                                     out="late.sds", code=1)
        finally:
            dc.cached_logits = real
        self.assertGreater(len(calls), 2)  # several batches ran
        self.assertIn("moved the logits by 0.01", err)
        self.assertFalse(os.path.exists(out))
        # And the sidecar counts both samples.
        out, _ = self.run_pass("--verify-records", "1", out="both.sds")
        with open(out + ".distill.json", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["cache_check"]["records"], 2)

    def test_logits_that_are_not_finite_are_refused_by_the_pass_itself(self):
        """A NaN the cache check does not sample (a middle batch) is the
        teacher pass's own refusal, by name — not the writer's ValueError
        over the probabilities it would have made."""
        real, calls = dc.cached_logits, []

        def middle_batch_poisoned(*args):
            calls.append(1)
            logits = real(*args)
            if len(calls) == 2:
                logits[0, 1, 2] = float("nan")
            return logits
        dc.cached_logits = middle_batch_poisoned
        try:
            out, err = self.run_pass("--verify-records", "1",
                                     out="nan-middle.sds", code=1)
        finally:
            dc.cached_logits = real
        self.assertEqual(len(calls), 3)  # the batch after it was under way
        self.assertIn("the teacher's logits are not finite", err)
        self.assertNotIn("cache check", err)
        self.assertFalse(os.path.exists(out))

    def test_a_refusal_is_the_first_batchs_that_has_one(self):
        """A batch's rows are cut while the next batch's logits are
        computed, and its refusal still comes before anything the next
        batch would be refused for: here the last batch but one holds a
        NaN, and the last one fails its cache check, or its forward."""
        real, calls = dc.cached_logits, []

        def counted(*args):
            calls.append(1)
            return real(*args)

        def two_faults(*args):
            calls.append(1)
            if len(calls) == batches and raises:
                raise RuntimeError("out of memory")
            logits = real(*args)
            if len(calls) == batches - 1:
                logits[0, 1, 2] = float("nan")
            return logits + (1e-2 if len(calls) == batches else 0.0)
        try:
            dc.cached_logits = counted
            self.run_pass("--verify-records", "1", out="counted.sds")
            batches = len(calls)
            self.assertGreater(batches, 2)
            dc.cached_logits = two_faults
            for raises in (False, True):
                with self.subTest(the_last_forward_raises=raises):
                    calls.clear()
                    out, err = self.run_pass("--verify-records", "1",
                                             out="two-faults.sds", code=1)
                    self.assertEqual(len(calls), batches)
                    self.assertIn("the teacher's logits are not finite", err)
                    self.assertNotIn("moved the logits", err)
                    self.assertFalse(os.path.exists(out))
        finally:
            dc.cached_logits = real

    def test_a_corpus_of_another_tokenizer_is_refused(self):
        """--sds: a corpus that names its tokenizer names the teacher's,
        and no corpus names one no section can be built for (Qwen2.5's, or
        here one with a template): one that names any is another's there."""
        own = dc.teacher_tokenizer_hash(self.model)
        unnamed = self.templated("no-section")
        self.assertTrue(own)
        self.assertEqual(dc.teacher_tokenizer_hash(unnamed), 0)
        records, _ = em.text_corpus_records(
            os.path.join(self.model, "tokenizer.json"), self.text, S, 320)
        named = os.path.join(self.tmp, "named.sds")
        for teacher, name, code in (
                (self.model, own ^ 0x5A5A, 1), (self.model, own, 0),
                (self.model, 0, 0), (unnamed, own, 1), (unnamed, 0, 0)):
            with self.subTest(teacher=os.path.basename(teacher), name=name):
                with contextlib.redirect_stdout(io.StringIO()):
                    em.export_token_sds(records, named, tokenizer_hash=name)
                _, err = self.run_pass("--teacher", teacher, code=code,
                                       source=["--sds", named],
                                       out="named-out.sds")
                if code:
                    self.assertIn("names another tokenizer", err)

    def templated(self, name):
        """A copy of the teacher whose tokenizer puts a token before and
        after every text it encodes, as a BOS / EOS template does."""
        from tokenizers import Tokenizer, processors
        out = os.path.join(self.tmp, name)
        shutil.copytree(self.model, out, dirs_exist_ok=True)
        path = os.path.join(out, "tokenizer.json")
        tok = Tokenizer.from_file(path)
        mark = tok.id_to_token(7)
        tok.post_processor = processors.TemplateProcessing(
            single=f"{mark} $A {mark}", special_tokens=[(mark, 7)])
        tok.save(path)
        return out

    def test_a_template_opens_the_context_and_enters_no_record(self):
        """The records are the text's own ids — what --text-corpus says and
        the device's ingest does — and the context keeps the BOS its
        teacher's documents open with, without the EOS that would close it
        before every record."""
        teacher = self.templated("templated")
        tok, _ = dc.encoder(teacher)
        plain, _ = dc.encoder(self.model)
        with open(self.context, encoding="utf-8") as f:
            text = f.read()
        ids = plain.encode(text).ids
        self.assertEqual(tok.encode(text).ids, [7, *ids, 7])
        self.assertEqual(dc.opening_ids(tok, text), [7, *ids])
        self.assertEqual(dc.opening_ids(plain, text), ids)
        self.assertEqual(dc.opening_ids(tok, ""), [])
        want, _ = self.run_pass(out="plain-template.sds")
        got, _ = self.run_pass("--teacher", teacher, out="templated.sds")
        np.testing.assert_array_equal(fx.Corpus(np, got).tokens,
                                      fx.Corpus(np, want).tokens)
        np.testing.assert_array_equal(
            fr.load_records(teacher, self.text, S),
            fr.load_records(self.model, self.text, S))
        with open(got + dc.SIDECAR, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["context"]["tokens"], len(ids) + 1)

    def test_the_sidecar_says_what_is_stored_beside_the_configs_word(self):
        """SmolLM-135M's config says bfloat16 over F32 tensors."""
        teacher = os.path.join(self.tmp, "says-bfloat16")
        shutil.copytree(self.model, teacher, dirs_exist_ok=True)
        path = os.path.join(teacher, "config.json")
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
        config["dtype"] = "bfloat16"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f)
        out, _ = self.run_pass("--teacher", teacher, out="says.sds")
        with open(out + dc.SIDECAR, encoding="utf-8") as f:
            teacher = json.load(f)["teacher"]
        self.assertEqual((teacher["stored_dtypes"], teacher["config_dtype"],
                          teacher["run_dtypes"]),
                         (["F32"], "bfloat16", ["float32"]))

    def test_a_corpus_never_stands_beside_anothers_sidecar(self):
        """A refused pass leaves the corpus and the sidecar that stood; one
        stopped after the corpus is in place, while it hashes or writes the
        sidecar, leaves the new corpus with none."""
        def files(out):
            found = []
            for path in (out, out + dc.SIDECAR):
                found.append(None)
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        found[-1] = f.read()
            return found
        out, _ = self.run_pass(out="pair.sds")
        first = files(out)
        self.assertNotIn(None, first)
        real = dc.cached_logits
        dc.cached_logits = lambda *args: real(*args) * float("nan")
        try:
            self.run_pass("--k", "3", out="pair.sds", code=1)
        finally:
            dc.cached_logits = real
        self.assertEqual(files(out), first)

        standing = []  # the sidecar's name at the instant of the stop

        def stopped(*args, **kwargs):
            standing.append(files(out)[1])
            raise KeyboardInterrupt
        for module, name in ((dc, "sha256_file"), (dc.json, "dump")):
            with self.subTest(stopped_in=name):
                real = getattr(module, name)
                setattr(module, name, stopped)
                try:
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_pass("--k", "3", out="pair.sds")
                finally:
                    setattr(module, name, real)
                corpus, sidecar = files(out)
                self.assertNotEqual(corpus, first[0])
                self.assertIsNone(sidecar)
                self.assertFalse(os.path.exists(out + dc.SIDECAR + ".tmp"))
                self.run_pass(out="pair.sds")  # the pair again
                self.assertEqual(files(out)[0], first[0])
                self.assertIsNotNone(files(out)[1])
        self.assertEqual(standing, [None, None])  # nor half of one

    def test_out_may_not_replace_what_the_pass_reads(self):
        sds = os.path.join(self.tmp, "reads.sds")
        records, _ = em.text_corpus_records(
            os.path.join(self.model, "tokenizer.json"), self.text, S, 320)
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(records, sds)
        link = os.path.join(self.tmp, "link.sds")
        os.symlink(sds, link)
        context = os.path.join(self.tmp, "noted.sds" + dc.SIDECAR)
        shutil.copy(self.context, context)
        from_sds = ["--sds", sds]
        for out, source, extra, read in (
                (sds, from_sds, (), sds), (link, from_sds, (), sds),
                (self.text, None, (), self.text),
                (self.context, None, (), self.context),
                (os.path.join(self.model, "config.json"), None, (),
                 os.path.join(self.model, "config.json")),
                # ... and the sidecar is written too
                (context[:-len(dc.SIDECAR)], None, ("--context", context),
                 context)):
            with self.subTest(out=os.path.basename(out)):
                with open(read, "rb") as f:
                    before = f.read()
                _, err = self.run_pass(*extra, out=out, source=source, code=2)
                self.assertIn("which the pass reads", err)
                with open(read, "rb") as f:
                    self.assertEqual(f.read(), before)

    def test_a_nan_on_the_uncached_path_is_refused(self):
        # The cache check compares the uncached pass with the cached one,
        # and only the cached logits go on to the corpus (whose own finite
        # check would catch a NaN there). A NaN on the uncached path alone
        # once passed: Python's max(delta, nan) is delta.
        real = dc.uncached_logits

        def poisoned(*args):
            logits = real(*args)
            logits[0, 3, 7] = float("nan")
            return logits
        dc.uncached_logits = poisoned
        try:
            out, err = self.run_pass(out="nan-uncached.sds", code=1)
        finally:
            dc.uncached_logits = real
        self.assertIn("cache check are not finite (NaN)", err)
        self.assertFalse(os.path.exists(out))
        self.assertFalse(os.path.exists(out + ".distill.json"))

    def test_the_corpus_is_byte_identical_to_the_merged_pass(self):
        # The vectorized, streaming pass writes the bytes the merged one
        # wrote (every batch held in RAM in float64, one export at the
        # end), with a batch that does not divide the record count.
        n = fr.load_records(self.model, self.text, S).shape[0]
        batch = next(b for b in (3, 4, 5, 7) if n % b)
        want = os.path.join(self.tmp, "merged-pass.sds")
        self.assertEqual(reference_corpus(self.model, self.context,
                                          self.text, want, K, T, batch), n)
        got, _ = self.run_pass("--batch", str(batch), out="streamed.sds")
        with open(want, "rb") as a, open(got, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_the_post_processing_is_byte_identical_to_the_merged_one(self):
        # sparse_teacher against the merged implementation, every array's
        # bytes and dtype, alone and over a pool of threads: random logits;
        # coarse logits whose k-th and (k + 1)-th probabilities tie in most
        # rows (the row-by-row rule); a small T whose probabilities
        # underflow to exact zeros past the top few (ties among zeros at
        # the boundary); k = 1 and k = V; and more rows than one row block,
        # not a multiple of it.
        rng = np.random.default_rng(23)
        n, v = dc.ROW_BLOCK * 16 + 37, 700
        fine = (rng.standard_normal((n, v)) * 3).astype(np.float32)
        coarse = np.round(rng.standard_normal((n, v)) * 2).astype(np.float32)
        tied_rows = 0
        pool = concurrent.futures.ThreadPoolExecutor(dc.ROW_WORKERS)
        self.addCleanup(pool.shutdown)
        for name, logits, t, ks in (
                ("fine", fine, 1.0, (1, 32, v)),
                ("coarse", coarse, 1.0, (1, 5, 32, 256)),
                ("underflow", fine, 0.002, (32, 256))):
            for k in ks:
                with self.subTest(logits=name, k=k):
                    want = reference_sparse_teacher(logits, t, k)
                    for executor in (None, pool):
                        got = dc.sparse_teacher(np, logits, t, k,
                                                pool=executor)
                        for a, b in zip(got, want):
                            self.assertEqual(a.dtype, b.dtype)
                            self.assertEqual(a.shape, b.shape)
                            self.assertEqual(a.tobytes(), b.tobytes())
                    if k < v:
                        p = np.sort(want[1], axis=1)
                        z = np.asarray(logits, np.float64) / t
                        e = np.exp(z - z.max(axis=1, keepdims=True))
                        q = np.sort(e / e.sum(axis=1, keepdims=True), 1)
                        tied_rows += int((q[:, -k - 1] == p[:, 0]).sum())
        self.assertGreater(tied_rows, n)  # the tie rule ran, many times

    def test_the_streamed_writer_writes_export_token_sds_bytes(self):
        rng = np.random.default_rng(29)
        n, s, k = 11, 5, 4
        records = rng.integers(0, 90, (n, s + 1))
        ids = np.argsort(rng.random((n, s, 90)), axis=-1)[..., :k]
        w = rng.dirichlet(np.ones(k + 1), (n, s))
        w[0, 0, 1] = w[0, 0, 0]  # a tie the writer orders by id
        w /= w.sum(axis=-1, keepdims=True)
        probs, rest = w[..., :k], w[..., k]
        want = os.path.join(self.tmp, "oneshot.sds")
        got = os.path.join(self.tmp, "blocks.sds")
        sizes = (1, 4, 6)

        def blocks(i=ids, p=probs, r=rest, cut=sizes):
            at = 0
            for b in cut:
                yield i[at:at + b], p[at:at + b], r[at:at + b]
                at += b
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(records, want, tokenizer_hash=5,
                                soft=(ids, probs, rest, 0.7))
            em.export_token_sds_soft_blocks(records, got, k, 0.7, blocks(),
                                            tokenizer_hash=5)
        with open(want, "rb") as a, open(got, "rb") as b:
            self.assertEqual(a.read(), b.read())
        # A refusal names the record's index in the corpus, not the block's,
        # and whatever fails leaves the destination as it was.
        bad = probs.copy()
        bad[7, 2, 0] = 1.5

        def twice(a):  # one block more records than the corpus holds
            return np.concatenate([a, a])
        with open(got, "rb") as f:
            written = f.read()
        for kwargs, says in (
                ({"p": bad}, "record 7 position 2"),
                ({"cut": (1, 4)}, "cover 5 of 11"),
                ({"i": twice(ids), "p": twice(probs), "r": twice(rest),
                  "cut": (5, 12)}, "a soft block of 12 records at record 5"),
                ({"i": ids[..., :3], "p": probs[..., :3]}, "k 3 in a corpus "
                                                           "of k 4")):
            with self.subTest(says=says), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(ValueError, says):
                em.export_token_sds_soft_blocks(records, got, k, 0.7,
                                                blocks(**kwargs))
            with open(got, "rb") as f:
                self.assertEqual(f.read(), written)
            self.assertFalse(os.path.exists(got + ".tmp"))

        def failing():
            yield ids[:1], probs[:1], rest[:1]
            raise dc.DistillError("the teacher failed")
        with self.assertRaisesRegex(dc.DistillError, "teacher failed"), \
                contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds_soft_blocks(records, got, k, 0.7, failing())
        with open(got, "rb") as f:
            self.assertEqual(f.read(), written)


if __name__ == "__main__":
    unittest.main()
