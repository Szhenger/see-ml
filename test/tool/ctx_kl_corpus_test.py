#!/usr/bin/env python3
"""SDS v4 — the soft-labelled token corpus of context distillation — on the
Python plane (docs/formats.md, "The sparse teacher (v4)"; the staged block
and the eval tail, docs/formats.md and docs/runtime.md):

  * export_model.export_token_sds(..., soft=) writes it, canonically, and
    refuses what the readers refuse; the oracle's Corpus reads it back;
  * the reader's header and validity rules, each refusal naming its record
    and position;
  * the teacher block stays with its record through the split, the
    held-out split and the shuffle; Executor.stage lays it into the label
    slot (labels, ids, probs, rest);
  * the feeder contract's soft rules; the kCtxKl eval tail on a ragged
    final batch.

Run: python3 -m unittest discover -s test/tool -p '*_test.py'
"""

import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import frontier_exec as fx  # noqa: E402
from seeml import formats  # noqa: E402

try:
    import numpy as np
    import export_model as em
except ImportError:  # the stdlib tier
    np = None

S, K, VOCAB, T = 4, 3, 11, 1.5


def teacher(n, s=S, k=K, classes=VOCAB, seed=0):
    """A valid soft block, its slots NOT in canonical order."""
    rng = np.random.default_rng(seed)
    ids = np.stack([[rng.permutation(classes)[:k] for _ in range(s)]
                    for _ in range(n)]).astype(np.int32)
    raw = rng.random((n, s, k + 1)) + 0.05
    raw /= raw.sum(axis=-1, keepdims=True)
    return ids, raw[..., :k], raw[..., k]


def records(n, s=S, seed=1, high=VOCAB):
    """Token records below `high`: below a head's class count when a plan's
    head is narrower than the table, which bounds the tokens too."""
    return np.random.default_rng(seed).integers(0, high, (n, s + 1))


def token_plan(k=K, batch_records=2, soft=True, version=None, ops=(),
               classes=VOCAB, t=T, **header):
    """A token plan header (no compute but `ops`): batch = B*S rows, the
    label slot the teacher block's size at k; an embedding of VOCAB rows
    bounds the ids."""
    from frontier_exec_test import assemble
    n = batch_records * S
    label = n * (8 + 8 * k) if soft else 4 * n
    word = fx.f32_bits(t * t) << 32 | fx.f32_bits(t)
    loss, q, label_ref = 0, 64, 64 + 4 * n * classes
    embed = (41, 0, (label_ref + label, fx.NULL_REF, fx.NULL_REF,
                     fx.NULL_REF), (n, VOCAB << 32 | 4, 0))
    eval_ops = list(ops) or [(59, 0, (fx.NULL_REF, label_ref, loss, q),
                              (n << 32 | classes, word, k))]
    if not soft:  # class labels come with the loss that bounds them
        eval_ops = [(11, 0, (fx.NULL_REF, label_ref, loss, q), (n, classes, 0))]
    size = label_ref + label + 4 * n  # the input slot last
    fields = dict(input_kind=1, seq_len=S, batch=n, input_floats=n,
                  input_ref=label_ref + label, loss_ref=loss,
                  label_kind=fx.LABEL_KIND_SOFT_TEACHER if soft else 1,
                  label_ref=label_ref, label_bytes=label)
    fields.update(header)
    # A plan that stages the block trains on it too (the executor
    # contract): the train program carries the eval program's ctx_kl.
    blob = assemble(size, train=eval_ops[:1] if soft else [],
                    programs={"eval": eval_ops, "merge": [embed]}, **fields)
    if version is not None:
        blob[4:8] = struct.pack("<I", version)
    return fx.Plan(blob)


@unittest.skipIf(np is None, "NumPy not installed")
class SoftCorpus(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="seeml-sds4-")
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def write(self, recs, soft, name="soft.sds", **kw):
        path = os.path.join(self.dir, name)
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(recs, path, soft=soft, **kw)
        return path

    def test_the_writer_and_the_oracle_round_trip(self):
        recs, (ids, probs, rest) = records(5), teacher(5)
        path = self.write(recs, (ids, probs, rest, T), tokenizer_hash=7)
        with open(path, "rb") as f:
            raw = f.read()
        head = formats.SDS_HEADER.unpack_from(raw)
        tail = formats.SDS_HEADER_V3_TAIL.unpack_from(raw, 40)
        self.assertEqual(head[1], 4)
        self.assertEqual(tail, (7, formats.SDS_FLAG_SOFT_LABELS, K,
                                fx.f32_bits(T)))
        self.assertEqual(len(raw), 64 + 5 * (4 * (S + 1) +
                                             formats.sds_soft_bytes(S, K)))
        c = fx.Corpus(np, path)
        self.assertEqual((c.soft_k, c.soft_temperature_bits, c.tokenizer_hash),
                         (K, fx.f32_bits(T), 7))
        np.testing.assert_array_equal(c.tokens, recs)
        np.testing.assert_array_equal(c.soft_rest, rest.astype("<f4"))
        # Canonical: probability descending, ties by ascending id — and the
        # same (id, probability) pairs as were given.
        p = c.soft_probs
        self.assertTrue((p[..., :-1] >= p[..., 1:]).all())
        for r, s in np.ndindex(5, S):
            self.assertEqual(
                sorted(zip(c.soft_ids[r, s].tolist(), p[r, s].tolist())),
                sorted(zip(ids[r, s].tolist(),
                           probs[r, s].astype("<f4").tolist())))
        # Ties fall to the lower id.
        tie_ids = np.array([[[5, 2, 9]] * S])
        tie = (tie_ids, np.full((1, S, 3), 0.25), np.full((1, S), 0.25), T)
        c = fx.Corpus(np, self.write(records(1), tie, "tie.sds"))
        self.assertEqual(c.soft_ids[0, 0].tolist(), [2, 5, 9])
        # Without soft labels the writer's bytes are what they were.
        plain = self.write(recs, None, "plain.sds")
        with open(plain, "rb") as f:
            self.assertEqual(struct.unpack_from("<I", f.read(), 4)[0], 2)

    def test_the_writer_refuses_what_the_readers_refuse(self):
        recs, (ids, probs, rest) = records(2), teacher(2)
        bad_sum = rest.copy()
        bad_sum[1, 2] += 1e-4
        dup = ids.copy()
        dup[0, 1, 1] = dup[0, 1, 0]
        neg = ids.copy()
        neg[1, 0, 2] = -1
        nan_p = probs.copy()
        nan_p[0, 3, 0] = np.nan
        big_p = probs.copy()
        big_p[0, 0, 0] = 1.5
        neg_r = rest.copy()
        neg_r[1, 1] = -0.25
        # Breaks that keep the sum at 1: only the range rules refuse them.
        over_p, under_r = probs.copy(), rest.copy()
        over_p[1, 3], under_r[0, 2] = (1.25, -0.125, -0.125), -0.25
        over_r = rest.copy()
        over_r[1, 3] = 0.0
        under_p = probs.copy()
        under_p[0, 2] = (0.5, 0.5, 0.25)
        cases = (
            (dict(soft=(ids, probs, rest, T), mask=np.ones((2, S))),
             "no loss mask"),
            (dict(soft=(ids[:, :, :0], probs[:, :, :0], rest, T)), "soft k 0"),
            (dict(soft=(ids[:1], probs, rest, T)), "must be ids"),
            (dict(soft=(ids, probs, rest, 0.0)), "temperature"),
            (dict(soft=(ids, probs, rest, float("nan"))), "temperature"),
            (dict(soft=(ids, probs, rest, 1e4)), "temperature"),
            (dict(soft=(ids * 1.0, probs, rest, T)), "integers"),
            (dict(soft=(neg, probs, rest, T)), "record 1 position 0: a soft id"),
            (dict(soft=(dup, probs, rest, T)), "record 0 position 1: the soft "
                                               "ids repeat"),
            (dict(soft=(ids, nan_p, rest, T)), "record 0 position 3: a soft "
                                               "probability"),
            (dict(soft=(ids, big_p, rest, T)), "record 0 position 0"),
            (dict(soft=(ids, probs, neg_r, T)), "record 1 position 1: the rest"),
            (dict(soft=(ids, over_p, over_r, T)),
             "record 1 position 3: a soft probability"),
            (dict(soft=(ids, under_p, under_r, T)),
             "record 0 position 2: the rest mass"),
            (dict(soft=(ids, probs, bad_sum, T)), "record 1 position 2: the "
                                                  "soft probabilities"))
        for kw, says in cases:
            with self.subTest(says=says), \
                    self.assertRaisesRegex(ValueError, says):
                self.write(recs, **kw)
        wide = 257
        self.assertRaisesRegex(
            ValueError, "soft k 257", self.write, records(1),
            (np.zeros((1, S, wide), int), np.zeros((1, S, wide)),
             np.ones((1, S)), T))

    def corrupt(self, mutate):
        """A valid v4 file with `mutate(bytearray)` applied, read back."""
        path = self.write(records(3), (*teacher(3), T))
        with open(path, "rb") as f:
            raw = bytearray(f.read())
        mutate(raw)
        with open(path, "wb") as f:
            f.write(raw)
        return fx.Corpus(np, path)

    def test_the_reader_refuses_a_header_the_device_refuses(self):
        """Dataset::LoadFromFile's rules on the first 40 bytes, in its words
        (a review of 2026-12-17: a label_dim of 7 and a corpus of no record
        were read). Every kind of corpus goes through them."""
        at = dict(zip(formats.SDS_HEADER.names, range(7)))

        def altered(**words):
            def mutate(raw):
                head = list(formats.SDS_HEADER.unpack_from(raw))
                for name, value in words.items():
                    head[at[name]] = value
                formats.SDS_HEADER.struct.pack_into(raw, 0, *head)
            return mutate
        for words, says in (
                (dict(label_dim=7), r"label_kind 1, label_dim 0"),
                (dict(num_samples=0), "empty dataset"),
                (dict(input_dim=0), "empty dataset"),
                (dict(input_kind=2), "")):
            with self.subTest(**words), \
                    self.assertRaisesRegex(fx.PlanError, says):
                self.corrupt(altered(**words))
        plain = os.path.join(self.dir, "rows.sds")
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_sds(np.zeros((4, 3), "<f4"), np.zeros(4, "<i4"), plain)
        with open(plain, "rb") as f:
            good = f.read()
        for words, says in ((dict(num_samples=0), "empty dataset"),
                            (dict(input_kind=2), "unknown input kind"),
                            (dict(label_kind=2, label_dim=0),
                             "label dim out of range")):
            raw = bytearray(good)
            altered(**words)(raw)
            with open(plain, "wb") as f:
                f.write(raw)
            with self.subTest(**words), \
                    self.assertRaisesRegex(fx.PlanError, says):
                fx.Corpus(np, plain)

    def test_the_reader_refuses_every_invalid_file(self):
        rec = 4 * (S + 1) + formats.sds_soft_bytes(S, K)

        def word(at, fmt, value):
            return lambda raw: struct.pack_into(fmt, raw, at, value)

        def slot(r, s, part, j=0):
            """Byte offset of record r's position s in block `part`."""
            base = 64 + r * rec + 4 * (S + 1)
            return base + {"ids": 4 * (s * K + j),
                           "probs": 4 * S * K + 4 * (s * K + j),
                           "rest": 8 * S * K + 4 * s}[part]

        def put(r, s, probs, rest):
            """A position whose values still sum to 1: only a range rule
            can refuse it."""
            def mutate(raw):
                struct.pack_into(f"<{K}f", raw, slot(r, s, "probs"), *probs)
                struct.pack_into("<f", raw, slot(r, s, "rest"), rest)
            return mutate

        def copy_id(raw):
            raw[slot(2, 1, "ids", 1):slot(2, 1, "ids", 1) + 4] = \
                raw[slot(2, 1, "ids"):slot(2, 1, "ids") + 4]
        cases = (
            (word(48, "<I", 0), "carries soft labels"),
            (word(48, "<I", 3), "no loss mask"),
            (word(48, "<I", 6), "unknown SDS flags"),
            (word(52, "<I", 0), "soft_k 0"),
            (word(52, "<I", 257), "soft_k 257"),
            (word(56, "<I", fx.f32_bits(float("nan"))), "soft temperature"),
            (word(56, "<I", fx.f32_bits(1e4)), "soft temperature"),
            (word(60, "<I", 1), "soft temperature"),
            (word(24, "<I", 0), "token records"),
            (word(4, "<I", 5), "not an SDS v1-v4"),
            (word(slot(1, 2, "ids"), "<i", -3),
             "record 1 position 2: a soft id is negative"),
            (copy_id, "record 2 position 1: the soft ids repeat"),
            (word(slot(0, 3, "probs"), "<f", float("inf")),
             "record 0 position 3: a soft probability"),
            (word(slot(0, 0, "probs", 2), "<f", -0.0), "record 0 position 0: "
                                                       "the soft probabilities"),
            (word(slot(2, 3, "rest"), "<f", float("nan")),
             "record 2 position 3: the rest mass"),
            (word(slot(1, 0, "rest"), "<f", 1.5), "record 1 position 0"),
            (put(1, 3, (1.25, -0.125, -0.125), 0.0),
             "record 1 position 3: a soft probability"),
            (put(2, 2, (0.5, 0.5, 0.25), -0.25),
             "record 2 position 2: the rest mass"),
            (lambda raw: raw.extend(b"\0"), "trailing byte"))
        for mutate, says in cases:
            with self.subTest(says=says), \
                    self.assertRaisesRegex(fx.PlanError, says):
                self.corrupt(mutate)
        # The v3 rule stands: there, both reserved words stay zero.
        path = os.path.join(self.dir, "v3.sds")
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(records(2), path, tokenizer_hash=3)
        with open(path, "r+b") as f:
            f.seek(52)
            f.write(struct.pack("<I", 2))
        with self.assertRaisesRegex(fx.PlanError, "reserved SDS header"):
            fx.Corpus(np, path)

    def paired(self, n=10):
        """Record r: every token r, every rest (r + 1) / (n + 2)."""
        recs = np.repeat(np.arange(n)[:, None], S + 1, axis=1)
        ids, _, _ = teacher(n)
        rest = np.repeat(((np.arange(n) + 1.0) / (n + 2))[:, None], S, 1)
        probs = np.repeat(((1.0 - rest) / K)[..., None], K, axis=-1)
        return fx.Corpus(np, self.write(recs, (ids, probs, rest, T)))

    def assert_paired(self, corpus, n=10):
        self.assertEqual(corpus.soft_rest.shape[0], corpus.num_samples)
        for r in range(corpus.num_samples):
            self.assertAlmostEqual(float(corpus.soft_rest[r, 0]),
                                   (corpus.tokens[r, 0] + 1.0) / (n + 2),
                                   places=6)

    def test_the_block_stays_with_its_record(self):
        corpus = self.paired()
        train, val = corpus.split_validation(0.3)
        self.assert_paired(train)
        self.assert_paired(val)
        train, held = corpus.split_held_out([1, 4, 8], 99)
        self.assert_paired(train)
        self.assert_paired(held)
        plan = token_plan()
        ex = fx.Executor(plan, fx.NumpyBackend("float64"))
        train.enable_shuffle(5)
        n = plan.batch
        for _ in range(6):  # across an epoch boundary of the shuffle
            ex.stage(train.batch(plan))
            slot = ex.mem.export()[plan.label_ref:plan.label_ref +
                                   plan.label_bytes]
            labels = np.frombuffer(slot, "<i4", n)
            rest = np.frombuffer(slot, "<f4", n, 4 * n * (1 + 2 * K))
            np.testing.assert_allclose(rest, (labels + 1.0) / 12, rtol=1e-6)

    def test_stage_lays_out_the_label_slot(self):
        corpus = self.paired()
        plan = token_plan()
        ex = fx.Executor(plan, fx.NumpyBackend("float64"))
        corpus.check(plan)
        ex.stage(corpus.batch(plan))
        slot = bytes(ex.mem.export()[plan.label_ref:plan.label_ref +
                                     plan.label_bytes])
        n = plan.batch
        want = (corpus.tokens[:2, 1:].astype("<i4").tobytes() +
                corpus.soft_ids[:2].reshape(n, K).tobytes() +
                corpus.soft_probs[:2].reshape(n, K).tobytes() +
                corpus.soft_rest[:2].reshape(n).tobytes())
        self.assertEqual(slot, want)
        with self.assertRaisesRegex(fx.PlanError, "label_kind 3"):
            fx.Executor(token_plan(soft=False), fx.NumpyBackend()).stage(
                corpus.batch(plan))
        # The pricing stand-in stages a valid block too.
        synthetic = fx.SyntheticCorpus(np, plan)
        ex.stage(synthetic.batch(plan))
        # ... and draws its tokens below the bound the feeder applies: a
        # head of 4 classes over the 11-row table keeps every one below 4.
        narrow = token_plan(classes=4)
        stand_in = fx.SyntheticCorpus(np, narrow)
        drawn = np.concatenate([np.frombuffer(stand_in.batch(narrow)[0], "<i4")
                                for _ in range(8)])
        self.assertLess(int(drawn.max()), 4)

    def test_the_feeder_refuses_what_the_device_refuses(self):
        corpus = self.paired()
        corpus.check(token_plan())
        plain = os.path.join(self.dir, "plain.sds")
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(records(4), plain)
        at_c = (np.tile(np.arange(K), (2, S, 1)),
                np.full((2, S, K), 0.25), np.full((2, S), 0.25), T)
        # The head bounds the tokens too (review 2026-12-16): a token equal
        # to C is out under a plan with no softmax, though the table holds
        # it and every teacher id is below C; at C + 1 the corpus passes.
        token_at_c = fx.Corpus(np, self.write(
            np.array([[0, 1, 2, 3, 4], [3, 2, 1, 0, 1]]),
            (np.tile([[[0, 1, 2]]], (2, S, 1)), np.full((2, S, 3), 0.25),
             np.full((2, S), 0.25), T), "t4.sds"))
        cases = (
            (corpus, token_plan(soft=False), "stages none"),
            (fx.Corpus(np, plain), token_plan(), "does not carry"),
            (corpus, token_plan(k=K + 1), "teacher block \\(k = 3\\)"),
            (corpus, token_plan(t=2.0),
             "distilled at temperature 1.5 and the plan trains at 2"),
            # A2: an id equal to C is out, though the vocabulary holds it
            # (over tokens below C, which bounds them as well).
            (fx.Corpus(np, self.write(records(2, high=4), (
                np.tile([[[0, 1, 4]]], (2, S, 1)), np.full((2, S, 3), 0.25),
                np.full((2, S), 0.25), T), "c4.sds")),
             token_plan(classes=4), "soft teacher id of 4 lies outside"),
            (token_at_c, token_plan(classes=4),
             "token id of 4 lies outside \\[0, 4\\)"),
            (fx.Corpus(np, self.write(records(2), (
                np.tile([[[0, 1, VOCAB]]], (2, S, 1)),
                np.full((2, S, 3), 0.25), np.full((2, S), 0.25), T),
                "v.sds")), token_plan(classes=VOCAB + 5),
             f"soft teacher id of {VOCAB} lies outside"),
            # A3: k = C keeps every class, so the rest must be 0.
            (fx.Corpus(np, self.write(records(2, high=K), at_c, "kc.sds")),
             token_plan(classes=K), "nonzero rest mass"))
        for c, plan, says in cases:
            with self.subTest(says=says), \
                    self.assertRaisesRegex(fx.PlanError, says):
                c.check(plan)
        token_at_c.check(token_plan(classes=5))
        exact = (np.tile(np.arange(K), (2, S, 1)), np.full((2, S, K), 1 / K),
                 np.zeros((2, S)), T)
        fx.Corpus(np, self.write(records(2, high=K), exact, "kc0.sds")).check(
            token_plan(classes=K))

    def test_a_ragged_final_batch_is_scored_by_its_real_rows(self):
        # 5 records, 2 per batch: the third batch wraps one duplicate in.
        # The kCtxKl tail scores the real rows from the stored q and the
        # staged block; the result is the mean over the 5 * S real rows.
        from frontier_exec_test import assemble
        n, classes = 2 * S, VOCAB
        corpus = fx.Corpus(np, self.write(records(5), (*teacher(5), T)))
        word = fx.f32_bits(T * T) << 32 | fx.f32_bits(T)
        logits, loss, q, label_ref = 0, 4 * n * classes, \
            4 * n * classes + 4, 8 * n * classes + 4
        label = n * (8 + 8 * K)
        # Distinct logits per batch row, in the persistent prefix (arena
        # offset 0): a row scored against another row's q, ids or rest
        # classes would show.
        rows = np.random.default_rng(3).standard_normal((n, classes)) * 2
        fwd = (59, 0, (logits, label_ref, loss, q),
               (n << 32 | classes, word, K))
        # (a token plan has a table to bound its ids: here in the merge
        # program, which does not run)
        embed = (41, 0, (label_ref + label, fx.NULL_REF, fx.NULL_REF,
                         fx.NULL_REF), (n, VOCAB << 32 | 4, 0))
        plan = fx.Plan(assemble(label_ref + label + 4 * n, train=[fwd],
                                programs={"eval": [fwd], "merge": [embed]},
            input_kind=1, seq_len=S, batch=n, input_floats=n,
            input_ref=label_ref + label, loss_ref=loss,
            label_kind=fx.LABEL_KIND_SOFT_TEACHER, label_ref=label_ref,
            label_bytes=label, persistent=rows.astype("<f4").tobytes()))
        ex = fx.Executor(plan, fx.NumpyBackend("float64"))
        self.assertEqual(ex._eval_tail()[0], "ctx_kl")
        got = ex.evaluate(corpus)
        # Real row j sits at batch row j % n, under that row's logits.
        x = fx.NumpyBackend("float64")
        z = rows.astype("<f4").astype(np.float64)[np.arange(5 * S) % n]
        _, _, brackets = fx.ctx_kl_forward(
            x, z, corpus.soft_ids.reshape(-1, K),
            corpus.soft_probs.reshape(-1, K), corpus.soft_rest.reshape(-1),
            T, T * T)
        self.assertAlmostEqual(got, T * T * float(brackets.mean()), places=5)


if __name__ == "__main__":
    unittest.main()
