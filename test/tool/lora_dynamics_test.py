"""tool/lora_dynamics.py, held to two outside references: every measure to the
dense matrices it stands for (which the tool never forms), and a real run's
last update to the weights the runner merged and committed. And the runner's
half of it, --keep-checkpoints: the run it records is the run without it.
"""
import contextlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tool"))
import lora_dynamics as ld  # noqa: E402
from seeml import formats  # noqa: E402

BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
COMPILER = os.path.join(BUILD, "seeml-update-compile")
RUNNER = os.path.join(BUILD, "seeml-model-update")
try:
    import numpy as np
except ImportError:
    np = None

STEPS, EVERY, RANK = 8, 2, 4


@unittest.skipIf(np is None, "needs NumPy")
class Measures(unittest.TestCase):
    """Random factors, k = 40, m = 30, r = 5, against the dense product."""

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def factors(self, k=40, m=30, r=5):
        return (self.rng.standard_normal((k, r)),
                self.rng.standard_normal((r, m)))

    def test_each_measure_is_the_dense_matrixs(self):
        one, other, s, t = self.factors(), self.factors(), 2.0, 0.5
        d, e = s * one[0] @ one[1], t * other[0] @ other[1]
        sigma = ld.singular_values(np, *one, s)
        np.testing.assert_allclose(
            sigma, np.linalg.svd(d, compute_uv=False)[:5], rtol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(sigma), np.linalg.norm(d),
                               delta=1e-11)
        self.assertAlmostEqual(ld.inner(np, one, other, s, t), (d * e).sum(),
                               delta=1e-11)
        e = s * other[0] @ other[1]
        self.assertAlmostEqual(ld.distance(np, one, other, s),
                               np.linalg.norm(d - e), delta=1e-11)
        # The overlap, from the projectors onto the two spaces.
        for x, y in ((one[0], other[0]), (one[1].T, other[1].T)):
            p, q = (z @ np.linalg.pinv(z) for z in (x, y))
            self.assertAlmostEqual(ld.overlap(np, x, y), np.trace(p @ q) / 5,
                                   delta=1e-12)

    def test_a_change_of_basis_changes_nothing(self):
        # A M and M^-1 B are the same model: no number may tell them apart.
        one, other = self.factors(), self.factors()
        m = self.rng.standard_normal((5, 5)) + 3.0 * np.eye(5)
        same = one[0] @ m, np.linalg.solve(m, one[1])
        np.testing.assert_allclose(ld.singular_values(np, *same),
                                   ld.singular_values(np, *one), rtol=1e-11)
        self.assertAlmostEqual(ld.inner(np, same, other, 1.0, 1.0),
                               ld.inner(np, one, other, 1.0, 1.0), delta=1e-10)
        self.assertAlmostEqual(ld.overlap(np, same[0], other[0]),
                               ld.overlap(np, one[0], other[0]), delta=1e-12)
        self.assertLess(ld.distance(np, same, one, 1.0), 1e-11)

    def test_the_effective_rank_counts_directions(self):
        for sigma, want in (([3.0, 0.0, 0.0], 1.0), ([2.0, 2.0, 2.0], 3.0),
                            ([0.0, 0.0, 0.0], 0.0)):
            self.assertAlmostEqual(ld.effective_rank(np, np.array(sigma)),
                                   want, delta=1e-12)
        # Of the energy, sigma^2: 2 and 1 hold it 4 to 1, and the entropy of
        # (0.8, 0.2) is that of 0.8^-0.8 * 0.2^-0.2 equal directions.
        self.assertAlmostEqual(ld.effective_rank(np, np.array([2.0, 1.0])),
                               0.8 ** -0.8 * 0.2 ** -0.2, delta=1e-12)

    def test_the_overlap_runs_from_chance_to_one(self):
        eye = np.eye(40)
        self.assertAlmostEqual(ld.overlap(np, eye[:, :5], eye[:, 5:10]), 0.0)
        self.assertAlmostEqual(ld.overlap(np, eye[:, :5], -2 * eye[:, :5]),
                               1.0)
        self.assertIsNone(ld.overlap(np, eye[:, :5], np.zeros((40, 5))))
        seen = [ld.overlap(np, self.factors()[0], self.factors()[0])
                for _ in range(300)]
        self.assertAlmostEqual(np.mean(seen), 5 / 40, delta=0.01)

    def test_the_overlap_counts_only_directions_the_factors_have(self):
        # One non-zero row each: a factor of rank one among r rows. A QR
        # basis would fill the other r - 1 columns with directions of its
        # own choosing and count those.
        b = np.zeros((3, 8, 576), np.float32)
        b[0, 0, 5] = b[1, 3, 9] = 1.0
        b[2, 6, 5] = -0.25
        self.assertAlmostEqual(ld.overlap(np, b[0].T, b[1].T), 0.0)
        self.assertAlmostEqual(ld.overlap(np, b[0].T, b[2].T), 1.0)
        # One direction inside a full space is wholly in it.
        a = self.factors()[0]
        self.assertAlmostEqual(ld.overlap(np, a, a @ np.ones((5, 1))), 1.0)

    def test_a_small_step_keeps_its_digits(self):
        # Two updates 1e-9 apart: their distance is not the difference of
        # two products that agree to nine digits.
        a, b = self.factors()
        c = self.factors()[1]
        got = ld.distance(np, (a, b + 1e-9 * c), (a, b), 2.0)
        want = 2.0 * np.linalg.norm(a @ ((b + 1e-9 * c) - b))
        self.assertAlmostEqual(got / want, 1.0, delta=1e-12)

    def test_the_kept_steps_are_numbers(self):
        with tempfile.TemporaryDirectory(prefix="seeml-steps-[1]-") as d:
            run = os.path.join(d, "run")  # a name with glob's own characters
            for name in ("run", "run.step-100", "run.step-20", "run.step-3",
                         "run.step-20.tmp.5.0", "run.step-", "run.step-x",
                         "other.step-7"):
                with open(os.path.join(d, name), "wb"):
                    pass
            self.assertEqual(list(ld.kept_steps(run)), [3, 20, 100])



def smf_weights(path):
    """{name: float32 [dims]} of an SMF file's constants (docs/formats.md)."""
    with open(path, "rb") as f:
        raw = f.read()
    at = 0

    def take(layout):
        nonlocal at
        values = struct.unpack_from("<" + layout, raw, at)
        at += struct.calcsize("<" + layout)
        return values

    def text():
        nonlocal at
        n, = take("H")
        at += n
        return raw[at - n:at].decode("utf-8")
    magic, version, tensors, _ = take("4I")
    assert magic == formats.SMF_MAGIC
    text(), text(), take("Q" if version < 7 else "3Q")
    out = {}
    for _ in range(tensors):
        name, (rank, flags) = text(), take("2B")
        dims, (offset, size) = take(f"{rank}q"), take("2Q")
        if flags & 1:
            out[name] = np.frombuffer(raw, "<f4", size // 4, offset).reshape(
                dims)
    return out


@unittest.skipUnless(np is not None and os.path.isfile(COMPILER) and
                     os.path.isfile(RUNNER),
                     "needs NumPy and the built compiler and runner")
class Trajectory(unittest.TestCase):
    """A tiny decoder's eight steps under a cosine schedule, kept every two."""

    @classmethod
    def setUpClass(cls):
        import export_model as em
        cls.dir = tempfile.mkdtemp(prefix="seeml-dynamics-")
        with contextlib.redirect_stdout(io.StringIO()):
            em._demo_decoder(cls.dir, vocab=40, dim=24, heads=4, seq=6,
                             blocks_n=2, samples=96, seed=3)
        cls.model = os.path.join(cls.dir, "decoder.smf")
        cls.package = cls.compile("pkg", RANK)
        cls.train("plain", 5)
        cls.train("one", 5, "--keep-checkpoints")
        cls.train("two", 6, "--keep-checkpoints")
        # Nothing in common with the first but the weights: the rank, the
        # scale, the random start and the period are its own.
        cls.wide = cls.compile("wide_pkg", RANK + 2, "--lora-alpha", "30",
                               seed=12)
        cls.train("wide", 5, "--keep-checkpoints", package=cls.wide,
                  every=2 * EVERY)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, True)

    @classmethod
    def file(cls, name):
        return os.path.join(cls.dir, name)

    @classmethod
    def compile(cls, name, rank, *flags, seed=11):
        package = cls.file(name)
        subprocess.run(
            [COMPILER, "--source", cls.model, "--out", package, "--no-embed",
             "--data-batch", "12", "--steps", str(STEPS), "--lora-rank",
             str(rank), "--lr-schedule", "cosine", "--lora-seed", str(seed),
             "--report", os.path.join(package, "report.json"), *flags],
            check=True, capture_output=True, text=True)
        return package

    @classmethod
    def train(cls, name, seed, *flags, package=None, every=EVERY):
        """One run, its last state committed (--eval-every 0) as name.smf,
        its checkpoints at name."""
        subprocess.run(
            [RUNNER, "--plan", os.path.join(package or cls.package,
                                            "update_plan.seeu"),
             "--model", cls.model, "--data", cls.file("decoder_corpus.sds"),
             "--out", cls.file(name + ".smf"), "--seed", str(seed),
             "--eval-every", "0", "--force", "--checkpoint", cls.file(name),
             "--checkpoint-every", str(every), *flags],
            check=True, capture_output=True, text=True)

    def run_update(self, name, *flags):
        r = subprocess.run(
            [RUNNER, "--plan", os.path.join(self.package, "update_plan.seeu"),
             "--model", self.model, "--data", self.file("decoder_corpus.sds"),
             "--out", self.file(name + ".smf"), "--seed", "5", "--force",
             *flags], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])

    def report(self, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            got = ld.main([self.package, *args, "--lora-seed", "11"])
        self.assertEqual(got, code, err.getvalue())
        return out.getvalue() if code == 0 else err.getvalue()

    def measured(self, *args):
        path = self.file("report-" + self.id().rsplit(".", 1)[1] + ".json")
        self.report(*args, "--json", path)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def test_the_run_recorded_is_the_run_without_the_record(self):
        with open(self.file("plain.smf"), "rb") as a, \
                open(self.file("one.smf"), "rb") as b:
            self.assertEqual(a.read(), b.read())
        names = sorted(n for n in os.listdir(self.dir) if ".step-" in n and
                       n.split(".")[0] in ("plain", "one", "two"))
        self.assertEqual(names, [f"{run}.step-{step}" for run in ("one", "two")
                                 for step in range(EVERY, STEPS + 1, EVERY)])
        with open(self.file("one"), "rb") as a, \
                open(self.file(f"one.step-{STEPS}"), "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_the_last_update_is_what_the_runner_merged(self):
        """D = scale * A B at the last step, against the weights the runner
        committed less the ones it started from: the factors' order, their
        place in the checkpoint and the scale are all in this one line."""
        run = ld.Run(np, self.package, self.file("one"), 11)
        before, after = smf_weights(self.model), smf_weights(
            self.file("one.smf"))
        pairs = run.adapters(STEPS)
        self.assertEqual(len(pairs), 15)
        for site, (a, b) in zip(run.sites.values(), pairs):
            with self.subTest(weight=site["weight"]):
                was = before[site["weight"]].astype(np.float64)
                now = after[site["weight"]].astype(np.float64)
                update = site["scale"] * a @ b
                self.assertGreater(np.abs(update).max(), 1e-5)
                # The merge is f32: one rounding of the sum, and the
                # product's own r additions.
                np.testing.assert_allclose(
                    now - was, update, rtol=0,
                    atol=2.0 ** -23 * (np.abs(now).max() + RANK))

    def test_the_numbers_of_a_run(self):
        m = self.measured(self.file("one"))
        self.assertEqual(m["steps"], list(range(EVERY, STEPS + 1, EVERY)))
        run = ld.Run(np, self.package, self.file("one"), 11)
        factors = [run.adapters(step) for step in (0, *m["steps"])]
        dense = [[s["scale"] * a @ b for s, (a, b) in
                  zip(run.sites.values(), pairs)] for pairs in factors]
        for i in range(len(m["steps"])):
            for j in range(len(run.sites)):
                d, d0 = dense[i + 1][j], dense[i][j]
                self.assertAlmostEqual(m["norm"][i][j], np.linalg.norm(d),
                                       delta=1e-12)
                self.assertAlmostEqual(m["moved"][i][j],
                                       np.linalg.norm(d - d0), delta=1e-12)
                path = sum(m["moved"][t][j] for t in range(i + 1))
                self.assertAlmostEqual(m["straight"][i][j],
                                       np.linalg.norm(d) / path, delta=1e-9)
                self.assertLessEqual(m["straight"][i][j], 1.0 + 1e-12)
                self.assertLessEqual(m["rank"][i][j], RANK + 1e-9)
                a, a0 = factors[i + 1][j][0], factors[0][j][0]
                self.assertAlmostEqual(
                    m["a_drift"][i][j],
                    np.linalg.norm(a - a0) / np.linalg.norm(a0), delta=1e-12)
                self.assertTrue(0.0 < m["a_drift"][i][j] < 0.5)
        # From the base model to the first kept step there is one way.
        self.assertTrue(all(abs(x - 1.0) < 1e-12 for x in m["straight"][0]))
        # A cosine schedule ends slower than it began.
        total = ld.over_all(np, m["moved"])
        self.assertLess(total[-1], total[1])

    def test_one_run_against_another(self):
        itself = self.measured(self.file("one"), "--against", self.package,
                               self.file("one"))
        for key in ("cosine", "input", "output"):
            for row in itself[key]:
                np.testing.assert_allclose(row, 1.0, atol=1e-9)
        m = self.measured(self.file("one"), "--against", self.package,
                          self.file("two"))
        # One --lora-seed, another order of the records: the same random
        # projections, hardly moved in eight steps, and other updates.
        self.assertGreater(min(m["input"][-1]), 0.9)
        whole = ld.whole_cosine(np, m)
        self.assertTrue(all(0.0 < c < 0.999 for c in whole), whole)
        text = self.report(self.file("one"), "--against", self.package,
                           self.file("two"))
        self.assertIn("chance: input", text)
        self.assertIn("at step 8, by weight", text)

    def test_the_table_is_what_the_dense_updates_say(self):
        """Every number printed for two unlike runs, recomputed from the
        k x m matrices the tool never forms, at the precision printed."""
        one = ld.Run(np, self.package, self.file("one"), 11)
        wide = ld.Run(np, self.wide, self.file("wide"), 12)
        self.assertEqual((one.steps, wide.steps), ([2, 4, 6, 8], [4, 8]))
        against = ["--against", self.wide, self.file("wide"),
                   "--against-seed", "12"]
        lines = self.report(self.file("one"), *against).split("\n")
        m = self.measured(self.file("one"), *against)

        def dense(run, step):
            return [s["scale"] * a @ b for s, (a, b) in
                    zip(run.sites.values(), run.adapters(step))]

        def whole(matrices):
            return np.sqrt(sum((x ** 2).sum() for x in matrices))

        def shared(x, y, r, r1):  # through the projectors on the two spaces
            p, q = (z @ np.linalg.pinv(z) for z in (x, y))
            return np.trace(p @ q) / min(r, r1)

        def near(text, want, digits):
            self.assertAlmostEqual(float(text), want,
                                   delta=0.5001 * 10.0 ** -digits)
        d, path = dense(one, 0), 0.0
        start = one.adapters(0)
        for line, step in zip(lines[2:6], one.steps):
            got = line.split()
            self.assertEqual(int(got[0]), step)
            before, d = d, dense(one, step)
            moved = whole([x - y for x, y in zip(d, before)])
            path += moved
            self.assertAlmostEqual(float(got[1]) / whole(d), 1, delta=5.1e-4)
            self.assertAlmostEqual(float(got[2]) / moved, 1, delta=5.1e-4)
            near(got[3], whole(d) / path, 3)
            near(got[5], np.median([
                np.linalg.norm(a - a0) / np.linalg.norm(a0) for (a, _), (a0, _)
                in zip(one.adapters(step), start)]), 4)
            at = one.steps.index(step)
            if step not in wide.steps:
                self.assertEqual(got[6:], ["-", "-", "-"])
                self.assertEqual(set(m["other_norm"][at]), {None})
                continue
            e = dense(wide, step)
            near(got[6], sum((x * y).sum() for x, y in zip(d, e)) /
                 (whole(d) * whole(e)), 3)
            np.testing.assert_allclose(
                m["other_norm"][at], [np.linalg.norm(x) for x in e], rtol=1e-9)
            pairs = list(zip(one.adapters(step), wide.adapters(step)))
            near(got[7], np.median([shared(x[0], y[0], RANK, RANK + 2)
                                    for x, y in pairs]), 3)
            near(got[8], np.median([shared(x[1].T, y[1].T, RANK, RANK + 2)
                                    for x, y in pairs]), 3)
        sites = list(one.sites.values())
        chance = re.match(r"chance: input (\S+), output (\S+)$", lines[6])
        for text, side in zip(chance.groups(), ("k", "m")):
            near(text, np.median([(RANK + 2) / s[side] for s in sites]), 3)
        self.assertEqual(m["chance"], {
            side: [(RANK + 2) / s[key] for s in sites]
            for side, key in (("input", "k"), ("output", "m"))})
        self.assertNotEqual(m["chance"]["input"], m["chance"]["output"])
        # By weight, at the last step.
        self.assertEqual(lines[8], "at step 8, by weight")
        shares = {line.split()[0]: line.split() for line in lines[10:-1]}
        head = [np.linalg.norm(x) ** 2 for s, x in zip(sites, d)
                if s["weight"] == "w_head"]
        near(shares["w_head"][2], 100 * head[0] / whole(d) ** 2, 1)
        self.assertEqual(sum(int(row[1]) for row in shares.values()), 15)

    def test_the_start_is_the_plans_under_its_own_stream_rule(self):
        # Review of the RI record, 2026-12-22: step 0's A was drawn under
        # the default rule (sum) whatever rule the package was compiled
        # with, so an independent-stream run's first update, its overlap
        # with the start and every number measured from step 0 were of
        # another start. Held here to the plan's own start image.
        import frontier_exec as fe

        package = self.compile("independent_pkg", RANK, "--lora-streams",
                               "independent", seed=13)
        self.train("independent", 5, "--keep-checkpoints", package=package)
        run = ld.Run(np, package, self.file("independent"), 13)
        with open(os.path.join(package, "update_plan.seeu"), "rb") as f:
            plan = fe.Plan(f.read(), package)
        image = plan.blob[plan.persist_init_offset:
                          plan.persist_init_offset + plan.persist_init_size]
        off = 0
        for (a, b), s in zip(run.adapters(0), ld.sites(package)):
            k, r, m = s["k"], s["rank"], s["m"]
            want = np.frombuffer(image, "<f4", k * r, off).reshape(k, r)
            # numpy's log and cos may round the last f32 bit of a few
            # elements differently from the C library's (seeml_lora_a)
            self.assertLessEqual(float((a.astype(np.float32) != want).mean()),
                                 0.01, s["weight"])
            self.assertLessEqual(float(np.abs(a - want).max()), 1e-6,
                                 s["weight"])
            self.assertFalse(b.any())
            off += 4 * r * (k + m)
        self.assertEqual(run.streams, "independent")
        # The step after it is read under the same rule.
        self.assertEqual(len(run.adapters(run.steps[0])), len(run.sites))

    def test_files_that_are_not_one_runs_are_refused(self):
        # A file under another step's name, and the files of two runs under
        # one: each says so in its own header.
        for name, parts, says in (
                ("wrong", {2: "one.step-2", 4: "one.step-6"}, "holds step 6"),
                ("mixed", {2: "one.step-2", 4: "two.step-4"},
                 "are of two runs: step 4")):
            for step, source in parts.items():
                shutil.copyfile(self.file(source),
                                self.file(f"{name}.step-{step}"))
            self.assertIn(says, self.report(self.file(name), code=1))

    def test_a_damaged_checkpoint_is_refused(self):
        # One byte of the adapters flipped, and a tail cut off past them:
        # both would read as adapters, the first as wrong ones.
        with open(self.file("one.step-2"), "rb") as f:
            held = f.read()
        at = formats.SEKP_HEADER_BYTES + 64
        flipped = held[:at] + bytes([held[at] ^ 0x10]) + held[at + 1:]
        for name, data, says in (
                ("flipped", flipped, "its payload is corrupt"),
                ("cut", held[:-4], "truncated checkpoint")):
            with open(self.file(f"{name}.step-2"), "wb") as f:
                f.write(data)
            self.assertIn(says, self.report(self.file(name), code=1))

    def test_the_runner_writes_over_no_kept_checkpoint(self):
        kept = self.file("one") + ".step-4"
        with open(kept, "rb") as f:
            held = f.read()
        fresh = ["--checkpoint", self.file("one"), "--checkpoint-every", "2",
                 "--keep-checkpoints"]
        for flags, code, says in (
                (fresh, 1, "of an earlier run: remove what it kept"),
                (["--checkpoint", kept, "--resume"], 2,
                 "copy it to a name of its own")):
            r = subprocess.run(
                [RUNNER, "--plan",
                 os.path.join(self.package, "update_plan.seeu"), "--model",
                 self.model, "--data", self.file("decoder_corpus.sds"),
                 "--out", self.file("none.smf"), "--seed", "6", *flags],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, code, r.stderr[-800:])
            self.assertIn(says, r.stderr)
            with open(kept, "rb") as f:
                self.assertEqual(f.read(), held)

    def test_a_run_may_name_its_own_checkpoint_like_a_kept_one(self):
        # `.step-<N>` is a common way to name a checkpoint: with no run's
        # checkpoint beside it, such a file is the run's own, at its first
        # start and at every resume.
        own = self.file("mine") + ".step-100"
        for flags in ([], ["--resume", "--steps", "2"]):
            self.run_update("mine", "--checkpoint", own, "--checkpoint-every",
                            "2", *flags)
            self.assertTrue(os.path.exists(own))

    def test_targets_keep_the_weights_they_name(self):
        whole = self.measured(self.file("one"))
        part = self.measured(self.file("one"), "--targets", "wq,wo")
        kept = [i for i, s in enumerate(whole["sites"])
                if "wq" in s["weight"] or "wo" in s["weight"]]
        self.assertEqual(len(kept), 4)
        self.assertEqual(part["sites"], [whole["sites"][i] for i in kept])
        for key in ("norm", "moved", "straight", "rank", "a_drift"):
            self.assertEqual(part[key], [[row[i] for i in kept]
                                         for row in whole[key]])
        # A run that adapted no head beside one that did: refused as they
        # are, compared over the weights they share.
        package = self.compile("bare", RANK, "--targets", ".w")
        self.train("bare_run", 5, "--keep-checkpoints", package=package)
        there = ["--against", package, self.file("bare_run")]
        self.assertIn("do not adapt the same weights",
                      self.report(self.file("one"), *there, code=1))
        m = self.measured(self.file("one"), *there, "--targets", ".w")
        self.assertEqual(len(m["sites"]), len(whole["sites"]) - 1)
        self.assertGreater(min(min(row) for row in m["input"]), 0.9)

    def test_refusals(self):
        self.assertIn("run the update with",
                      self.report(self.file("plain"), code=1))
        self.assertIn("no adapted weight's name contains any of nothing",
                      self.report(self.file("one"), "--targets", "nothing",
                                  code=1))
        other = self.compile("other", RANK + 1)
        with open(os.path.join(other, "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        report["adapters"].pop()
        with open(os.path.join(other, "report.json"), "w",
                  encoding="utf-8") as f:
            json.dump(report, f)
        self.assertIn("do not adapt the same weights",
                      self.report(self.file("one"), "--against", other,
                                  self.file("two"), code=1))
        # Another --lora-seed is not this plan's: the reader's own refusal.
        with self.assertRaises(SystemExit) as refused:
            ld.main([self.package, self.file("one"), "--lora-seed", "12"])
        self.assertIn("is not --lora-seed 12's A", str(refused.exception))
        for flags in (["--keep-checkpoints"],
                      ["--keep-checkpoints", "--checkpoint", "x"]):
            r = subprocess.run(
                [RUNNER, "--plan",
                 os.path.join(self.package, "update_plan.seeu"), "--model",
                 self.model, "--data", self.file("decoder_corpus.sds"),
                 "--out", self.file("none.smf"), *flags],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, r.stderr[-500:])
            self.assertIn("--keep-checkpoints needs --checkpoint", r.stderr)


if __name__ == "__main__":
    unittest.main()
