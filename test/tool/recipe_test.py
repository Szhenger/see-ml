"""The recipe at the command line (S4 #150): one recipe file compiles to the
plan its flags compile to, byte for byte; a flag overrides the field it
names; every input the review found accepted is refused naming the field;
and the manifest publishes the schema the compiler applies.
"""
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
from seeml import formats  # noqa: E402
from seeml.content_hash import content_hash64  # noqa: E402

BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
COMPILER = os.path.join(BUILD, "seeml-update-compile")
CXX = (os.environ.get("CXX") or shutil.which("c++") or shutil.which("clang++")
       or shutil.which("g++"))
try:
    import numpy as np  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


@unittest.skipUnless(os.path.isfile(COMPILER) and HAVE_NUMPY,
                     "needs the built seeml-update-compile and NumPy")
class RecipeCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import export_model as em
        cls.dir = tempfile.mkdtemp(prefix="seeml-recipe-test-")
        em._demo_decoder(cls.dir, vocab=40, dim=24, heads=4, seq=6,
                         blocks_n=2, samples=48, seed=1)
        cls.model = os.path.join(cls.dir, "decoder.smf")
        cls.corpus = os.path.join(cls.dir, "decoder_corpus.sds")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, True)

    def compile(self, name, *args, model=None):
        out = os.path.join(self.dir, name)
        r = subprocess.run(
            [COMPILER, "--source", model or self.model, "--out", out,
             "--no-embed", "--report", os.path.join(self.dir, name + ".json"),
             *args], capture_output=True, text=True)
        return r, out

    def plan(self, out):
        with open(os.path.join(out, "update_plan.seeu"), "rb") as f:
            return f.read()

    def report(self, name):
        with open(os.path.join(self.dir, name + ".json")) as f:
            return json.load(f)

    def test_independent_streams_are_opt_in_and_keep_every_other_plans_bytes(self):
        # `sum` is what every plan before the field did: naming it writes no
        # line, so the plan and its recipe hash are the ones without it.
        plain, out_plain = self.compile("streams_plain", "--data-batch", "12")
        named, out_named = self.compile("streams_sum", "--data-batch", "12",
                                        "--lora-streams", "sum")
        mixed, out_mixed = self.compile("streams_independent", "--data-batch",
                                        "12", "--lora-streams", "independent")
        for done in (plain, named, mixed):
            self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        self.assertEqual(self.plan(out_plain), self.plan(out_named))
        self.assertEqual(self.report("streams_plain")["recipe_hash"],
                         self.report("streams_sum")["recipe_hash"])
        self.assertNotEqual(self.plan(out_plain), self.plan(out_mixed))
        self.assertNotEqual(self.report("streams_plain")["recipe_hash"],
                            self.report("streams_independent")["recipe_hash"])
        # The report names the rule in words, and only off the default: a
        # report compiled under `sum` is the report it was.
        for name in ("streams_plain", "streams_sum"):
            self.assertNotIn("lora_streams",
                             self.report(name)["screens"]["analysis"])
        self.assertEqual(self.report("streams_independent")["screens"]
                         ["analysis"]["lora_streams"], "independent")
        refused, _ = self.compile("streams_bad", "--data-batch", "12",
                                  "--lora-streams", "mixed")
        self.assertEqual(refused.returncode, 2, refused.stderr[-1500:])

    def test_another_seed_is_other_matrices_only_under_independent_streams(self):
        # The plan's start image begins with the adapters in grafting order,
        # each A then B. Under `sum` seed 43 starts from seed 42's matrices
        # one site along (review 2026-12-21); under `independent` the two
        # seeds share none. Either way the Python twin draws the compiler's
        # matrices: read_seeml_adapters holds every A of the start image to
        # its own draw and refuses the other rule's.
        import frontier_exec as fe
        import frontier_run as fr

        def package(seed, streams):
            name = f"seed{seed}_{streams}"
            done, out = self.compile(name, "--data-batch", "12", "--lora-seed",
                                     str(seed), "--lora-streams", streams)
            self.assertEqual(done.returncode, 0, done.stderr[-1500:])
            shutil.copy(os.path.join(self.dir, name + ".json"),
                        os.path.join(out, "report.json"))
            plan = fe.Plan(self.plan(out), name)
            start = plan.blob[plan.persist_init_offset:
                              plan.persist_init_offset + plan.persist_init_size]
            # A checkpoint of the plan's own start: its header, then the image.
            ckpt = os.path.join(out, "start.sekp")
            head = formats.CKPT_HEADER.pack(
                formats.SEKP_MAGIC, formats.SEKP_VERSION, plan.plan_hash, 0,
                len(start), 0)
            with open(ckpt, "wb") as f:
                f.write(head.ljust(formats.SEKP_HEADER_BYTES, b"\0") + start)
            matrices, off = [], 0
            for a in self.report(name)["adapters"]:
                na = 4 * a["k"] * a["rank"]
                matrices.append(start[off:off + na])
                off += na + 4 * a["rank"] * a["m"]
            return out, ckpt, matrices

        for streams, other in (("sum", "independent"), ("independent", "sum")):
            out42, ckpt42, a42 = package(42, streams)
            out43, ckpt43, a43 = package(43, streams)
            self.assertGreater(len(a42), 4)
            shared = sum(1 for m in a43 if m in a42)
            if streams == "sum":
                self.assertGreater(shared, len(a43) // 2)
            else:
                self.assertEqual(shared, 0)
            step, adapters = fr.read_seeml_adapters(np, out43, ckpt43, 43, streams)
            self.assertEqual((step, len(adapters)), (0, len(a43)))
            # With no rule given, the reader takes the one the package's
            # report names — so a tool that knows only the seed still reads
            # the right matrices.
            self.assertEqual(fr.package_streams(out43), streams)
            step, adapters = fr.read_seeml_adapters(np, out43, ckpt43, 43)
            self.assertEqual((step, len(adapters)), (0, len(a43)))
            with self.assertRaises(SystemExit) as e:
                fr.read_seeml_adapters(np, out43, ckpt43, 43, other)
            self.assertIn(f"--lora-streams {other}", str(e.exception))

    def test_a_package_that_cannot_name_its_rule_is_not_guessed(self):
        # Code review of the record, 2026-12-23: a package compiled without
        # --report has no report.json, and the plan carries the stream rule
        # only inside its recipe hash. package_streams answered `sum` for it,
        # so frontier_run.py torch --lora-init seeml drew an independent
        # package's start values under the other rule, every one of them
        # wrong. It answers None now, and a run that draws SeeML's start
        # values refuses to guess: --lora-streams names the rule, or the
        # package's report does.
        import frontier_run as fr

        done, out = self.compile("independent_unreported", "--data-batch", "12",
                                 "--lora-seed", "43", "--lora-streams",
                                 "independent")
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        self.assertFalse(os.path.exists(os.path.join(out, "report.json")))
        self.assertIsNone(fr.package_streams(out))
        with self.assertRaises(SystemExit) as e:
            fr.twin_streams(out, None, True)
        self.assertIn("--lora-streams", str(e.exception))
        self.assertEqual(fr.twin_streams(out, "independent", True), "independent")
        self.assertEqual(fr.twin_streams(out, None, False), "sum")
        self.assertEqual(fr.twin_streams("", None, True), "sum")
        # With the report beside the plan the package names its rule again.
        shutil.copy(os.path.join(self.dir, "independent_unreported.json"),
                    os.path.join(out, "report.json"))
        self.assertEqual(fr.twin_streams(out, None, True), "independent")

    def test_a_recipe_file_is_its_flags_byte_for_byte(self):
        recipe = {"data_batch": 12, "loss": "xent", "lora_rank": 4,
                  "lora_alpha": 8, "targets": ["wq", "wv"], "lr": 1e-4,
                  "lr_schedule": "cosine", "warmup": 2, "steps": 20,
                  "quantize_base": True, "clip_norm": 1.0}
        path = os.path.join(self.dir, "recipe.json")
        with open(path, "w") as f:
            json.dump(recipe, f)
        a, out_a = self.compile("by_file", "--recipe", path)
        self.assertEqual(a.returncode, 0, a.stderr[-1500:])
        b, out_b = self.compile(
            "by_flags", "--data-batch", "12", "--loss", "xent", "--lora-rank",
            "4", "--lora-alpha", "8", "--targets", "wq,wv", "--lr", "0.0001",
            "--lr-schedule", "cosine", "--warmup", "2", "--steps", "20",
            "--quantize-base", "--clip-norm", "1")
        self.assertEqual(b.returncode, 0, b.stderr[-1500:])
        self.assertEqual(self.plan(out_a), self.plan(out_b))
        ra, rb = self.report("by_file"), self.report("by_flags")
        self.assertEqual(ra["recipe_hash"], rb["recipe_hash"])
        self.assertEqual(ra["plan_hash"], rb["plan_hash"])
        self.assertNotEqual(int(ra["recipe_hash"], 16), 0)
        # A flag overrides the field it names: another rank, another recipe.
        c, out_c = self.compile("override", "--recipe", path, "--lora-rank", "2")
        self.assertEqual(c.returncode, 0, c.stderr[-1500:])
        self.assertNotEqual(self.report("override")["recipe_hash"],
                            ra["recipe_hash"])
        self.assertNotEqual(self.plan(out_c), self.plan(out_a))
        # Review 2026-11-25: a pass switch changes the program, and the
        # recipe hash did not move with it — two plans, one recipe. Each
        # switch that is off is part of the identity; none of them at its
        # default changes what the hash was (ra == rb above).
        seen = {ra["recipe_hash"]}
        for switch in ("--no-fuse-epilogue", "--no-fuse-addend",
                       "--no-fuse-elementwise", "--no-fuse-clip",
                       "--no-rope-table"):
            name = "switch" + switch.replace("-", "_")
            d, _ = self.compile(name, "--recipe", path, switch)
            self.assertEqual(d.returncode, 0, d.stderr[-1500:])
            self.assertNotIn(self.report(name)["recipe_hash"], seen, switch)
            seen.add(self.report(name)["recipe_hash"])

    def test_a_written_negative_zero_is_the_plans_one_zero(self):
        # "-0" passes a bound closed at 0; stored as -0.0f it was other
        # header bits — another plan and another recipe hash — for the
        # recipe "0" writes.
        a, out_a = self.compile("zero", "--data-batch", "12", "--clip-norm", "0")
        self.assertEqual(a.returncode, 0, a.stderr[-1500:])
        b, out_b = self.compile("negative_zero", "--data-batch", "12",
                                "--clip-norm", "-0")
        self.assertEqual(b.returncode, 0, b.stderr[-1500:])
        self.assertEqual(self.plan(out_a), self.plan(out_b))
        self.assertEqual(self.report("zero")["recipe_hash"],
                         self.report("negative_zero")["recipe_hash"])

    def test_every_reviewed_input_is_refused_naming_its_field(self):
        teacher = self.model  # any model file: the rule fires before loading
        cases = [
            (["--steps", " -1"], "--steps (recipe field steps) must be an integer"),
            (["--lora-seed", " -1"], "--lora-seed (recipe field lora_seed)"),
            (["--lora-rank", "5000"], "must be an integer in [1, 4096]"),
            # #223: the bound the device's header contract holds.
            (["--grad-accum", "65537"], "--grad-accum (recipe field "
             "grad_accum) must be an integer in [1, 65536], got '65537'"),
            (["--temperature", "2"], "applies to a distillation loss only"),
            (["--distill-weight", "0.5"], "applies to a distillation loss only"),
            (["--teacher", teacher], "--teacher applies to a distillation loss"),
            (["--loss", "kl", "--teacher", teacher, "--temperature", "0"],
             "must be a finite number in [0.001, 1000]"),
            (["--targets", ","], "must name at least one weight"),
            (["--lr-schedule", "const", "--warmup", "3"],
             "applies to lr_schedule cosine only"),
            (["--lr-schedule", "cosine", "--warmup", "9", "--steps", "9"],
             "must be shorter than steps (9)"),
            (["--lr", "nan"], "--lr (recipe field lr) must be a finite number"),
            (["--val-frac", "0.1"], "pass --data too"),
            (["--quantize-base", "--bf16-base"], "mutually exclusive"),
            (["--lora-rank"], "--lora-rank requires a value"),
            (["--bogus"], "unknown argument '--bogus'"),
        ]
        for args, says in cases:
            with self.subTest(args=" ".join(args)):
                r, _ = self.compile("refused", *args)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(says, r.stderr)

    def test_a_boolean_flag_overrides_the_file_either_way(self):
        path = os.path.join(self.dir, "bools.json")
        with open(path, "w") as f:
            json.dump({"data_batch": 12, "quantize_base": True}, f)
        on, out_on = self.compile("bool_on", "--recipe", path)
        self.assertEqual(on.returncode, 0, on.stderr[-1500:])
        # --no-quantize-base clears what the file set: the plain plan's bytes.
        off, out_off = self.compile("bool_off", "--recipe", path,
                                    "--no-quantize-base")
        self.assertEqual(off.returncode, 0, off.stderr[-1500:])
        plain, out_plain = self.compile("bool_plain", "--data-batch", "12")
        self.assertEqual(plain.returncode, 0, plain.stderr[-1500:])
        self.assertEqual(self.plan(out_off), self.plan(out_plain))
        self.assertNotEqual(self.plan(out_on), self.plan(out_plain))
        self.assertEqual(self.report("bool_off")["recipe_hash"],
                         self.report("bool_plain")["recipe_hash"])
        # Which makes the other storage choice reachable from the same file.
        bf16, _ = self.compile("bool_bf16", "--recipe", path,
                               "--no-quantize-base", "--bf16-base")
        self.assertEqual(bf16.returncode, 0, bf16.stderr[-1500:])
        both, _ = self.compile("refused", "--quantize-base",
                               "--no-quantize-base")
        self.assertNotEqual(both.returncode, 0)
        self.assertIn("--quantize-base and --no-quantize-base contradict",
                      both.stderr)
        # Only booleans have the form.
        r, _ = self.compile("refused", "--no-lora-rank")
        self.assertIn("unknown argument '--no-lora-rank'", r.stderr)

    def test_a_bad_recipe_file_is_refused_by_key(self):
        cases = [
            ('{"rank": 4}', "unknown field 'rank'"),
            ('{"lora_rank": "4"}', "field 'lora_rank' takes a number"),
            ('{"lora_rank": 9999}', "must be an integer in [1, 4096]"),
            ('{"grad_accum": 65537}', "must be an integer in [1, 65536]"),
            ('{"steps": 3, "steps": 4}', "field 'steps' appears twice"),
            ('[]', "not a JSON object"),
            # Not JSON's number: json.loads refuses both, and so does this.
            ('{"steps": 010}', "field 'steps' takes a JSON number"),
            ('{"lr": .5}', "field 'lr' takes a JSON number"),
        ]
        for text, says in cases:
            with self.subTest(text=text):
                path = os.path.join(self.dir, "bad.json")
                with open(path, "w") as f:
                    f.write(text)
                r, _ = self.compile("refused", "--recipe", path)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(says, r.stderr)
        r, _ = self.compile("refused", "--recipe", os.path.join(self.dir, "no.json"))
        self.assertIn("cannot open recipe", r.stderr)

    def test_the_manifest_publishes_the_schema(self):
        from seeml import formats
        fields = {f["name"]: f for f in formats.load_abi()["recipe"]["fields"]}
        self.assertEqual(fields["lora_rank"],
                         {"name": "lora_rank", "flag": "--lora-rank",
                          "kind": "uint", "min": 1, "max": 4096})
        self.assertEqual(fields["loss"]["choices"],
                         "xent|mse|kl|xent+kl|ctx-kl|xent+ctx-kl")
        self.assertEqual(fields["val_frac"]["min_open"], True)
        self.assertEqual(fields["temperature"]["max"], 1000)
        # #223: the accumulation's maximum is the load contract's bound.
        self.assertEqual(fields["grad_accum"]["max"],
                         formats.load_abi()["seeu"]["max_grad_accum_steps"])
        self.assertEqual(fields["grad_accum"]["max"],
                         formats.MAX_GRAD_ACCUM_STEPS)
        # Every flag the schema names is one the compiler's usage lists.
        usage = subprocess.run([COMPILER, "--help"], capture_output=True,
                               text=True).stderr
        for f in fields.values():
            self.assertIn(f["flag"], usage, f["name"])


@unittest.skipUnless(os.path.isfile(COMPILER) and HAVE_NUMPY and CXX is not None,
                     "needs the built seeml-update-compile, NumPy and a C++ "
                     "compiler")
class RunnerFlagsTest(unittest.TestCase):
    """The emitted runner's flag rules through a built model_update: the
    emitter suite reads them in the generated source; here they run."""

    @classmethod
    def setUpClass(cls):
        import export_model as em
        cls.dir = tempfile.mkdtemp(prefix="seeml-recipe-runner-")
        em._demo_decoder(cls.dir, vocab=40, dim=24, heads=4, seq=6,
                         blocks_n=2, samples=48, seed=1)
        cls.model = os.path.join(cls.dir, "decoder.smf")
        cls.corpus = os.path.join(cls.dir, "decoder_corpus.sds")
        pkg = os.path.join(cls.dir, "pkg")
        r = subprocess.run(
            [COMPILER, "--source", cls.model, "--out", pkg, "--data-batch",
             "12", "--lr-schedule", "cosine", "--warmup", "3", "--steps", "8",
             "--build"], capture_output=True, text=True,
            env=dict(os.environ, CXX=CXX))
        if r.returncode != 0:
            shutil.rmtree(cls.dir, True)
            raise AssertionError("the package did not build: " + r.stderr[-2000:])
        cls.runner = os.path.join(pkg, "model_update")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, True)

    def update(self, *args):
        return subprocess.run(
            [self.runner, "--model", self.model, "--data", self.corpus,
             "--out", os.path.join(self.dir, "updated.smf"), *args],
            capture_output=True, text=True)

    def test_a_flag_that_cannot_apply_is_a_usage_error(self):
        cases = [
            (["--steps", "3"],
             "--steps 3 must exceed the plan's compiled warmup (3 steps)"),
            (["--checkpoint-every", "2"], "--checkpoint-every needs --checkpoint"),
            (["--val-frac", "0", "--eval-every", "2"],
             "--eval-every needs a validation split"),
            (["--steps", " 7"], "invalid numeric argument"),
        ]
        for args, says in cases:
            with self.subTest(args=" ".join(args)):
                r = self.update(*args)
                self.assertEqual(r.returncode, 2, r.stderr[-1500:])
                self.assertIn(says, r.stderr)

    def test_only_a_checkpoint_of_this_plan_is_a_resume(self):
        ckpt = os.path.join(self.dir, "run.ckpt")
        first = self.update("--checkpoint", ckpt, "--checkpoint-every", "2",
                            "--seed", "1", "--steps", "6", "--force")
        self.assertEqual(first.returncode, 0, first.stderr[-1500:])
        with open(ckpt, "rb") as f:
            own = f.read()
        # This plan's checkpoint is a resume, bound to the first run's seed:
        # another is a refused checkpoint (exit 1, CR4 #221), not a usage
        # error — the refusal needs the corpus and the file read.
        r = self.update("--checkpoint", ckpt, "--resume", "--seed", "2",
                        "--force")
        self.assertEqual(r.returncode, 1, r.stderr[-1500:])
        self.assertIn("--resume refused", r.stderr)
        # --resume is strict (CR4 #221): the same record bound to another
        # plan (the SEKP header's plan-hash word, bytes 8..15, the header
        # resealed so its integrity hash holds) is refused by name, exit 1,
        # and the file left as it was — never a fresh run over it.
        stale = os.path.join(self.dir, "stale.ckpt")
        other = bytearray(own)
        other[8] ^= 0xFF
        at = formats.SEKP_HEADER_BYTES - 8
        head = bytearray(other[:formats.SEKP_HEADER_BYTES])
        head[at:at + 8] = bytes(8)
        other[at:at + 8] = content_hash64(bytes(head)).to_bytes(8, "little")
        with open(stale, "wb") as f:
            f.write(other)
        r = self.update("--checkpoint", stale, "--resume", "--seed", "2",
                        "--force")
        self.assertEqual(r.returncode, 1, r.stderr[-1500:])
        self.assertIn("belongs to a different plan", r.stderr)
        with open(stale, "rb") as f:
            self.assertEqual(f.read(), bytes(other))
        # Refused before the rules a resume changes: the fresh run's --steps
        # rule never gets to speak for a file that is there.
        r = self.update("--checkpoint", stale, "--resume", "--seed", "2",
                        "--steps", "3")
        self.assertEqual(r.returncode, 1, r.stderr[-1500:])
        self.assertIn("belongs to a different plan", r.stderr)
        # With no file at the path there is nothing to resume: a fresh run,
        # whose --steps rule holds.
        absent = os.path.join(self.dir, "absent.ckpt")
        r = self.update("--checkpoint", absent, "--resume", "--seed", "2",
                        "--steps", "3")
        self.assertEqual(r.returncode, 2, r.stderr[-1500:])
        self.assertIn("must exceed the plan's compiled warmup", r.stderr)
        # A resume's --steps counts further steps: from step 6, two more
        # end at 8, past the warmup, and the engine's rule admits it.
        r = self.update("--checkpoint", ckpt, "--resume", "--seed", "1",
                        "--steps", "2", "--force")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertNotIn("nothing to resume", r.stderr)
        # A checkpoint of this plan that does not load (truncated) is
        # refused, exit 1, and left as it was.
        broken = os.path.join(self.dir, "broken.ckpt")
        with open(broken, "wb") as f:
            f.write(own[:200])
        r = self.update("--checkpoint", broken, "--resume", "--seed", "1",
                        "--steps", "2", "--force")
        self.assertEqual(r.returncode, 1, r.stderr[-1500:])
        self.assertIn("--resume refused", r.stderr)
        self.assertIn("truncated checkpoint", r.stderr)
        with open(broken, "rb") as f:
            self.assertEqual(f.read(), own[:200])

if __name__ == "__main__":
    unittest.main()
