"""Tests for the plan cost model (seeml-plan-probe --cost, tool/plan_cost.py,
tool/seeml/plan_cost.py): performance held without a clock.

  module     compare / differing_rows / ledger_diff on hand-made costs, and
             the probe wrapper's refusals (standard library only).
  probe      --cost is a function of the plan alone (the same bytes on every
             run and thread count), refuses every execution argument, sums
             to its own totals, counts the plan's instructions, agrees with
             an independent FLOP count written here from the instruction
             words, writes what the executed trace says was written, and
             reads what the loss kernels' operands say by hand.
  relations  what a compile flag may cost: context distillation moves the
             teacher block and nothing else; an adapter-only plan reads the
             same bytes from the model file; accumulation moves the
             optimizer to the step program; the tiled attention family
             stores less.
  ledger     the fixture plans cost what test/tool/plan_cost_ledger.json
             says — the compiler's regression test in FLOPs and bytes.

The probe, relation and ledger tests need the built tools (SEEML_BUILD_DIR,
else build/) and NumPy; they skip without either.
"""
import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tool"))

import plan_cost as tool  # noqa: E402
from seeml import plan_cost  # noqa: E402

try:
    import numpy as np
except ImportError:  # the bare-interpreter tier
    np = None

BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
COMPILER = os.path.join(BUILD, "seeml-update-compile")
PROBE = os.path.join(BUILD, "seeml-plan-probe")
HAVE_CPP = all(os.access(p, os.X_OK) for p in (COMPILER, PROBE))


def section(instructions=0, read=0, written=0, rows=(), **more):
    cost = {"section": "train", "plan_version": 28, "instructions": instructions,
            "gemm_flops": 0, "attention_flops": 0, "bytes_read": read,
            "rodata_bytes_read": 0, "source_bytes_read": 0,
            "bytes_written": written,
            "rows": [{"opcode": 0, "name": name, "count": count,
                      "bytes_read": r, "bytes_written": w}
                     for name, count, r, w in rows]}
    cost.update(more)
    return cost


def plan(**sections):
    return {name: sections.get(name, section()) for name in plan_cost.SECTIONS}


class ModuleTest(unittest.TestCase):
    def test_equal_costs_compare_empty(self):
        a = plan(train=section(2, 8, 4, [("gemm.nn", 2, 8, 4)]))
        self.assertEqual(plan_cost.compare(a, json.loads(json.dumps(a))), [])

    def test_compare_names_the_totals_and_the_rows_that_moved(self):
        a = plan(train=section(2, 8, 4, [("gemm.nn", 2, 8, 4)]))
        b = plan(train=section(3, 20, 4, [("gemm.nn", 2, 8, 4),
                                          ("ctx_kl.fwd", 1, 12, 0)]),
                 eval=section(1, 0, 0, [("nop", 1, 0, 0)]))
        lines = plan_cost.compare(a, b)
        self.assertEqual(lines[0], "train:")
        self.assertIn("  instructions       2 -> 3 (+1)", lines)
        self.assertIn("  bytes_read         8 -> 20 (+12)", lines)
        self.assertIn("  ctx_kl.fwd         absent -> 1 x, 12 B read, 0 B written",
                      lines)
        self.assertIn("eval:", lines)
        # The unchanged row and the unchanged total are not reported.
        self.assertFalse([line for line in lines
                          if "gemm.nn" in line or "bytes_written" in line])

    def test_differing_rows_reports_both_sides(self):
        a = section(rows=[("a", 1, 4, 4), ("b", 1, 4, 4), ("d", 1, 4, 4),
                          ("e", 1, 4, 4), ("same", 3, 12, 12)])
        b = section(rows=[("b", 2, 8, 8), ("c", 1, 0, 4), ("d", 1, 8, 4),
                          ("e", 1, 4, 0), ("same", 3, 12, 12)])
        # A row differs when its count OR its bytes do: the same instruction
        # count over other traffic (d, e) is a difference.
        self.assertEqual(plan_cost.differing_rows(a, b), {
            "a": ((1, 4, 4), None), "b": ((1, 4, 4), (2, 8, 8)),
            "c": (None, (1, 0, 4)), "d": ((1, 4, 4), (1, 8, 4)),
            "e": ((1, 4, 4), (1, 4, 0))})

    def test_ledger_diff_names_every_number_that_moved(self):
        entry = {"arena_bytes": 64, "sections": {
            s: plan_cost.totals(section(1, 2, 3)) for s in plan_cost.SECTIONS}}
        moved = json.loads(json.dumps(entry))
        moved["arena_bytes"] = 96
        moved["sections"]["step"]["bytes_written"] = 7
        self.assertEqual(tool.ledger_diff({"a": entry}, {"a": entry}), [])
        self.assertEqual(tool.ledger_diff({"a": entry}, {"a": moved}),
                         ["a: arena_bytes 64 -> 96 (+32)",
                          "a: step bytes_written 3 -> 7 (+4)"])
        self.assertEqual(tool.ledger_diff({"a": entry}, {"b": entry}),
                         ["a: no longer a fixture", "b: not in the ledger"])

    def test_the_ledger_lists_the_fixtures(self):
        with open(tool.LEDGER) as f:
            ledger = json.load(f)
        self.assertEqual(sorted(ledger["fixtures"]), sorted(tool.FIXTURES))
        for name, entry in ledger["fixtures"].items():
            self.assertEqual(sorted(entry["sections"]),
                             sorted(plan_cost.SECTIONS), name)

    def fake_probe(self, body):
        d = tempfile.TemporaryDirectory(prefix="seeml-cost-fake-")
        self.addCleanup(d.cleanup)
        path = os.path.join(d.name, "probe")
        with open(path, "w") as f:
            f.write("#!%s\n%s\n" % (sys.executable, body))
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        return path

    def test_a_refusing_probe_is_an_error_with_its_words(self):
        probe = self.fake_probe(
            "import sys; sys.stderr.write('plan integrity check failed\\n'); "
            "sys.exit(1)")
        with self.assertRaisesRegex(plan_cost.CostError,
                                    "p.seeu: plan integrity check failed"):
            plan_cost.section_cost(probe, "p.seeu", "train")

    def test_output_that_is_not_a_cost_is_an_error(self):
        for body in ("print('not json')", "print('[1, 2]')",
                     "print('{\"instructions\": 1}')"):
            with self.subTest(body=body), \
                    self.assertRaisesRegex(plan_cost.CostError, "no cost"):
                plan_cost.section_cost(self.fake_probe(body), "p.seeu", "train")

    def test_the_relaxed_permit_is_passed_only_when_asked(self):
        probe = self.fake_probe(
            "import json, sys\n"
            "print(json.dumps({'instructions': len(sys.argv), 'gemm_flops': 0,"
            " 'attention_flops': 0, 'bytes_read': 0, 'rodata_bytes_read': 0,"
            " 'source_bytes_read': 0, 'bytes_written': 0, 'rows': [],"
            " 'argv': sys.argv[1:]}))")
        plain = plan_cost.section_cost(probe, "p.seeu", "eval")
        self.assertEqual(plain["argv"],
                         ["--plan", "p.seeu", "--section", "eval", "--cost"])
        relaxed = plan_cost.section_cost(probe, "p.seeu", "eval", relaxed=True)
        self.assertEqual(relaxed["argv"][-1], "--relaxed-for-measurement")


class Fixtures(unittest.TestCase):
    """The fixture plans, compiled once for the classes below."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="seeml-plan-cost-test-")
        cls.dir = cls._tmp.name
        tool.write_fixtures(cls.dir)
        cls.plans = {name: tool.compile_fixture(COMPILER, cls.dir, name)
                     for name in tool.FIXTURES}
        cls.cost = {name: plan_cost.plan_cost(PROBE, path)
                    for name, path in cls.plans.items()}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def rows(self, fixture, section_name):
        return plan_cost.rows(self.cost[fixture][section_name])

    def totals(self, fixture, section_name):
        return plan_cost.totals(self.cost[fixture][section_name])


def _lo(word):
    return word & 0xFFFFFFFF


def _hi(word):
    return word >> 32


def independent_flops(instructions):
    """(GEMM, attention) FLOPs of an instruction stream, written from
    docs/formats.md's operand words rather than from plan_work.h: 2·M·N·K
    per GEMM; 2 FLOPs per multiply-add of each dense attention product,
    B·H·S²·d apiece — two in a forward, one in dP, dV, dQ and dK, two in
    the tiled dQ (which also forms dP)."""
    import frontier_exec as fx
    names = fx.OPCODES
    gemm = attention = 0
    for ins in instructions:
        name = names[ins.opcode]
        if name.startswith("gemm."):
            gemm += 2 * ins.out[0] * ins.out[1] * ins.out[2]
            continue
        if not name.startswith("attn."):
            continue
        if name in ("attn.fwd", "attn.fwd.tiled"):
            b, s, h, d = _hi(ins.out[1]), _lo(ins.out[1]), _hi(ins.out[2]), \
                _lo(ins.out[2])
            products = 2
        elif name in ("attn.fwd.seg", "attn.fwd.tiled.seg"):
            b, s, h, d = [(ins.out[1] >> shift) & 0xFFFF
                          for shift in (48, 32, 16, 0)]
            products = 2
        elif name in ("attn.dp", "attn.dv", "attn.dq", "attn.dk"):
            b, s, h, d = _hi(ins.out[0]), _lo(ins.out[0]), _hi(ins.out[1]), \
                _lo(ins.out[1])
            products = 1
        else:  # the tiled backward passes
            b, s, h, d = [(ins.out[2] >> shift) & 0xFFFF
                          for shift in (48, 32, 16, 0)]
            products = 2 if name == "attn.dq.tiled" else 1
        attention += 2 * products * b * h * s * s * d
    return gemm, attention


@unittest.skipIf(np is None, "NumPy not installed")
@unittest.skipUnless(HAVE_CPP, f"no built seeml tools under {BUILD}")
class ProbeCostTest(Fixtures):
    def run_probe(self, *args, env=None):
        return subprocess.run([PROBE, *args], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True,
                              env=env)

    def test_the_cost_is_a_function_of_the_plan_alone(self):
        """The same bytes on every run and at every thread count: nothing
        is executed, so nothing about the host can enter."""
        for name in ("xent", "ctx_kl", "xent_accum2"):
            for section_name in plan_cost.SECTIONS:
                args = ("--plan", self.plans[name], "--section", section_name,
                        "--cost")
                first = self.run_probe(*args)
                self.assertEqual(first.returncode, 0, first.stderr)
                for threads in ("1", "3"):
                    again = self.run_probe(
                        *args, env=dict(os.environ, SEEML_THREADS=threads))
                    self.assertEqual(again.stdout, first.stdout,
                                     (name, section_name, threads))

    def test_cost_takes_no_execution_argument(self):
        base = ("--plan", self.plans["xent"], "--section", "train", "--cost")
        arena = os.path.join(self.dir, "arena.bin")
        with open(arena, "wb") as f:
            f.write(b"\0" * 16)
        for extra in (("--arena-in", arena), ("--arena-out", arena),
                      ("--trace", arena), ("--time", "1"), ("--profile", "1"),
                      ("--backend", "cpu"), ("--threads", "2"),
                      ("--step", "2"), ("--lr-bits", "0x3f800000"),
                      ("--source", arena)):
            with self.subTest(extra=extra[0]):
                done = self.run_probe(*base, *extra)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn("--cost reads the plan alone", done.stderr)
                self.assertEqual(done.stdout, "")
        done = self.run_probe("--plan", self.plans["xent"], "--cost")
        self.assertEqual(done.returncode, 2)
        self.assertIn("--cost wants --plan and --section", done.stderr)

    def test_a_plan_the_engine_refuses_has_no_cost(self):
        with open(self.plans["xent"], "rb") as f:
            blob = bytearray(f.read())
        blob[-1] ^= 0x01  # a rodata byte: the self-hash no longer matches
        bad = os.path.join(self.dir, "bad.seeu")
        with open(bad, "wb") as f:
            f.write(blob)
        done = self.run_probe("--plan", bad, "--section", "train", "--cost")
        self.assertEqual(done.returncode, 1)
        self.assertIn("plan integrity check failed", done.stderr)
        self.assertEqual(done.stdout, "")
        with self.assertRaisesRegex(plan_cost.CostError, "integrity"):
            plan_cost.section_cost(PROBE, bad, "train")

    def test_rows_sum_to_the_totals_and_count_the_plan(self):
        import frontier_exec as fx
        for name, path in self.plans.items():
            parsed = fx.Plan.load(path)
            for section_name in plan_cost.SECTIONS:
                with self.subTest(plan=name, section=section_name):
                    cost = self.cost[name][section_name]
                    rows = plan_cost.rows(cost).values()
                    stream = parsed.sections[section_name]
                    self.assertEqual(cost["section"], section_name)
                    self.assertEqual(cost["plan_version"], parsed.version)
                    self.assertEqual(cost["instructions"], len(stream))
                    self.assertEqual(sum(r[0] for r in rows), len(stream))
                    self.assertEqual(sum(r[1] for r in rows), cost["bytes_read"])
                    self.assertEqual(sum(r[2] for r in rows),
                                     cost["bytes_written"])
                    self.assertLessEqual(cost["rodata_bytes_read"] +
                                         cost["source_bytes_read"],
                                         cost["bytes_read"])
                    # The rows are by opcode, ascending, named by the one
                    # table of opcode names.
                    codes = [r["opcode"] for r in cost["rows"]]
                    self.assertEqual(codes, sorted(set(codes)))
                    for r in cost["rows"]:
                        self.assertEqual(r["name"], fx.OPCODES[r["opcode"]])
                        self.assertEqual(
                            r["count"],
                            sum(1 for i in stream if i.opcode == r["opcode"]))

    def test_flops_agree_with_an_independent_count(self):
        import frontier_exec as fx
        seen_attention = set()
        for name, path in self.plans.items():
            parsed = fx.Plan.load(path)
            for section_name in plan_cost.SECTIONS:
                with self.subTest(plan=name, section=section_name):
                    stream = parsed.sections[section_name]
                    gemm, attention = independent_flops(stream)
                    cost = self.cost[name][section_name]
                    self.assertEqual(cost["gemm_flops"], gemm)
                    self.assertEqual(cost["attention_flops"], attention)
                    seen_attention |= {fx.OPCODES[i.opcode] for i in stream
                                       if fx.OPCODES[i.opcode].startswith("attn.")}
        # Both attention families were priced, forward and backward, and
        # both masked forwards, whose geometry is packed another way.
        self.assertLessEqual({"attn.fwd", "attn.dq", "attn.fwd.tiled",
                              "attn.dq.tiled", "attn.dk.tiled", "attn.fwd.seg",
                              "attn.fwd.tiled.seg"}, seen_attention)
        self.assertGreater(self.cost["xent"]["train"]["gemm_flops"], 0)

    def test_written_bytes_are_the_executed_traces(self):
        """The cost's bytes_written, opcode by opcode, are the extents the
        probe records being written when the program runs (--trace): the
        static number and the executed one are the same proof."""
        import frontier_exec as fx
        for name in ("xent", "ctx_kl", "xent_tiled", "xent_accum2"):
            parsed = fx.Plan.load(self.plans[name])
            # The arena as the engine would hand it over: one batch of the
            # fixture's own corpus staged in the input and label slots (a
            # ctx-kl kernel's ids must be the distinct ids a feeder stages).
            corpus = fx.corpus_for_plan(
                np, parsed, os.path.join(self.dir, tool.FIXTURES[name][0]),
                default=0.0)[0]
            ex = fx.Executor(parsed, fx.make_backend("numpy"))
            ex.stage(corpus.batch(parsed))
            probe = fx.Probe(PROBE, self.plans[name])
            self.addCleanup(probe.close)
            for section_name in ("train", "step", "eval"):
                with self.subTest(plan=name, section=section_name):
                    _, trace = probe.trace(np, section_name, ex.mem.export(),
                                           ex.step_scalars(1))
                    written = {}
                    for _, opcode, writes, _ in trace:
                        key = fx.OPCODES[opcode]
                        written[key] = written.get(key, 0) + sum(
                            array.nbytes for _, array in writes)
                    self.assertEqual(
                        written, {key: row[2] for key, row in
                                  self.rows(name, section_name).items()})

    def test_the_loss_rows_read_and_write_their_operands(self):
        """The unit of the traffic, by hand, on the rows this suite's
        relations turn on. N rows of C classes; the hard labels are N ids;
        the soft block is N·(8 + 8k) bytes (docs/formats.md)."""
        n = tool.BATCH
        c = tool.DECODER["vocab"]
        logits, loss, seed = 4 * n * c, 4, 4
        hard, soft = 4 * n, n * (8 + 8 * tool.SOFT_K)
        self.assertEqual(self.rows("xent", "train")["softmax_xent.fwd"],
                         (1, logits + hard, loss + logits))
        self.assertEqual(self.rows("xent", "train")["softmax_xent.bwd"],
                         (1, logits + hard + seed, logits))
        self.assertEqual(self.rows("ctx_kl", "train")["ctx_kl.fwd"],
                         (1, logits + soft, loss + logits))
        self.assertEqual(self.rows("ctx_kl", "train")["ctx_kl.bwd"],
                         (1, logits + soft + seed, logits))


@unittest.skipIf(np is None, "NumPy not installed")
@unittest.skipUnless(HAVE_CPP, f"no built seeml tools under {BUILD}")
class CostRelationTest(Fixtures):
    def assert_same_but(self, a, b, section_name, keys):
        ta, tb = self.totals(a, section_name), self.totals(b, section_name)
        for key in plan_cost.TOTALS:
            if key not in keys:
                self.assertEqual(ta[key], tb[key], (section_name, key))

    def test_context_distillation_costs_a_step_its_teacher_block(self):
        """A ctx-kl plan and the xent plan of the same model, corpus and
        flags: the same instruction count, FLOPs and bytes written in every
        program, and the loss instructions reading the soft block where
        they read the hard labels — nothing else. The objective is a
        different kernel over the same traffic, so a step that is slower
        than the cross-entropy step is slower in the kernel, not the plan."""
        n = tool.BATCH
        extra = n * (8 + 8 * tool.SOFT_K) - 4 * n  # soft block - hard labels
        swaps = {"train": {"softmax_xent.fwd": "ctx_kl.fwd",
                           "softmax_xent.bwd": "ctx_kl.bwd"},
                 "eval": {"softmax_xent.fwd": "ctx_kl.fwd"},
                 "step": {}, "merge": {}}
        for section_name, swap in swaps.items():
            with self.subTest(section=section_name):
                self.assert_same_but("xent", "ctx_kl", section_name,
                                     ("bytes_read",))
                self.assertEqual(
                    self.totals("ctx_kl", section_name)["bytes_read"] -
                    self.totals("xent", section_name)["bytes_read"],
                    extra * len(swap))
                diff = plan_cost.differing_rows(self.cost["xent"][section_name],
                                                self.cost["ctx_kl"][section_name])
                self.assertEqual(sorted(diff), sorted(list(swap) +
                                                      list(swap.values())))
                for hard, soft in swap.items():
                    (count, read, written), absent = diff[hard]
                    self.assertIsNone(absent)
                    self.assertEqual(diff[soft],
                                     (None, (count, read + extra, written)))

    def test_an_adapter_only_plan_reads_the_same_weights_from_the_model(self):
        for section_name in plan_cost.SECTIONS:
            with self.subTest(section=section_name):
                self.assert_same_but("xent", "xent_adapter_only", section_name,
                                     ("rodata_bytes_read", "source_bytes_read"))
                full = self.totals("xent", section_name)
                only = self.totals("xent_adapter_only", section_name)
                self.assertEqual(
                    full["rodata_bytes_read"] + full["source_bytes_read"],
                    only["rodata_bytes_read"] + only["source_bytes_read"])
                self.assertEqual(
                    plan_cost.differing_rows(
                        self.cost["xent"][section_name],
                        self.cost["xent_adapter_only"][section_name]), {})
        self.assertGreater(
            self.totals("xent_adapter_only", "train")["source_bytes_read"], 0)
        self.assertEqual(
            self.totals("xent_adapter_only", "train")["rodata_bytes_read"], 0)

    def test_the_segment_mask_does_the_same_work_behind_its_starts(self):
        """A masked plan is the unmasked one with each program's starts
        written once and read by every forward: the same FLOPs, one
        instruction more where a forward runs."""
        for masked, plain in (("xent_segment", "xent"),
                              ("xent_tiled_segment", "xent_tiled")):
            for section_name in ("train", "eval"):
                with self.subTest(plan=masked, section=section_name):
                    self.assert_same_but(masked, plain, section_name,
                                         ("instructions", "bytes_read",
                                          "bytes_written"))
                    rows = self.rows(masked, section_name)
                    self.assertEqual(rows["segment.starts"][0], 1)
                    self.assertEqual(
                        self.totals(masked, section_name)["instructions"],
                        self.totals(plain, section_name)["instructions"] + 1)

    def test_each_fixture_is_another_plan(self):
        """A fixture whose flags change nothing holds nothing. ("defaults"
        is the plain plan for as long as the compiler's defaults are.)"""
        seen = {}
        for name in tool.FIXTURES:
            if name == "defaults":
                continue
            key = json.dumps([(self.rows(name, s), self.totals(name, s))
                              for s in plan_cost.SECTIONS], sort_keys=True)
            self.assertFalse(key in seen, f"{name} costs what "
                                          f"{seen.get(key)} does")
            seen[key] = name

    def test_accumulation_moves_the_optimizer_to_the_step_program(self):
        """A micro-batch pass does the same arithmetic; each optimizer step
        becomes an accumulate there and runs once in the step program."""
        self.assert_same_but("xent", "xent_accum2", "train", ("bytes_written",))
        plain, accum = self.rows("xent", "train"), self.rows("xent_accum2",
                                                             "train")
        self.assertNotIn("adamw.step", accum)
        self.assertEqual(accum["accumulate"][0], plain["adamw.step"][0])
        self.assertEqual(self.rows("xent_accum2", "step")["adamw.step"],
                         plain["adamw.step"])
        self.assertEqual(self.totals("xent", "step")["instructions"], 0)

    def test_the_tiled_family_does_the_same_work_and_stores_less(self):
        cached, tiled = self.totals("xent", "train"), self.totals("xent_tiled",
                                                                  "train")
        self.assertEqual(cached["gemm_flops"], tiled["gemm_flops"])
        self.assertEqual(cached["attention_flops"], tiled["attention_flops"])
        self.assertLess(tiled["bytes_written"], cached["bytes_written"])
        with open(tool.LEDGER) as f:
            ledger = json.load(f)["fixtures"]
        self.assertLess(ledger["xent_tiled"]["arena_bytes"],
                        ledger["xent"]["arena_bytes"])

    def test_an_in_plan_teacher_costs_a_forward_and_an_offline_one_none(self):
        """Why context distillation's teacher runs before the compile: the
        dense KL's teacher is in the plan and every step pays its forward
        (more instructions, more FLOPs, more traffic, here a third); the
        ctx-kl plan's GEMM and attention work is the cross-entropy plan's
        to the FLOP."""
        hard = self.totals("xent", "train")
        dense = self.totals("kl_in_plan", "train")
        sparse = self.totals("ctx_kl", "train")
        for key in ("instructions", "gemm_flops", "attention_flops",
                    "bytes_read", "bytes_written"):
            self.assertGreater(dense[key], hard[key], key)
        self.assertGreater(dense["gemm_flops"], 1.3 * hard["gemm_flops"])
        for key in ("instructions", "gemm_flops", "attention_flops"):
            self.assertEqual(sparse[key], hard[key], key)

    def test_narrow_storage_reads_fewer_frozen_bytes(self):
        f32 = self.totals("xent", "train")["rodata_bytes_read"]
        bf16 = self.totals("xent_bf16", "train")["rodata_bytes_read"]
        q8 = self.totals("xent_q8", "train")["rodata_bytes_read"]
        self.assertLess(q8, bf16)
        self.assertLess(bf16, f32)
        for name in ("xent_bf16", "xent_q8"):
            self.assertEqual(self.totals(name, "train")["gemm_flops"],
                             self.totals("xent", "train")["gemm_flops"])


@unittest.skipIf(np is None, "NumPy not installed")
@unittest.skipUnless(HAVE_CPP, f"no built seeml tools under {BUILD}")
class ResidencyTest(Fixtures):
    """What the cost cannot see, counted: the instructions a GPU backend
    runs on its CPU sub-backend and the waits they force (seeml-plan-probe
    --time's cpu_resident and cpu_drains; runtime/executor/backend.h)."""

    def counters(self, fixture, backend, source=None):
        """(cpu_resident, cpu_drains) of two timed executions of the
        fixture's train program on `backend`, or None where the probe has
        no such backend (no Metal device). `source`: the model file an
        adapter-only plan reads its frozen weights from."""
        import frontier_exec as fx
        parsed = fx.Plan.load(self.plans[fixture])
        corpus = fx.corpus_for_plan(
            np, parsed, os.path.join(self.dir, tool.FIXTURES[fixture][0]),
            default=0.0)[0]
        ex = fx.Executor(parsed, fx.make_backend("numpy"), source)
        ex.stage(corpus.batch(parsed))
        probe = fx.Probe(PROBE, self.plans[fixture], backend, source=source)
        self.addCleanup(probe.close)
        try:
            line = probe.time("train", ex.mem.export(), ex.step_scalars(1), 2)
        except fx.PlanError:
            return None
        return line["cpu_resident"], line["cpu_drains"]

    def test_the_cpu_backend_defers_nothing(self):
        for fixture in ("xent", "ctx_kl"):
            self.assertEqual(self.counters(fixture, "cpu"), (0, 0), fixture)

    def test_context_distillation_drains_the_gpu_no_more_than_xent(self):
        """The clock-free form of "the ctx-kl step costs what the
        cross-entropy step costs" on a GPU: the two plans do the same work
        (the relation above) and hand the CPU the same instructions, so
        neither waits where the other does not. With the loss CPU-resident
        (as it was before its Metal kernels) the ctx-kl plan ran two more
        and waited once more, every step."""
        xent = self.counters("xent", "metal")
        if xent is None:
            self.skipTest("no Metal device")
        soft = self.counters("ctx_kl", "metal")
        self.assertEqual(soft, xent)
        # The counts are the plan's: the same on another run.
        self.assertEqual(self.counters("ctx_kl", "metal"), soft)

    def test_a_cpu_resident_loss_is_counted_with_its_wait(self):
        """The dense KL stays on the CPU sub-backend (IsGpuOpcode): its two
        instructions an execution over the cross-entropy plan's count, and
        a wait for each — the forward reads logits the GPU has not
        finished, and the backward the seed a GPU fill has just been
        encoded to write. Two timed executions. (This is what the ctx-kl
        pair cost a step before it had Metal kernels.)"""
        xent = self.counters("xent", "metal")
        if xent is None:
            self.skipTest("no Metal device")
        resident, drains = self.counters("kl_in_plan", "metal")
        self.assertEqual(resident - xent[0], 2 * 2)
        self.assertEqual(drains - xent[1], 2 * 2)

    def test_a_range_on_the_cpu_is_resident_and_waits_for_nothing(self):
        """The two counters are different things. Where the GPU cannot hold
        the source model beside the arena (here a working set squeezed by
        SEEML_METAL_WORKING_SET to a page above the arena and rodata), a
        program that reads it — every program of an adapter-only plan —
        runs on the CPU sub-backend whole: each instruction is CPU-resident,
        and none waits, because nothing was encoded for it to wait on."""
        import frontier_exec as fx
        source = os.path.join(self.dir, "decoder.smf")
        if self.counters("xent_adapter_only", "metal", source) is None:
            self.skipTest("no Metal device")
        parsed = fx.Plan.load(self.plans["xent_adapter_only"])
        page = 16384

        def pages(n):
            return (n + page - 1) // page * page
        limit = pages(parsed.arena_size) + pages(parsed.rodata_size) + page
        self.assertGreater(pages(os.path.getsize(source)), page)
        squeezed = dict(os.environ, SEEML_METAL_WORKING_SET=str(limit))
        with unittest.mock.patch.dict(os.environ, squeezed):
            resident, drains = self.counters("xent_adapter_only", "metal",
                                             source)
        self.assertEqual(resident, 2 * len(parsed.sections["train"]))
        self.assertEqual(drains, 0)
        # With room for the source model the same plan is the GPU's.
        self.assertEqual(self.counters("xent_adapter_only", "metal", source),
                         (0, 0))


@unittest.skipIf(np is None, "NumPy not installed")
@unittest.skipUnless(HAVE_CPP, f"no built seeml tools under {BUILD}")
class LedgerTest(Fixtures):
    def main(self, *argv):
        """tool/plan_cost.py's exit status and what it printed."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = tool.main(list(argv))
        return status, out.getvalue()

    def test_the_fixture_plans_cost_what_the_ledger_says(self):
        with open(tool.LEDGER) as f:
            committed = json.load(f)["fixtures"]
        measured = {name: tool.fixture_entry(PROBE, path)
                    for name, path in self.plans.items()}
        moved = tool.ledger_diff(committed, measured)
        self.assertEqual(moved, [], "the fixture plans' cost moved:\n  " +
                         "\n  ".join(moved) + "\nif the change is meant, run "
                         "`python3 tool/plan_cost.py ledger --update` and "
                         "commit the diff")

    def test_the_ledger_command_checks_and_refuses_a_moved_number(self):
        status, out = self.main("ledger", "--compiler", COMPILER, "--probe",
                                PROBE)
        self.assertEqual(status, 0, out)
        self.assertIn("the ledger holds (%d fixture(s))" % len(tool.FIXTURES),
                      out)
        with open(tool.LEDGER) as f:
            ledger = json.load(f)
        ledger["fixtures"]["ctx_kl"]["sections"]["train"]["bytes_read"] -= 4
        moved = os.path.join(self.dir, "moved.json")
        with open(moved, "w") as f:
            json.dump(ledger, f)
        status, out = self.main("ledger", "--ledger", moved, "--compiler",
                                COMPILER, "--probe", PROBE)
        self.assertEqual(status, 1)
        self.assertIn("ctx_kl: train bytes_read", out)
        self.assertIn("ledger --update", out)
        # --update rewrites exactly the committed file's bytes.
        again = os.path.join(self.dir, "again.json")
        status, out = self.main("ledger", "--update", "--ledger", again,
                                "--compiler", COMPILER, "--probe", PROBE)
        self.assertEqual(status, 0, out)
        with open(again, "rb") as a, open(tool.LEDGER, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_compare_says_where_two_plans_differ(self):
        status, out = self.main("compare", self.plans["xent"],
                                self.plans["xent_adapter_only"], "--probe",
                                PROBE)
        self.assertEqual(status, 1)
        self.assertIn("rodata_bytes_read", out)
        self.assertNotIn("gemm", out)  # no row differs, only where it reads
        status, out = self.main("compare", self.plans["xent"],
                                self.plans["xent"], "--probe", PROBE)
        self.assertEqual((status, out), (0, "the two plans cost the same\n"))
        status, out = self.main("compare", self.plans["xent"],
                                self.plans["ctx_kl"], "--probe", PROBE)
        self.assertEqual(status, 1)
        self.assertIn("ctx_kl.fwd         absent -> 1 x", out)
        status, out = self.main("show", self.plans["ctx_kl"], "--probe", PROBE)
        self.assertEqual(status, 0)
        self.assertIn("train: 195 instruction(s)", out)
        self.assertIn("ctx_kl.bwd", out)

    def test_a_refused_plan_is_exit_one(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            status, _ = self.main("show", os.path.join(self.dir, "decoder.smf"),
                                  "--probe", PROBE)
        self.assertEqual(status, 1)
        self.assertIn("not a .seeu plan", err.getvalue())


if __name__ == "__main__":
    unittest.main()
