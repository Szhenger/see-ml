"""Tests for tool/frontier_exec.py, the frontier reference executor (P4, #78).

Three tiers, each skipping cleanly where its dependency is absent:

  stdlib   the .seeu reader, the f32 LR schedule, the feeder's RNG;
  numpy    the interpreter against ITSELF: every backward opcode against a
           central finite difference of its forward opcode, run through a
           hand-assembled plan — the oracle must not be trusted because it
           agrees with the C++ runtime, only if it is right on its own;
  C++      the differential suite: a fixture matrix compiled by
           seeml-update-compile (every loss, optimizer, storage precision,
           gradient accumulation, fused and unfused epilogues, both model
           families) and compared instruction by instruction against
           seeml-plan-probe. Needs the built tools: SEEML_BUILD_DIR, else
           ./build.

    python3 -m unittest discover -s test/tool -p '*_test.py'
"""

import contextlib
import io
import json
import math
import os
import re
import struct
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool"))

import frontier_exec as fx  # noqa: E402

try:
    import numpy as np
except ImportError:  # the torch-free CI tier
    np = None

BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
COMPILER = os.path.join(BUILD, "seeml-update-compile")
PROBE = os.path.join(BUILD, "seeml-plan-probe")
HAVE_CPP = all(os.path.isfile(p) and os.access(p, os.X_OK)
               for p in (COMPILER, PROBE))


def assemble(arena_size, train=(), persistent=b"", rodata=b"", programs=None,
             **header):
    """A minimal .seeu blob around hand-written instructions that the
    device's load contract accepts (CR2 #143): the I/O slots it demands sit
    in an 8-byte trailer past the caller's `arena_size` bytes — the staged
    input slot one float at `arena_size`, the loss slot at `arena_size + 4`
    — and rodata starts 16-aligned. `programs` adds step / eval / merge
    streams (a step program brings the grad_accum_steps = 2 that the
    contract pairs with it). The plan hash is left zero: the Python reader
    does not seal, only the C++ probe does."""
    programs = {"train": list(train), **(programs or {})}
    fields = dict.fromkeys(fx._HEADER_FIELDS, 0)
    fields.update(magic=fx.SEEU_MAGIC, version=fx.SEEU_NEWEST,
                  arena_size=arena_size + 8, persistent_size=len(persistent),
                  persist_init_size=len(persistent), input_ref=arena_size,
                  input_floats=1, label_ref=fx.NULL_REF,
                  loss_ref=arena_size + 4, lr=1e-3, beta1=0.9, beta2=0.999,
                  eps=1e-8, batch=1,
                  grad_accum_steps=2 if programs.get("step") else 0)
    fields.update(header)
    body = b""
    for name in fx.SECTIONS:
        ops = programs.get(name, ())
        fields[name + "_instr_offset"] = fx._HEADER.size + len(body)
        fields[name + "_instr_count"] = len(ops)
        body += b"".join(fx._INSTRUCTION.pack(op, flags, imm[0] if imm else 0,
                                              *src, *out)
                         for op, flags, src, out, *imm in ops)
    fields["persist_init_offset"] = fx._HEADER.size + len(body)
    pad = -(fields["persist_init_offset"] + len(persistent)) % 16
    fields["rodata_offset"] = (fields["persist_init_offset"] +
                               len(persistent) + pad)
    fields["rodata_size"] = len(rodata)
    head = fx._HEADER.pack(*(fields[name] for name in fx._HEADER_FIELDS))
    return bytearray(head + body + persistent + bytes(pad) + rodata)


def with_header(blob, **fields):
    """`blob` with header fields rewritten after assembly — the fields
    assemble() derives from the layout included."""
    head = dict(zip(fx._HEADER_FIELDS, fx._HEADER.unpack_from(blob, 0)))
    head.update(fields)
    out = bytearray(blob)
    out[:fx._HEADER.size] = fx._HEADER.pack(
        *(head[name] for name in fx._HEADER_FIELDS))
    return out


N = fx.NULL_REF


class ReaderTest(unittest.TestCase):
    def test_header_round_trip_and_sections(self):
        blob = assemble(64, train=[(19, 0, (0, fx.f32_bits(2.5), N, N),
                                    (4, 0, 0))], persistent=b"\1" * 8)
        plan = fx.Plan(blob)
        self.assertEqual((plan.version, plan.arena_size, plan.input_ref,
                          plan.loss_ref), (fx.SEEU_NEWEST, 72, 64, 68))
        self.assertEqual(len(plan.sections["train"]), 1)
        self.assertEqual(plan.sections["train"][0].opcode, 19)
        self.assertEqual(plan.initial_arena()[:9], b"\1" * 8 + b"\0")
        self.assertEqual(plan.histogram(), {"fill": {"train": 1}})

    def test_refuses_what_it_cannot_prove(self):
        blob = assemble(64)
        for mutate, message in (
                (lambda b: b.__setitem__(slice(0, 4), b"NOPE"), "not a .seeu"),
                (lambda b: b.__setitem__(slice(4, 8), struct.pack("<I", 99)),
                 "version 99"),
                (lambda b: b.__delitem__(slice(100, None)), "truncated")):
            bad = bytearray(blob)
            mutate(bad)
            with self.assertRaisesRegex(fx.PlanError, message):
                fx.Plan(bad)
        with self.assertRaisesRegex(fx.PlanError,
                                    "plan section out of bounds"):
            fx.Plan(with_header(assemble(64), eval_instr_offset=10 ** 9,
                                eval_instr_count=1))

    def test_refuses_every_header_the_device_refuses(self):
        """CR2 #143: PlanHeaderViolation rule for rule, in the device's
        order and words — the N04 slot rules and the N05 rodata alignment
        the reader used to skip among them. Each case breaks one rule of a
        plan the device accepts; where a case breaks two, the first in the
        device's order is the one named."""
        good = assemble(64, rodata=bytes(16))
        fx.Plan(good)
        head = dict(zip(fx._HEADER_FIELDS, fx._HEADER.unpack_from(good, 0)))
        rodata = head["rodata_offset"]
        r, s = fx.RODATA_BIT, fx.SOURCE_BIT
        stepped = assemble(64, programs={"step": [(0, 0, (N, N, N, N),
                                                   (0, 0, 0))]})
        fx.Plan(stepped)
        cases = (
            (good, dict(train_instr_count=1 << 58),
             "plan section size overflows"),
            (good, dict(emit_count=1 << 61), "plan section size overflows"),
            # Misaligned AND past the file's end: alignment is checked first.
            (good, dict(rodata_offset=rodata + 4),
             "rodata section is not 16-byte aligned"),
            (good, dict(eval_instr_offset=10 ** 9, eval_instr_count=1),
             "plan section out of bounds"),
            (good, dict(emit_table_offset=len(good), emit_count=1),
             "plan section out of bounds"),
            (good, dict(rodata_size=len(good)), "plan section out of bounds"),
            (good, dict(version=10, gemm_tile_n=8),
             "plan carries GEMM tile fields below v11"),
            (good, dict(gemm_tile_k=6), "plan gemm_tile_k 6 is not a "
             "multiple of the kernel's 4-wide unroll"),
            (good, dict(grad_accum_steps=2),
             "plan step program presence disagrees with grad_accum_steps"),
            # #223: bounded, on a plan whose step program pairs with it.
            (stepped, dict(grad_accum_steps=65537),
             "plan grad_accum_steps 65537 exceeds the bound of 65536"),
            (stepped, dict(version=8),
             "pre-v9 plan carries gradient-accumulation fields"),
            (good, dict(batch=0), "plan batch size is zero"),
            (good, dict(input_floats=0), "plan input width is zero"),
            (good, dict(arena_size=(1 << 64) - 1), "arena size overflows"),
            (good, dict(persistent_size=73),
             "persistent segment exceeds arena"),
            (good, dict(lr=0.0),
             "plan header lr is not a finite value in its range"),
            (good, dict(input_ref=s | 64), "plan input slot out of bounds"),
            (good, dict(input_ref=r | 64), "plan input slot out of bounds"),
            (good, dict(input_ref=66), "plan input slot out of bounds"),
            (good, dict(input_ref=72), "plan input slot out of bounds"),
            (good, dict(input_floats=1 << 62),
             "plan input slot out of bounds"),
            (good, dict(label_kind=1, label_ref=r, label_bytes=4),
             "plan label slot out of bounds"),
            (good, dict(label_kind=1, label_ref=s, label_bytes=4),
             "plan label slot out of bounds"),
            (good, dict(label_kind=1, label_ref=2, label_bytes=4),
             "plan label slot out of bounds"),
            (good, dict(label_kind=1, label_ref=0, label_bytes=73),
             "plan label slot out of bounds"),
            (good, dict(loss_ref=fx.NULL_REF), "plan loss slot out of bounds"),
            (good, dict(loss_ref=s | 68), "plan loss slot out of bounds"),
            (good, dict(loss_ref=70), "plan loss slot out of bounds"),
            # The data contract (v22).
            (good, dict(version=21, tokenizer_hash=1),
             "plan carries data-contract fields below v22"),
            (good, dict(data_flags=16), "plan data_flags carries unknown bits"),
            # The metadata section (v23): the flag below its version, and
            # the flag over a plan that carries no section.
            (good, dict(version=22, data_flags=8),
             "plan carries a metadata section below v23"),
            (good, dict(data_flags=8), "plan metadata section"),
            (good, dict(data_flags=4),
             "plan header val_frac is not a finite value in its range"),
            (good, dict(data_flags=4, val_frac_bits=0x3F800000),  # 1.0
             "plan header val_frac is not a finite value in its range"),
            (good, dict(split_seed=5),
             "plan carries split fields without the split flag"),
            (good, dict(data_flags=2), "plan pins a corpus without its hash"),
            # VerifyPlanContract's own rule, after PlanHeaderViolation's: the
            # schedule and optimizer words each name an enumerator. An
            # unknown schedule would otherwise train at a constant rate.
            (good, dict(lr_schedule=2),
             "plan header lr_schedule 2 is not a known schedule"),
            (good, dict(lr_schedule=0xFFFFFFFF),
             "plan header lr_schedule 4294967295 is not a known schedule"),
            (good, dict(optimizer_kind=2),
             "plan header optimizer_kind 2 is not a known optimizer"),
            # Both broken: the header rules come first, then the schedule.
            (good, dict(lr=0.0, lr_schedule=2),
             "plan header lr is not a finite value in its range"),
            (good, dict(lr_schedule=2, optimizer_kind=2),
             "plan header lr_schedule 2 is not a known schedule"))
        for base, fields, message in cases:
            with self.subTest(**{k: repr(v) for k, v in fields.items()}):
                with self.assertRaisesRegex(fx.PlanError, re.escape(message)):
                    fx.Plan(with_header(base, **fields))
        # What the rules leave alone: an empty rodata section's offset, the
        # label slot of a plan that stages no labels, a 16-aligned rodata
        # the compiler did not put on a page, and the persist image shorter
        # than the persistent segment (the engine copies it over zeros).
        fx.Plan(with_header(good, rodata_size=0, rodata_offset=rodata + 4))
        fx.Plan(with_header(good, label_kind=0, label_ref=r | 3))
        for known in (0, 1):  # every enumerator of either word
            fx.Plan(with_header(good, lr_schedule=known))
            fx.Plan(with_header(good, optimizer_kind=known))
        self.assertNotEqual(rodata % fx.formats.RODATA_ALIGNMENT, 0)
        short = fx.Plan(with_header(assemble(64, persistent=b"\7" * 8),
                                    persistent_size=16))
        self.assertEqual(bytes(short.initial_arena()[:17]),
                         b"\7" * 8 + bytes(9))

    def test_refuses_the_ctx_kl_words_the_device_refuses(self):
        """Context distillation (v28): the pair's words as the validator
        holds them — T finite in [1e-3, 1e3], the scale finite and
        positive, 1 <= k <= min(256, C) — and the loader's scan: every
        59/60 names one class count and one temperature."""
        bits, nan = fx.f32_bits, float("nan")

        def ctx(op, t=1.5, scale=2.25, k=2, c=4, rows=1, **header):
            word = bits(scale) << 32 | bits(t)
            return (op, 0, (0, 16, 32, 48), (rows << 32 | c, word, k))

        def plan(*ops, **header):
            # The executor contract (SoftTeacherBlockIsStaged, below): the
            # pair's soft operand is the staged label slot, sized for its
            # k, and the eval program scores on the block too.
            fields, programs = {}, None
            if ops:
                rows, k = ops[0][3][0] >> 32, ops[0][3][2] & 0xFFFFFFFF
                fields = dict(label_kind=fx.LABEL_KIND_SOFT_TEACHER,
                              label_ref=16, label_bytes=rows * (8 + 8 * k),
                              batch=rows)
                programs = {"eval": [(59,) + ops[0][1:]]}
            fields.update(header)
            # 4096 bytes: room for the widest block here (k = 256).
            return fx.Plan(assemble(4096, train=list(ops), programs=programs,
                                    **fields))
        for op in (59, 60):
            for ok in ({}, {"t": 1e-3}, {"t": 1e3}, {"k": 4}, {"k": 1},
                       {"k": 256, "c": 300}):
                plan(ctx(op, **ok))
            for bad, says in (
                    ({"t": 0.0}, "temperature"), ({"t": nan}, "temperature"),
                    ({"t": 1e4}, "temperature"), ({"t": -1.5}, "temperature"),
                    # bits(0.0) == 0: the zero high word, no explicit
                    # scale — refused, never read as 1.0 (pre-v8 KL).
                    ({"scale": 0.0}, "loss scale"),
                    ({"scale": -0.0}, "loss scale"),
                    ({"scale": nan}, "loss scale"),
                    ({"scale": float("inf")}, "loss scale"),
                    ({"scale": -2.25}, "loss scale"),
                    ({"k": 0}, "top-k"), ({"k": 5}, "top-k"),
                    ({"k": 257, "c": 300}, "top-k"),
                    ({"k": 1 << 32 | 2}, "top-k")):
                with self.subTest(op=op, **bad), \
                        self.assertRaisesRegex(fx.PlanError, says):
                    plan(ctx(op, **bad))
            with self.assertRaisesRegex(fx.PlanError, "pre-v28"):
                plan(ctx(op), version=27)
        both = plan(ctx(59), ctx(60))
        self.assertEqual((both.soft_classes, both.soft_temperature_bits),
                         (4, bits(1.5)))
        self.assertEqual((plan().soft_classes, plan().soft_temperature_bits),
                         (0, 0))
        with self.assertRaisesRegex(fx.PlanError, "class count"):
            plan(ctx(59), ctx(60, c=5))
        with self.assertRaisesRegex(fx.PlanError, "temperature"):
            plan(ctx(59), ctx(60, t=2.0))
        # The executor contract's rules for the pair (contract.cc,
        # SoftTeacherBlockIsStaged; review 2026-12-14): a plan the device
        # refuses at load is refused here, in every program — the oracle
        # had run each of these, the wrong-k one reading the teacher's ids
        # as its probabilities.
        staged = dict(label_kind=fx.LABEL_KIND_SOFT_TEACHER, label_ref=16,
                      label_bytes=8 + 8 * 2, batch=1)
        ok = ctx(59)
        for fields, ops, says in (
                # (class labels with their own slot width: a class-label
                # header, refused by the pair)
                (dict(staged, label_kind=1, label_bytes=4), [ok],
                 "without the soft teacher block"),
                (dict(staged, label_kind=0), [ok],
                 "without the soft teacher block"),
                (dict(staged, label_ref=20), [ok],
                 "not the plan's staged label slot"),
                (dict(staged, batch=2, label_bytes=2 * 24), [ok],
                 "row count disagrees with the plan batch"),
                (dict(staged, label_bytes=8 + 8 * 3), [ok],
                 "does not hold the soft teacher block of ctx_kl's top-k 2"),
                (staged, [], "do not both carry a ctx_kl")):
            for program in ("train", "eval"):
                other = "eval" if program == "train" else "train"
                programs = {program: ops, other: [ok]}
                with self.subTest(says=says, program=program), \
                        self.assertRaisesRegex(fx.PlanError, says):
                    fx.Plan(assemble(256, train=programs["train"],
                                     programs={"eval": programs["eval"]},
                                     **fields))
        # A step or merge program's pair is held to the same slot.
        with self.assertRaisesRegex(fx.PlanError, "merge #0: the soft "
                                    "teacher block is not the plan's staged"):
            fx.Plan(assemble(256, train=[ok], programs={
                "eval": [ok], "merge": [(60, 0, (0, 48, 32, 64), ok[3])]},
                **staged))
        fx.Plan(assemble(256, train=[ok], programs={"eval": [ok]}, **staged))

    def test_the_staged_slots_are_apart(self):
        """The input, label and loss slots are pairwise disjoint (review
        2026-12-14): each is trusted for what the feeder proved about the
        values it stages there, and the feeder writes the inputs, then the
        labels — so an input slot laid over a soft teacher block would hold
        probability bits where the embedding gather reads token ids. In
        bounds one by one was not enough."""
        def plan(**fields):
            base = dict(input_ref=0, input_floats=4, label_kind=1, batch=4,
                        label_ref=16, label_bytes=16, loss_ref=32)
            base.update(fields)
            # (a plan that stages class labels carries the loss they are for)
            loss = [(11, 0, (N, base["label_ref"], N, N), (4, 8, 0))]
            return fx.Plan(assemble(
                64, train=loss if base["label_kind"] == 1 else [], **base))
        plan()  # [0, 16) | [16, 32) | [32, 36): apart
        for fields, says in (
                (dict(input_ref=8), "input and label slots overlap"),
                (dict(input_ref=28), "input and label slots overlap"),
                (dict(label_ref=12), "input and label slots overlap"),
                (dict(input_ref=16), "input and label slots overlap"),
                (dict(loss_ref=12), "input and loss slots overlap"),
                (dict(loss_ref=0), "input and loss slots overlap"),
                (dict(loss_ref=16), "label and loss slots overlap"),
                (dict(loss_ref=28), "label and loss slots overlap")):
            with self.subTest(**fields), \
                    self.assertRaisesRegex(fx.PlanError, says):
                plan(**fields)
        # A plan that stages no labels has no label slot to keep apart, and
        # slots that only touch are apart.
        plan(label_kind=0, label_ref=0, label_bytes=16)
        plan(input_ref=0, label_ref=16, loss_ref=36)
        # The soft teacher block: an input slot over its probabilities.
        with self.assertRaisesRegex(fx.PlanError,
                                    "input and label slots overlap"):
            plan(label_kind=fx.LABEL_KIND_SOFT_TEACHER, label_ref=16,
                 label_bytes=24, input_ref=28, input_floats=1, loss_ref=44)

    def test_the_staged_slots_are_the_feeders_alone(self):
        """The merge program runs with nothing staged (review 2026-12-15),
        so a staged slot must be reachable by the feeder only and hold
        every row an instruction reads: the persistent image initializes
        the persistent segment and no more, the staged slots lie above
        that segment (a checkpoint restores it), a token plan's input slot
        holds one id per batch row and a class label slot one label per
        batch row. An image laid over the label slot was an out-of-bounds
        write through the softmax backward, from a plan every range check
        passed."""
        def plan(**fields):
            # persistent [0, 64) | input [64, 80) | labels [80, 96) | loss
            base = dict(batch=4, input_kind=1, seq_len=2, input_ref=64,
                        input_floats=4, label_kind=1, label_ref=80,
                        label_bytes=16, loss_ref=96)
            base.update(fields)
            # (class labels come with a loss, token ids with a table)
            ops = [(41, 0, (base["input_ref"], N, N, N), (4, 8 << 32 | 4, 0))
                   ] if base["input_kind"] == 1 else []
            if base["label_kind"] == 1:
                ops.append((11, 0, (N, base["label_ref"], N, N), (4, 8, 0)))
            return fx.Plan(assemble(128, train=ops, persistent=bytes(64),
                                    **base))
        plan()
        for fields, says in (
                (dict(persistent_size=48),
                 "persistent image exceeds the persistent segment"),
                (dict(persistent_size=80, persist_init_size=0),
                 "input slot lies in the persistent segment"),
                (dict(persistent_size=68, persist_init_size=0),
                 "input slot lies in the persistent segment"),
                (dict(label_ref=32),
                 "label slot lies in the persistent segment"),
                (dict(input_floats=3),
                 "token plan input slot does not hold one id per batch row"),
                (dict(input_floats=5, label_ref=84, loss_ref=100),
                 "token plan input slot does not hold one id per batch row"),
                (dict(label_bytes=12),
                 "label slot does not hold one class id per batch row"),
                (dict(label_bytes=20, loss_ref=100),
                 "label slot does not hold one class id per batch row")):
            with self.subTest(**fields), \
                    self.assertRaisesRegex(fx.PlanError, says):
                plan(**fields)
        # What the rules leave alone: a label slot nothing stages, feature
        # rows of any width, dense labels of any width.
        plan(label_kind=0, label_ref=32)
        plan(input_kind=0, seq_len=0, input_floats=8, label_ref=96,
             loss_ref=112)
        plan(label_kind=2, label_bytes=32, loss_ref=112)

    def test_refuses_the_immediates_the_device_refuses(self):
        """CR1 #142's validator and load-contract rules, held by the reader
        too: a plan the device refuses neither trains nor diffs here."""
        bits, nan = fx.f32_bits, float("nan")

        def plan(*ops, rodata=b"", **header):
            return fx.Plan(assemble(64, train=list(ops), rodata=rodata,
                                    **header))

        def clip(t):
            return (28, 0, (0, t, N, N), (2, 0, 0))
        plan(clip(bits(1.0)))
        for t in (bits(0.0), bits(-1.0), bits(nan), bits(1.0) | 1 << 32):
            with self.assertRaisesRegex(fx.PlanError, "clip_norm threshold"):
                plan(clip(t))

        def kl(word):
            return (15, 0, (0, 16, 32, 48), (64, 1 << 32 | 2, word))
        plan(kl(bits(4.0) << 32 | bits(2.0)))
        plan(kl(bits(fx.formats.KL_TEMPERATURE_MIN)))
        plan(kl(bits(fx.formats.KL_TEMPERATURE_MAX)))
        for t in (0.0, -2.0, nan, 1e4, 1e-4):
            with self.assertRaisesRegex(fx.PlanError, "temperature"):
                plan(kl(bits(t)))
        with self.assertRaisesRegex(fx.PlanError, "pre-v8"):
            plan(kl(bits(4.0) << 32 | bits(2.0)), version=7)

        def acc(alpha):
            return (4, 0, (0, 16, 32, alpha), (2, 2, 2))
        for alpha in (bits(2.0), bits(-0.5), bits(0.0)):
            plan(acc(alpha))
        for alpha in (bits(nan), bits(float("inf")), bits(2.0) | 1 << 32):
            with self.assertRaisesRegex(fx.PlanError, "accumulating GEMM"):
                plan(acc(alpha))

        # The standalone scale's alpha (in[2]) and the fill's value (in[1]):
        # finite, the high word zero; zero is a value, the null ref is not.
        def scale(alpha):
            return (9, 0, (0, 16, alpha, N), (4, 0, 0))

        def fill(value):
            return (19, 0, (0, value, N, N), (4, 0, 0))
        for ok in (bits(2.0), bits(-0.5), bits(0.0), bits(0.0) | 1 << 31):
            plan(scale(ok))
            plan(fill(ok))
        for bad in (bits(nan), bits(float("inf")), bits(float("-inf")),
                    bits(2.0) | 1 << 40, N):
            with self.assertRaisesRegex(fx.PlanError, "scale alpha"):
                plan(scale(bad))
            with self.assertRaisesRegex(fx.PlanError, "fill value"):
                plan(fill(bad))

        # The rotary base: the rope forward and backward carry it in
        # out[2], the angle table in out[1].
        def rope(op, base):
            if op == 45:
                return (45, 0, (0, N, N, N), (2 << 32 | 2, base, 0))
            return (op, 0, (0, 16, N, N), (1 << 32 | 2, 1 << 32 | 2, base))
        for op in (33, 34, 45):
            plan(rope(op, bits(10000.0)))
            for base in (bits(1.0), bits(0.0), bits(-2.0), bits(nan),
                         bits(float("inf")), bits(10000.0) | 1 << 32):
                with self.assertRaisesRegex(fx.PlanError, "rotary base"):
                    plan(rope(op, base))

        def q8(scale, flags=0):
            return (29, flags, (0, fx.RODATA_BIT, 16, scale), (1, 2, 2))
        plan(q8(bits(0.5)), rodata=bytes(16))
        for scale in (bits(0.0), bits(nan), bits(-0.5), N):
            with self.assertRaisesRegex(fx.PlanError, "dequant scale"):
                plan(q8(scale), rodata=bytes(16))
        col = fx.formats.FLAG_Q8_COL_SCALE
        good = bytes(16) + struct.pack("<2f", 0.5, 0.25)
        plan(q8(fx.RODATA_BIT | 16, col), rodata=good)
        with self.assertRaisesRegex(fx.PlanError, "column scale 1"):
            plan(q8(fx.RODATA_BIT | 16, col),
                 rodata=bytes(16) + struct.pack("<2f", 0.5, nan))
        with self.assertRaisesRegex(fx.PlanError, "outside the rodata"):
            plan(q8(fx.RODATA_BIT | 64, col), rodata=good)

        step = (17, 0, (0, 16, N, N), (4, bits(1.0), 0))
        plan(step)
        with self.assertRaisesRegex(fx.PlanError, "pre-v12"):
            plan(step, version=11)
        with self.assertRaisesRegex(fx.PlanError, "clip threshold"):
            plan((17, 0, (0, 16, N, N), (4, bits(nan), 0)))

        for name, value in (("lr", nan), ("lr", 0.0), ("beta1", 1.0),
                            ("beta2", nan), ("eps", 0.0),
                            ("weight_decay", -0.01), ("clip_norm", -1.0),
                            ("min_lr_factor", 1.5)):
            with self.assertRaisesRegex(fx.PlanError, f"header {name}"):
                plan(**{name: value})

        # The imm word: a norm forward's epsilon, an f32 GEMM's alpha, and
        # nothing anywhere else.
        def rms(eps):
            return (31, 0, (0, 16, 32, 48), (1 << 32 | 4, 0, 0), eps)
        plan(rms(bits(1e-6)))
        for eps in (bits(0.0) | 1 << 31, bits(-1e-6), bits(nan)):
            with self.assertRaisesRegex(fx.PlanError, "epsilon"):
                plan(rms(eps))

        def gemm(alpha, flags=0):
            return (1, flags, (0, 16, 32, N), (1, 1, 1), alpha)
        plan(gemm(bits(0.5)))
        for alpha in (bits(0.0) | 1 << 31, bits(nan)):
            with self.assertRaisesRegex(fx.PlanError, "GEMM alpha"):
                plan(gemm(alpha))
        with self.assertRaisesRegex(fx.PlanError, "relaxed"):
            plan(gemm(bits(0.5), fx.formats.FLAG_RELAXED))
        with self.assertRaisesRegex(fx.PlanError, "does not define"):
            plan(gemm(bits(0.5)), version=18)
        with self.assertRaisesRegex(fx.PlanError, "does not define"):
            plan((19, 0, (0, bits(2.5), N, N), (4, 0, 0), 1))

        # A fused map's immediates: finite where a scale stage reads one,
        # zero where none does.
        def fused(imm):
            return (46, 0, (0, N, N, 16), (4, 0x03, imm))
        plan(fused(bits(2.0)))
        with self.assertRaisesRegex(fx.PlanError, "fused immediate 0"):
            plan(fused(bits(nan)))
        with self.assertRaisesRegex(fx.PlanError, "fused immediate 1"):
            plan(fused(bits(2.0) << 32 | bits(2.0)))

    def test_every_opcode_of_the_abi_is_interpreted(self):
        # source/plan/instruction.h is the ABI; a new opcode there must fail
        # here until the interpreter learns it.
        with open(os.path.join(REPO, "source/plan/instruction.h")) as f:
            text = f.read()
        body = text[text.index("enum class OpCode"):text.index("};")]
        declared = sorted(int(line.split("=")[1].split(",")[0])
                          for line in body.splitlines()
                          if line.strip().startswith("k") and "=" in line)
        self.assertEqual(declared, sorted(fx.INTERPRETER))

    def test_cosine_schedule_matches_the_engine(self):
        plan = fx.Plan(assemble(64, lr_schedule=1, warmup_steps=4,
                                default_steps=24, min_lr_factor=0.1, lr=2e-3))
        base = fx.f32(2e-3)
        self.assertAlmostEqual(plan.effective_lr(2), base / 2, places=9)
        self.assertEqual(plan.effective_lr(4), base)       # end of warmup
        self.assertAlmostEqual(plan.effective_lr(14),       # cosine midpoint
                               base * (0.1 + 0.9 * 0.5), places=9)
        self.assertEqual(plan.effective_lr(24), fx.f32(base * fx.f32(0.1)))
        self.assertEqual(plan.effective_lr(500), plan.effective_lr(24))
        self.assertEqual(fx.Plan(assemble(64)).effective_lr(7), fx.f32(1e-3))

    def test_splitmix64_reference_vector(self):
        # The published splitmix64 stream for seed 1234567.
        state, out = 1234567, []
        for _ in range(3):
            state, z = fx._splitmix64(state)
            out.append(z)
        self.assertEqual(out, [6457827717110365317, 3203168211198807973,
                               9817491932198370423])


@unittest.skipIf(np is None, "NumPy not installed")
class InterpreterSelfCheck(unittest.TestCase):
    """Backward opcodes against finite differences of forward opcodes."""

    def run_ops(self, arena_floats, instructions, values, header=None):
        # A plan that stages the soft teacher block (`header`) scores on it
        # too: its eval program carries the train program's first ctx_kl.
        pair = [i for i in instructions if i[0] in (59, 60)]
        programs = {"eval": pair[:1]} if pair else None
        plan = fx.Plan(assemble(4 * arena_floats, train=instructions,
                                programs=programs, **(header or {})))
        ex = fx.Executor(plan, fx.NumpyBackend("float64"))
        for off, array in values.items():
            ex.mem.stage(4 * off, np.asarray(array, "<f4").tobytes())
        ex.execute("train")
        return np.frombuffer(ex.mem.export(), "<f4").astype(np.float64)

    def check_vjp(self, n_in, n_out, fwd, bwd, x0, extra=None, eps=1e-2,
                  tol=2e-3, header=None):
        """fwd(x_off, y_off) / bwd(dy_off, x_off, dx_off) build instructions;
        asserts dx == J^T dy with J from central differences in f32-safe
        steps. Layout: x | y | dy | dx | scratch."""
        rng = np.random.default_rng(7)
        dy = rng.standard_normal(n_out)
        x_off, y_off, dy_off, dx_off = 0, n_in, n_in + n_out, n_in + 2 * n_out
        size = 2 * n_in + 2 * n_out + 4096
        base = {x_off: x0, dy_off: dy}
        base.update(extra or {})

        def forward(x):
            vals = dict(base)
            vals[x_off] = x
            return self.run_ops(size, fwd(x_off, y_off), vals, header)[
                y_off:y_off + n_out]
        out = self.run_ops(size, fwd(x_off, y_off) + bwd(dy_off, x_off,
                                                         dx_off, y_off), base,
                           header)
        dx = out[dx_off:dx_off + n_in]
        numeric = np.zeros(n_in)
        for i in range(n_in):
            step = np.zeros(n_in)
            step[i] = eps
            numeric[i] = np.dot(dy, forward(x0 + step) -
                                forward(x0 - step)) / (2 * eps)
        scale = max(np.abs(numeric).max(), 1e-6)
        self.assertLess(np.abs(dx - numeric).max() / scale, tol)

    SCRATCH = 3000  # float offset of side outputs (cached statistics, P)

    @staticmethod
    def labels_at(offset, rows):
        """The header of a plan that stages `rows` class labels at float
        `offset`: what a cross-entropy may read as labels."""
        return dict(label_kind=1, label_ref=4 * offset, label_bytes=4 * rows,
                    batch=rows)

    def test_activations(self):
        x0 = np.linspace(-2.5, 2.5, 12)
        for f, b in ((7, 8), (22, 23), (24, 25)):
            self.check_vjp(
                12, 12,
                lambda x, y, f=f: [(f, 0, (4 * x, 4 * y, N, N), (12, 0, 0))],
                lambda dy, x, dx, y, b=b: [(b, 0, (4 * dy, 4 * x, 4 * dx, N),
                                            (12, 0, 0))],
                x0 + 0.013)  # keep ReLU's kink off the difference stencil

    def test_gelu_backward_survives_saturation(self):
        out = self.run_ops(16, [(23, 0, (0, 8, 16, N), (2, 0, 0))],
                           {0: [1.0, 1.0], 2: [3e12, -3e12]})
        self.assertEqual(list(out[4:6]), [1.0, 0.0])

    def test_norms(self):
        rows, dim, s = 3, 8, self.SCRATCH
        rng = np.random.default_rng(3)
        x0 = rng.standard_normal(rows * dim)
        gamma = {s: rng.standard_normal(dim), s + dim: rng.standard_normal(dim)}
        nd = rows << 32 | dim
        self.check_vjp(
            rows * dim, rows * dim,
            lambda x, y: [(26, 0, (4 * x, 4 * s, 4 * (s + dim), 4 * y),
                           (nd, 4 * (s + 64), 4 * (s + 96)))],
            lambda dy, x, dx, y: [(27, 0, (4 * dy, 4 * x, 4 * s, 4 * dx),
                                   (4 * (s + 64), 4 * (s + 96), nd))],
            x0, gamma)
        self.check_vjp(
            rows * dim, rows * dim,
            lambda x, y: [(31, 0, (4 * x, 4 * s, 4 * y, 4 * (s + 64)),
                           (nd, 0, 0))],
            lambda dy, x, dx, y: [(32, 0, (4 * dy, 4 * x, 4 * s, 4 * dx),
                                   (4 * (s + 64), nd, 0))],
            x0, gamma)

    def test_rope_is_a_rotation_and_its_backward_the_transpose(self):
        b, s, h, d = 2, 5, 2, 6
        n = b * s * h * d
        dims = (b << 32 | s, h << 32 | d, fx.f32_bits(10000.0))
        x0 = np.random.default_rng(5).standard_normal(n)
        out = self.run_ops(3 * n, [(33, 0, (0, 4 * n, N, N), dims),
                                   (34, 0, (4 * n, 8 * n, N, N), dims)],
                           {0: x0})
        np.testing.assert_allclose(out[2 * n:3 * n], x0, atol=2e-6)
        y = out[n:2 * n].reshape(b, s, h, d)
        np.testing.assert_allclose(y[:, 0], x0.reshape(b, s, h, d)[:, 0],
                                   atol=1e-7)  # position 0: identity
        # pair (0, 1) of position 1 turns by exactly one radian
        a, c = x0.reshape(b, s, h, d)[0, 1, 0, :2]
        np.testing.assert_allclose(
            y[0, 1, 0, :2], [a * math.cos(1) - c * math.sin(1),
                             a * math.sin(1) + c * math.cos(1)], atol=1e-6)

    def test_attention_chain(self):
        b, s, h, d = 1, 4, 2, 4
        n, pn, sc = b * s * h * d, b * h * s * s, self.SCRATCH
        bs, hd = b << 32 | s, h << 32 | d
        rng = np.random.default_rng(11)
        k0, v0 = rng.standard_normal(n), rng.standard_normal(n)
        p, dp, ds = sc + 200, sc + 300, sc + 400

        def fwd_q(x, y):   # y = attention(q = x, k, v)
            return [(35, 0, (4 * x, 4 * sc, 4 * (sc + 64), 4 * y),
                     (4 * p, bs, hd))]

        def chain(dy):
            return [(36, 0, (4 * dy, 4 * (sc + 64), 4 * dp, N), (bs, hd, 0)),
                    (38, 0, (4 * p, 4 * dp, 4 * ds, N),
                     ((b * h * s) << 32 | s, 0, 0))]
        extra = {sc: k0, sc + 64: v0}
        self.check_vjp(n, n, fwd_q,
                       lambda dy, x, dx, y: chain(dy) + [
                           (39, 0, (4 * ds, 4 * sc, 4 * dx, N), (bs, hd, 0))],
                       rng.standard_normal(n), extra)

        def fwd_k(x, y):
            return [(35, 0, (4 * sc, 4 * x, 4 * (sc + 64), 4 * y),
                     (4 * p, bs, hd))]
        self.check_vjp(n, n, fwd_k,
                       lambda dy, x, dx, y: chain(dy) + [
                           (40, 0, (4 * ds, 4 * sc, 4 * dx, N), (bs, hd, 0))],
                       rng.standard_normal(n), extra)

        def fwd_v(x, y):
            return [(35, 0, (4 * sc, 4 * (sc + 64), 4 * x, 4 * y),
                     (4 * p, bs, hd))]
        self.check_vjp(n, n, fwd_v,
                       lambda dy, x, dx, y: [
                           (37, 0, (4 * p, 4 * dy, 4 * dx, N), (bs, hd, 0))],
                       rng.standard_normal(n), extra)
        out = self.run_ops(sc + 600, fwd_q(0, n), {0: k0, sc: k0, sc + 64: v0})
        probs = out[p:p + pn].reshape(b * h, s, s)
        np.testing.assert_allclose(probs.sum(-1), 1.0, atol=1e-6)
        self.assertEqual(float(np.triu(probs, 1).max()), 0.0)  # causal

    def test_losses(self):
        rows, classes, sc = 3, 5, self.SCRATCH
        n = rows * classes
        rng = np.random.default_rng(13)
        labels = np.array([1, 4, 0], "<i4").view("<f4")
        seed = {sc: labels, sc + 8: [1.0]}

        def scalar(op, srcs, outs):
            return lambda x, y: [(op, 0, srcs(x, y), outs)]
        self.check_vjp(          # softmax cross-entropy
            n, 1,
            scalar(11, lambda x, y: (4 * x, 4 * sc, 4 * y, 4 * (sc + 16)),
                   (rows, classes, 0)),
            lambda dy, x, dx, y: [(12, 0, (4 * (sc + 16), 4 * sc, 4 * dy,
                                           4 * dx), (rows, classes, 0))],
            rng.standard_normal(n), seed, tol=5e-3,
            header=self.labels_at(sc, rows))
        target = {sc: rng.standard_normal(n)}
        self.check_vjp(          # mean squared error
            n, 1,
            scalar(13, lambda x, y: (4 * x, 4 * sc, 4 * y, N), (n, 0, 0)),
            lambda dy, x, dx, y: [(14, 0, (4 * x, 4 * sc, 4 * dy, 4 * dx),
                                   (n, 0, 0))],
            rng.standard_normal(n), target)
        word = fx.f32_bits(4.0) << 32 | fx.f32_bits(2.0)  # T = 2, scale T^2
        nc = rows << 32 | classes
        self.check_vjp(          # KL distillation against a fixed teacher
            n, 1,
            scalar(15, lambda x, y: (4 * x, 4 * sc, 4 * y, 4 * (sc + 32)),
                   (4 * (sc + 64), nc, word)),
            lambda dy, x, dx, y: [(16, 0, (4 * (sc + 32), 4 * (sc + 64),
                                           4 * dy, 4 * dx), (nc, word, 0))],
            rng.standard_normal(n), target, tol=5e-3)
        # Context distillation (v28): the sparse teacher staged as the
        # label block — labels, ids, probs, rest — with a zero slot.
        soft, k = sc + 96, 2
        probs = np.array([[0.5, 0.2], [0.6, 0.0], [0.3, 0.3]], "<f4")
        block = np.concatenate([
            labels, np.array([[1, 4], [0, 2], [3, 1]], "<i4").view("<f4")
            .ravel(), probs.ravel(),
            (1.0 - probs.astype(np.float64).sum(1)).astype("<f4")])
        word = fx.f32_bits(2.25) << 32 | fx.f32_bits(1.5)  # T = 1.5
        self.check_vjp(          # ctx-kl against the staged sparse teacher
            n, 1,
            scalar(59, lambda x, y: (4 * x, 4 * soft, 4 * y, 4 * (sc + 32)),
                   (nc, word, k)),
            lambda dy, x, dx, y: [(60, 0, (4 * (sc + 32), 4 * soft, 4 * dy,
                                           4 * dx), (nc, word, k))],
            rng.standard_normal(n), {soft: block}, tol=5e-3,
            header=dict(label_kind=fx.LABEL_KIND_SOFT_TEACHER,
                        label_ref=4 * soft, label_bytes=rows * (8 + 8 * k),
                        batch=rows))

    def test_a_confidently_wrong_row_reports_its_own_loss(self):
        # Review 2026-11-25: the loss family read -log(max(p, 1e-12)), so a
        # row whose label's probability underflowed reported 27.63 whatever
        # its logits said. Below the floor the loss is the log-softmax of
        # the row's logits: rows of loss 100 and 50, a mean of 75.
        sc = self.SCRATCH
        labels = np.array([0, 0], "<i4").view("<f4")
        out = self.run_ops(
            sc + 64, [(11, 0, (0, 4 * sc, 4 * 16, 4 * (sc + 16)), (2, 2, 0))],
            {0: [0.0, 100.0, 0.0, 50.0], sc: labels},
            header=self.labels_at(sc, 2))
        self.assertAlmostEqual(out[16], 75.0, places=4)
        masked = np.array([0, -1, 0], "<i4").view("<f4")
        out = self.run_ops(
            sc + 64, [(51, 0, (0, 4 * sc, 4 * 16, 4 * (sc + 16)), (3, 2, 0))],
            {0: [0.0, 100.0, 9.0, -9.0, 0.0, 50.0], sc: masked},
            header=dict(self.labels_at(sc, 3),
                        data_flags=fx.formats.DATA_FLAG_MASKED_LOSS))
        self.assertAlmostEqual(out[16], 75.0, places=4)
        # KL: a teacher certain of the class the student has ruled out.
        word = fx.f32_bits(1.0) << 32 | fx.f32_bits(1.0)
        out = self.run_ops(
            sc + 64, [(15, 0, (0, 4 * 8, 4 * 16, 4 * (sc + 16)),
                       (4 * (sc + 32), 1 << 32 | 2, word))],
            {0: [100.0, 0.0], 8: [0.0, 100.0]})
        self.assertAlmostEqual(out[16], 100.0, places=3)

    def ctx_kl_eval(self, logits, ids, probs, rest, t, after=()):
        """An Executor whose eval program is one ctx-kl forward (N rows of
        C logits at 0, q after them, the label_kind 3 block after q, the
        loss slot the header's), run on the given batch; then `after`."""
        n, c = logits.shape
        k = ids.shape[1]
        q_at, soft_at = 4 * n * c, 8 * n * c
        label_bytes = n * (8 + 8 * k)
        loss_at = soft_at + label_bytes + 4  # assemble's loss slot
        word = fx.f32_bits(t * t) << 32 | fx.f32_bits(t)
        fwd = (59, 0, (0, soft_at, loss_at, q_at), (n << 32 | c, word, k))
        plan = fx.Plan(assemble(
            soft_at + label_bytes, train=[fwd],
            programs={"eval": [fwd, *after]},
            label_kind=fx.LABEL_KIND_SOFT_TEACHER, label_ref=soft_at,
            label_bytes=label_bytes, batch=n))
        ex = fx.Executor(plan, fx.NumpyBackend("float64"))
        ex.mem.stage(0, np.asarray(logits, "<f4").tobytes())
        ex.stage((bytes(4), bytes(4 * n), (
            np.asarray(ids, "<i4"), np.asarray(probs, "<f4"),
            np.asarray(rest, "<f4"))))
        ex.execute("eval")
        return ex

    def test_the_last_loss_instruction_names_the_tail(self):
        """The loader's scan (ScanEvalTail) looks at every eval instruction,
        and the last one that writes the loss slot names the tail: an
        earlier match is overwritten, and a ctx-kl forward that is not the
        program's last instruction leaves the set weighted unless a later
        loss names it. (The oracle returned at the first match.)"""
        n, c, k = 2, 6, 2
        q_at, soft_at = 4 * n * c, 8 * n * c
        label_bytes = n * (8 + 8 * k)
        loss_at = soft_at + label_bytes + 4  # assemble's loss slot
        word = fx.f32_bits(1.0) << 32 | fx.f32_bits(1.0)
        fwd = (59, 0, (0, soft_at, loss_at, q_at), (n << 32 | c, word, k))
        xent = (11, 0, (0, soft_at, loss_at, q_at), (n, c, 0))
        nop = (0, 0, (N, N, N, N), (0, 0, 0))

        def tail(*ops):
            plan = fx.Plan(assemble(
                soft_at + label_bytes, train=[fwd],
                programs={"eval": list(ops)},
                label_kind=fx.LABEL_KIND_SOFT_TEACHER, label_ref=soft_at,
                label_bytes=label_bytes, batch=n))
            return fx.Executor(plan, fx.NumpyBackend("float64"))._eval_tail()
        self.assertEqual(tail(xent, fwd)[0], "ctx_kl")
        self.assertEqual(tail(fwd, xent)[0], "xent")
        self.assertEqual(tail(fwd, nop), ("weighted",))
        self.assertEqual(tail(nop, fwd)[0], "ctx_kl")
        # The softmax's logits are named only when it is last.
        self.assertEqual(tail(fwd, xent)[4], 0)
        self.assertIsNone(tail(fwd, xent, nop)[4])

    def test_the_ctx_kl_tail_scores_a_row_from_its_logits(self):
        """RealRowLoss's kCtxKl rule (the integration fix): a ragged batch's
        real rows are scored as the forward scores them — log q_j from the
        logits in float64, q_R over the stored q's complement, times the
        plan's f32 scale. At T = 0.05 row 0's kept id 2 sits 120 nats
        below the top: its stored f32 q is 0 (the log of it, +inf loss),
        while the forward's loss is finite. Row 2, a wrapped duplicate, is
        left out."""
        t = 0.05
        logits = np.array([[0.0, 0.0, -6.0, -0.025, -0.05, -0.075],
                           [0.3, -0.2, 0.1, 0.4, -0.1, 0.0],
                           [9.0, -9.0, 0.0, 0.0, 0.0, 0.0]], np.float32)
        ids = np.array([[0, 2], [3, 1], [1, 4]])
        probs = np.array([[0.5, 0.3], [0.6, 0.1], [0.7, 0.3]])
        rest = np.array([0.2, 0.3, 0.0])
        ex = self.ctx_kl_eval(logits, ids, probs, rest, t)
        tail = ex._eval_tail()
        self.assertEqual(tail[0], "ctx_kl")
        self.assertEqual(tail[4], 0)  # the logits are named
        q = np.frombuffer(ex.mem.export(), "<f4", 18, 72).reshape(3, 6)
        self.assertEqual(q[0, 2], 0.0)
        self.assertTrue(math.isfinite(ex.mem.loss()))
        got, counted = ex._real_row_loss(tail, 2)
        self.assertEqual(counted, 2)
        # The rows by hand: z / T in float64, its log-sum-exp, q_R the
        # float64 sum of the stored q off the kept ids; times the plan's
        # scale word, f32(T^2).
        brackets = 0.0
        for r in range(2):
            z = logits[r].astype(np.float64) / fx.f32(t)
            lse = z.max() + math.log(np.exp(z - z.max()).sum())
            p = probs[r].astype(np.float32).astype(np.float64)
            bracket = float((p * (np.log(p) - (z[ids[r]] - lse))).sum())
            others = np.setdiff1d(np.arange(6), ids[r])
            r32 = float(np.float32(rest[r]))
            bracket += r32 * (math.log(r32) - math.log(
                q[r, others].astype(np.float64).sum()))
            brackets += bracket
        self.assertGreater(brackets, 30.0)  # row 0's top-k term: ~36 nats
        want = fx.f32(t * t) * brackets
        self.assertTrue(math.isfinite(got))
        self.assertLess(abs(got - want) / want, 1e-12)

    def test_the_ctx_kl_tail_takes_any_number_of_rows(self):
        """The tail scores its rows a few at a time. Over 40 rows, every
        seventh with a rest bucket f32 cannot hold, the whole is the
        forward's own total, and any first rows are those rows' sum."""
        rng = np.random.default_rng(5)
        n, c, t = 40, 6, 0.05
        logits = rng.standard_normal((n, c)).astype(np.float32)
        ids = np.tile([0, 1], (n, 1))
        logits[::7, 2:] -= 40.0
        probs, rest = np.tile([0.5, 0.25], (n, 1)), np.full(n, 0.25)
        ex = self.ctx_kl_eval(logits, ids, probs, rest, t)
        tail = ex._eval_tail()
        _, _, rows = fx.ctx_kl_forward(
            fx.NumpyBackend("float64"), logits.astype(np.float64), ids, probs,
            rest, fx.f32(t), 1.0)
        for real in (1, 15, 16, 17, 33, n):
            got, counted = ex._real_row_loss(tail, real)
            self.assertEqual(counted, real)
            want = fx.f32(t * t) * float(rows[:real].sum())
            self.assertAlmostEqual(got / want, 1.0, places=6)
        self.assertAlmostEqual(got / n / ex.mem.loss(), 1.0, places=6)

    def test_the_log_domain_runs_only_where_a_row_needs_it(self):
        """It is a second softmax over every row of the batch, hundreds of
        MB at a language model's width."""
        calls, real = [], fx._rest_in_log_domain

        def counted(*args):
            calls.append(1)
            return real(*args)
        fx._rest_in_log_domain = counted
        try:
            for gap, runs in ((5.0, 0), (80.0, 1)):
                calls.clear()
                z = np.zeros((3, 6))
                z[1, 2:] -= gap
                fx.ctx_kl_forward(
                    fx.NumpyBackend("float64"), z, np.tile([0, 1], (3, 1)),
                    np.full((3, 2), 0.375), np.full(3, 0.25), 1.0, 1.0)
                self.assertEqual(len(calls), runs)
        finally:
            fx._rest_in_log_domain = real

    def test_the_ctx_kl_tail_scores_a_held_rest_as_the_forward_does(self):
        """A row whose rest bucket f32 cannot hold keeps a stand-in mass in
        the stored q (2^-81): the tail must not log it. Row 0's rest sits 40
        below its kept ids, 800 nats at T = 0.05; over every row the tail is
        the forward's own total, and over one it is that row's."""
        t = 0.05
        logits = np.array([[0.0, 0.1, -40.0, -40.5, -41.0, -42.0],
                           [0.3, -0.2, 0.1, 0.4, -0.1, 0.0],
                           [9.0, 8.0, 0.0, 0.0, 0.0, 0.0]], np.float32)
        ids = np.array([[0, 1], [3, 1], [1, 0]])
        probs = np.array([[0.5, 0.3], [0.6, 0.1], [0.7, 0.3]])
        rest = np.array([0.2, 0.3, 0.0])
        ex = self.ctx_kl_eval(logits, ids, probs, rest, t)
        q = np.frombuffer(ex.mem.export(), "<f4", 18, 72).reshape(3, 6)
        self.assertAlmostEqual(q[0, 2:].astype(np.float64).sum() * 2.0 ** 81,
                               1.0, places=6)
        tail = ex._eval_tail()
        self.assertEqual(tail[0], "ctx_kl")
        everything, rows = ex._real_row_loss(tail, 3)
        self.assertEqual(rows, 3)
        self.assertAlmostEqual(everything / 3 / ex.mem.loss(), 1.0, places=6)
        alone, _ = ex._real_row_loss(tail, 1)
        self.assertGreater(alone / fx.f32(t * t), 0.2 * 790.0)
        self.assertLess(alone / fx.f32(t * t), 0.2 * 830.0)

    def test_the_ctx_kl_tail_is_named_only_on_the_last_instruction(self):
        """ScanEvalTail names kCtxKl only when the forward closes the eval
        program — the rows are rescored from its logits and its q, which a
        later instruction may have reused. Otherwise the batch's mean
        stands for its rows (weighted)."""
        logits = np.zeros((2, 3), np.float32)
        args = (np.array([[0], [1]]), np.array([[0.5], [0.5]]),
                np.array([0.5, 0.5]), 1.0)
        self.assertEqual(self.ctx_kl_eval(logits, *args)._eval_tail()[0],
                         "ctx_kl")
        later = (19, 0, (0, fx.f32_bits(1.0), N, N), (6, 0, 0))
        self.assertEqual(self.ctx_kl_eval(logits, *args, after=[later])
                         ._eval_tail(), ("weighted",))

    def test_adamw_matches_the_textbook_recurrence(self):
        g = [0.5, -2.0, 0.0, 1e-9]
        out = self.run_ops(16, [(18, 0, (0, 16, 32, 48), (4, 0, 0))],
                           {0: [1.0, 1.0, 1.0, 1.0], 4: g})
        lr, eps, wd = 1e-3, 1e-8, 0.0
        for i, gi in enumerate(g):  # step 1: m_hat = g, v_hat = g^2
            want = 1.0 - lr * (gi / (abs(gi) + eps) + wd)
            self.assertAlmostEqual(out[i], want, places=6)

    def test_eight_bit_moments_code_as_the_device_does(self):
        # #192: the oracle's quantizer, held to instruction.h's rules — the
        # top of a block lands on the last level and back exactly, a value
        # on a level keeps that level at every step, a value between two
        # levels takes one of the two, a nonzero v is never coded 0, and an
        # all-zero block stores zeros and a zero scale.
        f32 = np.float32
        m = np.array([2.5, -2.5, 3.5, 127.0] + [0.0] * 252, f32)
        v = np.array([3.0, 3.0 * 2.0 ** -40, 1e-3, 0.0] + [1.0] * 252, f32)
        qm, qv, scales = fx.moment_quantize(np, m, v, 1, 0)
        self.assertEqual(scales[0], f32(127.0))
        self.assertEqual(scales[1], f32(3.0))
        self.assertEqual((qm[3], qm[4], qv[0], qv[3]), (127, 0, 255, 0))
        self.assertEqual(qv[1], 1)  # below the lowest level: kept, not 0
        m0, v0 = fx.moment_dequantize(np, qm, qv, scales)
        self.assertEqual(v0[0], f32(3.0))
        self.assertEqual(m0[3], f32(127.0))
        # Every level of both codes, as the value of a block whose scale
        # is 3: on a level the fraction is 0, and no dither moves it.
        mq = np.concatenate([np.arange(127, 0, -1), -np.arange(127, 0, -1),
                             [0, 0]]).astype(np.int8)
        vq = np.concatenate([np.arange(255, 0, -1), [0]]).astype(np.uint8)
        on_m, on_v = fx.moment_dequantize(np, mq, vq,
                                          np.array([3.0, 3.0], f32))
        for step in list(range(1, 40)) + [2 ** 32 + 7, 2 ** 63]:
            qm, qv, sc = fx.moment_quantize(np, on_m, on_v, step, 4096)
            self.assertEqual((qm.tolist(), qv.tolist()),
                             (mq.tolist(), vq.tolist()), step)
            self.assertEqual(sc.tolist(), [3.0, 3.0])
        # Between two levels: one of the two neighbours, never further.
        rng = np.random.default_rng(5)
        vv = (3.0 * 2.0 ** -rng.uniform(0, 31.5, 512)).astype(f32)
        mm = (3.0 * 2.0 ** -rng.uniform(0, 15.5, 512)).astype(f32)
        mm[1::2] *= -1
        vv[0] = mm[0] = 3.0
        level = 2.0 ** (1 / 8)
        for step in (1, 2, 3):
            qm, qv, sc = fx.moment_quantize(np, mm, vv, step, 4096)
            m_back, v_back = fx.moment_dequantize(np, qm, qv, sc)
            self.assertTrue((np.sign(m_back) == np.sign(mm)).all())
            for back, x in ((np.abs(m_back), np.abs(mm)), (v_back, vv)):
                self.assertLess(float(np.max(back / x)), level * 1.000001)
                self.assertGreater(float(np.min(back / x)),
                                   1 / level / 1.000001)
        z_m, z_v, z_s = fx.moment_quantize(np, np.zeros(300, f32),
                                           np.zeros(300, f32), 1, 0)
        self.assertFalse(z_m.any() or z_v.any() or z_s.any())
        # The tables and the hash are the manifest's: the C++ header's own.
        abi = fx.formats.load_abi()["seeu"]["moments"]
        self.assertEqual(abi["level_bits"], list(fx.formats.MOMENT_LEVEL_BITS))
        self.assertEqual(abi["block"], fx.formats.MOMENT_BLOCK)
        self.assertEqual(abi["dither"]["mix"], list(fx.formats.MOMENT_MIX))

    def test_eight_bit_moments_dither_is_the_devices_hash(self):
        # #192: the dither is a stateless 32-bit integer hash of the step,
        # the m codes' operand and the element — the vectors pinned here
        # are pinned in test/runtime/executor/kernels_test.cc too
        # (Moments8.TheDitherIsAStatelessHashPinnedAcrossBackends), so the
        # oracle and the device draw the same 24 bits.
        m_stream, v_stream = (fx.formats.MOMENT_DITHER_M,
                              fx.formats.MOMENT_DITHER_V)
        def draw(step, operand, stream):
            return fx.moment_dither(np, step, operand, stream, 4).tolist()
        self.assertEqual(draw(1, 8192, m_stream),
                         [9272214, 15330162, 8064360, 10661393])
        self.assertEqual(draw(1, 8192, v_stream),
                         [15715996, 11661756, 10892955, 7251541])
        # The operand's and the step's high words are folded in.
        self.assertEqual(draw(3000, (1 << 40) + 12288, m_stream),
                         [11430572, 14592737, 14047368, 2439640])
        self.assertEqual(draw((1 << 32) + 5, 8192, v_stream),
                         [11355500, 15652291, 14557753, 5131573])
        # A fixed block's codes at a fixed step: the whole rule, pinned.
        f32 = np.float32
        x = (np.arange(1, 9, dtype=f32) * f32(0.37)).astype(f32)
        qm, qv, sc = fx.moment_quantize(np, x * np.array(
            [1, -1, 1, -1, 1, -1, 1, -1], f32), (x * x).astype(f32), 7, 8192)
        self.assertEqual(qm.tolist(),
                         [103, -111, 115, -119, 122, -124, 125, -127])
        self.assertEqual(qv.tolist(), [207, 223, 232, 239, 244, 248, 252, 255])
        self.assertEqual(sc.tolist(), [float(x[7]), float(f32(x[7] * x[7]))])

    def test_eight_bit_moments_round_without_bias(self):
        # #192: between the two neighbouring decodable values lo <= x <= hi
        # the code is hi with probability (x - lo) / (hi - lo), so the
        # dequantized value averages to x — in the decoded domain, for the
        # logarithmic levels of both codes, and between 0 and the lowest
        # level of m. A value that rounds to the nearest level instead
        # averages to that level: up to 4.4 % off, where 4000 draws of the
        # dither are within 0.3 %.
        f32 = np.float32
        rng = np.random.default_rng(6)
        v = (2.0 ** -rng.uniform(0, 20, 512)).astype(f32)
        m = (2.0 ** -rng.uniform(0, 15, 512)).astype(f32)
        m[1::2] *= -1
        m[2::256] = 2.0 ** -17  # under the lowest level, 2^-15.75
        m[0::256] = v[0::256] = 1.0
        m_sum, v_sum, steps = np.zeros(512), np.zeros(512), 4000
        for step in range(1, steps + 1):
            a, b = fx.moment_dequantize(
                np, *fx.moment_quantize(np, m, v, step, 12288))
            m_sum += a
            v_sum += b
        m_bias = (m_sum / steps - m) / np.abs(m)
        v_bias = (v_sum / steps - v) / v
        self.assertLess(float(np.abs(v_bias).max()), 0.004)
        self.assertLess(float(np.abs(m_bias[m != f32(2.0 ** -17)]).max()),
                        0.004)
        # Under the lowest level m is 0 or that level: unbiased too, with
        # the larger spread of a coin that lands 42 % of the time.
        self.assertLess(float(np.abs(m_bias[2::256]).max()), 0.06)

    def _coded_adamw(self, gradient, steps, weight_decay=0.01):
        """f32 AdamW over one block of 256, with uncoded moments and with
        the oracle's 8-bit ones: (p, m, v) of each, lr 1e-3."""
        f32 = np.float32
        b1, b2, eps, lr = f32(0.9), f32(0.999), f32(1e-8), f32(1e-3)
        wd = f32(weight_decay)

        def adamw(p, m, v, g, t):
            m = (b1 * m + (1 - b1) * g).astype(f32)
            v = (b2 * v + (1 - b2) * g * g).astype(f32)
            m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)
            return (p - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * p)
                    ).astype(f32), m, v
        plain = [np.zeros(256, f32) for _ in range(3)]
        coded = [np.zeros(256, f32) for _ in range(3)]
        for t in range(1, steps + 1):
            g = gradient(t)
            plain = adamw(*plain, g, t)
            p, m, v = adamw(*coded, g, t)
            coded = (p, *fx.moment_dequantize(
                np, *fx.moment_quantize(np, m, v, t, 8192)))
        return plain, coded

    def test_starved_eight_bit_moments_follow_the_true_average(self):
        # The dead band (#192 review; kernels_test.cc's
        # StarvedMomentsFollowTheTrueAverageBesideALargeNeighbour): element
        # 0 holds the block's scales with gradient 1, the other 255 see 0.3
        # for ten steps and then noise of 1e-3. Rounding to the nearest
        # level froze their m at the burst's last code and walked the
        # parameters to a mean |p| of 0.51 where f32 AdamW holds 0.019.
        rng = np.random.default_rng(0)

        def gradient(t):
            g = np.full(256, 0.3, np.float32) if t <= 10 else rng.normal(
                0, 1e-3, 256).astype(np.float32)
            g[0] = 1.0
            return g
        (p, m, _), (p8, m8, _) = self._coded_adamw(gradient, 3000)
        s = slice(1, None)
        self.assertLess(float(np.abs(m8[s]).mean()),
                        2.0 * float(np.abs(m[s]).mean()))
        self.assertGreater(float(np.abs(m8[s]).mean()),
                           0.5 * float(np.abs(m[s]).mean()))
        self.assertLess(float(np.abs(p8[s] - p[s]).mean()),
                        0.25 * float(np.abs(p[s]).mean()))

    def test_a_gradient_change_under_half_a_level_moves_eight_bit_m(self):
        # m's dead band on any code rounded to nearest (#192 review;
        # kernels_test.cc's
        # AGradientChangeUnderHalfALevelStillMovesTheFirstMoment): the 255
        # settle on gradient 0.010 and are then given 0.013 — a new m 3 %
        # above its code, under half of a 9 % level. Rounded to nearest it
        # stays 22 % low (39 % on the first rule's linear code); dithered,
        # the 255 average the true m.
        def gradient(t):
            g = np.full(256, 0.010 if t <= 300 else 0.013, np.float32)
            g[0] = 1.0
            return g
        (_, m, _), (_, m8, _) = self._coded_adamw(gradient, 600)
        s = slice(1, None)
        self.assertAlmostEqual(float(m[s].mean()), 0.013, places=5)
        self.assertLess(abs(float(m8[s].mean() / m[s].mean()) - 1), 0.03)
        self.assertLess(float(np.abs(m8[s] / m[s] - 1).max()), 0.10)

    def test_the_eight_bit_second_moment_falls_and_rises(self):
        # v's dead band (#192 review; kernels_test.cc's
        # TheSecondMomentFallsAndRisesWithItsGradient): 0.3 for 200 steps,
        # nothing for 2800 — f32's v falls 16x, and a v rounded to the
        # nearest level stayed where it was, 85x too large — then 0.06 for
        # 3000 more. The coded v is unbiased, so its mean over the 255
        # follows f32's; each element carries the dither's own scatter
        # (levels are 9 % apart and v moves 0.1 % a step), bounded here at
        # a factor 10.
        def gradient(t):
            g = np.full(256, 0.3 if t <= 200 else 0.0 if t <= 3000 else 0.06,
                        np.float32)
            g[0] = 1.0
            return g
        for steps in (3000, 6000):
            (p, _, v), (p8, _, v8) = self._coded_adamw(gradient, steps)
            s = slice(1, None)
            self.assertLess(abs(float(v8[s].mean() / v[s].mean()) - 1), 0.15)
            self.assertLess(float(np.abs(np.log(v8[s] / v[s])).max()),
                            math.log(10))
            self.assertLess(float(np.abs(p8[s] - p[s]).mean()),
                            0.05 * float(np.abs(p[s]).mean()))

    def test_clip_norm(self):
        clip = [(28, 0, (0, fx.f32_bits(1.0), N, N), (2, 0, 0))]
        np.testing.assert_allclose(self.run_ops(4, clip, {0: [3.0, 4.0]})[:2],
                                   [0.6, 0.8], atol=1e-7)
        np.testing.assert_allclose(self.run_ops(4, clip, {0: [0.3, 0.4]})[:2],
                                   [0.3, 0.4], atol=1e-7)
        self.assertEqual(list(self.run_ops(4, clip, {0: [0.0, 0.0]})[:2]),
                         [0.0, 0.0])

    def test_the_opcodes_no_compiler_path_emits(self):
        ops = [(10, 0, (0, 24, N, N), (2, 3, 0)),    # reduce_rows -> [6, 9)
               (20, 0, (24, 36, N, N), (3, 0, 0)),   # copy        -> [9, 12)
               (0, 0, (N, N, N, N), (0, 0, 0))]      # nop
        out = self.run_ops(12, ops, {0: [1, 2, 3, 10, 20, 30]})
        self.assertEqual(list(out[6:12]), [11, 22, 33, 11, 22, 33])

    def test_tiled_probabilities_ignore_future_keys_of_any_size(self):
        # A future key's raw score far above the causal prefix's max must
        # not overflow into inf * 0 = NaN: the tiled backward's recomputed
        # P is exactly zero there, as the C++ kernels never touch it
        # (ultrareview on #125). f32 overflows past ~88, f64 past ~709.
        for x, big in ((fx.NumpyBackend("float32"), 200.0),
                       (fx.NumpyBackend(), 1000.0)):
            b, h, s, d = 1, 1, 4, 2
            q = np.zeros((b, h, s, d), x.compute)
            k = np.zeros((b, h, s, d), x.compute)
            q[..., 0, :] = 1.0
            k[..., 3, :] = big
            stats = np.zeros((b * h * s, 4), x.compute)
            stats[:, 1] = 1.0
            # exp(-1e30) underflowing to 0 is the point; overflow or an
            # invalid operation is the bug.
            with np.errstate(over="raise", invalid="raise"):
                p = fx._attn_probs(x, q, k, s, d, stats, b, h, x.causal(s))
            self.assertFalse(np.isnan(p).any(), x.name)
            self.assertEqual(float(p[0, 0, 0, 3]), 0.0)
            self.assertEqual(float(p[0, 0, 0, 0]), 1.0)

    def test_quantized_and_bf16_weights_widen_exactly(self):
        q = np.array([[1, -2], [3, 127]], np.int8)
        h = np.array([[1.5, -0.25], [4.0, 1024.0]], np.float32)
        bf = (h.view(np.uint32) >> 16).astype("<u2")  # exact for these
        rodata = q.tobytes().ljust(16, b"\0") + bf.tobytes()
        ops = [(29, 0, (0, fx.RODATA_BIT, 16, fx.f32_bits(0.5)), (1, 2, 2)),
               (43, 0, (0, fx.RODATA_BIT | 16, 32, N), (1, 2, 2))]
        plan = fx.Plan(assemble(64, train=ops, rodata=rodata))
        ex = fx.Executor(plan, fx.NumpyBackend("float64"))
        ex.mem.stage(0, np.array([1.0, 2.0], "<f4").tobytes())
        ex.execute("train")
        out = np.frombuffer(ex.mem.export(), "<f4")
        np.testing.assert_allclose(out[4:6], [1, 2] @ (q * 0.5))
        np.testing.assert_allclose(out[8:10], [1, 2] @ h)

    def test_relaxed_gemms_round_the_activation_to_bf16_only_when_asked(self):
        # v18: kFlagRelaxed on a frozen-weight GEMM. The exact reference
        # ignores the bit; a backend in relaxed mode rounds A to bf16 once
        # (ties to even) and multiplies against the exact weight; the count
        # the packer gates on sees the train and step programs.
        self.assertEqual(fx.round_bf16(np, np.float32(1.00390625)), 1.0)
        self.assertEqual(fx.round_bf16(np, np.float32(1.01171875)), 1.015625)
        self.assertEqual(fx.round_bf16(np, np.float32(1.0)), 1.0)
        self.assertTrue(np.isnan(fx.round_bf16(np, np.float32("nan"))))
        self.assertEqual(fx.round_bf16(np, np.float64(3.0)).dtype, np.float64)
        w = np.array([[1.0, -2.0], [0.5, 4.0]], np.float32)
        a = np.array([1.00390625, 2.00390625], np.float32)  # not bf16-exact
        ops = [(1, fx.FLAG_RELAXED, (0, fx.RODATA_BIT, 16, N), (1, 2, 2)),
               (1, 0, (0, fx.RODATA_BIT, 32, N), (1, 2, 2))]
        blob = assemble(64, train=ops, rodata=w.tobytes())
        self.assertEqual(fx.formats.relaxed_gemm_count(blob), 1)
        plan = fx.Plan(blob)
        self.assertEqual(plan.relaxed_gemms, 1)
        for relaxed in (False, True):
            backend = fx.NumpyBackend("float64")
            backend.relaxed_gemms = relaxed
            ex = fx.Executor(plan, backend)
            ex.mem.stage(0, a.tobytes())
            ex.execute("train")
            out = np.frombuffer(ex.mem.export(), "<f4")
            expect_a = fx.round_bf16(np, a) if relaxed else a
            np.testing.assert_allclose(out[4:6], expect_a.astype(np.float64) @ w,
                                       rtol=1e-6)
            np.testing.assert_allclose(out[8:10], a.astype(np.float64) @ w,
                                       rtol=1e-6)  # the unflagged GEMM
        self.assertNotEqual(list(fx.round_bf16(np, a)), list(a))
        # The certificate's relaxed dX form folds the k-scale into A first.
        q = np.array([[3, -1], [2, 5]], np.int8)  # W as [N, K]
        s = np.array([0.5, 0.25], np.float32)     # one scale per k
        rodata = q.tobytes().ljust(16, b"\0") + s.tobytes()
        ops = [(30, fx.FLAG_RELAXED | fx.formats.FLAG_Q8_COL_SCALE,
                (0, fx.RODATA_BIT, 16, fx.RODATA_BIT | 16), (1, 2, 2))]
        plan = fx.Plan(assemble(64, train=ops, rodata=rodata))
        backend = fx.NumpyBackend("float64")
        backend.relaxed_gemms = True
        ex = fx.Executor(plan, backend)
        ex.mem.stage(0, a.tobytes())
        ex.execute("train")
        out = np.frombuffer(ex.mem.export(), "<f4")
        folded = fx.round_bf16(np, a * s).astype(np.float64)
        np.testing.assert_allclose(out[4:6], folded @ q.astype(np.float64).T,
                                   rtol=1e-6)

    def test_slot_memory_survives_arena_reuse(self):
        """SlotMemory (the GPU backends' model) under the aliasing the arena
        allocator really produces: overlapping writes, sub-range reads."""
        class Slots(fx.NumpyBackend):
            arena_views = False
        ops = [(19, 0, (0, fx.f32_bits(1.0), N, N), (8, 0, 0)),   # [0,8) = 1
               (19, 0, (16, fx.f32_bits(2.0), N, N), (4, 0, 0)),  # [4,8) = 2
               (5, 0, (0, 16, 32, N), (4, 0, 0)),   # [8,12) = [0,4)+[4,8)
               (9, 0, (8, 0, fx.f32_bits(3.0), N), (2, 0, 0))]    # [0,2)=3*[2,4)
        plan = fx.Plan(assemble(64, train=ops))
        outs = []
        for backend in (fx.NumpyBackend("float64"), Slots("float64")):
            ex = fx.Executor(plan, backend)
            ex.execute("train")
            outs.append(np.frombuffer(ex.mem.export(), "<f4").copy())
        np.testing.assert_array_equal(outs[0], outs[1])
        np.testing.assert_array_equal(outs[0][:12],
                                      [3, 3, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])


@unittest.skipIf(np is None, "NumPy not installed")
class StagedSlotTest(unittest.TestCase):
    """CR2 #143 N03: no instruction of any program writes the staged input
    or label slot — refused in the device's words on the bytes the
    instruction really writes, by both memory models."""

    class Slots(fx.NumpyBackend):
        arena_views = False

    @staticmethod
    def fill(off, n):
        return (19, 0, (off, fx.f32_bits(1.0), N, N), (n, 0, 0))

    def test_no_program_writes_the_staged_input_slot(self):
        # assemble(64): the input slot is [64, 68), the loss slot [68, 72).
        for backend in (fx.NumpyBackend, self.Slots):
            for program in fx.SECTIONS:
                with self.subTest(backend=backend.__name__, program=program):
                    plan = fx.Plan(assemble(
                        64, programs={program: [self.fill(60, 2)]}))
                    ex = fx.Executor(plan, backend("float64"))
                    with self.assertRaisesRegex(
                            fx.PlanError,
                            f"an instruction of the {program} program writes "
                            r"the staged input slot \(opcode 19\)"):
                        ex.execute(program)

    def test_the_label_slot_too_and_nothing_beside_them(self):
        for backend in (fx.NumpyBackend, self.Slots):
            with self.subTest(backend=backend.__name__):
                # (the loss the labels are for stands in a program not run)
                loss = {"eval": [(11, 0, (N, 48, N, N), (1, 8, 0))]}
                plan = fx.Plan(assemble(64, train=[self.fill(48, 1)],
                                        programs=loss, label_kind=1,
                                        label_ref=48, label_bytes=4))
                with self.assertRaisesRegex(fx.PlanError, "writes the staged "
                                            "label slot"):
                    fx.Executor(plan, backend("float64")).execute("train")
                # The bytes beside the slots, the loss slot (the loss
                # kernels write it), and the feeder's own staging are all
                # in order.
                plan = fx.Plan(assemble(
                    64, train=[self.fill(40, 2), self.fill(56, 2),
                               self.fill(68, 1)], programs=loss,
                    label_kind=1, label_ref=48, label_bytes=4))
                ex = fx.Executor(plan, backend("float64"))
                ex.mem.stage(48, struct.pack("<i", 3))
                ex.mem.stage(64, struct.pack("<f", 2.5))
                ex.execute("train")
                arena = ex.mem.export()
                self.assertEqual(struct.unpack_from("<i", arena, 48)[0], 3)
                self.assertEqual(struct.unpack_from("<f", arena, 64)[0], 2.5)
                self.assertEqual(struct.unpack_from("<f", arena, 68)[0], 1.0)
                self.assertEqual(struct.unpack_from("<f", arena, 60)[0], 1.0)


# --- The differential suite ----------------------------------------------------


def _write_models(out_dir):
    """Two feature models and a token decoder, NumPy only, covering every
    SMF operator: bias, the three activations, LayerNorm, a gated product
    and a residual add (MLP); RMSNorm, RoPE, attention, embedding (decoder)."""
    import export_model as em
    rng = np.random.default_rng(42)

    def mat(*shape):
        return np.ascontiguousarray(rng.standard_normal(shape) * 0.3, "<f4")

    def mlp(path, width, rich):
        b = em._SmfBuilder("x", 16)

        def tensor(name, arr):
            b.add_tensor(name, list(arr.shape), arr)
            return name
        b.add_op(em.OP_MATMUL, "mm0", ["x", tensor("w0", mat(16, width))], "z0")
        b.add_op(em.OP_ADDBIAS, "ab0", ["z0", tensor("b0", mat(width))], "zb0")
        b.add_op(em.OP_GELU if rich else em.OP_RELU, "a0", ["zb0"], "h0")
        prev = "h0"
        if rich:
            b.add_op(em.OP_LAYERNORM, "ln", ["h0", tensor("ln_g", mat(width) + 1),
                                             tensor("ln_b", mat(width))], "n")
            b.add_op(em.OP_MATMUL, "mmg", ["n", tensor("wg", mat(width, width))],
                     "g")
            b.add_op(em.OP_MATMUL, "mmu", ["n", tensor("wu", mat(width, width))],
                     "u")
            b.add_op(em.OP_SILU, "silu", ["g"], "s")
            b.add_op(em.OP_MUL, "gate", ["s", "u"], "m")
            b.add_op(em.OP_ADD, "res", ["m", "n"], "r")
            b.add_op(em.OP_MATMUL, "mm1", ["r", tensor("w1", mat(width, width))],
                     "z1")
            b.add_op(em.OP_ADDBIAS, "ab1", ["z1", tensor("b1", mat(width))],
                     "zb1")
            b.add_op(em.OP_RELU, "a1", ["zb1"], "h1")
            prev = "h1"
        b.add_op(em.OP_MATMUL, "mmo", [prev, tensor("wo", mat(width, 4))], "zo")
        b.add_op(em.OP_ADDBIAS, "abo", ["zo", tensor("bo", mat(4))], "logits")
        with open(path, "wb") as f:
            b.write(f)

    mlp(os.path.join(out_dir, "mlp.smf"), 24, rich=True)
    mlp(os.path.join(out_dir, "teacher.smf"), 32, rich=False)
    x = rng.standard_normal((96, 16)).astype(np.float32)
    y = (x[:, :4].sum(axis=1) > 0).astype(np.int32) + 2 * (x[:, 0] > 0)
    with contextlib.redirect_stdout(io.StringIO()):
        em.export_sds(x, y, os.path.join(out_dir, "class.sds"))
        em.export_sds(x, np.eye(4, dtype=np.float32)[y],
                      os.path.join(out_dir, "dense.sds"), label_kind=2)
        em.export_sds(x, None, os.path.join(out_dir, "none.sds"))
        em._demo_decoder(out_dir, vocab=40, dim=24, heads=4, seq=6,
                         blocks_n=2, samples=48, seed=1)
        # A masked token corpus (SDS v3, S3 #149): the decoder's geometry,
        # every record with at least one target, a prompt-shaped mask.
        rng = np.random.default_rng(5)
        ids = rng.integers(0, 40, (48, 7)).astype("<i4")
        mask = (rng.random((48, 6)) < 0.6).astype(np.uint8)
        mask[:, -1] = 1
        em.export_token_sds(ids, os.path.join(out_dir, "decoder_masked.sds"),
                            mask=mask)
        _soft_decoder_corpus(os.path.join(out_dir, "decoder_corpus.sds"),
                             os.path.join(out_dir, "decoder_soft.sds"))
        # The segment mask (#191, plan v25): the decoder's geometry with a
        # head-only tokenizer section (vocabulary 40, EOS id 7) and a corpus
        # whose windows hold EOS ids, so documents start mid-window.
        seg = os.path.join(out_dir, "segdec")
        os.makedirs(seg, exist_ok=True)
        head = struct.pack("<13I", 0x4B544D53, 1, 1, 1, 0, 40, 0, 0, 7,
                           0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
        dim, ffn, vocab = 24, 32, 40
        srng = np.random.default_rng(11)

        def smat(rows, cols):
            return (srng.standard_normal((rows, cols)) * 0.2).astype("<f4")
        blocks = [{
            "ln1_g": np.ones(dim, "<f4"), "wq": smat(dim, dim), "wk": smat(dim, dim),
            "wv": smat(dim, dim), "wo": smat(dim, dim), "ln2_g": np.ones(dim, "<f4"),
            "w_gate": smat(dim, ffn), "w_up": smat(dim, ffn), "w_down": smat(ffn, dim),
        } for _ in range(2)]
        em.export_token_decoder_smf(smat(vocab, dim), blocks,
                                    {"lnf_g": np.ones(dim, "<f4"),
                                     "w_head": smat(dim, vocab)},
                                    os.path.join(seg, "decoder.smf"), seq_len=6,
                                    num_heads=4, tokenizer_section=head)
        em.write_export_report(os.path.join(seg, "decoder.smf"), head)
        ids = srng.integers(8, 40, (48, 7)).astype("<i4")
        ids[::2, 2] = 7   # a document ends inside every other window
        ids[1::3, 4] = 7
        em.export_token_sds(ids, os.path.join(seg, "corpus.sds"))
        os.makedirs(os.path.join(out_dir, "eps6"), exist_ok=True)
        em._demo_decoder(os.path.join(out_dir, "eps6"), vocab=40, dim=24,
                         heads=4, seq=6, blocks_n=2, samples=48, seed=1,
                         norm_eps=1e-6)


def _soft_decoder_corpus(src, path, k=5, temperature=1.25, seed=13):
    """Context distillation (SDS v4): a sparse teacher over the decoder
    corpus's own records (vocabulary 40) — k distinct random ids a
    position, Dirichlet weights over the k + 1 buckets — at T = 1.25, so a
    wrong T, 1/T or T^2 cannot hide behind T = 1 (nor the backward's scale
    T / N behind a power of two). Every branch of the pair's kernels is
    staged: a position with no rest mass (the rest term skipped), a zero
    slot (0 log 0), and a tied pair."""
    import export_model as em
    tokens = fx.Corpus(np, src).tokens
    n, s = tokens.shape[0], tokens.shape[1] - 1
    rng = np.random.default_rng(seed)
    ids = np.argsort(rng.random((n * s, 40)), axis=1)[:, :k]
    w = rng.dirichlet(np.ones(k + 1), n * s)
    w[::7, k] = 0.0           # no rest mass
    w[1::5, 2] = 0.0          # a zero slot
    w[2::3, 1] = w[2::3, 0]   # a tied pair
    w /= w.sum(axis=1, keepdims=True)
    em.export_token_sds(tokens, path, soft=(
        ids.reshape(n, s, k), w[:, :k].reshape(n, s, k),
        w[:, k].reshape(n, s), temperature))


# (name, model, corpus, data batch, compiler flags)
MATRIX = [
    ("mlp_xent_adamw", "mlp.smf", "class.sds", 8,
     ["--clip-norm", "0.5", "--lr-schedule", "cosine", "--warmup", "2",
      "--min-lr-factor", "0.1", "--steps", "8"]),
    ("mlp_unfused", "mlp.smf", "class.sds", 8, ["--no-fuse-epilogue"]),
    # The global clip (#190, plan v24), with a threshold low enough to bind:
    # every squared norm into one float, every gradient scaled by one factor;
    # and under gradient accumulation, where both ride the step program.
    ("mlp_clip_global", "mlp.smf", "class.sds", 8,
     ["--clip-mode", "global", "--clip-norm", "0.05"]),
    ("dec_clip_global_accum", "decoder.smf", "decoder_corpus.sds", 12,
     ["--clip-mode", "global", "--clip-norm", "0.05", "--grad-accum", "2"]),
    ("mlp_mse_sgd", "mlp.smf", "dense.sds", 8,
     ["--loss", "mse", "--optimizer", "sgd", "--weight-decay", "0.01",
      "--clip-norm", "0.5"]),                       # the fused SGD clip
    ("mlp_kl", "mlp.smf", "none.sds", 8,
     ["--loss", "kl", "--teacher", "teacher.smf", "--temperature", "2"]),
    ("mlp_xent_kl", "mlp.smf", "class.sds", 8,
     ["--loss", "xent+kl", "--teacher", "teacher.smf",
      "--distill-weight", "0.4"]),
    ("mlp_q8", "mlp.smf", "class.sds", 8, ["--quantize-base"]),
    ("mlp_bf16", "mlp.smf", "class.sds", 8, ["--bf16-base"]),
    ("mlp_accum", "mlp.smf", "class.sds", 8,
     ["--grad-accum", "3", "--clip-norm", "1.0"]),
    ("dec_f32", "decoder.smf", "decoder_corpus.sds", 12,
     ["--lora-rank", "4"]),
    ("dec_q8_accum", "decoder.smf", "decoder_corpus.sds", 12,
     ["--quantize-base", "--grad-accum", "2"]),
    ("dec_bf16", "decoder.smf", "decoder_corpus.sds", 12, ["--bf16-base"]),
    # The v11 program shapes plan v12 replaces, still compiled on request:
    # a standalone clip per tensor, RoPE angles recomputed in place.
    ("dec_v11_shape", "decoder.smf", "decoder_corpus.sds", 12,
     ["--clip-norm", "0.5", "--no-fuse-clip", "--no-rope-table",
      "--no-fuse-elementwise"]),
    ("mlp_unfused_maps", "mlp.smf", "class.sds", 8,
     ["--no-fuse-elementwise", "--no-fuse-epilogue"]),
    # A Qwen2-class RMSNorm epsilon (plan v16 imm word, P7 #96).
    ("dec_eps6", "eps6/decoder.smf", "eps6/decoder_corpus.sds", 12,
     ["--lora-rank", "4"]),
    # The tiled attention family (plan v15): the stats row, and every
    # probability recomputed by the backward passes.
    ("dec_tiled", "decoder.smf", "decoder_corpus.sds", 12,
     ["--attention", "tiled", "--lora-rank", "4"]),
    # The masked cross-entropy (S3 #149, plan v22): compiled over a masked
    # corpus by --data, which also pins the plan to it.
    ("dec_masked", "decoder.smf", "decoder_masked.sds", 12,
     ["--data", "decoder_masked.sds", "--lora-rank", "4"]),
    # The segment mask (#191, plan v25): no attention across the EOS-joined
    # documents of a window — the starts and the masked cached forward.
    ("dec_segment", "segdec/decoder.smf", "segdec/corpus.sds", 12,
     ["--segment-mask", "on", "--lora-rank", "4"]),
    # The mask on the tiled family (#191 step 2, plan v26): the masked tiled
    # forward, and the backward passes reading each row's start from the
    # stats row — plain, then with rematerialization (the forward re-run
    # inside the backward rewrites that row) and gradient accumulation.
    ("dec_segment_tiled", "segdec/decoder.smf", "segdec/corpus.sds", 12,
     ["--segment-mask", "on", "--attention", "tiled", "--lora-rank", "4"]),
    ("dec_segment_tiled_remat_accum", "segdec/decoder.smf",
     "segdec/corpus.sds", 12,
     ["--segment-mask", "on", "--attention", "tiled", "--remat", "on",
      "--grad-accum", "2", "--lora-rank", "4"]),
    # 8-bit moments (#192, plan v27): kAdamW8Step with the fused per-tensor
    # clip, and on the decoder's step program under accumulation and the
    # global clip. The codes are compared within one level: every step
    # starts from the device's bytes and draws the device's dither, so the
    # codes differ only where the oracle's moment (blended in float64,
    # rounded to f32 to be coded) and the device's differ in their last
    # bits across a level or the dither's threshold. The parameters and the
    # scales are held at the matrix's tolerance.
    ("mlp_moments_int8", "mlp.smf", "class.sds", 8,
     ["--moments", "int8", "--clip-norm", "0.5"]),
    ("dec_moments_int8_global_accum", "decoder.smf", "decoder_corpus.sds", 12,
     ["--moments", "int8", "--clip-mode", "global", "--clip-norm", "0.05",
      "--grad-accum", "2", "--lora-rank", "4"]),
    # The adapter-only package (plan v21): every frozen weight is a source
    # ref, so the train, step and merge programs read the model file too.
    ("mlp_adapter_only", "mlp.smf", "class.sds", 8, ["--adapter-only"]),
    ("dec_adapter_only_accum", "decoder.smf", "decoder_corpus.sds", 12,
     ["--adapter-only", "--grad-accum", "2", "--lora-rank", "4"]),
    # Context distillation (plan v28): the KL against a sparse teacher
    # (ctx_kl.fwd / .bwd), its k and T taken from the soft corpus by
    # --data; alone, and mixed with the cross-entropy under accumulation.
    ("dec_ctx_kl", "decoder.smf", "decoder_soft.sds", 12,
     ["--loss", "ctx-kl", "--data", "decoder_soft.sds", "--lora-rank", "4"]),
    ("dec_xent_ctx_kl_accum", "decoder.smf", "decoder_soft.sds", 12,
     ["--loss", "xent+ctx-kl", "--data", "decoder_soft.sds",
      "--distill-weight", "0.4", "--grad-accum", "2", "--lora-rank", "4"]),
]
# Opcodes no seeml-update-compile invocation produces today: kNop is a
# placeholder, kCopy a utility no pass selects, and kReduceRows the bias
# gradient, which needs-set pruning removes because LoRA freezes every
# bias. They are interpreted, and InterpreterSelfCheck runs them from a
# hand-assembled plan; when a compiler path starts emitting one, this set
# shrinks and the matrix grows.
NEVER_COMPILED = {"nop", "copy", "reduce.rows"}


@unittest.skipIf(np is None, "NumPy not installed")
@unittest.skipUnless(HAVE_CPP, f"no built seeml tools under {BUILD}")
class DifferentialSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="seeml-frontier-test-")
        cls.dir = cls._tmp.name
        _write_models(cls.dir)
        cls.plans = {}
        for name, model, corpus, batch, flags in MATRIX:
            out = os.path.join(cls.dir, name)
            flags = [os.path.join(cls.dir, f)
                     if f.endswith((".smf", ".sds")) else f for f in flags]
            done = subprocess.run(
                [COMPILER, "--source", os.path.join(cls.dir, model), "--out",
                 out, "--data-batch", str(batch), "--no-embed", "--report",
                 os.path.join(out, "report.json")] + flags,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if done.returncode != 0:
                raise AssertionError(f"{name}: compile failed\n{done.stdout}")
            cls.plans[name] = (os.path.join(out, "update_plan.seeu"),
                               os.path.join(cls.dir, corpus),
                               os.path.join(cls.dir, model))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def diff(self, name, *extra):
        plan, corpus, model = self.plans[name]
        report = os.path.join(self.dir, name + ".json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            # --source: a v17 narrow-storage plan's eval program reads the
            # shipped f32 weights from the model file (E12).
            status = fx.main(["diff", plan, "--corpus", corpus, "--probe",
                              PROBE, "--steps", "3", "--report", report,
                              "--source", model, *extra])
        with open(report) as f:
            return status, json.load(f), buf.getvalue()

    def test_the_matrix_agrees_and_covers_the_instruction_set(self):
        covered = set()
        for name, *_ in MATRIX:
            with self.subTest(plan=name):
                status, report, log = self.diff(name)
                self.assertEqual(status, 0, log)
                self.assertTrue(report["agrees"])
                for opcode, stat in report["opcodes"].items():
                    self.assertGreater(stat["extents"], 0, opcode)
                    self.assertLess(stat["worst_ratio"], 1.0)
                    # #192: the 8-bit codes are dithered, and the oracle
                    # draws the device's bits — the differ fails a code two
                    # levels off, and here no more than one code in a
                    # hundred may be one level off (the last-bit cases). An
                    # oracle that rounded another way, or drew another
                    # dither, would differ on about every second code.
                    if "codes" in stat:
                        self.assertGreater(stat["codes"], 1000, opcode)
                        self.assertLessEqual(stat["codes_off_by_one"],
                                             stat["codes"] // 100, opcode)
                # F42: every report says how many relaxed GEMMs it compared
                # and how many the C++ backend ran on a relaxed kernel; the
                # matrix compiles no relaxed plan.
                self.assertEqual(report["relaxed_instructions"], 0)
                self.assertEqual(report["cpp_relaxed_executed"], 0)
                covered |= set(report["opcodes"])
        self.assertEqual(set(fx.OPCODES.values()) - covered, NEVER_COMPILED)

    def verdicts(self, name, header=None, section=None, opcode=None, **words):
        """Plan `name` with header fields or one instruction's words altered
        and the seal renewed, put before both loaders: (the device's
        refusal, the reference's), None for a plan taken. The device's is
        the probe's, which loads a plan as the engine does."""
        from seeml import content_hash
        with open(self.plans[name][0], "rb") as f:
            blob = bytearray(f.read())
        head = dict(zip(fx._HEADER_FIELDS, fx._HEADER.unpack_from(blob, 0)))
        if section:
            at, size = head[section + "_instr_offset"], fx._INSTRUCTION.size
            at = next(a for a in range(at, at + size * head[
                section + "_instr_count"], size) if struct.unpack_from(
                    "<H", blob, a)[0] == opcode)
            # op, flags, imm, then the four refs and the three dimensions
            fields = list(fx._INSTRUCTION.unpack_from(blob, at))
            for word, value in words.items():
                index = {"kind": 0, "flags": 1, "ref0": 3, "ref1": 4,
                         "rows": 7, "width": 8}[word]
                fields[index] = value(fields[index], head)
            blob[at:at + size] = fx._INSTRUCTION.pack(*fields)
        blob = with_header(blob, plan_hash=0, **(header or {}))
        blob = with_header(blob, plan_hash=content_hash.content_hash64_np(
            np, bytes(blob)))
        path = os.path.join(self.dir, "altered.seeu")
        with open(path, "wb") as f:
            f.write(blob)
        done = subprocess.run([PROBE, "--plan", path, "--section", "train",
                               "--cost"], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
        self.assertIn(done.returncode, (0, 1), done.stderr)
        try:
            fx.Plan.load(path)
            reference = None
        except fx.PlanError as e:
            reference = str(e)
        return done.stderr if done.returncode else None, reference

    def test_the_reference_refuses_what_the_device_refuses(self):
        """One word altered at a time: every rule the plan's header and an
        instruction's own words decide holds in both loaders, in the same
        words (a review of 2026-12-17: the reference trained an xent+ctx-kl
        plan whose cross-entropy read the teacher's ids as labels)."""
        relaxed, masked = fx.FLAG_RELAXED, fx.formats.DATA_FLAG_MASKED_LOSS

        def to(value):
            return lambda word, head: value
        for plan, change, says in (
                ("dec_xent_ctx_kl_accum", dict(
                    section="train", opcode=11, ref1=lambda ref, head:
                    ref + 4 * head["batch"]),
                 "softmax labels are not the plan's staged label slot"),
                ("dec_f32", dict(
                    section="eval", opcode=11, ref1=lambda ref, head:
                    head["input_ref"]),
                 "softmax labels are not the plan's staged label slot"),
                ("dec_f32", dict(section="train", opcode=11, rows=to(6)),
                 "softmax row count disagrees with the plan batch"),
                ("dec_f32", dict(section="eval", opcode=11, width=to(39)),
                 "plan softmax class widths disagree across programs"),
                ("dec_f32", dict(header=dict(label_kind=2)),
                 "softmax cross-entropy in a plan without class labels"),
                ("dec_masked", dict(header=lambda head: dict(
                    data_flags=head["data_flags"] & ~masked)),
                 "masked cross-entropy in a plan without the masked-loss flag"),
                ("dec_f32", dict(header=lambda head: dict(
                    data_flags=head["data_flags"] | masked)),
                 "plain cross-entropy in a plan that carries the masked-loss "
                 "flag"),
                ("dec_ctx_kl", dict(header=lambda head: dict(
                    data_flags=head["data_flags"] | masked)),
                 "plan carries the masked-loss flag but no masked "
                 "cross-entropy"),
                ("dec_f32", dict(
                    section="train", opcode=41, ref0=lambda ref, head:
                    head["label_ref"]),
                 "embedding tokens are not the plan's staged input slot"),
                ("dec_f32", dict(section="eval", opcode=41, rows=to(6)),
                 "embedding row count disagrees with the plan batch"),
                ("dec_f32", dict(header=dict(seq_len=5)),
                 "token plan sequence length must be nonzero and divide the "
                 "batch"),
                ("dec_f32", dict(header=dict(input_kind=2)),
                 "embedding gather in a plan without token input"),
                ("mlp_unfused", dict(header=dict(input_kind=2)),
                 "unknown plan input kind 2"),
                ("dec_tiled", dict(section="eval", opcode=47,
                                   flags=to(relaxed)),
                 "a relaxed instruction outside the train / step programs"),
                # (an SGD step in place of a GELU: the same operand words)
                ("mlp_unfused", dict(section="eval", opcode=22, kind=to(17)),
                 "an optimizer step outside the train / step programs (opcode "
                 "17)"),
                ("dec_ctx_kl", dict(section="eval", opcode=59,
                                    flags=to(relaxed)),
                 "unknown or misplaced instruction flags 32 (opcode 59)"),
                ("dec_f32", dict(section="train", opcode=3, flags=to(1)),
                 "unknown or misplaced instruction flags 1 (opcode 3)"),
                ("mlp_unfused", dict(section="train", opcode=1,
                                     flags=to(1 | 8)),
                 "GEMM addend combined with a bias / activation epilogue")):
            change = dict(change)
            if callable(change.get("header")):
                with open(self.plans[plan][0], "rb") as f:
                    head = fx._HEADER.unpack(f.read(fx._HEADER.size))
                change["header"] = change["header"](
                    dict(zip(fx._HEADER_FIELDS, head)))
            with self.subTest(plan=plan, says=says):
                device, reference = self.verdicts(plan, **change)
                self.assertIn(says, device or "(the device takes it)")
                self.assertIn(says, reference or "(the reference takes it)")
        for plan in ("dec_f32", "dec_masked", "dec_xent_ctx_kl_accum"):
            self.assertEqual(self.verdicts(plan), (None, None), plan)

    def test_the_corpus_check_mirrors_the_feeder_contract(self):
        """CR2 #143 F47: Corpus.check holds the corpus to every rule the C++
        feeder contract holds it to — the geometry, the label kind and
        width, and every staged value's bound — so a corpus the device
        would refuse is refused here, not blamed on a kernel."""
        import export_model as em
        plan = fx.Plan.load(self.plans["mlp_unfused"][0])
        classes = plan.label_classes()
        d = plan.input_floats // plan.batch
        x = np.zeros((4, d), "<f4")

        def corpus(name, write):
            # Under its own prefix: the matrix's corpora share this directory.
            path = os.path.join(self.dir, name)
            write(path)
            return fx.Corpus(np, path)
        corpus("check_ok.sds", lambda p: em.export_sds(
            x, np.zeros(4, "<i4"), p)).check(plan)
        with self.assertRaisesRegex(fx.PlanError, "class label"):
            corpus("check_high.sds", lambda p: em.export_sds(
                x, np.array([0, 1, classes, 0], "<i4"), p)).check(plan)
        with self.assertRaisesRegex(fx.PlanError, "label kind"):
            corpus("check_dense.sds", lambda p: em.export_sds(
                x, np.zeros((4, 3), "<f4"), p, label_kind=2)).check(plan)
        with self.assertRaisesRegex(fx.PlanError, "input width"):
            corpus("check_narrow.sds", lambda p: em.export_sds(
                np.zeros((4, d + 1), "<f4"), np.zeros(4, "<i4"), p)).check(plan)
        token_plan = fx.Plan.load(self.plans["dec_f32"][0])
        s, vocab = token_plan.seq_len, token_plan.vocab()
        records = np.zeros((3, s + 1), "<i4")
        corpus("check_tok.sds", lambda p: em.export_token_sds(records, p)).check(
            token_plan)
        # The tokenizer identity (v22, S2 #148): a plan bound to a section
        # takes a corpus that names no tokenizer (SDS v1 / v2, an unbound
        # v3) or the same one, and refuses one that names another.
        with open(self.plans["dec_f32"][0], "rb") as f:
            blob = f.read()
        bound = fx.Plan(with_header(blob, tokenizer_hash=0xABCD))
        corpus("check_tok.sds", lambda p: em.export_token_sds(records, p)).check(
            bound)
        corpus("check_tok_same.sds", lambda p: em.export_token_sds(
            records, p, tokenizer_hash=0xABCD)).check(bound)
        with self.assertRaisesRegex(fx.PlanError, "another tokenizer"):
            corpus("check_tok_other.sds", lambda p: em.export_token_sds(
                records, p, tokenizer_hash=0x1234)).check(bound)
        # The corpus pin (v22): under the flag the corpus file's ContentHash64
        # must be the header's.
        from seeml import content_hash
        pin_path = os.path.join(self.dir, "check_pin.sds")
        em.export_token_sds(records, pin_path)
        with open(pin_path, "rb") as f:
            pin_hash = content_hash.content_hash64(f.read())
        pinned = fx.Plan(with_header(
            blob, data_flags=fx.formats.DATA_FLAG_CORPUS_PINNED,
            corpus_hash=pin_hash))
        fx.Corpus(np, pin_path).check(pinned)
        other = fx.Plan(with_header(
            blob, data_flags=fx.formats.DATA_FLAG_CORPUS_PINNED,
            corpus_hash=pin_hash ^ 1))
        with self.assertRaisesRegex(fx.PlanError, "another corpus"):
            fx.Corpus(np, pin_path).check(other)
        # The compiled split (v22, S3 #149): the literal fixture the C++
        # split_test pins (n = 10, seed = 1, 30 %), the hash over the
        # indices, the partition, and the contract rule.
        self.assertEqual(fx.held_out_indices(10, 1, 0.3), [1, 5, 7])
        self.assertEqual(fx.split_hash([1, 5, 7]), 0xe731eed086e2a95d)
        self.assertEqual(fx.held_out_count(501, 0.1), 50)
        self.assertEqual(fx.held_out_indices(1, 0, 0.5), [])
        ten = np.arange(10 * (s + 1), dtype="<i4").reshape(10, s + 1) % vocab
        ten_path = os.path.join(self.dir, "check_split.sds")
        em.export_token_sds(ten, ten_path)
        full = fx.Corpus(np, ten_path)
        train, held = full.split_held_out([1, 5, 7], 0xe731eed086e2a95d)
        self.assertEqual((train.num_samples, held.num_samples), (7, 3))
        self.assertTrue((held.tokens == ten[[1, 5, 7]]).all())
        self.assertTrue((train.tokens == ten[[0, 2, 3, 4, 6, 8, 9]]).all())
        split_plan = fx.Plan(with_header(
            blob, data_flags=fx.formats.DATA_FLAG_SPLIT, split_seed=1,
            val_frac_bits=struct.unpack("<I", struct.pack("<f", 0.3))[0],
            val_split_hash=0xe731eed086e2a95d))
        train.check(split_plan)
        held.check(split_plan)
        with self.assertRaisesRegex(fx.PlanError, "not split as the plan"):
            fx.Corpus(np, ten_path).check(split_plan)
        with self.assertRaisesRegex(fx.PlanError, "sorted, distinct"):
            fx.Corpus(np, ten_path).split_held_out([5, 1], 1)
        # corpus_for_plan prepares the corpus as the device does: the
        # compiled split recomputed (a --val-fraction refused), and the
        # WHOLE corpus checked — an id out of range in a held-out record
        # (5) is the feeder's refusal, as UpdateEngine::TrainImpl validates
        # the validation set too.
        train2, held2 = fx.corpus_for_plan(np, split_plan, ten_path)
        self.assertEqual((train2.num_samples, held2.num_samples), (7, 3))
        self.assertEqual(held2.split_hash, 0xe731eed086e2a95d)
        with self.assertRaisesRegex(fx.PlanError, "not a runner decision"):
            fx.corpus_for_plan(np, split_plan, ten_path, 0.25)
        bad = ten.copy()
        bad[5, 2] = vocab
        bad_path = os.path.join(self.dir, "check_split_bad.sds")
        em.export_token_sds(bad, bad_path)
        with self.assertRaisesRegex(fx.PlanError, "token id"):
            fx.corpus_for_plan(np, split_plan, bad_path)
        # The f32 fraction rule: 0.7 of ten records is 6 (0.7f widens below
        # 0.7), the count the C++ HeldOutCount and the plan header agree on.
        self.assertEqual(fx.held_out_count(10, 0.7), 6)
        records[1, 2] = vocab
        with self.assertRaisesRegex(fx.PlanError, "token id"):
            corpus("check_tokbad.sds", lambda p: em.export_token_sds(records, p)).check(
                token_plan)
        with self.assertRaisesRegex(fx.PlanError, "token ids"):
            corpus("check_tok2.sds", lambda p: em.export_token_sds(
                np.zeros((3, s + 1), "<i4"), p)).check(plan)

    def test_the_oracle_has_teeth(self):
        """One wrong constant in one opcode is caught, and blamed on it."""
        for opcode, broken in (
                (22, fx._unary(lambda x, t: 0.5 * t * (1.0 + x.tanh(
                    fx.GELU_C * (t + 0.045 * t * t * t))))),   # GELU's cubic
                (18, lambda m, x, ins, step: fx._adamw(
                    m, x, ins, dict(step, eps=2e-8))),):        # AdamW's eps
            original = fx.INTERPRETER[opcode]
            fx.INTERPRETER[opcode] = broken
            try:
                status, report, _ = self.diff("mlp_unfused")
            finally:
                fx.INTERPRETER[opcode] = original
            self.assertEqual(status, 1)
            blamed = {re.search(r"#\d+ (\S+)", line).group(1)
                      for line in report["failures"]}
            self.assertEqual(blamed, {fx.OPCODES[opcode]})

    def test_the_oracle_has_teeth_on_the_sparse_teacher(self):
        """Context distillation (v28): the ctx-kl rows judge opcodes 59 and
        60 themselves: a forward that drops the rest bucket's term, and a
        backward that leaves the rest bucket's classes uncompleted (p* = 0
        off the top-k), are each caught and blamed on their own opcode."""
        def restless(m, x, ins, step):
            n, c, t, scale, k = fx.ctx_kl_words(ins)
            ids, probs, rest = fx.soft_block(m, ins.src[1], n, k)
            loss, q, _ = fx.ctx_kl_forward(x, m.read(ins.src[0], (n, c)), ids,
                                           probs, 0.0 * rest, t, scale)
            m.write(ins.src[3], q)
            m.write(ins.src[2], loss)

        def uncompleted(m, x, ins, step):
            n, c, t, scale, k = fx.ctx_kl_words(ins)
            ids, probs, rest = fx.soft_block(m, ins.src[1], n, k)
            m.write(ins.src[3], fx.ctx_kl_backward(
                x, m.read(ins.src[0], (n, c)), ids, probs, 0.0 * rest, t,
                scale, m.read(ins.src[2], (1,))))
        for opcode, broken in ((59, restless), (60, uncompleted)):
            original = fx.INTERPRETER[opcode]
            fx.INTERPRETER[opcode] = broken
            try:
                status, report, _ = self.diff("dec_ctx_kl")
            finally:
                fx.INTERPRETER[opcode] = original
            with self.subTest(opcode=opcode):
                self.assertEqual(status, 1)
                blamed = {re.search(r"#\d+ (\S+)", line).group(1)
                          for line in report["failures"]}
                self.assertEqual(blamed, {fx.OPCODES[opcode]})

    def test_the_rest_floor_on_a_compiled_plan(self):
        """The rest bucket below kCtxKlRestFloor (2^-80), taken in the log
        domain, through a whole compiled plan, the runtime's CPU kernels
        against this executor: a teacher that keeps the student's own five
        likeliest tokens, at the temperature that puts about half the rows
        below the floor (near T = 0.02 here). The matrix's ctx-kl rows
        (T = 1.25) never reach it; the coldest arm of a temperature sweep
        lives there."""
        import export_model as em
        plan_path, corpus_path, model = self.plans["dec_ctx_kl"]
        plan = fx.Plan.load(plan_path)
        fwd = next(i for i in plan.sections["eval"] if i.opcode == 59)
        n, c, _, _, _ = fx.ctx_kl_words(fwd)
        corpus = fx.Corpus(np, corpus_path)
        ex = fx.Executor(plan, fx.NumpyBackend("float64"), source=model)
        logits = []
        for _ in range(corpus.num_samples * plan.seq_len // n):
            ex.stage(corpus.batch(plan))
            ex.execute("eval")
            logits.append(ex.mem.read(fwd.src[0], (n, c)))
        z = np.concatenate(logits).astype(np.float64)
        k = 5
        ids = np.argsort(-z, axis=1, kind="stable")[:, :k]
        ranked = -np.sort(-z, axis=1)
        # A temperature that puts about half the rows below the floor: there
        # log q_R is near -(z1 - z6) / T (the rest's largest logit against
        # the row's), and the floor is e^-55.5.
        t = float(np.float32(max(1e-3, np.median(ranked[:, 0] -
                                                  ranked[:, k]) / 55.5)))

        def logsumexp(x):
            top = x.max(axis=1, keepdims=True)
            return top[:, 0] + np.log(np.exp(x - top).sum(axis=1))
        kept = np.zeros(z.shape, bool)
        kept[np.arange(len(z))[:, None], ids] = True
        scaled = z / np.float32(t)
        rest = np.where(kept, -np.inf, scaled)
        below = (logsumexp(rest) - logsumexp(scaled) <
                 np.log(2.0 ** -80))  # kernels::kCtxKlRestFloor
        self.assertTrue(0.25 < below.mean() < 0.75, below.mean())
        s, records = plan.seq_len, corpus.num_samples
        probs = np.tile([0.4, 0.2, 0.15, 0.1, 0.05], (len(z), 1))
        cold = os.path.join(self.dir, "decoder_cold.sds")
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(corpus.tokens, cold, soft=(
                ids.reshape(records, s, k), probs.reshape(records, s, k),
                np.full((records, s), 0.1), t))
        out = os.path.join(self.dir, "dec_ctx_kl_cold")
        done = subprocess.run(
            [COMPILER, "--source", model, "--out", out, "--data-batch",
             str(n), "--no-embed", "--loss", "ctx-kl", "--data", cold,
             "--lora-rank", "4", "--report", os.path.join(out, "report.json")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(done.returncode, 0, done.stdout)
        self.plans["dec_ctx_kl_cold"] = (os.path.join(out, "update_plan.seeu"),
                                         cold, model)
        try:
            status, report, log = self.diff("dec_ctx_kl_cold")
        finally:
            del self.plans["dec_ctx_kl_cold"]
        self.assertEqual(status, 0, log)
        self.assertTrue(report["agrees"])
        for name in ("ctx_kl.fwd", "ctx_kl.bwd"):
            self.assertGreater(report["opcodes"][name]["extents"], 0, name)
            self.assertLess(report["opcodes"][name]["worst_ratio"], 1.0, name)

    def test_the_oracle_has_teeth_on_an_integer_output(self):
        """A document-start table is integers: a wrong start is a
        disagreement at any tolerance, blamed on the opcode that wrote it.
        The mutant reads another separator id, so its starts are wrong
        whichever way the interpreter stores them."""
        def another_separator(m, x, ins, step):
            out = (ins.out[0], ins.out[1] + 1) + tuple(ins.out[2:])
            original(m, x, fx.Instruction(ins.opcode, ins.flags, ins.src,
                                          out, ins.imm), step)
        original = fx.INTERPRETER[55]
        fx.INTERPRETER[55] = another_separator
        try:
            status, report, _ = self.diff("dec_segment")
        finally:
            fx.INTERPRETER[55] = original
        self.assertEqual(status, 1)
        self.assertFalse(report["agrees"])
        blamed = {re.search(r"#\d+ (\S+)", line).group(1)
                  for line in report["failures"]}
        self.assertEqual(blamed, {fx.OPCODES[55]})

    def test_a_tail_operand_in_the_source_model_is_weighted(self):
        """The loader's closing rule for the eval tail (ScanEvalTail): the
        engine reads a tail's operands through the arena and rodata alone,
        so a loss with an operand in the source model is weighted. This
        interpreter could read it — and would then score another set than
        the device — so it names the tail as the loader does."""
        for name, kind in (("mlp_xent_adamw", "xent"),
                           ("dec_masked", "xent_masked"),
                           ("mlp_mse_sgd", "mse"),
                           ("dec_ctx_kl", "ctx_kl")):
            with self.subTest(plan=name):
                plan = fx.Plan.load(self.plans[name][0])
                ex = fx.Executor(plan, fx.NumpyBackend("float64"))
                tail = ex._eval_tail()
                self.assertEqual(tail[0], kind)
                if kind != "mse":
                    self.assertIsNotNone(tail[4])  # the logits are named
                program = plan.sections["eval"]
                at = max(i for i, ins in enumerate(program)
                         if ins.opcode in (11, 13, 51, 59))
                loss = program[at]
                # logits / labels, pred / target, or logits / soft block
                for slot in (0, 1):
                    src = list(loss.src)
                    src[slot] = fx.SOURCE_BIT | 64
                    program[at] = fx.Instruction(loss.opcode, loss.flags,
                                                 tuple(src), loss.out,
                                                 loss.imm)
                    self.assertEqual(ex._eval_tail(), ("weighted",))
                program[at] = loss
                self.assertEqual(ex._eval_tail(), tail)

    def test_float32_backends_agree_too(self):
        for backend in ("numpy32", "torch", "mlx"):
            try:
                fx.make_backend(backend)
            except ImportError:
                continue
            for name in ("mlp_xent_kl", "dec_q8_accum"):
                with self.subTest(backend=backend, plan=name):
                    status, _, log = self.diff(name, "--backend", backend)
                    self.assertEqual(status, 0, log)

    def test_the_analysis_screen_is_the_probes_work(self):
        """S5 #151 acceptance 3: the analysis screen's forward / backward /
        optimizer work is what seeml-plan-probe --profile says the plan's
        eval, train and step sections do — the probe counting the
        instructions it ran, the compiler counting the plan it emitted."""
        work = os.path.join(self.dir, "probe_work")
        os.makedirs(work, exist_ok=True)
        for name in ("mlp_accum", "mlp_xent_kl", "dec_q8_accum", "dec_tiled",
                     "dec_segment", "dec_segment_tiled"):
            with self.subTest(plan=name):
                plan_path, _, model = self.plans[name]
                plan = fx.Plan.load(plan_path)
                arena = os.path.join(work, name + ".in")
                with open(arena, "wb") as f:
                    f.write(plan.initial_arena())

                def probed(section):
                    done = subprocess.run(
                        [PROBE, "--plan", plan_path, "--section", section,
                         "--arena-in", arena, "--arena-out",
                         os.path.join(work, name + ".out"), "--profile", "1",
                         "--source", model],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    p = json.loads(done.stdout)
                    return p["gemm_flops"] + p["attention_flops"]
                with open(os.path.join(os.path.dirname(plan_path),
                                       "report.json")) as f:
                    screen = json.load(f)["screens"]["analysis"]
                forward = probed("eval")
                self.assertGreater(forward, 0)
                self.assertEqual(screen["flops_forward"], forward)
                self.assertEqual(screen["flops_forward"] + screen["flops_backward"],
                                 probed("train"))
                step = probed("step") if plan.step_instr_count else 0
                self.assertEqual(screen["flops_optimizer"], step)

    def test_the_probe_prices_the_stream_the_engine_runs(self):
        # --time runs each execution as one range (BeginRange / EndRange),
        # as the engine does, so on Metal an adapter's low-rank product
        # fuses into its base GEMM (F7 #138 step 4) and the line counts the
        # fused pairs. The fusion is bit-neutral: the loss and every byte a
        # later instruction reads match the unfused stream's.
        # The fold takes a base GEMM with every dimension above 16: the
        # decoder at a batch of 48 rows (dec_f32's 12 fuses nothing).
        work = os.path.join(self.dir, "probe_fused")
        os.makedirs(work, exist_ok=True)
        done = subprocess.run(
            [COMPILER, "--source", os.path.join(self.dir, "decoder.smf"),
             "--out", os.path.join(work, "pkg"), "--data-batch", "48",
             "--no-embed", "--lora-rank", "4"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(done.returncode, 0, done.stdout)
        plan = os.path.join(work, "pkg", "update_plan.seeu")
        arena = os.path.join(work, "arena.in")
        loaded = fx.Plan.load(plan)
        with open(arena, "wb") as f:
            f.write(loaded.initial_arena())

        def timed(backend, unfused):
            out = os.path.join(work, f"{backend}{'_unfused' if unfused else ''}")
            env = dict(os.environ)
            if unfused:
                env["SEEML_METAL_UNFUSED_LOWRANK"] = "1"
            done = subprocess.run(
                [PROBE, "--plan", plan, "--section", "train", "--arena-in",
                 arena, "--arena-out", out, "--backend", backend, "--time",
                 "1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, env=env)
            return done, out
        done, _ = timed("cpu", False)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)["fused_dispatches"], 0)
        done, fused_out = timed("metal", False)
        if done.returncode != 0:
            self.skipTest("this host has no Metal device: " + done.stderr)
        fused = json.loads(done.stdout)["fused_dispatches"]
        self.assertGreater(fused, 0)
        done, unfused_out = timed("metal", True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)["fused_dispatches"], 0)
        with open(fused_out, "rb") as f:
            a = f.read()
        with open(unfused_out, "rb") as f:
            b = f.read()
        slot = slice(loaded.loss_ref, loaded.loss_ref + 4)
        self.assertEqual(a[slot], b[slot])
        # Here every byte: the fold's dropped store is one a later
        # instruction overwrites on this plan (2026-12-11, an M5).
        self.assertEqual(a, b)

    def test_the_probe_is_strict_about_arguments_and_paths(self):
        plan, _, _ = self.plans["mlp_mse_sgd"]
        work = os.path.join(self.dir, "probe")
        os.makedirs(work, exist_ok=True)
        arena = os.path.join(work, "arena.in")
        with open(arena, "wb") as f:
            f.write(fx.Plan.load(plan).initial_arena())
        out = os.path.join(work, "arena.out")

        def probe(*argv):
            done = subprocess.run([PROBE, *argv], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
            return done.returncode, done.stderr
        base = ["--plan", plan, "--section", "merge", "--arena-in", arena]
        self.assertEqual(probe(*base, "--arena-out", out)[0], 0)
        self.assertTrue(os.path.isfile(out))
        # Staged, then renamed: the sidecar (arena.out.tmp.<pid>.<n>) is
        # gone, whatever name it was given.
        self.assertEqual([name for name in os.listdir(work)
                          if name.startswith("arena.out.")], [])
        done = subprocess.run([PROBE, *base, "--arena-out", out, "--profile",
                               "2"], stdout=subprocess.PIPE, text=True,
                              stderr=subprocess.DEVNULL, check=True)
        profile = json.loads(done.stdout)
        self.assertEqual(profile["executions"], 2)
        self.assertEqual(profile["relaxed_executions"], 0)  # an exact plan
        self.assertTrue(any(row["key"].startswith("op4 M")  # gemm.acc_nn
                            for row in profile["rows"]))

        for argv, code, message in (
                ((*base, "--arena-out", out, "--bogus"), 2, "unknown argument"),
                ((*base, "--arena-out"), 2, "missing its value"),
                ((*base, "--arena-out", out, "--section", "x"), 2, "--section"),
                ((*base, "--arena-out", out, "--time", "0"), 2, "--time"),
                ((*base, "--arena-out", out, "--time", "2", "--trace",
                  out + ".t"), 2, "mutually exclusive"),
                ((*base, "--arena-out", out, "--profile", "2", "--time", "2"),
                 2, "mutually exclusive"),
                ((*base, "--arena-out", out, "--profile", "0"), 2,
                 "--profile"),
                (("--plan", work, "--section", "merge", "--arena-in", arena,
                  "--arena-out", out), 1, "not a regular file"),
                ((*base, "--arena-out", os.path.join(work, "nowhere", "a")),
                 1, "does not exist"),
                ((*base, "--arena-out", work), 1, "not a regular file")):
            status, err = probe(*argv)
            self.assertEqual(status, code, err)
            self.assertIn(message, err)

        # An output that is a symlink is refused, never written through.
        victim = os.path.join(work, "victim")
        with open(victim, "w") as f:
            f.write("untouched")
        link = os.path.join(work, "link.out")
        os.symlink(victim, link)
        for flag in ("--arena-out", "--trace"):
            argv = list(base) + (["--arena-out", link] if flag == "--arena-out"
                                 else ["--arena-out", out, "--trace", link])
            status, err = probe(*argv)
            self.assertEqual(status, 1, err)
            self.assertIn("symlink is refused", err)
        with open(victim) as f:
            self.assertEqual(f.read(), "untouched")

        # A run that fails leaves no output behind to be mistaken for one.
        os.remove(out)
        with open(arena, "ab") as f:
            f.write(b"\0")  # no longer the plan's arena size
        status, err = probe(*base, "--arena-out", out, "--trace", out + ".t")
        self.assertEqual(status, 1)
        self.assertIn("the plan declares", err)
        self.assertEqual(sorted(os.listdir(work)),
                         ["arena.in", "link.out", "victim"])

    def test_run_reproduces_the_emitted_package(self):
        """The whole update — tail split, per-epoch shuffle, schedule, G
        micro-batches, evaluation — against the real model_update binary:
        same loss curve, same validation losses."""
        out = os.path.join(self.dir, "e2e")
        done = subprocess.run(
            [COMPILER, "--source", os.path.join(self.dir, "decoder.smf"),
             "--out", out, "--data-batch", "12", "--grad-accum", "2",
             "--lr-schedule", "cosine", "--warmup", "3", "--steps", "25",
             "--build"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        binary = os.path.join(out, "model_update")
        if done.returncode != 0 or not os.path.exists(binary):
            # A missing toolchain is a skip; a package that does not build
            # under the toolchain that built the compiler is a failure.
            if shutil.which(os.environ.get("CXX", "c++")) is None:
                self.skipTest("no C++ toolchain to build the emitted package")
            self.fail(f"the emitted package did not build:\n{done.stdout[-3000:]}")
        corpus = os.path.join(self.dir, "decoder_corpus.sds")
        # 0.25 splits 12 validation records (whole batches of 2); 0.2
        # splits 9, so the final eval batch wraps and both sides must score
        # its real rows alone (G13, #97).
        for frac in ("0.25", "0.2"):
            with self.subTest(val_fraction=frac):
                self._run_matches_package(out, binary, corpus, frac)

    def _run_matches_package(self, out, binary, corpus, frac):
        log = os.path.join(out, "loss.csv")
        trained = subprocess.run(
            [binary, "--model", os.path.join(self.dir, "decoder.smf"),
             "--data", corpus, "--out", os.path.join(out, "updated.smf"),
             "--steps", "25", "--seed", "11", "--val-frac", frac,
             # The last state, as `frontier_exec run` trains it: the
             # best-state gate (E9) would commit an earlier one.
             "--eval-every", "0",
             "--loss-log", log, "--force"], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True)
        self.assertEqual(trained.returncode, 0, trained.stdout)
        before, after = re.search(r"validation loss (\S+) -> (\S+)",
                                  trained.stdout).groups()
        with open(log) as f:
            cpp = [float(line.split(",")[1]) for line in f.read().split()[1:]]
        report = os.path.join(out, "run.json")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fx.main([
                "run", os.path.join(out, "update_plan.seeu"), "--corpus",
                corpus, "--steps", "25", "--seed", "11", "--val-fraction",
                frac, "--log-every", "0", "--report", report]), 0)
        with open(report) as f:
            ran = json.load(f)
        self.assertEqual(len(cpp), 25)
        np.testing.assert_allclose(ran["loss_curve"], cpp, rtol=2e-5)
        self.assertAlmostEqual(ran["val_initial_loss"], float(before), 4)
        self.assertAlmostEqual(ran["val_final_loss"], float(after), 4)

    def test_run_trains_and_price_reports(self):
        plan, corpus, _ = self.plans["dec_f32"]
        report = os.path.join(self.dir, "run.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(fx.main(["run", plan, "--corpus", corpus,
                                      "--steps", "60", "--report", report,
                                      "--log-every", "0"]), 0)
        with open(report) as f:
            ran = json.load(f)
        self.assertLess(ran["loss_curve"][-1], ran["loss_curve"][0])
        self.assertLess(ran["val_final_loss"], ran["val_initial_loss"])

        with contextlib.redirect_stdout(buf):
            self.assertEqual(fx.main([
                "price", plan, "--backends", "numpy32", "--probe", PROBE,
                "--steps-lo", "2",
                "--steps-hi", "4", "--repeats", "1", "--peak-gflops", "100",
                "--report", report]), 0)
        with open(report) as f:
            priced = json.load(f)
        for entry in (priced["frontier"]["numpy32"], priced["cpp"]["cpu"]):
            self.assertTrue(entry["available"])
            for key in ("step_ms", "rows_per_s", "tokens_per_s", "it_per_s",
                        "gemm_gflops", "mfu"):
                self.assertGreater(entry[key], 0)
        self.assertIn("speedup_vs_cpp_cpu", priced["frontier"]["numpy32"])


@unittest.skipIf(np is None, "NumPy not installed")
class DifferTest(unittest.TestCase):
    def test_a_write_outside_the_declared_extents_is_a_mismatch(self):
        """CR2 #143 N33: the per-extent comparison never looked outside the
        extents the validator declared written, so a kernel writing past
        them agreed. A changed byte outside every declared extent is a
        structural mismatch, named by its first byte."""
        differ = fx.Differ(np, 1e-6, 1e-6)
        before = bytes(64)
        after = bytearray(before)
        after[10] = 1   # inside the declared extent at [8, 12)
        after[40] = 1   # outside every declared extent
        trace = [(0, 5, [(8, np.zeros(1, "<f4"))], 0)]
        differ.outside("step 1 train", before, bytes(after), trace)
        self.assertEqual(len(differ.mismatches), 1)
        self.assertIn("outside its declared write extents (first at byte 40)",
                      differ.mismatches[0])
        clean = fx.Differ(np, 1e-6, 1e-6)
        clean.outside("step 1 train", before, bytes(after),
                      trace + [(1, 5, [(40, np.zeros(1, "<f4"))], 0)])
        self.assertEqual(clean.mismatches, [])


if __name__ == "__main__":
    unittest.main()
