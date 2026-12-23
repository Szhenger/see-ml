#!/usr/bin/env python3
"""Run a compiled .seeu update plan through NumPy, PyTorch or MLX (P4, #78).

A build-host interpreter for the plan instruction set — never shipped on a
device, never imported by the compiler or the runtime. It gives the C++
runtime two things it structurally cannot give itself:

  an oracle   every opcode written a second time, independently, from the
              documented mathematics (source/plan/instruction.h). The
              runtime's own tests compare it bit-for-bit against itself, and
              a bit-exact self-comparison reproduces a kernel bug faithfully;
              this one does not share the bug.
  a price     what Accelerate/AMX (PyTorch CPU) or the unified-memory GPU
              (MLX, PyTorch MPS) would buy ON THIS PLAN'S OWN SHAPES, in the
              fields seeml-bench reports, next to the C++ number.

Usage:
    frontier_exec.py info  plan.seeu
    frontier_exec.py diff  plan.seeu --probe build/seeml-plan-probe
                           [--corpus c.sds] [--steps N] [--backend numpy]
                           [--cpp-backend cpu|metal] [--rtol F] [--atol F]
                           [--report out.json]
    frontier_exec.py run   plan.seeu --corpus c.sds [--steps N] [--seed S]
                           [--val-fraction F] [--backend numpy]
    frontier_exec.py price plan.seeu [--corpus c.sds]
                           [--backends torch,mlx] [--probe PATH]
                           [--steps-lo N --steps-hi N --repeats N]
                           [--peak-gflops F] [--report out.json]

`info` needs only the standard library. Everything else needs NumPy; the
`torch`, `torch-mps` and `mlx` backends need those packages and are
reported as unavailable, not failed, where they are missing.

Backends:
    numpy      float64 compute over the f32 arena — the oracle's default: it
               owes nothing to any BLAS's accumulation order.
    numpy32    float32 compute (what a NumPy user would actually run).
    torch      PyTorch on the CPU (Accelerate/AMX on Apple silicon, MKL or
               OpenBLAS elsewhere), zero-copy over the arena bytes.
    torch-mps  PyTorch on the Apple GPU.
    mlx        MLX on the Apple GPU (lazy; evaluated once per step), with
               MLX_ENABLE_TF32=0: true f32 GEMMs.
    mlx-tf32   MLX as it ships: on recent Apple GPUs its matmul defaults to
               a reduced-precision mode (~1e-3 relative error, measured and
               printed) that is faster and is NOT the arithmetic the plan
               specifies — price it, never use it as the oracle. MLX reads
               the switch once per process, so one price run takes one of
               the two.

`diff` is lockstep at INSTRUCTION granularity. `seeml-plan-probe --trace`
runs a section first and returns every extent every instruction wrote;
this interpreter then replays the section, executing instruction i on
exactly the bytes the C++ runtime had before its instruction i, comparing
its writes against the trace at  |a - b| <= atol + rtol * max|b|  (a
per-tensor scale: a cancellation residue is judged against the tensor it
lives in; an integer output — the document starts — must be equal, and
an 8-bit moment code within one level), and adopting the C++ bytes before
instruction i+1. Each opcode
is therefore judged alone: no upstream rounding is amplified into a
downstream verdict (AdamW's first steps divide by |g| + eps, which turns
1e-7 of gradient noise into a visible parameter difference), and a
disagreement names the one instruction that owns it. The train, step
(gradient accumulation), eval and merge sections are all compared. Exit 1 on any disagreement, 2 on a bad command line.
The trace also says, per instruction, whether the C++ backend ran it on a
relaxed kernel (plan v18), and the report carries the totals
(`relaxed_instructions`, `cpp_relaxed_executed`): a numerics certificate is
verified only against a report whose C++ arm took the permission — an
exact-vs-exact diff of a relaxed plan agrees and vouches for nothing
(review F42).
"""
import argparse
import bisect
import hashlib
import json
import math
import os
import resource
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seeml import content_hash, formats  # noqa: E402

# --- The .seeu container (source/plan/schema.h, instruction.h) ---------------

SEEU_MAGIC = formats.SEEU_MAGIC
SEEU_OLDEST, SEEU_NEWEST = formats.SEEU_OLDEST_READABLE, formats.SEEU_VERSION
RODATA_BIT = formats.RODATA_BIT
SOURCE_BIT = formats.SOURCE_BIT
FLAG_RELAXED = formats.FLAG_RELAXED
# The one site name for every relaxed GEMM (v18, kFlagRelaxed), whatever
# its opcode: the certifier prices the site under this name and a diff
# report keys the measured deviation under it, so the two sides of a
# certificate compare like with like (2026-09-24 review, F72). A relaxed
# tiled attention instruction (v20) keeps its opcode's own name, which is
# also the certifier's reduction site for it (attn.fwd.tiled, ...).
RELAXED_SITE = "gemm.relaxed"
RELAXED_GEMM_OPCODES = formats.RELAXED_GEMM_OPCODES
RELAXED_ATTENTION_OPCODES = formats.RELAXED_ATTENTION_OPCODES


def site_of(ins):
    """The name an instruction's measured deviation is keyed under in a
    diff report and its site under in a certificate."""
    if ins.flags & FLAG_RELAXED and ins.opcode in RELAXED_GEMM_OPCODES:
        return RELAXED_SITE
    return OPCODES.get(ins.opcode, str(ins.opcode))


def is_source_ref(ref):
    """A v17 source-model ref: bit 62 set, bit 63 clear."""
    return ref & (RODATA_BIT | SOURCE_BIT) == SOURCE_BIT
NULL_REF = formats.NULL_REF

_HEADER = formats.PLAN_HEADER.struct
_HEADER_FIELDS = formats.PLAN_HEADER.names
_INSTRUCTION = formats.INSTRUCTION.struct

OPCODES = formats.OPCODES
GEMM_OPCODES = (1, 2, 3, 4, 29, 30, 43, 44)
SECTIONS = ("train", "step", "eval", "merge")
NORM_EPS = 1e-5  # what a normalization forward's zero imm word means (v16)
GELU_C, GELU_A = 0.7978845608028654, 0.044715  # the tanh approximation


class PlanError(Exception):
    """A plan, corpus or environment this tool refuses (exit 1)."""


class Instruction:
    __slots__ = ("opcode", "flags", "src", "out", "imm")

    def __init__(self, opcode, flags, src, out, imm=0):
        self.opcode, self.flags, self.src, self.out = opcode, flags, src, out
        self.imm = imm  # v16: opcode-defined immediate (norm epsilon bits)


def bits_f32(word):
    return struct.unpack("<f", struct.pack("<I", word & 0xFFFFFFFF))[0]


def round_bf16(np, t):
    """`t` rounded to the nearest bfloat16 (ties to even) and widened back
    — the one rounding a relaxed GEMM (plan v18, kFlagRelaxed) applies to
    its f32 activation input before the tensor-op multiply. Values already
    representable pass through exactly, as do NaN and the infinities."""
    t = np.asarray(t)
    a = np.ascontiguousarray(t.astype(np.float32))
    u = a.view(np.uint32)
    rounded = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) & np.uint32(
        0xFFFF0000)
    r = np.where(np.isnan(a), u, rounded).astype(np.uint32).view(np.float32)
    return r.astype(t.dtype) if t.dtype != np.float32 else r


f32_bits = formats.f32_bits


def f32(value):
    """`value` rounded to the nearest f32, as a Python float."""
    return bits_f32(f32_bits(value))


def hi_lo(word):
    return word >> 32, word & 0xFFFFFFFF


_U64 = 1 << 64
_EMIT_ENTRY_BYTES = formats.EMIT_ENTRY.struct.size


def header_violation(h, plan_size):
    """PlanHeaderViolation (source/contract/plan_contract.h) rule for rule,
    in its order and in its words: the first violated rule's reason, or
    None. `h` carries the header's fields as attributes. The device refuses
    a plan whose header breaks any of these before a byte of it runs; so
    does this reader, so a plan the device refuses never trains, diffs or
    prices here (CR2 #143: the review's N04 and N05 were rules this copy
    skipped). The C++ statement stays the one the device runs; this is held
    to it by test, rule by rule. The ABI manifest holds the rodata offset
    alignment, the accumulation bound (#223) and the record sizes; the
    version gates (v11 GEMM tiles, v9 gradient accumulation) and the 4-wide
    unroll are literals here, as every version gate of this reader is, held
    by the test alone."""
    def mul_ok(a, b):
        return a * b < _U64

    def range_ok(off, size, limit):
        return off <= limit and size <= limit - off

    counts = ((h.train_instr_count, _INSTRUCTION.size),
              (h.merge_instr_count, _INSTRUCTION.size),
              (h.eval_instr_count, _INSTRUCTION.size),
              (h.step_instr_count, _INSTRUCTION.size),
              (h.emit_count, _EMIT_ENTRY_BYTES))
    if not all(mul_ok(n, size) for n, size in counts):
        return "plan section size overflows"
    align = formats.RODATA_OFFSET_ALIGNMENT
    if h.rodata_size != 0 and h.rodata_offset % align != 0:
        return f"rodata section is not {align}-byte aligned"
    sections = ((h.train_instr_offset, h.train_instr_count * _INSTRUCTION.size),
                (h.merge_instr_offset, h.merge_instr_count * _INSTRUCTION.size),
                (h.eval_instr_offset, h.eval_instr_count * _INSTRUCTION.size),
                (h.step_instr_offset, h.step_instr_count * _INSTRUCTION.size),
                (h.rodata_offset, h.rodata_size),
                (h.persist_init_offset, h.persist_init_size),
                (h.emit_table_offset, h.emit_count * _EMIT_ENTRY_BYTES))
    if not all(range_ok(off, size, plan_size) for off, size in sections):
        return "plan section out of bounds"
    # GEMM tiles (v11, kSeeuGemmTilesVersion): padding below it.
    if h.version < 11 and (h.gemm_tile_k != 0 or h.gemm_tile_n != 0):
        return "plan carries GEMM tile fields below v11"
    if h.gemm_tile_k % 4 != 0:
        return (f"plan gemm_tile_k {h.gemm_tile_k} is not a multiple of the "
                "kernel's 4-wide unroll")
    # Gradient accumulation (v9, kSeeuGradAccumVersion).
    if (h.grad_accum_steps > 1) != (h.step_instr_count > 0):
        return "plan step program presence disagrees with grad_accum_steps"
    if h.grad_accum_steps > formats.MAX_GRAD_ACCUM_STEPS:  # #223
        return (f"plan grad_accum_steps {h.grad_accum_steps} exceeds the "
                f"bound of {formats.MAX_GRAD_ACCUM_STEPS}")
    if h.version < 9 and (h.grad_accum_steps > 1 or h.step_instr_count > 0):
        return "pre-v9 plan carries gradient-accumulation fields"
    if h.batch == 0:
        return "plan batch size is zero"
    if h.input_floats == 0:
        return "plan input width is zero"
    if h.arena_size > _U64 - 64:  # UINT64_MAX - 63
        return "arena size overflows"
    if h.persist_init_size > h.arena_size or h.persistent_size > h.arena_size:
        return "persistent segment exceeds arena"
    # The optimizer hyperparameters (CR1 #142), each finite and in range.
    for name, in_range in (
            ("lr", h.lr > 0.0),
            ("beta1", 0.0 <= h.beta1 < 1.0),
            ("beta2", 0.0 <= h.beta2 < 1.0),
            ("eps", h.eps > 0.0),
            ("weight_decay", h.weight_decay >= 0.0),
            ("clip_norm", h.clip_norm >= 0.0),
            ("min_lr_factor", 0.0 <= h.min_lr_factor <= 1.0)):
        if not (math.isfinite(getattr(h, name)) and in_range):
            return f"plan header {name} is not a finite value in its range"

    # The I/O slots (N04): arena refs, element-aligned and in bounds. A
    # rodata or source ref would be read through the arena pointer and
    # written by the feeder.
    def slot_ok(ref, nbytes):
        return (not ref & RODATA_BIT and not is_source_ref(ref) and
                ref % 4 == 0 and range_ok(ref, nbytes, h.arena_size))
    if not (mul_ok(h.input_floats, 4) and
            slot_ok(h.input_ref, 4 * h.input_floats)):
        return "plan input slot out of bounds"
    if h.label_kind != 0 and not slot_ok(h.label_ref, h.label_bytes):
        return "plan label slot out of bounds"
    if not slot_ok(h.loss_ref, 4):
        return "plan loss slot out of bounds"
    # ... and apart (review 2026-12-14). Each staged slot is trusted for
    # what the feeder proved about the values it stages there — token ids
    # below the embedding table, class labels below the softmax, teacher
    # ids below the ctx-kl classes — and the feeder writes the inputs, then
    # the labels. Slots that overlap hold one's bytes where an instruction
    # reads the other's: with the label slot a soft teacher block (v28),
    # probability bits where the embedding gather reads token ids, or
    # token ids where the ctx-kl pair reads teacher ids — an index no rule
    # bounds. The loss slot inside a staged slot would be the feeder's to
    # overwrite.
    slots = (("input", h.input_ref, 4 * h.input_floats),
             ("label", h.label_ref, h.label_bytes if h.label_kind != 0 else 0),
             ("loss", h.loss_ref, 4))
    for i, (a, a_ref, a_bytes) in enumerate(slots):
        for b, b_ref, b_bytes in slots[i + 1:]:
            if (a_bytes and b_bytes and a_ref < b_ref + b_bytes and
                    b_ref < a_ref + a_bytes):
                return f"plan {a} and {b} slots overlap"
    # ... and the feeder's alone (review 2026-12-15): the merge program
    # runs with nothing staged, so nothing else may fill a staged slot and
    # the slot must hold every row an instruction reads. The persistent
    # image initializes the persistent segment and no more, a checkpoint
    # restores only that segment, and a staged slot lies above it; a token
    # plan's input slot holds one id per batch row and a class label slot
    # one label per batch row. An unstaged slot is then zeros.
    if h.persist_init_size > h.persistent_size:
        return "plan persistent image exceeds the persistent segment"
    if h.input_ref < h.persistent_size:
        return "plan input slot lies in the persistent segment"
    if h.label_kind != 0 and h.label_ref < h.persistent_size:
        return "plan label slot lies in the persistent segment"
    if h.input_kind == 1 and h.input_floats != h.batch:
        return "token plan input slot does not hold one id per batch row"
    if h.label_kind == 1 and h.label_bytes != 4 * h.batch:
        return "plan label slot does not hold one class id per batch row"
    # The data contract (v22, kSeeuDataContractVersion): zero below it;
    # no unknown flag; a split carries a finite fraction in (0, 1) and only
    # a split carries split fields; a pinned corpus names its hash.
    tail = (h.tokenizer_hash or h.corpus_hash or h.split_seed or
            h.val_split_hash or h.val_frac_bits or h.data_flags)
    if h.version < formats.SEEU_DATA_CONTRACT_VERSION and tail:
        return ("plan carries data-contract fields below "
                f"v{formats.SEEU_DATA_CONTRACT_VERSION}")
    if h.data_flags & ~formats.DATA_FLAGS_MASK:
        return "plan data_flags carries unknown bits"
    if (h.data_flags & formats.DATA_FLAG_METADATA and
            h.version < formats.SEEU_METADATA_VERSION):
        return ("plan carries a metadata section below "
                f"v{formats.SEEU_METADATA_VERSION}")
    if h.data_flags & formats.DATA_FLAG_SPLIT:
        frac = struct.unpack("<f", struct.pack("<I", h.val_frac_bits))[0]
        if not (math.isfinite(frac) and 0.0 < frac < 1.0):
            return "plan header val_frac is not a finite value in its range"
    elif h.val_frac_bits or h.split_seed or h.val_split_hash:
        return "plan carries split fields without the split flag"
    if h.data_flags & formats.DATA_FLAG_CORPUS_PINNED and not h.corpus_hash:
        return "plan pins a corpus without its hash"
    return None


def _c_text(raw, allow_empty):
    """A NUL-padded printable-ASCII field, or None (metadata_detail::Text)."""
    end = raw.find(b"\0")
    if end < 0 or (end == 0 and not allow_empty) or any(raw[end:]):
        return None
    if any(b < 0x20 or b > 0x7E for b in raw[:end]):
        return None
    return raw[:end].decode("ascii")


def metadata_violation(h, blob, relaxed_instructions, quantized_instructions=0):
    """PlanMetadataViolation (source/plan/metadata.h), rule for rule: the
    v23 metadata section held to the plan it sits in. Returns (why, None)
    or (None, metadata) — metadata is None for a plan without the flag.
    `quantized_instructions`: the 8-bit moment steps the four programs
    carry (v27, #192)."""
    if not h.data_flags & formats.DATA_FLAG_METADATA:
        if quantized_instructions:
            return ("the plan carries 8-bit moment steps but no metadata "
                    "section to record them"), None
        return None, None
    M, L = formats.PLAN_METADATA, formats.LEDGER_ENTRY
    off = formats.plan_metadata_offset(h.emit_table_offset, h.emit_count)
    if off > len(blob) or len(blob) - off < M.size:
        return "plan metadata section lies outside the plan", None
    m = dict(zip(M.names, M.unpack_from(blob, off)))
    if m["magic"] != formats.PLAN_METADATA_MAGIC:
        return "plan metadata section has a bad magic", None
    if m["format"] != formats.PLAN_METADATA_FORMAT:
        return "unsupported plan metadata format", None
    if m["ledger_count"] > formats.LEDGER_MAX_ENTRIES:
        return "plan metadata ledger is too long", None
    if (m["bytes"] != M.size + m["ledger_count"] * L.size or
            m["bytes"] > len(blob) - off):
        return "plan metadata section size disagrees with its ledger", None
    if m["reserved0"] or m["reserved1"]:
        return "reserved plan metadata words are not zero", None
    flags = m["export_flags"]
    if flags & ~(formats.EXPORT_REPORT_PRESENT | formats.EXPORT_TOKENIZER_PARITY
                 | formats.EXPORT_LOGITS_PARITY):
        return "plan metadata export flags carry unknown bits", None
    report = flags & formats.EXPORT_REPORT_PRESENT
    if not report and (flags or m["export_report_hash"]):
        return "plan metadata carries export fields without a report", None
    if report and not m["export_report_hash"]:
        return "plan metadata names an export report without its hash", None
    if not flags & formats.EXPORT_TOKENIZER_PARITY and m["tokenizer_parity_ids"]:
        return "plan metadata carries parity ids without the parity flag", None
    delta = m["logits_parity_max_delta"]
    if (not math.isfinite(delta) or delta < 0.0 or
            (not flags & formats.EXPORT_LOGITS_PARITY and delta != 0.0)):
        return ("plan metadata logits-parity figure is not a finite "
                "non-negative value under its flag"), None
    ledger, reordered, quantized = [], 0, 0
    quantized_ok = h.version >= formats.SEEU_INT8_MOMENTS_VERSION
    for i in range(m["ledger_count"]):
        raw_pass, arithmetic, count, raw_why = L.unpack_from(
            blob, off + M.size + i * L.size)
        name, why = _c_text(raw_pass, False), _c_text(raw_why, True)
        if name is None or why is None:
            return "plan metadata ledger entry is not NUL-padded text", None
        if arithmetic not in (formats.LEDGER_EXACT, formats.LEDGER_REORDERED) \
                and not (arithmetic == formats.LEDGER_QUANTIZED and quantized_ok):
            return "plan metadata ledger entry has an unknown arithmetic", None
        if arithmetic == formats.LEDGER_EXACT and count:
            return "an exact ledger entry counts changed instructions", None
        if arithmetic == formats.LEDGER_REORDERED and not count:
            return "a reordered ledger entry changes no instruction", None
        if arithmetic == formats.LEDGER_QUANTIZED and not count:
            return "a quantized ledger entry changes no instruction", None
        if arithmetic == formats.LEDGER_QUANTIZED:
            quantized += count
        else:
            reordered += count
        ledger.append({"pass": name, "arithmetic": arithmetic,
                       "instructions": count, "why": why})
    if reordered != relaxed_instructions:
        return (f"the ledger accounts for {reordered} instruction(s) of "
                f"reordered arithmetic, the programs carry "
                f"{relaxed_instructions}"), None
    if quantized != quantized_instructions:
        return (f"the ledger accounts for {quantized} instruction(s) of "
                f"quantized arithmetic, the programs carry "
                f"{quantized_instructions}"), None
    m["ledger"] = ledger
    return None, m


def header_enum_violation(h):
    """VerifyPlanContract's rule after PlanHeaderViolation
    (runtime/loader/contract.cc), in its order and words: the schedule and
    optimizer words each name an enumerator (LrSchedule: 0 constant, 1
    cosine with warmup; OptimizerKind: 0 SGD, 1 AdamW — source/plan/
    config.h, literals here as the version gates are). The device refuses
    any other word at load; `effective_lr` below would run it at a constant
    rate, as the engine would have."""
    if h.lr_schedule not in (0, 1):
        return f"plan header lr_schedule {h.lr_schedule} is not a known schedule"
    if h.optimizer_kind not in (0, 1):
        return (f"plan header optimizer_kind {h.optimizer_kind} is not a "
                "known optimizer")
    return None


class Plan:
    """A parsed .seeu blob: the header as attributes, the four instruction
    streams, and the byte sections. The device's load contract is checked
    here — every rule that the header and an instruction's own words decide
    — because nothing downstream re-checks it: this is a build-host tool,
    but it must neither index outside a file someone handed it nor run a
    plan the device would refuse. What an operand's extent decides is held
    as the bytes are touched (SlotMemory._check, _check_write): the
    validator's per-opcode extents, and its rule that an instruction's
    operands do not overlap, have no second copy here."""

    def __init__(self, blob, path="<memory>"):
        self.path, self.blob = path, blob
        if len(blob) < _HEADER.size:
            raise PlanError(f"{path}: truncated (no plan header)")
        for name, value in zip(_HEADER_FIELDS, _HEADER.unpack_from(blob, 0)):
            setattr(self, name, value)
        if self.magic != SEEU_MAGIC:
            raise PlanError(f"{path}: not a .seeu plan")
        if not SEEU_OLDEST <= self.version <= SEEU_NEWEST:
            raise PlanError(f"{path}: plan version {self.version} is outside "
                            f"[{SEEU_OLDEST}, {SEEU_NEWEST}]")
        why = header_violation(self, len(blob)) or header_enum_violation(self)
        if why:
            raise PlanError(f"{path}: {why}")
        self.sections = {}
        for name in SECTIONS:
            off = getattr(self, name + "_instr_offset")
            count = getattr(self, name + "_instr_count")
            self.sections[name] = [
                Instruction(op, flags, (a, b, c, d), (x, y, z), imm)
                for op, flags, imm, a, b, c, d, x, y, z in
                _INSTRUCTION.iter_unpack(
                    blob[off:off + count * _INSTRUCTION.size])]
        self.grad_accum = max(1, self.grad_accum_steps)
        self._check_immediates()
        self.soft_classes, self.soft_temperature_bits = \
            self._scan_soft_teacher()
        self._check_soft_block_is_staged()
        self._check_executor_contract()
        # v18 / v20: the instructions a certified relaxed kernel may run —
        # all of them, and the frozen-weight GEMMs among them.
        relaxed = [i for name in ("train", "step") for i in self.sections[name]
                   if i.flags & FLAG_RELAXED]
        self.relaxed_instructions = len(relaxed)
        # v23: the metadata section — the manifest words and the ledger.
        quantized = sum(1 for s in SECTIONS for i in self.sections[s]
                        if i.opcode == 58)
        why, self.metadata = metadata_violation(self, blob, len(relaxed),
                                                quantized)
        if why:
            raise PlanError(f"{path}: {why}")
        self.relaxed_gemms = sum(1 for i in relaxed
                                 if i.opcode in RELAXED_GEMM_OPCODES)

    def _check_immediates(self):
        """The device validator's immediate-float rules (CR1 #142), held
        here too: a plan the device refuses must not train, diff or price
        in this tool as if it ran. Every float an instruction carries as
        bits is finite and in its range. (The header's optimizer floats are
        the load contract's, checked by header_violation.)"""
        p = self.path

        def positive(word):
            """A finite positive f32 in the low half, the high half zero."""
            value = bits_f32(word)
            return word >> 32 == 0 and math.isfinite(value) and value > 0.0
        t_min = f32(formats.KL_TEMPERATURE_MIN)
        t_max = f32(formats.KL_TEMPERATURE_MAX)
        for section in SECTIONS:
            for index, ins in enumerate(self.sections[section]):
                op, where = ins.opcode, f"{p}: {section} #{index}"
                if op == 28 and not positive(ins.src[1]):
                    raise PlanError(f"{where}: the clip_norm threshold must "
                                    "be a finite positive float")
                if op in (53, 54) and self.version < formats.SEEU_GLOBAL_CLIP_VERSION:
                    raise PlanError(f"{where}: global clip opcode {op} in a "
                                    f"pre-v{formats.SEEU_GLOBAL_CLIP_VERSION} plan")
                if op == 54 and not positive(ins.src[2]):
                    raise PlanError(f"{where}: the global clip threshold must "
                                    "be a finite positive float")
                if op == 58 and \
                        self.version < formats.SEEU_INT8_MOMENTS_VERSION:
                    raise PlanError(f"{where}: 8-bit moment opcode {op} in a "
                                    "pre-v"
                                    f"{formats.SEEU_INT8_MOMENTS_VERSION} plan")
                if op in (17, 18, 58) and ins.out[1] != 0:
                    if self.version < 12:
                        raise PlanError(f"{where}: an optimizer step carries "
                                        "a clip threshold in a pre-v12 plan")
                    if not positive(ins.out[1]):
                        raise PlanError(f"{where}: the optimizer step's clip "
                                        "threshold must be a finite positive "
                                        "float")
                if op in (15, 16):
                    hi, lo = hi_lo(ins.out[2] if op == 15 else ins.out[1])
                    t = bits_f32(lo)
                    if not (math.isfinite(t) and t_min <= t <= t_max):
                        raise PlanError(f"{where}: the kl_distill temperature "
                                        "must be a finite float in [1e-3, "
                                        "1e3]")
                    if hi and self.version < 8:
                        raise PlanError(f"{where}: kl_distill carries a loss "
                                        "scale in a pre-v8 plan")
                    if hi and not positive(hi):
                        raise PlanError(f"{where}: the kl_distill loss scale "
                                        "must be a finite positive float")
                if op in (59, 60):
                    self._check_ctx_kl(ins, where, positive)
                if op in (29, 30):
                    self._check_q8_scales(ins, where, positive)
                # The accumulating GEMM's alpha (in[3], low word): finite,
                # the high word zero — the validator's rule of 2026-11-25.
                if op == 4 and (ins.src[3] >> 32 != 0 or not math.isfinite(
                        bits_f32(ins.src[3]))):
                    raise PlanError(f"{where}: the accumulating GEMM's "
                                    "alpha must be a finite float")
                # The standalone scale's alpha (in[2]) and the fill's value
                # (in[1]), held the same way — the validator's rule of
                # 2026-12-08: one multiplies every element, the other is
                # stored into every element. Zero is a value; a word nobody
                # set (the null ref) is not.
                if op == 9 and (ins.src[2] >> 32 != 0 or not math.isfinite(
                        bits_f32(ins.src[2]))):
                    raise PlanError(f"{where}: the scale alpha must be a "
                                    "finite float")
                if op == 19 and (ins.src[1] >> 32 != 0 or not math.isfinite(
                        bits_f32(ins.src[1]))):
                    raise PlanError(f"{where}: the fill value must be a "
                                    "finite float")
                # The rotary base (rope fwd / bwd out[2], the table's
                # out[1]): finite and above 1, the high word zero, as the
                # validator holds it — the interpreter takes its log.
                if op in (33, 34, 45):
                    word = ins.out[1] if op == 45 else ins.out[2]
                    base = bits_f32(word)
                    if word >> 32 != 0 or not (math.isfinite(base)
                                               and base > 1.0):
                        raise PlanError(f"{where}: the rotary base must be "
                                        "a finite float above 1")
                if ins.imm:
                    self._check_imm_word(ins, where)
                if op == 46:
                    self._check_fused_immediates(ins, where)

    def _check_ctx_kl(self, ins, where, positive):
        """The ctx-kl pair's words (v28): T finite in [1e-3, 1e3], the loss
        scale (written as T^2) explicit, finite and positive — a zero high
        word is refused, not read as 1.0 (the pre-v8 KL family's
        convention; a v28 opcode has no pre-scale past) — and k in
        [1, 256] and at most C."""
        if self.version < formats.SEEU_CTX_KL_VERSION:
            raise PlanError(f"{where}: context-distillation opcode "
                            f"{ins.opcode} in a pre-v"
                            f"{formats.SEEU_CTX_KL_VERSION} plan")
        _, c, t, _, k = ctx_kl_words(ins)
        if not (math.isfinite(t) and f32(formats.KL_TEMPERATURE_MIN) <= t <=
                f32(formats.KL_TEMPERATURE_MAX)):
            raise PlanError(f"{where}: the ctx_kl temperature must be a "
                            "finite float in [1e-3, 1e3]")
        if not positive(ins.out[1] >> 32):
            raise PlanError(f"{where}: the ctx_kl loss scale must be a "
                            "finite positive float")
        if not 1 <= k <= min(formats.CTX_KL_MAX_K, c):
            raise PlanError(f"{where}: the ctx_kl top-k {k} is not in [1, "
                            f"min({formats.CTX_KL_MAX_K}, C = {c})]")

    def _check_soft_block_is_staged(self):
        """The executor contract's ctx-kl rules (runtime/loader/contract.cc,
        SoftTeacherBlockIsStaged and the label_kind 3 rule): the pair
        indexes the logits with the teacher's raw ids, so its soft operand
        is the staged label slot of a plan that declares the block
        (label_kind 3), its rows are the staged batch, and the slot holds
        exactly the block of the instruction's own k — a block of another k
        would be read at the wrong offsets (ids as probabilities, with no
        refusal). And a plan that stages the block trains and scores on it:
        its train and eval programs both carry a ctx_kl."""
        carries = {name: False for name in SECTIONS}
        for name in SECTIONS:
            for index, ins in enumerate(self.sections[name]):
                if ins.opcode not in (59, 60):
                    continue
                carries[name] = True
                where = f"{self.path}: {name} #{index}"
                n, _, _, _, k = ctx_kl_words(ins)
                if self.label_kind != LABEL_KIND_SOFT_TEACHER:
                    raise PlanError(
                        f"{where}: context distillation in a plan without "
                        "the soft teacher block (label_kind 3)")
                if ins.src[1] != self.label_ref:
                    raise PlanError(f"{where}: the soft teacher block is not "
                                    "the plan's staged label slot")
                if n != self.batch:
                    raise PlanError(f"{where}: ctx_kl row count disagrees "
                                    "with the plan batch")
                if self.batch * (8 + 8 * k) != self.label_bytes:
                    raise PlanError(
                        f"{where}: the label slot does not hold the soft "
                        f"teacher block of ctx_kl's top-k {k}")
        if self.label_kind == LABEL_KIND_SOFT_TEACHER and not (
                carries["train"] and carries["eval"]):
            raise PlanError(
                f"{self.path}: plan stages the soft teacher block "
                "(label_kind 3) but its train and eval programs do not both "
                "carry a ctx_kl")

    # What an opcode's flags word may carry (the validator's FlagsOk): the
    # bits, the plan version that defined them, the opcodes they are for.
    _FLAG_RULES = (
        (formats.FLAG_EPILOGUE_BIAS, 5, (1, 43)),
        (formats.FLAG_EPILOGUE_ACT_MASK, 5, (1, 29, 43)),
        (formats.FLAG_GEMM_ADDEND, 14, (1, 2, 3)),
        (formats.FLAG_Q8_COL_SCALE, 17, (29, 30)),
        (FLAG_RELAXED, 18, RELAXED_GEMM_OPCODES),
        (FLAG_RELAXED, 20, RELAXED_ATTENTION_OPCODES),
        (FLAG_RELAXED, formats.SEEU_TILED_SEGMENT_MASK_VERSION, (57,)))

    def _check_flags(self, ins, where):
        """Every set bit is one this opcode defines in this plan's version:
        an interpreter applies, or ignores, the word without asking."""
        allowed = 0
        for bits, version, opcodes in self._FLAG_RULES:
            if self.version >= version and ins.opcode in opcodes:
                allowed |= bits
        if ins.flags & ~allowed:
            raise PlanError(f"{where}: unknown or misplaced instruction flags "
                            f"{ins.flags} (opcode {ins.opcode})")
        if ins.flags & formats.FLAG_GEMM_ADDEND and ins.flags & (
                formats.FLAG_EPILOGUE_BIAS | formats.FLAG_EPILOGUE_ACT_MASK):
            raise PlanError(f"{where}: GEMM addend combined with a bias / "
                            "activation epilogue")

    def _check_staged_reads(self, ins, where):
        """A cross-entropy indexes its rows with raw labels and a gather its
        table with raw token ids. What is proven of either — every id below
        the width it indexes — is proven of the staged slot's rows alone, so
        that is the operand, its rows are the batch, and the plan declares
        what it stages (contract.cc, SoftmaxLabelsAreStaged and
        EmbeddingTokensAreStaged). Any other operand reads bytes nothing
        checked: under --loss xent+ctx-kl, the teacher's ids as labels."""
        why = None
        if ins.opcode in (11, 12, 51, 52):
            masked = bool(self.data_flags & formats.DATA_FLAG_MASKED_LOSS)
            if ins.opcode in (51, 52) and not masked:
                why = ("masked cross-entropy in a plan without the "
                       "masked-loss flag")
            elif ins.opcode in (11, 12) and masked:
                why = ("plain cross-entropy in a plan that carries the "
                       "masked-loss flag")
            elif self.label_kind not in (1, LABEL_KIND_SOFT_TEACHER):
                why = "softmax cross-entropy in a plan without class labels"
            elif ins.src[1] != self.label_ref:
                why = "softmax labels are not the plan's staged label slot"
            elif ins.out[0] != self.batch:
                why = "softmax row count disagrees with the plan batch"
        elif ins.opcode == 41:
            if self.input_kind != 1:
                why = "embedding gather in a plan without token input"
            elif ins.src[0] != self.input_ref:
                why = "embedding tokens are not the plan's staged input slot"
            elif ins.out[0] != self.batch:
                why = "embedding row count disagrees with the plan batch"
        if why:
            raise PlanError(f"{where}: {why}")

    def _check_executor_contract(self):
        """The executor contract (runtime/loader/contract.cc) and the
        loader's scans over the programs (plan_loader.cc), in their words:
        the flags, what a data-dependent read may read, where a relaxed
        instruction or an optimizer step may stand, the one softmax width
        the labels are bounded by, and a token plan's geometry."""
        widths, opcodes = set(), set()
        for name in SECTIONS:
            for index, ins in enumerate(self.sections[name]):
                where = f"{self.path}: {name} #{index}"
                opcodes.add(ins.opcode)
                if ins.opcode in (11, 51):
                    widths.add(ins.out[1])
                self._check_flags(ins, where)
                self._check_staged_reads(ins, where)
                if name in ("eval", "merge"):  # these score or merge
                    if ins.flags & FLAG_RELAXED:
                        raise PlanError(f"{where}: a relaxed instruction "
                                        "outside the train / step programs "
                                        f"(opcode {ins.opcode})")
                    if ins.opcode in (17, 18, 58):
                        raise PlanError(f"{where}: an optimizer step outside "
                                        "the train / step programs (opcode "
                                        f"{ins.opcode})")
        why = None
        if len(widths) > 1:
            why = "plan softmax class widths disagree across programs"
        elif self.label_kind == 1 and not widths:
            why = ("class-label plan carries no softmax cross-entropy — its "
                   "labels could never be validated")
        elif (self.data_flags & formats.DATA_FLAG_MASKED_LOSS
              and not opcodes & {51, 52}):
            why = ("plan carries the masked-loss flag but no masked "
                   "cross-entropy")
        elif self.input_kind > 1:
            why = f"unknown plan input kind {self.input_kind}"
        elif self.input_kind == 1 and not self.vocab():
            why = ("token plan carries no embedding — its token ids could "
                   "never be validated")
        elif self.input_kind == 1 and (not self.seq_len or
                                       self.batch % self.seq_len):
            why = ("token plan sequence length must be nonzero and divide "
                   "the batch")
        if why:
            raise PlanError(f"{self.path}: {why}")

    def _scan_soft_teacher(self):
        """The loader's scan (A2): every 59/60 of every program names one
        class count C — the bound on the corpus's soft ids — and one
        temperature, which the corpus's teacher must have used. (0, 0)
        for a plan without the pair."""
        words = {(hi_lo(i.out[0])[1], i.out[1] & 0xFFFFFFFF)
                 for name in SECTIONS for i in self.sections[name]
                 if i.opcode in (59, 60)}
        if len({c for c, _ in words}) > 1:
            raise PlanError(f"{self.path}: the ctx-kl instructions disagree "
                            "on the class count")
        if len({t for _, t in words}) > 1:
            raise PlanError(f"{self.path}: the ctx-kl instructions disagree "
                            "on the temperature")
        return next(iter(words)) if words else (0, 0)

    def _check_imm_word(self, ins, where):
        """The imm word, as the device validator holds it: a normalization
        forward's epsilon (v16), finite and positive; an f32 GEMM's alpha
        (v19), finite, nonzero and never on a relaxed instruction; and zero
        on every other opcode or version, where Execute() would ignore it."""
        norm = ins.opcode in (26, 31) and self.version >= 16
        gemm = ins.opcode in (1, 2, 3) and self.version >= 19
        if not (norm or gemm):
            raise PlanError(f"{where}: the instruction carries an imm word "
                            "its opcode does not define")
        value = bits_f32(ins.imm)
        if norm and not (math.isfinite(value) and value > 0.0):
            raise PlanError(f"{where}: the normalization epsilon must be a "
                            "finite positive float")
        if gemm and not (math.isfinite(value) and value != 0.0):
            raise PlanError(f"{where}: the GEMM alpha must be a finite "
                            "nonzero float")
        if gemm and ins.flags & FLAG_RELAXED:
            raise PlanError(f"{where}: a GEMM alpha on a relaxed instruction")

    def _check_fused_immediates(self, ins, where):
        """A fused map's immediates (v13): every one a scale stage names is
        a finite f32, every one none names is zero — the device's rule."""
        used = [False, False]
        for s in range(4):
            stage = (ins.out[1] >> (8 * s)) & 0xFF
            if stage & 0x0F == 0:
                break
            if stage & 0x0F == 3:  # scale: the stage's arg is the immediate
                arg = (stage >> 4) & 0x3
                if arg > 1:
                    raise PlanError(f"{where}: a fused scale stage names "
                                    f"immediate {arg}")
                used[arg] = True
        for i in range(2):
            word = (ins.out[2] >> (32 * i)) & 0xFFFFFFFF
            if used[i] and not math.isfinite(bits_f32(word)):
                raise PlanError(f"{where}: fused immediate {i} is not a "
                                "finite float")
            if not used[i] and word != 0:
                raise PlanError(f"{where}: fused immediate {i} is set but "
                                "no stage reads it")

    def _check_q8_scales(self, ins, where, positive):
        """A quantized GEMM's dequant scale: the per-tensor f32 in in[3],
        or — under the column-scale flag — the rodata vector in[3] names, N
        floats in the forward (NN), K in the dX GEMM (NT), each finite and
        positive."""
        if not ins.flags & formats.FLAG_Q8_COL_SCALE:
            if not positive(ins.src[3]):
                raise PlanError(f"{where}: the quantized GEMM's dequant "
                                "scale must be a finite positive float")
            return
        count = ins.out[2] if ins.opcode == 30 else ins.out[1]
        ref = ins.src[3]
        off = ref & (RODATA_BIT - 1)
        if not ref & RODATA_BIT or off + 4 * count > self.rodata_size:
            raise PlanError(f"{where}: the column scales lie outside the "
                            "rodata section")
        start = self.rodata_offset + off
        for i, (scale,) in enumerate(struct.iter_unpack(
                "<f", bytes(self.blob[start:start + 4 * count]))):
            if not (math.isfinite(scale) and scale > 0.0):
                raise PlanError(f"{where}: column scale {i} is not a finite "
                                "positive float")

    @classmethod
    def load(cls, path):
        try:
            with open(path, "rb") as f:
                # A bytearray: PyTorch's zero-copy frombuffer wants a
                # writable buffer even for tensors it only reads.
                return cls(bytearray(f.read()), path)
        except OSError as e:
            raise PlanError(f"cannot read {path}: {e}")

    def initial_arena(self):
        """The engine's arena at load: zeros, with the persistent prefix
        (adapters, optimizer state, accumulators) set to its initial image."""
        arena = bytearray(self.arena_size)
        o, n = self.persist_init_offset, self.persist_init_size
        arena[:n] = self.blob[o:o + n]  # the engine's memcpy, over zeros
        return arena

    def effective_lr(self, step, horizon=0):
        """UpdateEngine::EffectiveLr in f32 arithmetic: linear warmup, then
        cosine to lr * min_lr_factor across the RUN's horizon (E8, #91: the
        steps the update actually trains; 0 = the plan's default_steps),
        clamped after."""
        base = f32(self.lr)
        if self.lr_schedule != 1:
            return base
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return f32(f32(base * f32(step)) / f32(self.warmup_steps))
        horizon = max(0, (horizon or self.default_steps) - self.warmup_steps)
        floor = f32(base * f32(self.min_lr_factor))
        if horizon == 0 or step - self.warmup_steps >= horizon:
            return floor
        t = f32(f32(step - self.warmup_steps) / f32(horizon))
        cos = f32(math.cos(f32(f32(math.pi) * t)))
        return f32(floor + f32(f32(f32(base - floor) * 0.5) * f32(1.0 + cos)))

    def gemm_flops(self, section="train"):
        """seeml-bench's GemmFlopsPerStep: 2*M*N*K over the GEMM family."""
        return sum(2 * i.out[0] * i.out[1] * i.out[2]
                   for i in self.sections[section]
                   if i.opcode in GEMM_OPCODES)

    def label_classes(self):
        """The narrowest softmax width over every program — the bound the
        feeder contract holds class labels to (CR2 #143 F07: the engine
        scans all four programs; a softmax in the merge or step program
        narrows the bound too)."""
        # The plain and the masked forward (11, 51): the engine's
        # num_classes scan folds both pairs, and a masked plan carries no
        # opcode 11 at all.
        widths = [i.out[1] for name in SECTIONS
                  for i in self.sections[name] if i.opcode in (11, 51)]
        return min(widths) if widths else 0

    def vocab(self):
        """The narrowest embedding table over every program (F07, as
        above)."""
        sizes = [i.out[1] >> 32 for name in SECTIONS
                 for i in self.sections[name] if i.opcode == 41]
        return min(sizes) if sizes else 0

    def histogram(self):
        out = {}
        for name in SECTIONS:
            for ins in self.sections[name]:
                key = OPCODES.get(ins.opcode, f"unknown({ins.opcode})")
                out.setdefault(key, {}).setdefault(name, 0)
                out[key][name] += 1
        return out


# --- The SDS corpus and the feeder (runtime/pipeline/dataset.cc) ---------------

SDS_MAGIC = formats.SDS_MAGIC
_SDS_HEAD = formats.SDS_HEADER_BYTES
# A plan's label_kind for context distillation (plan_contract.h
# kLabelKindSoftTeacher): the label slot holds the batch's labels, then the
# sparse teacher block — label_bytes = batch * (8 + 8k).
LABEL_KIND_SOFT_TEACHER = formats.LABEL_KIND_SOFT_TEACHER
_MASK64 = (1 << 64) - 1


def _splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return state, z ^ (z >> 31)


# The compiled held-out split (source/contract/split.h), mirrored word for
# word: Fisher-Yates over [0, n) from splitmix64 seeded in the split's own
# domain, the first HeldOutCount positions held out, sorted.
SPLIT_DOMAIN = 0x53504C49545F3031


def held_out_count(n, frac):
    if n < 2:
        return 0
    # The fraction at the header's f32 precision (val_frac_bits), as C++
    # HeldOutCount takes it: a raw literal such as 0.7 rounds the same way.
    frac = struct.unpack("<f", struct.pack("<f", float(frac)))[0]
    k = int(n * frac)
    k = max(k, 1)
    return min(k, n - 1)


def held_out_indices(n, seed, frac):
    k = held_out_count(n, frac)
    if k == 0:
        return []
    perm = list(range(n))
    state, z = _splitmix64((seed ^ SPLIT_DOMAIN) & _MASK64)
    state = z | 1
    for i in range(n - 1, 0, -1):
        state, z = _splitmix64(state)
        j = z % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return sorted(perm[:k])


def split_hash(held):
    return content_hash.content_hash64(struct.pack(f"<{len(held)}Q", *held))


def val_frac_of(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def effective_val_fraction(plan, val_fraction, default=0.1):
    """The fraction a run holds out: the plan's own for a compiled split,
    else `val_fraction` (None = `default`)."""
    if plan.data_flags & formats.DATA_FLAG_SPLIT:
        return val_frac_of(plan.val_frac_bits)
    return default if val_fraction is None else val_fraction


def corpus_for_plan(np, plan, path, val_fraction=None, default=0.1):
    """(train, validation) for `plan` from the corpus at `path`, prepared as
    the emitted runner prepares them. A plan that compiled its split
    (kDataFlagSplit) names the held-out records: the same function of
    (records, seed, fraction) is recomputed and its hash must be the
    plan's, and a `val_fraction` is refused as not this run's decision.
    Otherwise `val_fraction` (None = `default`) splits by position; 0 is no
    split. The whole corpus is checked against the plan BEFORE it is split
    — every rule is per header or per record, so one check over the union
    is the engine's two checks (UpdateEngine::TrainImpl validates the
    training set and the validation set alike), and the held-out records
    are bounded as the device bounds them."""
    corpus = Corpus(np, path)
    if plan.data_flags & formats.DATA_FLAG_SPLIT:
        if val_fraction is not None:
            raise PlanError("the plan compiled its validation split "
                            f"(seed {plan.split_seed}, fraction "
                            f"{val_frac_of(plan.val_frac_bits):g}); "
                            "--val-fraction is not a runner decision")
        held = held_out_indices(corpus.num_samples, plan.split_seed,
                                val_frac_of(plan.val_frac_bits))
        h = split_hash(held) if held else 0
        if not held or h != plan.val_split_hash:
            raise PlanError("the corpus does not yield the plan's compiled "
                            "split (split hash mismatch): the plan was "
                            "compiled over another corpus")
        corpus.split_hash = h  # the identity both halves will carry
        corpus.check(plan)
        return corpus.split_held_out(held, h)
    corpus.check(plan)
    frac = default if val_fraction is None else val_fraction
    if frac > 0.0:
        return corpus.split_validation(frac)
    return corpus, None


def token_bound(plan):
    """The bound the feeder holds a token plan's ids to (VerifyFeederContract,
    runtime/loader/contract.cc): the narrowest embedding table and, as
    next-token labels, the head — the narrowest softmax width and the ctx-kl
    loss's class count C, which narrows them though no kernel reads those
    labels without a softmax (the compiler's rule, HoldToModel)."""
    bound = plan.vocab()
    for classes in (plan.label_classes(), plan.soft_classes):
        if classes and (bound == 0 or classes < bound):
            bound = classes
    return bound


class Corpus:
    """An .sds corpus served exactly as the C++ feeder serves it: a
    positional tail split, then a fresh Fisher-Yates permutation per epoch
    from one splitmix64 stream. Token corpora move whole records."""

    def __init__(self, np, path):
        self.np = np
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError as e:
            raise PlanError(f"cannot read {path}: {e}")
        if len(raw) < _SDS_HEAD:
            raise PlanError(f"{path}: truncated (no SDS header)")
        (magic, version, self.num_samples, self.input_dim, self.label_kind,
         self.input_kind, self.label_dim) = formats.SDS_HEADER.unpack_from(raw)
        if magic != SDS_MAGIC or not (
                formats.SDS_MIN_VERSION <= version <= formats.SDS_VERSION):
            raise PlanError(f"{path}: not an SDS v1-v4 corpus")
        # v3 (S2 #148 / S3 #149): the tokenizer identity and the flags —
        # a per-position loss mask on token records — mirroring
        # Dataset::LoadFromFile's rules in its words.
        head = formats.sds_header_bytes(version)
        self.tokenizer_hash, flags = 0, 0
        self.soft_k = self.soft_temperature_bits = 0
        if version >= 3:
            if len(raw) < head:
                raise PlanError(f"{path}: truncated (no SDS v3 header)")
            (self.tokenizer_hash, flags, reserved0,
             reserved1) = formats.SDS_HEADER_V3_TAIL.unpack_from(raw, _SDS_HEAD)
            # v4 gives the reserved words meaning: soft_k, and the soft
            # temperature's f32 bits in reserved1's low half.
            if version < 4 and (reserved0 or reserved1):
                raise PlanError(f"{path}: reserved SDS header words are not "
                                "zero")
            known = formats.SDS_FLAG_MASKED | (
                formats.SDS_FLAG_SOFT_LABELS if version >= 4 else 0)
            if flags & ~known:
                raise PlanError(f"{path}: unknown SDS flags")
            if flags & formats.SDS_FLAG_MASKED and self.input_kind != 1:
                raise PlanError(f"{path}: a loss mask needs token records")
            if version >= 4:
                self._soft_header(path, flags, reserved0, reserved1)
        why = None
        if not self.num_samples or not self.input_dim:
            why = "empty dataset"
        elif self.input_kind > 1 or (version < 2 and self.input_kind):
            why = "unknown input kind"
        elif self.input_kind == 1 and (self.label_kind != 1 or self.label_dim):
            why = ("token corpora derive next-token class labels (label_kind "
                   "1, label_dim 0)")
        elif self.label_kind == 2 and not self.label_dim:
            why = "label dim out of range"
        if why:
            raise PlanError(f"{path}: {why}")
        self.masked = bool(flags & formats.SDS_FLAG_MASKED)
        self._raw, self.content_hash, self.split_hash = raw, None, 0
        n, d = self.num_samples, self.input_dim
        if self.input_kind == 1:
            mask_bytes = formats.sds_mask_bytes(d) if self.masked else 0
            if self.soft_k:
                mask_bytes = formats.sds_soft_bytes(d, self.soft_k)
            self.record = (d + 1) * 4 + mask_bytes
            if len(raw) - head < n * self.record:
                raise PlanError(f"{path}: truncated records")
            if len(raw) - head != n * self.record:
                raise PlanError(f"{path}: dataset payload does not fill the "
                                f"file: {len(raw) - head - n * self.record} "
                                "trailing byte(s)")
            rows = np.frombuffer(raw, np.uint8, n * self.record,
                                 head).reshape(n, self.record)
            self.tokens = np.ascontiguousarray(
                rows[:, :(d + 1) * 4]).view("<i4").reshape(n, d + 1)
            if self.masked:
                self.mask = np.ascontiguousarray(
                    rows[:, (d + 1) * 4:(d + 1) * 4 + d])
                if not np.isin(self.mask, (0, 1)).all():
                    raise PlanError(f"{path}: a loss mask byte is not 0 or 1")
                if not self.mask.any(axis=1).all():
                    bad = int(np.flatnonzero(~self.mask.any(axis=1))[0])
                    raise PlanError(f"{path}: record {bad} carries no target "
                                    "position")
            else:
                self.mask = None
            if self.soft_k:
                self._soft_records(path, rows, n, d)
        else:
            self.label_nbytes = {0: 0, 1: 4, 2: 4 * self.label_dim}.get(
                self.label_kind)
            if self.label_nbytes is None:
                raise PlanError(f"{path}: unknown label kind")
            self.record = d * 4 + self.label_nbytes
            if len(raw) - head < n * self.record:
                raise PlanError(f"{path}: truncated records")
            if len(raw) - head != n * self.record:
                raise PlanError(f"{path}: dataset payload does not fill the "
                                f"file: {len(raw) - head - n * self.record} "
                                "trailing byte(s)")
            rows = np.frombuffer(raw, np.uint8, n * self.record,
                                 head).reshape(
                n, self.record)
            self.inputs = np.ascontiguousarray(rows[:, :d * 4])
            self.labels = np.ascontiguousarray(rows[:, d * 4:])
            self.mask = None
        self.order, self.cursor, self.state = None, 0, 0

    def _soft_header(self, path, flags, k, word):
        """SDS v4's header rules: the soft flag (and no mask, not yet), a
        token corpus, soft_k in [1, 256], the temperature a finite f32 in
        [1e-3, 1e3] with reserved1's high half zero."""
        if not flags & formats.SDS_FLAG_SOFT_LABELS:
            raise PlanError(f"{path}: an SDS v4 corpus carries soft labels")
        if flags & formats.SDS_FLAG_MASKED:
            raise PlanError(f"{path}: a soft-labelled corpus carries no loss "
                            "mask (not yet)")
        if self.input_kind != 1 or self.label_kind != 1:
            raise PlanError(f"{path}: soft labels need token records")
        if not 1 <= k <= formats.SDS_SOFT_K_MAX:
            raise PlanError(f"{path}: soft_k {k} is not in [1, "
                            f"{formats.SDS_SOFT_K_MAX}]")
        t = bits_f32(word & 0xFFFFFFFF)
        if word >> 32 or not (math.isfinite(t) and f32(
                formats.KL_TEMPERATURE_MIN) <= t <= f32(
                    formats.KL_TEMPERATURE_MAX)):
            raise PlanError(f"{path}: the soft temperature is not a finite "
                            "float in [1e-3, 1e3]")
        self.soft_k, self.soft_temperature_bits = k, word & 0xFFFFFFFF

    def _soft_records(self, path, rows, n, s):
        """The teacher blocks after the tokens — ids [n, S, k], probs [n,
        S, k], rest [n, S] — and the corpus validity rules, each refusal
        naming its record and position: ids in [0, 2^31) and distinct,
        every probability and the rest finite in [0, 1], and their sum
        within (k + 2) 2^-22 of 1. Order is not required."""
        np, k = self.np, self.soft_k
        at = (s + 1) * 4

        def block(width, kind, shape):
            nonlocal at
            out = np.ascontiguousarray(rows[:, at:at + width]).view(
                kind).reshape(shape)
            at += width
            return out
        self.soft_ids = block(4 * s * k, "<i4", (n, s, k))
        self.soft_probs = block(4 * s * k, "<f4", (n, s, k))
        self.soft_rest = block(4 * s, "<f4", (n, s))
        ids, probs, rest = self.soft_ids, self.soft_probs, self.soft_rest

        def refuse(bad, what):
            if bad.any():
                r, pos = (int(v) for v in np.argwhere(bad)[0])
                raise PlanError(f"{path}: record {r} position {pos}: {what}")
        refuse((ids < 0).any(axis=-1), "a soft id is negative")
        ranked = np.sort(ids, axis=-1)
        refuse((ranked[..., 1:] == ranked[..., :-1]).any(axis=-1),
               "the soft ids repeat")
        refuse((~np.isfinite(probs) | (probs < 0) | (probs > 1)).any(axis=-1),
               "a soft probability is not a finite value in [0, 1]")
        refuse(~np.isfinite(rest) | (rest < 0) | (rest > 1),
               "the rest mass is not a finite value in [0, 1]")
        total = probs.astype(np.float64).sum(axis=-1) + rest
        refuse(np.abs(total - 1.0) > (k + 2) * 2.0 ** -22,
               "the soft probabilities and the rest mass do not sum to 1")

    def _view(self, lo, hi):
        return self._take(slice(lo, hi))  # a zero-copy view of the records

    def _take(self, idx):
        """The records `idx` selects (a slice, an index array or a boolean
        mask), in that order, as a new corpus."""
        other = object.__new__(Corpus)
        other.__dict__.update(self.__dict__)
        if self.input_kind == 1:
            other.tokens = self.tokens[idx]
            if self.mask is not None:
                other.mask = self.mask[idx]
            if self.soft_k:
                other.soft_ids = self.soft_ids[idx]
                other.soft_probs = self.soft_probs[idx]
                other.soft_rest = self.soft_rest[idx]
            other.num_samples = int(other.tokens.shape[0])
        else:
            other.inputs, other.labels = self.inputs[idx], self.labels[idx]
            other.num_samples = int(other.inputs.shape[0])
        other.order, other.cursor = None, 0
        return other

    def split_held_out(self, held, split_hash):
        """(train, validation): the records at `held` (sorted, distinct)
        held out — Dataset::SplitHeldOut; both halves carry `split_hash`,
        the feeder contract's split identity."""
        np = self.np
        n = self.num_samples
        held = np.asarray(list(held), dtype=np.int64)
        if held.size == 0 or held.size >= n:
            raise PlanError("the held-out set must leave at least one record "
                            "on each side")
        if held[0] < 0 or held[-1] >= n or (np.diff(held) <= 0).any():
            raise PlanError("held-out indices are not sorted, distinct and "
                            "below the corpus")
        keep = np.ones(n, dtype=bool)
        keep[held] = False
        train = self._take(keep)
        val = self._take(held)
        train.split_hash = val.split_hash = split_hash
        return train, val

    def split_validation(self, fraction):
        """(train, validation): the tail `fraction` of the samples is held
        out, by position — Dataset::SplitValidation."""
        n = self.num_samples
        val_n = min(max(int(n * fraction), 1), n - 1)
        return self._view(0, n - val_n), self._view(n - val_n, n)

    def enable_shuffle(self, seed):
        self.state, z = _splitmix64(seed & _MASK64)
        self.state = z | 1
        self._reshuffle()

    def _reshuffle(self):
        order = list(range(self.num_samples))
        for i in range(self.num_samples - 1, 0, -1):
            self.state, z = _splitmix64(self.state)
            j = z % (i + 1)
            order[i], order[j] = order[j], order[i]
        self.order = order

    def _next(self):
        i = self.cursor if self.order is None else self.order[self.cursor]
        self.cursor += 1
        if self.cursor == self.num_samples:
            self.cursor = 0
            if self.order is not None:
                self._reshuffle()
        return i

    def batch(self, plan):
        """(input_bytes, label_bytes) for one compiled batch; a soft corpus
        adds the batch rows' teacher (ids [N, k], probs [N, k], rest [N]),
        which Executor.stage lays into the label slot."""
        np = self.np
        if self.input_kind == 1:
            ids = [self._next() for _ in range(plan.batch // self.input_dim)]
            recs = self.tokens[ids]
            if self.soft_k:
                k = self.soft_k
                return (np.ascontiguousarray(recs[:, :-1]).tobytes(),
                        np.ascontiguousarray(recs[:, 1:]).tobytes(),
                        (self.soft_ids[ids].reshape(-1, k),
                         self.soft_probs[ids].reshape(-1, k),
                         self.soft_rest[ids].reshape(-1)))
            labels = np.ascontiguousarray(recs[:, 1:])
            if self.mask is not None:
                # A masked position stages the label -1, which the masked
                # cross-entropy ignores (Dataset::FillBatch).
                labels = np.where(self.mask[ids] != 0, labels,
                                  np.int32(-1)).astype("<i4")
            return (np.ascontiguousarray(recs[:, :-1]).tobytes(),
                    labels.tobytes())
        ids = [self._next() for _ in range(plan.batch)]
        return self.inputs[ids].tobytes(), self.labels[ids].tobytes()

    def check(self, plan):
        """VerifyFeederContract (runtime/loader/contract.cc), mirrored
        rule for rule (CR2 #143 F47): the geometry, the label kind and
        width, and every staged value's bound — class labels below the
        narrowest softmax width, token ids below token_bound (the narrowest
        table and, as next-token labels, the head). The C++ feeder refuses
        before a step; so does this side, before a diff that would blame a
        kernel for what the corpus did."""
        # The tokenizer identity and the loss mask (v22) come first, as in
        # CorpusGeometryViolation.
        if (plan.tokenizer_hash and self.tokenizer_hash and
                self.tokenizer_hash != plan.tokenizer_hash):
            raise PlanError("the dataset was tokenized by another tokenizer "
                            "than the plan's model (tokenizer hash mismatch)")
        # The corpus pin (v22): ContentHash64 of the file, computed only when
        # a plan asks (the pure-Python mirror is slow past a few MB).
        if plan.data_flags & formats.DATA_FLAG_CORPUS_PINNED:
            if self.content_hash is None:
                self.content_hash = content_hash.content_hash64(self._raw)
            if self.content_hash != plan.corpus_hash:
                raise PlanError("the plan is pinned to another corpus "
                                "(corpus hash mismatch)")
        # The compiled split (v22): the set fed must be the corpus less the
        # held-out records the compile named (split_held_out recorded it).
        if plan.data_flags & formats.DATA_FLAG_SPLIT:
            if self.split_hash != plan.val_split_hash:
                raise PlanError("the corpus was not split as the plan "
                                "compiled it (split hash mismatch)")
        plan_masked = bool(plan.data_flags & formats.DATA_FLAG_MASKED_LOSS)
        if self.masked and not plan_masked:
            raise PlanError("the dataset carries a loss mask, but the "
                            "compiled plan takes every position as a target")
        if plan_masked and not self.masked:
            raise PlanError("the compiled plan takes a loss mask the dataset "
                            "does not carry")
        # Context distillation (v28): a teacher's soft labels feed a plan
        # staging the block (label_kind 3), and only such a plan.
        plan_soft = plan.label_kind == LABEL_KIND_SOFT_TEACHER
        if self.soft_k and not plan_soft:
            raise PlanError("the dataset carries a teacher's soft labels, but "
                            "the compiled plan stages none")
        if plan_soft and not self.soft_k:
            raise PlanError("the compiled plan stages a teacher's soft labels "
                            "the dataset does not carry")
        if plan.input_kind == 1:
            if self.input_kind != 1:
                raise PlanError("the compiled plan takes token ids, but the "
                                "corpus carries feature rows")
            if self.input_dim != plan.seq_len:
                raise PlanError(f"the corpus holds {self.input_dim}-token "
                                f"records; the plan wants {plan.seq_len}")
            # (One id, and one class label, a batch row: the plan's own
            # contract, held when it was read.)
            if plan_soft:
                if plan.label_bytes != plan.batch * (8 + 8 * self.soft_k):
                    raise PlanError("token plan label slot does not hold the "
                                    f"dataset's teacher block (k = "
                                    f"{self.soft_k})")
            elif plan.label_kind not in (0, 1):
                raise PlanError("token plans take class labels or none, not "
                                "dense labels")
            if plan.batch % plan.seq_len:
                raise PlanError("the plan batch is not a whole number of "
                                "records")
            bound = token_bound(plan)
            self._bounded(self.tokens, bound, "token id")
            if self.soft_k:
                self._check_soft(plan, bound)
            return
        if self.input_kind != 0:
            raise PlanError("the compiled plan takes feature rows, but the "
                            "corpus carries token ids")
        if self.input_dim * plan.batch != plan.input_floats:
            raise PlanError("the corpus input width does not match the plan")
        if plan.label_kind != 0:
            if self.label_kind != plan.label_kind:
                raise PlanError("the corpus label kind does not match the "
                                "plan")
            if self.label_nbytes * plan.batch != plan.label_bytes:
                raise PlanError("the corpus label width does not match the "
                                "plan")
        if plan.label_kind == 1:
            self._bounded(self.labels.view("<i4"), plan.label_classes(),
                          "class label")

    def _check_soft(self, plan, bound):
        """The soft labels' value rules (contract.cc, VerifySoftLabels): the
        plan carries the pair that reads them; the teacher's temperature is
        the plan's; every soft id lies below the tokens' bound and the
        ctx-kl opcode's C; and with k = C there is no rest bucket, so every
        rest is exactly 0."""
        if not plan.soft_classes or not plan.soft_temperature_bits:
            raise PlanError(
                "the dataset carries a teacher's soft labels, but the plan "
                "has no context-distillation loss (ctx-kl) to bound them")
        if plan.soft_temperature_bits != self.soft_temperature_bits:
            raise PlanError(
                "the corpus was distilled at temperature "
                f"{bits_f32(self.soft_temperature_bits):g} and the plan "
                f"trains at {bits_f32(plan.soft_temperature_bits):g}")
        classes = plan.soft_classes
        if classes and (bound == 0 or classes < bound):
            bound = classes
        self._bounded(self.soft_ids, bound, "soft teacher id")
        if self.soft_k == classes and self.soft_rest.any():
            raise PlanError("the teacher keeps every class (k = C) but "
                            "carries a nonzero rest mass")

    def _bounded(self, values, bound, what):
        """Dataset::ValidateClassLabels: every value lies in [0, bound)."""
        if values.size == 0:
            return
        lo, hi = int(values.min()), int(values.max())
        if lo < 0 or hi >= bound:
            raise PlanError(f"a {what} of {lo if lo < 0 else hi} lies outside "
                            f"[0, {bound}) — the C++ feeder refuses this "
                            "corpus")


class SyntheticCorpus:
    """Seeded batches shaped by the plan alone, for pricing a plan whose
    corpus is not at hand: per-step cost does not depend on the values."""

    def __init__(self, np, plan, seed=0):
        self.np, self.rng = np, np.random.default_rng(seed)
        self.num_samples = 1 << 30

    def batch(self, plan):
        np, rng = self.np, self.rng
        if plan.input_kind == 1:
            # Below the bound the feeder holds a corpus to, so the stand-in
            # stages nothing the device would refuse.
            tokens = rng.integers(0, max(token_bound(plan), 1), plan.batch + 1,
                                  dtype=np.int32)
            if plan.label_kind == LABEL_KIND_SOFT_TEACHER:
                # A valid teacher block: the first k classes kept, the
                # mass shared evenly (none left over at k = C).
                k = (plan.label_bytes // plan.batch - 8) // 8
                spill = k < (plan.soft_classes or k + 1)
                share = 1.0 / (k + spill)
                return tokens[:-1].tobytes(), tokens[1:].tobytes(), (
                    np.tile(np.arange(k, dtype="<i4"), (plan.batch, 1)),
                    np.full((plan.batch, k), share, "<f4"),
                    np.full(plan.batch, share if spill else 0.0, "<f4"))
            return tokens[:-1].tobytes(), tokens[1:].tobytes()
        x = rng.standard_normal(plan.input_floats, dtype=np.float32)
        if plan.label_kind == 1:
            y = rng.integers(0, max(plan.label_classes(), 1),
                             plan.label_bytes // 4, dtype=np.int32)
        else:
            y = rng.standard_normal(plan.label_bytes // 4, dtype=np.float32)
        return x.tobytes(), y.tobytes()

    def check(self, plan):
        pass


# --- Array backends -----------------------------------------------------------
# One small adapter per framework. The opcode implementations below touch
# tensors only through these methods and through arithmetic operators,
# indexing and .reshape/.T, which NumPy, PyTorch and MLX all spell alike.


class NumpyBackend:
    arena_views = True  # tensors are zero-copy views of the arena bytes
    # Model the relaxed GEMM family (v18): round each kFlagRelaxed GEMM's
    # activation input to bf16 first. Off, every backend computes the
    # exact reference; `--relaxed` and the certifier's relaxed arm turn it on.
    relaxed_gemms = False

    def relax_input(self, a):
        return round_bf16(self.np, a)

    def __init__(self, compute="float64"):
        import numpy as np
        self.np, self.name = np, "numpy" if compute == "float64" else "numpy32"
        self.compute = np.dtype(compute)
        self.device = f"host CPU, NumPy {np.__version__} ({compute})"

    def view(self, buf, dtype, count, offset):
        return self.np.frombuffer(buf, dtype, count, offset)

    def up(self, t):
        return t.astype(self.compute, copy=False)

    def store(self, view, t):
        view[...] = t.reshape(view.shape)

    def from_numpy(self, a):
        return a

    def to_numpy(self, t):
        return self.np.asarray(t)

    def scalar(self, t):
        return float(self.np.asarray(t).reshape(-1)[0])

    def sync(self, tensors=()):
        pass

    def matmul(self, a, b):
        return a @ b

    def perm(self, t, axes):
        return self.np.transpose(t, axes)

    def sum(self, t, axis, keepdims=False):
        return t.sum(axis=axis, keepdims=keepdims)

    def mean(self, t, axis, keepdims=False):
        return t.mean(axis=axis, keepdims=keepdims)

    def max(self, t, axis):
        return t.max(axis=axis, keepdims=True)

    def stack_last(self, a, b):
        return self.np.stack([a, b], axis=-1)

    def take_rows(self, table, idx):
        return table[idx]

    def one_hot(self, idx, width):
        out = self.np.zeros((idx.shape[0], width), self.compute)
        out[self.np.arange(idx.shape[0]), idx] = 1.0
        return out

    def host(self, array):
        """A host NumPy array as this backend's tensor (v25 masks and the
        i32 bit patterns stored as f32)."""
        return self.np.asarray(array).astype(self.compute)

    def causal(self, s):
        return self.np.tril(self.np.ones((s, s), self.compute))

    def positions(self, s):
        return self.np.arange(s, dtype=self.compute)

    def full(self, n, value):
        return self.np.full(n, value, self.compute)

    def scalar_tensor(self, value):
        return self.np.full(1, value, self.compute)

    def __getattr__(self, name):  # tanh exp log sqrt cos sin maximum where
        return getattr(self.np, name)


class TorchBackend:
    def __init__(self, device="cpu"):
        import numpy as np
        import torch
        if not hasattr(torch, "frombuffer"):
            raise ImportError(f"PyTorch {torch.__version__} predates "
                              "torch.frombuffer (needs >= 1.10)")
        self.np, self.torch = np, torch
        self.name = "torch" if device == "cpu" else "torch-" + device
        if device == "mps" and not (hasattr(torch.backends, "mps") and
                                    torch.backends.mps.is_available()):
            raise ImportError("PyTorch reports no MPS device")
        self.dev = torch.device(device)
        self.arena_views = device == "cpu"
        self.compute = torch.float32
        self.device = (f"PyTorch {torch.__version__} on {device}"
                       + (f", {torch.get_num_threads()} threads"
                          if device == "cpu" else ""))

    _DTYPES = {"<f4": "float32", "<i4": "int32", "<i1": "int8",
               "<u2": "int16"}

    def view(self, buf, dtype, count, offset):
        return self.torch.frombuffer(
            buf, dtype=getattr(self.torch, self._DTYPES[dtype]), count=count,
            offset=offset)

    def up(self, t):
        return t if t.dtype == self.compute else t.to(self.compute)

    def store(self, view, t):
        view.copy_(t.reshape(view.shape))

    def from_numpy(self, a):
        return self.torch.from_numpy(self.np.array(a)).to(self.dev)

    def to_numpy(self, t):
        return t.detach().to("cpu").numpy()

    def scalar(self, t):
        return float(t.reshape(-1)[0].item())

    def sync(self, tensors=()):
        if self.dev.type == "mps":
            self.torch.mps.synchronize()

    relaxed_gemms = False

    def relax_input(self, a):
        return a.to(self.torch.bfloat16).to(a.dtype)

    def matmul(self, a, b):
        return self.torch.matmul(a, b)

    def perm(self, t, axes):
        return t.permute(*axes)

    def sum(self, t, axis, keepdims=False):
        return t.sum(dim=axis, keepdim=keepdims)

    def mean(self, t, axis, keepdims=False):
        return t.mean(dim=axis, keepdim=keepdims)

    def max(self, t, axis):
        return t.max(dim=axis, keepdim=True).values

    def stack_last(self, a, b):
        return self.torch.stack([a, b], dim=-1)

    def take_rows(self, table, idx):
        return table[idx.long()]

    def one_hot(self, idx, width):
        return self.torch.nn.functional.one_hot(idx.long(), width).to(
            self.compute)

    def host(self, array):
        return self.torch.from_numpy(array.copy()).to(dtype=self.compute,
                                                      device=self.dev)

    def causal(self, s):
        return self.torch.tril(self.torch.ones(s, s, dtype=self.compute,
                                               device=self.dev))

    def positions(self, s):
        return self.torch.arange(s, dtype=self.compute, device=self.dev)

    def full(self, n, value):
        return self.torch.full((n,), value, dtype=self.compute,
                               device=self.dev)

    def scalar_tensor(self, value):
        return self.full(1, value)

    def maximum(self, t, floor):
        return self.torch.clamp(t, min=floor)

    def __getattr__(self, name):  # tanh exp log sqrt cos sin where
        return getattr(self.torch, name)


class MlxBackend:
    arena_views = False
    _mode = None  # MLX latches MLX_ENABLE_TF32 on first use: one per process

    def __init__(self, tf32=False):
        import numpy as np
        if MlxBackend._mode not in (None, tf32):
            raise ImportError("MLX already runs with TF32 "
                              f"{'on' if MlxBackend._mode else 'off'} in this "
                              "process; price the other mode in its own run")
        if "mlx.core" not in sys.modules:
            os.environ["MLX_ENABLE_TF32"] = "1" if tf32 else "0"
        import mlx.core as mx
        MlxBackend._mode = tf32
        self.np, self.mx = np, mx
        self.name = "mlx-tf32" if tf32 else "mlx"
        self.compute = mx.float32
        # Say what the GEMMs really do rather than what was asked for.
        rng = np.random.default_rng(0)
        a, b = (rng.standard_normal((96, 96)).astype(np.float32)
                for _ in range(2))
        exact = a.astype(np.float64) @ b.astype(np.float64)
        self.matmul_rel_error = float(
            np.abs(np.array(mx.matmul(mx.array(a), mx.array(b))) -
                   exact).max() / np.abs(exact).max())
        if not tf32 and self.matmul_rel_error > 1e-5:
            raise ImportError("MLX's matmul is not f32-exact here (relative "
                              f"error {self.matmul_rel_error:.1e}) — was "
                              "mlx imported before this tool with TF32 on?")
        self.device = (f"MLX {getattr(mx, '__version__', '?')} on "
                       f"{mx.default_device()}, matmul relative error "
                       f"{self.matmul_rel_error:.1e}")

    def up(self, t):
        return t if t.dtype == self.compute else t.astype(self.compute)

    def from_numpy(self, a):
        return self.mx.array(a)

    def to_numpy(self, t):
        return self.np.array(t)

    def scalar(self, t):
        return float(t.reshape(-1)[0].item())

    def sync(self, tensors=()):
        self.mx.eval(*tensors) if tensors else self.mx.synchronize()

    relaxed_gemms = False

    def relax_input(self, a):
        return a.astype(self.mx.bfloat16).astype(a.dtype)

    def matmul(self, a, b):
        return self.mx.matmul(a, b)

    def perm(self, t, axes):
        return self.mx.transpose(t, axes)

    def sum(self, t, axis, keepdims=False):
        return self.mx.sum(t, axis=axis, keepdims=keepdims)

    def mean(self, t, axis, keepdims=False):
        return self.mx.mean(t, axis=axis, keepdims=keepdims)

    def max(self, t, axis):
        return self.mx.max(t, axis=axis, keepdims=True)

    def stack_last(self, a, b):
        return self.mx.stack([a, b], axis=-1)

    def take_rows(self, table, idx):
        return table[idx]

    def one_hot(self, idx, width):
        return (self.mx.arange(width)[None, :] == idx[:, None]).astype(
            self.compute)

    def host(self, array):
        return self.mx.array(array).astype(self.compute)

    def causal(self, s):
        return self.mx.tril(self.mx.ones((s, s), dtype=self.compute))

    def positions(self, s):
        return self.mx.arange(s, dtype=self.compute)

    def full(self, n, value):
        return self.mx.full((n,), value, dtype=self.compute)

    def scalar_tensor(self, value):
        return self.full(1, value)

    def __getattr__(self, name):  # tanh exp log sqrt cos sin maximum where
        return getattr(self.mx, name)


BACKENDS = {
    "numpy": lambda: NumpyBackend("float64"),
    "numpy32": lambda: NumpyBackend("float32"),
    "torch": lambda: TorchBackend("cpu"),
    "torch-mps": lambda: TorchBackend("mps"),
    "mlx": lambda: MlxBackend(tf32=False),
    "mlx-tf32": lambda: MlxBackend(tf32=True),
}


def make_backend(name):
    if name not in BACKENDS:
        raise PlanError(f"unknown backend '{name}' (one of "
                        f"{', '.join(BACKENDS)})")
    return BACKENDS[name]()  # ImportError = unavailable; the caller decides


def require_numpy():
    try:
        import numpy
        return numpy
    except ImportError:
        raise PlanError("this command needs NumPy (tool/requirements.txt)")


# --- Memory: where a tensor reference lives -----------------------------------

_DTYPE_BYTES = {"<f4": 4, "<i4": 4, "<i1": 1, "<u1": 1, "<u2": 2}


def _count(shape):
    n = 1
    for d in shape:
        n *= d
    return n


class Memory:
    """The two address spaces of a plan. `recorder`, when set, receives
    (arena_offset, ndarray) for every arena write — the diff trace: f32, or
    the stored type of a host write (the 8-bit codes, an integer table)."""

    def __init__(self, plan, backend):
        self.plan, self.x, self.np = plan, backend, backend.np
        self.arena = plan.initial_arena()
        self.recorder = None
        self._frozen = {}
        self.source = None  # v17: the source model file's bytes (E12)
        # (program, opcode) of the instruction running, set by the executor
        # for the staged-slot refusal's words.
        self.where = None
        # The feeder's staged slots (CR2 #143 N03), fixed for the plan's
        # life: (offset, bytes, name); a plan that stages no labels has a
        # label slot of no bytes.
        self._staged = ((plan.input_ref, 4 * plan.input_floats, "input"),
                        (plan.label_ref,
                         plan.label_bytes if plan.label_kind else 0, "label"))

    # Frozen weights: f32 as stored, int8 and bf16 widened once. A frontier
    # framework holds its weights in a dtype it can multiply; the on-the-fly
    # dequantization is the C++ runtime's memory trade, not part of the
    # arithmetic being checked or priced.
    def frozen(self, ref, shape, kind="<f4", scale=1.0, colscale=None):
        key = (ref, shape, kind, scale, colscale)
        if key not in self._frozen:
            np, n = self.np, _count(shape)
            if is_source_ref(ref):
                # v17: the eval program reads the shipped f32 weights from
                # the source model file, at their absolute SMF offsets; v21:
                # every program of an adapter-only plan does.
                if self.source is None:
                    raise PlanError("the plan reads the source model: pass "
                                    "--source model.smf")
                blob, off = self.source, ref & ~SOURCE_BIT
                if off + n * _DTYPE_BYTES[kind] > len(blob):
                    raise PlanError("a source operand lies outside the "
                                    "model file")
            else:
                blob = self.plan.blob
                off = self.plan.rodata_offset + (ref & ~RODATA_BIT)
                if off + n * _DTYPE_BYTES[kind] > len(blob):
                    raise PlanError("a rodata operand lies outside the plan")
            raw = np.frombuffer(blob, kind, n, off)
            if kind == "<i1" and colscale is not None:
                cols = shape[-1]
                off_s = self.plan.rodata_offset + (colscale & ~RODATA_BIT)
                cs = np.frombuffer(self.plan.blob, "<f4", cols, off_s)
                host = (raw.astype(np.float32).reshape(shape) *
                        cs.reshape((1, cols))).reshape(-1)
            elif kind == "<i1":
                host = raw.astype(np.float32) * np.float32(scale)
            elif kind == "<u2":  # bfloat16: f32's top 16 bits, exactly
                host = (raw.astype(np.uint32) << 16).view(np.float32)
            else:
                host = raw
            self._frozen[key] = self.x.up(
                self.x.from_numpy(host.reshape(shape)))
        return self._frozen[key]

    def _check(self, ref, nbytes):
        if ref == NULL_REF or ref & RODATA_BIT:
            raise PlanError(f"operand {ref:#x} is not an arena reference")
        if ref + nbytes > len(self.arena):
            raise PlanError("an arena operand lies outside the arena")

    def _check_write(self, ref, nbytes):
        """A write's operand, checked as `_check` checks every access, and
        the executor contract's staged-slot rule (CR2 #143 N03): the staged
        input and label slots are the feeder's, so no instruction of any
        program may write them — the corpus check proved the values staged
        there, and every later read of the slot relies on that proof. Held
        on the bytes an instruction really writes, as this tool holds every
        memory rule, rather than from a second copy of the validator's
        per-opcode extents (seeai.md §7: never a second copy of a contract).
        The executor runs the train, step and eval programs, and a diff the
        merge program too, where the probe's executor contract refuses the
        plan first; a Plan only priced or histogrammed runs nothing."""
        self._check(ref, nbytes)
        for slot, size, what in self._staged:
            if size and nbytes and ref < slot + size and slot < ref + nbytes:
                program, opcode = self.where or (None, None)
                who = (f"an instruction of the {program} program"
                       if program else "an instruction")
                op = f" (opcode {opcode})" if opcode is not None else ""
                raise PlanError(f"{who} writes the staged {what} slot{op}")

    def read(self, ref, shape, kind="<f4"):
        if ref != NULL_REF and (ref & RODATA_BIT or is_source_ref(ref)):
            return self.frozen(ref, tuple(shape), kind)
        return self._read(ref, tuple(shape), kind)

    def write(self, ref, tensor):
        raise NotImplementedError

    # Host access to an arena range as NumPy, for state whose arithmetic is
    # defined bit for bit (the 8-bit moments, v27): a copy of the bytes and
    # a store of an array's bytes, checked and recorded as every write is.
    def read_host(self, ref, count, kind):
        nbytes = count * _DTYPE_BYTES[kind]
        self._check(ref, nbytes)
        self._host_sync(ref, nbytes)
        return self.np.frombuffer(self.arena, kind, count, ref).copy()

    def write_host(self, ref, array):
        raw = array.tobytes()
        self._check_write(ref, len(raw))
        self._host_drop(ref, len(raw))
        self.arena[ref:ref + len(raw)] = raw
        if self.recorder:
            self.recorder(ref, array.copy())

    def _host_sync(self, ref, nbytes):
        pass

    def _host_drop(self, ref, nbytes):
        pass

    def stage(self, ref, payload):
        raise NotImplementedError

    def loss(self):
        return self.x.scalar(self.read(self.plan.loss_ref, (1,)))


class ArenaMemory(Memory):
    """Tensors are zero-copy views of the arena bytes — the C++ runtime's
    own memory model (NumPy, PyTorch CPU)."""

    def _read(self, ref, shape, kind):
        self._check(ref, _count(shape) * _DTYPE_BYTES[kind])
        t = self.x.view(self.arena, kind, _count(shape), ref).reshape(shape)
        return self.x.up(t) if kind == "<f4" else t

    def write(self, ref, tensor):
        n = _count(tensor.shape)
        self._check_write(ref, 4 * n)
        self.x.store(self.x.view(self.arena, "<f4", n, ref), tensor)
        if self.recorder:
            self.recorder(ref, self.np.frombuffer(self.arena, "<f4", n,
                                                  ref).copy())

    def stage(self, ref, payload):
        self.arena[ref:ref + len(payload)] = payload

    def sync(self):
        pass

    def export(self):
        return bytes(self.arena)

    def adopt(self, image):
        self.arena[:] = image


class SlotMemory(Memory):
    """Tensors live on the device, keyed by arena offset (MLX, PyTorch MPS).
    The compiler reuses arena bytes across a step, so a write evicts every
    live tensor it overlaps; a read that is not an exact hit (the staged
    batch, the persistent image, a sub-range) is served from the host bytes
    after the live tensors overlapping it have been flushed there."""

    def __init__(self, plan, backend):
        super().__init__(plan, backend)
        self.live, self.starts = {}, []  # off -> (nbytes, kind, tensor)

    def _overlapping(self, off, nbytes):
        hits, i = [], bisect.bisect_left(self.starts, off)
        if i and self.starts[i - 1] + self.live[self.starts[i - 1]][0] > off:
            hits.append(self.starts[i - 1])
        while i < len(self.starts) and self.starts[i] < off + nbytes:
            hits.append(self.starts[i])
            i += 1
        return hits

    def _flush(self, off):
        nbytes, kind, t = self.live[off]
        host = self.x.to_numpy(t).astype(kind, copy=False)
        self.arena[off:off + nbytes] = host.tobytes()

    def _evict(self, off, nbytes, flush):
        for start in self._overlapping(off, nbytes):
            size = self.live[start][0]
            if flush or start < off or start + size > off + nbytes:
                self._flush(start)  # bytes survive outside the new range
            del self.live[start]
            self.starts.pop(bisect.bisect_left(self.starts, start))

    def _insert(self, off, nbytes, kind, t):
        self.live[off] = (nbytes, kind, t)
        bisect.insort(self.starts, off)

    def _read(self, ref, shape, kind):
        nbytes = _count(shape) * _DTYPE_BYTES[kind]
        hit = self.live.get(ref)
        if hit and hit[0] == nbytes and hit[1] == kind:
            return hit[2].reshape(shape)
        self._check(ref, nbytes)
        self._evict(ref, nbytes, flush=True)
        host = self.np.frombuffer(self.arena, kind, _count(shape), ref)
        t = self.x.from_numpy(host)
        t = self.x.up(t) if kind == "<f4" else t
        self._insert(ref, nbytes, kind, t)
        return t.reshape(shape)

    def write(self, ref, tensor):
        nbytes = 4 * _count(tensor.shape)
        self._check_write(ref, nbytes)
        self._evict(ref, nbytes, flush=False)
        self._insert(ref, nbytes, "<f4", tensor.reshape(-1))
        if self.recorder:
            self.recorder(ref, self.x.to_numpy(tensor).astype(
                "<f4").reshape(-1).copy())

    def stage(self, ref, payload):
        self._evict(ref, len(payload), flush=False)
        self.arena[ref:ref + len(payload)] = payload

    def _host_sync(self, ref, nbytes):
        self._evict(ref, nbytes, flush=True)

    def _host_drop(self, ref, nbytes):
        self._evict(ref, nbytes, flush=False)

    def sync(self):
        self.x.sync([entry[2] for entry in self.live.values()])

    def export(self):
        for off in list(self.live):
            self._flush(off)
        return bytes(self.arena)

    def adopt(self, image):
        self.live, self.starts = {}, []
        self.arena[:] = image


# --- The instruction set --------------------------------------------------------
# Written from the definitions in source/plan/instruction.h and the kernel
# contracts in runtime/executor/update_kernels.h — the mathematics, not the
# loops: whole-tensor expressions, no tiling, no chunked f64 partial sums.
# Where a constant is the runtime's choice rather than mathematics (the norm
# epsilon, the GELU approximation, the KL clamp) it is named above.


def _act(x, kind, t):
    if kind == 1:
        return x.maximum(t, 0.0)
    if kind == 2:
        return 0.5 * t * (1.0 + x.tanh(GELU_C * (t + GELU_A * t * t * t)))
    if kind == 3:
        return t / (1.0 + x.exp(-t))
    return t


def _sigmoid(x, t):
    return 1.0 / (1.0 + x.exp(-t))


def _softmax(x, t):
    e = x.exp(t - x.max(t, -1))
    return e / x.sum(e, -1, keepdims=True)


PROB_FLOOR = 1e-12  # kernels::kPickedProbFloor
# The ctx-kl rest bucket's floor: a rest mass below the first is taken in the
# log domain, and the row's rest classes stored in shape at the second.
CTX_KL_REST_FLOOR = 2.0 ** -80  # kernels::kCtxKlRestFloor
CTX_KL_REST_HELD = 2.0 ** -81   # kernels::kCtxKlRestHeld


def _log_probs(x, logits, probs):
    """log of every probability of softmax rows, as the loss family reads
    it: the probability's own log at or above the floor (the bits the
    kernels always computed), and below it — where an f32 probability has
    underflowed and its log would say 27.63 for any row — the log-softmax
    of the row's logits."""
    shifted = logits - x.max(logits, -1)
    exact = shifted - x.log(x.sum(x.exp(shifted), -1, keepdims=True))
    return x.where(probs >= PROB_FLOOR, x.log(x.maximum(probs, PROB_FLOOR)),
                   exact)


def _heads(x, t, b, s, h, d):
    """[B*S, H*d] rows with heads interleaved -> [B, H, S, d]."""
    return x.perm(t.reshape((b, s, h, d)), (0, 2, 1, 3))


def _rows(x, t, b, s, h, d):
    """[B, H, S, d] -> [B*S, H*d]."""
    return x.perm(t, (0, 2, 1, 3)).reshape((b * s, h * d))


def _rope(x, t, b, s, h, d, base, sign):
    # angle(s, c) = s * base^(-2c/d) over the interleaved pair (2c, 2c+1).
    freq = x.exp(x.positions(d // 2) * (-2.0 / d * math.log(base)))
    theta = x.positions(s).reshape((s, 1, 1)) * freq.reshape((1, 1, d // 2))
    cos, sin = x.cos(theta), sign * x.sin(theta)
    pairs = t.reshape((b, s, h, d // 2, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    return x.stack_last(even * cos - odd * sin,
                        even * sin + odd * cos).reshape((b * s, h * d))


def _gemm_alpha(ins):
    """The f32 GEMMs' alpha (v19): the imm word's f32 bits, 1.0 when zero.
    Applied where the CPU applies it: to A's elements on the NN and TN
    forms, to the finished product on the NT form (each the multiply the
    kScale it replaced performed)."""
    return bits_f32(ins.imm) if ins.imm else 1.0


def _gemm_operands(m, x, ins, kind, transposed_b):
    rows, cols, inner = ins.out
    a = m.read(ins.src[0], (rows, inner))
    if ins.imm and not transposed_b:
        a = _gemm_alpha(ins) * a
    shape = (cols, inner) if transposed_b else (inner, cols)
    # v18: under the relaxed model the activation is rounded to bf16 once,
    # exactly where the Metal tensor-op kernel rounds it; the stored weight
    # (f32, int8 levels, bf16) enters exact.
    relaxed = bool(ins.flags & FLAG_RELAXED) and getattr(x, "relaxed_gemms",
                                                          False)
    if kind == "<f4":
        b = m.read(ins.src[1], shape)
    elif kind == "<i1" and ins.flags & formats.FLAG_Q8_COL_SCALE:
        if relaxed and transposed_b:
            # The relaxed dX kernel folds the reduction index's scale into
            # the activation before rounding: bf16(A[m, k] * s[k]) . q[n, k].
            s = m.frozen(ins.src[3], (inner,), "<f4")
            q = m.frozen(ins.src[1], shape, kind, 1.0)
            return x.relax_input(a * s), q.T
        # v17: one scale per output column of W — the last axis of B in
        # both the NN ([K, M]) and the NT ([N = K, M]) reading.
        b = m.frozen(ins.src[1], shape, kind, 1.0, colscale=ins.src[3])
    else:
        scale = bits_f32(ins.src[3]) if kind == "<i1" else 1.0
        b = m.frozen(ins.src[1], shape, kind, scale)
    if relaxed:
        a = x.relax_input(a)
    return a, (b.T if transposed_b else b)


def _addend(m, ins, c):
    """The GEMM addend (v14): C = D + A@B over the complete product — the
    expression of the GEMM + add pair the compiler folded."""
    if ins.flags & formats.FLAG_GEMM_ADDEND:
        return m.read(ins.src[3], (ins.out[0], ins.out[1])) + c
    return c


def _gemm_nn(kind):
    def op(m, x, ins, step):
        a, b = _gemm_operands(m, x, ins, kind, False)
        c = _addend(m, ins, x.matmul(a, b))
        if ins.flags & 1:  # the fused epilogue: C = act(A@B + bias)
            c = c + m.read(ins.src[3], (ins.out[1],))
        m.write(ins.src[2], _act(x, (ins.flags >> 1) & 3, c))
    return op


def _gemm_nt(kind):
    def op(m, x, ins, step):
        a, b = _gemm_operands(m, x, ins, kind, True)
        c = x.matmul(a, b)
        if ins.imm:
            c = _gemm_alpha(ins) * c
        m.write(ins.src[2], _addend(m, ins, c))
    return op


def _gemm_tn(m, x, ins, step):
    rows, cols, inner = ins.out
    a, b = m.read(ins.src[0], (inner, rows)), m.read(ins.src[1], (inner, cols))
    if ins.imm:
        a = _gemm_alpha(ins) * a
    m.write(ins.src[2], _addend(m, ins, x.matmul(a.T, b)))


def _gemm_acc(m, x, ins, step):
    rows, cols, inner = ins.out
    a, b = m.read(ins.src[0], (rows, inner)), m.read(ins.src[1], (inner, cols))
    c = m.read(ins.src[2], (rows, cols))
    m.write(ins.src[2], c + bits_f32(ins.src[3]) * x.matmul(a, b))


def _binary(fn):
    def op(m, x, ins, step):
        n = (ins.out[0],)
        m.write(ins.src[2], fn(x, m.read(ins.src[0], n), m.read(ins.src[1], n)))
    return op


def _unary(fn):
    def op(m, x, ins, step):
        m.write(ins.src[1], fn(x, m.read(ins.src[0], (ins.out[0],))))
    return op


def _gelu_bwd(x, dy, v):
    u = GELU_C * (v + GELU_A * v * v * v)
    t = x.tanh(u)
    sech2 = 1.0 - t * t
    # Where tanh has saturated the sech^2 term is a true zero; the polynomial
    # beside it may have overflowed, and 0 * inf must not become NaN.
    tail = x.where(sech2 == 0.0, 0.0 * v, 0.5 * v * sech2 * GELU_C *
                   (1.0 + 3.0 * GELU_A * v * v))
    return dy * (0.5 * (1.0 + t) + tail)


def _silu_bwd(x, dy, v):
    s = _sigmoid(x, v)
    return dy * (s * (1.0 + v * (1.0 - s)))


def _add_bias(m, x, ins, step):
    rows, cols = ins.out[0], ins.out[1]
    m.write(ins.src[2], m.read(ins.src[0], (rows, cols)) +
            m.read(ins.src[1], (cols,)))


def _scale(m, x, ins, step):
    m.write(ins.src[1], bits_f32(ins.src[2]) * m.read(ins.src[0],
                                                      (ins.out[0],)))


def _reduce_rows(m, x, ins, step):
    m.write(ins.src[1], x.sum(m.read(ins.src[0], (ins.out[0], ins.out[1])), 0))


def _xent_fwd(m, x, ins, step):
    n, c = ins.out[0], ins.out[1]
    logits = m.read(ins.src[0], (n, c))
    probs = _softmax(x, logits)
    hot = x.one_hot(m.read(ins.src[1], (n,), "<i4"), c)
    picked = x.sum(_log_probs(x, logits, probs) * hot, -1)
    m.write(ins.src[3], probs)
    m.write(ins.src[2], (-x.sum(picked, 0) / n).reshape((1,)))


def _xent_bwd(m, x, ins, step):
    n, c = ins.out[0], ins.out[1]
    hot = x.one_hot(m.read(ins.src[1], (n,), "<i4"), c)
    seed = m.read(ins.src[2], (1,))
    m.write(ins.src[3], seed * (m.read(ins.src[0], (n, c)) - hot) / n)


def _xent_masked_fwd(m, x, ins, step):
    # The masked cross-entropy (S3 #149, opcode 51): a label of -1 marks a
    # position the loss ignores; the mean runs over the target rows alone
    # (0 when a batch has none), the probabilities are written for every
    # row (the accuracy tail reads them).
    n, c = ins.out[0], ins.out[1]
    logits = m.read(ins.src[0], (n, c))
    probs = _softmax(x, logits)
    labels = m.read(ins.src[1], (n,), "<i4")
    target, weight, hot, count = _masked_targets(x, labels, c, probs.dtype)
    logs = x.sum(_log_probs(x, logits, probs) * hot, -1)
    # The ignored slot's zero comes from the finite weight, never from the
    # row's own log (0 * NaN is NaN, and the device never reads the row).
    kept = x.where(target, logs, 0.0 * weight)
    m.write(ins.src[3], probs)
    # 0.0 - sum: +0.0 for a batch with no target, as the device writes it.
    m.write(ins.src[2], ((0.0 - x.sum(kept, 0)) / count).reshape((1,)))


def _masked_targets(x, labels, c, dtype):
    """The masked pair's shared operands: the target rows (label >= 0), the
    1.0 / 0.0 weight per row, the one-hot over the target rows' labels (an
    ignored row hits column 0, which the mask then zeroes), and the target
    count clamped to 1 (a batch with no target divides nothing)."""
    target = labels >= 0
    # .astype is numpy's and mlx's; torch spells the same thing * 1.0.
    weight = (target.astype(dtype) if hasattr(target, "astype")
              else target * 1.0)
    hot = x.one_hot(x.where(target, labels, 0 * labels), c)
    count = x.maximum(x.sum(weight, 0), 1.0)
    return target, weight, hot, count


def _xent_masked_bwd(m, x, ins, step):
    n, c = ins.out[0], ins.out[1]
    labels = m.read(ins.src[1], (n,), "<i4")
    seed = m.read(ins.src[2], (1,))
    probs = m.read(ins.src[0], (n, c))
    target, _, hot, count = _masked_targets(x, labels, c, probs.dtype)
    d = seed * (probs - hot) / count
    # An ignored row's zero comes from the finite one-hot, not from d
    # (NaN probabilities on an ignored row must not reach the gradient).
    m.write(ins.src[3], x.where(target.reshape((n, 1)), d, 0.0 * hot))


def _mse_fwd(m, x, ins, step):
    n = (ins.out[0],)
    d = m.read(ins.src[0], n) - m.read(ins.src[1], n)
    m.write(ins.src[2], (x.sum(d * d, 0) / ins.out[0]).reshape((1,)))


def _mse_bwd(m, x, ins, step):
    n = (ins.out[0],)
    d = m.read(ins.src[0], n) - m.read(ins.src[1], n)
    m.write(ins.src[3], m.read(ins.src[2], (1,)) * (2.0 / ins.out[0]) * d)


def _kl_words(word):
    hi, lo = hi_lo(word)
    return bits_f32(lo), (bits_f32(hi) if hi else 1.0)  # pre-v8: no scale


def _kl_fwd(m, x, ins, step):
    n, c = hi_lo(ins.out[1])
    temperature, scale = _kl_words(ins.out[2])
    s_logits = m.read(ins.src[0], (n, c)) / temperature
    p_s = _softmax(x, s_logits)
    p_t = _softmax(x, m.read(ins.src[1], (n, c)) / temperature)
    terms = x.where(p_t > 0.0, p_t * (x.log(x.maximum(p_t, 1e-30)) -
                                      _log_probs(x, s_logits, p_s)), 0.0 * p_t)
    m.write(ins.src[3], p_s)
    m.write(ins.out[0], p_t)
    m.write(ins.src[2], (scale * x.sum(x.sum(terms, -1), 0) / n).reshape((1,)))


def _kl_bwd(m, x, ins, step):
    n, c = hi_lo(ins.out[0])
    temperature, scale = _kl_words(ins.out[1])
    seed = m.read(ins.src[2], (1,))
    m.write(ins.src[3], seed * (scale / (n * temperature)) *
            (m.read(ins.src[0], (n, c)) - m.read(ins.src[1], (n, c))))


# --- Context distillation (plan v28): the KL against a sparse teacher ------
# The teacher saw a context the student does not; its next-token
# distribution is stored per position as the top-k ids, their probabilities
# p and the rest mass r. Student q = softmax(z / T) is compared on k + 1
# buckets — each kept id, and R, every other class together:
#
#     L_n = T^2 [ sum_j p_j (log p_j - log q_j) + r (log r - log q_R) ]
#
# and dL/dz = (T^2 / (N T)) (q - p*), p* the teacher completed by the
# student: p_j on a kept id, r q_c / q_R on the rest. q_R is summed over the
# rest's classes, never taken as 1 - sum q_j (which cancels to nothing when
# the kept ids hold nearly all the mass), and with r = 0 the rest term is
# skipped, so log q_R is never taken of an empty bucket (k = C). Written
# from the mathematics as whole-tensor expressions over two dense [N, C]
# host arrays (the membership and the scattered p), so a reduction runs
# through the backend's own `sum` — the certifier's relaxed lanes included —
# with one exception: the forward's q_R as opcode 59 takes it
# (`stored_rest`) is the sum of the f32 q it stores, in float64 in every
# arm, because the kernel's is and the rows below the floor are found by it.

def _soft_dense(np, ids, probs, classes):
    """(membership, teacher): [N, C] float64 host arrays — 1.0 on each
    row's kept ids, and their probabilities scattered to their classes,
    0.0 elsewhere. Refuses what the kernels assume proven at load: an id
    outside [0, C) or repeated within a row."""
    n, k = ids.shape
    if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= classes):
        raise PlanError(f"a soft teacher id lies outside [0, {classes})")
    rows = np.arange(n)[:, None]
    member = np.zeros((n, classes))
    member[rows, ids] = 1.0
    if (member.sum(axis=1) != k).any():
        raise PlanError("a soft teacher row repeats an id")
    teacher = np.zeros((n, classes))
    teacher[rows, ids] = np.asarray(probs, np.float64)
    return member, teacher


def ctx_kl_forward(x, logits, ids, probs, rest, temperature, scale,
                   stored_rest=False):
    """The ctx-kl forward over N rows of C logits (backend tensors); `ids`
    [N, k], `probs` [N, k] and `rest` [N] are host arrays. Returns (loss
    [1] = scale * mean of the brackets, q [N, C], brackets [N]).

    `stored_rest` is the instruction's rule for the rest mass q_R (opcode
    59 passes it): the sum over the rest's classes of the q the instruction
    STORES — f32 — as the kernel and the backward take it. Without it q_R
    is summed at the backend's precision: the mathematics, for the
    reference tests. Either way a q_R below CTX_KL_REST_FLOOR is taken in
    the log domain, as the kernels take it — the rest's own log-sum-exp less
    the row's — and q returned with that row's rest classes in shape at mass
    CTX_KL_REST_HELD, so the backward divides by what it can hold. (log q_j
    of a kept id is from the logits either way and has no such floor.)"""
    n, c = logits.shape
    member_h, teacher_h = _soft_dense(x.np, ids, probs, c)
    member, teacher = x.host(member_h), x.host(teacher_h)
    r = x.host(x.np.asarray(rest, x.np.float64))
    z = logits / temperature
    row_max = x.max(z, -1)
    shifted = z - row_max
    log_sum = x.log(x.sum(x.exp(shifted), -1, keepdims=True))
    logq = shifted - log_sum
    q = x.exp(logq)
    if stored_rest:
        stored = x.np.asarray(x.to_numpy(q), x.np.float32).astype(
            x.np.float64)
        q_rest = x.host((stored * (1.0 - member_h)).sum(axis=-1))
    else:
        q_rest = x.sum(q * (1.0 - member), -1)
    # 0 log 0 = 0: a slot that is <= 0 adds nothing. The masks are the
    # kernels' own tests — a slot is skipped when `p <= 0`, the rest term
    # when `r <= 0` — taken on the host values, so a NaN, which fails the
    # comparison, is NOT skipped and reaches the loss, as on the device (no
    # corpus can stage one; a hand-staged block can). The constants are
    # built apart from the data: 0 * NaN is not a zero.
    hnp = x.np
    held = x.host((~(teacher_h <= 0.0)).astype(hnp.float64)) > 0.5
    spill = x.host((~(hnp.asarray(rest, hnp.float64) <= 0.0)).astype(
        hnp.float64)) > 0.5
    ones_nc, zeros_nc = x.host(hnp.ones((n, c))), x.host(hnp.zeros((n, c)))
    ones, zeros = x.host(hnp.ones(n)), x.host(hnp.zeros(n))
    top = x.sum(x.where(held, teacher * (
        x.log(x.where(held, teacher, ones_nc)) - logq), zeros_nc), -1)
    # The rest bucket: logged from q_R above the floor, in the log domain
    # below it (a NaN q_R is not below it, as in the kernels). The second
    # softmax that takes is run only for a batch with such a row: at a
    # language model's width it is hundreds of MB that few batches need.
    low = spill & (q_rest < CTX_KL_REST_FLOOR)
    log_q_rest = x.log(x.where(spill & ~low, q_rest, ones))
    if hnp.asarray(x.to_numpy(low)).any():
        log_low, q_low = _rest_in_log_domain(x, z, member, row_max, log_sum)
        log_q_rest = x.where(low, log_low, log_q_rest)
        q = x.where(low.reshape((n, 1)) & (member <= 0.0), q_low, q)
    tail = x.where(spill, r * (x.log(x.where(spill, r, ones)) - log_q_rest),
                   zeros)
    brackets = top + tail
    return (scale * x.sum(brackets, 0) / n).reshape((1,)), q, brackets


def _rest_in_log_domain(x, z, member, row_max, log_sum):
    """(log q_R [N], the rest classes' q at mass CTX_KL_REST_HELD [N, C]) of
    rows of z = logits / T, over the classes `member` does not mark — the
    kernels' RestSoftmax / ctx_hold_rest. A rest of -inf logits holds no
    mass to share out: log q_R is -inf and its q stays 0."""
    hnp, (n, c) = x.np, z.shape
    outside = member <= 0.0
    zeros, far = x.host(hnp.zeros((n, c))), x.host(hnp.full((n, c), -hnp.inf))
    rest_max = x.max(x.where(outside, z, far), -1)
    some = rest_max > -hnp.inf
    e = x.where(outside & some, x.exp(z - x.where(some, rest_max,
                                                  x.host(hnp.zeros((n, 1))))),
                zeros)
    rest_sum = x.where(some, x.sum(e, -1, keepdims=True),
                       x.host(hnp.ones((n, 1))))
    log_q_rest = (rest_max - row_max) + (x.log(rest_sum) - log_sum)
    return log_q_rest.reshape((n,)), CTX_KL_REST_HELD * (e / rest_sum)


def ctx_kl_backward(x, q, ids, probs, rest, temperature, scale, seed):
    """dL/dz for the forward's q [N, C] (a backend tensor): seed * scale /
    (N T) * (q - p*), with q_R summed over the rest's classes of the q
    given (the stored f32 q, as the kernel reads it)."""
    n, c = q.shape
    member_h, teacher_h = _soft_dense(x.np, ids, probs, c)
    member, teacher = x.host(member_h), x.host(teacher_h)
    r = x.host(x.np.asarray(rest, x.np.float64)).reshape((n, 1))
    q_rest = x.sum(q * (1.0 - member), -1, keepdims=True)
    # `r <= 0` skips the completion, so a NaN r does not (the kernel's
    # test, on the host values; the constants built apart from the data).
    hnp = x.np
    spill = x.host((~(hnp.asarray(rest, hnp.float64).reshape((n, 1)) <= 0.0))
                   .astype(hnp.float64)) > 0.5
    completed = x.where(spill, r * q / x.where(spill, q_rest,
                                               x.host(hnp.ones((n, 1)))),
                        x.host(hnp.zeros((n, c))))
    target = x.where(member > 0.0, teacher, completed)
    return seed * (scale / (n * temperature)) * (q - target)


def ctx_kl_words(ins):
    """(N, C, T, scale, k) of opcode 59 or 60: out[0] = N<<32 | C, out[1] =
    the loss scale's f32 bits<<32 | T's, out[2] = k."""
    n, c = hi_lo(ins.out[0])
    hi, lo = hi_lo(ins.out[1])
    return n, c, bits_f32(lo), bits_f32(hi), int(ins.out[2])


def soft_block(m, ref, n, k):
    """The staged teacher block (label_kind 3) at `ref` as host arrays:
    after the N labels, i32 ids [N, k], f32 probs [N, k], f32 rest [N] —
    structure of arrays over the batch rows."""
    ids = m.read_host(ref + 4 * n, n * k, "<i4").reshape(n, k)
    probs = m.read_host(ref + 4 * n * (1 + k), n * k, "<f4").reshape(n, k)
    rest = m.read_host(ref + 4 * n * (1 + 2 * k), n, "<f4")
    return ids, probs, rest


def _ctx_kl_fwd(m, x, ins, step):
    n, c, t, scale, k = ctx_kl_words(ins)
    loss, q, _ = ctx_kl_forward(x, m.read(ins.src[0], (n, c)),
                                *soft_block(m, ins.src[1], n, k), t, scale,
                                stored_rest=True)
    m.write(ins.src[3], q)
    m.write(ins.src[2], loss)


def _ctx_kl_bwd(m, x, ins, step):
    n, c, t, scale, k = ctx_kl_words(ins)
    m.write(ins.src[3], ctx_kl_backward(
        x, m.read(ins.src[0], (n, c)), *soft_block(m, ins.src[1], n, k), t,
        scale, m.read(ins.src[2], (1,))))


def _sgd(m, x, ins, step):
    n = (ins.out[0],)
    p, g = m.read(ins.src[0], n), _step_gradient(m, x, ins)
    m.write(ins.src[0], p - step["lr"] * (g + step["weight_decay"] * p))


def _adamw(m, x, ins, step):
    n = (ins.out[0],)
    p, g = m.read(ins.src[0], n), _step_gradient(m, x, ins)
    b1, b2, t = step["beta1"], step["beta2"], step["step"]
    mom = b1 * m.read(ins.src[2], n) + (1.0 - b1) * g
    var = b2 * m.read(ins.src[3], n) + (1.0 - b2) * g * g
    m_hat, v_hat = mom / (1.0 - b1 ** t), var / (1.0 - b2 ** t)
    m.write(ins.src[2], mom)
    m.write(ins.src[3], var)
    m.write(ins.src[0], p - step["lr"] * (
        m_hat / (x.sqrt(v_hat) + step["eps"]) + step["weight_decay"] * p))


# 8-bit moments (plan v27, S5 #192): source/plan/instruction.h's codes,
# written a second time in NumPy from the documented arithmetic — the level
# tables as their f32 bits, exponent-field bit operations, compares, IEEE
# f32 multiplies, subtractions and one division, and the dither's 32-bit
# integer hash — so the codes are the device's, bit for bit, for the same
# f32 moments, step and operand. The step's own arithmetic (the moments'
# blend, the parameter update) runs in the backend's precision, as _adamw's
# does; the new moments are rounded to f32 before they are coded, so a code
# can differ from the device's by one level where the device's f32 moment
# and this one differ in their last bits.
def moment_tables(np):
    level = np.array(formats.MOMENT_LEVEL_BITS, np.uint32).view(np.float32)
    threshold = np.array(formats.MOMENT_THRESHOLD_BITS,
                         np.uint32).view(np.float32)
    return level, threshold


def moment_mix(np, x):
    """MomentMix over uint64 arrays holding 32-bit values."""
    mask = np.uint64(0xFFFFFFFF)
    a, b = (np.uint64(c) for c in formats.MOMENT_MIX)
    x = x ^ (x >> np.uint64(16))
    x = (x * a) & mask
    x = x ^ (x >> np.uint64(15))
    x = (x * b) & mask
    return x ^ (x >> np.uint64(16))


def moment_dither(np, step, salt, stream, count):
    """MomentDither of elements 0 .. count-1: 24-bit integers, a function
    of the optimizer step, the m codes' operand and the element alone."""
    mask = 0xFFFFFFFF
    step32 = (step ^ (step >> 32)) & mask
    salt32 = (salt ^ (salt >> 32)) & mask
    key = int(moment_mix(np, np.array([salt32 ^ stream], np.uint64))[0])
    key = int(moment_mix(np, np.array([(key + step32) & mask], np.uint64))[0])
    index = (np.arange(count, dtype=np.uint64) + np.uint64(key)) \
        & np.uint64(mask)
    return (moment_mix(np, index) >> np.uint64(8)).astype(np.uint32)


def moment_level_value(np, n, scale):
    """The f32 magnitude of level n in a block whose scale is `scale`."""
    f32 = np.float32
    level, _ = moment_tables(np)
    n = np.asarray(n, np.int64)
    octave = ((127 - n // 8) << 23).astype(np.uint32).view(f32)
    return (scale * (level[n % 8] * octave).astype(f32)).astype(f32)


def moment_level(np, x, scale, max_level, to_zero, dither):
    """MomentLevel: the level of each magnitude x > 0 ([blocks, B], f32) in
    its block's scale — one of the two levels whose decoded values bracket
    x, the upper one when the dither is below the fraction of the way
    there. max_level + 1 stands for the zero code (to_zero only)."""
    f32 = np.float32
    _, threshold = moment_tables(np)
    scale = scale[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.nan_to_num((x / scale).astype(f32)).astype(f32)
    bits = ratio.view(np.uint32)
    biased = ((bits >> 23) & 0xFF).astype(np.int64)
    y = ((bits & 0x7FFFFF) | 0x3F800000).astype(np.uint32).view(f32)
    below = (y[..., None] < threshold).sum(-1)
    n = np.clip(8 * (126 - biased) + below, 0, max_level)
    n = np.where(biased == 0, max_level, n)
    at = moment_level_value(np, n, scale)
    above = moment_level_value(np, np.maximum(n - 1, 0), scale)
    under = np.where(n == max_level, f32(0.0),
                     moment_level_value(np, np.minimum(n + 1, max_level),
                                        scale))
    up = x > at
    lo, hi = np.where(up, at, under), np.where(up, above, at)
    lo_n, hi_n = np.where(up, n, n + 1), np.where(up, n - 1, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = ((x - lo).astype(f32) / (hi - lo).astype(f32)).astype(f32)
        cut = np.nan_to_num(frac * f32(1 << formats.MOMENT_DITHER_BITS),
                            nan=0.0, posinf=0.0, neginf=0.0)
    cut = np.clip(cut, 0, 1 << formats.MOMENT_DITHER_BITS).astype(np.uint32)
    out = np.where(dither < cut, hi_n, lo_n)
    out = np.where(x <= lo, lo_n, np.where(x >= hi, hi_n, out))
    out = np.where(x == at, n, out)
    out = np.where(up & (n == 0), 0, out)  # at the block's scale, or above
    if not to_zero:  # below the lowest level: the lowest level, never zero
        out = np.where(~up & (n == max_level), max_level, out)
    return out


def moment_dequantize(np, mq, vq, scales):
    """The f32 m and v that int8 m codes, uint8 v codes and the block scales
    (m absmaxes, then v maxes) stand for."""
    n, blocks = mq.size, scales.size // 2
    f32 = np.float32
    blk = np.arange(n) // formats.MOMENT_BLOCK
    q = mq.astype(np.int64)
    mag = moment_level_value(np, np.clip(127 - np.abs(q), 0, 126),
                             scales[:blocks][blk])
    m0 = np.where(q == 0, f32(0.0), np.where(q < 0, -mag, mag))
    q = vq.astype(np.int64)
    v0 = np.where(q == 0, f32(0.0),
                  moment_level_value(np, np.clip(255 - q, 0, 254),
                                     scales[blocks:][blk]))
    return m0.astype(f32), v0.astype(f32)


def moment_quantize(np, m1, v1, step, salt):
    """(int8 m codes, uint8 v codes, f32 scales) of f32 moments, dithered
    for optimizer step `step` of the tensor whose m codes are operand
    `salt`."""
    f32, B = np.float32, formats.MOMENT_BLOCK
    n = m1.size
    blocks = (n + B - 1) // B
    mp = np.zeros(blocks * B, f32)
    vp = np.zeros(blocks * B, f32)
    mp[:n], vp[:n] = m1, v1
    mp, vp = mp.reshape(blocks, B), vp.reshape(blocks, B)
    floor = np.array([formats.MOMENT_SCALE_FLOOR_BITS], np.uint32).view(f32)[0]
    amax, vmax = np.abs(mp).max(1), vp.max(1)
    m_zero, v_zero = amax < floor, vmax < floor
    dm = moment_dither(np, step, salt, formats.MOMENT_DITHER_M, blocks * B)
    dv = moment_dither(np, step, salt, formats.MOMENT_DITHER_V, blocks * B)
    top = formats.MOMENT_M_MAX_LEVEL
    lvl = moment_level(np, np.abs(mp), amax, top, True, dm.reshape(blocks, B))
    qm = np.where(mp < 0, lvl - (top + 1), (top + 1) - lvl)
    qm = np.where((mp == 0) | m_zero[:, None], 0, qm).astype(np.int8)
    top = formats.MOMENT_V_MAX_LEVEL
    lvl = moment_level(np, vp, vmax, top, False, dv.reshape(blocks, B))
    qv = np.where((vp > 0) & ~v_zero[:, None], (top + 1) - lvl, 0)
    scales = np.concatenate([np.where(m_zero, f32(0), amax),
                             np.where(v_zero, f32(0), vmax)]).astype(f32)
    return (qm.reshape(-1)[:n], qv.astype(np.uint8).reshape(-1)[:n], scales)


def _adamw8(m, x, ins, step):
    """kAdamW8Step: _adamw over the dequantized moments, then requantized."""
    np = m.np
    n = ins.out[0]
    blocks = (n + formats.MOMENT_BLOCK - 1) // formats.MOMENT_BLOCK
    mq = m.read_host(ins.src[2], n, "<i1")
    vq = m.read_host(ins.src[3], n, "<u1")
    scales = m.read_host(ins.out[2], 2 * blocks, "<f4")
    if not (np.isfinite(scales).all() and (scales >= 0).all()):
        raise PlanError("optimizer moments are not finite — the 8-bit step "
                        "was refused")
    m0, v0 = moment_dequantize(np, mq, vq, scales)
    p, g = m.read(ins.src[0], (n,)), _step_gradient(m, x, ins)
    b1, b2, t = step["beta1"], step["beta2"], step["step"]
    mom = b1 * x.up(x.from_numpy(m0)) + (1.0 - b1) * g
    var = b2 * x.up(x.from_numpy(v0)) + (1.0 - b2) * g * g
    m1 = np.asarray(x.to_numpy(mom), dtype=np.float32)
    v1 = np.asarray(x.to_numpy(var), dtype=np.float32)
    if not (np.isfinite(m1).all() and np.isfinite(v1).all()):
        raise PlanError("optimizer moments are not finite — the 8-bit step "
                        "was refused")
    m_hat, v_hat = mom / (1.0 - b1 ** t), var / (1.0 - b2 ** t)
    m.write(ins.src[0], p - step["lr"] * (
        m_hat / (x.sqrt(v_hat) + step["eps"]) + step["weight_decay"] * p))
    qm, qv, new_scales = moment_quantize(np, m1, v1, t, ins.src[2])
    m.write_host(ins.src[2], qm)
    m.write_host(ins.src[3], qv)
    m.write_host(ins.out[2], new_scales)


def _fill(m, x, ins, step):
    m.write(ins.src[0], x.full(ins.out[0], bits_f32(ins.src[1])))


def _copy(m, x, ins, step):
    m.write(ins.src[1], m.read(ins.src[0], (ins.out[0],)) * 1.0)


def _accumulate(m, x, ins, step):
    n = (ins.out[0],)
    m.write(ins.src[0], m.read(ins.src[0], n) + m.read(ins.src[1], n))


def _clip_factor(x, g, limit):
    """min(1, limit/||g||_2), spelled without a host round-trip: exactly 1
    where the norm is already inside the ball (or is zero)."""
    norm = x.sqrt(x.sum(g * g, 0))
    return x.where(norm > limit, limit / x.maximum(norm, 1e-30),
                   1.0 + 0.0 * norm)


def _clip(m, x, ins, step):
    g = m.read(ins.src[0], (ins.out[0],))
    m.write(ins.src[0], g * _clip_factor(x, g, bits_f32(ins.src[1])))


def _sqnorm_accum(m, x, ins, step):
    """v24 (#190): the slot gains this gradient's squared norm."""
    g = m.read(ins.src[0], (ins.out[0],))
    m.write(ins.src[1], m.read(ins.src[1], (1,)) + x.sum(g * g, 0))


def _clip_global(m, x, ins, step):
    """v24 (#190): g scaled by min(1, limit / sqrt(slot)) — the one factor
    every gradient of the step shares."""
    g = m.read(ins.src[0], (ins.out[0],))
    norm = x.sqrt(m.read(ins.src[1], (1,)))
    limit = bits_f32(ins.src[2])
    m.write(ins.src[0], g * x.where(norm > limit, limit / x.maximum(norm, 1e-30),
                                    1.0 + 0.0 * norm))


def _step_gradient(m, x, ins):
    """The gradient an optimizer step consumes: under a fused clip (plan
    v12, threshold bits in out[1]) the clipped gradient, which is never
    written back."""
    g = m.read(ins.src[1], (ins.out[0],))
    return g * _clip_factor(x, g, bits_f32(ins.out[1])) if ins.out[1] else g


def _norm_eps(ins):
    """The epsilon a normalization forward carries in its imm word (v16):
    the f32 bits of the model's own, or 0 for 1e-5."""
    return bits_f32(ins.imm) if ins.imm else NORM_EPS


def _layer_norm_fwd(m, x, ins, step):
    n, d = hi_lo(ins.out[0])
    t = m.read(ins.src[0], (n, d))
    mean = x.mean(t, -1, keepdims=True)
    centered = t - mean
    rstd = 1.0 / x.sqrt(x.mean(centered * centered, -1, keepdims=True) +
                        _norm_eps(ins))
    m.write(ins.src[3], centered * rstd * m.read(ins.src[1], (d,)) +
            m.read(ins.src[2], (d,)))
    m.write(ins.out[1], mean.reshape((n,)))
    m.write(ins.out[2], rstd.reshape((n,)))


def _layer_norm_bwd(m, x, ins, step):
    n, d = hi_lo(ins.out[2])
    mean = m.read(ins.out[0], (n,)).reshape((n, 1))
    rstd = m.read(ins.out[1], (n,)).reshape((n, 1))
    xhat = (m.read(ins.src[1], (n, d)) - mean) * rstd
    g = m.read(ins.src[0], (n, d)) * m.read(ins.src[2], (d,))
    m.write(ins.src[3], rstd * (g - x.mean(g, -1, keepdims=True) -
                                xhat * x.mean(g * xhat, -1, keepdims=True)))


def _rms_norm_fwd(m, x, ins, step):
    n, d = hi_lo(ins.out[0])
    t = m.read(ins.src[0], (n, d))
    rstd = 1.0 / x.sqrt(x.mean(t * t, -1, keepdims=True) + _norm_eps(ins))
    m.write(ins.src[2], t * rstd * m.read(ins.src[1], (d,)))
    m.write(ins.src[3], rstd.reshape((n,)))


def _rms_norm_bwd(m, x, ins, step):
    n, d = hi_lo(ins.out[1])
    t = m.read(ins.src[1], (n, d))
    rstd = m.read(ins.out[0], (n,)).reshape((n, 1))
    g = m.read(ins.src[0], (n, d)) * m.read(ins.src[2], (d,))
    m.write(ins.src[3], rstd * g - t * (rstd * rstd * rstd) *
            x.mean(g * t, -1, keepdims=True))


def _rope_op(sign):
    def op(m, x, ins, step):
        (b, s), (h, d) = hi_lo(ins.out[0]), hi_lo(ins.out[1])
        t = m.read(ins.src[0], (b * s, h * d))
        m.write(ins.src[1], _rope(x, t, b, s, h, d, bits_f32(ins.out[2]),
                                  sign))
    return op


def _rope_table(m, x, ins, step):
    # [S, d/2, 2] = cos, sin of s * base^(-2c/d). kRopeFwd/kRopeBwd may read
    # it (in[2]); this interpreter derives its rotations from the formula
    # either way, so the table is checked as a value, not trusted as one.
    s, d = hi_lo(ins.out[0])
    freq = x.exp(x.positions(d // 2) * (-2.0 / d * math.log(
        bits_f32(ins.out[1]))))
    theta = x.positions(s).reshape((s, 1)) * freq.reshape((1, d // 2))
    m.write(ins.src[0], x.stack_last(x.cos(theta), x.sin(theta)).reshape(
        (s * d,)))


def _attn_fwd(m, x, ins, step):
    (b, s), (h, d) = hi_lo(ins.out[1]), hi_lo(ins.out[2])
    q, k, v = (_heads(x, m.read(ref, (b * s, h * d)), b, s, h, d)
               for ref in ins.src[:3])
    mask = x.causal(s)
    scores = x.matmul(q, x.perm(k, (0, 1, 3, 2))) / math.sqrt(d)
    scores = x.where(mask > 0.0, scores, scores * 0.0 - 1e30)
    probs = _softmax(x, scores) * mask  # masked entries are exactly zero
    m.write(ins.out[0], probs.reshape((b * h * s, s)))
    m.write(ins.src[3], _rows(x, x.matmul(probs, v), b, s, h, d))


def _segment_starts(m, x, ins, step):
    """v25 (#191): every position's document start, one past the last
    out[1] id (the document separator, #218) strictly before it — written
    as the i32 the runtime writes, which the differ holds exactly."""
    import numpy as np
    b, s = hi_lo(ins.out[0])
    eos = int(ins.out[1])
    tokens = np.asarray(m.read(ins.src[0], (b * s,), "<i4").tolist()).reshape(b, s)
    starts = np.zeros((b, s), "<i4")
    for bi in range(b):
        start = 0
        for t in range(s):
            starts[bi, t] = start
            if tokens[bi, t] == eos:
                start = t + 1
    m.write_host(ins.src[1], starts.reshape(-1))


def _attn_fwd_seg(m, x, ins, step):
    """v25 (#191): kAttnFwd with keys before each row's document start
    masked as the causal ones are."""
    import numpy as np
    word = ins.out[1]
    b, s, h, d = word >> 48, (word >> 32) & 0xFFFF, (word >> 16) & 0xFFFF, word & 0xFFFF
    q, k, v = (_heads(x, m.read(ref, (b * s, h * d)), b, s, h, d)
               for ref in ins.src[:3])
    starts = np.asarray(m.read(ins.out[2], (b * s,), "<i4").tolist()).reshape(b, s)
    keep = np.zeros((b, 1, s, s), "<f4")
    for bi in range(b):
        for i in range(s):
            # Clamped into [0, i] as the kernels clamp (review D1).
            keep[bi, 0, i, min(max(int(starts[bi, i]), 0), i):i + 1] = 1.0
    mask = x.host(keep)
    scores = x.matmul(q, x.perm(k, (0, 1, 3, 2))) / math.sqrt(d)
    scores = x.where(mask > 0.0, scores, scores * 0.0 - 1e30)
    probs = _softmax(x, scores) * mask  # masked entries are exactly zero
    m.write(ins.out[0], probs.reshape((b * h * s, s)))
    m.write(ins.src[3], _rows(x, x.matmul(probs, v), b, s, h, d))


def _attn_dp(m, x, ins, step):
    (b, s), (h, d) = hi_lo(ins.out[0]), hi_lo(ins.out[1])
    dout = _heads(x, m.read(ins.src[0], (b * s, h * d)), b, s, h, d)
    v = _heads(x, m.read(ins.src[1], (b * s, h * d)), b, s, h, d)
    # The masked half is a don't-care (P is zero there, so dS is too); the
    # CPU backend writes zeros and the GPU finite values. Zeros here.
    dp = x.matmul(dout, x.perm(v, (0, 1, 3, 2))) * x.causal(s)
    m.write(ins.src[2], dp.reshape((b * h * s, s)))


def _attn_dv(m, x, ins, step):
    (b, s), (h, d) = hi_lo(ins.out[0]), hi_lo(ins.out[1])
    probs = m.read(ins.src[0], (b * h * s, s)).reshape((b, h, s, s))
    dout = _heads(x, m.read(ins.src[1], (b * s, h * d)), b, s, h, d)
    m.write(ins.src[2], _rows(x, x.matmul(x.perm(probs, (0, 1, 3, 2)), dout),
                              b, s, h, d))


def _softmax_rows_bwd(m, x, ins, step):
    shape = hi_lo(ins.out[0])
    p, dp = m.read(ins.src[0], shape), m.read(ins.src[1], shape)
    m.write(ins.src[2], p * (dp - x.sum(dp * p, -1, keepdims=True)))


def _attn_dqk(transpose):
    def op(m, x, ins, step):
        (b, s), (h, d) = hi_lo(ins.out[0]), hi_lo(ins.out[1])
        ds = m.read(ins.src[0], (b * h * s, s)).reshape((b, h, s, s))
        if transpose:
            ds = x.perm(ds, (0, 1, 3, 2))
        other = _heads(x, m.read(ins.src[1], (b * s, h * d)), b, s, h, d)
        m.write(ins.src[2], _rows(x, x.matmul(ds, other) / math.sqrt(d),
                                  b, s, h, d))
    return op


# --- The tiled family (plan v15): the same attention from a stats row ------

def _attn_geometry(ins):
    """(b, s, h, d) from the tiled backward's packed 16-bit word."""
    w = ins.out[2]
    return (w >> 48) & 0xFFFF, (w >> 32) & 0xFFFF, (w >> 16) & 0xFFFF, w & 0xFFFF


def _segment_keep(x, starts):
    """The attention mask of a segment-masked row: keep[.., i, j] = 1 where
    start(.., i) <= j <= i, with every start clamped into [0, i] as the
    kernels clamp it. `starts` is a NumPy integer array [b, n, s] (n = 1
    for the starts operand, the heads for a stats row); all zeros is the
    causal mask."""
    import numpy as np
    s = starts.shape[-1]
    i = np.arange(s).reshape((s, 1))
    j = np.arange(s).reshape((1, s))
    start = np.minimum(np.maximum(starts, 0), np.arange(s))[..., None]
    return x.host(((j >= start) & (j <= i)).astype("<f4"))


def _stats_starts(m, ins, b, h, s):
    """The document starts a tiled backward reads from the stats row's
    fourth float (v26; zeros from a forward with no mask), clamped in the
    float domain as the kernels do — NaN and negatives to 0."""
    import numpy as np
    raw = np.asarray(m.read(ins.out[0], (b * h * s, formats.ATTN_STATS_WIDTH))
                     .tolist(), dtype="<f8")[:, formats.ATTN_STATS_START]
    raw = np.where(raw > 0.0, np.minimum(raw, float(s)), 0.0)
    return raw.astype(np.int64).reshape((b, h, s))


def _attn_probs(x, q, k, s, d, stats, b, h, mask):
    """P from Q, K and the stored (row max, 1/denominator) — the cached
    family's probabilities, recomputed (masked entries exactly zero).

    The masked scores are replaced BEFORE the exponential, as the forward
    does: the stored max covers the row's live keys only, so a masked
    key's raw score can exceed it by more than exp's range, and inf * 0 is
    NaN — which a mask applied afterwards cannot undo. The C++ kernels
    never evaluate a masked entry at all."""
    scores = x.matmul(q, x.perm(k, (0, 1, 3, 2))) / math.sqrt(d)
    scores = x.where(mask > 0.0, scores, scores * 0.0 - 1e30)
    mx = stats[:, 0].reshape((b, h, s, 1))
    inv = stats[:, 1].reshape((b, h, s, 1))
    return x.exp(scores - mx) * inv * mask


def _attn_fwd_tiled_impl(m, x, ins, b, s, h, d, starts):
    """The tiled forward; `starts` is None, or the NumPy [b, s] document
    starts of kAttnFwdTiledSeg (v26)."""
    import numpy as np
    q, k, v = (_heads(x, m.read(ref, (b * s, h * d)), b, s, h, d)
               for ref in ins.src[:3])
    n = b * h * s
    if starts is None:
        mask, start_col = x.causal(s), x.full(n, 0.0)
    else:
        clamped = np.minimum(np.maximum(starts, 0), np.arange(s))
        mask = _segment_keep(x, clamped.reshape((b, 1, s)))
        # What the kernels leave in the stats row: the clamped start of
        # every (b, h, i) row, as a float.
        start_col = x.host(np.repeat(clamped.reshape((b, 1, s)), h, axis=1)
                           .reshape((n,)).astype("<f4"))
    scores = x.matmul(q, x.perm(k, (0, 1, 3, 2))) / math.sqrt(d)
    scores = x.where(mask > 0.0, scores, scores * 0.0 - 1e30)
    mx = x.max(scores, -1)
    e = x.exp(scores - mx) * mask
    denom = x.sum(e, -1, keepdims=True)
    probs = e / denom
    m.write(ins.src[3], _rows(x, x.matmul(probs, v), b, s, h, d))
    m.write(ins.out[0], _stats_row(x, mx.reshape((n,)),
                                   1.0 / denom.reshape((n,)), x.full(n, 0.0),
                                   start_col))


def _attn_fwd_tiled(m, x, ins, step):
    (b, s), (h, d) = hi_lo(ins.out[1]), hi_lo(ins.out[2])
    _attn_fwd_tiled_impl(m, x, ins, b, s, h, d, None)


def _attn_fwd_tiled_seg(m, x, ins, step):
    """v26 (#191 step 2): kAttnFwdTiled with kAttnFwdSeg's layout — the
    geometry packed into out[1], the i32 starts read through out[2] — and
    the row's clamped start left in the stats row."""
    import numpy as np
    word = ins.out[1]
    b, s, h, d = word >> 48, (word >> 32) & 0xFFFF, (word >> 16) & 0xFFFF, word & 0xFFFF
    starts = np.asarray(m.read(ins.out[2], (b * s,), "<i4").tolist()).reshape(b, s)
    _attn_fwd_tiled_impl(m, x, ins, b, s, h, d, starts)


def _stats_row(x, mx, inv, delta, start):
    """[N, 4] = (row max, 1/denominator, delta, start), flat. stack_last of
    two [N, 2] pairs interleaves them, so the pairs are (max, delta) and
    (1/denominator, start): row i flattens to max, 1/den, delta, start."""
    n = mx.shape[0]
    return x.stack_last(x.stack_last(mx, delta),
                        x.stack_last(inv, start)).reshape(
        (n * formats.ATTN_STATS_WIDTH,))


def _attn_bwd_tiled(which):
    def op(m, x, ins, step):
        b, s, h, d = _attn_geometry(ins)
        q, k, v, dout = (_heads(x, m.read(ref, (b * s, h * d)), b, s, h, d)
                         for ref in ins.src[:4])
        stats = m.read(ins.out[0], (b * h * s, formats.ATTN_STATS_WIDTH))
        # v26: the row's document start rides in the stats row; zeros (the
        # causal mask) when the forward carried no segment mask.
        mask = _segment_keep(x, _stats_starts(m, ins, b, h, s))
        p = _attn_probs(x, q, k, s, d, stats, b, h, mask)
        if which == "dv":
            out = x.matmul(x.perm(p, (0, 1, 3, 2)), dout)
        else:
            dp = x.matmul(dout, x.perm(v, (0, 1, 3, 2))) * mask
            if which == "dq":
                delta = x.sum(dp * p, -1, keepdims=True)
                # The delta column, for the dK pass that follows.
                m.write(ins.out[0], _stats_row(
                    x, stats[:, 0], stats[:, 1],
                    delta.reshape((b * h * s,)),
                    stats[:, formats.ATTN_STATS_START]))
            else:
                delta = stats[:, 2].reshape((b, h, s, 1))
            ds = p * (dp - delta)
            if which == "dq":
                out = x.matmul(ds, k) / math.sqrt(d)
            else:
                out = x.matmul(x.perm(ds, (0, 1, 3, 2)), q) / math.sqrt(d)
        m.write(ins.out[1], _rows(x, out, b, s, h, d))
    return op


def _embed(m, x, ins, step):
    rows = ins.out[0]
    vocab, dim = hi_lo(ins.out[1])
    table = m.read(ins.src[1], (vocab, dim))
    m.write(ins.src[2], x.take_rows(table, m.read(ins.src[0], (rows,), "<i4")))


def _fused_map(m, x, ins, step):
    # A chain of elementwise instructions as one (plan v13): stage bytes in
    # out[1], first stage low — kind in the low nibble (1 add, 2 mul,
    # 3 scale, 4 relu, 5 gelu, 6 silu), operand slot / immediate index in
    # bits 4..5, bit 7 = the running value is the right operand.
    n = (ins.out[0],)
    run = m.read(ins.src[0], n)
    imm = (bits_f32(ins.out[2]), bits_f32(ins.out[2] >> 32))
    for s in range(4):
        stage = (ins.out[1] >> (8 * s)) & 0xFF
        kind, arg = stage & 0x0F, (stage >> 4) & 0x3
        if kind == 0:
            break
        if kind in (1, 2):
            y = m.read(ins.src[arg], n)
            left, right = (y, run) if stage & 0x80 else (run, y)
            run = left + right if kind == 1 else left * right
        elif kind == 3:
            run = imm[arg] * run
        elif kind in (4, 5, 6):
            run = _act(x, kind - 3, run)
        else:
            raise PlanError(f"unknown fused stage kind {kind}")
    m.write(ins.src[3], run)


def _nop(m, x, ins, step):
    pass


INTERPRETER = {
    0: _nop, 1: _gemm_nn("<f4"), 2: _gemm_nt("<f4"), 3: _gemm_tn,
    4: _gemm_acc, 5: _binary(lambda x, a, b: a + b), 6: _add_bias,
    7: _unary(lambda x, t: x.maximum(t, 0.0)),
    8: _binary(lambda x, dy, v: x.where(v <= 0.0, 0.0 * dy, dy)), 9: _scale,
    10: _reduce_rows, 11: _xent_fwd, 12: _xent_bwd, 13: _mse_fwd,
    14: _mse_bwd, 15: _kl_fwd, 16: _kl_bwd, 17: _sgd, 18: _adamw, 19: _fill,
    20: _copy, 21: _binary(lambda x, a, b: a * b),
    22: _unary(lambda x, t: _act(x, 2, t)), 23: _binary(_gelu_bwd),
    24: _unary(lambda x, t: _act(x, 3, t)), 25: _binary(_silu_bwd),
    26: _layer_norm_fwd, 27: _layer_norm_bwd, 28: _clip,
    29: _gemm_nn("<i1"), 30: _gemm_nt("<i1"), 31: _rms_norm_fwd,
    32: _rms_norm_bwd, 33: _rope_op(1.0), 34: _rope_op(-1.0), 35: _attn_fwd,
    36: _attn_dp, 37: _attn_dv, 38: _softmax_rows_bwd, 39: _attn_dqk(False),
    40: _attn_dqk(True), 41: _embed, 42: _accumulate,
    47: _attn_fwd_tiled, 48: _attn_bwd_tiled("dq"), 49: _attn_bwd_tiled("dk"),
    50: _attn_bwd_tiled("dv"),
    43: _gemm_nn("<u2"), 44: _gemm_nt("<u2"), 45: _rope_table,
    46: _fused_map, 51: _xent_masked_fwd, 52: _xent_masked_bwd,
    53: _sqnorm_accum, 54: _clip_global, 55: _segment_starts, 56: _attn_fwd_seg,
    57: _attn_fwd_tiled_seg, 58: _adamw8, 59: _ctx_kl_fwd, 60: _ctx_kl_bwd,
}
assert sorted(INTERPRETER) == sorted(OPCODES)


class Executor:
    """One plan bound to one backend: the engine's loop, minus the gate."""

    def __init__(self, plan, backend, source=None):
        self.plan, self.x = plan, backend
        mem = ArenaMemory if backend.arena_views else SlotMemory
        self.mem = mem(plan, backend)
        if source:
            with open(source, "rb") as f:
                self.mem.source = f.read()
        self.step = 0
        self.horizon = 0  # the run's LR horizon; 0 = the plan's default
        unknown = sorted({i.opcode for s in plan.sections.values() for i in s}
                         - set(INTERPRETER))
        if unknown:
            raise PlanError(f"the plan uses opcodes this interpreter does "
                            f"not know: {unknown}")

    def step_scalars(self, step=None):
        p, step = self.plan, self.step if step is None else step
        return {"lr": p.effective_lr(step, self.horizon),
                "beta1": f32(p.beta1),
                "beta2": f32(p.beta2), "eps": f32(p.eps),
                "weight_decay": f32(p.weight_decay), "step": max(step, 1)}

    def stage(self, batch):
        """The feeder's staging. Under label_kind 3 the label slot is the
        batch's labels, then its rows' teacher: ids [N, k], probs [N, k],
        rest [N], one array after another (Dataset::FillBatch)."""
        inputs, labels, soft = batch[0], batch[1], batch[2:]
        p = self.plan
        if len(inputs) != 4 * p.input_floats:
            raise PlanError("a staged batch does not match input_floats")
        self.mem.stage(p.input_ref, inputs)
        if bool(soft) != (p.label_kind == LABEL_KIND_SOFT_TEACHER):
            raise PlanError("a staged batch and the plan disagree on the "
                            "teacher block (label_kind 3)")
        if soft:
            labels = labels + b"".join(a.tobytes() for a in soft[0])
        if p.label_kind:
            if len(labels) != p.label_bytes:
                raise PlanError("a staged batch does not match label_bytes")
            self.mem.stage(p.label_ref, labels)

    def dispatch(self, section, ins, x, scalars, mem=None):
        """One instruction through the interpreter, on `mem` (the executor's
        own by default) and backend `x`. The memory knows which program and
        opcode it runs for as long as it runs, so a staged-slot refusal
        names them (CR2 #143 N03), and forgets them however it returns.
        Every executor's loop dispatches through here."""
        self.mem.where = (section, ins.opcode)
        try:
            INTERPRETER[ins.opcode](mem or self.mem, x, ins, scalars)
        finally:
            self.mem.where = None

    def execute(self, section, scalars=None, on_instruction=None):
        scalars = scalars or self.step_scalars()
        for index, ins in enumerate(self.plan.sections[section]):
            self.dispatch(section, ins, self.x, scalars)
            if on_instruction:
                on_instruction(index, ins)

    def train_step(self, corpus):
        """One optimizer step: G grad executions, then the step program.
        Returns the mean micro-batch loss, as the engine reports it."""
        self.step += 1
        scalars, total = self.step_scalars(), 0.0
        for _ in range(self.plan.grad_accum):
            self.stage(corpus.batch(self.plan))
            self.execute("train", scalars)
            total += self.mem.loss()
        self.execute("step", scalars)
        self.mem.sync()
        return total / self.plan.grad_accum

    def _eval_tail(self):
        """How the engine scores a final batch's real rows (G13): ("xent",
        probs, labels, classes, logits), ("mse", pred, target, per_row) or
        ("ctx_kl", q, soft, (C, k, T, scale), logits) for a lone
        row-separable loss, else ("weighted",). The logits are
        named as the loader names them (ScanEvalTail): only when the
        softmax is the program's last instruction, so nothing after it can
        have written over them — otherwise None, and a row below the
        probability floor keeps the floor. And as the loader closes: the
        engine reads a tail's operands through the arena and rodata alone,
        so a loss with an operand in the source model (which the eval
        program may read, v17) is weighted — this interpreter could read
        it, and would then score a set the device does not."""
        p = self.plan
        last = p.sections["eval"][-1] if p.sections["eval"] else None

        def named(*tail):
            refs = tail[1:3] + tail[4:5]  # a, b and, for a softmax, logits
            if any(ref is not None and is_source_ref(ref) for ref in refs):
                return ("weighted",)
            return tail
        # As the loader scans (ScanEvalTail): every instruction is looked
        # at, and the LAST one that writes the loss slot names the tail —
        # an earlier match is overwritten, not returned.
        tail = ("weighted",)
        for ins in p.sections["eval"]:
            logits_ref = ins.src[0] if ins is last else None
            if ins.opcode == 11 and ins.src[2] == p.loss_ref and \
                    ins.out[0] == p.batch:
                tail = ("xent", ins.src[3], ins.src[1], ins.out[1],
                        logits_ref)
            elif ins.opcode == 51 and ins.src[2] == p.loss_ref and \
                    ins.out[0] == p.batch:
                tail = ("xent_masked", ins.src[3], ins.src[1], ins.out[1],
                        logits_ref)
            elif ins.opcode == 13 and ins.src[2] == p.loss_ref and \
                    p.batch and ins.out[0] % p.batch == 0:
                tail = ("mse", ins.src[0], ins.src[1], ins.out[0] // p.batch)
            # kCtxKl (v28): each row is rescored from the logits, the
            # stored q (its rest bucket) and the staged block — so only
            # when the forward is the program's last instruction, as the
            # loader names it: nothing after it can have reused a range.
            # A forward that is not last leaves the set weighted. The words
            # travel in one tuple.
            elif ins.opcode == 59 and ins.src[2] == p.loss_ref and \
                    ctx_kl_words(ins)[0] == p.batch:
                n, c, t, scale, k = ctx_kl_words(ins)
                tail = (("ctx_kl", ins.src[3], ins.src[1], (c, k, t, scale),
                         ins.src[0]) if ins is last else ("weighted",))
        return named(*tail)

    def _real_row_loss(self, tail, real):
        """The engine's RealRowLoss: (the sum of per-row losses over the
        batch's first `real` rows, the rows that count), in double, with
        the kernels' own row expressions. A masked loss counts the target
        rows alone."""
        if tail[0] in ("xent", "xent_masked"):
            _, probs_ref, labels_ref, classes, logits_ref = tail
            probs = self.x.to_numpy(self.mem.read(
                probs_ref, (self.plan.batch, classes)))
            logits = None if logits_ref is None else self.x.to_numpy(
                self.mem.read(logits_ref, (self.plan.batch, classes)))
            labels = self.x.to_numpy(self.mem.read(
                labels_ref, (self.plan.batch,), "<i4"))
            total, counted = 0.0, 0
            for r in range(real):
                if int(labels[r]) < 0:
                    continue
                pr = float(probs[r, int(labels[r])])
                if pr != pr or pr >= f32(PROB_FLOOR):
                    total -= math.log(pr)
                elif logits is None:  # no logits named: the floor
                    total -= math.log(f32(PROB_FLOOR))
                else:  # underflowed: the row's own logits (NegLogPicked)
                    z = [float(v) for v in logits[r]]
                    top = max(z)
                    total += math.log(math.fsum(
                        math.exp(v - top) for v in z)) - (
                            z[int(labels[r])] - top)
                counted += 1
            return total, counted
        if tail[0] == "mse":
            _, pred_ref, target_ref, width = tail
            n = self.plan.batch * width
            pred = self.x.to_numpy(self.mem.read(pred_ref, (n,)))
            target = self.x.to_numpy(self.mem.read(target_ref, (n,)))
            total = 0.0
            for i in range(real * width):
                d = float(pred[i]) - float(target[i])
                total += d * d
            return total / width, real
        if tail[0] == "ctx_kl":
            return self._ctx_kl_row_loss(tail, real), real
        return self.mem.loss() * real, real

    def _ctx_kl_row_loss(self, tail, real):
        """The real rows' losses, each scored exactly as the forward scores
        it, because the forward scores it: its own brackets over those rows'
        logits and teachers (ctx_kl_forward, in float64), times the plan's
        f32 scale word. So a kept id, or a whole rest bucket, that f32 q
        cannot hold keeps its finite loss here too."""
        np, host = self.mem.np, NumpyBackend("float64")
        _, _, soft_ref, (c, k, t, scale), logits_ref = tail
        n, total = self.plan.batch, 0.0
        logits = self.x.to_numpy(self.mem.read(logits_ref, (n, c)))
        teacher = soft_block(self.mem, soft_ref, n, k)
        # A few rows at a time: the forward holds a dozen arrays of its rows
        # in float64, and a language model's rows are wide.
        for lo in range(0, real, 16):
            rows = slice(lo, min(real, lo + 16))
            with np.errstate(divide="ignore", invalid="ignore"):
                _, _, brackets = ctx_kl_forward(
                    host, np.asarray(logits[rows], np.float64),
                    *(a[rows] for a in teacher), t, scale, stored_rest=True)
            total += float(brackets.sum())
        return scale * total

    def evaluate(self, corpus):
        """Eval-program loss over one pass in compiled-batch chunks, as the
        engine reports it: the plain mean of the batch losses when the set
        is whole batches, else the mean over REAL rows — the final batch's
        wrapped duplicates excluded exactly for a lone cross-entropy or MSE,
        by weight for a composite loss (G13, #97). A masked plan's set is
        always the mean over its TARGET rows (each batch's kernel mean is
        over its own target count, so a mean of those would depend on how
        the records fall into batches)."""
        p = self.plan
        rows_per_sample = p.seq_len if p.input_kind == 1 else 1
        per_step = p.batch // rows_per_sample
        batches = max(1, -(-corpus.num_samples // per_step))
        ragged = corpus.num_samples % per_step != 0
        tail = self._eval_tail()
        per_row = ragged or tail[0] == "xent_masked"
        saved = (corpus.cursor, corpus.order, corpus.state)
        corpus.cursor, total = 0, 0.0
        real_loss, real_rows = 0.0, 0
        for b in range(batches):
            self.stage(corpus.batch(p))
            self.execute("eval")
            total += self.mem.loss()
            if per_row:
                real = min(per_step, corpus.num_samples - b * per_step) * \
                    rows_per_sample
                loss_here, counted = self._real_row_loss(tail, real)
                real_loss += loss_here
                real_rows += counted
        corpus.cursor, corpus.order, corpus.state = saved
        if per_row:
            return real_loss / real_rows if real_rows else 0.0
        return total / batches


# --- diff: the oracle ------------------------------------------------------------

TRACE_MAGIC = formats.PROBE_TRACE_MAGIC


def read_trace(np, path):
    """[(index, opcode, [(offset, f32 ndarray)], relaxed)] from a probe
    trace (tool/probe_trace.h v2): `relaxed` is how many relaxed-kernel
    executions the backend reported for the instruction — 0 when it ran on
    the exact kernel or carried no kFlagRelaxed (review F42)."""
    with open(path, "rb") as f:
        raw = f.read()
    preamble, record, extent = (formats.PROBE_TRACE_PREAMBLE,
                                formats.PROBE_TRACE_RECORD,
                                formats.PROBE_TRACE_EXTENT)
    magic, version, count = preamble.unpack_from(raw, 0)
    if magic != TRACE_MAGIC or version != formats.PROBE_TRACE_VERSION:
        raise PlanError(f"{path}: not a v{formats.PROBE_TRACE_VERSION} "
                        "seeml-plan-probe trace")
    pos, out = preamble.size, []
    for _ in range(count):
        index, opcode, extents, relaxed = record.unpack_from(raw, pos)
        pos += record.size
        writes = []
        for _ in range(extents):
            off, nbytes = extent.unpack_from(raw, pos)
            pos += extent.size
            # An extent that is not whole floats is bytes (the 8-bit
            # moment codes, v27); the differ reinterprets the others.
            writes.append((off, np.frombuffer(raw, "<f4", nbytes // 4, pos)
                           if nbytes % 4 == 0 else
                           np.frombuffer(raw, "<u1", nbytes, pos)))
            pos += nbytes
        out.append((index, opcode, writes, relaxed))
    return out


def new_stat(site):
    """An empty per-site entry of a diff report's `opcodes`; the relaxed
    GEMM site also counts the instructions the C++ backend ran on a relaxed
    kernel (review F42)."""
    stat = {"extents": 0, "worst_ratio": 0.0, "worst_rel": 0.0}
    if site == RELAXED_SITE:
        stat["cpp_relaxed_executed"] = 0
    return stat


class Probe:
    """seeml-plan-probe, the C++ side of the comparison."""

    def __init__(self, path, plan_path, backend="cpu", threads=None,
                 source=None):
        if not (path and os.path.isfile(path) and os.access(path, os.X_OK)):
            raise PlanError(f"no seeml-plan-probe at {path!r} — build the "
                            "tree (sh build/build.sh) or pass --probe")
        # --relaxed-for-measurement (F2 #206): the probe refuses a plan
        # with relaxed instructions as a device does — no certificate is
        # compiled into it — unless the run says it is a measurement. This
        # is the oracle the certificate is verified against (`diff`,
        # `price`, `profile`), so it runs relaxed plans before a
        # certificate exists; the flag is a measurement permission, not a
        # certificate, and the generated runner has no such flag.
        self.base = [path, "--plan", plan_path, "--backend", backend,
                     "--relaxed-for-measurement"]
        if threads:
            self.base += ["--threads", str(threads)]
        self.source = source  # v17: the eval program's; v21: any program's
        self.tmp = tempfile.TemporaryDirectory(prefix="seeml-frontier-")

    def close(self):
        self.tmp.cleanup()

    def _call(self, section, arena, scalars, extra):
        a_in = os.path.join(self.tmp.name, "arena.in")
        a_out = os.path.join(self.tmp.name, "arena.out")
        with open(a_in, "wb") as f:
            f.write(arena)
        cmd = self.base + ["--section", section, "--arena-in", a_in,
                           "--arena-out", a_out,
                           "--lr-bits", f"{f32_bits(scalars['lr']):08x}",
                           "--step", str(scalars["step"])] + extra
        # The probe reads --source only where the section's extents need
        # it: the eval program's source-weight GEMMs (v17), every program's
        # frozen weights in an adapter-only plan (v21).
        if self.source:
            cmd += ["--source", self.source]
        done = subprocess.run(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
        if done.returncode != 0:
            raise PlanError(f"seeml-plan-probe failed ({done.returncode}): "
                            f"{done.stderr.strip()}")
        with open(a_out, "rb") as f:
            return f.read(), done.stdout

    def trace(self, np, section, arena, scalars):
        path = os.path.join(self.tmp.name, "trace.bin")
        image, _ = self._call(section, arena, scalars, ["--trace", path])
        return image, read_trace(np, path)

    def time(self, section, arena, scalars, executions):
        _, stdout = self._call(section, arena, scalars,
                               ["--time", str(executions)])
        return json.loads(stdout)


class Differ:
    def __init__(self, np, rtol, atol):
        self.np, self.rtol, self.atol = np, rtol, atol
        self.per_opcode, self.failures, self.compared = {}, [], 0
        # The structural subset of `failures` (instruction count, write
        # set, shape, an integer output): what no tolerance can excuse. A certificate's
        # verify reads this, not `agrees`, since a certified site is
        # allowed past the diff tolerance by design (review F41).
        self.mismatches = []
        # The relaxed GEMMs compared (instructions carrying kFlagRelaxed)
        # and how many of them the C++ backend ran on a relaxed kernel, per
        # the trace (review F42): a certificate's verify refuses a report
        # whose C++ arm took none — exact against exact vouches for nothing.
        self.relaxed_flagged = 0
        self.relaxed_executed = 0

    def _mismatch(self, message):
        self.failures.append(message)
        self.mismatches.append(message)

    def _mask(self, ins, values):
        """kAttnDP's strictly-upper triangle is unspecified (see _attn_dp)."""
        if ins.opcode != 36:
            return values
        (b, s), (h, _) = hi_lo(ins.out[0]), hi_lo(ins.out[1])
        return (values.reshape(b * h, s, s) *
                self.np.tril(self.np.ones((s, s), "<f4"))).reshape(-1)

    def _codes(self, label, index, name, off, got, ref):
        """The 8-bit moment codes (v27): the device's bytes against the
        oracle's, each code within one level. Both start the step from the
        device's state and draw the same dither (the step, the element, the
        operand), so the same f32 moment takes the same code; the oracle
        blends the moments in the backend's precision and rounds to f32
        only to code them, and a moment whose last bits differ takes the
        neighbouring level when it crosses a level's value or the dither's
        threshold (instruction.h)."""
        np = self.np
        ref = ref.view(np.uint8).view(got.dtype)
        if ref.shape != got.shape:
            self._mismatch(f"{label} #{index} {name} @{off}: {got.size} codes "
                           f"vs {ref.size}")
            return
        self.compared += 1
        delta = np.abs(got.astype(np.int64) - ref.astype(np.int64))
        worst = int(delta.max()) if delta.size else 0
        stat = self.per_opcode.setdefault(name, new_stat(name))
        stat["extents"] += 1
        stat["code_extents"] = stat.get("code_extents", 0) + 1
        stat["codes_off_by_one"] = stat.get("codes_off_by_one", 0) + int(
            (delta == 1).sum())
        stat["codes"] = stat.get("codes", 0) + int(delta.size)
        if worst > 1:
            at = int(delta.argmax())
            self.failures.append(
                f"{label} #{index} {name} @{off}: a code differs by {worst} "
                f"levels (element {at}: here {int(got[at])}, "
                f"C++ {int(ref[at])})")

    def _integers(self, label, index, name, off, got, ref):
        """An integer output (the oracle wrote it typed: Memory.write_host)
        against the device's bytes: equal, element for element. No tolerance
        applies — as float32 bits a small integer is a denormal, under any
        absolute floor."""
        np = self.np
        ref = ref.view(np.uint8)
        if ref.size != got.nbytes:
            self._mismatch(f"{label} #{index} {name} @{off}: {got.nbytes} "
                           f"bytes of integers vs {ref.size}")
            return
        ref = ref.view(got.dtype)
        self.compared += 1
        stat = self.per_opcode.setdefault(name, new_stat(name))
        stat["extents"] += 1
        stat["integer_extents"] = stat.get("integer_extents", 0) + 1
        wrong = np.flatnonzero(got != ref)
        if wrong.size:
            at = int(wrong[0])
            self._mismatch(
                f"{label} #{index} {name} @{off}: {wrong.size} of {got.size} "
                f"integers differ (element {at}: here {int(got[at])}, "
                f"C++ {int(ref[at])})")

    def outside(self, label, before, after, trace):
        """N33 (CR2 #143): a byte the C++ backend changed outside every
        extent its validator declared written is a kernel writing where
        the bounds proof says it does not — a mismatch no tolerance
        excuses, and one the per-extent comparison could never see."""
        np = self.np
        a = np.frombuffer(before, np.uint8)
        b = np.frombuffer(after, np.uint8)
        if a.shape != b.shape:
            self._mismatch(f"{label}: the C++ arena came back {b.size} "
                           f"bytes, not {a.size}")
            return
        allowed = np.zeros(a.size, dtype=bool)
        for _, _, writes, _ in trace:
            for off, values in writes:
                allowed[off:off + values.nbytes] = True
        stray = np.flatnonzero((a != b) & ~allowed)
        if stray.size:
            self._mismatch(f"{label}: the C++ backend changed {stray.size} "
                           "byte(s) outside its declared write extents "
                           f"(first at byte {int(stray[0])})")

    def section(self, label, plan, section, ours, theirs):
        np = self.np
        if len(ours) != len(theirs):
            self._mismatch(f"{label}: {len(ours)} instructions here, "
                           f"{len(theirs)} in the C++ trace")
            return
        for (index, ins, mine), (_, opcode, cpp, relaxed) in zip(ours, theirs):
            name = site_of(ins)
            if ins.flags & FLAG_RELAXED:
                self.relaxed_flagged += 1
                self.relaxed_executed += relaxed
                site = self.per_opcode.setdefault(name, new_stat(name))
                # A relaxed attention site (v20) shares its name with the
                # eval program's exact instructions, so its count is seeded
                # here, the first time a relaxed one is compared.
                site["cpp_relaxed_executed"] = (
                    site.get("cpp_relaxed_executed", 0) + relaxed)
            mine_by_off = dict(mine)
            if sorted(mine_by_off) != sorted(off for off, _ in cpp):
                self._mismatch(
                    f"{label} #{index} {name}: writes {sorted(mine_by_off)} "
                    f"here, {sorted(off for off, _ in cpp)} in C++")
                continue
            for off, ref in cpp:
                got = mine_by_off[off]
                if got.dtype in (np.int8, np.uint8):
                    self._codes(label, index, name, off, got, ref)
                    continue
                if got.dtype.kind in "iu":
                    self._integers(label, index, name, off, got, ref)
                    continue
                if got.shape != ref.shape:
                    self._mismatch(f"{label} #{index} {name} @{off}: "
                                   f"{got.size} floats vs {ref.size}")
                    continue
                got, ref = self._mask(ins, got), self._mask(ins, ref)
                self.compared += 1
                both_nan = np.isnan(got) & np.isnan(ref)
                delta = np.where(both_nan, 0.0, np.abs(
                    got.astype(np.float64) - ref.astype(np.float64)))
                finite = ref[np.isfinite(ref)]
                scale = float(np.abs(finite).max()) if finite.size else 0.0
                bound = self.atol + self.rtol * scale
                worst = float(np.nanmax(delta)) if delta.size else 0.0
                if np.isnan(delta).any():
                    worst = float("inf")
                stat = self.per_opcode.setdefault(name, new_stat(name))
                stat["extents"] += 1
                stat["worst_ratio"] = max(stat["worst_ratio"], worst / bound)
                # The relative error itself, |delta| / scale — the unit a
                # certificate's site tolerance is stated in. worst_ratio *
                # rtol only bounds it from below (atol sits in the
                # denominator), so a verify against a certificate reads
                # this field (review F41).
                stat["worst_rel"] = max(
                    stat["worst_rel"],
                    worst / scale if scale > 0.0 else
                    (float("inf") if worst > 0.0 else 0.0))
                if not worst <= bound:
                    at = int(np.nanargmax(delta)) if worst != float(
                        "inf") else -1
                    self.failures.append(
                        f"{label} #{index} {name} @{off}: max |delta| "
                        f"{worst:.3e} > {bound:.3e} (element {at}: here "
                        f"{got[at]!r}, C++ {ref[at]!r})")


def cmd_diff(args):
    np = require_numpy()
    plan = Plan.load(args.plan)
    try:
        backend = make_backend(args.backend)
    except ImportError as e:
        raise PlanError(f"backend '{args.backend}' is unavailable: {e}")
    if getattr(args, "relaxed", False):
        backend.relaxed_gemms = True
    # The whole corpus feeds the diff, as before — except that a plan which
    # compiled its split is fed its training half, the records the device
    # trains on (the probe sees only the staged batches, never the file).
    corpus = (corpus_for_plan(np, plan, args.corpus, default=0.0)[0]
              if args.corpus else SyntheticCorpus(np, plan, args.seed))
    ex = Executor(plan, backend, args.source)
    probe = Probe(args.probe, args.plan, args.cpp_backend, args.threads,
                  args.source)
    differ = Differ(np, args.rtol, args.atol)

    def both(label, section, scalars):
        """The C++ side runs `section` first; this side replays it one
        instruction at a time from the C++ bytes (see the module docstring),
        so both arrive at the C++ arena for whatever runs next."""
        before = ex.mem.export()
        image, theirs = probe.trace(np, section, before, scalars)
        differ.outside(label, before, image, theirs)
        if len(theirs) != len(plan.sections[section]):
            differ._mismatch(f"{label}: the C++ trace holds "
                             f"{len(theirs)} instructions")
            ex.mem.adopt(image)
            return
        ours, writes = [], []
        ex.mem.recorder = lambda off, values: writes.append((off, values))

        def done(index, ins):
            ours.append((index, ins, list(writes)))
            del writes[:]
            for off, values in theirs[index][2]:
                ex.mem.stage(off, values.tobytes())
        ex.execute(section, scalars, done)
        ex.mem.recorder = None
        differ.section(label, plan, section, ours, theirs)
        ex.mem.adopt(image)

    try:
        for step in range(1, args.steps + 1):
            scalars = ex.step_scalars(step)
            for micro in range(plan.grad_accum):
                ex.stage(corpus.batch(plan))
                tag = f"step {step}" + (f".{micro}" if plan.grad_accum > 1
                                        else "")
                both(f"{tag} train", "train", scalars)
            if plan.sections["step"]:
                both(f"step {step} step", "step", scalars)
        if plan.sections["eval"]:
            ex.stage(corpus.batch(plan))
            both("eval", "eval", ex.step_scalars(args.steps))
        if plan.sections["merge"]:
            both("merge", "merge", ex.step_scalars(args.steps))
    finally:
        probe.close()

    used = {site_of(i) for s in plan.sections.values() for i in s}
    report = {
        "plan": args.plan, "plan_version": plan.version,
        # What the report is a measurement of: a certificate's verify
        # refuses a report of other plan bytes (review F42).
        "plan_sha256": sha256_file(args.plan),
        "plan_hash": f"{plan.plan_hash:016x}",
        "relaxed_modelled": bool(getattr(backend, "relaxed_gemms",
                                         False)),
        "frontier_backend": backend.name, "frontier_device": backend.device,
        "cpp_backend": args.cpp_backend, "steps": args.steps,
        "rtol": args.rtol, "atol": args.atol,
        "extents_compared": differ.compared,
        "opcodes": {k: differ.per_opcode.get(k, new_stat(k))
                    for k in sorted(used)},
        "failures": differ.failures, "agrees": not differ.failures,
        # The structural failures alone: a certificate's verify holds a
        # certified site to its own tolerance, not the diff's.
        "mismatches": differ.mismatches,
        # The relaxed GEMMs compared, and how many of them the C++ backend
        # ran on a relaxed kernel (review F42): a verify refuses a zero,
        # since an exact C++ arm measures f32 round-off, not the site.
        "relaxed_instructions": differ.relaxed_flagged,
        "cpp_relaxed_executed": differ.relaxed_executed,
    }
    for name, stat in report["opcodes"].items():
        print(f"frontier_exec: {name:<18} {stat['extents']:>5} extent(s), "
              f"worst |delta|/bound {stat['worst_ratio']:.3g}")
    if differ.relaxed_flagged:
        print(f"frontier_exec: the C++ {args.cpp_backend} backend ran "
              f"{differ.relaxed_executed} of {differ.relaxed_flagged} relaxed "
              "instruction(s) on a relaxed kernel"
              + ("" if differ.relaxed_executed else
                 " — this report measures the exact kernels, not the "
                 "certified sites"))
    for line in differ.failures[:40]:
        print(f"frontier_exec: DISAGREE {line}")
    verdict = ("agrees with" if report["agrees"] else
               f"DISAGREES ({len(differ.failures)}) with")
    print(f"frontier_exec: {backend.name} {verdict} the C++ {args.cpp_backend}"
          f" backend on {differ.compared} extent(s) over {args.steps} step(s)")
    write_report(args.report, report)
    return 0 if report["agrees"] else 1


# --- run: a whole update, fed as the device feeds it ----------------------------


def cmd_run(args):
    np = require_numpy()
    plan = Plan.load(args.plan)
    try:
        backend = make_backend(args.backend)
    except ImportError as e:
        raise PlanError(f"backend '{args.backend}' is unavailable: {e}")
    if getattr(args, "relaxed", False):
        backend.relaxed_gemms = True
    corpus, val = corpus_for_plan(np, plan, args.corpus, args.val_fraction)
    if not args.no_shuffle:
        corpus.enable_shuffle(args.seed)
    ex = Executor(plan, backend, args.source)
    steps = args.steps or plan.default_steps
    ex.horizon = steps  # a fresh run anneals over its own length
    # UpdateEngine::Train's warmup rule (S4 #150): a horizon inside the
    # compiled warmup leaves the cosine phase no steps.
    if plan.lr_schedule == 1 and plan.warmup_steps and steps <= plan.warmup_steps:
        raise PlanError(f"the run's horizon ({steps} steps) does not exceed "
                        f"the plan's compiled warmup ({plan.warmup_steps} "
                        "steps): the run would end inside the ramp")
    report = {"plan": args.plan, "backend": backend.name,
              "device": backend.device, "steps": steps, "loss_curve": []}
    if val is not None and plan.sections["eval"]:
        report["val_initial_loss"] = ex.evaluate(val)
        print(f"frontier_exec: val loss {report['val_initial_loss']:.6f} "
              "(before)")
    for step in range(1, steps + 1):
        loss = ex.train_step(corpus)
        report["loss_curve"].append(loss)
        if not math.isfinite(loss):
            raise PlanError(f"loss became non-finite at step {step}")
        if args.log_every and (step - 1) % args.log_every == 0:
            print(f"frontier_exec: step {step}  loss {loss:.6f}")
    if val is not None and plan.sections["eval"]:
        report["val_final_loss"] = ex.evaluate(val)
        print(f"frontier_exec: val loss {report['val_final_loss']:.6f} "
              "(after)")
    write_report(args.report, report)
    return 0


# --- price: the ceiling --------------------------------------------------------


def median(values):
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def peak_rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def price_backend(np, plan, name, corpus_factory, lo, hi, repeats):
    """seeml-bench's steps-regression: time lo and hi steps, the slope is
    the per-step cost; medians over `repeats`. One warm-up step first (lazy
    kernels, the frozen-weight upload) — a fresh executor per timed run
    would re-pay it."""
    backend = make_backend(name)  # ImportError propagates: "unavailable"
    ex = Executor(plan, backend)
    corpus = corpus_factory()
    ex.train_step(corpus)
    slopes = []
    for _ in range(repeats):
        walls = []
        for steps in (lo, hi):
            ex.mem.sync()
            backend.sync()
            t0 = time.perf_counter()
            for _ in range(steps):
                loss = ex.train_step(corpus)
            ex.mem.sync()
            backend.sync()
            walls.append(time.perf_counter() - t0)
        slopes.append(1000.0 * (walls[1] - walls[0]) / (hi - lo))
    return backend, slopes, loss


def cell(plan, step_ms, slopes, peak_gflops):
    unit = "tokens_per_s" if plan.input_kind == 1 else "samples_per_s"
    rows = 1000.0 * plan.batch * plan.grad_accum / step_ms if step_ms else 0.0
    gflops = (plan.gemm_flops() * plan.grad_accum / (step_ms * 1e6)
              if step_ms else 0.0)
    out = {"step_ms": round(step_ms, 3), "rows_per_s": round(rows),
           unit: round(rows), "it_per_s": round(1000.0 / step_ms, 3)
           if step_ms else 0.0, "gemm_gflops": round(gflops, 1),
           "step_ms_min": round(min(slopes), 3),
           "step_ms_max": round(max(slopes), 3)}
    if peak_gflops:
        out["mfu"] = round(gflops / peak_gflops, 4)
    return out


def cmd_price(args):
    np = require_numpy()
    plan = Plan.load(args.plan)
    if args.steps_hi <= args.steps_lo:
        raise PlanError("--steps-hi must exceed --steps-lo")

    def corpus_factory():
        if args.corpus:
            return corpus_for_plan(np, plan, args.corpus, default=0.0)[0]
        return SyntheticCorpus(np, plan, args.seed)

    frontier = {}
    for name in args.backends.split(","):
        try:
            backend, slopes, loss = price_backend(
                np, plan, name, corpus_factory, args.steps_lo, args.steps_hi,
                args.repeats)
        except ImportError as e:
            frontier[name] = {"available": False, "reason": str(e)}
            print(f"frontier_exec: {name:<10} unavailable ({e})")
            continue
        entry = cell(plan, median(slopes), slopes, args.peak_gflops)
        entry.update(available=True, device=backend.device,
                     peak_rss_bytes=peak_rss_bytes(), last_loss=loss)
        frontier[name] = entry
        print(f"frontier_exec: {name:<10} {entry['step_ms']:>10.3f} ms/step "
              f"{entry['rows_per_s']:>9} rows/s "
              f"{entry['gemm_gflops']:>8.1f} GEMM GFLOP/s")

    cpp = {}
    if args.probe:
        ex = Executor(plan, make_backend("numpy32"))
        ex.stage(corpus_factory().batch(plan))
        for cpp_backend in args.cpp_backends.split(","):
            probe = Probe(args.probe, args.plan, cpp_backend, args.threads)
            try:
                scalars, image = ex.step_scalars(1), ex.mem.export()
                timing = probe.time("train", image, scalars, args.steps_hi)
                ms = timing["ms_median"] * plan.grad_accum
                # F42: which kernels the priced number priced — the relaxed
                # GEMMs the backend ran on a relaxed kernel, per step as `ms`
                # is (the probe counts over all its timed executions; every
                # execution runs the same instructions).
                def per_execution(t):
                    return t.get("relaxed_executions", 0) // max(
                        int(t.get("executions", 1)), 1)
                relaxed = per_execution(timing) * plan.grad_accum
                if plan.sections["step"]:
                    timing = probe.time("step", image, scalars, args.steps_hi)
                    ms += timing["ms_median"]
                    relaxed += per_execution(timing)
            except PlanError as e:
                cpp[cpp_backend] = {"available": False, "reason": str(e)}
                print(f"frontier_exec: c++/{cpp_backend:<6} unavailable ({e})")
                continue
            finally:
                probe.close()
            cpp[cpp_backend] = dict(cell(plan, ms, [ms], args.peak_gflops),
                                    available=True, relaxed_executions=relaxed)
            print(f"frontier_exec: c++/{cpp_backend:<6} {ms:>10.3f} ms/step "
                  f"{cpp[cpp_backend]['rows_per_s']:>9} rows/s "
                  f"{cpp[cpp_backend]['gemm_gflops']:>8.1f} GEMM GFLOP/s")
    ref = cpp.get("cpu", {})
    if ref.get("available"):
        for name, entry in frontier.items():
            if entry.get("available") and entry["step_ms"] > 0:
                entry["speedup_vs_cpp_cpu"] = round(
                    ref["step_ms"] / entry["step_ms"], 3)
                print(f"frontier_exec: {name} would buy "
                      f"{entry['speedup_vs_cpp_cpu']:.2f}x over the C++ CPU "
                      "backend on this plan")
    write_report(args.report, {
        "schema": 1, "plan": args.plan, "plan_version": plan.version,
        "batch_rows": plan.batch, "grad_accum_steps": plan.grad_accum,
        "gemm_flops_per_step": plan.gemm_flops() * plan.grad_accum,
        "config": {"steps_lo": args.steps_lo, "steps_hi": args.steps_hi,
                   "repeats": args.repeats, "peak_gflops": args.peak_gflops,
                   "corpus": args.corpus or "synthetic"},
        "frontier": frontier, "cpp": cpp})
    return 0


# --- info ------------------------------------------------------------------------


def cmd_info(args):
    plan = Plan.load(args.plan)
    print(f"{args.plan}: SEEU v{plan.version}, arena {plan.arena_size} B "
          f"(persistent {plan.persistent_size} B), rodata {plan.rodata_size} "
          f"B, batch {plan.batch}"
          + (f" x {plan.grad_accum} micro-batches" if plan.grad_accum > 1
             else "")
          + (f", {plan.seq_len}-token records" if plan.input_kind else ""))
    print("sections: " + ", ".join(
        f"{name} {len(plan.sections[name])}" for name in SECTIONS)
          + (f"; {plan.relaxed_instructions} relaxed instruction(s), "
             f"{plan.relaxed_gemms} of them GEMMs (v18 / v20: a certified "
             "kernel may run them)" if plan.relaxed_instructions else ""))
    print(f"GEMM FLOPs per optimizer step: "
          f"{plan.gemm_flops() * plan.grad_accum:,}")
    for name, where in sorted(plan.histogram().items()):
        print(f"  {name:<18} " + "  ".join(f"{s}={n}"
                                           for s, n in where.items()))
    return 0


def write_report(path, report):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def sha256_file(path):
    """SHA-256 of a file, streamed: what a certificate and a diff report
    bind to (the plan's own 64-bit seal is an integrity check, not a
    collision-resistant identity)."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
    except OSError as e:
        raise PlanError(f"cannot read {path}: {e}")
    return digest.hexdigest()


def default_probe():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", "build", "seeml-plan-probe")


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="header, sections, opcode histogram")
    info.add_argument("plan")
    info.set_defaults(fn=cmd_info)

    def common(sp):
        sp.add_argument("plan")
        sp.add_argument("--corpus", metavar="SDS", default=None,
                        help="the corpus to stage; default: synthetic batches "
                             "of the plan's geometry")
        sp.add_argument("--seed", type=int, default=0,
                        help="the batches' seed: the corpus's shuffle, or the "
                             "synthetic data")
        sp.add_argument("--threads", type=int, default=None,
                        help="SEEML thread count for the C++ probe")
        sp.add_argument("--report", metavar="JSON", default=None,
                        help="a JSON report")
        sp.add_argument("--source", metavar="SMF", default=None,
                        help="the model the plan was compiled from — a v17 "
                             "plan's eval program reads its f32 weights, every "
                             "program of a v21 adapter-only plan")

        sp.add_argument("--relaxed", action="store_true",
                        help="model the relaxed GEMM family (v18): round each "
                             "kFlagRelaxed GEMM's activation input to bf16, "
                             "as the certified Metal kernels do; default: the "
                             "exact reference")
    diff = sub.add_parser("diff", help="compare every write against the "
                                       "C++ runtime")
    common(diff)
    diff.add_argument("--probe", default=default_probe(),
                      help="the seeml-plan-probe that runs the C++ side")
    diff.add_argument("--steps", type=int, default=2,
                      help="training steps compared")
    diff.add_argument("--backend", default="numpy",
                      help="this side's arithmetic: " + ", ".join(BACKENDS))
    diff.add_argument("--cpp-backend", default="cpu",
                      choices=("cpu", "metal"),
                      help="the C++ backend compared against")
    diff.add_argument("--rtol", type=float, default=1e-5,
                      help="a write's relative tolerance")
    diff.add_argument("--atol", type=float, default=1e-7,
                      help="a write's absolute tolerance")
    diff.set_defaults(fn=cmd_diff)

    run = sub.add_parser("run", help="train a plan as the device would")
    common(run)
    run.add_argument("--steps", type=int, default=0,
                     help="optimizer steps (default: the plan's)")
    run.add_argument("--backend", default="numpy",
                     help="the arithmetic: " + ", ".join(BACKENDS))
    run.add_argument("--val-fraction", type=float, default=None,
                     help="held out by position (default 0.1); refused for "
                          "a plan that compiled its split")
    run.add_argument("--no-shuffle", action="store_true",
                     help="serve the records in the file's order")
    run.add_argument("--log-every", type=int, default=100,
                     help="steps between printed losses (0: none)")
    run.set_defaults(fn=cmd_run)

    price = sub.add_parser("price", help="what would AMX / the GPU buy?")
    common(price)
    price.add_argument("--backends", default="torch,mlx",
                       help="the backends to time, comma-separated")
    price.add_argument("--probe", default=None,
                       help="seeml-plan-probe, for the C++ numbers")
    price.add_argument("--cpp-backends", default="cpu",
                       help="the C++ backends to time through the probe, "
                            "comma-separated")
    price.add_argument("--steps-lo", type=int, default=5,
                       help="the shorter timed run's steps")
    price.add_argument("--steps-hi", type=int, default=20,
                       help="the longer run's steps; the slope between the "
                            "two is a step")
    price.add_argument("--repeats", type=int, default=3,
                       help="lo / hi pairs timed a backend")
    price.add_argument("--peak-gflops", type=float, default=0.0,
                       help="the device's peak, for each row's share of it "
                            "(0: none)")
    price.set_defaults(fn=cmd_price)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "run" and not args.corpus:
        print("frontier_exec: ERROR run needs --corpus", file=sys.stderr)
        return 2
    try:
        return args.fn(args)
    except PlanError as e:
        print(f"frontier_exec: ERROR {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
