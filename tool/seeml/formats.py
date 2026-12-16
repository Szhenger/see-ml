"""Every byte layout and constant the Python plane shares with the C++ core.

The build-host tools read and write four containers the C++ side owns — SMF
models, SDS corpora, SEEU plans, SEKP checkpoints — plus the probe's trace
file. Before this module each script kept its own copy of whichever magics
and struct strings it needed, and nothing but review held them to the
headers. Now there is one Python statement of the seam, and it is checked
by machine: `seeml-abi` prints the same facts from the C++ headers
(sizeof/offsetof, the enums, the version constants), the result is committed
as `abi.json` beside this file, CI regenerates it and fails on a diff, and
test/tool/formats_test.py holds every name below to that manifest.

So a format change is a three-step edit that cannot be half done: the C++
header, this file, and `build/seeml-abi > tool/seeml/abi.json`.

Standard library only — this is the floor of the dependency tiers.
"""

import json
import os
import struct
from typing import Any, Dict, List, Sequence, Tuple

ABI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "abi.json")


def load_abi(path: str = ABI_PATH) -> Dict[str, Any]:
    """The committed C++ manifest (what `seeml-abi` printed)."""
    with open(path, "r", encoding="utf-8") as f:
        manifest: Dict[str, Any] = json.load(f)
    return manifest


class Layout:
    """A packed little-endian record: field names bound to a struct string.

    `fields` is a sequence of (name, code) pairs where `code` is a struct
    format fragment (e.g. "I", "Q", "f", "4Q"). Offsets and sizes fall out of
    the codes, so the same declaration both packs bytes and is comparable,
    field by field, with the C++ offsetof table.
    """

    def __init__(self, name: str, fields: Sequence[Tuple[str, str]]) -> None:
        self.name = name
        self.names = tuple(n for n, _ in fields)
        self.codes = tuple(c for _, c in fields)
        self.struct = struct.Struct("<" + "".join(self.codes))
        self.size = self.struct.size
        self.offsets: Dict[str, int] = {}
        self.sizes: Dict[str, int] = {}
        pos = 0
        for n, c in fields:
            width = struct.calcsize("<" + c)
            self.offsets[n], self.sizes[n] = pos, width
            pos += width
        assert pos == self.size, name  # "<" never pads

    def unpack_from(self, raw: Any, offset: int = 0) -> Tuple[Any, ...]:
        return self.struct.unpack_from(raw, offset)

    def pack(self, *values: Any) -> bytes:
        return self.struct.pack(*values)

    def table(self) -> List[Tuple[str, int, int]]:
        """[(name, offset, size)] — the shape `seeml-abi` prints."""
        return [(n, self.offsets[n], self.sizes[n]) for n in self.names]


# --- SMF: the model container (source/language/model_format.h) ---------------

SMF_MAGIC = 0x31464D53  # "SMF1"
SMF_VERSION = 7         # v7: the tokenizer section (offset, size after seq_len)
SMF_MIN_VERSION = 1
SMF_DEFAULT_ROPE_BASE = 10000.0  # what attr1 == 0 means on a Rope op
SMF_DEFAULT_NORM_EPS = 1e-5  # what attr2 == 0 means on a LayerNorm / RmsNorm
SMF_OP_KINDS = {
    "matmul": 0, "add_bias": 1, "relu": 2, "gelu": 3, "silu": 4, "mul": 5,
    "layer_norm": 6, "add": 7, "rms_norm": 8, "rope": 9, "attention": 10,
    "embedding": 11,
}
SMF_PREAMBLE = Layout("SmfPreamble", [
    ("magic", "I"), ("version", "I"), ("tensor_count", "I"),
    ("op_count", "I")])

# --- SDS: the corpus container (runtime/pipeline/dataset.h) --------------------

SDS_MAGIC = 0x31534453  # "SDS1"
SDS_VERSION = 4         # v4: a sparse teacher per position (soft labels)
SDS_MIN_VERSION = 1
SDS_LABEL_KIND_MAX = 2  # 0 none, 1 class index (i32), 2 float vector
SDS_HEADER = Layout("SdsHeader", [
    ("magic", "I"), ("version", "I"), ("num_samples", "Q"),
    ("input_dim", "Q"), ("label_kind", "I"), ("input_kind", "I"),
    ("label_dim", "Q")])
SDS_HEADER_BYTES = SDS_HEADER.size  # v1 / v2
# v3 appends: the tokenizer identity the records were encoded by, flags
# (bit 0 = every token record carries a u8 mask[S], padded to 4 bytes,
# naming the positions the loss counts), two reserved words that must be 0.
SDS_HEADER_V3_TAIL = Layout("SdsHeaderV3Tail", [
    ("tokenizer_hash", "Q"), ("flags", "I"), ("reserved0", "I"),
    ("reserved1", "Q")])
SDS_HEADER_BYTES_V3 = SDS_HEADER.size + SDS_HEADER_V3_TAIL.size
SDS_FLAG_MASKED = 1
# v4 (context distillation): every token record carries the teacher's
# next-token distribution per position — k ids, their probabilities and the
# rest mass — after its tokens; the v3 tail's reserved words become soft_k
# (reserved0) and the temperature's f32 bits (reserved1, high half zero).
SDS_FLAG_SOFT_LABELS = 2
SDS_SOFT_K_MAX = 256


def sds_header_bytes(version: int) -> int:
    """The header length of an SDS file of `version` (v3 grew it)."""
    return SDS_HEADER_BYTES_V3 if version >= 3 else SDS_HEADER_BYTES


def sds_mask_bytes(seq_len: int) -> int:
    """Bytes of a masked token record's u8 mask[S], padded to 4."""
    return (seq_len + 3) & ~3


def sds_soft_bytes(seq_len: int, k: int) -> int:
    """Bytes of a soft record's teacher block: i32 ids[S*k], f32 probs[S*k],
    f32 rest[S] (SdsSoftBytes)."""
    return 8 * seq_len * k + 4 * seq_len

# --- SMTK: the SMF tokenizer section (source/tokenizer/tokenizer_format.h) ------

SMTK_MAGIC = 0x4B544D53  # "SMTK"
SMTK_VERSION = 1
SMTK_KINDS = {"byte_level_bpe": 1}
SMTK_PRE_TOKENIZERS = {"gpt2": 1, "digits_then_gpt2": 2}
SMTK_FLAGS = {"add_prefix_space": 1, "nfc": 2}
# The fixed head before the chat template: 8 u32, 4 i32, the template length.
SMTK_HEAD = Layout("SmtkHead", [
    ("magic", "I"), ("version", "I"), ("kind", "I"), ("pre_tokenizer", "I"),
    ("flags", "I"), ("vocab_size", "I"), ("num_merges", "I"),
    ("num_special", "I"), ("eos_id", "i"), ("bos_id", "i"), ("unk_id", "i"),
    ("pad_id", "i"), ("chat_template_len", "I")])

# --- SEEU: the update plan (source/plan/schema.h, instruction.h) -------------

SEEU_MAGIC = 0x55454553  # "SEEU"
SEEU_VERSION = 28
SEEU_GLOBAL_CLIP_VERSION = 24  # kSqNormAccum, kClipGlobal (#190)
SEEU_SEGMENT_MASK_VERSION = 25  # kSegmentStarts, kAttnFwdSeg (#191)
SEEU_TILED_SEGMENT_MASK_VERSION = 26  # kAttnFwdTiledSeg (#191 step 2)
SEEU_INT8_MOMENTS_VERSION = 27  # kAdamW8Step, the quantized ledger line (#192)
SEEU_CTX_KL_VERSION = 28  # kCtxKlFwd/Bwd over the staged sparse teacher
LABEL_KIND_SOFT_TEACHER = 3  # the label slot is the soft teacher block
CTX_KL_MAX_K = 256           # the widest top-k a ctx-kl instruction carries
# 8-bit moments (source/plan/instruction.h, plan v27): the block, the floor,
# the level tables as f32 bits (m and v share them) and the dither's integer
# hash, held to the manifest's.
MOMENT_BLOCK = 256
MOMENT_SCALE_FLOOR_BITS = 0x17800000  # 2^-80
MOMENT_M_MAX_LEVEL = 126
MOMENT_V_MAX_LEVEL = 254
MOMENT_LEVEL_BITS = (0x3f800000, 0x3f6ac0c7, 0x3f5744fd, 0x3f45672a,
                     0x3f3504f3, 0x3f25fed7, 0x3f1837f0, 0x3f0b95c2)
MOMENT_THRESHOLD_BITS = (0x3ff5257d, 0x3fe0ccdf, 0x3fce248c, 0x3fbd08a4,
                         0x3fad583f, 0x3f9ef532, 0x3f91c3d3, 0x3f85aac3)
MOMENT_DITHER_M = 0x9E3779B9  # the m stream's constant
MOMENT_DITHER_V = 0x85EBCA6B  # the v stream's
MOMENT_MIX = (0x7FEB352D, 0x846CA68B)  # MomentMix's two multipliers
MOMENT_DITHER_BITS = 24
SEEU_DATA_CONTRACT_VERSION = 22  # the header grew to 320 bytes: the data contract
# PlanHeader.data_flags (v22).
DATA_FLAG_MASKED_LOSS = 1
DATA_FLAG_CORPUS_PINNED = 2
DATA_FLAG_SPLIT = 4
DATA_FLAG_METADATA = 8   # v23: the plan carries a metadata section
DATA_FLAGS_MASK = 15
# The metadata section (v23, source/plan/metadata.h): the identity
# manifest's remaining words and the reduction-order ledger, at the first
# 64-aligned byte after the emit table.
SEEU_METADATA_VERSION = 23
PLAN_METADATA_MAGIC = 0x4D454553  # "SEEM"
PLAN_METADATA_FORMAT = 1
LEDGER_MAX_ENTRIES = 64
EXPORT_REPORT_PRESENT = 1
EXPORT_TOKENIZER_PARITY = 2
EXPORT_LOGITS_PARITY = 4
LEDGER_EXACT = 0
LEDGER_REORDERED = 1
LEDGER_QUANTIZED = 2  # v27: state stored narrower (#192)
SEEU_OLDEST_READABLE = 4
RODATA_BIT = 1 << 63
# v17: the source model file (E12), the eval program only; v21: every
# program (an adapter-only plan's frozen weights, F6 #134).
SOURCE_BIT = 1 << 62
NULL_REF = (1 << 64) - 1
RODATA_ALIGNMENT = 16384  # where the compiler puts rodata (a 16 KiB page)
# What the load contract proves of the rodata offset (CR2 #143 N05): any
# plan the device accepts, laid out by the compiler or not.
RODATA_OFFSET_ALIGNMENT = 16
GEMM_PANEL_FLOATS = 8192
# The most micro-batches one optimizer step may accumulate (#223): the load
# contract refuses a header above it, and the recipe's grad_accum field
# holds the same maximum.
MAX_GRAD_ACCUM_STEPS = 65536

PLAN_HEADER = Layout("PlanHeader", [
    ("magic", "I"), ("version", "I"),
    ("arena_size", "Q"), ("persistent_size", "Q"),
    ("input_ref", "Q"), ("input_floats", "Q"),
    ("label_ref", "Q"), ("label_bytes", "Q"),
    ("label_kind", "I"), ("optimizer_kind", "I"),
    ("loss_ref", "Q"),
    ("train_instr_offset", "Q"), ("train_instr_count", "Q"),
    ("merge_instr_offset", "Q"), ("merge_instr_count", "Q"),
    ("rodata_offset", "Q"), ("rodata_size", "Q"),
    ("persist_init_offset", "Q"), ("persist_init_size", "Q"),
    ("emit_table_offset", "Q"), ("emit_count", "Q"),
    ("lr", "f"), ("beta1", "f"), ("beta2", "f"), ("eps", "f"),
    ("weight_decay", "f"),
    ("gemm_tile_k", "I"),
    ("batch", "Q"), ("default_steps", "Q"),
    ("eval_instr_offset", "Q"), ("eval_instr_count", "Q"),
    ("source_model_hash", "Q"), ("plan_hash", "Q"),
    ("lr_schedule", "I"), ("gemm_tile_n", "I"),
    ("warmup_steps", "Q"),
    ("min_lr_factor", "f"), ("clip_norm", "f"),
    ("input_kind", "I"), ("grad_accum_steps", "I"),
    ("seq_len", "Q"),
    ("step_instr_offset", "Q"), ("step_instr_count", "Q"),
    # v22: the data contract (zero below v22).
    ("tokenizer_hash", "Q"), ("corpus_hash", "Q"), ("split_seed", "Q"),
    ("val_split_hash", "Q"), ("val_frac_bits", "I"), ("data_flags", "I")])

# `imm` is an opcode-defined immediate — the normalization forwards'
# epsilon bits (v16), the three f32 GEMMs' alpha bits (v19; 0 = 1.0), zero
# elsewhere; `in`/`out` are operand words.
INSTRUCTION = Layout("UpdateInstruction", [
    ("opcode", "H"), ("flags", "H"), ("imm", "I"), ("in", "4Q"),
    ("out", "3Q")])
EMIT_ENTRY = Layout("EmitEntry", [
    ("smf_data_offset", "Q"), ("byte_size", "Q"), ("arena_offset", "Q")])

# Opcode -> the name seeml-seeu-dump prints (source/plan/opcode_names.h).
OPCODES = {
    0: "nop", 1: "gemm.nn", 2: "gemm.nt", 3: "gemm.tn", 4: "gemm.acc_nn",
    5: "add.ew", 6: "add.bias", 7: "relu.fwd", 8: "relu.bwd", 9: "scale",
    10: "reduce.rows", 11: "softmax_xent.fwd", 12: "softmax_xent.bwd",
    13: "mse.fwd", 14: "mse.bwd", 15: "kl_distill.fwd", 16: "kl_distill.bwd",
    17: "sgd.step", 18: "adamw.step", 19: "fill", 20: "copy", 21: "mul.ew",
    22: "gelu.fwd", 23: "gelu.bwd", 24: "silu.fwd", 25: "silu.bwd",
    26: "layer_norm.fwd", 27: "layer_norm.bwd", 28: "clip.norm",
    29: "gemm.nn.q8", 30: "gemm.nt.q8", 31: "rms_norm.fwd",
    32: "rms_norm.bwd", 33: "rope.fwd", 34: "rope.bwd", 35: "attn.fwd",
    36: "attn.dp", 37: "attn.dv", 38: "softmax_rows.bwd", 39: "attn.dq",
    40: "attn.dk", 41: "embed.fwd", 42: "accumulate", 43: "gemm.nn.bf16",
    44: "gemm.nt.bf16", 45: "rope.table", 46: "fused.map",
    47: "attn.fwd.tiled", 48: "attn.dq.tiled", 49: "attn.dk.tiled",
    50: "attn.dv.tiled", 51: "softmax_xent_masked.fwd",
    52: "softmax_xent_masked.bwd", 53: "sqnorm.accum", 54: "clip.global",
    55: "segment.starts", 56: "attn.fwd.seg", 57: "attn.fwd.tiled.seg",
    58: "adamw8.step", 59: "ctx_kl.fwd", 60: "ctx_kl.bwd",
}
# The tiled family's stats row: [row max, 1/denominator, delta, start] —
# the fourth float is the row's document start since v26 (0 unmasked).
ATTN_STATS_WIDTH = 4
ATTN_STATS_START = 3

# Instruction flags on the GEMM family: the fused epilogue.
FLAG_EPILOGUE_BIAS = 1
FLAG_EPILOGUE_ACT_SHIFT = 1
FLAG_EPILOGUE_ACT_MASK = 6
# The f32 GEMMs (v14): C = D + A@B, D's ref in in[3]; excludes the epilogue.
FLAG_GEMM_ADDEND = 8
# The int8 GEMMs (v17): in[3] is a rodata ref to per-output-column scales.
FLAG_Q8_COL_SCALE = 16
# The frozen-weight GEMMs (v18) and the tiled attention family (v20): the
# backend may run a certified relaxed kernel (bf16-rounded activations
# against the exact stored weight; the attention blocks' products on matrix
# tiles in another f32 summation order).
FLAG_RELAXED = 32
RELAXED_GEMM_OPCODES = (1, 2, 29, 30, 43, 44)
RELAXED_ATTENTION_OPCODES = (47, 48, 49, 50)

# CR1 #142: the distillation temperature (the KL words' low half) is a
# finite f32 within these bounds — the validator's, the compiler's and the
# CLI's; the manifest carries them as f32 bits and the check below holds
# these to them exactly.
KL_TEMPERATURE_MIN = 1e-3
KL_TEMPERATURE_MAX = 1e3


def f32_bits(value: float) -> int:
    """The IEEE-754 single-precision bits of `value` (rounded to f32)."""
    bits: int = struct.unpack("<I", struct.pack("<f", value))[0]
    return bits


def relaxed_gemm_count(source: Any) -> int:
    """Instructions of the train and step programs carrying FLAG_RELAXED —
    the relaxed GEMMs (v18) and the relaxed tiled attention instructions
    (v20) together; a plan with any needs a numerics certificate to be
    packaged. See relaxed_opcodes."""
    return len(relaxed_opcodes(source))


def relaxed_opcodes(source: Any) -> List[int]:
    """The opcodes of the train and step programs' instructions carrying
    FLAG_RELAXED, in program order. `source` is the plan's bytes or an open
    binary file; standard library only, for tool/pack_update.py and
    certify_numerics.py verify on the build host's tier-0 interpreter.
    Anything that is not a well-formed plan yields none: the runtime's
    validator, not this reader, is the judge of a malformed file."""
    if hasattr(source, "read"):
        source.seek(0, 2)
        total = source.tell()
        source.seek(0)
        head = source.read(PLAN_HEADER.size)

        def section(off: int, n: int) -> bytes:
            source.seek(off)
            return bytes(source.read(n * INSTRUCTION.size))
    else:
        total = len(source)
        head = bytes(source[:PLAN_HEADER.size])

        def section(off: int, n: int) -> bytes:
            return bytes(source[off:off + n * INSTRUCTION.size])
    if len(head) < PLAN_HEADER.size:
        return []
    header = dict(zip(PLAN_HEADER.names, PLAN_HEADER.unpack_from(head, 0)))
    if (header["magic"] != SEEU_MAGIC or header["version"] < 18
            or header["version"] > SEEU_VERSION):
        return []
    flags_at = INSTRUCTION.offsets["flags"]
    opcode_at = INSTRUCTION.offsets["opcode"]
    found: List[int] = []
    for name in ("train", "step"):
        off, n = header[f"{name}_instr_offset"], header[f"{name}_instr_count"]
        if n == 0:
            continue
        if off > total or n > total // INSTRUCTION.size or \
                off + n * INSTRUCTION.size > total:
            return []
        body = section(off, n)
        for i in range(n):
            at = i * INSTRUCTION.size
            flags = int.from_bytes(body[at + flags_at:at + flags_at + 2],
                                   "little")
            if flags & FLAG_RELAXED:
                found.append(int.from_bytes(
                    body[at + opcode_at:at + opcode_at + 2], "little"))
    return found


# kFusedMap micro-program: one byte per stage, packed into an operand word.
FUSED_STAGES = {"end": 0, "add": 1, "mul": 2, "scale": 3, "relu": 4,
                "gelu": 5, "silu": 6}
FUSED_KIND_MASK = 15
FUSED_ARG_SHIFT = 4
FUSED_ARG_MASK = 3
FUSED_RUN_IS_RIGHT = 128
FUSED_MAX_STAGES = 4

# --- SEKP: the checkpoint (runtime/storage/checkpoint_format.h) ------------

SEKP_MAGIC = 0x504B4553  # "SEKP"
SEKP_VERSION = 6         # v6: the header hash, corpus / split / backend
SEKP_OLDEST_READABLE = 6  # binding, train-loss windows; v3-v5 are refused
SEKP_HEADER_BYTES = 240  # CkptHeader + the v4, v5 and v6 tails
SEKP_WINDOW_MAX = 20
SEKP_BACKENDS = {"unstated": 0, "cpu": 1, "metal": 2}
CKPT_HEADER = Layout("CkptHeader", [
    ("magic", "I"), ("version", "I"), ("plan_hash", "Q"), ("step", "Q"),
    ("persistent_size", "Q"), ("payload_hash", "Q")])
CKPT_HEADER_V4_TAIL = Layout("CkptHeaderV4Tail", [("horizon_steps", "Q")])
CKPT_HEADER_V5_TAIL = Layout("CkptHeaderV5Tail", [
    ("shuffle_origin", "Q"), ("train_samples", "Q"), ("val_samples", "Q"),
    ("best_step", "Q"), ("best_payload_hash", "Q"), ("flags", "I"),
    ("val_initial_loss_bits", "I"), ("val_initial_accuracy_bits", "I"),
    ("best_loss_bits", "I"), ("best_accuracy_bits", "I"),
    ("stale_evals", "I")])
CKPT_HAS_VAL_INITIAL = 1
CKPT_HAS_ACCURACY = 2
CKPT_HAS_BEST_PAYLOAD = 4
CKPT_HAS_BEST = 8
# CR4 #145 F71: the run binding is live (before this bit every v5 file read
# as bound; a v5 file written before it reads as unbound).
CKPT_HAS_BINDING = 16
CKPT_HAS_WINDOWS = 32  # v6: the train-loss windows are live
# v6 (CR4 #221). header_hash is ContentHash64 over the 240 header bytes with
# the field itself zero; first_window_sum_bits is an f64, the ring f32 bits.
CKPT_HEADER_V6_TAIL = Layout("CkptHeaderV6Tail", [
    ("corpus_hash", "Q"), ("split_hash", "Q"), ("window_count", "Q"),
    ("first_window_sum_bits", "Q"), ("backend", "I"), ("window", "I"),
    ("last_losses_bits", "20I"), ("header_hash", "Q")])

# --- The probe trace (tool/probe_trace.h) -------------------------------------

PROBE_TRACE_MAGIC = 0x54504553  # "SEPT"
PROBE_TRACE_VERSION = 2
PROBE_TRACE_PREAMBLE = struct.Struct("<IIQ")  # magic, version, instructions
# index, opcode, extents, relaxed (v2: relaxed-kernel executions, 0 or 1 —
# review F42, so a diff can say whether the C++ arm ran the certified kernel)
PROBE_TRACE_RECORD = struct.Struct("<IHHI")
PROBE_TRACE_EXTENT = struct.Struct("<QQ")     # arena offset, bytes

PLAN_METADATA = Layout("PlanMetadata", [
    ("magic", "I"), ("format", "I"), ("bytes", "Q"), ("recipe_hash", "Q"),
    ("export_report_hash", "Q"), ("export_flags", "I"),
    ("logits_parity_max_delta", "f"), ("tokenizer_parity_ids", "Q"),
    ("ledger_count", "I"), ("reserved0", "I"), ("reserved1", "Q")])
LEDGER_ENTRY = Layout("LedgerEntry", [
    ("pass", "32s"), ("arithmetic", "I"), ("instructions", "I"),
    ("why", "56s")])


def plan_metadata_offset(emit_table_offset: int, emit_count: int) -> int:
    """PlanMetadataOffset: the first 64-aligned byte after the emit table."""
    return (emit_table_offset + emit_count * EMIT_ENTRY.size + 63) & ~63


STRUCTS = {
    "seeu": (PLAN_HEADER, INSTRUCTION, EMIT_ENTRY, PLAN_METADATA,
             LEDGER_ENTRY),
    "sekp": (CKPT_HEADER, CKPT_HEADER_V4_TAIL, CKPT_HEADER_V5_TAIL,
             CKPT_HEADER_V6_TAIL),
}


def check_against(abi: Dict[str, Any]) -> List[str]:
    """Every disagreement between this module and a `seeml-abi` manifest, as
    a list of sentences; empty means the two planes describe one seam."""
    bad: List[str] = []

    def same(what: str, mine: Any, theirs: Any) -> None:
        if mine != theirs:
            bad.append(f"{what}: Python says {mine!r}, C++ says {theirs!r}")

    smf, sds, seeu, sekp = abi["smf"], abi["sds"], abi["seeu"], abi["sekp"]
    same("smf.magic", SMF_MAGIC, smf["magic"])
    same("smf.version", SMF_VERSION, smf["version"])
    same("smf.min_version", SMF_MIN_VERSION, smf["min_version"])
    same("smf.default_rope_base", SMF_DEFAULT_ROPE_BASE,
         float(smf["default_rope_base"]))
    same("smf.op_kinds", SMF_OP_KINDS, smf["op_kinds"])
    same("sds.magic", SDS_MAGIC, sds["magic"])
    same("sds.version", SDS_VERSION, sds["version"])
    same("sds.min_version", SDS_MIN_VERSION, sds["min_version"])
    same("sds.header_bytes", SDS_HEADER_BYTES, sds["header_bytes"])
    same("sds.header_bytes_v3", SDS_HEADER_BYTES_V3, sds["header_bytes_v3"])
    same("sds.flag_masked", SDS_FLAG_MASKED, sds["flag_masked"])
    same("sds.label_kind_max", SDS_LABEL_KIND_MAX, sds["label_kind_max"])
    same("sds.flag_soft_labels", SDS_FLAG_SOFT_LABELS,
         sds.get("flag_soft_labels"))
    same("sds.soft_k_max", SDS_SOFT_K_MAX, sds.get("soft_k_max"))
    smtk = abi.get("smtk")
    if smtk is None:
        bad.append("smtk: not in the manifest")
    else:
        same("smtk.magic", SMTK_MAGIC, smtk["magic"])
        same("smtk.version", SMTK_VERSION, smtk["version"])
        same("smtk.head_bytes", SMTK_HEAD.size, smtk["head_bytes"])
        same("smtk.kinds", SMTK_KINDS, smtk["kinds"])
        same("smtk.pre_tokenizers", SMTK_PRE_TOKENIZERS, smtk["pre_tokenizers"])
        same("smtk.flags", SMTK_FLAGS, smtk["flags"])
    same("seeu.magic", SEEU_MAGIC, seeu["magic"])
    same("seeu.version", SEEU_VERSION, seeu["version"])
    same("seeu.oldest_readable", SEEU_OLDEST_READABLE,
         seeu["oldest_readable"])
    same("seeu.rodata_bit", RODATA_BIT, 1 << seeu["rodata_bit"])
    same("seeu.source_bit", SOURCE_BIT, 1 << seeu["source_bit"])
    same("seeu.rodata_alignment", RODATA_ALIGNMENT, seeu["rodata_alignment"])
    same("seeu.rodata_offset_alignment", RODATA_OFFSET_ALIGNMENT,
         seeu["rodata_offset_alignment"])
    same("seeu.gemm_panel_floats", GEMM_PANEL_FLOATS,
         seeu["gemm_panel_floats"])
    same("seeu.max_grad_accum_steps", MAX_GRAD_ACCUM_STEPS,
         seeu.get("max_grad_accum_steps"))
    same("seeu.ctx_kl", {"version": SEEU_CTX_KL_VERSION,
                         "label_kind": LABEL_KIND_SOFT_TEACHER,
                         "max_k": CTX_KL_MAX_K}, seeu.get("ctx_kl"))
    same("seeu.opcodes", {n: k for k, n in OPCODES.items()}, seeu["opcodes"])
    same("seeu.data_flags", {"masked_loss": DATA_FLAG_MASKED_LOSS,
                             "corpus_pinned": DATA_FLAG_CORPUS_PINNED,
                             "split": DATA_FLAG_SPLIT,
                             "metadata": DATA_FLAG_METADATA},
         seeu.get("data_flags"))
    same("seeu.metadata",
         {"magic": PLAN_METADATA_MAGIC, "format": PLAN_METADATA_FORMAT,
          "version": SEEU_METADATA_VERSION, "ledger_max": LEDGER_MAX_ENTRIES,
          "export_flags": {"report": EXPORT_REPORT_PRESENT,
                           "tokenizer_parity": EXPORT_TOKENIZER_PARITY,
                           "logits_parity": EXPORT_LOGITS_PARITY},
          "arithmetic": {"exact": LEDGER_EXACT, "reordered": LEDGER_REORDERED,
                         "quantized": LEDGER_QUANTIZED}},
         seeu.get("metadata"))
    same("seeu.moments",
         {"version": SEEU_INT8_MOMENTS_VERSION, "block": MOMENT_BLOCK,
          "scale_floor_bits": MOMENT_SCALE_FLOOR_BITS,
          "m_max_level": MOMENT_M_MAX_LEVEL,
          "v_max_level": MOMENT_V_MAX_LEVEL,
          "level_bits": list(MOMENT_LEVEL_BITS),
          "threshold_bits": list(MOMENT_THRESHOLD_BITS),
          "dither": {"m": MOMENT_DITHER_M, "v": MOMENT_DITHER_V,
                     "mix": list(MOMENT_MIX), "bits": MOMENT_DITHER_BITS}},
         seeu.get("moments"))
    same("seeu.flags", {"epilogue_bias": FLAG_EPILOGUE_BIAS,
                        "epilogue_act_shift": FLAG_EPILOGUE_ACT_SHIFT,
                        "epilogue_act_mask": FLAG_EPILOGUE_ACT_MASK,
                        "gemm_addend": FLAG_GEMM_ADDEND,
                        "q8_col_scale": FLAG_Q8_COL_SCALE,
                        "relaxed": FLAG_RELAXED},
         seeu["flags"])
    same("seeu.kl_temperature_bits",
         {"min": f32_bits(KL_TEMPERATURE_MIN),
          "max": f32_bits(KL_TEMPERATURE_MAX)},
         seeu["kl_temperature_bits"])
    same("seeu.fused_stages", FUSED_STAGES, seeu["fused_stages"])
    same("seeu.fused_stage", {"kind_mask": FUSED_KIND_MASK,
                              "arg_shift": FUSED_ARG_SHIFT,
                              "arg_mask": FUSED_ARG_MASK,
                              "run_is_right": FUSED_RUN_IS_RIGHT,
                              "max_stages": FUSED_MAX_STAGES},
         seeu["fused_stage"])
    same("sekp.magic", SEKP_MAGIC, sekp["magic"])
    same("sekp.version", SEKP_VERSION, sekp["version"])
    same("sekp.oldest_readable", SEKP_OLDEST_READABLE,
         sekp["oldest_readable"])
    same("sekp.flags", {"has_val_initial": CKPT_HAS_VAL_INITIAL,
                        "has_accuracy": CKPT_HAS_ACCURACY,
                        "has_best_payload": CKPT_HAS_BEST_PAYLOAD,
                        "has_best": CKPT_HAS_BEST,
                        "has_binding": CKPT_HAS_BINDING,
                        "has_windows": CKPT_HAS_WINDOWS}, sekp["flags"])
    same("sekp.header_bytes", SEKP_HEADER_BYTES, sekp["header_bytes"])
    same("sekp.header_bytes (the layouts)", SEKP_HEADER_BYTES,
         CKPT_HEADER.size + CKPT_HEADER_V4_TAIL.size +
         CKPT_HEADER_V5_TAIL.size + CKPT_HEADER_V6_TAIL.size)
    same("sekp.window_max", SEKP_WINDOW_MAX, sekp["window_max"])
    same("sekp.backends", SEKP_BACKENDS, sekp["backends"])
    same("probe_trace.magic", PROBE_TRACE_MAGIC, abi["probe_trace"]["magic"])
    same("probe_trace.version", PROBE_TRACE_VERSION,
         abi["probe_trace"]["version"])
    for section, layouts in STRUCTS.items():
        for layout in layouts:
            theirs = abi[section]["structs"].get(layout.name)
            if theirs is None:
                bad.append(f"{section}.{layout.name}: not in the manifest")
                continue
            same(f"{layout.name}.size", layout.size, theirs["size"])
            same(f"{layout.name}.fields", layout.table(),
                 [(f["name"], f["offset"], f["size"])
                  for f in theirs["fields"]])
    return bad


if __name__ == "__main__":
    import sys
    problems = check_against(load_abi(*sys.argv[1:2]))
    for line in problems:
        print(f"formats: {line}", file=sys.stderr)
    sys.exit(1 if problems else 0)
