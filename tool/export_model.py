#!/usr/bin/env python3
"""Export a PyTorch MLP and a dataset into SeeML's SMF / SDS formats.

SMF is the model container consumed by seeml-update-compile (source and
teacher models); SDS is the fixed-shape dataset streamed by the compiled
`model_update` executable on-device.

Usage:
    python3 export_model.py --demo out_dir/
        Writes a demo model.smf, teacher.smf and corpus.sds for a smoke run.

    python3 export_model.py --demo-decoder out_dir/
        Writes a token-native demo decoder.smf (SMF v4) and its
        decoder_corpus.sds (SDS v2, i32 token ids). NumPy only.

    Every demo dimension, seed, and corpus size is a flag — defaults
    reproduce the classic demos byte-for-byte:
        --demo:          --width 32 --depth 1 --samples 2048 --seed 0
                         --corpus-kind class|dense|none  (none = unlabeled,
                         what --loss kl distillation wants)
        --demo-decoder:  --width 32 --heads 4 --seq-len 8 --blocks 2
                         --ffn 64 --vocab 50 --samples 192 --seed 0
    A flag that cannot apply to the requested mode is a hard error (exit 2),
    never silently ignored — the same discipline as seeml-update-compile.

    python3 export_model.py --corpus data.npz out/corpus.sds
        Converts arrays into an SDS corpus without writing Python. A .npz
        with `records` [N, S+1] integer ids -> token corpus (SDS v2); with
        `inputs` [N, D] f32 and optional `labels` (integer -> class, float
        -> dense, absent -> unlabeled) -> feature corpus (SDS v1). A bare
        .npy is treated as `records`.

    from export_model import export_smf, export_sds
        export_smf(torch_sequential, "model.smf")
        export_sds(inputs, labels, "corpus.sds")

    from export_model import export_token_decoder_smf, export_token_sds
        export_token_decoder_smf(embedding, blocks, head, "model.smf",
                                 seq_len=S, num_heads=H)
        export_token_sds(token_records, "corpus.sds")  # [N, S+1] i32

    python3 export_model.py --hf <model_dir> out.smf --seq-len S
        Imports a Llama-class Hugging Face checkpoint directory (llama,
        qwen2, SmolLM2: config.json + safetensors) as a token-native SMF
        decoder — NumPy only. Adds: --text-corpus text.txt out.sds
        (tokenizes with the checkpoint's tokenizer.json; needs the
        `tokenizers` package), --hf-parity (max |Δ logits| of the written
        file's own graph vs transformers; needs torch + transformers), and
        --allow-eps-drift (accepted for old scripts and ignored: the
        checkpoint's rms_norm_eps is carried in SMF v6 now).

Supported modules inside an nn.Sequential:
    nn.Linear     -> MatMul(x, W[in,out]) + AddBias(b[out])  (W stored
                     transposed from PyTorch's [out, in] layout)
    nn.ReLU       -> Relu
    nn.GELU       -> Gelu — the device computes the tanh approximation, so
                     only nn.GELU(approximate='tanh') exports as the same
                     function; torch's default (erf) is refused unless
                     export_smf(..., gelu_tanh_ok=True) accepts the drift
    nn.SiLU       -> Silu
    nn.LayerNorm  -> LayerNorm(x, gamma, beta) over the last dim, with the
                     module's eps (SMF v6 attr2 when it is not 1e-5)
"""

import argparse
import contextlib
import os
import json
import io
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seeml import formats  # noqa: E402
from seeml import content_hash  # noqa: E402
from seeml import tokenizer_section as tokenizer_section_mod  # noqa: E402

SMF_MAGIC = formats.SMF_MAGIC
SMF_VERSION = formats.SMF_VERSION
DEFAULT_ROPE_BASE = formats.SMF_DEFAULT_ROPE_BASE  # attr1 == 0 on a Rope op
DEFAULT_NORM_EPS = formats.SMF_DEFAULT_NORM_EPS  # attr2 == 0 on a norm op
# The writer emits the LOWEST version that can carry the model: v3 for a
# feature-input model, v4 for a token-native one, v5 only when some Rope op
# carries a non-default base (attr1 != 0), v6 only when some norm op carries
# a non-default epsilon (attr2 != 0). Files that use nothing newer keep
# loading on older compilers, and the classic demos stay byte-for-byte.
SDS_MAGIC = formats.SDS_MAGIC
ALIGN = 64
# Feature corpora stream to disk in row chunks: constant memory at any
# corpus size, one write per chunk instead of two per row.
SDS_CHUNK_ROWS = 1 << 16

_K = formats.SMF_OP_KINDS
(OP_MATMUL, OP_ADDBIAS, OP_RELU, OP_GELU, OP_SILU, OP_MUL, OP_LAYERNORM,
 OP_ADD, OP_RMSNORM, OP_ROPE, OP_ATTENTION) = (
    _K["matmul"], _K["add_bias"], _K["relu"], _K["gelu"], _K["silu"],
    _K["mul"], _K["layer_norm"], _K["add"], _K["rms_norm"], _K["rope"],
    _K["attention"])
OP_EMBEDDING = _K["embedding"]  # SMF v4: gather table rows by the model's i32 token input


def _align(n: int) -> int:
    return (n + ALIGN - 1) & ~(ALIGN - 1)


def _s(name: str) -> bytes:
    b = name.encode()
    return struct.pack("<H", len(b)) + b


def _nbytes(data) -> int:
    return memoryview(data).nbytes


def _flat_bytes(data) -> memoryview:
    """A 1-D byte view of any C-contiguous bytes-like (bytes, a NumPy array,
    a memoryview): what file.write consumes, without copying the payload."""
    mv = memoryview(data)
    if mv.ndim == 1 and mv.format == "B":
        return mv
    if not mv.c_contiguous:
        raise ValueError("tensor payloads must be C-contiguous (pass the "
                         "array through numpy.ascontiguousarray)")
    return mv.cast("B")


def _refuse_non_finite(name: str, view) -> None:
    """Every constant tensor is an f32 blob, and a NaN or an Inf in it is
    refused here, at the ingest boundary (CR1 #142, S1): the compiler
    refuses the same model, and without either the quantization review's
    max-abs scan would select a NaN weight for int8 (max skips NaN) and the
    pack would cast it. One pass over the payload as it is written."""
    if view.nbytes % 4:
        return  # not an f32 blob; the container's own checks speak to it
    try:
        import numpy as np
    except ImportError:  # tier 0: the standard library only
        import math
        for i, (x,) in enumerate(struct.iter_unpack("<f", view)):
            if not math.isfinite(x):
                raise ValueError(f"tensor {name!r} carries a non-finite value "
                                 f"at element {i}: NaN and Inf are refused "
                                 "at export")
        return
    finite = np.isfinite(np.frombuffer(view, dtype="<f4"))
    if not finite.all():
        i = int(np.flatnonzero(~finite)[0])
        raise ValueError(f"tensor {name!r} carries a non-finite value at "
                         f"element {i}: NaN and Inf are refused at export")


@contextlib.contextmanager
def _atomic_output(path: str):
    """Every file this module writes is staged beside its destination,
    flushed and synced, and renamed into place; any failure removes the
    stage and leaves the destination as it was (CR4 #145 F55: a tensor
    write that failed midway left a truncated model under the real name)."""
    tmp = path + ".tmp"
    f = open(tmp, "wb")
    try:
        yield f
        f.flush()
        os.fsync(f.fileno())
        f.close()
        os.replace(tmp, path)
    except BaseException:
        if not f.closed:
            f.close()
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class _SmfBuilder:
    def __init__(self, input_name: str, input_dim: int, seq_len: int = 0,
                 token_input: bool = False):
        self.input_name = input_name
        self.output_name = input_name
        self.seq_len = seq_len  # rows per sequence; 0 = non-sequential
        # A token-native model (SMF v4+) declares a rank-1 dynamic input:
        # one i32 token id per row, gathered on-device by kEmbedding.
        self.min_version = 4 if token_input else 3
        dims = [-1] if token_input else [-1, input_dim]
        self.tensors = [dict(name=input_name, dims=dims, const=False, data=b"",
                             nbytes=0)]
        self.ops = []
        # SMF v7 (S2 #148): the tokenizer section, an opaque blob placed
        # 64-aligned after the metadata, before the first payload; empty =
        # none, and the file stays the version it was.
        self.tokenizer = b""

    def add_tensor(self, name, dims, data, nbytes=None):
        """`data` is any C-contiguous bytes-like — bytes, a memoryview, or a
        NumPy array — written as-is at serialization time, so a weight
        costs no copy between the framework and the file. It may instead be
        a zero-argument callable returning such a bytes-like, with `nbytes`
        its size: the payload is then produced only while it is being
        written, so a model whose weights need a transposed copy each holds
        one such copy at a time, not all of them at once."""
        if callable(data):
            if nbytes is None:
                raise ValueError(f"add_tensor({name!r}): a callable payload "
                                 "needs its nbytes up front")
        else:
            nbytes = _nbytes(data)
        self.tensors.append(dict(name=name, dims=list(dims), const=True,
                                 data=data, nbytes=int(nbytes)))

    def add_op(self, kind, name, inputs, output, attr0: int = 0,
               attr1: int = 0, attr2: int = 0):
        self.ops.append(dict(kind=kind, name=name, inputs=inputs,
                             output=output, attr0=attr0, attr1=attr1,
                             attr2=attr2))
        self.output_name = output

    @property
    def version(self) -> int:
        if self.tokenizer:
            return 7
        if any(op["attr2"] != 0 for op in self.ops):
            return 6
        needs_v5 = any(op["attr1"] != 0 for op in self.ops)
        return max(self.min_version, 5 if needs_v5 else 3)

    def _meta(self, offsets, version: int, tokenizer_offset: int = 0) -> bytes:
        out = formats.SMF_PREAMBLE.pack(SMF_MAGIC, version,
                                        len(self.tensors), len(self.ops))
        out += _s(self.input_name) + _s(self.output_name)
        out += struct.pack("<Q", self.seq_len)
        if version >= 7:
            out += struct.pack("<QQ", tokenizer_offset, len(self.tokenizer))
        for t in self.tensors:
            out += _s(t["name"])
            out += struct.pack("<BB", len(t["dims"]), 1 if t["const"] else 0)
            for d in t["dims"]:
                out += struct.pack("<q", d)
            out += struct.pack("<QQ", offsets.get(t["name"], 0), t["nbytes"])
        for op in self.ops:
            out += struct.pack("<B", op["kind"]) + _s(op["name"])
            out += struct.pack("<B", len(op["inputs"]))
            for i in op["inputs"]:
                out += _s(i)
            out += _s(op["output"])
            out += struct.pack("<I", op["attr0"])
            if version >= 5:
                out += struct.pack("<I", op["attr1"])
            if version >= 6:
                out += struct.pack("<I", op["attr2"])
        return out

    def _layout(self):
        """(header bytes, {tensor name: data offset}, total file size): every
        constant tensor at a 64-byte-aligned offset after the header, the
        file padded to alignment after the last one."""
        version = self.version
        cursor, offsets = _align(len(self._meta({}, version))), {}
        tokenizer_offset = 0
        if self.tokenizer:
            tokenizer_offset = cursor
            cursor = _align(cursor + len(self.tokenizer))
        for t in self.tensors:
            if not t["const"]:
                continue
            offsets[t["name"]] = cursor
            cursor = _align(cursor + t["nbytes"])
        return (self._meta(offsets, version, tokenizer_offset), offsets,
                cursor, tokenizer_offset)

    def write(self, f) -> int:
        """Stream the container to a binary file object and return the byte
        count. The header, each tensor's bytes (straight from the array
        that holds them), and the alignment gaps are written in file order,
        so the process never holds a second copy of the model: a 540 MB
        model exports at ~1x its size, not the ~6x of assembling the whole
        file in memory first. Byte-identical to serialize()."""
        meta, offsets, total, tokenizer_offset = self._layout()
        f.write(meta)
        pos = len(meta)
        if self.tokenizer:
            f.write(b"\x00" * (tokenizer_offset - pos))
            f.write(self.tokenizer)
            pos = tokenizer_offset + len(self.tokenizer)
        for t in self.tensors:
            if not t["const"]:
                continue
            o = offsets[t["name"]]
            if o > pos:
                f.write(b"\x00" * (o - pos))
            view = _flat_bytes(t["data"]() if callable(t["data"])
                               else t["data"])
            if view.nbytes != t["nbytes"]:
                raise ValueError(f"tensor {t['name']!r}: payload is "
                                 f"{view.nbytes} bytes, declared {t['nbytes']}")
            _refuse_non_finite(t["name"], view)
            f.write(view)
            pos = o + view.nbytes
        if total > pos:
            f.write(b"\x00" * (total - pos))
        return total

    def serialize(self) -> bytes:
        """The whole container as one bytes object (library convenience;
        the file exporters stream with write() instead)."""
        buf = io.BytesIO()
        self.write(buf)
        return buf.getvalue()


def export_smf(model, path: str, input_name: str = "x",
               gelu_tanh_ok: bool = False):
    """Export an nn.Sequential of Linear/ReLU/GELU/SiLU/LayerNorm to SMF.

    The device's GELU is the tanh approximation, so an nn.GELU() with
    torch's default erf form is refused: the exported model would not be
    the model trained (it differs by up to GELU_TANH_MAX_DRIFT per
    activation, in every MLP layer). Build the module with
    approximate='tanh', or pass gelu_tanh_ok=True to accept the drift."""
    import numpy as np
    import torch
    import torch.nn as nn

    linears = [m for m in model if isinstance(m, nn.Linear)]
    if not linears:
        raise ValueError("export_smf: model contains no nn.Linear layers")

    def tensor(name, t):
        # Produced only while being written: the f32, C-contiguous array
        # shares the parameter's storage when it already is one (a bias),
        # and is a single transient copy when it is not (a transposed
        # weight, or a half-precision one) — so export peaks near the
        # model's own size, and no bytes() copy sits in between.
        t = t.detach()
        b.add_tensor(name, list(t.shape),
                     lambda t=t: np.asarray(t.float().contiguous().numpy(),
                                            dtype="<f4"),
                     nbytes=t.numel() * 4)

    b = _SmfBuilder(input_name, linears[0].in_features)
    prev, idx = input_name, 0
    for pos, m in enumerate(model):
        if isinstance(m, nn.Linear):
            tensor(f"w{idx}", m.weight.t())  # [in, out]
            b.add_op(OP_MATMUL, f"mm{idx}", [prev, f"w{idx}"], f"z{idx}")
            if m.bias is not None:
                tensor(f"b{idx}", m.bias)
                b.add_op(OP_ADDBIAS, f"ab{idx}", [f"z{idx}", f"b{idx}"],
                         f"zb{idx}")
                prev = f"zb{idx}"
            else:
                # nn.Linear(bias=False): the matmul output feeds forward
                # directly — no zero-bias tensor bloating the model.
                prev = f"z{idx}"
            idx += 1
        elif isinstance(m, (nn.ReLU, nn.GELU, nn.SiLU)):
            if isinstance(m, nn.GELU) and \
                    getattr(m, "approximate", "none") != "tanh":
                if not gelu_tanh_ok:
                    raise ValueError(
                        f"export_smf: module {pos} is nn.GELU() with "
                        "approximate='none' (erf), but the device computes "
                        "the tanh approximation — step 0 would not be the "
                        "model you trained. Use "
                        "nn.GELU(approximate='tanh'), or pass "
                        "gelu_tanh_ok=True to accept a drift of up to "
                        f"{GELU_TANH_MAX_DRIFT:.1e} per activation")
                print(f"export_smf: accepting the erf -> tanh GELU drift "
                      f"at module {pos} (up to {GELU_TANH_MAX_DRIFT:.1e} "
                      "per activation)", file=sys.stderr)
            # Name by module position: consecutive activations must not collide.
            kind = (OP_RELU if isinstance(m, nn.ReLU)
                    else OP_GELU if isinstance(m, nn.GELU) else OP_SILU)
            b.add_op(kind, f"act{pos}", [prev], f"h{pos}")
            prev = f"h{pos}"
        elif isinstance(m, nn.LayerNorm):
            if len(m.normalized_shape) != 1:
                raise ValueError("export_smf: LayerNorm must normalize the "
                                 "last dimension only")
            # elementwise_affine=False has weight/bias of None; the SMF op
            # always takes gamma/beta, so synthesize the identity affine.
            d = m.normalized_shape[0]
            tensor(f"ln_g{pos}",
                   m.weight if m.weight is not None else torch.ones(d))
            tensor(f"ln_b{pos}",
                   m.bias if m.bias is not None else torch.zeros(d))
            b.add_op(OP_LAYERNORM, f"ln{pos}",
                     [prev, f"ln_g{pos}", f"ln_b{pos}"], f"n{pos}",
                     attr2=_norm_eps_bits(m.eps))
            prev = f"n{pos}"
        else:
            raise ValueError(f"export_smf: unsupported module {type(m).__name__}")

    with _atomic_output(path) as f:
        b.write(f)
    print(f"wrote {path} ({idx} linear layers)")


def _decoder_dim(blocks, head, num_heads: int, caller: str) -> int:
    D = int(blocks[0]["wq"].shape[0]) if blocks else int(head["w_head"].shape[0])
    if D % num_heads != 0 or (D // num_heads) % 2 != 0:
        raise ValueError(f"{caller}: num_heads must divide D and "
                         "leave an even head width for RoPE")
    return D


def _rope_base_bits(rope_base: float) -> int:
    """attr1 encoding of a rotary base: its IEEE-754 single bits, exactly as
    the on-device kernel will read them (0 would mean the 10000 default)."""
    import math
    base = float(rope_base)
    if not math.isfinite(base) or base <= 1.0:
        raise ValueError(f"rope_base must be a finite float > 1, got {rope_base}")
    # Round-trip through f32 so the exporter's notion of θ matches the
    # kernel's: a base that is not exactly representable is rounded once,
    # here, and the rounded value is what gets written — so the checks
    # must hold for the ROUNDED value (1 + 2^-24 rounds to exactly 1.0f;
    # > FLT_MAX rounds to inf), or the compiler's sema would be the first
    # to notice.
    try:
        packed = struct.pack("<f", base)
    except OverflowError:
        raise ValueError(f"rope_base {rope_base} exceeds float32 range")
    rounded = struct.unpack("<f", packed)[0]
    if not math.isfinite(rounded) or rounded <= 1.0:
        raise ValueError(f"rope_base {rope_base} rounds to {rounded} in "
                         "float32, which is not a usable base (> 1)")
    if rounded == DEFAULT_ROPE_BASE:
        return 0  # the format default; keeps such files at SMF v3/v4
    return struct.unpack("<I", packed)[0]


def _norm_eps_bits(eps) -> int:
    """attr2 encoding of a normalization epsilon (SMF v6): its f32 bits as
    the kernel will read them, or 0 when it rounds to the 1e-5 default —
    which keeps such files at their pre-v6 version, byte for byte."""
    import math
    value = float(eps)
    try:
        packed = struct.pack("<f", value)
    except OverflowError:
        raise ValueError(f"normalization eps {eps} exceeds float32 range")
    rounded = struct.unpack("<f", packed)[0]
    if not math.isfinite(rounded) or rounded <= 0.0:
        raise ValueError(f"normalization eps {eps} rounds to {rounded} in "
                         "float32, which is not a usable epsilon (> 0)")
    if packed == struct.pack("<f", DEFAULT_NORM_EPS):
        return 0
    return struct.unpack("<I", packed)[0]


# The largest |gelu_erf(x) - gelu_tanh(x)| over the reals (4.732e-4, at
# |x| = 2.70, measured in float64 over [-12, 12]):
# what a model trained with erf-GELU loses per activation on this device.
GELU_TANH_MAX_DRIFT = 4.74e-4


def _emit_decoder_graph(b, blocks, head, num_heads: int, prev: str,
                        rope_base: float = DEFAULT_ROPE_BASE,
                        norm_eps: float = DEFAULT_NORM_EPS):
    """Append the pre-norm block stack and lm head, reading rows from `prev`."""
    import numpy as np

    base_bits = _rope_base_bits(rope_base)
    eps_bits = _norm_eps_bits(norm_eps)

    def tensor(name, arr):
        # Explicit little-endian f32 — the container's byte order, whatever
        # the host's — and no bytes() copy: the builder writes the array. A
        # deferred weight (the --hf import's) is built while it is written.
        if isinstance(arr, _Deferred):
            b.add_tensor(name, list(arr.shape), arr, nbytes=arr.nbytes)
            return name
        a = np.ascontiguousarray(np.asarray(arr, dtype="<f4"))
        b.add_tensor(name, list(a.shape), a)
        return name

    for i, blk in enumerate(blocks):
        p = f"l{i}."
        tensor(p + "ln1_g", blk["ln1_g"])
        b.add_op(OP_RMSNORM, p + "ln1", [prev, p + "ln1_g"], p + "n1",
                 attr2=eps_bits)
        for w in ("wq", "wk", "wv"):
            tensor(p + w, blk[w])
            # Optional projection bias (Qwen2-class attention_bias): a rank-1
            # AddBias after the MatMul; absent for Llama-class blocks.
            bias = blk.get("b" + w[1])
            if bias is None:
                b.add_op(OP_MATMUL, p + "mm_" + w, [p + "n1", p + w], p + w[1])
            else:
                tensor(p + "b" + w[1], bias)
                b.add_op(OP_MATMUL, p + "mm_" + w, [p + "n1", p + w],
                         p + w[1] + "_mm")
                b.add_op(OP_ADDBIAS, p + "ab_" + w, [p + w[1] + "_mm",
                                                     p + "b" + w[1]], p + w[1])
        b.add_op(OP_ROPE, p + "rope_q", [p + "q"], p + "qr", attr0=num_heads,
                 attr1=base_bits)
        b.add_op(OP_ROPE, p + "rope_k", [p + "k"], p + "kr", attr0=num_heads,
                 attr1=base_bits)
        b.add_op(OP_ATTENTION, p + "attn", [p + "qr", p + "kr", p + "v"],
                 p + "a", attr0=num_heads)
        tensor(p + "wo", blk["wo"])
        b.add_op(OP_MATMUL, p + "mm_wo", [p + "a", p + "wo"], p + "o")
        b.add_op(OP_ADD, p + "res1", [prev, p + "o"], p + "x1")
        tensor(p + "ln2_g", blk["ln2_g"])
        b.add_op(OP_RMSNORM, p + "ln2", [p + "x1", p + "ln2_g"], p + "n2",
                 attr2=eps_bits)
        tensor(p + "w_gate", blk["w_gate"])
        tensor(p + "w_up", blk["w_up"])
        b.add_op(OP_MATMUL, p + "mm_gate", [p + "n2", p + "w_gate"], p + "g")
        b.add_op(OP_MATMUL, p + "mm_up", [p + "n2", p + "w_up"], p + "u")
        b.add_op(OP_SILU, p + "silu", [p + "g"], p + "s")
        b.add_op(OP_MUL, p + "swiglu", [p + "s", p + "u"], p + "m")
        tensor(p + "w_down", blk["w_down"])
        b.add_op(OP_MATMUL, p + "mm_down", [p + "m", p + "w_down"], p + "d")
        b.add_op(OP_ADD, p + "res2", [p + "x1", p + "d"], p + "x2")
        prev = p + "x2"

    tensor("lnf_g", head["lnf_g"])
    b.add_op(OP_RMSNORM, "lnf", [prev, "lnf_g"], "nf", attr2=eps_bits)
    tensor("w_head", head["w_head"])
    b.add_op(OP_MATMUL, "mm_head", ["nf", "w_head"], "logits")


def export_decoder_smf(blocks, head, path: str, seq_len: int, num_heads: int,
                       input_name: str = "x",
                       rope_base: float = DEFAULT_ROPE_BASE,
                       norm_eps: float = DEFAULT_NORM_EPS):
    """Export a pre-norm causal decoder stack to SMF (v6 when `norm_eps`,
    the RMSNorm epsilon, is not 1e-5; v5 when rope_base is not 10000).

    `rope_base` is the rotary θ (HF `rope_theta`): 10000 for GPT-NeoX /
    SmolLM-v1, 100000 for SmolLM2, 500000 for Llama 3.x, 1000000 for Qwen.
    It is written per Rope op (attr1) and lowered into the plan verbatim.

    `blocks` is a list of dicts of float32 numpy arrays, one per layer:
        ln1_g [D]; wq, wk, wv, wo [D, D]; ln2_g [D];
        w_gate, w_up [D, F]; w_down [F, D]
    `head` is {"lnf_g": [D], "w_head": [D, V]}. Rows of the runtime input
    are pre-embedded hidden states [T = B*seq_len, D] (embedding lookup is
    outside the update scope — the corpus carries embedded vectors). For a
    model that consumes raw token ids instead, use export_token_decoder_smf.
    Requires D % num_heads == 0 and (D // num_heads) % 2 == 0 (RoPE pairs).
    """
    D = _decoder_dim(blocks, head, num_heads, "export_decoder_smf")
    b = _SmfBuilder(input_name, D, seq_len=seq_len)
    _emit_decoder_graph(b, blocks, head, num_heads, prev=input_name,
                        rope_base=rope_base, norm_eps=norm_eps)
    with _atomic_output(path) as f:
        b.write(f)
    print(f"wrote {path} ({len(blocks)} decoder blocks, seq_len={seq_len}, "
          f"heads={num_heads}, rope_base={float(rope_base):g})")


def export_token_decoder_smf(embedding, blocks, head, path: str, seq_len: int,
                             num_heads: int, input_name: str = "x",
                             rope_base: float = DEFAULT_ROPE_BASE,
                             norm_eps: float = DEFAULT_NORM_EPS,
                             tokenizer_section: bytes = b""):
    """Export a token-native pre-norm causal decoder to SMF (v4; v5 / v6 as
    export_decoder_smf).

    Same `blocks` / `head` dictionaries as export_decoder_smf, plus
    `embedding`: a float32 [V, D] table. The exported model's input is a
    rank-1 i32 row of token ids; the frozen table gathers on-device
    (kEmbedding), so the corpus stays token ids (export_token_sds) and
    never carries embedded vectors. The table itself is frozen — LoRA
    adapters attach to the projection matmuls as usual.
    """
    import numpy as np

    emb = (embedding if isinstance(embedding, _Deferred) else
           np.ascontiguousarray(np.asarray(embedding, dtype="<f4")))
    if emb.ndim != 2:
        raise ValueError("export_token_decoder_smf: embedding must be [V, D]")
    D = _decoder_dim(blocks, head, num_heads, "export_token_decoder_smf")
    if int(emb.shape[1]) != D:
        raise ValueError("export_token_decoder_smf: embedding width "
                         f"{emb.shape[1]} does not match block width {D}")
    b = _SmfBuilder(input_name, D, seq_len=seq_len, token_input=True)
    b.add_tensor("emb", list(emb.shape), emb, nbytes=emb.nbytes)
    b.add_op(OP_EMBEDDING, "embed", [input_name, "emb"], "e")
    _emit_decoder_graph(b, blocks, head, num_heads, prev="e",
                        rope_base=rope_base, norm_eps=norm_eps)
    # SMF v7 (S2 #148): the tokenizer section, whose vocabulary must be the
    # embedding's rows — the ids the corpus carries index that table.
    if tokenizer_section:
        head_info = tokenizer_section_mod.summarize(tokenizer_section)
        if head_info["vocab_size"] != int(emb.shape[0]):
            raise ValueError(
                f"tokenizer vocabulary ({head_info['vocab_size']}) does not "
                f"match the embedding table ({emb.shape[0]} rows)")
        b.tokenizer = tokenizer_section
    with _atomic_output(path) as f:
        b.write(f)
    print(f"wrote {path} ({len(blocks)} decoder blocks, seq_len={seq_len}, "
          f"heads={num_heads}, vocab={emb.shape[0]}, token-native, "
          f"rope_base={float(rope_base):g}"
          f"{', tokenizer section' if tokenizer_section else ''})")



# --- Hugging Face import (roadmap Project 4, Phase T2) ---------------------
# A Llama-class checkpoint directory (config.json + model.safetensors, or an
# index over shards) becomes the SeeML token-native decoder without torch,
# transformers or safetensors: the container is parsed by hand (it is a
# JSON header plus raw little-endian tensors) and the walk is NumPy. What
# the walk does, weight by weight:
#   [out, in] -> [in, out]      every Linear is transposed for MatMul(x, W)
#   GQA -> MHA                  k/v projections are repeated per query head
#                               (head h reads kv head h // (H / H_kv)) until
#                               the format carries KV heads natively
#   rotate-half -> interleaved  HF rotates pairs (c, c + d/2); SeeML rotates
#                               (2c, 2c+1) at the same frequency base^(-2c/d),
#                               so q and k output features are permuted
#                               within each head: SeeML[2c] = HF[c],
#                               SeeML[2c+1] = HF[c + d/2]. Scores are a dot
#                               product over d, invariant to a permutation
#                               applied to both; v and o are untouched.
#   rope_theta -> rope_base     per Rope op (SMF v5 attr1)
#   tied lm_head                w_head = embedding^T when lm_head is absent
#   RMSNorm eps                 per RmsNorm op (SMF v6 attr2, P7 #96): a
#                               Qwen2-class 1e-6 is the model's own forward
#                               on the device, not an approximation of it.
# The parity check (--hf-parity) reads the written file back and runs its
# op list in the SeeML-semantics NumPy arithmetic below (smf_decoder_logits)
# against `transformers` when it is installed — a second, independent
# implementation of every op the compiled plan will execute, over the graph
# the compiler will read.

RUNTIME_NORM_EPS = DEFAULT_NORM_EPS  # what a norm with no attr2 computes

_SAFETENSORS_DTYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "F64": "<f8"}


class _Deferred:
    """A float32 tensor whose bytes are built only when they are needed:
    `shape` and `nbytes` are known up front, and calling it returns the
    C-contiguous little-endian f32 array. The --hf import hands these to
    the SMF writer as callable payloads, so a 1.5B checkpoint exports
    holding one converted weight at a time (each read from a mapping of
    the safetensors file) rather than the whole model twice; `np.asarray`
    materializes one where an array is wanted (the parity forward)."""

    def __init__(self, shape, fn):
        self.shape = tuple(int(s) for s in shape)
        self.ndim = len(self.shape)
        n = 1
        for s in self.shape:
            n *= s
        self.nbytes = 4 * n
        self._fn = fn

    def __call__(self):
        import numpy as np

        a = np.ascontiguousarray(np.asarray(self._fn(), dtype="<f4"))
        if a.shape != self.shape:
            raise ValueError(f"deferred tensor built {a.shape}, declared "
                             f"{self.shape}")
        return a

    def __array__(self, dtype=None, copy=None):
        a = self()
        return a if dtype is None else a.astype(dtype, copy=False)


def _deferred(shape, fn, *srcs):
    """fn(*srcs) now when every source is an array; a _Deferred of `shape`
    that applies fn to the materialized sources when any one is lazy."""
    import numpy as np

    if not any(isinstance(s, _Deferred) for s in srcs):
        return fn(*srcs)
    return _Deferred(shape, lambda: fn(*(np.asarray(s) for s in srcs)))


def read_safetensors(path: str, lazy: bool = False):
    """{name: float32 array} from one safetensors file (F32/F16/BF16/F64).

    The format is an 8-byte little-endian header length, a JSON header
    mapping tensor names to {dtype, shape, data_offsets}, then the raw
    tensor bytes. BF16 is widened by placing the 16 bits in the top half
    of a float32 — exact, since bf16 is float32 with the low mantissa
    dropped. With `lazy`, the file is mapped rather than read and each
    value is a _Deferred that widens its tensor from the mapping when
    called: the same arrays, built one at a time."""
    import numpy as np

    if lazy:
        import mmap
        with open(path, "rb") as f:
            raw = (mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                   if os.fstat(f.fileno()).st_size else b"")
    else:
        with open(path, "rb") as f:
            raw = f.read()
    if len(raw) < 8:
        raise ValueError(f"{path}: not a safetensors file (too short)")
    n = struct.unpack("<Q", raw[:8])[0]
    if n > len(raw) - 8:
        raise ValueError(f"{path}: safetensors header runs past the file")
    header = json.loads(raw[8:8 + n].decode("utf-8"))
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        if dtype not in _SAFETENSORS_DTYPES:
            raise ValueError(f"{path}: tensor '{name}' has dtype {dtype}; "
                             "the importer reads F32/F16/BF16/F64 only")
        b, e = info["data_offsets"]
        if b > e or base + e > len(raw):
            raise ValueError(f"{path}: tensor '{name}' offsets run past "
                             "the file")
        src = _SAFETENSORS_DTYPES[dtype]
        count = (e - b) // np.dtype(src).itemsize

        def widen(off=base + b, count=count, src=src, bf16=dtype == "BF16",
                  shape=info["shape"]):
            arr = np.frombuffer(raw, dtype=src, count=count, offset=off)
            if bf16:
                wide = arr.astype(np.uint32)
                wide <<= 16
                arr = wide.view(np.float32)
            else:
                arr = arr.astype(np.float32)
            return arr.reshape(shape)

        out[name] = _Deferred(info["shape"], widen) if lazy else widen()
    return out


def load_hf_checkpoint(model_dir: str, lazy: bool = False):
    """(config, {name: float32 array}) from a Hugging Face model directory:
    config.json plus model.safetensors or the shards its index names
    (`lazy`: the values are read_safetensors' mapped _Deferred tensors)."""
    if not os.path.isdir(model_dir):
        raise ValueError(f"{model_dir}: not a directory (pass a local "
                         "checkout — `huggingface-cli download <id>` first)")
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise ValueError(f"{model_dir}: no config.json")
    with open(cfg_path) as f:
        config = json.load(f)
    single = os.path.join(model_dir, "model.safetensors")
    index = os.path.join(model_dir, "model.safetensors.index.json")
    tensors = {}
    if os.path.isfile(single):
        tensors.update(read_safetensors(single, lazy=lazy))
    elif os.path.isfile(index):
        with open(index) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        for shard in shards:
            tensors.update(read_safetensors(os.path.join(model_dir, shard),
                                            lazy=lazy))
    else:
        raise ValueError(f"{model_dir}: no model.safetensors (nor an index "
                         "over shards); .bin checkpoints are not read")
    return config, tensors


def _rope_interleave_order(d: int):
    """HF feature index for each SeeML feature within a head: SeeML pair
    (2c, 2c+1) <- HF (c, c + d/2)."""
    import numpy as np

    order = np.empty(d, dtype=np.int64)
    order[0::2] = np.arange(d // 2)
    order[1::2] = np.arange(d // 2) + d // 2
    return order


def hf_llama_to_seeml(config: dict, tensors: dict, seq_len: int,
                      allow_eps_drift: bool = False):
    """Convert a Llama-class checkpoint (llama / qwen2 / SmolLM2) into the
    embedding / blocks / head arrays the token-native exporter takes.
    Returns a dict with those plus num_heads, rope_base, and the notes
    printed to the user."""
    import numpy as np

    mt = config.get("model_type")
    if mt not in ("llama", "qwen2"):
        raise ValueError(f"model_type '{mt}' is not a Llama-class decoder "
                         "the importer walks (llama, qwen2)")
    if config.get("hidden_act", "silu") != "silu":
        raise ValueError(f"hidden_act '{config.get('hidden_act')}': the "
                         "SeeML decoder block is SwiGLU (silu) only")
    if config.get("rope_scaling") not in (None, {}):
        raise ValueError("rope_scaling is set; the runtime's RoPE is the "
                         "plain base^(-2c/d) recurrence")
    # Transformers 5 writes the rotary settings as one object,
    # rope_parameters = {"rope_type": ..., "rope_theta": ...}, in place of
    # the top-level rope_theta / rope_scaling older checkpoints carry: a
    # scaled type is refused like rope_scaling, and the base is read from
    # either spelling (a config that states two different bases is refused
    # rather than guessed at).
    rope = config.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"rope_parameters.rope_type is "
                         f"'{rope.get('rope_type')}'; the runtime's RoPE is "
                         "the plain base^(-2c/d) recurrence")
    if ("rope_theta" in config and "rope_theta" in rope
            and float(config["rope_theta"]) != float(rope["rope_theta"])):
        raise ValueError(f"rope_theta {config['rope_theta']} and "
                         f"rope_parameters.rope_theta {rope['rope_theta']} "
                         "disagree")
    if config.get("mlp_bias", False):
        raise ValueError("mlp_bias=true: the SeeML MLP has no biases")
    D = int(config["hidden_size"])
    H = int(config["num_attention_heads"])
    Hkv = int(config.get("num_key_value_heads") or H)
    int(config["intermediate_size"])  # required; the widths come from the tensors
    L = int(config["num_hidden_layers"])
    V = int(config["vocab_size"])
    eps = float(config.get("rms_norm_eps", 1e-6))
    theta = float(config.get("rope_theta",
                             rope.get("rope_theta", DEFAULT_ROPE_BASE)))
    max_pos = int(config.get("max_position_embeddings", seq_len))
    if D % H != 0:
        raise ValueError(f"hidden_size {D} is not a multiple of "
                         f"num_attention_heads {H}")
    d = D // H
    head_dim = int(config.get("head_dim") or d)
    if head_dim != d:
        raise ValueError(f"head_dim {head_dim} != hidden_size / heads {d}: "
                         "the SeeML attention geometry is H x (D / H)")
    if d % 2 != 0:
        raise ValueError(f"head width {d} is odd; RoPE needs pairs")
    if H % Hkv != 0:
        raise ValueError(f"num_attention_heads {H} is not a multiple of "
                         f"num_key_value_heads {Hkv}")
    if seq_len < 1:
        raise ValueError("--seq-len must be >= 1")
    if seq_len > max_pos:
        raise ValueError(f"--seq-len {seq_len} exceeds the checkpoint's "
                         f"max_position_embeddings {max_pos}")
    notes = []
    # The epsilon rides every RmsNorm op (SMF v6 attr2) since P7 (#96);
    # `allow_eps_drift` is accepted for old callers and means nothing now.
    _norm_eps_bits(eps)  # refuses an epsilon the format cannot carry
    if _norm_eps_bits(eps) != 0:
        notes.append(f"rms_norm_eps {eps:g} carried on every RmsNorm "
                     "(SMF v6)")
    if Hkv != H:
        notes.append(f"GQA: {Hkv} kv heads repeated to {H} query heads "
                     "(the format carries no kv heads yet)")

    def take(name):
        if name not in tensors:
            raise ValueError(f"checkpoint lacks tensor '{name}'")
        return tensors[name]

    def small(name):  # gains and biases: read now, whatever the source
        return np.asarray(take(name))

    def cols(name):  # [out, in] -> [in, out], deferred when lazy
        w = take(name)
        return _deferred(tuple(reversed(w.shape)),
                         lambda a: np.ascontiguousarray(a.T), w)

    order = _rope_interleave_order(d)
    rep = H // Hkv
    kv_of = np.arange(H) // rep  # kv head serving each query head

    def q_cols(w):  # [H*d, D] -> [D, H*d] with the RoPE permutation
        return np.ascontiguousarray(
            w.T.reshape(D, H, d)[:, :, order].reshape(D, H * d))

    def kv_cols(w, permute):  # [Hkv*d, D] -> repeated + (optionally) permuted
        t = w.T.reshape(D, Hkv, d)[:, kv_of, :]
        if permute:
            t = t[:, :, order]
        return np.ascontiguousarray(t.reshape(D, H * d))

    def q_bias(bv):
        return np.ascontiguousarray(bv.reshape(H, d)[:, order].reshape(H * d))

    def kv_bias(bv, permute):
        t = bv.reshape(Hkv, d)[kv_of, :]
        if permute:
            t = t[:, order]
        return np.ascontiguousarray(t.reshape(H * d))

    blocks = []
    for i in range(L):
        p = f"model.layers.{i}."
        blk = {
            "ln1_g": small(p + "input_layernorm.weight"),
            "wq": _deferred((D, H * d), q_cols,
                            take(p + "self_attn.q_proj.weight")),
            "wk": _deferred((D, H * d), lambda w: kv_cols(w, True),
                            take(p + "self_attn.k_proj.weight")),
            "wv": _deferred((D, H * d), lambda w: kv_cols(w, False),
                            take(p + "self_attn.v_proj.weight")),
            "wo": cols(p + "self_attn.o_proj.weight"),
            "ln2_g": small(p + "post_attention_layernorm.weight"),
            "w_gate": cols(p + "mlp.gate_proj.weight"),
            "w_up": cols(p + "mlp.up_proj.weight"),
            "w_down": cols(p + "mlp.down_proj.weight"),
        }
        if p + "self_attn.q_proj.bias" in tensors:  # Qwen2-class
            blk["bq"] = q_bias(small(p + "self_attn.q_proj.bias"))
            blk["bk"] = kv_bias(small(p + "self_attn.k_proj.bias"), True)
            blk["bv"] = kv_bias(small(p + "self_attn.v_proj.bias"), False)
        if p + "self_attn.o_proj.bias" in tensors:
            raise ValueError("o_proj has a bias; the SeeML block has none")
        blocks.append(blk)
    emb = take("model.embed_tokens.weight")
    if tuple(emb.shape) != (V, D):
        raise ValueError(f"embedding is {tuple(emb.shape)}, expected {(V, D)}")
    emb = _deferred((V, D), np.ascontiguousarray, emb)
    if "lm_head.weight" in tensors:
        w_head = cols("lm_head.weight")
        notes.append("untied lm_head")
    else:
        w_head = _deferred((D, V), lambda e: np.ascontiguousarray(e.T), emb)
        notes.append("tied lm_head (w_head = embedding^T; the merged head "
                     "adapter is not written back into the embedding)")
    head = {"lnf_g": small("model.norm.weight"), "w_head": w_head}
    return {"embedding": emb, "blocks": blocks, "head": head,
            "num_heads": H, "rope_base": theta, "seq_len": seq_len,
            "norm_eps": eps, "notes": notes, "vocab": V, "dim": D}


def export_hf_decoder(model_dir: str, out_path: str, seq_len: int,
                      allow_eps_drift: bool = False, tokenizer: bool = True):
    """--hf: import a Llama-class checkpoint and write the SMF, mapping the
    safetensors and building each converted weight only as it is written
    (lazy), so the export holds about one weight at a time. With `tokenizer`
    (the default) the checkpoint's tokenizer.json becomes the SMF v7
    tokenizer section (S2 #148); a construct the core does not implement is
    a refusal naming it, which --no-tokenizer sets aside."""
    config, tensors = load_hf_checkpoint(model_dir, lazy=True)
    conv = hf_llama_to_seeml(config, tensors, seq_len,
                             allow_eps_drift=allow_eps_drift)
    for note in conv["notes"]:
        print(f"hf import: {note}", file=sys.stderr)
    section = b""
    if tokenizer and not os.path.isfile(os.path.join(model_dir,
                                                      "tokenizer.json")):
        # No tokenizer to carry: the SMF stays v6 and takes no raw text
        # (`--data corpus.txt` needs the section); said, not assumed.
        print("hf import: no tokenizer.json in the checkpoint: the SMF "
              "carries no tokenizer section", file=sys.stderr)
        tokenizer = False
    if tokenizer:
        try:
            section = tokenizer_section_mod.build_section(model_dir)
        except tokenizer_section_mod.UnsupportedTokenizer as e:
            raise ValueError(f"tokenizer section: {e} (the core implements "
                             "byte-level BPE with the GPT-2 pattern; pass "
                             "--no-tokenizer to export without one)") from e
        info = tokenizer_section_mod.summarize(section)
        print(f"hf import: tokenizer section {len(section)} bytes, "
              f"{info['vocab_size']} tokens, {info['num_merges']} merges, "
              f"{info['num_special']} special, hash "
              f"{content_hash.content_hash64(section):016x}", file=sys.stderr)
    export_token_decoder_smf(conv["embedding"], conv["blocks"], conv["head"],
                             out_path, seq_len=seq_len,
                             num_heads=conv["num_heads"],
                             rope_base=conv["rope_base"],
                             norm_eps=conv["norm_eps"],
                             tokenizer_section=section)
    conv["tokenizer_section"] = section
    # The report the compiler verifies (S4 #150): the file's hash and the
    # section's, no parity proven yet — the CLI rewrites it with what its
    # --tokenizer-parity / --hf-parity runs prove (the file is hashed once).
    conv["smf_hash"] = smf_content_hash(out_path)
    write_export_report(out_path, section, smf_hash=conv["smf_hash"])
    return conv


EXPORT_REPORT_SUFFIX = ".export.json"


def smf_content_hash(smf_path: str) -> int:
    """ContentHash64 of the SMF file: the hash the compiler's loader takes
    of it, and what binds an export report to these bytes."""
    import numpy as np
    data = np.memmap(smf_path, dtype=np.uint8, mode="r")
    try:
        return content_hash.content_hash64_np(np, data)
    finally:
        del data


def withdraw_export(smf_path: str):
    """Removes an SMF whose proof failed and the report beside it: a report
    left behind would be held against whatever is written there next."""
    for path in (smf_path, smf_path + EXPORT_REPORT_SUFFIX):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


def write_export_report(smf_path: str, tokenizer_section: bytes = b"",
                        tokenizer_parity_ids=None, logits_parity_max_delta=None,
                        smf_hash=None):
    """The exporter's report on the SMF it wrote (S4 #150), beside it as
    `<model>.smf.export.json`: the file's ContentHash64 — what binds the
    report to these bytes — the tokenizer section's hash, and what parity
    was proven: the ids the tokenizer-parity harness compared (None = not
    run) and the logits-parity figure (None = not run). The compiler
    verifies the report against the file and refuses an imported checkpoint
    (a model carrying a tokenizer section) without one; the figures land in
    the plan's metadata. A flat JSON object, read by the frontend's strict
    reader — so a figure that reader refuses (a parity over no ids, a delta
    that is not finite and non-negative, which JSON cannot even spell) is a
    ValueError here, before anything is written. `smf_hash` is the file's
    hash when the caller already took it."""
    import math
    if tokenizer_parity_ids is not None and int(tokenizer_parity_ids) <= 0:
        raise ValueError("export report: the tokenizer parity compared no ids")
    if logits_parity_max_delta is not None and not (
            math.isfinite(logits_parity_max_delta)
            and logits_parity_max_delta >= 0.0):
        raise ValueError("export report: the logits-parity delta is "
                         f"{logits_parity_max_delta}, not a finite "
                         "non-negative number")
    if smf_hash is None:
        smf_hash = smf_content_hash(smf_path)
    report = {
        "schema": 1,
        "smf_hash": f"{smf_hash:016x}",
        "tokenizer_hash": (f"{content_hash.content_hash64(tokenizer_section):016x}"
                           if tokenizer_section else "0" * 16),
        "tokenizer_parity_checked": tokenizer_parity_ids is not None,
        "tokenizer_parity_ids": int(tokenizer_parity_ids or 0),
        "logits_parity_checked": logits_parity_max_delta is not None,
        "logits_parity_max_delta": float(logits_parity_max_delta or 0.0),
    }
    path = smf_path + EXPORT_REPORT_SUFFIX
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    return path


def tokenizer_parity(model_dir: str, smf_path: str, corpus_path: str,
                     tokenize_tool: str):
    """--tokenizer-parity: the reference tokenizer (the `tokenizers`
    package over the checkpoint's tokenizer.json) and the core's encoder
    (`seeml-tokenize` over the exported SMF's section) must produce the same
    ids for every line of `corpus_path` and for the file as one document.
    Returns (lines compared, ids compared); raises ValueError naming the
    first line that disagrees."""
    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        raise RuntimeError("--tokenizer-parity needs the `tokenizers` "
                           "package (pip install tokenizers)") from e
    import subprocess
    ref = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    with open(corpus_path, "rb") as f:
        raw = f.read()

    def core(*flags):
        """seeml-tokenize over the corpus file: the whole file as one
        document (ids one per line), or with --lines every line as its own
        document (one line of ids per input line). Two spawns for the whole
        run — each spawn loads the model, every payload included."""
        out = subprocess.run([tokenize_tool, smf_path, corpus_path, *flags],
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise ValueError(f"seeml-tokenize failed: {out.stderr.strip()}")
        return out.stdout

    texts = [raw] + [line for line in raw.split(b"\n")]
    per_line = core("--lines").split("\n")
    if per_line and per_line[-1] == "":
        per_line.pop()  # the newline after the last line's ids
    if len(per_line) != len(texts) - 1:
        raise ValueError(f"seeml-tokenize --lines printed {len(per_line)} lines "
                         f"for {len(texts) - 1} input lines")
    core_ids = [[int(x) for x in core().split()]] + [
        [int(x) for x in line.split()] for line in per_line]
    total = 0
    for i, blob in enumerate(texts):
        want = ref.encode(blob.decode("utf-8", errors="strict")).ids
        got = core_ids[i]
        if want != got:
            where = "the whole file" if i == 0 else f"line {i}"
            first = next((k for k in range(min(len(want), len(got)))
                          if want[k] != got[k]), min(len(want), len(got)))
            raise ValueError(
                f"tokenizer parity failed on {where}: id {first} is "
                f"{want[first] if first < len(want) else 'absent'} in the "
                f"reference and {got[first] if first < len(got) else 'absent'}"
                f" in the core ({len(want)} vs {len(got)} ids); the SMF "
                "tokenizer section is refused")
        total += len(want)
    return len(texts), total


def reference_decoder_logits(embedding, blocks, head, num_heads: int,
                             rope_base: float, tokens,
                             norm_eps: float = DEFAULT_NORM_EPS):
    """The SeeML decoder's semantics in NumPy: the forward the compiled
    plan executes (RMSNorm at the model's eps, interleaved RoPE with the
    kernel's frequency recurrence, causal softmax, SwiGLU), for parity
    checks. tokens: int array [B, S]; returns float32 logits [B, S, V]."""
    import numpy as np

    tok = np.asarray(tokens)
    B, S = tok.shape
    H = num_heads
    x = np.asarray(embedding, np.float32)[tok]  # [B, S, D]
    D = x.shape[-1]
    d = D // H

    def rmsnorm(v, g):
        rs = 1.0 / np.sqrt(np.mean(v.astype(np.float32) ** 2, axis=-1,
                                   keepdims=True) + np.float32(norm_eps))
        return (v * rs * g).astype(np.float32)

    # angle(s, c) = s * base^(-2c/d) by the kernel's multiplicative recurrence
    step = np.float32(rope_base) ** np.float32(-2.0 / d)
    freq = np.empty(d // 2, np.float32)
    f = np.float32(1.0)
    for c in range(d // 2):
        freq[c] = f
        f = np.float32(f * step)
    theta = np.arange(S, dtype=np.float32)[:, None] * freq[None, :]  # [S, d/2]
    cs, sn = np.cos(theta), np.sin(theta)

    def rope(v):  # [B, S, H*d]
        v = v.reshape(B, S, H, d)
        a, b = v[..., 0::2], v[..., 1::2]
        c_, s_ = cs[None, :, None, :], sn[None, :, None, :]
        out = np.empty_like(v)
        out[..., 0::2] = a * c_ - b * s_
        out[..., 1::2] = a * s_ + b * c_
        return out.reshape(B, S, H * d)

    mask = np.triu(np.ones((S, S), dtype=bool), 1)
    for blk in blocks:
        n1 = rmsnorm(x, blk["ln1_g"])
        q = n1 @ blk["wq"] + (blk["bq"] if "bq" in blk else 0)
        k = n1 @ blk["wk"] + (blk["bk"] if "bk" in blk else 0)
        v = n1 @ blk["wv"] + (blk["bv"] if "bv" in blk else 0)
        q, k = rope(q), rope(k)
        qh = q.reshape(B, S, H, d).transpose(0, 2, 1, 3)
        kh = k.reshape(B, S, H, d).transpose(0, 2, 1, 3)
        vh = v.reshape(B, S, H, d).transpose(0, 2, 1, 3)
        scores = (qh @ kh.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(d))
        scores = np.where(mask, np.float32(-np.inf), scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p = p / p.sum(axis=-1, keepdims=True)
        a = (p @ vh).transpose(0, 2, 1, 3).reshape(B, S, H * d)
        x = x + a @ blk["wo"]
        n2 = rmsnorm(x, blk["ln2_g"])
        g = n2 @ blk["w_gate"]
        u = n2 @ blk["w_up"]
        x = x + ((g / (1.0 + np.exp(-g))) * u) @ blk["w_down"]
    nf = rmsnorm(x, head["lnf_g"])
    return (nf @ head["w_head"]).astype(np.float32)


def read_smf_graph(path: str):
    """A written SMF file as its own bytes state it: {"version", "input",
    "output", "seq_len", "tensors": {name: the float32 array of its dims,
    for every constant}, "ops": [dicts with the builder's keys]}. The
    product's reader is compiler/frontend/ingressor/model_reader.cc; this
    one exists so that --hf-parity measures the file an export wrote and
    not the arrays it was written from. The arrays are views of a
    read-only mapping of the file."""
    import mmap
    import numpy as np

    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < formats.SMF_PREAMBLE.size:
            raise ValueError(f"{path} is too short to be an SMF file")
        blob = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    at = [formats.SMF_PREAMBLE.size]

    def rd(fmt):
        st = struct.Struct("<" + fmt)
        if at[0] + st.size > size:
            raise ValueError(f"{path} ends inside its metadata")
        values = st.unpack_from(blob, at[0])
        at[0] += st.size
        return values if len(values) > 1 else values[0]

    def text():
        n = rd("H")
        if at[0] + n > size:
            raise ValueError(f"{path} ends inside its metadata")
        s = bytes(blob[at[0]:at[0] + n]).decode("utf-8")
        at[0] += n
        return s

    magic, version, n_tensors, n_ops = formats.SMF_PREAMBLE.unpack_from(blob, 0)
    if magic != SMF_MAGIC:
        raise ValueError(f"{path} is not an SMF file")
    if not 3 <= version <= SMF_VERSION:
        raise ValueError(f"{path} is SMF v{version}: this reader knows v3 "
                         f"to v{SMF_VERSION}")
    graph = {"version": version, "input": text(), "output": text(),
             "seq_len": rd("Q"), "tensors": {}, "ops": []}
    if version >= 7:
        rd("QQ")  # the tokenizer section's place and size
    for _ in range(n_tensors):
        name = text()
        rank, flags = rd("BB")
        dims = [rd("q") for _ in range(rank)]
        offset, nbytes = rd("QQ")
        if not flags & 1:
            continue
        count = 1
        for d in dims:
            count *= d
        if (not dims or min(dims) <= 0 or nbytes != 4 * count
                or offset + nbytes > size):
            raise ValueError(f"{path}: tensor '{name}' is not {dims} f32 "
                             "values inside the file")
        graph["tensors"][name] = np.frombuffer(blob, "<f4", count,
                                               offset).reshape(dims)
    for _ in range(n_ops):
        op = {"kind": rd("B"), "name": text()}
        op["inputs"] = [text() for _ in range(rd("B"))]
        op["output"] = text()
        op["attr0"] = rd("I")
        op["attr1"] = rd("I") if version >= 5 else 0
        op["attr2"] = rd("I") if version >= 6 else 0
        graph["ops"].append(op)
    return graph


def smf_decoder_logits(path: str, tokens):
    """float32 logits [B, S, V]: the forward of the FILE's own op list, each
    op in the arithmetic of reference_decoder_logits — RMSNorm at the op's
    eps, interleaved RoPE at the op's base by the kernel's frequency
    recurrence, causal softmax, SiLU. Where reference_decoder_logits runs
    the decoder the arrays describe, this runs the graph that was written:
    a base on the wrong op, an operand wired to the wrong value, an
    attribute that did not reach the file all show here and nowhere else
    (reviews 2026-11-25, 2026-12-21). An op the decoder import does not
    write is refused: no parity can be claimed over a graph this cannot
    run."""
    import numpy as np

    graph = read_smf_graph(path)
    tok = np.asarray(tokens)
    if tok.ndim != 2:
        raise ValueError("tokens are [B, S]")
    B, S = tok.shape
    if graph["seq_len"] and graph["seq_len"] != S:
        raise ValueError(f"{path} was written for sequences of "
                         f"{graph['seq_len']}, not {S}")

    def f32_of(bits, default):
        return struct.unpack("<f", struct.pack("<I", bits))[0] if bits else default

    rotations = {}

    def rotation(d, base):  # angle(s, c) = s * base^(-2c/d), as the kernel
        if (d, base) not in rotations:
            step = np.float32(base) ** np.float32(-2.0 / d)
            freq = np.empty(d // 2, np.float32)
            f = np.float32(1.0)
            for c in range(d // 2):
                freq[c] = f
                f = np.float32(f * step)
            theta = np.arange(S, dtype=np.float32)[:, None] * freq[None, :]
            rotations[d, base] = (np.cos(theta), np.sin(theta))
        return rotations[d, base]

    mask = np.triu(np.ones((S, S), dtype=bool), 1)
    env = dict(graph["tensors"])
    env[graph["input"]] = tok
    for op in graph["ops"]:
        kind = op["kind"]
        if kind not in _FILE_FORWARD_ARITY:
            raise ValueError(f"{path}: op '{op['name']}' is of kind {kind}, "
                             "which the decoder import does not write")
        if len(op["inputs"]) != _FILE_FORWARD_ARITY[kind]:
            raise ValueError(f"{path}: op '{op['name']}' reads "
                             f"{len(op['inputs'])} values where its kind reads "
                             f"{_FILE_FORWARD_ARITY[kind]}")
        for name in op["inputs"]:
            if name not in env:
                raise ValueError(f"{path}: op '{op['name']}' reads '{name}', "
                                 "which nothing before it produced")
        if kind == OP_EMBEDDING and (op["inputs"][0] != graph["input"] or
                                     op["inputs"][1] not in graph["tensors"]):
            raise ValueError(f"{path}: embedding '{op['name']}' must read the "
                             "model's input and a constant table, not "
                             f"{op['inputs']}")
        width = env[op["inputs"][0]].shape[-1]
        if kind in (OP_ROPE, OP_ATTENTION) and (op["attr0"] < 1 or
                                                width % op["attr0"]):
            raise ValueError(f"{path}: op '{op['name']}' splits a width of "
                             f"{width} into {op['attr0']} heads")
        x = [env[name] for name in op["inputs"]]
        try:
            env[op["output"]] = _file_forward_op(np, op, x, B, S, mask,
                                                 rotation, f32_of)
        except (IndexError, KeyError, TypeError, ValueError,
                ZeroDivisionError) as e:
            # Whatever else a malformed graph does to the arithmetic is a
            # refusal too, never a traceback: --hf-parity withdraws an export
            # whose file it cannot run.
            raise ValueError(f"{path}: op '{op['name']}' (kind {kind}) cannot "
                             f"run: {type(e).__name__}: {e}") from e
    if graph["output"] not in env:
        raise ValueError(f"{path}: no op produces the output "
                         f"'{graph['output']}'")
    return np.asarray(env[graph["output"]]).astype(np.float32)



# The kinds the file forward runs, and how many values each reads.
_FILE_FORWARD_ARITY = {OP_EMBEDDING: 2, OP_MATMUL: 2, OP_ADDBIAS: 2, OP_ADD: 2,
                       OP_SILU: 1, OP_MUL: 2, OP_RMSNORM: 2, OP_ROPE: 1,
                       OP_ATTENTION: 3}


def _file_forward_op(np, op, x, B, S, mask, rotation, f32_of):
    """One op of smf_decoder_logits in reference_decoder_logits' arithmetic.
    Its kind, its operand count and its heads are checked by then."""
    kind = op["kind"]
    if kind == OP_EMBEDDING:  # {tokens, table}
        y = np.asarray(x[1], np.float32)[x[0]]
    elif kind == OP_MATMUL:
        y = x[0] @ x[1]
    elif kind in (OP_ADDBIAS, OP_ADD):
        y = x[0] + x[1]
    elif kind == OP_SILU:
        y = x[0] / (1.0 + np.exp(-x[0]))
    elif kind == OP_MUL:
        y = x[0] * x[1]
    elif kind == OP_RMSNORM:  # {x, gain}
        eps = f32_of(op["attr2"], DEFAULT_NORM_EPS)
        rs = 1.0 / np.sqrt(np.mean(x[0].astype(np.float32) ** 2, axis=-1,
                                   keepdims=True) + np.float32(eps))
        y = (x[0] * rs * x[1]).astype(np.float32)
    elif kind == OP_ROPE:
        H = op["attr0"]
        d = x[0].shape[-1] // H
        cs, sn = rotation(d, f32_of(op["attr1"], DEFAULT_ROPE_BASE))
        v = x[0].reshape(B, S, H, d)
        a, b = v[..., 0::2], v[..., 1::2]
        c_, s_ = cs[None, :, None, :], sn[None, :, None, :]
        y = np.empty_like(v)
        y[..., 0::2] = a * c_ - b * s_
        y[..., 1::2] = a * s_ + b * c_
        y = y.reshape(B, S, H * d)
    elif kind == OP_ATTENTION:  # {q, k, v}, causal
        H = op["attr0"]
        d = x[0].shape[-1] // H
        qh, kh, vh = (z.reshape(B, S, H, d).transpose(0, 2, 1, 3)
                      for z in x)
        scores = (qh @ kh.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(d))
        scores = np.where(mask, np.float32(-np.inf), scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p = p / p.sum(axis=-1, keepdims=True)
        y = (p @ vh).transpose(0, 2, 1, 3).reshape(B, S, H * d)
    return y


# What --hf-parity accepts: max |Δ logits| within this fraction of
# 1 + max |logits|. f32 forwards of the same function differ by rounding —
# SmolLM-135M reproduces transformers to 6.4e-05 on logits of order 10 — and
# a conversion that is wrong (a dropped bias, a rotation on the wrong
# tensor, a head repeated the other way) differs by the logits' own size.
HF_PARITY_RTOL = 1e-3


def hf_parity_problem(delta: float, scale: float):
    """None when a logits delta is parity, else why it is not. Until
    2026-11-25 any finite delta was recorded as a parity that had been
    checked; a report that says so now means the delta passed this."""
    import math
    bound = HF_PARITY_RTOL * (1.0 + scale)
    if math.isfinite(delta) and math.isfinite(scale) and 0.0 <= delta <= bound:
        return None
    return (f"the converted model does not reproduce transformers: max "
            f"|Δ logits| = {delta:.3g} against a bound of {bound:.3g} "
            f"({HF_PARITY_RTOL:g} × (1 + max |logits| {scale:.3g}))")


def hf_parity(model_dir: str, smf_path: str, batch: int = 2, seed: int = 0,
              seq_len=None):
    """(max |Δ logits|, max |logits|) between the forward of the SMF file
    the export wrote — its own op list, read back from its bytes
    (smf_decoder_logits) — and `transformers`' forward of the checkpoint,
    on seeded random tokens. Until 2026-12-22 the SeeML side was a forward
    of the converted arrays in memory: the figure was then recorded against
    the file's hash without the file having been read. Needs torch +
    transformers (tier 2)."""
    import numpy as np
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as e:
        raise RuntimeError("--hf-parity needs torch and transformers "
                           f"({e.name} is not installed)") from e

    graph = read_smf_graph(smf_path)
    embed = [op for op in graph["ops"] if op["kind"] == OP_EMBEDDING]
    if len(embed) != 1 or not graph["seq_len"]:
        raise ValueError(f"{smf_path} is not a token decoder: --hf-parity "
                         "feeds token ids to one embedding, sequence by "
                         "sequence")
    if len(embed[0]["inputs"]) != _FILE_FORWARD_ARITY[OP_EMBEDDING]:
        raise ValueError(f"{smf_path}: embedding '{embed[0]['name']}' reads "
                         f"{len(embed[0]['inputs'])} values where its kind "
                         f"reads {_FILE_FORWARD_ARITY[OP_EMBEDDING]}")
    try:  # transformers >= 5 spells the keyword `dtype`; older, `torch_dtype`
        model = AutoModelForCausalLM.from_pretrained(model_dir,
                                                     dtype=torch.float32)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir,
                                                     torch_dtype=torch.float32)
    model.eval()
    # The conditions come from the checkpoint and the export's request, not
    # from the file being certified: drawn from the file's own table and
    # header, a table written short or a sequence length written wrong was
    # never fed what it could not hold (review 2026-12-23).
    vocab = int(model.config.vocab_size)
    table = graph["tensors"].get(embed[0]["inputs"][1])
    if table is None or table.shape[0] != vocab:
        rows = "no constant table" if table is None else f"{table.shape[0]} rows"
        raise ValueError(f"{smf_path}: its embedding has {rows}; the "
                         f"checkpoint's vocabulary is {vocab}")
    if seq_len is not None and graph["seq_len"] != seq_len:
        raise ValueError(f"{smf_path} declares sequences of "
                         f"{graph['seq_len']}; the export asked for {seq_len}")
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab, (batch, seq_len or graph["seq_len"]),
                          dtype=np.int64)
    with torch.no_grad():
        want = model(torch.from_numpy(tokens)).logits.float().numpy()
    got = smf_decoder_logits(smf_path, tokens)
    return float(np.max(np.abs(got - want))), float(np.max(np.abs(want)))


def hf_parity_or_withdraw(model_dir: str, smf_path: str, seq_len=None):
    """--hf-parity as an export applies it to the file it wrote: hf_parity's
    (max |Δ logits|, max |logits|) when that is parity. Otherwise the export
    is withdrawn and ValueError raised, both when the delta is past the
    bound and when the file cannot be run or disagrees with the checkpoint
    or the export's sequence length (hf_parity's ValueError). Until
    2026-12-24 the second case exited 2, or raised a traceback, and left the
    file and the export's preliminary report (no parity checked) standing.
    A missing torch or transformers (RuntimeError) withdraws nothing: no
    proof was attempted, as with --tokenizer-parity's missing tool."""
    try:
        delta, scale = hf_parity(model_dir, smf_path, seq_len=seq_len)
    except ValueError as e:
        withdraw_export(smf_path)
        raise ValueError(f"{e}; the export is withdrawn") from e
    why = hf_parity_problem(delta, scale)
    if why:
        withdraw_export(smf_path)
        raise ValueError(f"{why}; the export is withdrawn")
    return delta, scale


def export_text_corpus(model_dir: str, text_path: str, out_path: str,
                       seq_len: int, vocab: int,
                       tokenizer_section: bytes = b""):
    """--text-corpus: tokenize a text file with the checkpoint's
    tokenizer.json and write consecutive (seq_len + 1)-token records
    (the remainder is dropped). Needs the `tokenizers` package (tier 2)."""
    try:
        import tokenizers  # noqa: F401
    except ImportError as e:
        raise RuntimeError("--text-corpus needs the `tokenizers` package "
                           "(pip install tokenizers)") from e
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_path):
        raise ValueError(f"{model_dir}: no tokenizer.json for --text-corpus")
    # SDS v3: the corpus names the tokenizer it was encoded by, when the
    # SMF carries the section (the same hash the plan binds to).
    tokenizer_hash = 0
    if tokenizer_section:
        tokenizer_hash = content_hash.content_hash64(tokenizer_section)
    records, total = text_corpus_records(tok_path, text_path, seq_len, vocab)
    n, rec = records.shape
    export_token_sds(records, out_path, tokenizer_hash=tokenizer_hash)
    print(f"text corpus: {total} tokens -> {n} records of {rec}"
          f"{f', tokenizer hash {tokenizer_hash:016x}' if tokenizer_hash else ''}",
          file=sys.stderr)


def text_corpus_records(tok_path: str, text_path: str, seq_len: int,
                        vocab: int):
    """(records int32 [n, seq_len + 1], tokens encoded): --text-corpus's
    records — the whole text through tokenizer.json, no BOS / EOS,
    consecutive windows, the remainder dropped. tool/distill_corpus.py
    takes its records from here, so a distilled corpus holds exactly
    these."""
    import numpy as np
    from tokenizers import Tokenizer
    with open(text_path, encoding="utf-8") as f:
        text = f.read()
    reference = Tokenizer.from_file(tok_path)
    # The corpus is the whole text. The section builder refuses a stored
    # truncation or padding; without the section (--no-tokenizer) nothing
    # has, so the reference encodes with both off.
    reference.no_truncation()
    reference.no_padding()
    # No BOS / EOS: a post-processor's template would add them.
    ids = np.asarray(reference.encode(text, add_special_tokens=False).ids,
                     dtype=np.int64)
    if ids.size and (ids.min() < 0 or ids.max() >= vocab):
        raise ValueError("tokenizer produced ids outside the model's vocab")
    rec = seq_len + 1
    n = ids.size // rec
    if n == 0:
        raise ValueError(f"{text_path}: {ids.size} tokens is fewer than one "
                         f"record of {rec}")
    return ids[:n * rec].reshape(n, rec).astype(np.int32), int(ids.size)


def _soft_temperature_bits(temperature) -> int:
    """The f32 bits of an SDS v4 corpus's temperature: finite, in
    [1e-3, 1e3] as an f32."""
    import numpy as np
    t = struct.unpack("<f", struct.pack("<f", float(temperature)))[0]
    lo = struct.unpack("<f", struct.pack("<f", formats.KL_TEMPERATURE_MIN))[0]
    hi = struct.unpack("<f", struct.pack("<f", formats.KL_TEMPERATURE_MAX))[0]
    if not (np.isfinite(t) and lo <= t <= hi):
        raise ValueError(f"export_token_sds: temperature {temperature} is not "
                         "a finite float in [1e-3, 1e3]")
    return formats.f32_bits(t)


def _soft_records(soft, n: int, s: int, first: int = 0):
    """export_token_sds's soft labels, checked as the readers check them
    (SDS v4, the corpus validity rules) and each position put in canonical
    order — probability descending, ties by ascending id, on the stored
    f32 values. Returns (ids, probs, rest, k, temperature f32 bits). The
    records are numbered from `first` in a refusal (a block of a corpus
    written in blocks)."""
    import numpy as np
    ids, probs, rest, temperature = soft
    ids, probs = np.asarray(ids), np.asarray(probs, dtype=np.float64)
    rest = np.asarray(rest, dtype=np.float64)
    if ids.ndim != 3 or ids.shape[:2] != (n, s) or probs.shape != ids.shape \
            or rest.shape != (n, s):
        raise ValueError(f"export_token_sds: soft labels must be ids and "
                         f"probs [N, S, k] and rest [N, S] with (N, S) = "
                         f"{(n, s)}")
    k = ids.shape[2]
    if not 1 <= k <= formats.SDS_SOFT_K_MAX:
        raise ValueError(f"export_token_sds: soft k {k} is not in [1, "
                         f"{formats.SDS_SOFT_K_MAX}]")
    t_bits = _soft_temperature_bits(temperature)
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("export_token_sds: soft ids must be integers")
    p32 = probs.astype("<f4")
    r32 = rest.astype("<f4")

    def refuse(bad, what):
        if bad.any():
            r, pos = (int(v) for v in np.argwhere(bad)[0])
            raise ValueError(f"export_token_sds: record {first + r} position "
                             f"{pos}: {what}")
    refuse(((ids < 0) | (ids > np.iinfo(np.int32).max)).any(axis=-1),
           "a soft id is not in [0, 2^31)")
    ranked = np.sort(ids, axis=-1)
    refuse((ranked[..., 1:] == ranked[..., :-1]).any(axis=-1),
           "the soft ids repeat")
    refuse((~np.isfinite(p32) | (p32 < 0) | (p32 > 1)).any(axis=-1),
           "a soft probability is not a finite value in [0, 1]")
    refuse(~np.isfinite(r32) | (r32 < 0) | (r32 > 1),
           "the rest mass is not a finite value in [0, 1]")
    total = p32.astype(np.float64).sum(axis=-1) + r32.astype(np.float64)
    refuse(np.abs(total - 1.0) > (k + 2) * 2.0 ** -22,
           "the soft probabilities and the rest mass do not sum to 1")
    order = np.lexsort((ids, -p32), axis=-1)
    return (np.take_along_axis(ids, order, -1).astype("<i4"),
            np.take_along_axis(p32, order, -1), r32, k, t_bits)


def export_sds(inputs, labels, path: str, label_kind: int = 1):
    """inputs: float32 array [N, D]; labels: int32 [N] (kind 1),
    float32 [N, L] (kind 2), or None (kind 0, distillation corpora)."""
    import numpy as np

    x = np.ascontiguousarray(np.asarray(inputs, dtype="<f4"))
    if x.ndim != 2:
        raise ValueError(f"export_sds: inputs must be [N, D], got shape "
                         f"{x.shape}")
    n, d = x.shape
    if labels is None:
        label_kind, label_dim, lab = 0, 0, None
    elif label_kind == 1:
        lab = np.asarray(labels)
        if not np.issubdtype(lab.dtype, np.integer):
            raise ValueError(
                "export_sds: label_kind=1 expects integer class labels; "
                "pass label_kind=2 for dense float targets")
        lab = lab.astype("<i4").reshape(n)
        label_dim = 0
    else:
        lab = np.asarray(labels, dtype="<f4").reshape(n, -1)
        label_dim = lab.shape[1]

    # Each record is the input row immediately followed by its label
    # (nothing for kind 0, one i32 for kind 1, `label_dim` f32 for kind 2).
    # A packed structured dtype is exactly that layout, so rows interleave
    # in NumPy and stream out in chunks — the same bytes as a per-row loop,
    # at memcpy speed and constant memory.
    if lab is None:
        record = None
    elif label_kind == 1:
        record = np.dtype([("x", "<f4", (d,)), ("y", "<i4")])
    else:
        record = np.dtype([("x", "<f4", (d,)), ("y", "<f4", (label_dim,))])

    with _atomic_output(path) as f:
        f.write(formats.SDS_HEADER.pack(SDS_MAGIC, 1, n, d, label_kind, 0, label_dim))
        for start in range(0, n, SDS_CHUNK_ROWS):
            end = min(n, start + SDS_CHUNK_ROWS)
            if record is None:
                f.write(_flat_bytes(x[start:end]))
            else:
                rows = np.empty(end - start, dtype=record)
                rows["x"] = x[start:end]
                rows["y"] = lab[start:end]
                f.write(_flat_bytes(rows))
    print(f"wrote {path} ({n} samples, input_dim={d}, label_kind={label_kind})")


def _soft_record_bytes(tokens, ids, probs, rest):
    """SDS v4 records (docs/formats.md) as one byte view: per record its i32
    tokens[S + 1], then the checked teacher block from _soft_records — i32
    ids[S * k], f32 probs[S * k], f32 rest[S]."""
    import numpy as np
    n, s, k = ids.shape
    rec = np.zeros(n, dtype=np.dtype([
        ("t", "<i4", (s + 1,)), ("i", "<i4", (s * k,)),
        ("p", "<f4", (s * k,)), ("r", "<f4", (s,))]))
    rec["t"], rec["i"] = tokens, ids.reshape(n, s * k)
    rec["p"], rec["r"] = probs.reshape(n, s * k), rest
    return _flat_bytes(rec)


def export_token_sds_soft_blocks(records, path: str, k: int, temperature,
                                 blocks, tokenizer_hash: int = 0):
    """export_token_sds(records, path, tokenizer_hash, soft=(ids, probs,
    rest, temperature)) with the teacher arriving in blocks and written as
    each arrives — the same bytes, without the whole corpus's teacher in
    memory (tool/distill_corpus.py: a million records at S = 512, k = 32
    is 64 GB of ids alone). The writer is then not the limit; the readers
    are: the compiler and the runner hold a corpus whole (docs/usage.md).

    `blocks` yields (ids [b, S, k], probs [b, S, k], rest [b, S]) for
    consecutive records, b >= 1, together exactly the N records. Each
    block is checked and put in canonical order as export_token_sds checks
    the whole (a refusal names the record's index in the corpus). The file
    is staged and renamed into place only when every block has been
    written, so any failure — a refused block, a short iterable, an
    exception the iterable itself raises — leaves `path` as it was."""
    import numpy as np
    a = _token_records(records)
    n, s = a.shape[0], a.shape[1] - 1
    if not 1 <= k <= formats.SDS_SOFT_K_MAX:
        raise ValueError(f"export_token_sds: soft k {k} is not in [1, "
                         f"{formats.SDS_SOFT_K_MAX}]")
    t_bits = _soft_temperature_bits(temperature)
    with _atomic_output(path) as f:
        f.write(formats.SDS_HEADER.pack(SDS_MAGIC, 4, n, s, 1, 1, 0))
        f.write(formats.SDS_HEADER_V3_TAIL.pack(
            int(tokenizer_hash), formats.SDS_FLAG_SOFT_LABELS, k, t_bits))
        at = 0
        for ids, probs, rest in blocks:
            b = len(ids)
            if not 1 <= b <= n - at:
                raise ValueError(f"export_token_sds: a soft block of {b} "
                                 f"records at record {at} of {n}")
            kb = np.shape(ids)[-1]
            if kb != k:
                raise ValueError(f"export_token_sds: a soft block of k {kb} "
                                 f"in a corpus of k {k}")
            i, p, r, _, _ = _soft_records((ids, probs, rest, temperature),
                                          b, s, first=at)
            f.write(_soft_record_bytes(a[at:at + b], i, p, r))
            at += b
        if at != n:
            raise ValueError(f"export_token_sds: the soft blocks cover {at} "
                             f"of {n} records")
    print(f"wrote {path} ({n} records, seq_len={s}, token-native, soft "
          f"k={k}, SDS v4)")


def _token_records(records):
    """export_token_sds's records, checked: integer token ids (exact
    integers in a float dtype too) that fit int32, none negative, shaped
    [N >= 1, S + 1 >= 2]. Returns them as a C-contiguous <i4 array."""
    import numpy as np

    raw = np.asarray(records)
    if np.issubdtype(raw.dtype, np.floating):
        # A float array here is almost always a mistake (a logits/embedding
        # array handed where ids belong); silently truncating 3.7 → 3 would
        # train on garbage labels. Exact integers in float dtype are fine.
        if not np.all(np.isfinite(raw)) or not np.all(np.mod(raw, 1) == 0):
            raise ValueError("export_token_sds: records must be integer "
                             "token ids (got non-integral float values)")
    elif not (np.issubdtype(raw.dtype, np.integer) or raw.size == 0):
        raise ValueError("export_token_sds: records must be integer token "
                         f"ids (got dtype {raw.dtype})")
    if raw.size and (raw.max() > np.iinfo(np.int32).max or
                     raw.min() < np.iinfo(np.int32).min):
        raise ValueError("export_token_sds: token id does not fit int32")
    a = np.ascontiguousarray(raw.astype("<i4", copy=False))
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError("export_token_sds: records must be [N, seq_len + 1]")
    if a.shape[0] == 0:
        raise ValueError("export_token_sds: no records — an empty corpus "
                         "would only fail later, at on-device load")
    if (a < 0).any():
        raise ValueError("export_token_sds: negative token id")
    return a


def export_token_sds(records, path: str, tokenizer_hash: int = 0,
                     mask=None, soft=None):
    """Export a token corpus to SDS v2 (for token-native SMF v4 models),
    or v3 when it names its tokenizer or carries a loss mask.

    `records`: int32 array [N, S + 1] — N training records of S + 1 token
    ids each, where S is the model's compiled seq_len. No labels are
    stored: the runtime derives next-token class labels from the shifted
    view (record[1:] labels record[:-1]). `tokenizer_hash` is the identity
    of the SMF tokenizer section the ids came from (0 = unnamed); `mask`,
    a [N, S] array of 0 / 1, names the positions whose next token the loss
    counts — every record must keep at least one (S3 #149). Either makes
    the file v3; a plain corpus stays the v2 bytes it always was.

    `soft` = (ids int [N, S, k], probs [N, S, k], rest [N, S], temperature)
    is a teacher's next-token distribution per position (context
    distillation, tool/distill_corpus.py): the k kept ids, their
    probabilities and the rest mass, taken at `temperature`. It makes the
    file v4 and is checked as the readers check it; each position is
    written in canonical order. Not with a mask (not yet).
    """
    import numpy as np

    a = _token_records(records)
    n, s = a.shape[0], a.shape[1] - 1
    m = None
    if mask is not None:
        m = np.ascontiguousarray(np.asarray(mask))
        if m.shape != (n, s):
            raise ValueError(f"export_token_sds: mask must be [N, seq_len] = "
                             f"{(n, s)}, got {m.shape}")
        if not np.isin(m, (0, 1)).all():
            raise ValueError("export_token_sds: mask values must be 0 or 1")
        targets = m.astype(bool).any(axis=1)
        if not targets.all():
            bad = int(np.flatnonzero(~targets)[0])
            raise ValueError(f"export_token_sds: record {bad} carries no "
                             "target position")
        m = m.astype(np.uint8)
    if soft is not None and m is not None:
        raise ValueError("export_token_sds: a soft-labelled corpus carries no "
                         "loss mask (not yet)")
    version = 3 if (tokenizer_hash or m is not None) else 2
    if soft is not None:
        ids, probs, rest, k, t_bits = _soft_records(soft, n, s)
        version = 4
    with _atomic_output(path) as f:
        f.write(formats.SDS_HEADER.pack(SDS_MAGIC, version, n, s, 1, 1, 0))
        if version == 4:
            f.write(formats.SDS_HEADER_V3_TAIL.pack(
                int(tokenizer_hash), formats.SDS_FLAG_SOFT_LABELS, k, t_bits))
        elif version >= 3:
            f.write(formats.SDS_HEADER_V3_TAIL.pack(
                int(tokenizer_hash), formats.SDS_FLAG_MASKED if m is not None
                else 0, 0, 0))
        if soft is not None:
            f.write(_soft_record_bytes(a, ids, probs, rest))
        elif m is None:
            f.write(_flat_bytes(a))
        else:
            pad = formats.sds_mask_bytes(s)
            rec = np.zeros(n, dtype=np.dtype([("t", "<i4", (s + 1,)),
                                              ("m", "u1", (pad,))]))
            rec["t"] = a
            rec["m"][:, :s] = m
            f.write(_flat_bytes(rec))
    print(f"wrote {path} ({n} records, seq_len={s}, token-native"
          f"{', masked' if m is not None else ''}"
          f"{f', soft k={k}' if soft is not None else ''}, SDS v{version})")


def _demo(out_dir: str, width: int = 32, depth: int = 1, samples: int = 2048,
          seed: int = 0, corpus_kind: str = "class"):
    import numpy as np
    import torch
    import torch.nn as nn

    def mlp(w):
        layers = [nn.Linear(16, w), nn.ReLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(w, w), nn.ReLU()]
        return nn.Sequential(*layers, nn.Linear(w, 4))

    # One seed, student drawn before teacher — the classic defaults
    # (width=32, depth=1, seed=0) reproduce the original demo byte-for-byte.
    torch.manual_seed(seed)
    export_smf(mlp(width), f"{out_dir}/model.smf")
    export_smf(mlp(2 * width), f"{out_dir}/teacher.smf")

    rng = np.random.default_rng(seed)
    x = rng.standard_normal((samples, 16), dtype=np.float32)
    y = (x[:, :4].sum(axis=1) > 0).astype(np.int32) + 2 * (x[:, 0] > 0)
    if corpus_kind == "class":
        export_sds(x, y, f"{out_dir}/corpus.sds")
    elif corpus_kind == "dense":
        export_sds(x, np.eye(4, dtype=np.float32)[y], f"{out_dir}/corpus.sds",
                   label_kind=2)
    else:  # "none": unlabeled — the corpus a --loss kl distillation wants
        export_sds(x, None, f"{out_dir}/corpus.sds")


def _demo_decoder(out_dir: str, vocab: int = 50, dim: int = 32,
                  heads: int = 4, seq: int = 8, ffn: int = 0,
                  blocks_n: int = 2, samples: int = 192, seed: int = 0,
                  rope_base: float = DEFAULT_ROPE_BASE,
                  norm_eps: float = DEFAULT_NORM_EPS):
    """A tiny token-native decoder plus a corpus it can actually learn:
    a cyclic-successor language where token t is always followed by
    (t + 3) % vocab. Needs NumPy only — no PyTorch."""
    import numpy as np

    rng = np.random.default_rng(seed)
    ffn = ffn or 2 * dim  # classic defaults (dim=32) give the original 64

    def mat(rows, cols):
        return (rng.standard_normal((rows, cols)) * 0.15).astype(np.float32)

    blocks = [{
        "ln1_g": np.ones(dim, np.float32), "wq": mat(dim, dim),
        "wk": mat(dim, dim), "wv": mat(dim, dim), "wo": mat(dim, dim),
        "ln2_g": np.ones(dim, np.float32), "w_gate": mat(dim, ffn),
        "w_up": mat(dim, ffn), "w_down": mat(ffn, dim),
    } for _ in range(blocks_n)]
    head = {"lnf_g": np.ones(dim, np.float32), "w_head": mat(dim, vocab)}
    emb = (rng.standard_normal((vocab, dim)) * 0.5).astype(np.float32)
    export_token_decoder_smf(emb, blocks, head, f"{out_dir}/decoder.smf",
                             seq_len=seq, num_heads=heads, rope_base=rope_base,
                             norm_eps=norm_eps)

    starts = rng.integers(0, vocab, samples)
    records = (starts[:, None] + 3 * np.arange(seq + 1)) % vocab
    export_token_sds(records.astype(np.int32),
                     f"{out_dir}/decoder_corpus.sds")
    print(f"try: seeml-update-compile --source {out_dir}/decoder.smf"
          f" --out {out_dir}/pkg/ --data-batch {4 * seq} --loss xent"
          " --lora-rank 4 --lora-alpha 8 --optimizer adamw --lr 2e-3"
          " --steps 600 --build")


def _export_corpus(data_path: str, out_path: str):
    """Convert a .npz (or a bare .npy of token records) into an SDS corpus."""
    import numpy as np

    if data_path.endswith(".npy"):
        export_token_sds(np.load(data_path), out_path)
        return
    z = np.load(data_path)
    names = set(z.files)
    if "records" in names:
        export_token_sds(z["records"], out_path)
    elif "inputs" in names:
        labels = z["labels"] if "labels" in names else None
        if labels is None:
            export_sds(z["inputs"], None, out_path)
        else:
            kind = 1 if np.issubdtype(labels.dtype, np.integer) else 2
            export_sds(z["inputs"], labels, out_path, label_kind=kind)
    else:
        raise ValueError("--corpus: expected array 'records' (token ids) or "
                         f"'inputs' (+ optional 'labels') in {data_path}, "
                         f"found {sorted(names)}")


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", metavar="OUT_DIR",
                        help="emit a demo model/teacher/corpus into OUT_DIR")
    parser.add_argument("--demo-decoder", metavar="OUT_DIR",
                        help="emit a token-native demo decoder/corpus "
                             "into OUT_DIR (NumPy only, no PyTorch)")
    parser.add_argument("--corpus", nargs=2, metavar=("DATA", "OUT_SDS"),
                        help="convert a .npz/.npy into an SDS corpus "
                             "(see the usage text above)")
    parser.add_argument("--hf", nargs=2, metavar=("MODEL_DIR", "OUT_SMF"),
                        help="import a Llama-class Hugging Face checkpoint "
                             "directory (llama / qwen2 / SmolLM2; config.json "
                             "+ safetensors) as a token-native decoder; needs "
                             "--seq-len; NumPy only")
    parser.add_argument("--allow-eps-drift", action="store_true",
                        help="--hf only: accepted for old scripts and "
                             "ignored — rms_norm_eps is carried (SMF v6)")
    parser.add_argument("--hf-parity", action="store_true",
                        help="--hf only: after the export, compare the "
                             "forward of the written file's own op list, in "
                             "SeeML's arithmetic, against transformers "
                             "(needs torch + transformers); a "
                             "delta above 1e-3 x (1 + max |logits|) "
                             "withdraws the export")
    parser.add_argument("--no-tokenizer", action="store_true",
                        help="--hf only: export without the SMF tokenizer "
                             "section (SMF v7; the default writes it from "
                             "the checkpoint's tokenizer.json and refuses "
                             "a tokenizer the core does not implement)")
    parser.add_argument("--tokenizer-parity", action="store_true",
                        help="--hf only: after the export, hold the core's "
                             "encoder (build/seeml-tokenize over the SMF) to "
                             "the `tokenizers` package on the golden corpus "
                             "test/fixtures/tokenizer/adversarial.txt; a "
                             "disagreement removes the export")
    parser.add_argument("--text-corpus", nargs=2,
                        metavar=("TEXT", "OUT_SDS"),
                        help="--hf only: tokenize a UTF-8 text file with the "
                             "checkpoint's tokenizer.json into (seq-len + 1)"
                             "-token records (needs the tokenizers package)")
    parser.add_argument("--seed", type=int, metavar="N",
                        help="demo RNG seed for weights and corpora (0)")
    parser.add_argument("--samples", type=int, metavar="N",
                        help="demo corpus size: samples for --demo (2048), "
                             "records for --demo-decoder (192)")
    parser.add_argument("--width", type=int, metavar="N",
                        help="hidden width for --demo (32), model dim for "
                             "--demo-decoder (32)")
    parser.add_argument("--depth", type=int, metavar="N",
                        help="--demo only: hidden Linear+ReLU layers (1)")
    parser.add_argument("--corpus-kind", choices=("class", "dense", "none"),
                        help="--demo only: labels — int32 classes for xent, "
                             "one-hot floats for mse, none for distillation "
                             "(class)")
    parser.add_argument("--vocab", type=int, metavar="N",
                        help="--demo-decoder only: vocabulary size (50)")
    parser.add_argument("--heads", type=int, metavar="N",
                        help="--demo-decoder only: attention heads (4)")
    parser.add_argument("--seq-len", type=int, metavar="N",
                        help="compiled sequence length: --demo-decoder (8) "
                             "or --hf (required)")
    parser.add_argument("--blocks", type=int, metavar="N",
                        help="--demo-decoder only: decoder blocks (2)")
    parser.add_argument("--ffn", type=int, metavar="N",
                        help="--demo-decoder only: FFN width (2x width)")
    parser.add_argument("--rope-base", type=float, metavar="THETA",
                        help="--demo-decoder only: rotary base θ (HF "
                             "rope_theta; default 10000 — 500000 for Llama 3, "
                             "1000000 for Qwen)")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.rope_base is not None:
        try:
            _rope_base_bits(args.rope_base)
        except ValueError as e:
            parser.error(f"--rope-base: {e}")

    if not (args.demo or args.demo_decoder or args.corpus or args.hf):
        parser.print_help()
        sys.exit(0)

    # Strict-CLI discipline, as in seeml-update-compile: a knob that cannot
    # apply to the requested mode is a hard error (exit 2), never silently
    # ignored — a demo you didn't mean to configure is worse than one that
    # refuses to start.
    def _require(mode_ok, mode_name, **flags):
        for name, value in flags.items():
            if value is not None and not mode_ok:
                parser.error(f"--{name.replace('_', '-')} requires "
                             f"{mode_name}")
    _require(args.demo, "--demo",
             depth=args.depth, corpus_kind=args.corpus_kind)
    _require(args.demo_decoder, "--demo-decoder", vocab=args.vocab,
             heads=args.heads, blocks=args.blocks, ffn=args.ffn,
             rope_base=args.rope_base)
    _require(args.demo_decoder or args.hf, "--demo-decoder or --hf",
             seq_len=args.seq_len)
    _require(args.hf, "--hf",
             allow_eps_drift=args.allow_eps_drift or None,
             hf_parity=args.hf_parity or None, text_corpus=args.text_corpus,
             no_tokenizer=args.no_tokenizer or None,
             tokenizer_parity=args.tokenizer_parity or None)
    if args.tokenizer_parity and args.no_tokenizer:
        parser.error("--tokenizer-parity needs the tokenizer section "
                     "(drop --no-tokenizer)")
    if args.hf and args.seq_len is None:
        parser.error("--hf requires --seq-len (the compiled sequence length)")
    _require(args.demo or args.demo_decoder, "--demo or --demo-decoder",
             width=args.width, samples=args.samples, seed=args.seed)
    for name in ("samples", "width", "depth", "vocab", "heads", "seq_len",
                 "blocks", "ffn"):
        v = getattr(args, name)
        if v is not None and v < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1, got {v}")

    import os

    if args.demo:
        os.makedirs(args.demo, exist_ok=True)
        _demo(args.demo, width=args.width or 32, depth=args.depth or 1,
              samples=args.samples or 2048,
              seed=args.seed if args.seed is not None else 0,
              corpus_kind=args.corpus_kind or "class")
    if args.demo_decoder:
        dim, heads = args.width or 32, args.heads or 4
        if dim % heads != 0 or (dim // heads) % 2 != 0:
            parser.error(f"--width {dim} with --heads {heads}: width must "
                         "divide into heads with an even head width "
                         "(RoPE pairs)")
        os.makedirs(args.demo_decoder, exist_ok=True)
        _demo_decoder(args.demo_decoder, vocab=args.vocab or 50, dim=dim,
                      heads=heads, seq=args.seq_len or 8, ffn=args.ffn or 0,
                      blocks_n=args.blocks or 2, samples=args.samples or 192,
                      seed=args.seed if args.seed is not None else 0,
                      rope_base=(args.rope_base if args.rope_base is not None
                                 else DEFAULT_ROPE_BASE))
    if args.corpus:
        _export_corpus(args.corpus[0], args.corpus[1])
    if args.hf:
        try:
            conv = export_hf_decoder(args.hf[0], args.hf[1], args.seq_len,
                                     allow_eps_drift=args.allow_eps_drift,
                                     tokenizer=not args.no_tokenizer)
            parity_ids = logits_delta = None
            if args.tokenizer_parity:
                repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                tool = os.path.join(os.environ.get("SEEML_BUILD_DIR",
                                                   os.path.join(repo, "build")),
                                    "seeml-tokenize")
                if not os.path.isfile(tool):
                    raise RuntimeError(f"--tokenizer-parity needs {tool} "
                                       "(build the tree first)")
                corpus = os.path.join(repo, "test", "fixtures", "tokenizer",
                                      "adversarial.txt")
                try:
                    n, ids = tokenizer_parity(args.hf[0], args.hf[1], corpus,
                                              tool)
                except ValueError:
                    withdraw_export(args.hf[1])
                    raise
                parity_ids = ids
                print(f"tokenizer parity: {n} strings, {ids} ids, the core "
                      "and the reference agree", file=sys.stderr)
            if args.text_corpus:
                export_text_corpus(args.hf[0], args.text_corpus[0],
                                   args.text_corpus[1], args.seq_len,
                                   conv["vocab"],
                                   tokenizer_section=conv["tokenizer_section"])
            if args.hf_parity:
                delta, scale = hf_parity_or_withdraw(args.hf[0], args.hf[1],
                                                     seq_len=args.seq_len)
                logits_delta = delta
                print(f"hf parity: max |Δ logits| = {delta:.3g} "
                      f"(max |logits| {scale:.3g}), the written file's "
                      "graph vs transformers", file=sys.stderr)
            # The report the compiler verifies (S4 #150), with what this
            # export proved. A figure no report can state (a non-finite
            # logit delta) is a proof that failed: the export is withdrawn,
            # not left beside the report that says nothing was run.
            try:
                path = write_export_report(
                    args.hf[1], conv["tokenizer_section"],
                    tokenizer_parity_ids=parity_ids,
                    logits_parity_max_delta=logits_delta,
                    smf_hash=conv["smf_hash"])
            except ValueError as e:
                withdraw_export(args.hf[1])
                raise ValueError(f"{e}; the export is withdrawn") from e
            print(f"wrote {path} (the export report: tokenizer parity "
                  f"{'run' if parity_ids is not None else 'not run'}, logits "
                  f"parity {'run' if logits_delta is not None else 'not run'})",
                  file=sys.stderr)
        except (ValueError, RuntimeError) as e:
            print(f"export_model.py: --hf: {e}", file=sys.stderr)
            sys.exit(2)
