#!/usr/bin/env python3
"""The frontier harness (F1, #129): real `torch.compile` and MLX-LM LoRA
runs on the same host, model, corpus, split, adapted set and tokens per step
as SeeML's emitted package — the measurement the Frontier Outlook's
asterisks became on 2026-09-22 — as one tool with the parity rules pinned.

Subcommands (each writes one JSON report in seeml-bench's units):

  synth    --shape dec_wide --corpus TEXT --out DIR
                                             a seeded random-init Llama checkpoint at
                                             a named frontier shape, with a BPE
                                             tokenizer of its vocabulary trained on
                                             TEXT: the one HF directory every stack
                                             loads for a shape that exists only as a
                                             SeeML fixture
  records  MODEL_DIR TEXT --seq-len S        the exact records every row trains on
  torch    --model-dir D --corpus TEXT ...    a PyTorch LoRA loop, eager or
                                             torch.compile, cpu or mps, f32 or bf16
  mlx      --model-dir D --corpus TEXT ...    mlx_lm's own LoRA trainer on the same
                                             records, bf16 or true f32
  seeml    --package PKG --model SMF --data SDS --backend cpu|metal
                                             the emitted model_update, timed by
                                             its own step clock over lo / hi runs
                                             and a quality run
  matrix   PLAN.json --out REPORT.json       the rows above, strictly serial, then
                                             the parity checks
  check    REPORT.json                       the parity checks on a report (exit 3
                                             on a refusal)

The parity rules — each one a comparison that was silently wrong before it
was written down (the 2026-09-22 Frontier Harness report, §6):

  1. Records: TEXT tokenized with the checkpoint's tokenizer.json, no BOS /
     EOS, consecutive (S + 1)-id records, the remainder dropped — exactly
     `export_model.py --text-corpus`; the tail floor(0.1 n) records held out
     — exactly `dataset.cc`. Same ids in every stack, checked by hash.
  2. Adapted set: the seven projections of every layer AND the LM head —
     SeeML's `--hf` importer writes the tied head as its own weight and
     adapts it. Rank and the scale (--scaling, as the compiler's
     --lora-scaling: alpha / r by default, or alpha / sqrt(r)) are the
     plan's, and every row that records its scale must record the same
     one. The adapter parameter count of every row must equal the SeeML
     report's up to the k/v expansion SeeML's GQA-to-MHA repeat implies
     (`expected_adapter_params`).
  3. Optimizer: AdamW with BIAS CORRECTION (mlx.optimizers.AdamW defaults to
     none, which triples the first update), weight decay 0.01, constant LR,
     no clipping (SeeML clips per tensor, so any clip breaks parity).
  4. Precision named on every row and cast EXPLICITLY: SmolLM-135M's
     safetensors are stored F32 under a bfloat16 config, and mlx_lm loads
     what is stored; an MLX "f32" row is true f32 only under
     MLX_ENABLE_TF32=0 (the default matmul is TF32-class); a torch bf16 row
     keeps f32 adapters.
  5. Step-0 validation loss over the SAME records must agree across the
     f32 / bf16-base rows (B = 0, so every stack starts from the checkpoint);
     an int8-base row is expected to sit above them and is labelled so.
     mlx_lm's own `evaluate` drops the ragged tail of the validation set, so
     the harness scores the validation set itself, over every record.
  6. Timing: torch's median step after a stated warm-up (the compile is
     reported, not hidden); MLX's `It/sec` from its own trainer; SeeML's
     median of the package binary's own step clocks (the
     `runtime.measured_step_ms` of every lo, hi and quality run). The
     steps-regression slope (hi - lo and hi - quality, whole-process wall
     times) is recorded beside it as a cross-check, with a NOTE when the two
     differ by more than 10 %: at few repeats the slope carries the runs'
     lifecycle variance (load, evaluation, commit), which is not steps. It
     is the step only for a runner that reports no clock. Threads: an
     explicit --threads, else $SEEML_THREADS, else every core — one rule
     for the torch row (`torch.set_num_threads`) and the SeeML row (the
     runner's SEEML_THREADS), and the resolved count is on the row.

Tier 2 (torch / mlx / transformers / tokenizers) for the framework rows;
the seeml and check subcommands are standard library. Nothing here is
imported by the compiler or the runtime, and nothing here ships.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import time

REPORT_SCHEMA = 1
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
           "down_proj")
MLX_KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
            "mlp.down_proj"]


# --- Rule 1: the records ------------------------------------------------------

def lora_scale(args):
    """The adapter scale of a reference row: the compiler's LoRASpec::Scale()
    for the same --scaling (rule 2)."""
    r = float(args.rank)
    return args.alpha / (r ** 0.5 if args.scaling == "alpha_over_sqrt_r" else r)


def load_records(model_dir, text_path, seq_len):
    """np.int64 [n, seq_len + 1] — export_model.py --text-corpus's records."""
    import numpy as np
    from tokenizers import Tokenizer
    reference = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    reference.no_truncation()  # the whole text, as the exporter encodes it
    reference.no_padding()
    with open(text_path, encoding="utf-8") as f:  # no BOS / EOS, as there
        ids = reference.encode(f.read(), add_special_tokens=False).ids
    rec = seq_len + 1
    n = len(ids) // rec
    return np.asarray(ids[: n * rec], dtype=np.int64).reshape(n, rec)


def split_tail(records, val_frac=0.1):
    """dataset.cc: val_n = floor(n * frac) clamped to [1, n - 1]; the TAIL."""
    n = len(records)
    val_n = min(max(int(n * val_frac), 1), n - 1)
    return records[: n - val_n], records[n - val_n:]


def records_digest(records):
    return hashlib.sha256(records.astype("<i4").tobytes()).hexdigest()[:16]


# --- Context distillation: the sparse teacher's objective ---------------------

def load_soft_labels(np, path, records):
    """(ids int64 [n, S, k], probs [n, S, k], rest [n, S], T) of an SDS v4
    corpus — tool/distill_corpus.py's teacher, read and validated by the
    oracle's reader — for a row whose records are `records`: the corpus's
    token ids must be those records (by digest), so the teacher's position
    s is the row's position s. T is the corpus's f32 temperature."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import frontier_exec as fe
    try:
        corpus = fe.Corpus(np, path)
    except fe.PlanError as e:
        raise SystemExit(f"frontier_run: --soft-labels: {e}")
    if not corpus.soft_k:
        raise SystemExit(f"frontier_run: --soft-labels {path}: the corpus "
                         "carries no teacher (not an SDS v4 soft corpus)")
    if sds_records_digest(path) != records_digest(records):
        raise SystemExit(f"frontier_run: --soft-labels {path}: the corpus "
                         "holds other records than this row's (digest "
                         f"{sds_records_digest(path)}, the row's "
                         f"{records_digest(records)})")
    return (corpus.soft_ids.astype(np.int64), corpus.soft_probs,
            corpus.soft_rest, fe.bits_f32(corpus.soft_temperature_bits))


SEGMENT_MASK_OPCODES = {56: "attn.fwd.seg", 57: "attn.fwd.tiled.seg"}


def refuse_segment_mask(package):
    """A row beside a package is its twin only if the package's attention is
    this row's: unmasked. --data lets the default --segment-mask auto turn
    the mask on for a corpus whose windows hold more than one document (under
    the cross-entropy; a ctx-kl plan is never masked), and then the two
    attentions differ for a reason that is not the row's."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import frontier_exec as fe
    path = os.path.join(package, "update_plan.seeu")
    with open(path, "rb") as f:
        plan = fe.Plan(f.read(), path)
    masked = sorted({SEGMENT_MASK_OPCODES[i.opcode]
                     for i in plan.sections["train"]
                     if i.opcode in SEGMENT_MASK_OPCODES})
    if masked:
        raise SystemExit(
            f"frontier_run: --seeml-package {package}: its train program "
            f"masks attention at document boundaries ({', '.join(masked)}) "
            "and this row does not; recompile it with --segment-mask off")


def soft_bucket_kl(torch, logits, ids, probs, rest, temperature):
    """Per-row context-distillation loss [N] of logits [N, C] against a
    sparse teacher (ids [N, k], probs [N, k], rest [N]): the KL over the
    k + 1 buckets times T^2 (docs/compiler.md, "Context distillation": the
    compiled plan's ctx-kl),

        T^2 [ sum_j p_j (log p_j - log q_j) + r (log r - log q_R) ],

    q = softmax(z / T), q_R the student's mass off the kept ids, taken in
    the log domain as the logsumexp of the logits with the k ids masked
    out, minus the row's (never 1 - sum q_j). 0 log 0 = 0 for a zero slot,
    and a row with r = 0 has no rest term: its value is selected away, and
    at k = C, where the masked logsumexp is over no class at all, the NaN
    its backward makes falls on scattered entries only, which pass no
    gradient to the logits. The mean over rows is the plan's loss.

    The device takes q_R in the log domain only where the f32 q it stores
    cannot hold it (a rest mass below 2^-80; kernels::kCtxKlRestFloor), and
    from that sum elsewhere: the same objective, finite on the same rows."""
    z = logits / temperature
    lse = torch.logsumexp(z, -1)
    top = (torch.xlogy(probs, probs) -
           probs * (z.gather(-1, ids) - lse.unsqueeze(-1))).sum(-1)
    log_q_rest = torch.logsumexp(z.scatter(-1, ids, -math.inf), -1) - lse
    tail = torch.where(rest > 0, torch.xlogy(rest, rest) - rest * log_q_rest,
                       torch.zeros_like(rest))
    return temperature * temperature * (top + tail)


def expand_kv_heads(model):
    """Grouped-query attention -> full multi-head, in place: each key/value
    head's rows are repeated once per query head it serves, as
    export_model.py's --hf import does (SeeML has no grouped attention), so
    an adapter on k_proj / v_proj is hidden -> hidden here as it is there.
    The function computed is unchanged. Returns the number of projections
    replaced (0 for a model that is already multi-head)."""
    import torch
    import torch.nn as nn
    replaced = 0
    for layer in model.model.layers:
        attn = layer.self_attn
        groups = int(getattr(attn, "num_key_value_groups", 1))
        if groups == 1:
            continue
        d = attn.head_dim
        for name in ("k_proj", "v_proj"):
            old = getattr(attn, name)
            heads = old.out_features // d
            wide = nn.Linear(old.in_features, heads * groups * d,
                             bias=old.bias is not None,
                             device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                wide.weight.copy_(
                    old.weight.view(heads, d, old.in_features)
                    .repeat_interleave(groups, dim=0)
                    .reshape(heads * groups * d, old.in_features))
                if old.bias is not None:
                    wide.bias.copy_(old.bias.view(heads, d)
                                    .repeat_interleave(groups, dim=0).reshape(-1))
            for prm in wide.parameters():
                prm.requires_grad_(False)
            setattr(attn, name, wide)
            replaced += 1
        attn.num_key_value_groups = 1
    return replaced


def seeml_order(n, seed):
    """Record indices in the order SeeML's feeder serves `n` training
    records under --seed: frontier_exec.py's port of the C++ shuffle (a fresh
    Fisher-Yates permutation per epoch from one splitmix64 stream), not a
    second copy of it. An endless generator."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import frontier_exec as fe

    feeder = fe.Corpus.__new__(fe.Corpus)  # the shuffle alone: no file behind it
    feeder.num_samples, feeder.cursor, feeder.order = n, 0, None
    feeder.enable_shuffle(seed)
    while True:
        yield feeder._next()


# The compiler's adapter order within a decoder block, and the head last
# (compiler/analysis/algebra/lora_grafter.cc grafts in this order; the
# compile report's `adapters` list shows it).
SEEML_ADAPTER_ORDER = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                       "up_proj", "down_proj")


def seeml_adapter_index(layer, name, layers):
    """The compiler's index of one adapter: block by block in
    SEEML_ADAPTER_ORDER, then the head (name 'lm_head')."""
    if name == "lm_head":
        return layers * len(SEEML_ADAPTER_ORDER)
    return layer * len(SEEML_ADAPTER_ORDER) + SEEML_ADAPTER_ORDER.index(name)


def seeml_b_columns(np, name, b, head_dim, to_seeml):
    """An adapter's B [r, m] between this harness's column order and
    SeeML's. They differ for q_proj and k_proj alone: export_model.py --hf
    stores those projections' output features in the rotary table's
    interleaved order within each head (_rope_interleave_order: SeeML
    column j of a head is the checkpoint's column order[j]). Every other
    adapter, and every A, is the same in both."""
    if name not in ("q_proj", "k_proj"):
        return b
    d = head_dim
    order = np.empty(d, dtype=np.int64)
    order[0::2] = np.arange(d // 2)
    order[1::2] = np.arange(d // 2) + d // 2
    heads = b.shape[1] // d
    cols = (np.arange(heads)[:, None] * d + order[None, :]).reshape(-1)
    out = np.empty_like(b)
    if to_seeml:
        out[:, :] = b[:, cols]
    else:
        out[:, cols] = b
    return out


def seeml_stream_key(seed, index, streams="sum"):
    """The key of adapter `index`'s init stream under --lora-seed `seed`:
    the compiler's AdapterStreamSeed
    (compiler/analysis/algebra/lora_grafter.h). `sum` is seed + index;
    `independent` puts the seed through splitmix64, adds the index and puts
    the sum through it again."""
    mask = 0xFFFFFFFFFFFFFFFF
    if streams == "sum":
        return (seed + index) & mask
    if streams != "independent":
        raise ValueError(f"--lora-streams is sum or independent, not {streams!r}")

    def splitmix(z):
        z = (z + 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)
    return splitmix((splitmix(seed & mask) + index) & mask)


def package_streams(package):
    """The stream rule a compiled package names: its report's
    screens.analysis.lora_streams, written only when the plan was compiled
    with --lora-streams independent; `sum` when the report names none (every
    earlier plan). None when the package cannot say: it has no report.json
    (compiled without --report; the plan carries the rule only inside its
    recipe hash), or one that does not parse, or names a rule this tool does
    not know. Until 2026-12-24 all three answered `sum`, and a twin then drew
    an independent package's start values under the other rule."""
    try:
        with open(os.path.join(package, "report.json"), encoding="utf-8") as f:
            named = json.load(f).get("screens", {}).get("analysis", {}).get(
                "lora_streams", "sum")
    except (OSError, ValueError, AttributeError):
        return None
    return named if named in ("sum", "independent") else None


def twin_streams(package, streams, draws_seeml):
    """The rule a run of this tool keys SeeML's adapter start values by: the
    --lora-streams given; else the one the package's report names; else,
    with no package, the compiler's default (sum). A package that cannot
    name its rule (package_streams is None) is refused when the run draws
    SeeML's start values (`draws_seeml`: --lora-init seeml, a SeeML
    checkpoint): a guess would draw every start value of the other rule's
    package wrong. A run that draws none is keyed by sum, which it never
    uses."""
    if streams is not None:
        return streams
    if not package:
        return "sum"
    named = package_streams(package)
    if named is not None:
        return named
    if draws_seeml:
        raise SystemExit(
            f"frontier_run: {package} cannot name the --lora-streams rule its "
            "start values were drawn by (no readable report.json naming it: "
            f"compile with --report {os.path.join(package, 'report.json')}); "
            "pass --lora-streams sum or independent")
    return "sum"


def seeml_lora_a(np, seed, index, k, r, streams="sum"):
    """float32 [k, r]: the start values the compiler gives adapter `index`'s
    A under --lora-seed `seed` and --lora-streams `streams` —
    SeedPersistentImage's rule (compiler/backend/assembly/plan_assembly.cc):
    element j is Box-Muller over two splitmix64 draws from the counter
    key + GOLDEN * (2 j + 1), key the adapter's stream key
    (seeml_stream_key), times 1/sqrt(k) in f32. numpy's log and cos may
    differ from the C library's in the last bit of the double; the f32
    result then differs in its last bit at most, on a small share of
    elements."""
    golden = np.uint64(0x9E3779B97F4A7C15)

    def mix(z):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

    with np.errstate(over="ignore"):
        j = np.arange(k * r, dtype=np.uint64)
        s = np.uint64(seeml_stream_key(seed, index, streams)) \
            + golden * (np.uint64(2) * j + np.uint64(1))
        z1 = mix(s + golden)
        z2 = mix(s + golden + golden)
    u1 = ((z1 >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (z2 >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    normal = (np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2))
    std = np.float32(1.0) / np.sqrt(np.float32(k))
    return (normal.astype(np.float32) * std).reshape(k, r)


def read_seeml_adapters(np, package, checkpoint, lora_seed, lora_streams=None):
    """(step, [(A [k, r], B [r, m]) per adapter, the compiler's order]) from a
    SeeML checkpoint (SEKP) of the plan in `package` (an emitted package
    directory: update_plan.seeu and report.json).

    The persistent segment begins with the adapters in grafting order, each
    A then B, and the checkpoint's payload is that segment. Nothing in the
    plan names the tensors, so the layout is not trusted: against the
    plan's own start image every A must be the compiler's draw for
    `lora_seed` under `lora_streams` (None: the rule the package's report
    names) and every B zero, or the read is refused. A checkpoint of
    another plan, or of another size, is refused by its header."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import frontier_exec as fe
    from seeml import formats

    def refuse(why):
        raise SystemExit(f"frontier_run: {checkpoint}: {why}")

    report = os.path.join(package, "report.json")
    if not os.path.isfile(report):
        raise SystemExit(f"frontier_run: {package} has no report.json, which "
                         "names the adapters: compile with --report "
                         f"{report}")
    with open(report, encoding="utf-8") as f:
        adapters = json.load(f)["adapters"]
    lora_streams = twin_streams(package, lora_streams, True)
    with open(os.path.join(package, "update_plan.seeu"), "rb") as f:
        plan = fe.Plan(f.read(), os.path.join(package, "update_plan.seeu"))
    start = plan.blob[plan.persist_init_offset:
                      plan.persist_init_offset + plan.persist_init_size]
    with open(checkpoint, "rb") as f:
        head = f.read(formats.SEKP_HEADER_BYTES)
        if len(head) < formats.SEKP_HEADER_BYTES:
            refuse("truncated (no SEKP header)")
        magic, version, plan_hash, step, size, _ = formats.CKPT_HEADER.unpack_from(head)
        if magic != formats.SEKP_MAGIC:
            refuse("not a SeeML checkpoint")
        if not formats.SEKP_OLDEST_READABLE <= version <= formats.SEKP_VERSION:
            refuse(f"checkpoint version {version} is not readable")
        if plan_hash != plan.plan_hash:
            refuse("is another plan's checkpoint")
        if size != plan.persistent_size:
            refuse("persistent size differs from the plan's")
        need = sum(4 * a["rank"] * (a["k"] + a["m"]) for a in adapters)
        if need > size:
            refuse("the report's adapters do not fit the persistent segment")
        payload = f.read(need)
    if len(payload) < need:
        refuse("truncated payload")
    out, off = [], 0
    for index, a in enumerate(adapters):
        k, m, r = a["k"], a["m"], a["rank"]
        na, nb = 4 * k * r, 4 * r * m
        want = seeml_lora_a(np, lora_seed, index, k, r, lora_streams).reshape(-1)
        got = np.frombuffer(start, "<f4", k * r, off)
        # numpy's log / cos may round one f32 bit differently on a few
        if (got != want).mean() > 0.01 or np.abs(got - want).max() > 1e-6:
            refuse(f"adapter {index} ({a['weight']}): the plan's start image "
                   f"is not --lora-seed {lora_seed}'s A (--lora-streams "
                   f"{lora_streams}) at the expected offset")
        if np.frombuffer(start, "<f4", r * m, off + na).any():
            refuse(f"adapter {index} ({a['weight']}): B does not start at zero "
                   "at the expected offset")
        out.append((np.frombuffer(payload, "<f4", k * r, off).reshape(k, r).copy(),
                    np.frombuffer(payload, "<f4", r * m, off + na).reshape(r, m).copy()))
        off += na + nb
    return int(step), out


def torch_order(n, seed, batch):
    """The harness's own order: a torch.randperm per epoch, the tail that
    does not fill a batch dropped. An endless generator of record indices."""
    import torch
    gen = torch.Generator().manual_seed(seed)
    while True:
        perm = torch.randperm(n, generator=gen).numpy()
        for i in range(0, n - batch + 1, batch):
            yield from (int(j) for j in perm[i:i + batch])


def parse_eval_at(text, steps):
    """'100,200' -> [100, 200]: strictly inside (0, steps), ascending."""
    if not text:
        return []
    try:
        at = sorted({int(t) for t in text.split(",") if t.strip()})
    except ValueError:
        raise SystemExit(f"frontier_run: --eval-at '{text}' is not a list of steps")
    if any(a <= 0 or a >= steps for a in at):
        raise SystemExit(f"frontier_run: --eval-at steps must lie in (0, {steps})")
    return at


def energy_meter():
    """The SoC energy meter (tool/seeml/energy.py, F6 #134): IOReport's
    counters without root on macOS; unavailable, with the reason, elsewhere.
    Standard library only (ctypes)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:  # called once per timed run
        sys.path.insert(0, here)
    from seeml.energy import EnergyMeter
    return EnergyMeter()


def gpu_state_meter():
    """The GPU clock meter (tool/seeml/gpu_state.py): IOReport's
    performance-state residency without root on macOS, and the power state;
    unavailable, with the reason, elsewhere. A GPU row carries it because
    under Low Power Mode on battery a busy GPU is power-capped while one
    left idle part of the time is not (2026-12-11: the SeeML runner at about
    1.2 GHz, compiled PyTorch MPS at about 1.45 GHz, peak 1.62 GHz)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from seeml.gpu_state import GpuStateMeter
    return GpuStateMeter()


def merge_gpu_states(readings):
    from seeml.gpu_state import merge
    return merge(readings)


def note_gpu_state(label, reading):
    """Prints the row's GPU clock, and a note when it ran below its peak
    or under Low Power Mode: a ratio against a row that loaded the GPU
    differently then measures the power cap as well as the code."""
    from seeml.gpu_state import describe
    line = describe(reading)
    if line is None:
        return
    capped = ((reading.get("power") or {}).get("low_power_mode")
              or (reading.get("clock_fraction") or 1.0) < 0.9)
    print(f"frontier_run {label}: {'NOTE ' if capped else ''}{line}")


def energy_fields(reading, tokens, j_per_step=None, steps=None, compute="gpu"):
    """The row's `energy` object from a meter reading: whole-SoC, the
    continuously published domains that moved (`scope`), the burst ones
    (`burst`), joules per step (given from the lo/hi slope, or the reading's
    GPU joules over `steps`) and per token from there — only where the
    row's `compute` is the GPU: a CPU row has no continuously readable
    domain, and the GPU's idle draw is not its energy."""
    from seeml.energy import domain_joules
    out = {"attribution": reading["attribution"], "available": reading["available"],
           "compute": compute, "scope": reading["scope"], "burst": reading.get("burst", []),
           "joules": reading["joules"], "reason": reading["reason"],
           "j_per_step": None, "j_per_token": None}
    if compute != "gpu":
        out["available"] = False
        out["reason"] = ("this row computes on the CPU: the CPU domain is published in "
                         "bursts to an unprivileged reader (not a per-interval measurement) "
                         "and the GPU domain is not this row's compute")
        return out
    if j_per_step is None and steps and reading["available"]:
        total = domain_joules(reading)
        j_per_step = total / steps if total else None
    if j_per_step:
        out["j_per_step"] = j_per_step
        out["j_per_token"] = j_per_step / tokens if tokens else None
    return out


def sds_records_digest(path):
    """The same digest over a token corpus (SDS v2, i32 records) — how a
    SeeML row proves it trained on the frameworks' records. Over the token
    ids alone: a masked record's mask (v3) and a soft record's teacher
    block (v4) are not what the frameworks tokenize, so a corpus and its
    distilled twin share one digest. Standard library only."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from seeml import formats
    with open(path, "rb") as f:
        head = f.read(formats.SDS_HEADER_BYTES)
        h = dict(zip(formats.SDS_HEADER.names, formats.SDS_HEADER.unpack_from(head, 0)))
        if h["magic"] != formats.SDS_MAGIC or h["input_kind"] != 1:
            return None
        extra = 0  # the bytes after a record's ids
        if h["version"] >= 3:
            tail = f.read(formats.SDS_HEADER_V3_TAIL.size)
            t = dict(zip(formats.SDS_HEADER_V3_TAIL.names,
                         formats.SDS_HEADER_V3_TAIL.unpack_from(tail, 0)))
            if t["flags"] & formats.SDS_FLAG_MASKED:
                extra = formats.sds_mask_bytes(h["input_dim"])
            if h["version"] >= 4 and t["flags"] & formats.SDS_FLAG_SOFT_LABELS:
                extra = formats.sds_soft_bytes(h["input_dim"], t["reserved0"])
        ids = (h["input_dim"] + 1) * 4
        rec = ids + extra
        body = f.read(h["num_samples"] * rec)
        if extra:  # the digest is over the ids alone, as the frameworks see them
            body = b"".join(body[i * rec:i * rec + ids]
                            for i in range(h["num_samples"]))
    return hashlib.sha256(body).hexdigest()[:16]


# --- Rule 2: the adapted set -------------------------------------------------

def hf_geometry(model_dir):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    return {"layers": cfg["num_hidden_layers"], "dim": cfg["hidden_size"],
            "heads": cfg["num_attention_heads"],
            "kv_heads": cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
            "ffn": cfg["intermediate_size"], "vocab": cfg["vocab_size"],
            "tied": bool(cfg.get("tie_word_embeddings", True))}


def expected_adapter_params(geom, rank, seeml=False):
    """LoRA parameters r*(K + M) over the seven projections and the head.
    SeeML repeats grouped k/v heads to one per query head, so its k and v
    projections are D -> D where the frameworks' are D -> D_kv."""
    d, h, kvh, ffn, v, layers = (geom["dim"], geom["heads"], geom["kv_heads"],
                                 geom["ffn"], geom["vocab"], geom["layers"])
    head_dim = d // h
    d_kv = d if seeml else kvh * head_dim
    per_layer = (rank * (d + d) + 2 * rank * (d + d_kv) + rank * (d + d)
                 + 2 * rank * (d + ffn) + rank * (ffn + d))
    return layers * per_layer + rank * (d + v)


# --- The report ----------------------------------------------------------------

def host_info():
    out = {"platform": platform.platform(), "machine": platform.machine(),
           "python": platform.python_version(),
           "seeml_threads": os.environ.get("SEEML_THREADS")}
    try:
        out["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                    capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return out


def resolve_threads(asked):
    """A row's thread count (rule 6): an explicit --threads, else
    $SEEML_THREADS, else every core — the runner's own default, so the rows
    of one environment run at one width. A count is a positive integer:
    the runner reads anything else as "every core" and torch refuses it,
    so a zero would put one width on the row and run at another."""
    if asked is not None:
        if asked < 1:
            raise SystemExit(f"frontier_run: --threads {asked} is not a "
                             "thread count")
        return asked
    env = os.environ.get("SEEML_THREADS")
    if not env:
        return os.cpu_count() or 1
    try:
        threads = int(env)
    except ValueError:
        threads = 0
    if threads < 1:
        raise SystemExit(f"frontier_run: SEEML_THREADS={env!r} is not a "
                         "thread count")
    return threads


def row(system, backend, precision, **fields):
    r = {"schema": REPORT_SCHEMA, "system": system, "backend": backend,
         "precision": precision, "host": host_info()}
    r.update(fields)
    return r


def write_report(path, report):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    os.replace(tmp, path)


# --- synth: a frontier-shaped checkpoint ---------------------------------------

# The shapes the frontier row is taken at that no hub checkpoint has. Each
# is a Llama: RMSNorm, rotary attention, SwiGLU, the head tied to the
# embedding (rule 2's path, the one SmolLM takes).
SHAPES = {
    # The Tier A dec_wide decoder (export_model.py --demo-decoder --vocab
    # 4096 --width 512 --heads 8 --seq-len 256 --blocks 4; FFN 1024, as
    # F8's 2026-10-23 report of it shows): full multi-head attention, so
    # no k/v repeat separates SeeML's adapter count from the frameworks'.
    "dec_wide": {"vocab": 4096, "hidden": 512, "ffn": 1024, "layers": 4,
                 "heads": 8, "seq": 256},
}
SYNTH_ROPE_THETA = 10000.0
SYNTH_NORM_EPS = 1e-5


def sha256_hex(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_16(path):
    return sha256_hex(path)[:16]


def cmd_synth(args):
    """A seeded, random-init Llama checkpoint at a named shape, in the
    layout every stack loads (config.json, model.safetensors in f32,
    tokenizer.json): parity by construction, since SeeML imports it with
    `export_model.py --hf` and the frameworks load the same files. The
    tokenizer is a byte-level BPE of exactly the shape's vocabulary trained
    on TEXT, with no special tokens (rule 1: no BOS / EOS). The weights
    are the library's own initialization under --seed; a throughput row,
    not a quality one."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM

    shape = dict(SHAPES[args.shape])
    for key in ("vocab", "hidden", "ffn", "layers", "heads", "kv_heads"):
        if getattr(args, key) is not None:
            shape[key] = getattr(args, key)
    if shape["hidden"] % shape["heads"] or (shape["hidden"] // shape["heads"]) % 2:
        raise SystemExit(f"frontier_run: synth: hidden {shape['hidden']} over "
                         f"{shape['heads']} heads is not an even head width")
    # Grouped key/value heads (tests): the shapes are multi-head, and a
    # grouped checkpoint is what SeeML's import repeats to full heads.
    kv_heads = shape.get("kv_heads", shape["heads"])
    if kv_heads < 1 or shape["heads"] % kv_heads:
        raise SystemExit(f"frontier_run: synth: {shape['heads']} heads do not "
                         f"group over {kv_heads} key/value heads")
    os.makedirs(args.out, exist_ok=True)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train([args.corpus], trainers.BpeTrainer(
        vocab_size=shape["vocab"], show_progress=False, special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    if tok.get_vocab_size() != shape["vocab"]:
        raise SystemExit(f"frontier_run: synth: the corpus yields a "
                         f"{tok.get_vocab_size()}-token vocabulary, not "
                         f"{shape['vocab']}: give a larger --corpus")
    tok.save(os.path.join(args.out, "tokenizer.json"))
    with open(os.path.join(args.out, "tokenizer_config.json"), "w") as f:
        json.dump({"tokenizer_class": "PreTrainedTokenizerFast",
                   "clean_up_tokenization_spaces": False}, f, indent=1)

    config = LlamaConfig(
        vocab_size=shape["vocab"], hidden_size=shape["hidden"],
        intermediate_size=shape["ffn"], num_hidden_layers=shape["layers"],
        num_attention_heads=shape["heads"], num_key_value_heads=kv_heads,
        max_position_embeddings=max(2048, shape["seq"]),
        rms_norm_eps=SYNTH_NORM_EPS, rope_theta=SYNTH_ROPE_THETA,
        hidden_act="silu", tie_word_embeddings=True, bos_token_id=None,
        eos_token_id=None, pad_token_id=None)
    torch.manual_seed(args.seed)
    model = LlamaForCausalLM(config).to(torch.float32)
    model.save_pretrained(args.out, safe_serialization=True)
    # The rotary base at the top level too: Transformers 5 writes only
    # rope_parameters, and a reader that knows only the older key (MLX-LM,
    # older exporters) would otherwise fall back to its own default.
    cfg_path = os.path.join(args.out, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg["rope_theta"] = SYNTH_ROPE_THETA
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)

    digests = {name: sha256_16(os.path.join(args.out, name))
               for name in ("tokenizer.json", "model.safetensors")}
    params = sum(p.numel() for p in model.parameters())
    print(f"frontier_run synth: {args.shape} {shape} -> {args.out}: "
          f"{params:,} parameters, tokenizer {digests['tokenizer.json']}, "
          f"weights {digests['model.safetensors']} (seed {args.seed})")
    return 0


# --- generate: a SeeML-trained model, in the Hugging Face layout ---------------

# SeeML's adapted weights (report.json's "weight", block i's as "l<i>.<name>")
# and the Hugging Face module each was imported from.
SEEML_HF_MODULES = {"wq": ("self_attn", "q_proj"), "wk": ("self_attn", "k_proj"),
                    "wv": ("self_attn", "v_proj"), "wo": ("self_attn", "o_proj"),
                    "w_gate": ("mlp", "gate_proj"), "w_up": ("mlp", "up_proj"),
                    "w_down": ("mlp", "down_proj")}


def merge_seeml_adapters(np, torch, model, package, checkpoint, lora_seed,
                         lora_streams=None):
    """Merge a SeeML checkpoint's adapters into the Hugging Face model the
    package was imported from, in place: W += scale * (A @ B)^T for each,
    in float64, at the place and scale the package's report.json gives it.
    Returns (the checkpoint's step, the adapters merged).

    The state merged is the checkpoint's own: the run at its step, not a
    best evaluated state. It is the committed model when the run evaluated
    only before and after (--eval-every 0) and checkpointed at its last
    step. The model first takes SeeML's shape: grouped key/value heads
    repeated (SeeML has no grouped attention; the config follows, so a saved
    model loads), and a tied head untied — the import writes the head as its
    own tensor, and the head's adapter never reaches the embedding. A
    shape that disagrees is refused by name. A package trained on a
    quantized or bf16 base is merged into this f32 base: said, not hidden."""
    import torch.nn as nn
    step, state = read_seeml_adapters(np, package, checkpoint, lora_seed,
                                      lora_streams)
    with open(os.path.join(package, "report.json"), encoding="utf-8") as f:
        report = json.load(f)
    if report.get("quantized_base") or report.get("bf16_base"):
        print("frontier_run: generate: the package trained on a "
              f"{'quantized' if report.get('quantized_base') else 'bf16'} base; "
              "its adapters are merged into this checkpoint's own weights",
              file=sys.stderr)
    if expand_kv_heads(model):
        model.config.num_key_value_heads = model.config.num_attention_heads
    head = model.lm_head
    if head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
        head.weight = nn.Parameter(head.weight.detach().clone(),
                                   requires_grad=False)
        model.config.tie_word_embeddings = False
    layers = model.model.layers
    for (a, b), entry in zip(state, report["adapters"]):
        name = entry["weight"]
        if name == "w_head":
            mod, hf, head_dim = head, "lm_head", 0
        else:
            block, _, short = name.partition(".")
            if not block[1:].isdigit() or short not in SEEML_HF_MODULES:
                raise SystemExit(f"frontier_run: generate: adapter '{name}' "
                                 "has no Hugging Face module here")
            parent, hf = SEEML_HF_MODULES[short]
            layer = layers[int(block[1:])]
            mod = getattr(getattr(layer, parent), hf)
            head_dim = layer.self_attn.head_dim
        m, k = mod.weight.shape
        r = entry["rank"]
        if a.shape != (k, r) or b.shape != (r, m):
            raise SystemExit(
                f"frontier_run: generate: adapter '{name}' holds {a.shape} / "
                f"{b.shape}; {hf} here takes {(k, r)} / {(r, m)}")
        b = seeml_b_columns(np, hf, b, head_dim, to_seeml=False)
        delta = float(entry["scale"]) * (a.astype(np.float64) @ b.astype(np.float64))
        with torch.no_grad():
            mod.weight.copy_((mod.weight.double() + torch.from_numpy(delta.T))
                             .to(mod.weight.dtype))
    return step, len(state)


def greedy(torch, model, ids, max_new_tokens):
    """The tokens that follow `ids` [1, n], each the argmax of the model's
    logits, up to one of its end tokens. Written out, not left to
    model.generate(): that applies what the checkpoint's generation_config
    asks of sampling (a repetition penalty, banned n-grams) to a greedy
    request too, and the text is then not what the trained weights say."""
    eos = model.generation_config.eos_token_id
    ends = {eos} if isinstance(eos, int) else set(eos or ())
    new, past = [], None
    with torch.no_grad():
        while len(new) < max_new_tokens and not ends.intersection(new[-1:]):
            out = model(input_ids=ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            new.append(int(out.logits[0, -1].argmax()))
            ids = ids.new_tensor([new[-1:]])
    return new


def cmd_generate(args):
    """Text from a SeeML-trained model: the base checkpoint with a SeeML
    checkpoint's adapters merged (merge_seeml_adapters), greedy decoding,
    the continuation printed. --save writes the merged model as a Hugging
    Face checkpoint (config, safetensors, tokenizer) any stack loads, and
    never over the base it was merged into."""
    if args.save and os.path.isdir(args.save) and os.path.samefile(
            args.save, args.model_dir):
        raise SystemExit(
            "frontier_run: generate: --save names --model-dir: the merged "
            "model would replace the base checkpoint, and the next run would "
            "merge the adapters into it again")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = {"f32": torch.float32, "f64": torch.float64}[args.dtype]
    if args.dtype == "f64" and args.device != "cpu":
        raise SystemExit("frontier_run: --dtype f64 runs on --device cpu only")
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype)
    step, merged = merge_seeml_adapters(np, torch, model, args.seeml_package,
                                        args.seeml_checkpoint, args.lora_seed,
                                        args.lora_streams)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if args.save:
        model.save_pretrained(args.save, safe_serialization=True)
        tok.save_pretrained(args.save)
    model.to(args.device).eval()
    ids = tok(args.prompt, return_tensors="pt").input_ids.to(args.device)
    new = greedy(torch, model, ids, args.max_new_tokens)
    text = tok.decode(new)
    print(f"frontier_run generate: step {step}, {merged} adapters merged"
          + (f", saved to {args.save}" if args.save else ""), file=sys.stderr)
    print(args.prompt + text)
    if args.report:
        write_report(args.report, {
            "schema": REPORT_SCHEMA, "command": "generate", "step": step,
            "adapters_merged": merged, "prompt": args.prompt,
            "prompt_tokens": ids.shape[1], "new_tokens": new,
            "text": text, "saved": args.save})
    return 0


# --- torch --------------------------------------------------------------------

def refuse_another_scale(package, scale):
    """A checkpoint holds the factors A and B alone, and the update they
    stand for is scale * A @ B at the scale the package was compiled with:
    the row's (--alpha, --rank, --scaling) must be that one."""
    with open(os.path.join(package, "report.json"), encoding="utf-8") as f:
        adapters = json.load(f)["adapters"]
    for a in adapters:
        # (the report prints its scales in six digits)
        if not math.isclose(a["scale"], scale, rel_tol=1e-5):
            raise SystemExit(
                f"frontier_run: --seeml-package {package}: adapter "
                f"{a['weight']} was compiled at scale {a['scale']:g} and this "
                f"row applies {scale:g}; give --alpha, --rank and --scaling "
                "as the compile did")


def refuse_compiled_split(package):
    """This row holds out the records' tail (rule 1). A package that compiled
    its own split (--val-frac beside --data) trains on other records and is
    scored on others: no twin of it, whatever the losses say."""
    if plan_compiled_its_split(package):
        raise SystemExit(
            f"frontier_run: --seeml-package {package}: its plan compiled its "
            "own held-out split and this row holds out the tail of the "
            "records; recompile without --val-frac and give the fraction to "
            "the runner (model_update --val-frac), which holds out the same "
            "tail")


def cmd_torch(args):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    args.lora_streams = twin_streams(
        args.seeml_package, args.lora_streams,
        args.lora_init == "seeml" or bool(args.seeml_checkpoint))

    class LoRALinear(nn.Module):
        def __init__(self, base, r, scale, gen, index=None, name="", head_dim=0):
            super().__init__()
            self.base, self.scale = base, scale
            k, m = base.in_features, base.out_features
            b = torch.zeros(r, m)
            if state is not None:  # --seeml-checkpoint: SeeML's A and B
                a_np, b_np = state[index]
                if a_np.shape != (k, r) or b_np.shape != (r, m):
                    raise SystemExit(
                        f"frontier_run: adapter {index}: the checkpoint holds "
                        f"{a_np.shape} / {b_np.shape}, this model needs "
                        f"{(k, r)} / {(r, m)} (--expand-kv-heads?)")
                b_np = seeml_b_columns(np, name, b_np, head_dim, to_seeml=False)
                a, b = torch.from_numpy(a_np), torch.from_numpy(b_np)
            elif index is None:
                a = torch.randn(k, r, generator=gen) / math.sqrt(k)
            else:  # --lora-init seeml: the compiler's draw for this adapter
                a = torch.from_numpy(seeml_lora_a(np, args.lora_seed, index, k, r,
                                                  args.lora_streams))
            # f32 adapters over an f32 or bf16 base; f64 only when scoring
            wide = torch.float64 if base.weight.dtype == torch.float64 else torch.float32
            self.A = nn.Parameter(a.to(wide))
            self.B = nn.Parameter(b.to(wide))

        def forward(self, x):
            y = self.base(x)
            return y + (self.scale * ((x.to(self.A.dtype) @ self.A) @ self.B)).to(y.dtype)

    threads = resolve_threads(args.threads)
    torch.set_num_threads(threads)
    torch.manual_seed(args.seed)
    dtype = {"f32": torch.float32, "bf16": torch.bfloat16,
             "f64": torch.float64}[args.dtype]
    if args.dtype == "f64" and args.device != "cpu":
        raise SystemExit("frontier_run: --dtype f64 runs on --device cpu only")
    loss_dtype = torch.float64 if args.dtype == "f64" else torch.float32
    state, start_step = None, 0
    if args.seeml_checkpoint:
        if not args.seeml_package:
            raise SystemExit("frontier_run: --seeml-checkpoint needs --seeml-package")
        start_step, state = read_seeml_adapters(
            np, args.seeml_package, args.seeml_checkpoint, args.lora_seed,
            args.lora_streams)
        refuse_another_scale(args.seeml_package, lora_scale(args))
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=dtype,
                                                 attn_implementation="sdpa")
    model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    expanded = expand_kv_heads(model) if args.expand_kv_heads else 0
    gen = torch.Generator().manual_seed(args.lora_seed)
    scale = lora_scale(args)
    adapters = 0
    twin = args.lora_init == "seeml" or state is not None
    n_layers = len(model.model.layers)
    for li, layer in enumerate(model.model.layers):
        for parent in (layer.self_attn, layer.mlp):
            for name, mod in list(parent.named_children()):
                if name in TARGETS and isinstance(mod, nn.Linear):
                    index = seeml_adapter_index(li, name, n_layers) if twin else None
                    setattr(parent, name, LoRALinear(
                        mod, args.rank, scale, gen, index, name,
                        layer.self_attn.head_dim))
                    adapters += 1
    model.lm_head = LoRALinear(  # rule 2
        model.lm_head, args.rank, scale, gen,
        seeml_adapter_index(0, "lm_head", n_layers) if twin else None)
    adapters += 1
    model.to(args.device).train()
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=args.weight_decay)  # rule 3
    load_s = time.perf_counter() - t0
    records = load_records(args.model_dir, args.corpus, args.seq_len)
    train_rec, val_rec = split_tail(records, args.val_frac)
    # --soft-labels: the sparse teacher of the same records, indexed as
    # `records` is (the training records are its head, the held-out its tail).
    soft = (load_soft_labels(np, args.soft_labels, records)
            if args.soft_labels else None)
    if args.seeml_package:
        refuse_segment_mask(args.seeml_package)
        refuse_compiled_split(args.seeml_package)
    eager = model
    run_model = (torch.compile(model, mode=args.compile_mode, dynamic=False)
                 if args.compile else model)

    def sync():
        if args.device == "mps":
            torch.mps.synchronize()

    def soft_loss(flat, rows):
        """Per-row bucket KL of `flat` [B * S, C] against records `rows`."""
        ids, probs, rest, t = soft
        k = ids.shape[-1]

        def tensor(a, dtype=loss_dtype):
            return torch.from_numpy(a[rows].reshape(-1, *a.shape[2:])).to(
                args.device, dtype)
        return soft_bucket_kl(torch, flat, tensor(ids, torch.int64).reshape(
            -1, k), tensor(probs), tensor(rest), t)

    @torch.no_grad()
    def evaluate():
        """(loss, accuracy, cross-entropy) over the held-out records: the
        loss is the training objective — the bucket KL under --soft-labels,
        as a ctx-kl package's eval program scores it."""
        eager.eval()
        loss = xent = correct = tot = 0
        for i in range(0, len(val_rec), args.batch):
            rec = torch.from_numpy(val_rec[i:i + args.batch]).to(args.device)
            x, y = rec[:, :-1], rec[:, 1:]
            logits = eager(input_ids=x, use_cache=False).logits.to(loss_dtype)
            flat = logits.reshape(-1, logits.shape[-1])
            xent += F.cross_entropy(flat, y.reshape(-1),
                                    reduction="sum").item()
            if soft is not None:
                at = len(train_rec) + i
                loss += soft_loss(flat, slice(at, at + len(rec))).sum().item()
            correct += (logits.argmax(-1) == y).sum().item()
            tot += y.numel()
        eager.train()
        return (loss if soft is not None else xent) / tot, correct / tot, \
            xent / tot

    nan = (float("nan"),) * 3
    val0 = nan if args.skip_eval else evaluate()
    eval_at = parse_eval_at(args.eval_at, args.steps)
    val_curve = {}
    order = (seeml_order(len(train_rec), args.seed) if args.order == "seeml"
             else torch_order(len(train_rec), args.seed, args.batch))
    # From a checkpoint the run sees the batches the SeeML run sees next: the
    # first loss here is SeeML's step start_step + 1. Only the adapters come
    # across (not the optimizer's moments), so that first loss is the
    # comparison; later steps are a restart of AdamW.
    for _ in range(start_step * args.batch):
        next(order)
    dump_at = parse_eval_at(args.dump_adapters_at, args.steps + 1)
    if dump_at and not args.dump_dir:
        raise SystemExit("frontier_run: --dump-adapters-at needs --dump-dir")

    def dump(step):  # every adapter's A and B, in SeeML's order and layout
        os.makedirs(args.dump_dir, exist_ok=True)
        mods = [(name, getattr(parent, name), layer.self_attn.head_dim)
                for layer in model.model.layers
                for parent in (layer.self_attn, layer.mlp)
                for name, _ in parent.named_children() if name in TARGETS]
        mods.append(("lm_head", model.lm_head, 0))
        arrays = {}
        for i, (name, mod, d) in enumerate(mods):
            arrays[f"A{i}"] = mod.A.detach().float().cpu().numpy()
            arrays[f"B{i}"] = seeml_b_columns(
                np, name, mod.B.detach().float().cpu().numpy(), d, to_seeml=True)
        np.savez(os.path.join(args.dump_dir, f"adapters_{step}.npz"), **arrays)
    curve, wall, fwd, bwd, optt = [], [], [], [], []
    peak_dev = 0
    meter = energy_meter().start()  # the training loop alone (F6 #134)
    clock = gpu_state_meter().start()
    for step in range(1, args.steps + 1):
        ids = [next(order) for _ in range(args.batch)]
        rec = torch.from_numpy(train_rec[ids]).to(args.device)
        x, y = rec[:, :-1], rec[:, 1:]
        sync()
        t0 = time.perf_counter()
        logits = run_model(input_ids=x, use_cache=False).logits
        flat = logits.reshape(-1, logits.shape[-1]).to(loss_dtype)
        loss = (F.cross_entropy(flat, y.reshape(-1)) if soft is None
                else soft_loss(flat, ids).mean())  # a training index is a record's
        sync()
        t1 = time.perf_counter()
        loss.backward()
        sync()
        t2 = time.perf_counter()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sync()
        t3 = time.perf_counter()
        curve.append(loss.item())
        wall.append(t3 - t0)
        fwd.append(t1 - t0)
        bwd.append(t2 - t1)
        optt.append(t3 - t2)
        if args.device == "mps":
            peak_dev = max(peak_dev, torch.mps.driver_allocated_memory())
        if step in eval_at:  # outside the step's clock; inside the meter's
            val_curve[str(step)] = evaluate()[0]
        if step in dump_at:
            dump(step)
    energy = meter.stop()
    gpu_state = clock.stop()
    val1 = nan if args.skip_eval else evaluate()
    w = min(args.warmup, args.steps - 1)
    step_s = statistics.median(wall[w:])
    tokens = args.batch * args.seq_len
    report = row(
        "torch.compile" if args.compile else "torch eager", args.device,
        {"f32": "f32", "f64": "f64", "bf16": "bf16 base, f32 adapters"}[args.dtype],
        model_dir=args.model_dir, torch=torch.__version__, compile=bool(args.compile),
        threads=threads, skip_eval=bool(args.skip_eval),
        records_digest=records_digest(records),
        records={"total": len(records), "train": len(train_rec), "val": len(val_rec)},
        config=dict(rank=args.rank, alpha=args.alpha, scale=scale,
                    lr=args.lr, weight_decay=args.weight_decay, optimizer="adamw",
                    bias_correction=True, schedule="const", clip=0, batch_records=args.batch,
                    seq_len=args.seq_len, tokens_per_step=tokens, steps=args.steps,
                    targets=list(TARGETS) + ["lm_head"], lora_seed=args.lora_seed,
                    lora_streams=args.lora_streams,
                    shuffle_seed=args.seed, order=args.order,
                    lora_init=args.lora_init, start_step=start_step,
                    seeml_checkpoint=args.seeml_checkpoint or None,
                    expand_kv_heads=bool(args.expand_kv_heads),
                    kv_projections_expanded=expanded,
                    objective="xent" if soft is None else "ctx-kl",
                    soft_labels=args.soft_labels or None,
                    soft_k=None if soft is None else int(soft[0].shape[-1]),
                    soft_temperature=None if soft is None else soft[3]),
        val_curve=val_curve,
        val_xent=[val0[2], val1[2]],
        adapters=adapters, adapter_params=sum(q.numel() for q in params),
        load_s=load_s, warmup_steps=w, warmup_s=sum(wall[:w]), first_step_s=wall[0],
        step_ms=step_s * 1000, step_ms_min=min(wall[w:]) * 1000,
        step_ms_max=max(wall[w:]) * 1000, fwd_ms=statistics.median(fwd[w:]) * 1000,
        bwd_ms=statistics.median(bwd[w:]) * 1000, opt_ms=statistics.median(optt[w:]) * 1000,
        tokens_per_s=tokens / step_s, it_per_s=1 / step_s, tokens_per_step=tokens,
        train_loss=[float(np.mean(curve[:10])), float(np.mean(curve[-10:]))],
        val_loss=[val0[0], val1[0]], val_acc=[val0[1], val1[1]],
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_device_bytes=peak_dev, loss_curve=curve,
        energy=energy_fields(energy, tokens, steps=args.steps,
                             compute="gpu" if args.device == "mps" else "cpu"),
        gpu_state=gpu_state)
    write_report(args.report, report)
    if args.device == "mps":
        note_gpu_state("torch", gpu_state)
    print(f"frontier_run torch: {args.device} compile={bool(args.compile)} {args.dtype}: "
          f"{report['step_ms']:.1f} ms/step, {report['tokens_per_s']:.0f} tok/s, warm-up "
          f"{report['warmup_s']:.1f} s, val {val0[0]:.4f} -> {val1[0]:.4f}")
    return 0


# --- mlx ----------------------------------------------------------------------

def cmd_mlx(args):
    # Rule 4: the TF32 switch is latched at import, so the mode must be in
    # the environment before mlx loads — re-execute if it is not.
    want = "0" if args.dtype == "f32" and not args.tf32 else None
    have = os.environ.get("MLX_ENABLE_TF32")
    if want != have and not os.environ.get("_FRONTIER_RUN_REEXEC"):
        env = dict(os.environ, _FRONTIER_RUN_REEXEC="1")
        if want is None:
            env.pop("MLX_ENABLE_TF32", None)
        else:
            env["MLX_ENABLE_TF32"] = want
        return subprocess.call([sys.executable] + sys.argv, env=env)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.datasets import CacheDataset
    from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, train
    from mlx_lm.tuner.utils import linear_to_lora_layers

    class TokenRecords:
        def __init__(self, recs):
            self.recs = [[int(t) for t in r] for r in recs]

        def __getitem__(self, i):
            return self.recs[i]

        def __len__(self):
            return len(self.recs)

        def process(self, d):
            return (d, 0)

    class LoRAHead(nn.Module):  # rule 2: the tied head's own adapter
        def __init__(self, emb, r, scale):
            super().__init__()
            self.emb, self.scale = emb, scale
            v, d = emb.weight.shape
            self.lora_a = mx.random.uniform(low=-1 / d ** 0.5, high=1 / d ** 0.5, shape=(d, r))
            self.lora_b = mx.zeros((r, v))

        def __call__(self, x):
            return self.emb(x)

        def as_linear(self, x):
            return self.emb.as_linear(x) + (self.scale * ((x @ self.lora_a) @ self.lora_b)).astype(x.dtype)

    class Capture(TrainingCallback):
        def __init__(self):
            self.train, self.val = [], []

        def on_train_loss_report(self, info):
            self.train.append(dict(info))

        def on_val_loss_report(self, info):
            self.val.append(dict(info))

    mx.random.seed(args.seed)
    t0 = time.perf_counter()
    model, _ = load(args.model_dir)
    model.set_dtype(mx.float32 if args.dtype == "f32" else mx.bfloat16)  # rule 4
    model.freeze()
    scale = lora_scale(args)
    linear_to_lora_layers(model, len(model.layers),
                          {"rank": args.rank, "scale": scale, "dropout": 0.0, "keys": MLX_KEYS})
    head = LoRAHead(model.model.embed_tokens, args.rank, scale)
    head.freeze()
    head.unfreeze(keys=["lora_a", "lora_b"])
    model.model.embed_tokens = head
    n_adapter = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    load_s = time.perf_counter() - t0
    records = load_records(args.model_dir, args.corpus, args.seq_len)
    train_rec, val_rec = split_tail(records, args.val_frac)

    def evaluate():  # rule 5: every record, not mlx_lm's batched subset
        model.eval()
        loss = correct = tot = 0
        for i in range(0, len(val_rec), args.batch):
            b = mx.array(val_rec[i:i + args.batch])
            x, y = b[:, :-1], b[:, 1:]
            logits = model(x).astype(mx.float32)
            ce = nn.losses.cross_entropy(logits, y, reduction="none")
            loss += float(ce.sum().item())
            correct += int((logits.argmax(-1) == y).sum().item())
            tot += y.size
        model.train()
        return loss / tot, correct / tot

    val0 = evaluate()
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay,
                      bias_correction=True)  # rule 3
    cb = Capture()
    targs = TrainingArgs(batch_size=args.batch, iters=args.steps, val_batches=-1,
                         steps_per_report=10, steps_per_eval=10 ** 9, steps_per_save=10 ** 9,
                         max_seq_length=args.seq_len + 1,  # no pad target: 512 per step
                         adapter_file=os.path.join(os.path.dirname(os.path.abspath(args.report)),
                                                   "mlx_adapters.safetensors"))
    mx.reset_peak_memory()
    meter = energy_meter().start()  # the trainer's run alone (F6 #134)
    clock = gpu_state_meter().start()
    t1 = time.perf_counter()
    train(model, opt, CacheDataset(TokenRecords(train_rec)), CacheDataset(TokenRecords(val_rec)),
          args=targs, training_callback=cb)
    train_wall = time.perf_counter() - t1
    energy = meter.stop()
    gpu_state = clock.stop()
    val1 = evaluate()
    reports = cb.train[1:] or cb.train
    it_s = statistics.median(r["iterations_per_second"] for r in reports)
    tokens = args.batch * args.seq_len
    precision = ("bf16" if args.dtype == "bf16"
                 else "f32" if not args.tf32 else "f32 weights, TF32-class matmul")
    report = row(
        "MLX-LM LoRA", "gpu", precision, model_dir=args.model_dir,
        mlx=mx.__version__, mlx_lm=__import__("mlx_lm").__version__,
        mlx_enable_tf32=os.environ.get("MLX_ENABLE_TF32"),
        threads=None,  # MLX takes no thread count
        records_digest=records_digest(records),
        records={"total": len(records), "train": len(train_rec), "val": len(val_rec)},
        config=dict(rank=args.rank, alpha=args.alpha, scale=scale, lr=args.lr,
                    weight_decay=args.weight_decay, optimizer="adamw", bias_correction=True,
                    schedule="const", clip=0, batch_records=args.batch, seq_len=args.seq_len,
                    tokens_per_step=tokens, steps=args.steps, targets=MLX_KEYS + ["lm_head"],
                    seed=args.seed),
        adapter_params=int(n_adapter), load_s=load_s, step_ms=1000 / it_s,
        tokens_per_s=it_s * tokens, it_per_s=it_s, tokens_per_step=tokens,
        tokens_per_step_mlx_count=cb.train[-1]["trained_tokens"] / args.steps,
        train_wall_s=train_wall,
        train_loss=[cb.train[0]["train_loss"], cb.train[-1]["train_loss"]],
        val_loss=[val0[0], val1[0]], val_acc=[val0[1], val1[1]],
        peak_device_bytes=int(mx.get_peak_memory()),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        energy=energy_fields(energy, tokens, steps=args.steps),
        gpu_state=gpu_state)
    write_report(args.report, report)
    note_gpu_state("mlx", gpu_state)
    print(f"frontier_run mlx: {precision}: {report['step_ms']:.1f} ms/step, "
          f"{report['tokens_per_s']:.0f} tok/s, val {val0[0]:.4f} -> {val1[0]:.4f}")
    return 0


# --- seeml ---------------------------------------------------------------------

def _timed(cmd, env=None):
    """/usr/bin/time -l on macOS (GNU time -v elsewhere): wall seconds and
    the OS's peak RSS of the child."""
    e = dict(os.environ)
    e.update(env or {})
    timer = ["/usr/bin/time", "-l"] if sys.platform == "darwin" else ["/usr/bin/time", "-v"]
    t0 = time.perf_counter()
    done = subprocess.run(timer + cmd, capture_output=True, text=True, env=e)
    wall = time.perf_counter() - t0
    out = done.stdout + done.stderr
    m = re.search(r"(\d+)\s+maximum resident set size", out) or \
        re.search(r"Maximum resident set size \(kbytes\): (\d+)", out)
    rss = int(m.group(1)) * (1 if sys.platform == "darwin" else 1024) if m else 0
    real = re.search(r"([\d.]+) real", out)
    return done.returncode, out, float(real.group(1)) if real else wall, rss


# A launch overhead past this is a note (first launch) or a warning (a
# timed run): a warm launch of a package binary is about 0.4 s on an M5.
LAUNCH_NOTE_S = 1.0


def launch_overhead_s(wall_s, report):
    """The seconds a run spent outside the runner's own wall clock: the
    process wall time less the report's lifecycle wall_s, which starts at
    main(). None when the report carries no lifecycle."""
    life = (report or {}).get("lifecycle") or {}
    inside = life.get("wall_s")
    if not isinstance(inside, (int, float)):
        return None
    return wall_s - inside


def plan_compiled_its_split(package):
    """Whether the package's plan names its own validation split (v22
    kDataFlagSplit): the emitted runner then recomputes it and refuses a
    --val-frac as not the runner's decision."""
    from seeml import formats
    plan = os.path.join(package, "update_plan.seeu")
    if not os.path.exists(plan):
        return False
    with open(plan, "rb") as f:
        head = f.read(formats.PLAN_HEADER.size)
    if len(head) < formats.PLAN_HEADER.size:
        return False
    h = dict(zip(formats.PLAN_HEADER.names, formats.PLAN_HEADER.unpack_from(head, 0)))
    return bool(h["data_flags"] & formats.DATA_FLAG_SPLIT)


def runner_step_ms(runs):
    """The runs' own step clocks, in run order: the `measured_step_ms` of
    each run's runtime screen (its step seconds over its steps — no load,
    evaluation or commit). A run whose report carries none is left out."""
    clocks = [(r["report"].get("runtime") or {}).get("measured_step_ms")
              for r in runs]
    return [float(c) for c in clocks
            if isinstance(c, (int, float)) and math.isfinite(c) and c > 0]


def clocks_disagree(slope_ms, clock_ms, tolerance=0.10):
    """Whether the steps-regression slope is more than `tolerance` away
    from the runner's step clock."""
    return abs(slope_ms - clock_ms) > tolerance * clock_ms


def cmd_seeml(args):
    binary = os.path.join(args.package, "model_update")
    if not os.access(binary, os.X_OK):
        raise SystemExit(f"frontier_run: no model_update in {args.package} (pack_update.py --build first)")
    # The slope needs a lo / hi pair, of two step counts: refused here,
    # before any run, not as a traceback after the quality run.
    if args.repeats < 1 or args.lo == args.hi:
        raise SystemExit(f"frontier_run: --repeats {args.repeats} --lo {args.lo} "
                         f"--hi {args.hi} gives no steps-regression slope "
                         "(at least one repeat, of two different step counts)")
    out_dir = os.path.dirname(os.path.abspath(args.report)) or "."
    threads = resolve_threads(args.threads)
    env = {"SEEML_THREADS": str(threads)}
    # A plan that compiled its split decides the held-out set itself.
    val_args = [] if plan_compiled_its_split(args.package) else ["--val-frac", str(args.val_frac)]

    def run(steps, tag):
        model_out = os.path.join(out_dir, f"{tag}.smf")
        rep = os.path.join(out_dir, f"{tag}.json")
        for f in (model_out, rep):
            if os.path.exists(f):
                os.remove(f)
        meter = energy_meter().start()  # the whole run; the lo/hi slope removes the lifecycle
        clock = gpu_state_meter().start()
        rc, out, wall, rss = _timed(
            [binary, "--model", args.model, "--data", args.data, "--out", model_out,
             *val_args, "--seed", str(args.seed), "--steps", str(steps),
             "--eval-every", "0", "--backend", args.backend, "--report", rep], env)
        energy = meter.stop()
        gpu_state = clock.stop()
        report = json.load(open(rep)) if os.path.exists(rep) else {}
        sha = None
        if os.path.exists(model_out):
            sha = sha256_hex(model_out)
            os.remove(model_out)
        device = re.search(r"backend \w+ \(([^\n]*)\)", out)
        if rc not in (0, 3):  # 3 = the gate declined: a result, not a failure
            raise SystemExit(f"frontier_run: model_update exited {rc} on the {steps}-step "
                             f"run:\n{out[-1500:]}")
        return {"steps": steps, "exit": rc, "wall_s": wall, "peak_rss_bytes": rss,
                "report": report, "committed_sha256": sha, "energy": energy,
                "gpu_state": gpu_state,
                "device": device.group(1) if device else None,
                "launch_s": launch_overhead_s(wall, report)}

    # The first launch of a freshly built executable is not the runner's:
    # macOS scans a new executable before it starts (XProtect), and a
    # package that embeds its plan is the plan's size — 6.7 s for the
    # 748 MB SmolLM-135M binary on an M5 (2026-12-11), all before main(),
    # so outside every lifecycle clock. Unremoved it landed in the first lo
    # run, which put the 2026-12-09 and 2026-12-10 block-1 slopes at 5 and
    # 157 ms against a 222–229 ms step. One untimed launch takes it first.
    first_launch_s = _timed([binary, "--help"], env)[2]
    if first_launch_s > LAUNCH_NOTE_S:
        print(f"frontier_run: NOTE the binary's first launch took "
              f"{first_launch_s:.1f} s before any timed run (a new "
              "executable is scanned on its first launch; a package that "
              "embeds its plan is large — pack_update.py --no-embed keeps "
              "the plan beside it)")

    slopes, runs = [], []
    for _ in range(args.repeats):
        lo, hi = run(args.lo, "lo"), run(args.hi, "hi")
        runs += [lo, hi]
        slopes.append((hi["wall_s"] - lo["wall_s"]) / (args.hi - args.lo))
    quality = run(args.quality_steps, "quality") if args.quality_steps else None
    if quality and quality["steps"] > args.hi:
        hi_wall = statistics.median(r["wall_s"] for r in runs if r["steps"] == args.hi)
        slope_s = (quality["wall_s"] - hi_wall) / (quality["steps"] - args.hi)
    else:
        slope_s = statistics.median(slopes)
    slow = [r for r in runs + ([quality] if quality else [])
            if r["launch_s"] is not None and r["launch_s"] > LAUNCH_NOTE_S]
    if slow:
        print("frontier_run: WARNING " + ", ".join(
            f"the {r['steps']}-step run spent {r['launch_s']:.1f} s"
            for r in slow) + " outside the runner's own wall clock (process "
            "launch): its whole-process wall time, so the slope and the "
            "energy per step, carry it; the step clock does not")
    clocks = runner_step_ms(runs + ([quality] if quality else []))
    if clocks:
        # Rule 6: the runner's clock is the step; the slope cross-checks it.
        step_s, suspect = statistics.median(clocks) / 1000, False
        if clocks_disagree(slope_s * 1000, step_s * 1000):
            print(f"frontier_run: NOTE the steps-regression slope "
                  f"({slope_s * 1000:.1f} ms) and the runner's step clock "
                  f"({step_s * 1000:.1f} ms) differ by more than 10 %: the "
                  "slope subtracts whole-process wall times, whose load, "
                  "evaluation and commit vary between runs (raise --repeats "
                  "to tighten it); step_ms is the clock's")
    else:
        # A short lo run on a cold file cache (the source model is hashed
        # on load) can outrun the hi run: a non-positive slope is not a
        # number.
        step_s, suspect = slope_s, slope_s <= 0 or min(slopes) <= 0
        if suspect:
            print("frontier_run: WARNING the steps-regression slope is not positive "
                  f"({[round(s * 1000, 1) for s in slopes]} ms): raise --lo / --hi or "
                  "add --quality-steps; the row is marked suspect")
            step_s = abs(step_s) or 1e-9
    compile_report = json.load(open(os.path.join(args.package, "report.json")))
    tokens = compile_report["effective_batch"]
    r0 = quality["report"] if quality else {}
    # Energy per step by the step time's own regression (F6 #134): the hi
    # run's joules less the lo run's over the extra steps, the lifecycle
    # (load, the hash, the evaluations) removed — the median over repeats.
    from seeml.energy import per_step_from_slope
    energy_slopes = [s for s in (per_step_from_slope(lo["energy"], hi["energy"], args.lo, args.hi)
                                 for lo, hi in zip(runs[0::2], runs[1::2])) if s]
    energy = energy_fields((quality or runs[0])["energy"], tokens,
                           j_per_step=statistics.median(energy_slopes) if energy_slopes else None,
                           compute="gpu" if args.backend == "metal" else "cpu")
    report = row(
        "SeeML", args.backend,
        "f32 math, int8 base" if compile_report["quantized_base"]
        else "f32 math, bf16 base" if compile_report["bf16_base"] else "f32",
        package=args.package, seeml_version=compile_report["seeml_version"],
        plan_version=compile_report["plan_version"], plan_hash=compile_report["plan_hash"],
        precision_flag=compile_report.get("precision", "f32"),
        relaxed_gemms=compile_report.get("relaxed_gemms", 0),
        # v20: relaxed_executions below counts these as well.
        relaxed_attention=compile_report.get("relaxed_attention", 0),
        host_key=compile_report.get("kernel_policy", {}).get("host_key"),
        device=(quality or runs[0])["device"], threads=threads,
        config=dict(steps=args.quality_steps, tokens_per_step=tokens,
                    lo=args.lo, hi=args.hi, repeats=args.repeats,
                    # rule 2: the scale the compiler grafted (one per plan).
                    scale=compile_report["adapters"][0]["scale"]
                    if compile_report["adapters"] else None),
        records_digest=sds_records_digest(args.data),
        adapters=len(compile_report["adapters"]),
        adapter_params=sum(a["rank"] * (a["k"] + a["m"]) for a in compile_report["adapters"]),
        arena_bytes=compile_report["arena_bytes"], plan_bytes=compile_report["plan_bytes"],
        step_ms=step_s * 1000,
        step_ms_source="runner clock" if clocks else "steps-regression",
        step_ms_clock=clocks, step_ms_slope=slope_s * 1000,
        step_ms_lohi=statistics.median(slopes) * 1000,
        step_ms_min=min(slopes) * 1000, step_ms_max=max(slopes) * 1000,
        tokens_per_s=tokens / step_s, it_per_s=1 / step_s, tokens_per_step=tokens,
        intercept_s=statistics.median(r["wall_s"] for r in runs if r["steps"] == args.lo)
        - statistics.median(slopes) * args.lo,
        val_loss=r0.get("validation_loss"), val_acc=r0.get("validation_accuracy"),
        train_loss=r0.get("train_loss"), verdict=r0.get("verdict"),
        committed=r0.get("committed"),
        lifecycle=r0.get("lifecycle"),  # Tier D split of the quality run (F9)
        # F42: the relaxed instructions (GEMMs, v20 tiled attention) the
        # quality run executed on a relaxed kernel (0 on the exact kernels),
        # so the row says which kernels it measured.
        relaxed_executions=r0.get("relaxed_executions"),
        committed_sha256=quality["committed_sha256"] if quality else None,
        suspect=suspect,
        wall_quality_s=quality["wall_s"] if quality else None,
        first_launch_s=first_launch_s,
        peak_rss_bytes=max(r["peak_rss_bytes"] for r in runs + ([quality] if quality else [])),
        energy=energy,
        # The runs' GPU clocks merged (median); each run keeps its own.
        gpu_state=merge_gpu_states([r["gpu_state"] for r in
                                    runs + ([quality] if quality else [])]),
        runs=runs + ([quality] if quality else []))
    write_report(args.report, report)
    if args.backend == "metal":
        note_gpu_state("seeml", report["gpu_state"])

    def loss(v):
        # The runner writes a non-finite loss as JSON null: the row carries
        # it for the parity check to refuse by name, and this line says so.
        return f"{v:.4f}" if isinstance(v, (int, float)) else "not finite"
    print(f"frontier_run seeml: {args.backend}: {report['step_ms']:.1f} ms/step, "
          f"{report['tokens_per_s']:.0f} tok/s"
          + (f", val {loss(r0['validation_loss'][0])} -> {loss(r0['validation_loss'][1])}"
             if r0.get("validation_loss") else "")
          + (f", {energy['j_per_token'] * 1000:.3f} mJ/token ({'+'.join(energy['scope'])}, whole-SoC)"
             if energy.get("j_per_token") else ""))
    return 0


# --- the parity checks ---------------------------------------------------------

def row_name(r):
    return f"{r['system']} / {r['backend']} / {r['precision']}"


def loss_rule_exclusions(rows):
    """One line per row the step-0 loss rule (5) does not hold: a row run
    with --skip-eval scored nothing, by request — a throughput row."""
    return [f"{row_name(r)}: run with --skip-eval, a throughput row — "
            "excluded from the step-0 loss rule" for r in rows
            if r.get("skip_eval")]


def parity_problems(rows, geom=None, rank=None, val0_tol=0.02):
    """Every reason the rows are not one comparison (empty = they are)."""
    problems = []
    for r in rows:
        if r.get("suspect") or not r.get("val_loss") or not r.get("tokens_per_s"):
            problems.append(f"{row_name(r)}: "
                            "not a measurement (a failed or suspect run)")
    digests = {r.get("records_digest") for r in rows if r.get("records_digest")}
    if len(digests) > 1:
        problems.append(f"rows train on different records: {sorted(digests)}")
    tokens = {r.get("tokens_per_step") for r in rows}
    if len(tokens) > 1:
        problems.append(f"rows train different tokens per step: {sorted(tokens)}")
    # Rule 2's scale. A row that records none (an older report) is unknown,
    # not a mismatch; the SeeML report prints it to six digits (%g), so the
    # rows agree to a relative 1e-5.
    scales = [r["config"]["scale"] for r in rows
              if isinstance(r.get("config"), dict) and r["config"].get("scale") is not None]
    if scales and max(scales) - min(scales) > 1e-5 * max(abs(x) for x in scales):
        problems.append("rows scale their adapters differently: "
                        f"{sorted({round(x, 6) for x in scales})}")
    if geom and rank:
        for r in rows:
            got = r.get("adapter_params")
            want = expected_adapter_params(geom, rank, seeml=r["system"] == "SeeML")
            if got is not None and got != want:
                problems.append(f"{r['system']} / {r['backend']} / {r['precision']}: "
                                f"{got} adapter parameters, expected {want} at rank {rank}")
    # Rule 5. Every row that evaluated owes a number: a NaN compares false
    # with everything, so it is refused by name, never taken as agreement
    # (or as the base the other rows agree with). A --skip-eval row scored
    # nothing and is left out (loss_rule_exclusions says which).
    scored = [r for r in rows if r.get("val_loss") and not r.get("skip_eval")]

    def step0(r):
        # The runner writes a non-finite loss as JSON null.
        v = r["val_loss"][0]
        return v if isinstance(v, (int, float)) and not isinstance(
            v, bool) and math.isfinite(v) else None

    for r in scored:
        if step0(r) is None:
            problems.append(f"{row_name(r)}: step-0 validation loss is "
                            f"{r['val_loss'][0]!r}, not a number the loss "
                            "rule can compare")
    ref = [r for r in scored if "int8" not in r["precision"]
           and step0(r) is not None]
    if len(ref) > 1:
        base = ref[0]["val_loss"][0]
        for r in ref[1:]:
            if abs(r["val_loss"][0] - base) > val0_tol:
                problems.append(f"{row_name(r)}: "
                                f"step-0 validation loss {r['val_loss'][0]:.4f} vs "
                                f"{ref[0]['system']}'s {base:.4f} (tolerance {val0_tol})")
    return problems


def cmd_check(args):
    report = json.load(open(args.report))
    rows = report["rows"] if isinstance(report, dict) and "rows" in report else [report]
    geom = hf_geometry(args.model_dir) if args.model_dir else None
    problems = parity_problems(rows, geom, args.rank, args.val0_tolerance)
    for note in loss_rule_exclusions(rows):
        print(f"frontier_run: NOTE {note}")
    for p in problems:
        print(f"frontier_run: REFUSED {p}")
    if not problems:
        print(f"frontier_run: {len(rows)} row(s) are one comparison")
    return 3 if problems else 0


def cmd_matrix(args):
    plan = json.load(open(args.plan))
    out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    rows = []
    for i, job in enumerate(plan["rows"]):
        rep = os.path.join(out_dir, f"row_{i:02d}.json")
        if os.path.exists(rep) and not args.force:
            rows.append(json.load(open(rep)))
            continue
        cmd = [sys.executable, os.path.abspath(__file__), job["kind"]] + job["args"] + ["--report", rep]
        print(f"frontier_run: [{i}] {' '.join(cmd[2:])}", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"frontier_run: row {i} failed with {rc}")
            return 1
        rows.append(json.load(open(rep)))
    geom = hf_geometry(plan["model_dir"]) if plan.get("model_dir") else None
    problems = parity_problems(rows, geom, plan.get("rank"), plan.get("val0_tolerance", 0.02))
    notes = loss_rule_exclusions(rows)
    write_report(args.out, {"schema": REPORT_SCHEMA, "plan": args.plan, "rows": rows,
                            "parity_problems": problems, "parity_notes": notes,
                            "host": host_info()})
    for note in notes:
        print(f"frontier_run: NOTE {note}")
    for p in problems:
        print(f"frontier_run: REFUSED {p}")
    print(f"frontier_run: wrote {args.out} ({len(rows)} rows)")
    return 3 if problems else 0


def cmd_records(args):
    records = load_records(args.model_dir, args.text, args.seq_len)
    train_rec, val_rec = split_tail(records, args.val_frac)
    print(f"{len(records)} records of {args.seq_len + 1} ids ({len(train_rec)} train, "
          f"{len(val_rec)} held out), digest {records_digest(records)}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--model-dir", required=True,
                        help="the Hugging Face checkpoint to train")
        sp.add_argument("--corpus", required=True, help="a UTF-8 text file")
        sp.add_argument("--seq-len", type=int, default=128,
                        help="tokens a record (a record holds seq-len + 1 ids)")
        sp.add_argument("--batch", type=int, default=4, help="records a step")
        sp.add_argument("--steps", type=int, default=300, help="optimizer steps")
        sp.add_argument("--lr", type=float, default=1e-4,
                        help="AdamW's learning rate, constant")
        sp.add_argument("--weight-decay", type=float, default=0.01,
                        help="AdamW's decoupled weight decay")
        sp.add_argument("--rank", type=int, default=8, help="the adapters' rank")
        sp.add_argument("--alpha", type=float, default=16.0,
                        help="the adapter scale's numerator, as the compiler's "
                             "--lora-alpha")
        sp.add_argument("--scaling", choices=["alpha_over_r", "alpha_over_sqrt_r"],
                        default="alpha_over_r",
                        help="the adapter scale, as the compiler's --lora-scaling "
                             "(same default)")
        sp.add_argument("--seed", type=int, default=7,
                        help="the row's random seed")
        sp.add_argument("--val-frac", type=float, default=0.1,
                        help="the held-out fraction: the records' tail, as the "
                             "runner's --val-frac")
        sp.add_argument("--report", required=True, help="the row's JSON report")

    t = sub.add_parser("torch", help="a PyTorch row: LoRA under torch.compile "
                       "(or eager), on the CPU or MPS")
    common(t)
    t.add_argument("--device", default="cpu", choices=("cpu", "mps"),
                   help="where the row runs")
    t.add_argument("--compile", type=int, default=1,
                   help="1 runs the model under torch.compile, 0 eagerly")
    t.add_argument("--compile-mode", default="default",
                   help="torch.compile's mode")
    t.add_argument("--dtype", default="f32", choices=("f32", "bf16", "f64"),
                   help="f64 (cpu only) is the reference arithmetic for "
                        "scoring a state, not a benchmark row")
    t.add_argument("--warmup", type=int, default=5,
                   help="steps left out of the median step time")
    t.add_argument("--threads", type=int, default=None,
                   help="default: $SEEML_THREADS, else every core")
    t.add_argument("--lora-seed", type=int, default=42,
                   help="the compiler's --lora-seed, for --lora-init seeml and "
                        "--seeml-checkpoint")
    t.add_argument("--lora-streams", default=None, choices=("sum", "independent"),
                   help="the package's seeml-update-compile --lora-streams: how "
                        "--lora-init seeml and --seeml-checkpoint key each "
                        "adapter's start values (default: the rule "
                        "--seeml-package's report names; with no package, sum; "
                        "a package with no report naming it is refused "
                        "when this run draws SeeML's start values)")
    t.add_argument("--expand-kv-heads", action="store_true",
                   help="repeat grouped key/value heads to full multi-head "
                        "before the adapters attach, as SeeML's importer does: "
                        "the same k/v adapter shapes as a SeeML row")
    t.add_argument("--lora-init", default="torch", choices=("torch", "seeml"),
                   help="adapter start values: this harness's own draw, or the "
                        "ones seeml-update-compile --lora-seed gives each adapter "
                        "(with --order seeml and --expand-kv-heads: a twin of "
                        "the SeeML run, to compare loss curves step by step)")
    t.add_argument("--skip-eval", action="store_true",
                   help="no validation pass before or after (the report's "
                        "val_loss is NaN): for scoring a state's next batch")
    t.add_argument("--seeml-checkpoint", default="",
                   help="start from the adapters a SeeML checkpoint holds (with "
                        "--seeml-package and the plan's --lora-seed); with "
                        "--order seeml the first loss is SeeML's next step's, "
                        "from SeeML's own parameters")
    t.add_argument("--seeml-package", default="",
                   help="the emitted package the checkpoint belongs to, or "
                        "that a --soft-labels row twins. Refused where its "
                        "plan masks attention at document boundaries or "
                        "compiled its own held-out split (this row does "
                        "neither), or where its adapters were compiled at "
                        "another scale than --alpha, --rank and --scaling "
                        "give")
    t.add_argument("--dump-adapters-at", default="",
                   help="comma-separated steps after which to write every "
                        "adapter's A and B to --dump-dir/adapters_<step>.npz")
    t.add_argument("--dump-dir", default="",
                   help="where --dump-adapters-at writes")
    t.add_argument("--soft-labels", default="", metavar="CORPUS.sds",
                   help="train the context-distillation objective (a ctx-kl "
                        "package's) against this SDS v4 corpus's teacher; its "
                        "records must be this row's (checked by digest)")
    t.add_argument("--eval-at", default="",
                   help="comma-separated steps to also evaluate at, in the one "
                        "run (report: val_curve); the trajectory is unchanged")
    t.add_argument("--order", default="torch", choices=("torch", "seeml"),
                   help="batch order: this harness's own, or the one SeeML's "
                        "feeder serves under the same --seed")
    t.set_defaults(fn=cmd_torch)

    m = sub.add_parser("mlx", help="an MLX-LM LoRA row")
    common(m)
    m.add_argument("--dtype", default="bf16", choices=("bf16", "f32"),
                   help="the row's precision (f32 is true f32 only with "
                        "--tf32 0)")
    m.add_argument("--tf32", type=int, default=0,
                   help="f32 rows: 1 keeps MLX's default (TF32-class) matmul")
    m.set_defaults(fn=cmd_mlx)

    s = sub.add_parser("seeml", help="a SeeML row: an emitted package's "
                       "runner, timed by its own step clock")
    s.add_argument("--package", required=True, help="an emitted, built package dir")
    s.add_argument("--model", required=True,
                   help="the SMF the package was compiled for")
    s.add_argument("--data", required=True,
                   help="the corpus the runner trains on")
    s.add_argument("--backend", default="cpu", choices=("cpu", "metal"),
                   help="the runner's --backend")
    s.add_argument("--lo", type=int, default=40,
                   help="the shorter timed run's steps")
    s.add_argument("--hi", type=int, default=160,
                   help="the longer run's steps; the slope between the two "
                        "runs' wall times is the cross-check of a step")
    s.add_argument("--repeats", type=int, default=2,
                   help="lo / hi pairs timed")
    s.add_argument("--quality-steps", type=int, default=300,
                   help="steps of the run whose losses the row reports (0: "
                        "none)")
    s.add_argument("--threads", type=int, default=None,
                   help="default: $SEEML_THREADS, else every core")
    s.add_argument("--seed", type=int, default=7, help="the runner's --seed")
    s.add_argument("--val-frac", type=float, default=0.1,
                   help="the runner's --val-frac, unless the plan compiled "
                        "its own split")
    s.add_argument("--report", required=True, help="the row's JSON report")
    s.set_defaults(fn=cmd_seeml)

    x = sub.add_parser("matrix", help="run a plan's rows (a JSON of "
                       "frontier_run commands) one after another, then check "
                       "their parity")
    x.add_argument("plan")
    x.add_argument("--out", required=True,
                   help="the matrix's JSON report; each row's goes beside it")
    x.add_argument("--force", action="store_true",
                   help="run every row again, even one whose report exists")
    x.set_defaults(fn=cmd_matrix)

    c = sub.add_parser("check", help="hold a row's or a matrix's report to "
                       "the parity rules")
    c.add_argument("report")
    c.add_argument("--model-dir", default=None,
                   help="the Hugging Face checkpoint, for the adapter "
                        "parameter count the rows must have")
    c.add_argument("--rank", type=int, default=None,
                   help="the adapters' rank, for the same count")
    c.add_argument("--val0-tolerance", type=float, default=0.02,
                   help="how far, relative, the rows' step-0 held-out "
                        "losses may differ")
    c.set_defaults(fn=cmd_check)

    y = sub.add_parser("synth", help="write a seeded Llama checkpoint, with "
                       "a BPE tokenizer, for a shape SeeML's tests use")
    y.add_argument("--shape", required=True, choices=sorted(SHAPES),
                   help="the shape to write")
    y.add_argument("--corpus", required=True,
                   help="the UTF-8 text the tokenizer is trained on")
    y.add_argument("--out", required=True, help="the checkpoint directory")
    y.add_argument("--seed", type=int, default=0, help="the weights' seed")
    for key in ("vocab", "hidden", "ffn", "layers", "heads", "kv_heads"):
        y.add_argument("--" + key.replace("_", "-"), type=int, default=None,
                       help=f"override the shape's {key} (tests)")
    y.set_defaults(fn=cmd_synth)

    g = sub.add_parser(
        "generate", help="text from a SeeML-trained model: the checkpoint's "
        "adapters merged into the Hugging Face base, greedy decoding")
    g.add_argument("--model-dir", required=True,
                   help="the Hugging Face checkpoint the package was imported from")
    g.add_argument("--seeml-package", required=True,
                   help="the emitted package (update_plan.seeu, report.json)")
    g.add_argument("--seeml-checkpoint", required=True,
                   help="a checkpoint (--checkpoint) of that package's run")
    g.add_argument("--lora-seed", type=int, default=42,
                   help="the package's seeml-update-compile --lora-seed")
    g.add_argument("--lora-streams", default=None, choices=("sum", "independent"),
                   help="the package's seeml-update-compile --lora-streams "
                        "(default: the rule the package's report names)")
    g.add_argument("--prompt", required=True, help="the text to continue")
    g.add_argument("--max-new-tokens", type=int, default=32,
                   help="the most tokens to add; fewer at an end token")
    g.add_argument("--device", default="cpu", choices=["cpu", "mps"],
                   help="where the merged model runs")
    g.add_argument("--dtype", default="f32", choices=["f32", "f64"],
                   help="the merged model's precision (f64 on the CPU only)")
    g.add_argument("--save", default=None, metavar="DIR",
                   help="also write the merged model as a Hugging Face "
                   "checkpoint (config, safetensors, tokenizer); not "
                   "--model-dir itself")
    g.add_argument("--report", default=None,
                   help="a JSON report of the merge and the continuation")
    g.set_defaults(fn=cmd_generate)

    r = sub.add_parser("records", help="how a text cuts into records: their "
                       "count, the split and their digest")
    r.add_argument("model_dir")
    r.add_argument("text")
    r.add_argument("--seq-len", type=int, default=128, help="tokens a record")
    r.add_argument("--val-frac", type=float, default=0.1,
                   help="the held-out fraction (the tail)")
    r.set_defaults(fn=cmd_records)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
