#!/usr/bin/env python3
"""Certify a plan for relaxed reductions, or refuse to (P3, #77).

The runtime's bitwise-determinism contract makes every reduction accumulate
in float64, in a fixed chunk order — half the SIMD width and a convert per
element on every norm, loss, softmax and attention score. A relaxed-reduction
opcode family (vectorized float32 accumulation, reassociated within one
backend's fixed schedule) would buy that back, at the price of cross-schedule
bit-equality. That price is spent consciously or not at all:

    no certificate, no relaxed plan.

This tool writes the certificate. It runs the plan twice over ITS OWN
operands — the frozen weights in the plan, batches from the real corpus,
the adapters as they actually train — through tool/frontier_exec.py's
interpreter:

  reference  every reduction exact (float64), the contract of today;
  relaxed    the same interpreter with every reduction inside a reduction
             site recomputed in float32 over W independent lanes (strided
             sequential accumulators, combined by a fixed pairwise tree —
             the shape of a SIMD reduction), everything else identical.

and records three kinds of evidence:

  lockstep   per site opcode, on identical inputs: the worst observed
             output error, relative to the output tensor's scale;
  a priori   per reduction, the rounding-error bound that holds for ANY
             summation order of those operands (Higham, Accuracy and
             Stability of Numerical Algorithms, s.3.1 and s.4.2:
             |fl(sum) - sum| <= gamma_n * sum|x_i|, gamma_n = nu/(1 - nu)),
             so the certificate does not depend on the modelled schedule
             being the one a kernel author eventually picks;
  free run   both arms trained for --steps from the same initial state on
             the same batches: the loss-curve deviation, both validation
             losses, and whether the update gate (validation loss must
             improve) holds under either contract.

The certificate is GRANTED only if every enforced site's observed error is
within --max-site-error (the relaxed GEMM site: --max-relaxed-gemm-error),
the free-run deviations are within --max-loss-deviation, and the gate
verdict is the same in both arms. Which sites are enforced, what the
relaxed arm relaxes and the tolerance defaults follow the plan (F2 #130):
an exact plan states P3's contract (relaxed-reductions-f32: every
reduction site, all relaxed in the relaxed arm, loss 1e-4); a plan that
marks instructions kFlagRelaxed states the flagged contract
(relaxed-flagged-instructions: exactly those instructions, relaxed alone,
loss 1e-3 — F2's acceptance line), with every other site measured as
evidence and not enforced, since every backend runs it exact. It binds to the plan by
SHA-256 and by the plan's own sealed hash, and to the corpus by SHA-256; it
carries a digest of itself; given --source, it binds to the source model
by SHA-256 too. `verify` re-checks all of that against a plan and
re-derives the verdict from the recorded evidence, by the rule `certify`
granted under (a document that says granted over measurements that refuse,
or over none, does not verify), and,
given the measured deviations of a real relaxed run (--observed, a
frontier_exec.py diff report of the same plan bytes), that every
certified site was measured and is inside the certified tolerances.
tool/pack_update.py refuses to package a plan beside a certificate that
does not verify against it, and the emitted build.sh of a relaxed plan
refuses to build without one.

A certificate has a strength floor (F2 #206), held by `certify`, `verify`
and tool/pack_update.py alike: no tolerance looser than its ceiling
(TOLERANCE_CEILINGS: site 1e-4, relaxed GEMM 2^-7, loss 1e-2 — the loosest
this project has shipped a certificate under), and a free run of at least
MIN_EVIDENCE_STEPS (2). Looser is not a certificate, whatever it says.

Beside a GRANTED certificate `certify` writes its attestation,
numerics_certificate.attest: one fixed line naming the plan's SHA-256, the
plan's seal and the certificate file's SHA-256. It is what the package's
build.sh — POSIX sh on the device, no JSON parser — checks, whole, before
it compiles the plan's seal into the runner; a refusal has none (and
removes a stale one), so no document that says "refused" builds. Neither
file is keyed: they hold the rule against accident — a stale, edited or
mismatched file — not against someone who writes consistent evidence, or
the line, by hand (docs/formats.md).

A certificate may be scoped to the CPU (--scope cpu, 2026-12-11). Only the
Metal tensor-op kernels round a relaxed GEMM's activation to bfloat16; the
CPU runs the same instructions on Accelerate's f32 SGEMM, which rounds
nothing (one SmolLM-135M step: 1.6e-6 from the exact kernels against
Metal's 3.3e-3). A cpu-scoped certificate models exactly that — the
relaxed arm reorders the f32 sums and rounds no input — under the same
family, tolerances and ceilings, and says so in its contract
("scope": "cpu") and its attestation (" scope=cpu"). The package's
build.sh compiles the scope into the runner beside the seal, and the
runner then runs the plan relaxed on the CPU only: on any other backend
it clears the relaxed permission and runs every instruction exact. A
certificate with no scope covers every backend, as before.

Usage:
    certify_numerics.py certify PLAN_OR_PACKAGE --corpus c.sds
        [--steps N] [--lanes W] [--seed S] [--val-fraction F] [--scope cpu]
        [--max-site-error F] [--max-loss-deviation F] [--out cert.json]
    certify_numerics.py verify cert.json --plan plan.seeu
        [--corpus c.sds] [--source model.smf] [--observed diff.json]

Exit codes: 0 granted / verified; 3 refused / not verified; 1 unusable
input; 2 bad arguments. Needs NumPy for `certify`; `verify` is standard
library only.

The relaxed arm's matrix products run a block of output rows per thread:
SEEML_CERTIFY_THREADS sets how many (default: an Apple-silicon host's
performance cores, else the host's cores — eight at most either way). A
speed knob only — the certificate is the same at any count.
"""
import argparse
import concurrent.futures
import functools
import hashlib
import json
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frontier_exec as fx  # noqa: E402

CERT_SCHEMA = 1
CERT_KIND = "seeml-numerics-certificate"
CERT_FILE = "numerics_certificate.json"
PLAN_FILE = "update_plan.seeu"
# The attestation (F2 #206): the one line a shell can check exactly. The
# emitted build.sh (compiler/backend/packaging/native_emitter.cc) rebuilds
# it from the three files' bytes — `shasum`/`sha256sum` of the plan and of
# the certificate, `od` of the plan's seal — and requires the file to be
# that line and nothing else. Pinning the certificate's own SHA-256 is what
# makes the JSON's content irrelevant to the shell: any edit to it (a
# verdict flipped, a nested document) is another file. Written only after
# check_certificate has passed, so the line implies the full check.
ATTESTATION_FILE = "numerics_certificate.attest"
ATTESTATION_FORMAT = ("seeml-numerics-certificate v1 granted "
                      "plan-sha256={plan_sha256} plan-seal={plan_seal} "
                      "certificate-sha256={certificate_sha256}")
# Appended for a cpu-scoped certificate; build.sh finds CPU_SCOPE_TOKEN in
# the certificate (written by fx.write_report: indent 2, ": " separators).
ATTESTATION_SCOPE_SUFFIX = " scope=cpu"
CPU_SCOPE_TOKEN = '"scope": "cpu"'
# The two contracts a certificate can state (F2 #130's decision,
# 2026-10-30). A certificate certifies the relaxations its plan takes:
#
#   FAMILY          an exact plan (no kFlagRelaxed): P3's contract — every
#                   reduction site of the plan, recomputed as a relaxed-
#                   reduction backend would run it, all of them enforced.
#   FLAGGED_FAMILY  a plan that marks instructions kFlagRelaxed (v18): the
#                   contract is exactly those instructions, as their
#                   certified kernels compute them. The free run's relaxed
#                   arm relaxes them and nothing else, so its deviation is
#                   the shipped arithmetic's; every other site is still
#                   measured, as evidence, but no backend runs it relaxed,
#                   so it is not enforced (the 2026-10-24 SmolLM-135M
#                   package was refused on the softmax cross-entropy site,
#                   a reduction every backend runs exact).
FAMILY = "relaxed-reductions-f32"
FLAGGED_FAMILY = "relaxed-flagged-instructions"
FAMILIES = (FAMILY, FLAGGED_FAMILY)
UNIT_ROUNDOFF = 2.0 ** -24  # float32, round to nearest
# `certify`'s default tolerances per contract, one table so
# tool/pack_update.py can say when a packaged certificate was granted under
# looser ones. The flagged family's loss tolerance is F2's own acceptance
# line (validation loss within 1e-3 relative of the exact run); 1e-4 is the
# reduction family's, which one bf16 rounding of a GEMM's input
# (up to 2^-8 per element) does not meet.
FAMILY_DEFAULTS = {
    FAMILY: {"site_rel": 1e-5, "relaxed_gemm_rel": 2.0 ** -7,
             "loss_rel": 1e-4},
    FLAGGED_FAMILY: {"site_rel": 1e-5, "relaxed_gemm_rel": 2.0 ** -7,
                     "loss_rel": 1e-3},
}
# The ceilings (F2 #206): a tolerance looser than its ceiling is a refusal
# by check_certificate — so by `certify`, `verify` and tool/pack_update.py —
# where one between the default and the ceiling is a NOTE. Before this a
# tolerance had only to be finite and positive, and `--max-*-error 1e30`
# was "granted". Each ceiling is the loosest value a certificate this
# project shipped was issued under (docs/ledger/f2-2026-10-15 and
# f2-2026-10-23: SmolLM-135M at site 1e-4 and loss 1e-2, the softmax
# cross-entropy site having refused at 1e-5; the tree's own relaxed
# fixtures certify at loss 1e-2), so every certificate in the ledger still
# passes and nothing looser ever has:
#   site_rel          1e-4 = 10x the default of both families
#   relaxed_gemm_rel  2^-7 = the default (2x one bf16 rounding's worst
#                     case, 2^-8; until 2026-12-11 this said 4x of 2^-9,
#                     a unit roundoff half the true one) — no certificate
#                     was ever issued above it
#   loss_rel          1e-2 = 10x the flagged default (F2's 1e-3 line),
#                     100x the reduction family's
TOLERANCE_CEILINGS = {
    FAMILY: {"site_rel": 1e-4, "relaxed_gemm_rel": 2.0 ** -7,
             "loss_rel": 1e-2},
    FLAGGED_FAMILY: {"site_rel": 1e-4, "relaxed_gemm_rel": 2.0 ** -7,
                     "loss_rel": 1e-2},
}
# The floor on the free run (F2 #206). One step is not evidence: both arms
# start from the same state, so its one loss compares a single forward
# pass, no update is ever consumed by a later step, and the gate trend
# (last loss below first) is false in both arms by construction. Two is
# the least that carries an update's consequence, and the least the ledger
# holds (f2-2026-10-15 / f2-2026-10-23, where the interpreter costs minutes
# a step at 135M parameters); `certify` defaults to 20.
MIN_EVIDENCE_STEPS = 2
# The relaxed GEMM family (plan v18, kFlagRelaxed): the activation input of
# a frozen-weight GEMM rounded to bfloat16 once (8 significant bits) before
# an f32-accumulating multiply against the exact stored weight — what the
# Metal tensor-op kernels compute. One site name for every such
# instruction, whatever its opcode; its own tolerance, since one bf16
# rounding is up to 2^-8 relative per element where the reductions above
# are 2^-24 per term.
RELAXED_GEMM_SITE = fx.RELAXED_SITE
# The backends a certificate covers: every one (no "scope" in the
# contract, every certificate before 2026-12-11) or the CPU alone, whose
# relaxed GEMMs round no input (see the module docstring).
CPU_SCOPE = "cpu"
SCOPES = ("all", CPU_SCOPE)
# bfloat16, round to nearest: 8 significant bits, so half an ulp is 2^-8
# of the value at most (1 + 2^-8 + tiny rounds to 1 + 2^-7). It was 2^-9
# until 2026-12-11, which left the any-order bound of a relaxed GEMM at
# half its true size: on SmolLM-135M 78 of 8,380 instances — all plain
# products, no addend, bias or activation — measured above their own
# "bound". The bound covers the bare product A@B only: an epilogue
# (addend, bias, activation, alpha) is measured in the observed error but
# not priced in the bound, so a cancelling addend can still exceed it. The
# constant prices the bound and is recorded in the contract; no verdict
# reads either, so no verdict moves.
BF16_UNIT_ROUNDOFF = 2.0 ** -8

# The opcodes whose C++ kernels reduce in float64 today — the only places a
# relaxed family would change arithmetic (runtime/executor: attention.cc,
# normalization.cc, loss.cc, optimizer.cc, elementwise.cc). The GEMMs are
# float32 accumulations already and are not sites (NOT_SITES).
SITES = {
    10: "reduce.rows", 11: "softmax_xent.fwd", 13: "mse.fwd",
    # The masked cross-entropy (S3 #149) folds its target rows in float64
    # as the plain one does; its backward, like 12, only scales.
    51: "softmax_xent_masked.fwd",
    15: "kl_distill.fwd", 26: "layer_norm.fwd", 27: "layer_norm.bwd",
    28: "clip.norm", 31: "rms_norm.fwd", 32: "rms_norm.bwd",
    # The global clip (v24) reduces each gradient's squared norm into the
    # step's one slot, in float64 as clip.norm reduces its own.
    53: "sqnorm.accum",
    35: "attn.fwd", 36: "attn.dp", 38: "softmax_rows.bwd",
    # The masked cached forward (v25) is attn.fwd's kernel over fewer keys,
    # and its own site as the masked tiled forward is.
    56: "attn.fwd.seg",
    # The tiled family (v15) recomputes the same double reductions.
    47: "attn.fwd.tiled", 48: "attn.dq.tiled", 49: "attn.dk.tiled",
    50: "attn.dv.tiled",
    # The masked tiled forward (v26, #191 step 2) is its own site: a
    # certificate that priced the unmasked forward does not cover it.
    57: "attn.fwd.tiled.seg",
    # The context-distillation pair (v28). The forward reduces each row's
    # softmax denominator, its rest mass and the batch's brackets in
    # float64 (the relaxed arm takes the first and the last in lanes; the
    # rest mass stays the sum of the stored q: frontier_exec.py,
    # ctx_kl_forward); and the backward, unlike the other loss backwards, does not
    # only scale: it sums each row's rest mass q_R again, in float64, to
    # complete the teacher over the rest's classes (loss.cc, RestOf).
    59: "ctx_kl.fwd", 60: "ctx_kl.bwd",
}
# The optimizer steps reduce only when they carry a fused clip (plan v12,
# threshold bits in out[1]): then the gradient norm is theirs. The 8-bit
# moment step (v27, #192) carries the same fused clip over the same norm.
FUSED_CLIP_SITES = {17: "sgd.step", 18: "adamw.step", 58: "adamw8.step"}
SITES.update(FUSED_CLIP_SITES)
assert all(fx.OPCODES[k] == v for k, v in SITES.items())
# Every other opcode, by name: no kernel of these reduces in float64. An
# opcode is in exactly one of the two tables — test/tool/
# certify_numerics_test.py walks the plan ABI's opcode list — so a new one
# is classified, not overlooked.
NOT_SITES = frozenset({
    0,                            # nop
    1, 2, 3, 4, 29, 30, 43, 44,   # the GEMMs: float32 accumulations
    5, 6, 9, 19, 20, 21, 42, 46,  # elementwise maps, fill, copy, accumulate
    7, 8, 22, 23, 24, 25,         # activations
    12, 14, 16, 52,               # loss backwards: scale the forward's rows
    33, 34, 45,                   # rotary embeddings and their table
    37, 39, 40,                   # cached attention dV / dQ / dK: float32
                                  # products, as the GEMMs are
    41,                           # embedding gather
    54,                           # clip.global: scales by sqnorm.accum's sum
    55,                           # segment.starts: integers
})


def is_site(ins):
    if ins.flags & fx.FLAG_RELAXED:
        return True
    return ins.opcode in SITES and (ins.opcode not in FUSED_CLIP_SITES or
                                    ins.out[1] != 0)


def site_name(ins):
    """The one gemm.relaxed site for a relaxed GEMM (F72); every other site
    instruction — a relaxed tiled attention one (v20) included — under its
    opcode's reduction site."""
    return fx.site_of(ins) if ins.flags & fx.FLAG_RELAXED else \
        SITES[ins.opcode]


def is_flagged(ins):
    """An instruction the plan marks kFlagRelaxed (v18): one a certified
    relaxed kernel may run, and the only kind the flagged contract
    relaxes."""
    return bool(ins.flags & fx.FLAG_RELAXED)


def family_of(plan):
    """The contract a certificate of `plan` states: the flagged family when
    its train or step program marks any instruction kFlagRelaxed (a GEMM,
    v18, or a tiled attention instruction, v20), P3's reduction family
    otherwise."""
    return FLAGGED_FAMILY if plan.relaxed_instructions else FAMILY


def flagged_sites(plan):
    """The site names of the instructions `plan` marks kFlagRelaxed — the
    flagged contract's enforced sites."""
    return sorted({site_name(i) for name in ("train", "step")
                   for i in plan.sections[name] if is_flagged(i)})


def exceeds(b, a):
    """Whether error `b` is worse than `a`: a NaN is worse than any number,
    and nothing is worse than a NaN already seen."""
    return not (math.isnan(a) or b <= a)


def worse(a, b):
    """The worse of two errors, a NaN worse than any number (`max` drops
    one: max(0.0, nan) is 0.0)."""
    return b if exceeds(b, a) else a


def gamma(n):
    """Higham's gamma_n for float32; inf where the bound is vacuous."""
    nu = n * UNIT_ROUNDOFF
    return nu / (1.0 - nu) if nu < 1.0 else math.inf


class LaneBackend(fx.NumpyBackend):
    """float64 everywhere except reductions, which run in float32 over
    `lanes` strided accumulators. Tracks, per reduction, the a-priori bound
    relative to the result's scale (worst over the current instruction)."""

    def __init__(self, lanes, round_inputs=True):
        super().__init__("float64")
        if lanes < 1 or lanes & (lanes - 1):
            raise fx.PlanError("--lanes must be a power of two")
        self.lanes, self.name = lanes, f"relaxed-f32x{lanes}"
        self.bound_rel = 0.0
        self._input_roundoff = 0.0  # set by relax_input for the next matmul
        # False under a cpu-scoped contract: the CPU's relaxed GEMMs (f32
        # SGEMM) round no input, so the arm reorders the sums and no more.
        self.round_inputs = round_inputs

    relaxed_gemms = True  # the relaxed arm models the v18 GEMM family

    def relax_input(self, a):
        if not self.round_inputs:
            return a
        self._input_roundoff = BF16_UNIT_ROUNDOFF
        return fx.round_bf16(self.np, a)

    def _note(self, bound, result):
        scale = float(self.np.abs(result).max()) if result.size else 0.0
        if scale > 0.0:
            self.bound_rel = max(self.bound_rel,
                                 float(self.np.max(bound)) / scale)

    def _lane_sum(self, terms, axis):
        """sum over `axis` of float32 `terms`: `lanes` sequential float32
        accumulators over strided elements, then a pairwise tree."""
        np = self.np
        v = np.moveaxis(terms, axis, -1)
        n = v.shape[-1]
        pad = -n % self.lanes
        if pad:
            v = np.concatenate(
                [v, np.zeros(v.shape[:-1] + (pad,), np.float32)], -1)
        v = v.reshape(v.shape[:-1] + (-1, self.lanes))
        acc = np.cumsum(v, axis=-2, dtype=np.float32)[..., -1, :]
        while acc.shape[-1] > 1:
            acc = acc[..., 0::2] + acc[..., 1::2]
        return acc[..., 0]

    def sum(self, t, axis, keepdims=False):
        np = self.np
        terms = np.asarray(t).astype(np.float32)
        out = self._lane_sum(terms, axis)
        n = terms.shape[axis]
        self._note(gamma(n) * np.abs(terms.astype(np.float64)).sum(axis), out)
        out = out.astype(np.float64)
        return np.expand_dims(out, axis) if keepdims else out

    def mean(self, t, axis, keepdims=False):
        n = self.np.asarray(t).shape[axis]
        return self.sum(t, axis, keepdims) / n

    def matmul(self, a, b):
        """a @ b as float32 dot products, each lane-accumulated: the
        products are rounded once (hence gamma_{K+1}), then summed. The
        lanes are walked one k at a time — the same f32 additions in the
        same order as `_lane_sum` over the materialized products, without
        the [M, N, K] tensor that order would need (58 GB at a 49,152-wide
        LM head).

        A [M, K] @ [K, N] product goes by row blocks (`_matmul_blocks`):
        the same multiplies and adds, element for element, so the same
        bits. Walked whole, one k at a time, the product was 96 % of a
        certification run and put a 0.5 B-parameter plan out of reach (a
        rank-one update of the full [M, N] output per k: 311 MB a step at
        a 151,936-wide head)."""
        np = self.np
        a32 = np.asarray(a).astype(np.float32)
        b32 = np.asarray(b).astype(np.float32)
        k = a32.shape[-1]
        if a32.ndim == 2 and b32.ndim == 2:
            out = self._matmul_blocks(a32, b32)
        else:
            acc = np.zeros(a32.shape[:-1] + (b32.shape[-1], self.lanes),
                           np.float32)
            for i in range(k):
                acc[..., i % self.lanes] += (a32[..., :, i, None] *
                                             b32[..., i, None, :])
            out = self._lane_tree(acc)
        b32 = np.swapaxes(b32, -1, -2)
        # A bf16-rounded input (v18) adds its unit roundoff to every term,
        # on top of the summation's gamma; the term is over the rounded
        # operand, which is within (1 + u) of the exact one.
        u_in, self._input_roundoff = self._input_roundoff, 0.0
        factor = gamma(k + 1) + u_in * (1.0 + gamma(k + 1))
        self._note(factor * (np.abs(a32.astype(np.float64)) @
                             np.abs(np.swapaxes(b32, -1, -2).astype(
                                 np.float64))), out)
        return out.astype(np.float64)

    @staticmethod
    def _lane_tree(acc):
        """[..., lanes] -> [...]: the fixed pairwise tree over the lanes."""
        while acc.shape[-1] > 1:
            acc = acc[..., 0::2] + acc[..., 1::2]
        return acc[..., 0]

    # A row block's output, in float32 elements: the block and its product
    # temporary stay in cache while every k passes over them.
    BLOCK_FLOATS = 1 << 16

    def _matmul_blocks(self, a32, b32):
        """`matmul`'s schedule for a 2-D product, a block of output rows at
        a time. Per output element nothing moves: lane k mod W takes
        f32(a[m, k] * b[k, n]) in increasing k, and the lanes combine by
        the same tree. A traversal only — the blocks are disjoint rows, so
        the result does not depend on the block size or on how many
        workers take them (NumPy's ufuncs release the interpreter lock, so
        the blocks run on threads)."""
        np = self.np
        m, k = a32.shape
        n = b32.shape[1]
        lanes = self.lanes
        b32 = np.ascontiguousarray(b32)
        rows = max(1, min(m, self.BLOCK_FLOATS // max(1, n)))
        out = np.empty((m, n), np.float32)

        def block(m0):
            m1 = min(m, m0 + rows)
            cols = np.ascontiguousarray(a32[m0:m1].T)  # [K, rows]
            acc = np.zeros((lanes, m1 - m0, n), np.float32)
            term = np.empty((m1 - m0, n), np.float32)
            for i in range(k):
                np.multiply(cols[i][:, None], b32[i][None, :], out=term)
                lane = acc[i % lanes]
                np.add(lane, term, out=lane)
            out[m0:m1] = self._lane_tree(np.moveaxis(acc, 0, -1))

        starts = range(0, m, rows)
        workers = min(len(starts), matmul_workers())
        if workers <= 1:
            for m0 in starts:
                block(m0)
        else:
            with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                list(pool.map(block, starts))
        return out


def performance_cores():
    """An Apple-silicon host's performance-core count, or None where the
    host does not say (another OS, no sysctl) or has one kind of core
    (hw.nperflevels below two — an Intel Mac, where the first level would
    be every core it has).

    "Performance" is the host's top tier, hw.perflevel0, under whatever
    name it has (the M5 of `matmul_workers` calls it "Super", over an
    "Efficiency" tier); what the tier below it is, is not read."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.nperflevels",
             "hw.perflevel0.physicalcpu"],
            capture_output=True, text=True, timeout=5).stdout
        levels, count = (int(field) for field in out.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return count if levels > 1 and count > 0 else None


@functools.lru_cache(maxsize=None)
def host_workers():
    """The worker count where SEEML_CERTIFY_THREADS sets none: an
    Apple-silicon host's performance cores, else the host's cores — eight
    at most either way, and never more cores than the interpreter counts
    (`os.cpu_count`, which `-X cpu_count` overrides where the interpreter
    has it).

    Asked of the host once a process: every 2-D product reads the count,
    and `performance_cores` starts a process for it (2026-12-04, the M5
    of `matmul_workers` in the same state: 2.5 ms a reading against
    0.04 ms for a small product; asked every time, 654 readings and 1.9
    of the 4.6 s of this tool's test module)."""
    cores = os.cpu_count() or 1
    return min(8, cores, performance_cores() or cores)


def matmul_workers():
    """Threads for the relaxed arm's row blocks: SEEML_CERTIFY_THREADS, else
    the host's count (`host_workers`). A speed knob only (`_matmul_blocks`).

    The blocks hand the interpreter lock back and forth, and past the
    performance cores that costs more than the extra threads give
    (2026-12-04, an M5 with four performance and six efficiency cores, on
    battery in Low Power Mode: the 42 M stand-in's certificate in 101 s at
    one worker, 68 at two, 64 at three, 57 at four, 65 at six, 66 at eight,
    system time 0.6 s to 36 s; Qwen2.5-0.5B's in 846 s at four against
    1,011 s at eight, one run each). Nothing was measured off Apple
    silicon, so the rule there is unchanged; and nothing past eight
    workers, so a host with more performance cores than that keeps the
    eight it had. Two cases take the new count unmeasured: a host whose
    second tier is not efficiency cores (the count is the top tier's,
    whatever is below it — `performance_cores`), and an interpreter
    running without the lock, where there is none to hand over."""
    try:
        asked = int(os.environ.get("SEEML_CERTIFY_THREADS", "0"))
    except ValueError:
        asked = 0
    if asked > 0:
        return asked
    return host_workers()


class DryMemory:
    """Reads through to a real Memory; captures writes instead of storing
    them — one instruction's relaxed result on the reference arm's inputs."""

    def __init__(self, mem):
        self.mem, self.writes, self.np = mem, [], mem.np

    def read(self, ref, shape, kind="<f4"):
        return self.mem.read(ref, shape, kind)

    def frozen(self, *args, **kwargs):
        return self.mem.frozen(*args, **kwargs)

    def write(self, ref, tensor):
        np = self.mem.np
        self.writes.append((ref, np.asarray(tensor, np.float64).astype(
            np.float32).reshape(-1)))

    # The 8-bit moment step's host state (v27, #192). Its codes and scales
    # are read through; what it would store of them is not captured — a
    # relative error does not measure an integer code, and the clipped
    # gradient the site reduces is measured through the parameter the step
    # writes first (`write` above).
    def read_host(self, ref, count, kind):
        return self.mem.read_host(ref, count, kind)

    def write_host(self, ref, array):
        pass


class RelaxedExecutor(fx.Executor):
    """The relaxed arm: the instructions the contract relaxes through the
    lane backend — every site under P3's family, only the flagged ones
    under the flagged family (`relax`)."""

    def __init__(self, plan, lanes, source=None, relax=is_site,
                 round_inputs=True):
        super().__init__(plan, fx.NumpyBackend("float64"), source)
        self.lane = LaneBackend(lanes, round_inputs)
        self.relax = relax

    def execute(self, section, scalars=None, on_instruction=None):
        scalars = scalars or self.step_scalars()
        for index, ins in enumerate(self.plan.sections[section]):
            x = self.lane if self.relax(ins) else self.x
            self.dispatch(section, ins, x, scalars)
            if on_instruction:
                on_instruction(index, ins)


class LockstepExecutor(fx.Executor):
    """The reference arm, measuring each site instruction's relaxed result
    against its exact one on the same inputs."""

    def __init__(self, plan, lanes, source=None, round_inputs=True):
        super().__init__(plan, fx.NumpyBackend("float64"), source)
        self.lane, self.sites = LaneBackend(lanes, round_inputs), {}
        # The sites a kFlagRelaxed instruction was measured at: a relaxed
        # attention site shares its name with the eval program's exact
        # instructions, so `sites` alone cannot say a flagged one ran.
        self.flagged_measured = set()
        # Where each site's worst error was seen (`instance`) — for the
        # report line, not the certificate: a refusal then names the
        # instruction that decided it.
        self.worst_at = {}

    def instance(self, section, index, ins):
        """(optimizer step — fx.Executor.step, 0 before the first —,
        program, instruction index in it, opcode, [M, N, K] or None): the
        extents of a relaxed GEMM, whose out words are M, N and K; every
        other site's out words are packed geometry, memory references or
        threshold bits, so none are given."""
        dims = (tuple(ins.out) if site_name(ins) == RELAXED_GEMM_SITE
                else None)
        return (self.step, section, index, fx.OPCODES[ins.opcode], dims)

    def execute(self, section, scalars=None, on_instruction=None):
        np = self.x.np
        scalars = scalars or self.step_scalars()
        for index, ins in enumerate(self.plan.sections[section]):
            if not is_site(ins):
                self.dispatch(section, ins, self.x, scalars)
                continue
            dry = DryMemory(self.mem)
            self.lane.bound_rel = 0.0
            self.dispatch(section, ins, self.lane, scalars, mem=dry)
            exact = []
            self.mem.recorder = lambda off, values: exact.append((off, values))
            self.dispatch(section, ins, self.x, scalars)
            self.mem.recorder = None
            name = site_name(ins)
            stat = self.sites.setdefault(name, {
                "instances": 0, "observed_rel": 0.0, "bound_rel": 0.0,
                "by_opcode": {}})
            stat["instances"] += 1
            # The first instance stands until one is worse, so a site whose
            # error is zero everywhere (or whose outputs are all zero) still
            # names where it was measured.
            self.worst_at.setdefault(name, self.instance(section, index, ins))
            stat["bound_rel"] = max(stat["bound_rel"], self.lane.bound_rel)
            if is_flagged(ins):
                self.flagged_measured.add(name)
            # A site spans opcodes (the relaxed GEMM site covers every
            # kGemm* form): the certificate carries the worst relative
            # error per opcode as well as per site.
            opcode = fx.OPCODES[ins.opcode]
            by_opcode = stat["by_opcode"]
            by_opcode.setdefault(opcode, 0.0)
            for (_, got), (_, want) in zip(dry.writes, exact):
                if not want.size:
                    continue
                # NumPy's max keeps a NaN, so a non-finite result on either
                # arm reaches the certificate as a non-finite error.
                scale = float(np.abs(want).max())
                worst = float(np.abs(got.astype(np.float64) -
                                     want.astype(np.float64)).max())
                if scale == 0.0:
                    if math.isfinite(worst):
                        continue  # an all-zero output has no scale
                else:
                    worst /= scale
                if exceeds(worst, stat["observed_rel"]):
                    self.worst_at[name] = self.instance(section, index, ins)
                stat["observed_rel"] = worse(stat["observed_rel"], worst)
                by_opcode[opcode] = worse(by_opcode[opcode], worst)


sha256_file = fx.sha256_file


def self_digest(cert):
    body = {k: v for k, v in cert.items() if k != "digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def where_worst(at):
    """'  (worst: train program instruction 41 at step 6, gemm.nt.bf16
    512x576x576)' for a site's worst instance as LockstepExecutor.worst_at
    records it (`instance`); '' for none."""
    if not at:
        return ""
    step, section, index, opcode, dims = at
    when = (f"{section} program instruction {index}" +
            (f" at step {step}" if step else ""))
    extents = f" {'x'.join(map(str, dims))}" if dims else ""
    return f"  (worst: {when}, {opcode}{extents})"


def resolve_plan(path):
    return os.path.join(path, PLAN_FILE) if os.path.isdir(path) else path


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


def cmd_certify(args):
    np = fx.require_numpy()
    plan_path = resolve_plan(args.target)
    plan = fx.Plan.load(plan_path)
    # The source model the eval program reads (v17): the certificate
    # binds to it by SHA-256 so `verify --source` can refuse another
    # file (review N35). Whether the file IS the model the plan was
    # compiled from is the plan header's ContentHash64, which the C++
    # probe checks on every eval section (a Python port would be a
    # second copy of the identity contract).
    source = ({"file": os.path.basename(args.source),
               "sha256": sha256_file(args.source)}
              if args.source else None)

    def feed():
        # As the device prepares the corpus: a compiled split recomputed
        # from the plan (a --val-fraction is then refused), else the
        # positional split; the whole corpus checked before the split.
        corpus, val = fx.corpus_for_plan(np, plan, args.corpus,
                                         args.val_fraction)
        corpus.enable_shuffle(args.seed)
        return corpus, val

    # The contract (F2 #130): what this plan relaxes decides which sites
    # are enforced, what the relaxed arm relaxes, and the defaults of any
    # tolerance not given on the command line.
    family = family_of(plan)
    defaults = FAMILY_DEFAULTS[family]
    site_tol = (defaults["site_rel"] if args.max_site_error is None
                else args.max_site_error)
    gemm_tol = (defaults["relaxed_gemm_rel"]
                if args.max_relaxed_gemm_error is None
                else args.max_relaxed_gemm_error)
    loss_tol = (defaults["loss_rel"] if args.max_loss_deviation is None
                else args.max_loss_deviation)
    # The strength floor (F2 #206), before anything is measured: a
    # certificate asked for above a ceiling would be refused by every
    # check_certificate afterwards, so it is refused here and none is
    # written. The ceilings follow the plan's family, which is why this is
    # a refusal (3) and not an argument error.
    weak = strength_problems({
        "contract": {"family": family},
        "tolerances": {"site_rel": site_tol, "relaxed_gemm_rel": gemm_tol,
                       "loss_rel": loss_tol},
        "evidence": {"steps": args.steps}})
    if weak:
        for problem in weak:
            print(f"certify_numerics: REFUSED {problem}")
        print("certify_numerics: refused — no certificate written "
              "(--max-site-error, --max-relaxed-gemm-error, "
              "--max-loss-deviation and --steps are held to "
              "TOLERANCE_CEILINGS and MIN_EVIDENCE_STEPS)")
        return 3
    relax = is_flagged if family == FLAGGED_FAMILY else is_site

    # Lockstep evidence rides the reference arm of the free run: the
    # operands every site sees are the ones real training produces.
    # The scope decides what the relaxed arm models (module docstring):
    # under "cpu" no relaxed GEMM rounds its input.
    round_inputs = args.scope != CPU_SCOPE
    arms = {"reference": LockstepExecutor(plan, args.lanes, args.source,
                                          round_inputs),
            "relaxed": RelaxedExecutor(plan, args.lanes, args.source,
                                       relax, round_inputs)}
    runs = {}
    for name, ex in arms.items():
        corpus, val = feed()
        can_eval = val is not None and bool(plan.sections["eval"])
        run = {"loss_curve": []}
        if can_eval:
            run["val_initial"] = ex.evaluate(val)
        for _ in range(args.steps):
            run["loss_curve"].append(ex.train_step(corpus))
        if can_eval:
            run["val_final"] = ex.evaluate(val)
            run["gate_improved"] = run["val_final"] < run["val_initial"]
        else:  # the engine's fallback: the training-loss trend
            run["gate_improved"] = run["loss_curve"][-1] < run["loss_curve"][0]
        runs[name] = run

    ref, rlx = runs["reference"], runs["relaxed"]
    finite = all(math.isfinite(v) for r in runs.values()
                 for v in r["loss_curve"])
    free_run = {
        "loss_max_rel_dev": max(rel(a, b) for a, b in zip(
            rlx["loss_curve"], ref["loss_curve"])) if finite else math.inf,
        "loss_final_reference": ref["loss_curve"][-1],
        "loss_final_relaxed": rlx["loss_curve"][-1],
        "gate_improved_reference": ref["gate_improved"],
        "gate_improved_relaxed": rlx["gate_improved"],
    }
    if "val_final" in ref:
        free_run.update(val_initial=ref["val_initial"],
                        val_final_reference=ref["val_final"],
                        val_final_relaxed=rlx["val_final"],
                        val_rel_dev=rel(rlx["val_final"], ref["val_final"]))

    sites = arms["reference"].sites
    # The flagged contract enforces the sites a kFlagRelaxed instruction was
    # measured at; one that never ran is left out, so `uncovered_sites`
    # refuses the document for this plan whatever its verdict says.
    flagged = flagged_sites(plan) if family == FLAGGED_FAMILY else []
    measured = arms["reference"].flagged_measured
    enforced = (sorted(sites) if family == FAMILY
                else [s for s in flagged if s in measured])
    never_ran = (["a relaxed instruction never ran in the free run, so its "
                  "site was not measured: raise --steps"]
                 if sites and any(s not in measured for s in flagged)
                 else [])

    cert = {
        "schema": CERT_SCHEMA, "kind": CERT_KIND,
        "seeml_tool": "certify_numerics",
        "plan": {"file": os.path.basename(plan_path),
                 "sha256": sha256_file(plan_path),
                 "plan_hash": f"{plan.plan_hash:016x}",
                 "version": plan.version,
                 "relaxed_gemms": plan.relaxed_gemms,
                 "source_model_hash": f"{plan.source_model_hash:016x}"},
        "corpus": {"file": os.path.basename(args.corpus),
                   "sha256": sha256_file(args.corpus)},
        "source": source,
        # `sites` are the enforced ones; evidence.sites is every site
        # measured (under the flagged family, the reductions no backend
        # relaxes appear there only).
        "contract": {"family": family, "model_lanes": args.lanes,
                     "unit_roundoff": UNIT_ROUNDOFF,
                     "bf16_unit_roundoff": BF16_UNIT_ROUNDOFF,
                     "sites": enforced,
                     # Absent: every backend (the pre-2026-12-11 meaning).
                     **({"scope": CPU_SCOPE} if args.scope == CPU_SCOPE
                        else {})},
        "evidence": {"steps": args.steps, "seed": args.seed,
                     "val_fraction": fx.effective_val_fraction(
                         plan, args.val_fraction),
                     "split": ("compiled" if plan.data_flags &
                               fx.formats.DATA_FLAG_SPLIT else "positional"),
                     "sites": {k: sites[k] for k in sorted(sites)},
                     "free_run": free_run},
        "tolerances": {"site_rel": site_tol,
                       "relaxed_gemm_rel": gemm_tol,
                       "loss_rel": loss_tol},
    }
    reasons = conclude(cert, plan_path, never_ran)["reasons"]

    print(f"certify_numerics: contract {family} over "
          f"{len(enforced)} enforced site(s)"
          + ("; scope cpu: the relaxed GEMMs round no input, and the "
             "runner runs the plan relaxed on the CPU only"
             if args.scope == CPU_SCOPE else ""))
    worst_at = arms["reference"].worst_at
    for name, stat in cert["evidence"]["sites"].items():
        print(f"certify_numerics: {name:<18} {stat['instances']:>5} "
              f"instance(s)  observed {stat['observed_rel']:.2e}  "
              f"any-order bound {stat['bound_rel']:.2e}"
              + ("" if name in enforced else
                 "  (evidence only: no instruction runs it relaxed)")
              + where_worst(worst_at.get(name)))
    print(f"certify_numerics: free run over {args.steps} step(s): loss "
          f"deviation {free_run['loss_max_rel_dev']:.2e}"
          + (f", validation {free_run['val_final_reference']:.6f} vs "
             f"{free_run['val_final_relaxed']:.6f} "
             f"({free_run['val_rel_dev']:.2e})" if "val_rel_dev" in free_run
             else "")
          + f"; gate improved: reference {ref['gate_improved']}, relaxed "
            f"{rlx['gate_improved']}")
    for reason in reasons:
        print(f"certify_numerics: REFUSED {reason}")
    out = args.out or os.path.join(os.path.dirname(plan_path) or ".",
                                   CERT_FILE)
    fx.write_report(out, cert)
    print(f"certify_numerics: {cert['verdict']} — wrote {out}")
    # The attestation (F2 #206), only for a certificate the full check
    # passes; anything else leaves none behind, so the package's build.sh
    # cannot build beside a refusal.
    problems = check_certificate(cert, plan_path)
    if problems:
        remove_attestation(out)
        if not reasons:  # granted by the measurements, refused by the check
            for problem in problems:
                print(f"certify_numerics: NOT VERIFIED {problem}")
            return 3
    else:
        print("certify_numerics: attested — wrote "
              f"{write_attestation(out, plan_path)}")
    return 3 if reasons else 0


def measurement(value):
    """A recorded measurement as a number; NaN — which no tolerance admits —
    for one that is absent or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    return value


def refusal_reasons(cert):
    """Every reason the evidence `cert` records does not support a grant
    under the tolerances it states (empty = it does). The grant rule's one
    owner: `certify` takes its verdict from it and `check_certificate`
    holds a document that says "granted" to it, so a verdict is never
    taken on the document's word. A function of the document alone; what
    the plan adds is `uncovered_sites`. A measurement that is missing or
    not finite refuses."""
    contract, evidence = cert["contract"], cert["evidence"]
    tolerances = cert["tolerances"]
    sites, free_run = evidence.get("sites"), evidence.get("free_run")
    if not isinstance(sites, dict) or not isinstance(free_run, dict):
        return ["the certificate records no site measurements or no free "
                "run: there is no evidence for a verdict"]
    reasons = []
    if not sites:
        reasons.append("the plan has no reduction site to relax")
    enforced = list(contract["sites"])
    # P3's family enforces every site it measured (`certify`: the sorted
    # evidence), so there a measurement the contract's list leaves out is
    # held all the same — a refusal with its failing site struck from the
    # list is still one. The flagged family enforces the plan's relaxed
    # sites, which `uncovered_sites` holds the list to.
    if contract.get("family") == FAMILY:
        enforced += sorted(set(sites) - set(enforced))
    for name in enforced:
        stat = sites.get(name)
        if not (isinstance(stat, dict) and
                measurement(stat.get("instances")) > 0):
            reasons.append(f"{name}: an enforced site that was never "
                           "measured")
            continue
        observed = measurement(stat.get("observed_rel"))
        key = "relaxed_gemm_rel" if name == RELAXED_GEMM_SITE else "site_rel"
        tolerance = measurement(tolerances.get(key))
        # A site whose own tolerance the document does not state as a
        # number is refused, and by name. (check_observed would hold the
        # relaxed GEMM site to site_rel in that case; `verify` reaches it
        # only past this refusal.)
        if math.isnan(tolerance):
            reasons.append(f"{name}: the certificate states no usable "
                           f"{key} tolerance to hold it to")
        elif not observed <= tolerance:
            reasons.append(f"{name}: observed relative error "
                           f"{observed:.3e} exceeds {tolerance:.1e}")
    loss_tol = measurement(tolerances.get("loss_rel"))
    # A run with no validation split records no val_rel_dev.
    for key in ("loss_max_rel_dev", "val_rel_dev"):
        if key == "val_rel_dev" and key not in free_run:
            continue
        deviation = measurement(free_run.get(key))
        if not deviation <= loss_tol:
            reasons.append(f"{key} {deviation:.3e} exceeds {loss_tol:.1e}")
    gates = [free_run.get("gate_improved_reference"),
             free_run.get("gate_improved_relaxed")]
    if not all(isinstance(gate, bool) for gate in gates):
        reasons.append("the free run records no update-gate verdict for "
                       "both contracts")
    elif gates[0] != gates[1]:
        reasons.append("the update gate decides differently under the two "
                       "contracts")
    return reasons


def uncovered_sites(cert, plan_path):
    """Every relaxed site of the plan at `plan_path` that `cert` does not
    enforce, as a sentence each (v18 / v20): a plan whose train / step
    programs carry relaxed instructions is vouched for only by a
    certificate that priced every one of their sites — gemm.relaxed for
    the GEMMs, each attention opcode's own site for the tiled family."""
    with open(plan_path, "rb") as f:
        opcodes = fx.formats.relaxed_opcodes(f)
    needed = {}
    for op in opcodes:
        name = (RELAXED_GEMM_SITE if op in fx.formats.RELAXED_GEMM_OPCODES
                else fx.OPCODES.get(op, str(op)))
        needed[name] = needed.get(name, 0) + 1
    return [f"the plan carries {count} relaxed instruction(s) at the {name} "
            "site the certificate does not cover"
            for name, count in sorted(needed.items())
            if name not in cert["contract"]["sites"]]


def conclude(cert, plan_path, why_uncovered=()):
    """Gives a certificate document its verdict, reasons and digest: granted
    exactly when its evidence supports a grant (`refusal_reasons`) and it
    covers every relaxed site of its plan (`uncovered_sites`).
    `why_uncovered` is what the measuring run says first about a site it
    left uncovered. Returns `cert`."""
    uncovered = uncovered_sites(cert, plan_path)
    cert["reasons"] = (refusal_reasons(cert) +
                       (list(why_uncovered) if uncovered else []) + uncovered)
    cert["verdict"] = "refused" if cert["reasons"] else "granted"
    cert["digest"] = self_digest(cert)
    return cert


def strength_problems(cert):
    """Every reason `cert` is too weak to be a certificate, whatever plan
    it names (empty = it is strong enough): a tolerance above its family's
    ceiling, a free run shorter than the floor (F2 #206). A function of
    the document alone, so the ledger's certificates can be held to it
    without their plans. Tolerances that are not positive finite numbers
    are check_certificate's to name."""
    problems = []
    contract = cert.get("contract")
    family = contract.get("family") if isinstance(contract, dict) else None
    ceilings = TOLERANCE_CEILINGS.get(family, TOLERANCE_CEILINGS[FAMILY])
    tolerances = cert.get("tolerances")
    for key, ceiling in ceilings.items():
        value = (tolerances if isinstance(tolerances, dict) else {}).get(key)
        if (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value > ceiling):
            problems.append(f"tolerance {key} {value:.1e} is looser than "
                            f"its ceiling {ceiling:.1e}: above it a "
                            "certificate certifies nothing")
    evidence = cert.get("evidence")
    steps = evidence.get("steps") if isinstance(evidence, dict) else None
    if not isinstance(steps, int) or isinstance(steps, bool):
        problems.append("the certificate records no evidence steps "
                        f"({steps!r})")
    elif steps < MIN_EVIDENCE_STEPS:
        problems.append(f"the free run is {steps} step(s), below the "
                        f"floor of {MIN_EVIDENCE_STEPS}: one step is not "
                        "evidence")
    return problems


def plan_seal(plan_path):
    """The plan's seal — PlanHeader::plan_hash, 8 bytes little-endian at
    the header's offset — as 16 hex digits, read as the emitted build.sh
    reads it (`od`): from the file, not from a parsed plan."""
    at = fx.formats.PLAN_HEADER.offsets["plan_hash"]
    try:
        with open(plan_path, "rb") as f:
            f.seek(at)
            raw = f.read(8)
    except OSError as e:
        raise fx.PlanError(f"cannot read {plan_path}: {e}")
    if len(raw) != 8:
        raise fx.PlanError(f"{plan_path}: too short to carry a plan seal")
    return f"{int.from_bytes(raw, 'little'):016x}"


def attestation_path(cert_path):
    """Where a certificate's attestation lives: beside it, the same name
    with `.attest` for `.json` (numerics_certificate.attest in a
    package)."""
    stem = cert_path[:-5] if cert_path.endswith(".json") else cert_path
    return stem + ".attest"


def attestation_line(cert_path, plan_path):
    """The one line that attests `cert_path` for `plan_path`, from the two
    files' bytes — the line build.sh recomputes."""
    line = ATTESTATION_FORMAT.format(
        plan_sha256=sha256_file(plan_path), plan_seal=plan_seal(plan_path),
        certificate_sha256=sha256_file(cert_path))
    # A cpu-scoped certificate says so on the line, and build.sh derives
    # the same suffix from the certificate's own bytes: a line that drops
    # it, or a scope build.sh cannot read, is a mismatch and no build —
    # never a runner that runs the plan relaxed on another backend.
    return line + (ATTESTATION_SCOPE_SUFFIX
                   if certificate_scope(cert_path) == CPU_SCOPE else "")


def certificate_scope(cert_path):
    """The scope a certificate file states: CPU_SCOPE or "all"."""
    try:
        with open(cert_path) as f:
            contract = json.load(f).get("contract") or {}
    except (OSError, ValueError) as e:
        raise fx.PlanError(f"cannot read {cert_path}: {e}")
    return contract.get("scope", "all")


def write_attestation(cert_path, plan_path):
    """Writes the attestation of a certificate the caller has just passed
    through check_certificate — never call it otherwise: the line is what
    the device-side build trusts in place of the full check. Returns its
    path."""
    path = attestation_path(cert_path)
    line = attestation_line(cert_path, plan_path)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="ascii", newline="\n") as f:
            f.write(line + "\n")
        os.replace(tmp, path)
    except OSError as e:
        raise fx.PlanError(f"cannot write {path}: {e}")
    return path


def remove_attestation(cert_path):
    """A certificate that does not verify leaves no attestation behind."""
    try:
        os.unlink(attestation_path(cert_path))
    except FileNotFoundError:
        pass
    except OSError as e:
        raise fx.PlanError(
            f"cannot remove {attestation_path(cert_path)}: {e}")


def check_certificate(cert, plan_path, corpus_path=None, source_path=None):
    """Every reason `cert` does not vouch for the plan at `plan_path`
    (empty = it does). Standard library only: tool/pack_update.py calls
    this on the build host's tier-0 Python."""
    problems = []
    if (not isinstance(cert, dict) or cert.get("kind") != CERT_KIND
            or cert.get("schema") != CERT_SCHEMA):
        return [f"not a schema-{CERT_SCHEMA} {CERT_KIND}"]
    try:
        if cert.get("digest") != self_digest(cert):
            problems.append("the certificate was edited after it was "
                            "written (digest mismatch)")
        if cert["plan"]["sha256"] != sha256_file(plan_path):
            problems.append("the certificate was issued for a different "
                            "plan (SHA-256 mismatch) — re-certify after "
                            "recompiling")
        if corpus_path and cert["corpus"]["sha256"] != sha256_file(
                corpus_path):
            problems.append("the certificate was issued over a different "
                            "corpus")
        if source_path:
            bound = cert.get("source")
            if not bound:
                problems.append("the certificate was issued without a "
                                "source model; re-certify with --source")
            elif bound["sha256"] != sha256_file(source_path):
                problems.append("the certificate was issued over a "
                                "different source model (SHA-256 "
                                "mismatch)")
        if cert["verdict"] != "granted":
            problems.append("the certificate is a refusal: " +
                            "; ".join(cert.get("reasons", [])))
        # A tolerance of zero (or NaN, or infinity) certifies nothing:
        # every site measures inside it or nothing does (review F41).
        # A JSON `true` is an int to Python (and 1.0 to every comparison
        # here), and the ceiling check skips booleans: it passed both and
        # certified at a tolerance of 1 (review 2026-11-25).
        for key, value in cert["tolerances"].items():
            if isinstance(value, bool) or not (
                    isinstance(value, (int, float)) and
                    math.isfinite(value) and value > 0.0):
                problems.append(f"tolerance {key} is not a positive "
                                f"finite number ({value!r})")
        # The site tolerance is the one every certificate enforces and
        # the one the packer reports; a document without it was attested
        # first and failed on the lookup after.
        if "site_rel" not in cert["tolerances"]:
            problems.append("the certificate states no site_rel tolerance")
        if cert["contract"]["family"] not in FAMILIES:
            problems.append(f"unknown contract family "
                            f"{cert['contract']['family']!r}")
        if cert["contract"].get("scope", CPU_SCOPE) != CPU_SCOPE:
            problems.append(f"unknown contract scope "
                            f"{cert['contract']['scope']!r} (absent: every "
                            f"backend; {CPU_SCOPE!r}: the CPU alone)")
        # F2 #206: a tolerance above its ceiling, or a free run below the
        # floor, is a refusal here — not a NOTE where the binary is built.
        problems.extend(strength_problems(cert))
        problems.extend(uncovered_sites(cert, plan_path))
        # The verdict is the evidence's, not the document's: a "granted"
        # over measurements that refuse, or over none, is not a grant.
        if cert["verdict"] == "granted":
            unsupported = refusal_reasons(cert)
            if unsupported:
                problems.append("the certificate says granted and its own "
                                "evidence does not: " +
                                "; ".join(unsupported))
    except (KeyError, TypeError, AttributeError) as e:
        # AttributeError: a section that is not the object it should be
        # (`"tolerances": []` has no .items()) is a malformed document, not
        # a traceback where the package is built.
        problems.append(f"malformed certificate ({e!r})")
    return problems


def tolerance_notes(cert):
    """Each certified tolerance looser than `certify`'s default for the
    certificate's contract family, as a sentence (empty: none is). Not a
    verification failure — up to its ceiling (TOLERANCE_CEILINGS, F2 #206)
    a tolerance is the issuer's to set — but one the packager repeats
    where the binary is built, so the choice is read there rather than
    discovered when a row is measured (F2 #130)."""
    notes = []
    if not isinstance(cert, dict):
        return notes
    tolerances = cert.get("tolerances")
    contract = cert.get("contract")
    family = contract.get("family") if isinstance(contract, dict) else None
    for key, default in FAMILY_DEFAULTS.get(family,
                                            FAMILY_DEFAULTS[FAMILY]).items():
        value = (tolerances or {}).get(key)
        if isinstance(value, (int, float)) and value > default:
            notes.append(f"{key} {value:.1e} is looser than the certify "
                         f"default {default:.1e}")
    return notes


def check_observed(cert, observed):
    """A real run's measured deviations (a frontier_exec.py diff report)
    against the certified tolerances. The report must be of this plan,
    must line up with its reference (no structural mismatch) and agree
    with it outside the certified sites, must have compared an output at
    every certified site and carry its relative error itself, and — when
    the certificate covers the relaxed GEMM site — must have measured the
    relaxed kernel: its C++ arm ran at least one relaxed GEMM on one and
    its reference arm ran exact (review F41, F42, F72). Which relaxed
    instructions a backend runs relaxed is the backend's: the flag is a
    permission, and a certified site it ran exact is a valid observation."""
    problems = []
    try:
        rtol = float(observed.get("rtol", 0.0))
        if not (math.isfinite(rtol) and rtol > 0.0):
            problems.append(f"the observed report's rtol is {rtol!r}: a "
                            "comparison at a non-positive tolerance measures "
                            "nothing")
        plan_sha, plan_hash = (observed.get("plan_sha256"),
                               observed.get("plan_hash"))
        if plan_sha is None and plan_hash is None:
            problems.append("the observed report does not name its plan (no "
                            "plan_sha256 / plan_hash): regenerate it with "
                            "the current frontier_exec.py diff")
        else:
            if plan_sha is not None and plan_sha != cert["plan"]["sha256"]:
                problems.append("the observed run was of a different plan "
                                "(SHA-256 mismatch)")
            if (plan_hash is not None and
                    plan_hash != cert["plan"]["plan_hash"]):
                problems.append("the observed run was of a different plan "
                                "(plan hash mismatch)")
        # A cpu-scoped certificate vouches for the CPU's relaxed kernels
        # only; a run of another backend's is not its evidence.
        if (cert["contract"].get("scope") == CPU_SCOPE
                and observed.get("cpp_backend") != CPU_SCOPE):
            problems.append(
                "the certificate covers the cpu backend only and the "
                f"observed run's C++ arm was {observed.get('cpp_backend')!r}"
                ": observe it with frontier_exec.py diff --cpp-backend cpu")
        # Review F42, both halves. The certified site is measured only when
        # the C++ arm ran its relaxed GEMMs on a relaxed kernel — the probe
        # counts them per instruction, and the exact kernels measure f32
        # round-off, vouching for nothing (a Metal backend keeps skinny
        # shapes exact by design, so one is enough, not all) — AND the
        # reference arm ran exact: --relaxed models the bf16 rounding on
        # the reference too, so the two would agree on the model, not on
        # the kernel.
        # Every flagged-contract certificate covers relaxed instructions; an
        # older P3-family one did when it named the relaxed GEMM site.
        if (cert["contract"].get("family") == FLAGGED_FAMILY
                or RELAXED_GEMM_SITE in cert["contract"]["sites"]):
            if observed.get("relaxed_modelled", False):
                problems.append("the observed run modelled the relaxed "
                                "rounding on the reference side (--relaxed): "
                                "a certificate is verified against the exact "
                                "reference")
            executed = observed.get("cpp_relaxed_executed")
            if executed is None:
                problems.append("the observed report does not say whether "
                                "the C++ backend ran the relaxed kernels (no "
                                "cpp_relaxed_executed): regenerate it with "
                                "the current frontier_exec.py diff")
            elif not int(executed) > 0:
                problems.append(
                    "the observed run executed its "
                    f"{observed.get('relaxed_instructions', '?')} relaxed "
                    "instruction(s) on the exact kernels (C++ backend "
                    f"{observed.get('cpp_backend', '?')}): it measures "
                    "nothing about the certified relaxed sites; run the "
                    "diff on a backend that carries the relaxed kernels "
                    "(--cpp-backend metal, or a SEEML_ACCELERATE build of "
                    "seeml-plan-probe)")
        # A certified site may sit past the diff tolerance by design (the
        # relaxed GEMMs: 2^-7 against the diff's 1e-5), so `agrees`, which
        # judges every site at that tolerance, is not the test here. The
        # structural mismatches are (an older report without the list is
        # held to `agrees`); the per-site loop below holds every
        # uncertified site to the diff tolerance.
        if "mismatches" in observed:
            mismatches = observed["mismatches"]
            if mismatches:
                problems.append("the observed run does not line up with its "
                                f"reference ({len(mismatches)} structural "
                                f"mismatch(es)); the first: {mismatches[0]}")
        elif not observed.get("agrees", False):
            failures = observed.get("failures", [])
            problems.append("the observed run disagrees with its reference "
                            f"({len(failures)} failure(s)); the first: "
                            f"{failures[0] if failures else 'none listed'}")
        limits = cert["tolerances"]
        certified = cert["contract"]["sites"]
        opcodes = observed.get("opcodes", {})
        # Every certified site, whether or not the report lists it: a site
        # the run compared nothing at is not inside its tolerance, it is
        # unmeasured.
        for name in sorted(certified):
            stat = opcodes.get(name)
            if stat is None or not int(stat.get("extents", 0)) > 0:
                problems.append(f"{name}: the observed run compared no "
                                "output at this certified site, so it "
                                "measures nothing about it")
                continue
            if "worst_rel" not in stat:
                problems.append(f"{name}: the observed report carries no "
                                "relative error (worst_rel); regenerate "
                                "it with the current frontier_exec.py")
                continue
            measured = float(stat["worst_rel"])
            limit = (limits.get("relaxed_gemm_rel", limits["site_rel"])
                     if name == RELAXED_GEMM_SITE else limits["site_rel"])
            if not measured <= limit:  # NaN fails
                problems.append(f"{name}: measured relative error "
                                f"{measured:.3e} exceeds the certified "
                                f"{limit:.1e}")
        for name, stat in sorted(opcodes.items()):
            if (name not in certified and
                    not float(stat.get("worst_ratio", "nan")) <= 1.0):
                problems.append(f"{name} is not a certified site and must "
                                "agree with the reference at the diff "
                                "tolerance")
    except (KeyError, TypeError, ValueError, AttributeError,
            OverflowError) as e:
        # OverflowError: a count that is infinite (`"extents": Infinity`,
        # which Python's reader accepts) has no integer value.
        problems.append(f"malformed observed report ({e!r})")
    return problems


def cmd_verify(args):
    try:
        with open(args.certificate) as f:
            cert = json.load(f)
    except (OSError, ValueError) as e:
        raise fx.PlanError(f"cannot read {args.certificate}: {e}")
    problems = check_certificate(cert, resolve_plan(args.plan), args.corpus,
                                 args.source)
    if not problems and args.observed:
        try:
            with open(args.observed) as f:
                problems = check_observed(cert, json.load(f))
        except (OSError, ValueError) as e:
            raise fx.PlanError(f"cannot read {args.observed}: {e}")
    for problem in problems:
        print(f"certify_numerics: NOT VERIFIED {problem}")
    if not problems:
        print(f"certify_numerics: verified — {cert['contract']['family']} "
              f"over {len(cert['contract']['sites'])} site opcode(s), site "
              f"tolerance {cert['tolerances']['site_rel']:.1e}"
              + ("; bound to the source model" if args.source else "")
              + ("; the observed run is inside the certified "
                 "tolerances" if args.observed else ""))
    return 3 if problems else 0


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("certify", help="measure a plan's reduction sites and a "
                       "free run, and grant or refuse its certificate")
    c.add_argument("target", help="a .seeu plan or an emitted package dir")
    c.add_argument("--corpus", required=True,
                   help="the corpus the measured run trains on")
    c.add_argument("--steps", type=int, default=20,
                   help="the free run's length: default 20, at least "
                        f"{MIN_EVIDENCE_STEPS}")
    c.add_argument("--lanes", type=int, default=8,
                   help="the lanes of the modelled relaxed summation")
    c.add_argument("--scope", choices=SCOPES, default="all",
                   help="the backends the certificate covers: all (the "
                        "relaxed GEMMs modelled as the Metal tensor-op "
                        "kernels compute them, bf16 inputs) or cpu (as "
                        "Accelerate's f32 SGEMM does, no input rounding; "
                        "the runner then runs the plan relaxed on the CPU "
                        "alone)")
    c.add_argument("--seed", type=int, default=0,
                   help="the run's record-order seed")
    c.add_argument("--val-fraction", type=float, default=None,
                   help="held out by position (default 0.1); refused for a "
                        "plan that compiled its split")
    # The tolerance defaults depend on the plan's contract family
    # (FAMILY_DEFAULTS), so they are resolved once the plan is read.
    c.add_argument("--max-site-error", type=float, default=None,
                   help="tolerance for each enforced reduction site: "
                        "default 1e-5, ceiling 1e-4")
    c.add_argument("--max-relaxed-gemm-error", type=float, default=None,
                   help="tolerance for the v18 relaxed GEMM site (bf16 "
                        "input rounding): default 2^-7, which is also its "
                        "ceiling")
    c.add_argument("--source", metavar="SMF", default=None,
                   help="the source model (v17 plans whose eval program "
                        "reads it)")
    c.add_argument("--max-loss-deviation", type=float, default=None,
                   help="tolerance for the free run's loss and validation "
                        "deviation: default 1e-3 for a plan with relaxed "
                        "instructions, 1e-4 for an exact one; ceiling 1e-2")
    c.add_argument("--out", default=None,
                   help="the certificate (default: numerics_certificate.json "
                        "beside the plan)")
    c.set_defaults(fn=cmd_certify)
    v = sub.add_parser("verify", help="hold a certificate to a plan, and a "
                       "run's measured deviations to its tolerances")
    v.add_argument("certificate")
    v.add_argument("--plan", required=True,
                   help="the plan (or package) the certificate must be for")
    v.add_argument("--corpus", default=None,
                   help="the corpus it must have been measured over")
    v.add_argument("--source", metavar="SMF", default=None,
                   help="the source model the certificate was issued "
                        "over (refused when it is another file)")
    v.add_argument("--observed", default=None,
                   help="a diff report whose measured deviations must lie "
                        "inside the certified tolerances")
    v.set_defaults(fn=cmd_verify)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "certify":
        if args.steps < MIN_EVIDENCE_STEPS:
            print("certify_numerics: ERROR --steps must be at least "
                  f"{MIN_EVIDENCE_STEPS} (got {args.steps}): one step is "
                  "not evidence — no update is consumed by a later step",
                  file=sys.stderr)
            return 2
        for name in ("max_site_error", "max_relaxed_gemm_error",
                     "max_loss_deviation"):
            value = getattr(args, name)
            if value is None:  # the contract family's default
                continue
            if not (math.isfinite(value) and value > 0.0):
                print(f"certify_numerics: ERROR --{name.replace('_', '-')} "
                      f"must be positive and finite (got {value!r}): a "
                      "tolerance of zero certifies nothing",
                      file=sys.stderr)
                return 2
    try:
        return args.fn(args)
    except fx.PlanError as e:
        print(f"certify_numerics: ERROR {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
