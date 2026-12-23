#!/usr/bin/env python3
"""plan_cost.py — the cost of compiled plans, without a clock.

    plan_cost.py show PLAN.seeu [--probe PATH] [--relaxed]
    plan_cost.py compare A.seeu B.seeu [--probe PATH] [--relaxed]
    plan_cost.py ledger [--check | --update] [--ledger PATH]
                        [--compiler PATH] [--probe PATH]

`show` prints a plan's cost, program by program: the instruction count, the
GEMM and attention FLOPs and the bytes its operands read and write
(`seeml-plan-probe --cost`; tool/seeml/plan_cost.py says what the numbers
bound). `compare` prints the totals and the per-opcode rows on which two
plans differ, and exits 1 when they do: run it before timing one plan
against another — a ratio between two plans means what their cost
difference says it means, and nothing narrower.

`ledger` is the compiler's performance held as a test. It compiles a fixed
set of fixture plans (FIXTURES: one model, the compile paths that change
what a step costs) and compares each plan's cost with the committed ledger
(test/tool/plan_cost_ledger.json; test/tool/plan_cost_test.py runs the
check). A compiler change that adds an instruction, a FLOP or a byte of
traffic to a fixture fails the check with the rows that moved; a change
that is meant to move them re-runs `ledger --update` and commits the diff,
so every change to what the compiler emits is reviewed as a number. The
ledger is not a time and promises none: it is the part of performance that
is the compiler's alone.

Exit codes: 0 (nothing differs), 1 (a difference, or a refused input),
2 (a bad command line). `show` and `compare` need only the standard
library; `ledger` builds its fixtures with NumPy.
"""
import argparse
import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from seeml import formats, plan_cost  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
LEDGER = os.path.join(REPO, "test", "tool", "plan_cost_ledger.json")

# The fixtures' geometry: the token decoder of export_model's NumPy demo at
# these dimensions, and a soft-teacher corpus over the same records.
DECODER = dict(vocab=40, dim=24, heads=4, seq=6, blocks_n=2, samples=48, seed=1)
SOFT_K = 4
BATCH = 12  # --data-batch: two records of six positions

# Every flag with a value that decides the instruction stream, at the value a
# plain f32 AdamW step has. A fixture spells all of them out, with its own in
# their place, so its cost moves when the compiler's output for those flags
# moves and not because a default did. (The --no-fuse-* switches have no
# spelling for "on"; they stay at their default, which is what ships.)
PLAIN = {"--attention": "cached", "--segment-mask": "off",
         "--optimizer": "adamw", "--clip-norm": "0", "--moments": "f32",
         "--remat": "off"}


def spelled(*switches, **values):
    """A fixture's flags: PLAIN with `values` in place, then `switches`."""
    flags = dict(PLAIN, **{"--" + name.replace("_", "-"): str(value)
                           for name, value in values.items()})
    return [word for pair in flags.items() for word in pair] + list(switches)


# name -> (corpus the plan is compiled against or None, compiler flags).
# "defaults" is the one fixture that follows the compiler's defaults, and
# says so. No fixture's cost depends on the build host: a decision that
# changes a plan's bytes may not consult the host (the compiler's own rule —
# DecideAttention weighs a configured memory budget, never the host's
# memory — and the kernel policy is header words, not instructions), so the
# ledger written on one machine holds on another.
FIXTURES = {
    "defaults": (None, []),
    "xent": ("decoder_corpus.sds", spelled()),
    "xent_tiled": ("decoder_corpus.sds", spelled(attention="tiled")),
    "xent_accum2": ("decoder_corpus.sds", spelled(grad_accum=2)),
    "xent_q8": ("decoder_corpus.sds", spelled("--quantize-base")),
    "xent_bf16": ("decoder_corpus.sds", spelled("--bf16-base")),
    "xent_adapter_only": ("decoder_corpus.sds", spelled("--adapter-only")),
    "xent_sgd": ("decoder_corpus.sds", spelled(optimizer="sgd")),
    "xent_global_clip": ("decoder_corpus.sds",
                         spelled(clip_norm=1, clip_mode="global")),
    "xent_int8_moments": ("decoder_corpus.sds", spelled(moments="int8")),
    "xent_remat": ("decoder_corpus.sds", spelled(remat="on")),
    # The segment mask, on both attention families: the decoder whose
    # tokenizer names an EOS, over records that hold one mid-window.
    "xent_segment": ("decoder_eos.sds", spelled(segment_mask="on")),
    "xent_tiled_segment": ("decoder_eos.sds",
                           spelled(segment_mask="on", attention="tiled")),
    "ctx_kl": ("decoder_soft.sds", spelled(loss="ctx-kl")),
    "xent_ctx_kl": ("decoder_soft.sds",
                    spelled(loss="xent+ctx-kl", distill_weight=0.5)),
    # The dense KL against a teacher that runs IN the plan (the decoder as
    # its own teacher): what a step pays for a teacher forward, beside the
    # ctx-kl fixtures, whose teacher ran before the compile and costs none.
    "kl_in_plan": ("decoder_corpus.sds",
                   spelled(loss="kl", teacher="@decoder.smf")),
}
EOS = 7  # decoder_eos.smf's


def model_of(corpus):
    """The fixture model a corpus is for: the decoder, or, for the records
    that hold an EOS, the one whose tokenizer names it."""
    return "decoder_eos.smf" if corpus == "decoder_eos.sds" else "decoder.smf"


def write_fixtures(out_dir):
    """The fixture models and their corpora: export_model's demo decoder
    (NumPy only, the same bytes on every host), a soft-teacher corpus over
    the same records — k ids per position, a uniform distribution over them
    and the rest bucket — and, for the segment mask, the same geometry with
    a tokenizer that names an EOS and records that hold it. A plan's cost
    does not depend on the values a corpus stages, only on its geometry, so
    the simplest valid block does."""
    import numpy as np

    import export_model as em
    with contextlib.redirect_stdout(io.StringIO()):
        em._demo_decoder(out_dir, **DECODER)
    seq, samples = DECODER["seq"], DECODER["samples"]
    # The demo's corpus is a plain token corpus (SDS v2): the header, then
    # `samples` records of seq + 1 ids.
    records = np.fromfile(os.path.join(out_dir, "decoder_corpus.sds"), "<i4",
                          samples * (seq + 1),
                          offset=formats.SDS_HEADER_BYTES).reshape(samples, seq + 1)
    ids = np.broadcast_to(np.arange(SOFT_K, dtype="<i4"),
                          (samples, seq, SOFT_K))
    share = 1.0 / (SOFT_K + 1)
    with contextlib.redirect_stdout(io.StringIO()):
        em.export_token_sds(
            records, os.path.join(out_dir, "decoder_soft.sds"),
            soft=(ids, np.full((samples, seq, SOFT_K), share),
                  np.full((samples, seq), share), 1.0))
        _write_eos_decoder(np, em, out_dir)


def _write_eos_decoder(np, em, out_dir):
    """decoder_eos.smf and decoder_eos.sds: DECODER's geometry, a tokenizer
    section of a header alone that names EOS, and the same number of
    records, every one with an EOS before its last input position."""
    vocab, dim, heads, seq = (DECODER[k] for k in ("vocab", "dim", "heads",
                                                   "seq"))
    ffn = 2 * dim  # _demo_decoder's

    def ones(*shape):
        return np.ones(shape, "<f4")
    blocks = [{"ln1_g": ones(dim), "ln2_g": ones(dim),
               "w_gate": ones(dim, ffn), "w_up": ones(dim, ffn),
               "w_down": ones(ffn, dim),
               **{w: ones(dim, dim) for w in ("wq", "wk", "wv", "wo")}}
              for _ in range(DECODER["blocks_n"])]
    none = 0xFFFFFFFF
    section = struct.pack("<13I", formats.SMTK_MAGIC, formats.SMTK_VERSION,
                          1, 1, 0, vocab, 0, 0, EOS, none, none, none, 0)
    path = os.path.join(out_dir, "decoder_eos.smf")
    em.export_token_decoder_smf(
        ones(vocab, dim), blocks,
        {"lnf_g": ones(dim), "w_head": ones(dim, vocab)}, path, seq_len=seq,
        num_heads=heads, tokenizer_section=section)
    em.write_export_report(path, section)
    records = np.full((DECODER["samples"], seq + 1), EOS + 1, "<i4")
    records[:, seq // 2] = EOS
    em.export_token_sds(records, os.path.join(out_dir, "decoder_eos.sds"))


def compile_fixture(compiler, out_dir, name):
    """Compiles FIXTURES[name] under `out_dir`; returns the plan's path."""
    corpus, flags = FIXTURES[name]
    out = os.path.join(out_dir, name)
    # "@name" among the flags is a file of the fixture directory.
    flags = [os.path.join(out_dir, f[1:]) if f.startswith("@") else f
             for f in flags]
    cmd = [compiler, "--source", os.path.join(out_dir, model_of(corpus)),
           "--out", out, "--data-batch", str(BATCH), "--lora-rank", "4",
           "--no-embed"] + flags
    if corpus:
        cmd += ["--data", os.path.join(out_dir, corpus)]
    done = subprocess.run(cmd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)
    if done.returncode != 0:
        raise plan_cost.CostError("%s: compile failed\n%s" % (name, done.stdout))
    return os.path.join(out, "update_plan.seeu")


def fixture_entry(probe, plan):
    """A fixture's ledger entry: the arena it needs and each program's
    totals. (The per-opcode rows stay out: the totals say that a cost
    moved; `compare` on the two plans says where.)"""
    cost = plan_cost.plan_cost(probe, plan)
    return {"arena_bytes": arena_bytes(plan),
            "sections": {s: plan_cost.totals(cost[s])
                         for s in plan_cost.SECTIONS}}


def arena_bytes(plan):
    """PlanHeader.arena_size: the working memory the plan asks a device for."""
    with open(plan, "rb") as f:
        head = f.read(formats.PLAN_HEADER.size)
    if len(head) < formats.PLAN_HEADER.size:
        raise plan_cost.CostError("%s: truncated (no plan header)" % plan)
    header = dict(zip(formats.PLAN_HEADER.names,
                      formats.PLAN_HEADER.unpack_from(head, 0)))
    return int(header["arena_size"])


def measure(compiler, probe):
    """Compiles every fixture into a scratch directory and returns the
    ledger's "fixtures" object."""
    with tempfile.TemporaryDirectory(prefix="seeml-plan-cost-") as tmp:
        write_fixtures(tmp)
        return {name: fixture_entry(probe, compile_fixture(compiler, tmp, name))
                for name in FIXTURES}


def ledger_diff(committed, measured):
    """Lines naming every number on which the ledger and a fresh
    measurement disagree; empty when they agree."""
    lines = []
    for name in sorted(set(committed) | set(measured)):
        was, now = committed.get(name), measured.get(name)
        if was is None or now is None:
            lines.append("%s: %s" % (name, "not in the ledger" if was is None
                                     else "no longer a fixture"))
            continue
        if was["arena_bytes"] != now["arena_bytes"]:
            lines.append("%s: arena_bytes %d -> %d (%+d)" % (
                name, was["arena_bytes"], now["arena_bytes"],
                now["arena_bytes"] - was["arena_bytes"]))
        for section in plan_cost.SECTIONS:
            a, b = was["sections"][section], now["sections"][section]
            for key in plan_cost.TOTALS:
                if a[key] != b[key]:
                    lines.append("%s: %s %s %d -> %d (%+d)" % (
                        name, section, key, a[key], b[key], b[key] - a[key]))
    return lines


def cmd_show(args):
    cost = plan_cost.plan_cost(args.probe, args.plan, args.relaxed)
    for section in plan_cost.SECTIONS:
        one = cost[section]
        print("%s: %d instruction(s), %d GEMM FLOPs, %d attention FLOPs, "
              "%d B read (%d rodata, %d source), %d B written" % (
                  section, one["instructions"], one["gemm_flops"],
                  one["attention_flops"], one["bytes_read"],
                  one["rodata_bytes_read"], one["source_bytes_read"],
                  one["bytes_written"]))
        for name, (count, read, written) in plan_cost.rows(one).items():
            print("  %-22s %6d x %14d B read %14d B written" % (
                name, count, read, written))
    return 0


def cmd_compare(args):
    lines = plan_cost.compare(
        plan_cost.plan_cost(args.probe, args.a, args.relaxed),
        plan_cost.plan_cost(args.probe, args.b, args.relaxed))
    print("\n".join(lines) if lines else "the two plans cost the same")
    return 1 if lines else 0


def cmd_ledger(args):
    measured = measure(args.compiler, args.probe)
    if args.update:
        with open(args.ledger, "w") as f:
            json.dump({"_comment": LEDGER_COMMENT, "fixtures": measured}, f,
                      indent=2, sort_keys=True)
            f.write("\n")
        print("wrote %s (%d fixture(s))" % (args.ledger, len(measured)))
        return 0
    with open(args.ledger) as f:
        committed = json.load(f)["fixtures"]
    lines = ledger_diff(committed, measured)
    for line in lines:
        print(line)
    if lines:
        print("the fixture plans' cost moved: if the change is meant, run "
              "`python3 tool/plan_cost.py ledger --update` and commit the diff")
        return 1
    print("the ledger holds (%d fixture(s))" % len(measured))
    return 0


LEDGER_COMMENT = (
    "The cost of the fixture plans (tool/plan_cost.py FIXTURES), from "
    "seeml-plan-probe --cost: a function of the plan alone, the same on "
    "every host. test/tool/plan_cost_test.py holds the compiler to it; "
    "`python3 tool/plan_cost.py ledger --update` rewrites it when a change "
    "is meant to move a number.")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True
    show = sub.add_parser("show", help="a plan's cost, program by program")
    show.add_argument("plan")
    show.set_defaults(fn=cmd_show)
    compare = sub.add_parser("compare", help="where two plans' costs differ")
    compare.add_argument("a")
    compare.add_argument("b")
    compare.set_defaults(fn=cmd_compare)
    for parser in (show, compare):
        parser.add_argument("--relaxed", action="store_true",
                            help="the plans are uncertified relaxed plans")
    ledger = sub.add_parser("ledger", help="the fixture plans' cost, checked "
                            "against the committed ledger")
    mode = ledger.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="compare the fixtures' cost with the ledger, "
                      "exit 1 on a difference (the default)")
    mode.add_argument("--update", action="store_true",
                      help="rewrite the ledger with the fixtures' cost")
    ledger.add_argument("--ledger", default=LEDGER,
                        help="the ledger file (default: "
                        "test/tool/plan_cost_ledger.json)")
    ledger.add_argument("--compiler",
                        default=os.path.join(BUILD, "seeml-update-compile"),
                        help="the compiler that builds the fixtures (default: "
                        "build/seeml-update-compile)")
    ledger.set_defaults(fn=cmd_ledger)
    for parser in (show, compare, ledger):
        parser.add_argument("--probe",
                            default=os.path.join(BUILD, "seeml-plan-probe"),
                            help="the probe that prices a plan (default: "
                            "build/seeml-plan-probe)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (plan_cost.CostError, OSError) as err:
        print("plan_cost: %s" % err, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
