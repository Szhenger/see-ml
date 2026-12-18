#!/usr/bin/env python3
"""pack_update.py — the SeeML package assembler (Two-Plane Overhaul, P1).

Embeds a compiled update plan into an emitted package as an `.incbin`
assembly stub — `update_plan_embedded.S` — in place of the compiler's decimal
byte-array C++ translation unit, or — above the embed limit (#158) — leaves
the plan beside the binary for the generated driver to map at start-up; and
optionally drives the package's own `build.sh`.

    seeml-update-compile --source m.smf --out pkg/ ... --no-embed
    python3 tool/pack_update.py pkg/ --build

Why this exists: the decimal TU renders every plan byte as ~3.9 characters
of C++ that the host compiler must then parse at -O2 — 16.5 minutes and a
948 MB translation unit at 135M parameters. The stub below is a few hundred
bytes of assembly that tells the assembler to splice the `.seeu` file in
verbatim: the host compiler never parses weight bytes again, the plan lands
on disk exactly once, and embedding takes well under a second at any size.

Two package modes (#158). An embedded plan is the binary's size, and on
macOS arm64 that breaks near 1.8 GB: the default linker segfaults on a
1.85 GB plan, and a 2.72 GB image linked with -ld_classic runs past the
address where dyld maps the shared cache, so it cannot be loaded at all
(-image_base cannot help: arm64 executables are PIE). So by default a plan
of EMBED_LIMIT bytes or more is not embedded: no stub is written, build.sh
compiles a two-line TU with an empty plan, and the binary maps
`update_plan.seeu` beside itself (or `--plan FILE`) at start-up — the same
page-aligned, writable bytes the stub provides, validated in full (version
gate, seal, source-model hash). `--embed` / `--no-embed` force either mode.

The emitted package is unchanged in kind: still dependency-free C++ that
builds anywhere the generated build.sh already ran — the stub needs only
the preprocessor and assembler every GCC- or Clang-compatible driver
carries (`c++ -c update_plan_embedded.S`), on ELF, Mach-O and MinGW alike.
Python runs on the build host only; nothing here ships to the device.

Dependency tier 0: standard library only. Strict CLI, like every SeeML tool:
an unknown flag or an unusable value is exit 2, never a default.

Exit codes: 0 packaged (and, with --build, built); 1 packaging or build
failure; 2 bad arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seeml import formats  # noqa: E402

PLAN_FILE = "update_plan.seeu"
STUB_FILE = "update_plan_embedded.S"
DECIMAL_TU = "update_plan_embedded.cc"
BUILD_SCRIPT = "build.sh"
BINARY = "model_update"
# The numerics certificate tool/certify_numerics.py writes beside a plan
# (P3, #77). Optional — but one that is present must vouch for THIS plan.
CERTIFICATE_FILE = "numerics_certificate.json"
# Its attestation (F2 #206): the one line the package's build.sh — POSIX sh
# on the device, no JSON parser — checks before it compiles the plan's seal
# into the runner. This tool is the full check; a certificate that passes
# it here has its attestation (re)written, one that fails has it removed.
ATTESTATION_FILE = "numerics_certificate.attest"

# The four bytes every plan starts with ("SEEU" little-endian; kSeeuMagic in
# source/plan/schema.h). Checked only to refuse embedding a file that is not
# a plan at all — the runtime re-verifies the full seal at load. The value
# is the shared seam's (tool/seeml/formats.py, held to the header by abi.json).
PLAN_MAGIC = formats.SEEU_MAGIC.to_bytes(4, "little")

# Apple Silicon pages are 16 KiB; a plan aligned to that is the page-aligned
# blob zero-copy GPU residency (G1b-2) wants, and it costs at most one page
# of padding per package. Every 4 KiB host is aligned a fortiori.
DEFAULT_PAGE_ALIGN = 16384

# The three compile lines the compiler's build.sh template can carry for the
# plan TU (BuildScript in compiler/backend/packaging/native_emitter.cc;
# test/tool/pack_update_test.py asserts all three appear there verbatim). A
# script that lacks the stub line — one a pre-P1 compiler emitted, whose
# only line is the decimal one — gets that one line rewritten, so the packer
# upgrades any unmodified package ever emitted, not only fresh ones. The
# disk line (#158) is the else-branch's: a script without it (pre-#158) can
# build only an embedded plan, and the disk mode refuses it.
DECIMAL_COMPILE_LINE = (
    "$CXX $FLAGS -c update_plan_embedded.cc -o update_plan_embedded.o\n")
STUB_COMPILE_LINE = "$CXX -c update_plan_embedded.S -o update_plan_embedded.o\n"
DISK_COMPILE_LINE = "$CXX $FLAGS -c update_plan_none.cc -o update_plan_embedded.o\n"

# The define a relaxed plan's build.sh passes to the runner after its
# certificate gate (F2 #206; BuildScript in native_emitter.cc): the seal of
# the one relaxed plan the binary will load. A relaxed package whose script
# does not carry it predates the device-side gate — its vendored runtime
# runs any relaxed plan — and is not packed.
CERTIFIED_HASH_DEFINE = "-DSEEML_CERTIFIED_PLAN_HASH=0x${PLAN_SEAL}ull"
# ... and, for a certificate scoped to the CPU (certify --scope cpu), the
# scope beside it: the runner then runs the plan relaxed on the CPU alone.
CERTIFIED_SCOPE_DEFINE = "-DSEEML_CERTIFIED_SCOPE_CPU=1"

# The plan size from which the packer leaves the plan beside the binary
# instead of embedding it (#158). Measured on macOS arm64 (2026-09-28): a
# 1.15 GB embedded plan links and runs; 1.85 GB segfaults the default
# linker; 2.72 GB links with -ld_classic but dyld cannot load the image.
# 1 GiB keeps a margin under the first failure.
EMBED_LIMIT = 1 << 30

REPORT_SCHEMA = 2


class PackError(Exception):
    """A packaging failure: reported on stderr, exit 1."""


@dataclass
class Options:
    package_dir: str
    build: bool
    cxx: Optional[str]
    page_align: int
    report: Optional[str]
    # "auto" (embed below EMBED_LIMIT, disk from it), "embed" or "disk".
    mode: str = "auto"


def choose_mode(mode: str, plan_bytes: int) -> str:
    """The package mode for a plan of `plan_bytes`: the forced one, or by
    size — the embedded image breaks at the linker and the loader well
    before twice EMBED_LIMIT (#158)."""
    if mode != "auto":
        return mode
    return "disk" if plan_bytes >= EMBED_LIMIT else "embed"


def render_stub(page_align: int) -> str:
    """The .incbin translation unit.

    Preprocessed assembly (.S): the C preprocessor supplies the target's
    symbol prefix (`__USER_LABEL_PREFIX__` is `_` on Mach-O, empty on ELF),
    the width of size_t, and the section spellings (writable data on
    Apple, for the Metal backend's zero-copy plan wrap), so one stub assembles
    on every target the vendored runtime builds for. The size symbol is a
    label difference, never a literal, so re-running the compiler into the
    same directory can never leave a stale size beside fresh bytes.
    """
    plan_file = PLAN_FILE
    return f"""/* Generated by tool/pack_update.py: the compiled Update Plan, spliced
 * into the object file verbatim by the assembler. Defines the two symbols
 * the generated driver (update_main.cc) links against:
 *   const unsigned char kSeemlUpdatePlan[]   the plan bytes, {page_align}-byte
 *                                            (page) aligned
 *   const size_t kSeemlUpdatePlanSize        their count
 * The assembler resolves "{plan_file}" against its working directory, which
 * build.sh sets to the package directory. */
#define SEEML_CAT_(a, b) a##b
#define SEEML_CAT(a, b) SEEML_CAT_(a, b)
#define SEEML_SYM(name) SEEML_CAT(__USER_LABEL_PREFIX__, name)

#if defined(__APPLE__)
    /* __DATA,__data, not __TEXT,__const: the Metal backend (G1b-2) wraps
     * the plan's frozen weights as a zero-copy shared buffer, and Metal
     * leaves read-only pages unreadable from the CPU once wrapped — the
     * embedding gather then faults. What writable pages cost is the
     * page-fault fail-stop against a stray write after load; the runtime
     * re-seals the plan (re-hashes it) before merge and commit, so such a
     * write is still refused before it can ship, and no runtime path
     * writes through a rodata reference by construction (the validator
     * proves every write targets the arena). Other targets keep .rodata;
     * nothing wraps them. */
    .section __DATA,__data
#else
    .section .rodata
#endif

    .globl SEEML_SYM(kSeemlUpdatePlan)
    .balign {page_align}
SEEML_SYM(kSeemlUpdatePlan):
    .incbin "{plan_file}"
SEEML_SYM(kSeemlUpdatePlan_end):

    .globl SEEML_SYM(kSeemlUpdatePlanSize)
    .balign 8
SEEML_SYM(kSeemlUpdatePlanSize):
#if __SIZEOF_SIZE_T__ == 8
    .quad SEEML_SYM(kSeemlUpdatePlan_end) - SEEML_SYM(kSeemlUpdatePlan)
#else
    .long SEEML_SYM(kSeemlUpdatePlan_end) - SEEML_SYM(kSeemlUpdatePlan)
#endif

#if defined(__ELF__)
    .type SEEML_SYM(kSeemlUpdatePlan), %object
    .size SEEML_SYM(kSeemlUpdatePlan), SEEML_SYM(kSeemlUpdatePlan_end) - SEEML_SYM(kSeemlUpdatePlan)
    .type SEEML_SYM(kSeemlUpdatePlanSize), %object
    .size SEEML_SYM(kSeemlUpdatePlanSize), __SIZEOF_SIZE_T__
    /* Data only: tell the linker this object needs no executable stack. */
    .section .note.GNU-stack,"",%progbits
#endif
"""


def check_plan(path: str) -> int:
    """Refuse anything that is not a non-empty plan file; return its size."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(len(PLAN_MAGIC))
    except OSError as e:
        raise PackError(f"cannot read plan '{path}': {e.strerror}") from e
    if size == 0:
        raise PackError(f"plan '{path}' is empty")
    if head != PLAN_MAGIC:
        raise PackError(
            f"'{path}' does not start with the plan magic {PLAN_MAGIC!r}; "
            "is this the update_plan.seeu seeml-update-compile emitted?")
    return size


def write_atomic(path: str, data: bytes, executable: bool = False) -> None:
    """Temp file in the same directory, fsync, then rename over the target —
    a crash mid-write leaves the old file or none, never a torn one (the
    staging pattern the C++ custodian and seeml-bench already use).

    mkstemp creates the temp file 0600; the package is meant to be copied
    and built elsewhere, so the final file gets the ordinary create mode
    (0666, or 0777 for scripts) under the process umask instead."""
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".pack_update-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(), (0o777 if executable else 0o666) & ~_umask())
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _umask() -> int:
    """The process umask, which POSIX only exposes by setting it."""
    current = os.umask(0)
    os.umask(current)
    return current


def adapt_build_script(text: str) -> Optional[str]:
    """Return the script rewritten to assemble the stub, or None if it
    already carries the stub's compile line (post-P1 emitters branch on the
    stub's presence). Keyed on the compile line itself, not the file name:
    a script that merely mentions the stub in a comment still compiles the
    decimal TU and must be rewritten.

    Raises PackError when the script is not one seeml-update-compile
    emitted, or was edited since (the decimal line no longer matches):
    rewriting an unknown script would be a silent default."""
    if STUB_COMPILE_LINE in text:
        return None
    if text.count(DECIMAL_COMPILE_LINE) != 1:
        raise PackError(
            f"{BUILD_SCRIPT} is not an unmodified seeml-update-compile build "
            f"script (no line compiling {DECIMAL_TU}); refusing to rewrite "
            f"it — re-emit the package with --no-embed instead")
    return text.replace(DECIMAL_COMPILE_LINE, STUB_COMPILE_LINE)


def check_disk_capable(text: str) -> None:
    """The disk mode needs a build.sh whose else-branch compiles the empty
    plan TU (#158). A script without that line — from a compiler before
    the mode existed — would stop at "no embedded-plan TU here", so the
    packer refuses up front rather than build nothing."""
    if DISK_COMPILE_LINE not in text:
        raise PackError(
            f"{BUILD_SCRIPT} cannot build without an embedded plan (its "
            f"emitter predates the disk mode, #158); re-emit the package "
            f"with a current seeml-update-compile, or pass --embed")


def run_build(package_dir: str, cxx: Optional[str]) -> float:
    """Run the package's own build.sh from inside the package; return the
    wall seconds it took. Output streams through unchanged."""
    env = dict(os.environ)
    if cxx is not None:
        env["CXX"] = cxx
    started = time.monotonic()
    try:
        rc = subprocess.run(["sh", BUILD_SCRIPT], cwd=package_dir,
                            env=env).returncode
    except OSError as e:
        raise PackError(f"cannot run {BUILD_SCRIPT}: {e.strerror}") from e
    elapsed = time.monotonic() - started
    if rc != 0:
        raise PackError(f"{BUILD_SCRIPT} failed (exit {rc})")
    binary = os.path.join(package_dir, BINARY)
    if not os.access(binary, os.X_OK):
        raise PackError(f"{BUILD_SCRIPT} exited 0 but left no executable "
                        f"'{binary}'")
    return elapsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pack_update.py",
        allow_abbrev=False,
        description="Embed an emitted package's update plan as an .incbin "
                    "assembly stub (replacing the decimal C++ TU) — or, "
                    f"from {EMBED_LIMIT} bytes, leave it beside the binary "
                    "for the driver to map at start-up — and optionally "
                    "build the package.")
    parser.add_argument("package_dir",
                        help="directory seeml-update-compile emitted "
                             "(contains update_plan.seeu and build.sh)")
    parser.add_argument("--build", action="store_true",
                        help="run the package's build.sh after packaging")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--embed", dest="mode", action="store_const",
                      const="embed",
                      help="embed the plan (the .incbin stub) at any size; "
                           "above the limit the image may fail to link or "
                           "load on macOS arm64 (#158)")
    mode.add_argument("--no-embed", dest="mode", action="store_const",
                      const="disk",
                      help="leave the plan on disk at any size: no stub, "
                           "model_update maps update_plan.seeu beside "
                           "itself (or --plan FILE) at start-up")
    parser.set_defaults(mode="auto")
    parser.add_argument("--cxx", metavar="COMPILER", default=None,
                        help="C++ driver for build.sh (sets CXX; default: "
                             "the environment's CXX, else c++)")
    parser.add_argument("--page-align", metavar="BYTES", type=int,
                        default=DEFAULT_PAGE_ALIGN,
                        help=f"alignment of the embedded plan, a power of two "
                             f"in [64, 65536] (default {DEFAULT_PAGE_ALIGN})")
    parser.add_argument("--report", metavar="PATH", default=None,
                        help="write a machine-readable JSON summary")
    return parser


def parse_args(argv: Sequence[str]) -> Options:
    parser = build_parser()
    args = parser.parse_args(list(argv))

    align = args.page_align
    if align < 64 or align > 65536 or align & (align - 1):
        parser.error(f"--page-align must be a power of two in [64, 65536], "
                     f"got {align}")
    if args.cxx is not None and (args.cxx == "" or args.cxx.startswith("-")):
        parser.error(f"--cxx requires a compiler name, got '{args.cxx}'")
    if not os.path.isdir(args.package_dir):
        parser.error(f"package_dir '{args.package_dir}' is not a directory")
    return Options(package_dir=args.package_dir, build=args.build,
                   cxx=args.cxx, page_align=align, report=args.report,
                   mode=args.mode)


def check_certificate(package_dir: str, plan_path: str) -> Optional[dict]:
    """None when the package carries no numerics certificate (every exact
    package); else its summary for the report. A certificate that does not
    verify — issued for another plan, edited, a refusal, a "granted" its
    own recorded evidence does not support, or weaker than a
    certificate may be (a tolerance above its ceiling, a free run below the
    floor: F2 #206) — is a packaging error: recompiling a plan silently
    voids what was certified about it.

    This is the full check, so it also settles the attestation build.sh
    trusts in its place (F2 #206): written for a certificate that passes,
    removed for one that does not — a package never keeps an attestation
    this check would not have issued."""
    cert_path = os.path.join(package_dir, CERTIFICATE_FILE)
    if not os.path.exists(cert_path):
        return None
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import certify_numerics  # tier 0 at import; NumPy only to certify
    try:
        with open(cert_path, "r", encoding="utf-8") as f:
            cert = json.load(f)
    except (OSError, ValueError) as e:
        raise PackError(f"cannot read '{cert_path}': {e}") from e
    problems = certify_numerics.check_certificate(cert, plan_path)
    try:
        if problems:
            certify_numerics.remove_attestation(cert_path)
            raise PackError(
                f"'{cert_path}' does not vouch for this plan: "
                + "; ".join(problems)
                + " — re-run tool/certify_numerics.py or remove it")
        attestation = certify_numerics.write_attestation(cert_path, plan_path)
        seal = certify_numerics.plan_seal(plan_path)
    except certify_numerics.fx.PlanError as e:
        raise PackError(str(e)) from e
    # F2 (#130): a certificate granted under tolerances looser than the
    # certifier's defaults is legitimate up to their ceilings (above one it
    # was refused just now, F2 #206) — the contract is the issuer's — but
    # the package says so, in the report and on stderr, so the decision is
    # read where the binary is built rather than discovered when the row is
    # measured.
    notes = certify_numerics.tolerance_notes(cert)
    for note in notes:
        print(f"pack_update: NOTE numerics certificate: {note}",
              file=sys.stderr)
    return {"file": cert_path, "family": cert["contract"]["family"],
            # F2 #206: the attestation build.sh checks, and the seal it
            # compiles into the runner (-DSEEML_CERTIFIED_PLAN_HASH) — the
            # one relaxed plan the built binary will load.
            "attestation": attestation, "certified_plan_seal": seal,
            "sites": cert["contract"]["sites"],
            # Absent from the contract: every backend (2026-12-11).
            "scope": cert["contract"].get("scope", "all"),
            "site_rel_tolerance": cert["tolerances"]["site_rel"],
            "tolerances": dict(cert["tolerances"]),
            "evidence_steps": cert.get("evidence", {}).get("steps"),
            "looser_than_defaults": notes}


def pack(opts: Options) -> dict:
    """Choose the mode, embed (adapting build.sh if needed) or leave the
    plan on disk, drop whichever plan TUs the mode supersedes, maybe build.
    Returns the report dictionary."""
    pkg = opts.package_dir
    plan_path = os.path.join(pkg, PLAN_FILE)
    script_path = os.path.join(pkg, BUILD_SCRIPT)
    stub_path = os.path.join(pkg, STUB_FILE)
    decimal_path = os.path.join(pkg, DECIMAL_TU)

    plan_bytes = check_plan(plan_path)
    certificate = check_certificate(pkg, plan_path)
    # v18: relaxed GEMMs (--precision certified-bf16) ship only beside a
    # certificate. This is where "no certificate, no relaxed plan" is
    # checked in full; the package's build.sh then holds the attestation
    # written above and compiles the plan's seal into the runner, which
    # refuses every other relaxed plan at load (F2 #206) — so the rule no
    # longer ends where the binary is built.
    with open(plan_path, "rb") as f:
        relaxed = formats.relaxed_opcodes(f)
    relaxed_gemms = sum(1 for op in relaxed
                        if op in formats.RELAXED_GEMM_OPCODES)
    if relaxed and certificate is None:
        # No certificate, so no attestation either: one left from an
        # earlier pack of this directory attests a file that is gone.
        try:
            os.unlink(os.path.join(pkg, ATTESTATION_FILE))
        except FileNotFoundError:
            pass
        except OSError as e:
            raise PackError(f"cannot remove a stale {ATTESTATION_FILE}: "
                            f"{e.strerror}") from e
        raise PackError(
            f"'{plan_path}' carries {len(relaxed)} relaxed instruction(s) "
            "(GEMMs, tiled attention: --precision certified-bf16) and no "
            "numerics certificate: run "
            f"tool/certify_numerics.py certify {pkg} --corpus <corpus.sds> "
            "[--source <model.smf>] first, or recompile with --precision f32")

    try:
        with open(script_path, "r", encoding="utf-8") as f:
            script = f.read()
    except OSError as e:
        raise PackError(f"cannot read '{script_path}': {e.strerror}") from e

    if relaxed and CERTIFIED_HASH_DEFINE not in script:
        raise PackError(
            f"'{plan_path}' carries relaxed instructions and {BUILD_SCRIPT} "
            "does not build the device-side certificate gate (no "
            "SEEML_CERTIFIED_PLAN_HASH: its emitter predates F2 #206, or "
            "the script is an exact plan's): the binary it builds would "
            "either run any relaxed plan or refuse this one — re-emit the "
            "package with a current seeml-update-compile")
    if (relaxed and certificate and certificate.get("scope") == "cpu"
            and CERTIFIED_SCOPE_DEFINE not in script):
        raise PackError(
            f"the numerics certificate is scoped to the cpu and {BUILD_SCRIPT} "
            "does not compile a scope (no SEEML_CERTIFIED_SCOPE_CPU: its "
            "emitter predates 2026-12-11): the binary it builds would run "
            "the plan relaxed on every backend — re-emit the package with a "
            "current seeml-update-compile")

    mode = choose_mode(opts.mode, plan_bytes)
    adapted: Optional[str] = None
    if mode == "embed":
        adapted = adapt_build_script(script)
        stub = render_stub(opts.page_align)
        try:
            write_atomic(stub_path, stub.encode("utf-8"))
            if adapted is not None:
                write_atomic(script_path, adapted.encode("utf-8"),
                             executable=True)
        except OSError as e:
            raise PackError(f"cannot write into '{pkg}': {e.strerror}") from e
    else:
        check_disk_capable(script)

    # A package carries exactly one plan TU, so build.sh's choice is never
    # ambiguous: the stub supersedes the decimal TU, and the disk mode
    # ships neither (a stale stub from an earlier pack would embed the plan
    # the mode is meant to keep out of the binary).
    removed = []
    for stale in ([decimal_path] if mode == "embed"
                  else [stub_path, decimal_path]):
        if not os.path.exists(stale):
            continue
        try:
            os.unlink(stale)
        except OSError as e:
            raise PackError(f"cannot remove '{stale}': {e.strerror}") from e
        removed.append(os.path.basename(stale))

    if mode == "embed":
        print(f"pack_update: embedded {PLAN_FILE} ({plan_bytes} bytes) as "
              f"{STUB_FILE}, {opts.page_align}-byte aligned", file=sys.stderr)
        if opts.mode == "embed" and plan_bytes >= EMBED_LIMIT:
            print(f"pack_update: warning: --embed at {plan_bytes} bytes, at "
                  f"or above the {EMBED_LIMIT}-byte embed limit — the image "
                  f"may fail to link or load on macOS arm64 (#158)",
                  file=sys.stderr)
    else:
        why = ("--no-embed" if opts.mode == "disk"
               else f"{plan_bytes} bytes, at or above the {EMBED_LIMIT}-byte "
                    f"embed limit, #158")
        print(f"pack_update: {PLAN_FILE} stays on disk ({why}): no embedded "
              f"TU; model_update maps {PLAN_FILE} beside itself at start-up "
              f"— ship the two together", file=sys.stderr)
    if adapted is not None:
        print(f"pack_update: rewrote {BUILD_SCRIPT} (pre-P1 emitter) to "
              f"assemble the stub", file=sys.stderr)
    for name in removed:
        print(f"pack_update: removed {name} (superseded by "
              f"{'the stub' if mode == 'embed' else 'the disk mode'})",
              file=sys.stderr)

    build_seconds: Optional[float] = None
    if opts.build:
        build_seconds = run_build(pkg, opts.cxx)
        print(f"pack_update: built {os.path.join(pkg, BINARY)} in "
              f"{build_seconds:.1f} s", file=sys.stderr)

    return {
        "schema": REPORT_SCHEMA,
        "tool": "pack_update",
        "package_dir": pkg,
        "plan_file": plan_path,
        "plan_bytes": plan_bytes,
        # Schema 2 (#158): the mode, how it was chosen, and the limit; the
        # embedded TU is null in the disk mode.
        "mode": mode,
        "mode_forced": opts.mode != "auto",
        "embed_limit": EMBED_LIMIT,
        "embedded_tu": stub_path if mode == "embed" else None,
        "page_align": opts.page_align,
        "build_script_rewritten": adapted is not None,
        "decimal_tu_removed": DECIMAL_TU in removed,
        "stub_removed": STUB_FILE in removed,
        "built": opts.build,
        "build_seconds": (None if build_seconds is None
                          else round(build_seconds, 3)),
        "binary": os.path.join(pkg, BINARY) if opts.build else None,
        "numerics_certificate": certificate,
        # The frozen-weight GEMMs among them (v18), as the compile report
        # counts them, and every kFlagRelaxed instruction (v20: the tiled
        # attention ones too).
        "relaxed_gemms": relaxed_gemms,
        "relaxed_instructions": len(relaxed),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    opts = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        report = pack(opts)
        if opts.report is not None:
            # A diagnostic, not a package artifact: a plain write, like the
            # compiler's own --report.
            try:
                with open(opts.report, "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=2)
                    f.write("\n")
            except OSError as e:
                raise PackError(
                    f"cannot write report '{opts.report}': {e.strerror}"
                ) from e
    except PackError as e:
        print(f"pack_update: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
