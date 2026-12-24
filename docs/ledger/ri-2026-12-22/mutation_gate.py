#!/usr/bin/env python3
"""RI Stage B gate: single-rule mutants of the validator's aliasing proof and of three load rules,
each relinked into the suite that holds its rule's guard tests. A mutant that survives that suite is
a rule that suite cannot fail on (each mutant runs against that one suite, not all 34). Derived from
the 2026-12-21 review's sweep (S07); reads the tree and build/ only, writes into this directory.

    python3 mutation_gate.py            (from anywhere; prints one line per mutant)

Each suite is first linked and run the way the mutants are, with no object replaced, and must pass:
a suite that fails for another reason would otherwise count as killing every mutant. A suite run
that outlives SUITE_TIMEOUT_S is stopped and counted as a kill, marked "(timeout)".

The tree this folder sits in decides what is measured. At 46fd26c, without PR #286's tests, it is the
BEFORE of items B1/B2 (b-mutation-gate-before-46fd26c.log: 28 survivors). In a tree with #286's tests
built it is the AFTER (b-mutation-gate.log: 4 survivors, the one-operand opcodes). It leaves mutant.cc,
mutant.o and the linked suites beside itself; they are scratch.
"""
import os
import re
import subprocess
import sys
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(os.path.join(here, "../../.."))  # from out/review-2026-12-21/ri-2026-12-22
# Explicit checks, not asserts: under python -O an assert vanishes, and a replace_once whose text is
# not there would hand back the unmodified source as a "mutant" that then SURVIVES.
if not os.path.isfile(os.path.join(root, "build/build.sh")):
    sys.exit(root + " is not the tree's root")
flags = ["-std=c++23", "-O1", "-pthread", "-I.", '-DSEEML_SOURCE_DIR="%s"' % root]
SUITE_TIMEOUT_S = 600
survivors = []

def run_suite(binary):
    """The suite's exit status, run as every verdict here runs it; "timeout" when it was stopped."""
    try:
        return subprocess.run([binary], cwd=here, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=SUITE_TIMEOUT_S).returncode
    except subprocess.TimeoutExpired:
        return "timeout"

def control(suites):
    for s in suites:
        out = os.path.join(here, "control_" + s)
        # link.sh replaces one object; replacing an object by itself gives build.sh's own link line.
        subprocess.run(["sh", os.path.join(here, "link.sh"), s, "plan_validator.o",
                        os.path.join(root, "build", "plan_validator.o"), out], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        status = run_suite(out)
        if status != 0:
            sys.exit("control: %s fails with no mutant linked (%s); a kill would mean nothing" % (s, status))

def run(name, path, obj_name, mutated_source, suites):
    cc = os.path.join(here, "mutant.cc")
    obj = os.path.join(here, "mutant.o")
    open(cc, "w").write(mutated_source)
    subprocess.run(["c++"] + flags + ["-c", cc, "-o", obj], cwd=root, check=True)
    killed = []
    for s in suites:
        out = os.path.join(here, "mutant_" + s)
        subprocess.run(["sh", os.path.join(here, "link.sh"), s, obj_name, obj, out], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        status = run_suite(out)
        if status == "timeout":
            killed.append(s + " (timeout)")
        elif status < 0:  # a crash is a kill, but not a failed test: say which
            killed.append("%s (signal %d)" % (s, -status))
        elif status:
            killed.append(s)
    print("%-66s %s" % (name, "KILLED by " + ",".join(killed) if killed else "SURVIVES"), flush=True)
    if not killed:
        survivors.append(name)

def replace_once(path, old, new):
    src = open(os.path.join(root, path)).read()
    if src.count(old) != 1:
        sys.exit("%s: the mutated text occurs %d times, not once: %r" % (path, src.count(old), old[:50]))
    return src.replace(old, new)

control(["seeml_verifier_test", "seeml_engine_test"])

# --- the validator's aliasing proof, one site at a time -----------------------------------------
V = "runtime/verifier/plan_validator.cc"
src = open(os.path.join(root, V)).read()
def case_of(pos):
    head = src[:pos]
    idx = list(re.finditer(r"case up::OpCode::(k\w+)[^\n]*\n", head))
    group, end = [], None
    for m in reversed(idx):
        if end is None or head[m.end():end].strip() == "":
            group.append(m.group(1))
            end = m.start()
        else:
            break
    return "/".join(reversed(group)) or "?"
sites = list(re.finditer(r"return Disjoint\(\);", src))
if not sites:  # a moved or renamed proof would otherwise print no site mutant and no complaint
    sys.exit(V + ": no 'return Disjoint();' site to mutate")
print("%d Disjoint() sites (39 at 46fd26c)" % len(sites), flush=True)
for m in sites:
    pos = m.start()
    mutated = src[:pos] + "return {};  // MUTANT" + src[m.end():]
    run("disjoint  line %4d  %s" % (src.count("\n", 0, pos) + 1, case_of(pos)), V,
        "plan_validator.o", mutated, ["seeml_verifier_test"])

# --- three load rules ---------------------------------------------------------------------------
L = "runtime/loader/plan_loader.cc"
C = "runtime/loader/contract.cc"
E = ["seeml_engine_test"]
run("label bound ignores the backward softmax widths (M4)", L, "plan_loader.o", replace_once(L,
    """      if (op != up::OpCode::kSoftmaxXEntFwd &&
          op != up::OpCode::kSoftmaxXEntBwd &&
          op != up::OpCode::kSoftmaxXEntMaskedFwd &&
          op != up::OpCode::kSoftmaxXEntMaskedBwd)
        continue;""",
    """      if (op != up::OpCode::kSoftmaxXEntFwd &&
          op != up::OpCode::kSoftmaxXEntMaskedFwd)
        continue;"""), E)
run("label bound scans the train and eval programs only (M5)", L, "plan_loader.o", replace_once(L,
    "  for (const auto* program : {&train, &merge, &eval, &step})\n    for (const up::UpdateInstruction& ins : *program) {\n      const auto op",
    "  for (const auto* program : {&train, &eval})\n    for (const up::UpdateInstruction& ins : *program) {\n      const auto op"), E)
run("emit entries are not held inside the arena (m2)", C, "engine_contract.o", replace_once(C,
    """    if (!RangeOk(e.arena_offset, e.byte_size, header.arena_size))
      return diag::executing::Error("emit entry outside the arena");""", ""), E)
run("emit entries are not held to float alignment", C, "engine_contract.o", replace_once(C,
    """    if (e.arena_offset % sizeof(float) != 0 || e.byte_size % sizeof(float) != 0)
      return diag::executing::Error("emit entry misaligned");""", ""), E)
print("\n%d mutant(s) survive: %s" % (len(survivors), "; ".join(survivors) or "none"))
