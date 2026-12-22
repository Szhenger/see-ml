#!/usr/bin/env python3
"""RI Stage B gate: single-rule mutants of the validator's aliasing proof and of three load rules,
each relinked into the suites that hold their guard tests. A mutant that no suite kills is a rule
no test can fail on. Derived from the 2026-12-21 review's sweep (S07); reads the tree and build/
only, writes into this directory.

    python3 mutation_gate.py            (from anywhere; prints one line per mutant)

The tree this folder sits in decides what is measured. At 46fd26c, without PR #286's tests, it is the
BEFORE of items B1/B2 (b-mutation-gate-before-46fd26c.log: 28 survivors). In a tree with #286's tests
built it is the AFTER (b-mutation-gate.log: 4 survivors, the one-operand opcodes). It leaves mutant.cc,
mutant.o and two linked suites beside itself; they are scratch.
"""
import os, re, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(os.path.join(here, "../../.."))  # from out/review-2026-12-21/ri-2026-12-22
assert os.path.isfile(os.path.join(root, "build/build.sh")), root + " is not the tree's root"
flags = ["-std=c++23", "-O1", "-pthread", "-I.", '-DSEEML_SOURCE_DIR="%s"' % root]
survivors = []

def run(name, path, obj_name, mutated_source, suites):
    cc = os.path.join(here, "mutant.cc"); obj = os.path.join(here, "mutant.o")
    open(cc, "w").write(mutated_source)
    subprocess.run(["c++"] + flags + ["-c", cc, "-o", obj], cwd=root, check=True)
    killed = []
    for s in suites:
        out = os.path.join(here, "mutant_" + s)
        subprocess.run(["sh", os.path.join(here, "link.sh"), s, obj_name, obj, out], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if subprocess.run([out], cwd=here, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode:
            killed.append(s)
    print("%-66s %s" % (name, "KILLED by " + ",".join(killed) if killed else "SURVIVES"), flush=True)
    if not killed: survivors.append(name)

def replace_once(path, old, new):
    src = open(os.path.join(root, path)).read()
    assert src.count(old) == 1, (path, old[:50], src.count(old))
    return src.replace(old, new)

# --- the validator's aliasing proof, one site at a time -----------------------------------------
V = "runtime/verifier/plan_validator.cc"
src = open(os.path.join(root, V)).read()
def case_of(pos):
    head = src[:pos]
    idx = list(re.finditer(r"case up::OpCode::(k\w+)[^\n]*\n", head))
    group, end = [], None
    for m in reversed(idx):
        if end is None or head[m.end():end].strip() == "":
            group.append(m.group(1)); end = m.start()
        else:
            break
    return "/".join(reversed(group)) or "?"
for m in re.finditer(r"return Disjoint\(\);", src):
    pos = m.start()
    mutated = src[:pos] + "return {};  // MUTANT" + src[m.end():]
    run("disjoint  line %4d  %s" % (src.count("\n", 0, pos) + 1, case_of(pos)), V,
        "plan_validator.o", mutated, ["seeml_verifier_test"])

# --- three load rules ---------------------------------------------------------------------------
L = "runtime/loader/plan_loader.cc"; C = "runtime/loader/contract.cc"; E = ["seeml_engine_test"]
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
