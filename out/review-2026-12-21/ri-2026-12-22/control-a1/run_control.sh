#!/bin/sh
# The A1 control, as PROTOCOL.md states it: R (reproduction), S (sweep), D (determinism), B (one state
# per row), A (analysis).
set -u
cd /Users/szhenger/SeeAI/see-ai/.claude/worktrees/ri-control || { echo "the ri-control worktree is missing" >&2; exit 1; }
# The control's tree (PROTOCOL.md): PR #282 + PR #287 + the local lora_dynamics fix, bdd1840. The run of
# 2026-12-22 (13:04-13:43) was on it; at 13:45:35 local/ri-control moved to 77cfb56 (A3 merged), whose
# last kept checkpoint differs from the recorded arm's, so R would stop there. Any other tree is refused.
TREE=bdd1840fd8c95335fa0620368642f4090e10f608
[ "$(git rev-parse HEAD)" = "$TREE" ] || { echo "HEAD is not the control's tree $TREE: check it out first" >&2; exit 1; }
git diff --quiet HEAD || { echo "the tree has uncommitted changes: the control runs on $TREE as committed" >&2; exit 1; }
C=out/control; B=$(pwd)/build
MAT=/Users/szhenger/SeeAI/see-ai/.claude/worktrees/bench-2026-12-10/out/bench-2026-12-10/materials
TEA=/Users/szhenger/SeeAI/see-ai/.claude/worktrees/ctx-func/out/data
OLD=/Users/szhenger/SeeAI/see-ai/.claude/worktrees/lora-dyn/out/arms
PY=/Users/szhenger/SeeAI/see-ai/.venv/bin/python
# The sweep skips an arm whose report exists (sweep_independent.sh), so arms left by an earlier attempt
# would be counted as this run's. PROTOCOL.md wants a fresh directory; anything else is refused here,
# before RESULT.txt is overwritten. (The run of 2026-12-22 made all 18: sweep.log has 18 "done" lines.)
[ -e "$C/arms" ] && { echo "$C/arms exists: move it away first, the sweep must start in a fresh directory" >&2; exit 1; }
# The same holds for R's and D's folders: the runner refuses a fresh run where an earlier run's kept
# checkpoints stand (PR #282's HoldKeptToRun), so a stale repro/ fails R, and D, which reads back
# whatever kept files are there, would compare an earlier attempt's files with this run's arms.
for d in "$C/repro" "$C/again"; do
  [ -e "$d" ] && { echo "$d exists: move it away first, steps R and D must start in fresh directories" >&2; exit 1; }
done
# The build, here and into a fresh log. The run of 2026-12-22 waited on a log another command wrote;
# that log still ends "exit=0" while build/ now holds a later tree's binaries, and a missing log made
# the wait endless.
rm -f $C/build.log
(SEEML_BENCH=1 SEEML_ACCELERATE=1 sh build/build.sh > $C/build.log 2>&1; echo "exit=$?" >> $C/build.log)
grep -q '^exit=0' $C/build.log || { echo "BUILD FAILED" > $C/RESULT.txt; exit 1; }
date "+started %H:%M:%S" > $C/RESULT.txt
run() {  # plan model-data out-prefix order
  "$B/seeml-model-update" --plan "$1/update_plan.seeu" --model "$MAT/smollm.smf" --data "$2" --out "$3.smf" \
    --val-frac 0.1 --seed "$4" --steps 120 --eval-every 30 --backend metal --loss-log "$3.csv" --report "$3.json" \
    --force --checkpoint "$3" --checkpoint-every 10 --keep-checkpoints > "$3.log" 2>&1
  rc=$?; rm -f "$3.smf" "$3.smf.lock" "$3.smf.export.json"; return $rc
}
same_as() {  # prefix-of-new-kept-files  directory-of-reference
  same=0; diff=0
  for f in "$1".step-*; do if cmp -s "$f" "$2/$(basename "$f")"; then same=$((same+1)); else diff=$((diff+1)); fi; done
  echo "kept files equal $same, different $diff"
  [ "$diff" -eq 0 ] && [ "$same" -ge 12 ]
}
# R: the recorded arm t1 again, default (sum) rule.
R=$C/repro; mkdir -p $R
"$B/seeml-update-compile" --source "$MAT/smollm.smf" --data-batch 512 --lora-rank 8 --lora-alpha 16 --optimizer adamw \
  --lr 1e-4 --lr-schedule const --steps 300 --no-embed --lora-seed 42 --loss ctx-kl --data "$TEA/smollm_t1.sds" \
  --out "$R/p_t1" --report "$R/p_t1/report.json" > "$R/p_t1.log" 2>&1 || { echo "R: compile failed" >> $C/RESULT.txt; exit 1; }
if cmp -s "$R/p_t1/update_plan.seeu" "$OLD/p_t1/update_plan.seeu"; then echo "R: the plan is the recorded plan, byte for byte" >> $C/RESULT.txt; else echo "R: the plan differs from the recorded plan" >> $C/RESULT.txt; fi
run "$R/p_t1" "$TEA/smollm_t1.sds" "$R/t1" 7 || { echo "R: run failed" >> $C/RESULT.txt; exit 1; }
if out=$(same_as "$R/t1" "$OLD"); then echo "R: reproduction holds: $out" >> $C/RESULT.txt; else echo "R FAILED: $out — stop" >> $C/RESULT.txt; exit 1; fi
# S: the sweep under independent streams.
BUILD=$B MATERIALS=$MAT TEACHERS=$TEA ARMS=$(pwd)/$C/arms sh $C/sweep_independent.sh > $C/sweep.log 2>&1 || { echo "S failed: $(tail -1 $C/sweep.log)" >> $C/RESULT.txt; exit 1; }
echo "S: $(ls $C/arms/*.json | wc -l | tr -d ' ') arm reports" >> $C/RESULT.txt
# D: one arm twice.
D=$C/again; mkdir -p $D
fail=0  # D, B and A record their verdicts in RESULT.txt and go on; the exit status says if any failed
if run "$C/arms/p_t1" "$TEA/smollm_t1.sds" "$D/t1" 7; then
  if out=$(same_as "$D/t1" "$C/arms"); then echo "D: the second run of t1 wrote the same files: $out" >> $C/RESULT.txt; else echo "D FAILED: $out" >> $C/RESULT.txt; fail=1; fi
else
  echo "D FAILED: the second run of t1 exited $? ($D/t1.log); no kept file of it is compared" >> $C/RESULT.txt; fail=1
fi
# B: one state per row — every arm's committed state is its last kept step. RESULT.txt of 2026-12-22 has
# no B line: the step was not in this script that day (its check is b-one-state.txt, taken afterwards).
"$PY" - $C/arms >> $C/RESULT.txt <<'PY' || fail=1
import glob, json, os, sys
arms = sorted(glob.glob(os.path.join(sys.argv[1], "*.json")))
off = [os.path.basename(a) for a in arms if json.load(open(a))["best_state"]["step"] != 120]
print(f"B: {len(arms) - len(off)} of {len(arms)} arms committed step 120" + (f"; not: {' '.join(off)}" if off else ""))
sys.exit(1 if off or not arms else 0)
PY
# A: the recorded analysis, unchanged, over the new arms. Its outputs are removed first: analyze.py
# writes --json only at its very end, so one that died early would leave an earlier results.json to
# be counted below as this run's.
rm -f $C/results.json $C/analysis.txt
"$PY" docs/ledger/lora-dynamics-2026-12-18/analyze.py $C/arms "$MAT" "$TEA" --json $C/results.json > $C/analysis.txt 2>&1
a=$?; echo "A: analyze.py exit $a" >> $C/RESULT.txt
# analyze.py exits 0 whatever it found and a refuted predicate is false on NaN (PR282-2), so its
# "holds" counts only on finite numbers (PROTOCOL.md's first acceptance line), counted here as
# RESULTS.md counts them: the floats of results.json.
if [ $a -eq 0 ]; then
  "$PY" - $C/results.json >> $C/RESULT.txt <<'PY' || fail=1
import json, math, sys
floats = []
def walk(x):
    if isinstance(x, float): floats.append(x)
    elif isinstance(x, dict): [walk(v) for v in x.values()]
    elif isinstance(x, list): [walk(v) for v in x]
walk(json.load(open(sys.argv[1])))
bad = sum(not math.isfinite(v) for v in floats)
print(f"A: {len(floats)} numbers in results.json, {bad} non-finite")
sys.exit(1 if bad or not floats else 0)
PY
else
  fail=1
fi
date "+finished %H:%M:%S" >> $C/RESULT.txt
exit $fail
