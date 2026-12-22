#!/bin/sh
# PR #282 (kept checkpoints) merged with A3: does the kept copy of a call's last step carry the verdict?
set -u
cd /Users/szhenger/SeeAI/see-ai/.claude/worktrees/ri-control
W=out/a3x282; B=build; PY=/Users/szhenger/SeeAI/see-ai/.venv/bin/python
# Every output this script reads back is removed first, and a run that fails ends the script: the runner
# leaves without writing --report on some failures (a refused --resume), and the lines below would then
# print an earlier invocation's reports and hashes as this one's. (The record of 2026-12-22,
# a3-with-pr282-and-287.txt, is that run's own: every file it read is newer than its build.log.)
mkdir -p $W
rm -f $W/RESULT.txt $W/whole.json $W/leg1.json $W/leg2.json $W/whole.smf $W/leg1.smf $W/leg2.smf $W/c $W/c.step-*
(SEEML_BENCH=1 SEEML_ACCELERATE=1 sh build/build.sh > $W/build.log 2>&1; echo "exit=$?" >> $W/build.log)
grep -q '^exit=0' $W/build.log || { echo "BUILD FAILED" > $W/RESULT.txt; exit 1; }
: > $W/RESULT.txt
for t in seeml_update_engine_test seeml_storage_test seeml_update_system_test seeml_engine_test seeml_recipe_test; do
  ./$B/$t > $W/$t.log 2>&1; echo "$t rc=$? $(tail -1 $W/$t.log | cut -c1-60)" >> $W/RESULT.txt
done
"$PY" tool/export_model.py --demo-decoder $W/dec > /dev/null || { echo "export failed" >> $W/RESULT.txt; exit 1; }
X=$W/dec/decoder.smf; XC=$W/dec/decoder_corpus.sds
./$B/seeml-update-compile --source $X --out $W/pkg --no-embed --data $XC --data-batch 16 --lora-rank 4 --lr 2e-2 --lr-schedule const --steps 12 > $W/compile.log 2>&1 || { echo "compile failed" >> $W/RESULT.txt; exit 1; }
run() { ./$B/seeml-model-update --plan $W/pkg/update_plan.seeu --model $X --data $XC --seed 7 --val-frac 0.2 --eval-every 2 --force "$@"; }
failed() { echo "$1 failed (exit $2): $(tail -1 $W/$1.log | cut -c1-120)" >> $W/RESULT.txt; exit 1; }
run --steps 12 --out $W/whole.smf --report $W/whole.json > $W/whole.log 2>&1 || failed whole $?
run --steps 6 --checkpoint $W/c --checkpoint-every 2 --keep-checkpoints --out $W/leg1.smf --report $W/leg1.json > $W/leg1.log 2>&1 || failed leg1 $?
if cmp -s $W/c.step-6 $W/c; then echo "the kept copy of the last step equals the main checkpoint, byte for byte" >> $W/RESULT.txt; else echo "the kept copy of the last step DIFFERS from the main checkpoint" >> $W/RESULT.txt; fi
run --steps 6 --checkpoint $W/c --checkpoint-every 2 --keep-checkpoints --resume --out $W/leg2.smf --report $W/leg2.json > $W/leg2.log 2>&1 || failed leg2 $?
"$PY" - >> $W/RESULT.txt <<'PY'
import json
W = "out/a3x282"
w, a, b = (json.load(open(f"{W}/{n}.json")) for n in ("whole", "leg1", "leg2"))
f = lambda r: (r["best_state"]["step"], r["validation_loss"][1])
print("uninterrupted 12 steps: best step %d, committed loss %.9g" % f(w))
print("leg 1 (6 steps):        best step %d, committed loss %.9g" % f(a))
print("leg 2 (6 more):         best step %d, committed loss %.9g" % f(b))
print("leg 2 commits no worse than leg 1:", f(b)[1] <= f(a)[1], "| leg 2 commits the uninterrupted run's state:", f(b) == f(w))
PY
shasum -a 256 $W/whole.smf $W/leg2.smf | cut -c1-16 | tr '\n' ' ' >> $W/RESULT.txt; echo "(whole, leg 2 committed hashes)" >> $W/RESULT.txt
