#!/bin/sh
# PR #282 (kept checkpoints) merged with A3: does the kept copy of a call's last step carry the verdict?
# The tree is local/ri-control at 77cfb56: #282, #287 and #288's FIRST commit (4d86cb6) only, so the
# patience test of ae6dd0e is not among its 86 engine tests (a merge with ae6dd0e has 87).
set -u
cd /Users/szhenger/SeeAI/see-ai/.claude/worktrees/ri-control || { echo "the ri-control worktree is missing" >&2; exit 1; }
[ "$(git rev-parse HEAD)" = 77cfb560a210ace20d429eba209881f301753abd ] || { echo "ri-control is not at 77cfb56, the tree this check ran on" >&2; exit 1; }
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
# The cmp holds with or without A3: the two files are one state saved twice, back to back. What answers
# line 2 is the kept file's own header. Under A3 the step-6 file has observed step 6's score (best step 6
# here, step 6 being leg 1's best, and no second payload); without A3 it holds the gate as of step 4 (best
# step 4 and a best payload, as 46fd26c's leg-1 checkpoint does). The record of 2026-12-22 predates the
# header line: a3-with-pr282-and-287.txt has no such line.
if cmp -s $W/c.step-6 $W/c; then echo "the kept copy of the last step equals the main checkpoint, byte for byte" >> $W/RESULT.txt; else echo "the kept copy of the last step DIFFERS from the main checkpoint" >> $W/RESULT.txt; fi
"$PY" - "$W/c.step-6" >> $W/RESULT.txt <<'PY'
import struct, sys
b = open(sys.argv[1], "rb").read(92)  # CkptHeader, the v4 and v5 tails (runtime/storage/checkpoint_format.h)
step = struct.unpack_from("<Q", b, 16)[0]
best = struct.unpack_from("<Q", b, 72)[0]
flags = struct.unpack_from("<I", b, 88)[0]
print("kept step-%d file: best step %d, best payload %s" % (step, best, "yes" if flags & 4 else "no"))
PY
run --steps 6 --checkpoint $W/c --checkpoint-every 2 --keep-checkpoints --resume --out $W/leg2.smf --report $W/leg2.json > $W/leg2.log 2>&1 || failed leg2 $?
# The lines below hold without A3 too: this run's best (step 10) lies inside leg 2 and beats leg 1's, so
# leg 2 finds it either way (46fd26c's binaries print the same lines and hashes). They show that the merge
# trains and commits as the uninterrupted run does; they are not evidence for A3.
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
