#!/bin/sh
# The A1 control, as PROTOCOL.md states it: R (reproduction), S (sweep), D (determinism), A (analysis).
set -u
cd /Users/szhenger/SeeAI/see-ai/.claude/worktrees/ri-control
C=out/control; B=$(pwd)/build
MAT=/Users/szhenger/SeeAI/see-ai/.claude/worktrees/bench-2026-12-10/out/bench-2026-12-10/materials
TEA=/Users/szhenger/SeeAI/see-ai/.claude/worktrees/ctx-func/out/data
OLD=/Users/szhenger/SeeAI/see-ai/.claude/worktrees/lora-dyn/out/arms
PY=/Users/szhenger/SeeAI/see-ai/.venv/bin/python
while ! grep -q '^exit=' $C/build.log; do sleep 10; done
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
run "$C/arms/p_t1" "$TEA/smollm_t1.sds" "$D/t1" 7
if out=$(same_as "$D/t1" "$C/arms"); then echo "D: the second run of t1 wrote the same files: $out" >> $C/RESULT.txt; else echo "D FAILED: $out" >> $C/RESULT.txt; fi
# A: the recorded analysis, unchanged, over the new arms.
"$PY" docs/ledger/lora-dynamics-2026-12-18/analyze.py $C/arms "$MAT" "$TEA" --json $C/results.json > $C/analysis.txt 2>&1
echo "A: analyze.py exit $?" >> $C/RESULT.txt
date "+finished %H:%M:%S" >> $C/RESULT.txt
