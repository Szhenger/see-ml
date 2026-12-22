#!/bin/sh
# Every arm analyze.py reads (README.md; not the 12-17 ce_order8 and no-head arms): SmolLM-135M, rank 8, alpha 16, AdamW at 1e-4,
# 4 x 128 tokens a step, 120 steps on Metal, a checkpoint kept every 10. The runs are bit-deterministic: a rerun writes the
# same kept files (protocol.md, "Reproduction first").
#   BUILD      the built tools (seeml-update-compile, seeml-model-update)
#   MATERIALS  smollm.smf and smollm.sds (docs/ledger/bench-2026-12-10)
#   TEACHERS   smollm_t0.1.sds .. smollm_t2.sds (tool/distill_corpus.py, docs/ledger/ctx-function-2026-12-17)
#   ARMS       where the packages, checkpoints and reports go (~1 GB a run)
: "${BUILD:?}" "${MATERIALS:?}" "${TEACHERS:?}" "${ARMS:?}"
mkdir -p "$ARMS"
compile() { # name loss data lora-seed [flags]
  name=$1 loss=$2 data=$3 seed=$4; shift 4
  [ -f "$ARMS/p_$name/report.json" ] && return
  "$BUILD/seeml-update-compile" --source "$MATERIALS/smollm.smf" --data-batch 512 --lora-rank 8 --lora-alpha 16 --optimizer adamw \
    --lr 1e-4 --lr-schedule const --steps 300 --no-embed --lora-seed "$seed" --lora-streams independent --loss "$loss" --data "$data" "$@" \
    --out "$ARMS/p_$name" --report "$ARMS/p_$name/report.json" > "$ARMS/p_$name.log" 2>&1 || { echo "compile $name failed"; exit 1; }
}
arm() { # name package data order
  [ -f "$ARMS/$1.json" ] && return
  "$BUILD/seeml-model-update" --plan "$ARMS/p_$2/update_plan.seeu" --model "$MATERIALS/smollm.smf" --data "$3" --out "$ARMS/$1.smf" \
    --val-frac 0.1 --seed "$4" --steps 120 --eval-every 30 --backend metal --loss-log "$ARMS/$1.csv" --report "$ARMS/$1.json" \
    --force --checkpoint "$ARMS/$1" --checkpoint-every 10 --keep-checkpoints > "$ARMS/$1.log" 2>&1 || { echo "$1 failed"; exit 1; }
  rm -f "$ARMS/$1.smf" "$ARMS/$1.smf.lock" "$ARMS/$1.smf.export.json"
  echo "$1 done"
}
# The cross-entropy unmasked: --data turns the default --segment-mask auto on for this corpus, and no ctx-kl plan is masked.
CE="$MATERIALS/smollm.sds"
for s in 42 43 44; do
  p=s$s; [ $s = 42 ] && p=""   # the 12-17 names for start 42
  compile "${p:+${p}_}ce" xent "$CE" $s --segment-mask off
  for t in 0.1 0.5 1 2; do
    n="${p:+${p}_}t$t"; [ "$s/$t" = 43/1 ] && n=t1_init43   # its 12-17 name
    compile "$n" ctx-kl "$TEACHERS/smollm_t$t.sds" $s
    arm "$n" "$n" "$TEACHERS/smollm_t$t.sds" 7
  done
  arm "${p:+${p}_}ce" "${p:+${p}_}ce" "$CE" 7
  t1="${p:+${p}_}t1"; [ $s = 43 ] && t1=t1_init43
  arm "${p:+${p}_}t1_order8" "$t1" "$TEACHERS/smollm_t1.sds" 8
done
echo "the arms are in $ARMS; python3 docs/ledger/lora-dynamics-2026-12-18/analyze.py \"$ARMS\" \"$MATERIALS\" \"$TEACHERS\""
