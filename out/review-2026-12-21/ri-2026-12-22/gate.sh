#!/bin/sh
# RI gate 5c: fixture plan digests and committed-model hashes at SEEML_THREADS 1, 3 and 8.
# usage: gate.sh <build dir> <work dir>      prints "<sha256|verdict>  <name>" lines to <work dir>/digests.txt
# Two runs of this script on trees that compile and train the same bits print the same file.
set -u
B=$1; W=$2; PY=${PY:-/Users/szhenger/SeeAI/see-ai/.venv/bin/python}
# The work dir is wiped, so only one an RI gate script made is: with the two arguments swapped this
# line would remove build/, tracked build.sh included.
[ ! -e "$W" ] || [ -f "$W/.ri-gate-work" ] || { [ -d "$W" ] && [ -z "$(ls -A "$W")" ]; } || { echo "refusing to remove $W: it is not empty and has no .ri-gate-work, so no RI gate script made it; pass a new or empty directory (a work dir from before the marker: remove it yourself)" >&2; exit 1; }
rm -rf "$W"; mkdir -p "$W"; : > "$W/.ri-gate-work"
"$PY" tool/export_model.py --demo "$W/mlp" > /dev/null || exit 1
"$PY" tool/export_model.py --demo-decoder "$W/dec" > /dev/null || exit 1
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
D="$W/digests.txt"; : > "$D"
echo "$(sha "$W/mlp/model.smf")  fixture/mlp/model.smf" >> "$D"
echo "$(sha "$W/mlp/corpus.sds")  fixture/mlp/corpus.sds" >> "$D"
echo "$(sha "$W/dec/decoder.smf")  fixture/dec/decoder.smf" >> "$D"
echo "$(sha "$W/dec/decoder_corpus.sds")  fixture/dec/decoder_corpus.sds" >> "$D"
one() {  # name model corpus flags...
  name=$1; model=$2; corpus=$3; shift 3
  out="$W/$name"; mkdir -p "$out"
  if ! "$B/seeml-update-compile" --source "$model" --out "$out" --no-embed "$@" > "$out/compile.log" 2>&1; then
    echo "COMPILE-REFUSED($(tail -1 "$out/compile.log" | cut -c1-90))  plan/$name" >> "$D"; return
  fi
  echo "$(sha "$out/update_plan.seeu")  plan/$name" >> "$D"
  first=""
  for t in 1 3 8; do
    "$B/seeml-model-update" --plan "$out/update_plan.seeu" --model "$model" --data "$corpus" \
        --out "$out/updated_$t.smf" --seed 7 --val-frac 0.1 --threads $t --force > "$out/run_$t.log" 2>&1
    rc=$?
    if [ -f "$out/updated_$t.smf" ]; then h=$(sha "$out/updated_$t.smf"); else h="NO-COMMIT"; fi
    echo "$h  commit/$name/threads$t rc=$rc" >> "$D"
    [ -z "$first" ] && first=$h
    [ "$h" = "$first" ] || echo "THREAD-DIVERGENCE  commit/$name/threads$t" >> "$D"
  done
}
M="$W/mlp/model.smf"; MC="$W/mlp/corpus.sds"
MB="--data-batch 16 --loss xent --lora-rank 8 --lr 5e-3 --steps 300"
one mlp            "$M" "$MC" $MB
one mlp_accum2     "$M" "$MC" $MB --grad-accum 2
one mlp_clipglobal "$M" "$MC" $MB --clip-norm 1.0 --clip-mode global
one mlp_int8       "$M" "$MC" $MB --quantize-base
one mlp_bf16       "$M" "$MC" $MB --bf16-base
one mlp_sgd        "$M" "$MC" $MB --optimizer sgd
one mlp_int8mom    "$M" "$MC" $MB --moments int8
one mlp_distill    "$M" "$MC" --data-batch 16 --loss kl --teacher "$W/mlp/teacher.smf" --lora-rank 8 --lr 5e-3 --steps 300
X="$W/dec/decoder.smf"; XC="$W/dec/decoder_corpus.sds"
XB="--data $XC --data-batch 16 --lora-rank 4 --lr 2e-3 --steps 60"
one dec            "$X" "$XC" $XB
one dec_tiled      "$X" "$XC" $XB --attention tiled
one dec_accum_clip "$X" "$XC" $XB --grad-accum 2 --clip-norm 1.0
one dec_remat      "$X" "$XC" $XB --remat on
one dec_adapter    "$X" "$XC" $XB --adapter-only
one dec_seed43     "$X" "$XC" $XB --lora-seed 43
cat "$D"
