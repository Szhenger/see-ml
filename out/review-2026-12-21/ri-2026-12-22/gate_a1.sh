#!/bin/sh
# A1's own lines: the independent rule's plans and commits at 1, 3 and 8 threads (new digests, recorded).
set -u
B=$1; W=$2; PY=${PY:-/Users/szhenger/SeeAI/see-ai/.venv/bin/python}
# The work dir is wiped, so only one an RI gate script made is (gate.sh says why).
[ ! -e "$W" ] || [ -f "$W/.ri-gate-work" ] || { [ -d "$W" ] && [ -z "$(ls -A "$W")" ]; } || { echo "refusing to remove $W: it is not empty and has no .ri-gate-work, so no RI gate script made it; pass a new or empty directory (a work dir from before the marker: remove it yourself)" >&2; exit 1; }
rm -rf "$W"; mkdir -p "$W"; : > "$W/.ri-gate-work"
"$PY" tool/export_model.py --demo-decoder "$W/dec" > /dev/null || exit 1
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
X="$W/dec/decoder.smf"; XC="$W/dec/decoder_corpus.sds"; D="$W/digests.txt"; : > "$D"
for v in "42 sum" "43 sum" "42 independent" "43 independent"; do
  set -- $v; seed=$1; streams=$2; name="dec_seed${seed}_${streams}"; out="$W/$name"; mkdir -p "$out"
  "$B/seeml-update-compile" --source "$X" --out "$out" --no-embed --data "$XC" --data-batch 16 --lora-rank 4 \
      --lr 2e-3 --steps 60 --lora-seed $seed --lora-streams $streams > "$out/compile.log" 2>&1 || { echo "COMPILE-REFUSED  plan/$name" >> "$D"; continue; }
  echo "$(sha "$out/update_plan.seeu")  plan/$name" >> "$D"
  first=""
  for t in 1 3 8; do
    "$B/seeml-model-update" --plan "$out/update_plan.seeu" --model "$X" --data "$XC" --out "$out/updated_$t.smf" \
        --seed 7 --val-frac 0.1 --threads $t --force > "$out/run_$t.log" 2>&1
    rc=$?  # the runner's status, taken before anything else runs. a1-stream-digests.txt (2026-12-22) was
           # written before this line existed: its rc column is the hash step's status, always 0.
    if [ -f "$out/updated_$t.smf" ]; then h=$(sha "$out/updated_$t.smf"); else h="NO-COMMIT"; fi
    echo "$h  commit/$name/threads$t rc=$rc" >> "$D"
    [ -z "$first" ] && first=$h; [ "$h" = "$first" ] || echo "THREAD-DIVERGENCE  commit/$name/threads$t" >> "$D"
  done
done
cat "$D"
