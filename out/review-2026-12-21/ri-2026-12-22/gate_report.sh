#!/bin/sh
# The runner's report for an uninterrupted run, with and without a patience stop: the fields a change to
# the evaluation loop could move. usage: gate_report.sh <build dir> <work dir>
set -u
B=$1; W=$2; PY=${PY:-/Users/szhenger/SeeAI/see-ai/.venv/bin/python}
# The work dir is wiped, so only one an RI gate script made is (gate.sh says why).
[ ! -e "$W" ] || [ -f "$W/.ri-gate-work" ] || { [ -d "$W" ] && [ -z "$(ls -A "$W")" ]; } || { echo "refusing to remove $W: it is not empty and has no .ri-gate-work, so no RI gate script made it; pass a new or empty directory (a work dir from before the marker: remove it yourself)" >&2; exit 1; }
rm -rf "$W"; mkdir -p "$W"; : > "$W/.ri-gate-work"
"$PY" tool/export_model.py --demo-decoder "$W/dec" > /dev/null || exit 1
X="$W/dec/decoder.smf"; XC="$W/dec/decoder_corpus.sds"
"$B/seeml-update-compile" --source "$X" --out "$W/pkg" --no-embed --data "$XC" --data-batch 16 --lora-rank 4 --lr 2e-2 --lr-schedule const --steps 60 > "$W/compile.log" 2>&1 || exit 1
for v in "plain --eval-every 10" "patience --eval-every 5 --patience 2" "offcadence --eval-every 7" "noeval --eval-every 0"; do
  set -- $v; name=$1; shift
  "$B/seeml-model-update" --plan "$W/pkg/update_plan.seeu" --model "$X" --data "$XC" --out "$W/$name.smf" --seed 7 --val-frac 0.2 \
      --steps 60 --force --report "$W/$name.json" "$@" > "$W/$name.log" 2> "$W/$name.err"
  echo "rc=$? $name" >> "$W/fields.txt"
  # A run that tracks no best (--eval-every 0) has no "best_state" key. Until this was .get, that case
  # raised and printed no field: the fields.txt files of 2026-12-22 hold its rc, hash and stderr count only.
  "$PY" - "$W/$name.json" >> "$W/fields.txt" <<'PY' || echo "  REPORT UNREADABLE" >> "$W/fields.txt"
import json, sys
r = json.load(open(sys.argv[1]))
print("  best_state", json.dumps(r.get("best_state"), sort_keys=True))
print("  validation_loss", r.get("validation_loss"), "evaluations", r["lifecycle"]["evaluations"], "steps", r["steps"])
PY
  echo "  committed $(shasum -a 256 "$W/$name.smf" | cut -c1-16)  stderr-lines $(grep -c 'validation loss' "$W/$name.err")" >> "$W/fields.txt"
done
cat "$W/fields.txt"
