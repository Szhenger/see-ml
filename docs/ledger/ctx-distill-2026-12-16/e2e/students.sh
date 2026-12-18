#!/bin/sh
# Does context distillation distill on Qwen2.5-0.5B? The SmolLM procedure (e2e_students.sh), line for line, on Qwen:
# a ctx-kl student and a cross-entropy student, same records (qwen_ctx.sds and qwen.sds hold identical tokens, checked
# 2026-12-16), same adapter draw (--lora-seed 42), same steps; then each committed student scored on the other's
# objective over the same held-out records (a plan compiled from it, its step-0 validation loss). A loss result:
# battery state does not enter it.
W=~/SeeAI/see-ai/.claude/worktrees/ctx-distill
M=~/SeeAI/see-ai/.claude/worktrees/bench-2026-12-10/out/bench-2026-12-10/materials
D=$W/out/ctx/data; E=$W/out/ctx/e2e_qwen; PY=~/SeeAI/see-ai/.venv/bin/python
steps=${1:-120}; mkdir -p $E; cd $W
echo "build $(git rev-parse --short HEAD), $(date '+%Y-%m-%d %H:%M'), $(pmset -g batt | sed -n 2p | cut -f2 | cut -d';' -f1-2)" > $E/RUN.txt
C="--data-batch 512 --lora-rank 8 --lora-alpha 16 --optimizer adamw --lr 1e-4 --lr-schedule const --steps 300 --no-embed --lora-seed 42"
pkg() { name=$1; src=$2; shift 2; rm -rf $E/$name; ./build/seeml-update-compile --source $src $C "$@" --out $E/$name/ > $E/$name.compile.log 2>&1 && $PY tool/pack_update.py $E/$name/ --build > $E/$name.pack.log 2>&1 || echo "PACKAGE $name FAILED"; }
show() { $PY -c "import json;d=json.load(open('$E/$1.json'));print('$1', 'val', d.get('validation_loss'), d.get('verdict'))"; }
run() { name=$1; model=$2; data=$3; n=$4; out=$5
  $E/$name/model_update --model $model --data $data --out $out --val-frac 0.1 --seed 7 --steps $n --eval-every 0 --backend metal --threads 10 --force --report $E/$name.json > $E/$name.run.log 2>&1 || echo "RUN $name rc=$?"
  show $name; }
# 1. the two students
pkg xent_pkg $M/qwen.smf --loss xent
run xent_pkg $M/qwen.smf $M/qwen.sds $steps $E/student_xent.smf
pkg ctx_pkg $M/qwen.smf --loss ctx-kl --data $D/qwen_ctx.sds
$E/ctx_pkg/model_update --model $M/qwen.smf --data $D/qwen_ctx.sds --out $E/student_ctx.smf --val-frac 0.1 --seed 7 --steps $steps --eval-every 0 --backend metal --threads 10 --report $E/ctx_pkg.json > $E/ctx_pkg.run.log 2>&1 || echo "RUN ctx_pkg rc=$?"
show ctx_pkg
rm -rf $E/xent_pkg $E/ctx_pkg
# 2. each student on the other's objective, step-0 validation loss
pkg kl_of_xent $E/student_xent.smf --loss ctx-kl --data $D/qwen_ctx.sds
run kl_of_xent $E/student_xent.smf $D/qwen_ctx.sds 1 $E/tmp.smf; rm -rf $E/kl_of_xent $E/tmp.smf $E/tmp.smf.lock
pkg ce_of_ctx $E/student_ctx.smf --loss xent
run ce_of_ctx $E/student_ctx.smf $M/qwen.sds 1 $E/tmp.smf; rm -rf $E/ce_of_ctx $E/tmp.smf $E/tmp.smf.lock
echo "done $(date '+%H:%M'), $(pmset -g batt | sed -n 2p | cut -f2 | cut -d';' -f1-2)" >> $E/RUN.txt
