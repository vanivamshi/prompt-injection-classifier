#!/usr/bin/env bash
# Full pipeline. Usage: BACKEND=claude|local ./run.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}; BACKEND=${BACKEND:-claude}; N=${N:-12000}; POOL=${POOL:-4000}
ROUNDS=${ROUNDS:-2}; SEEDS=${SEEDS:-"0 1 2"}
step() { echo "== $(date +%T) $*"; "$PY" -m "$@"; }

step pic.data
step pic.generate --backend "$BACKEND" --n "$N" --seed 0 --source synth

mined=()
prev="real_synth-s0"
step pic.train --name "$prev" --files fit synth --seed 0
for r in $(seq 1 "$ROUNDS"); do
  step pic.generate --backend "$BACKEND" --n "$POOL" --seed "$((100 + r))" --source "pool$r"
  step pic.mine score --round "$r" --run "$prev"
  step pic.mine expand --round "$r" --backend "$BACKEND"
  mined+=("mined_train$r"); prev="round$r-s0"
  if [ "$r" -lt "$ROUNDS" ]; then step pic.train --name "$prev" --files fit synth "${mined[@]}" --seed 0; fi
done

for s in $SEEDS; do
  step pic.train --name "real-s$s" --files fit --seed "$s"
  step pic.train --name "synth-s$s" --files synth --seed "$s"
  [ "$s" = 0 ] || step pic.train --name "real_synth-s$s" --files fit synth --seed "$s"
  step pic.train --name "real_synth_mined-s$s" --files fit synth "${mined[@]}" --seed "$s"
done
step pic.evaluate --seeds $SEEDS

# follow-up analyses
step pic.fixed_recall --seeds $SEEDS
step pic.paraphrase --seeds $SEEDS
step pic.curve --seeds $SEEDS
