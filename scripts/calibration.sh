#!/bin/bash
# 30 sucessos de calibração de uma tarefa (sementes 800000 + 1000 x índice); fixam o limiar de alarme dos monitores.
# Uso: scripts/calibration.sh <tarefa> <porta> <pasta de saída>
set -u
TASK=$1; PORT=$2; ROOT=$3; shift 3
NEEDED=30; MAX_BATCHES=10
INDEX=(pour_marbles nest_cups sort_then_stack load_drawer_and_close put_blocks_in_bin carry_stack_to_shelf insert_block_in_slot)
for i in "${!INDEX[@]}"; do [ "${INDEX[$i]}" = "$TASK" ] && START=$((800000 + 1000 * i)); done
[ -n "${START:-}" ] || { echo "unknown task $TASK"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p $ROOT/$TASK
log() { echo "$(date '+%F %T') $TASK $*" >> $ROOT/progress.log; }
clean() {  # clean successes recorded so far
  $PY -c "
import glob, json, h5py, numpy as np
n = 0
for d in glob.glob('$ROOT/$TASK/batch_*'):
    if not glob.glob(d + '/episodes.json'):
        continue
    E = json.load(open(d + '/episodes.json'))
    with h5py.File(d + '/trajectories.h5') as h:
        n += sum(bool(e['success']) and np.abs(h['traj_%d/obs/qvel' % i][:, :9]).max() <= 10 for i, e in enumerate(E))
print(n)"
}
for b in $(seq 0 $((MAX_BATCHES - 1))); do
  n=$(clean); [ "$n" -ge $NEEDED ] && { log "done: $n clean successes"; exit 0; }
  out=$ROOT/$TASK/batch_$b; [ -f $out/episodes.json ] && continue; rm -rf $out
  PYTHONPATH=$PWD $PY -m policies.evaluate --task $TASK --port $PORT --hz 10 --action-steps 10 --external-camera \
    --episodes 40 --seed-offset $((START + 40 * b)) --num-envs 10 --videos 40 --require-hidden --post-failure-seconds 5 \
    --record-dir $out "$@" > $ROOT/$TASK/eval_$b.log 2>&1 || { log "batch $b FAILED (see $ROOT/$TASK/eval_$b.log)"; exit 1; }
  log "batch $b: $(clean) clean successes so far"
done
n=$(clean); [ "$n" -ge $NEEDED ] && log "done: $n clean successes" || { log "only $n clean successes after $MAX_BATCHES batches"; exit 1; }
