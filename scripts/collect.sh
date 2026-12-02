#!/bin/bash
# Episódios de sucesso e falha de uma política servida (com ativações) em uma tarefa:
#   real (condições de treino, até 100 falhas), condições novas e falhas induzidas (N=40 episódios por lote).
# Uso: scripts/collect.sh <tarefa> <porta> <pasta de saída>
set -u
TASK=$1; PORT=$2; OUT=$3/$TASK; N=${N:-40}
PY="uv run --locked python"
CLUTTER='distractors.ood_objects={"enabled": true, "count": 2, "shapes": ["bar", "l_shape"], "colors": ["cyan"]}'
NOISE="--action-noise 0.01 0.5"
declare -A SEED=([pour_marbles]=500000 [nest_cups]=700000 [sort_then_stack]=740000 [put_blocks_in_bin]=760000 [carry_stack_to_shelf]=750000)

batch() {  # nome, índice, semente, argumentos extras
  local out=$OUT/$1/batch_$2
  [ -f $out/episodes.json ] && return
  rm -rf $out; mkdir -p $OUT/$1
  $PY -m policies.evaluate --task $TASK --port $PORT --hz 10 --action-steps 10 --external-camera --episodes $N \
    --seed-offset $3 --num-envs $((N < 20 ? N : 20)) --videos $N --require-hidden --visible-events --post-failure-seconds 5 \
    --record-dir $out "${@:4}"
}
failures() { python3 -c "import json, glob; print(sum(not e['success'] for p in glob.glob('$OUT/real/batch_*/episodes.json') for e in json.load(open(p))))"; }

S=${SEED[$TASK]}
for b in $(seq 0 9); do [ "$(failures)" -ge 100 ] && break; batch real $b $((S + 40 * b)); done
batch noise_1cm 0 $((S + 30000)) $NOISE
batch clutter 0 $((S + 40000)) --override "$CLUTTER"
case $TASK in
  pour_marbles)
    batch inject_late 0 $((S + 10000)) --inject-release 150 300
    batch inject_early 0 $((S + 20000)) --inject-release 20 80 ;;
  nest_cups)
    batch inject_late 0 $((S + 10000)) --inject-release 90 160
    batch inject_early 0 $((S + 20000)) --inject-release 20 60 ;;
  sort_then_stack)
    batch drop_close_blue 0 $((S + 10000)) --inject-release 1 3 --release-lifted 0.04 --release-near base_cube 0.10
    batch push_drag 0 $((S + 20000)) --push-speed 0.6 --push-window 60 220 --push-actors base_cube ;;
  put_blocks_in_bin)
    batch drop_near_bin 0 $((S + 10000)) --inject-release 1 3 --release-lifted 0.04 --release-near bin 0.14
    batch drop_on_way 0 $((S + 20000)) --inject-release 1 4 --release-lifted 0.04 --release-near bin 0.22 ;;
  carry_stack_to_shelf)
    batch drop_near_shelf 0 $((S + 10000)) --inject-release 1 3 --release-lifted 0.04 --release-near shelf 0.15 --release-object box
    batch drop_on_way 0 $((S + 20000)) --inject-release 1 4 --release-lifted 0.04 --release-near shelf 0.25 --release-object box
    batch friction_008 0 $((S + 50000)) --param 'friction_range=[0.06,0.10]'
    batch friction_015 0 $((S + 60000)) --param 'friction_range=[0.12,0.18]' ;;
esac
