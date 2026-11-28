#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    printf 'Usage: %s RUN_ID /path/to/pikafish [/path/to/pikafish.nnue]\n' "$0" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$PWD
run="$root/runs/$1"
engine=$(realpath -- "$2")
engine_args=(--engine "$engine" --threads 1)
if [[ $# -eq 3 ]]; then
    engine_args+=(--net "$(realpath -- "$3")")
fi

mkdir -p "$run/data" "$run/models"
exec 9>"$run/run.lock"
flock -n 9
exec > >(tee -a "$run/training.log") 2>&1
trap 'code=$?; printf "[%s] Failed at line %s (exit %s)\n" "$(date -Is)" "$LINENO" "$code"; exit "$code"' ERR

export PYTHONPATH="$root/deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

phase() {
    printf '[%s] %s\n' "$(date -Is)" "$1"
    printf '%s\n' "$1" > "$run/stage"
}

generate() {
    local output=$1 command=$2
    shift 2
    if [[ -s $output ]]; then
        return
    fi
    if [[ -e $output.partial ]]; then
        mv -- "$output.partial" "$output.partial.$(date +%s%N)"
    fi
    python3 -B -m xiangqi.learning "$command" "$@" --out "$output"
}

train() {
    local output=$1
    shift
    if [[ -s $output && -f $output.done ]]; then
        return
    fi
    python3 -B -m xiangqi.learning train --device cpu --workers 0 --batch-size 24 "$@" --out "$output"
    touch "$output.done"
}

pilot="$run/models/pilot.safetensors"
distilled="$run/models/distilled.safetensors"
teacher="$run/data/teacher.jsonl"
validation="$run/data/validation.jsonl"

phase 'Teacher pilot'
generate "$run/data/pilot.jsonl" teach "${engine_args[@]}" --games 4 --nodes 8000 --max-plies 48 --seed 27
phase 'CPU pilot training'
train "$pilot" --data "$run/data/pilot.jsonl" --channels 32 --blocks 4 --epochs 2 --seed 112

phase 'Full teacher data'
generate "$teacher" teach "${engine_args[@]}" --games 256 --nodes 40000 --max-plies 180 --seed 42
generate "$validation" teach "${engine_args[@]}" --games 20 --nodes 40000 --max-plies 180 --seed 478
phase 'CPU distillation'
train "$distilled" --init "$pilot" --data "$teacher" --validation "$validation" --epochs 5 --seed 340

previous=$distilled
replay=("$teacher")
for round in 1 2 3; do
    phase "MCTS self-play $round/3"
    shard="$run/data/selfplay-$round.jsonl"
    generate "$shard" selfplay --model "$previous" --device cpu --games 96 --batch-games 8 \
        --simulations 64 --max-plies 220 --seed "$((3200 + round))"
    replay+=("$shard")
    phase "CPU fine-tuning $round/3"
    output="$run/models/round-$round.safetensors"
    train "$output" --init "$previous" --data "${replay[@]}" --validation "$validation" \
        --epochs 3 --lr 0.0003 --seed "$((4200 + round))"
    previous=$output
done

phase 'Paired arena'
python3 -B -m xiangqi.learning arena --device cpu --model "$previous" --opponent "$distilled" \
    --pairs 24 --batch-pairs 4 --simulations 64 --opponent-simulations 64 --max-plies 220 --seed 5617 \
    | tee "$run/arena.jsonl"
cp -- "$previous" "$run/models/xiangqi-master.safetensors.partial"
mv -- "$run/models/xiangqi-master.safetensors.partial" "$run/models/xiangqi-master.safetensors"
phase 'Complete'
