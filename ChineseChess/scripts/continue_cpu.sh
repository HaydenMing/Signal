#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    printf 'Usage: %s FINISHED_RUN_ID\n' "$0" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$PWD
initial="$root/runs/$1"
run="$root/runs/$1-continuous"
best="$run/best.safetensors"
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9
exec > >(tee -a "$run/training.log") 2>&1
trap 'code=$?; printf "[%s] Failed at line %s (exit %s)\n" "$(date -Is)" "$LINENO" "$code"; exit "$code"' ERR

export PYTHONPATH="$root/deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
search_workers="${XIANGQI_SEARCH_WORKERS:-2}"
cli=(python3 -B -m xiangqi.learning)

phase() {
    printf '[%s] %s\n' "$(date -Is)" "$1"
    printf '%s\n' "$1" > "$run/stage"
}

publish() {
    cp -- "$1" "$best.partial"
    mv -- "$best.partial" "$best"
}

passes_arena() {
    python3 -B - "$1" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as report:
    final = json.loads(report.readlines()[-1])
passed = (final["score"] >= .55 and final["win"] - final["loss"] >= 6
          and 2 * final["cutoff"] <= final["games"])
print("Arena accepted" if passed else "Arena kept incumbent", final)
sys.exit(0 if passed else 1)
PY
}

if [[ ! -s $best ]]; then
    phase 'Waiting for the initial CPU run and its paired arena'
    until [[ -f $initial/stage && $(cat "$initial/stage") == Complete ]]; do
        if [[ -f $run/STOP ]]; then phase 'Stopped'; exit 0; fi
        if ! tmux has-session -t '=xiangqi-cpu' 2>/dev/null; then
            if [[ -f $initial/stage && $(cat "$initial/stage") == Complete ]]; then break; fi
            phase 'Initial training session ended before completing'
            exit 1
        fi
        sleep 30
    done
    if passes_arena "$initial/arena.jsonl"; then
        publish "$initial/models/xiangqi-master.safetensors"
    else
        publish "$initial/models/distilled.safetensors"
    fi
fi

teacher="$initial/data/teacher.jsonl"
validation="$initial/data/validation.jsonl"
for ((round = 1; ; round++)); do
    if [[ -f $run/STOP ]]; then phase 'Stopped after current round'; break; fi
    folder=$(printf '%s/round-%05d' "$run" "$round")
    if [[ -f $folder/done ]]; then continue; fi
    available=$(df -Pk "$run" | awk 'NR == 2 {print $4}')
    if (( available < 2 * 1024 * 1024 )); then
        phase 'Waiting for 2 GiB of available disk space'
        until (( $(df -Pk "$run" | awk 'NR == 2 {print $4}') >= 2 * 1024 * 1024 )); do
            if [[ -f $run/STOP ]]; then phase 'Stopped'; exit 0; fi
            sleep 60
        done
    fi

    mkdir -p "$folder"
    if [[ ! -s $folder/parent.safetensors ]]; then
        cp -- "$best" "$folder/parent.partial"
        mv -- "$folder/parent.partial" "$folder/parent.safetensors"
    fi
    shard="$folder/selfplay.jsonl"
    if [[ ! -s $shard ]]; then
        phase "Round $round self-play"
        if [[ -f $shard.partial ]]; then mv -- "$shard.partial" "$shard.partial.$(date +%s%N)"; fi
        "${cli[@]}" selfplay --device cpu --model "$folder/parent.safetensors" --out "$shard" \
            --search-workers "$search_workers" \
            --games 96 --batch-games 8 --simulations 64 --max-plies 220 --seed "$((10000 + round))"
    fi

    replay=("$teacher" "$shard")
    older="$initial/data/selfplay-3.jsonl"
    if (( round > 1 )); then older=$(printf '%s/round-%05d/selfplay.jsonl' "$run" "$((round - 1))"); fi
    if [[ -s $older ]]; then replay+=("$older"); fi
    candidate="$folder/candidate.safetensors"
    if [[ ! -s $candidate || ! -f $folder/train.done ]]; then
        phase "Round $round CPU fine-tuning"
        "${cli[@]}" train --device cpu --cpu-threads "$OMP_NUM_THREADS" --workers 0 --batch-size 24 \
            --init "$folder/parent.safetensors" \
            --data "${replay[@]}" --validation "$validation" --epochs 2 --lr 0.0002 \
            --seed "$((20000 + round))" --out "$candidate"
        touch "$folder/train.done"
    fi

    arena="$folder/arena.jsonl"
    if [[ ! -s $arena ]]; then
        phase "Round $round paired arena"
        "${cli[@]}" arena --device cpu --model "$candidate" --opponent "$folder/parent.safetensors" \
            --search-workers "$search_workers" \
            --pairs 24 --batch-pairs 4 --simulations 64 --opponent-simulations 64 --max-plies 220 \
            --seed "$((60000 + round))" | tee "$arena.partial"
        mv -- "$arena.partial" "$arena"
    fi
    if passes_arena "$arena"; then
        publish "$candidate"
        printf 'accepted\n' > "$folder/done"
    else
        printf 'kept incumbent\n' > "$folder/done"
    fi
done
