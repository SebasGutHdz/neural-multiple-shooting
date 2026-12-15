#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: bash %s PROBLEM SEED_LIST GPU_LIST [HYDRA_OVERRIDE ...]\n' "$0" >&2
  printf 'Example: bash %s stunnel_congestion 0,1,2,3 0,1 train.epochs=500\n' "$0" >&2
}

if (( $# < 3 )); then
  usage
  exit 2
fi

problem=$1
seed_list=$2
gpu_list=$3
shift 3
overrides=("$@")

if [[ -z $problem ]]; then
  printf 'Problem name must not be empty.\n' >&2
  usage
  exit 2
fi

# Require canonical nonnegative integers so 0 and 00 cannot name the same item.
list_pattern='^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$'
if [[ ! $seed_list =~ $list_pattern ]]; then
  printf 'Invalid seed list: %s\n' "$seed_list" >&2
  usage
  exit 2
fi
if [[ ! $gpu_list =~ $list_pattern ]]; then
  printf 'Invalid GPU list: %s\n' "$gpu_list" >&2
  usage
  exit 2
fi

IFS=, read -r -a seeds <<< "$seed_list"
IFS=, read -r -a gpus <<< "$gpu_list"
declare -A seen_seeds=() seen_gpus=()
for seed in "${seeds[@]}"; do
  if [[ -n ${seen_seeds[$seed]:-} ]]; then
    printf 'Duplicate seed: %s\n' "$seed" >&2
    exit 2
  fi
  seen_seeds[$seed]=1
done
for gpu in "${gpus[@]}"; do
  if [[ -n ${seen_gpus[$gpu]:-} ]]; then
    printf 'Duplicate GPU: %s\n' "$gpu" >&2
    exit 2
  fi
  seen_gpus[$gpu]=1
done
for override in "${overrides[@]}"; do
  case $override in
    problem=*|seed=*)
      printf 'Pass problem and seed through the first two arguments, not as overrides: %s\n' "$override" >&2
      exit 2
      ;;
  esac
done

pids=()
for ((slot = 0; slot < ${#gpus[@]} && slot < ${#seeds[@]}; slot++)); do
  gpu=${gpus[$slot]}
  (
    for ((i = slot; i < ${#seeds[@]}; i += ${#gpus[@]})); do
      seed=${seeds[$i]}
      printf 'Starting problem=%s seed=%s on GPU %s\n' "$problem" "$seed" "$gpu" >&2
      if ! CUDA_VISIBLE_DEVICES="$gpu" nms-train "problem=$problem" "${overrides[@]}" "seed=$seed"; then
        printf 'Training failed for problem=%s seed=%s on GPU %s\n' "$problem" "$seed" "$gpu" >&2
        exit 1
      fi
    done
  ) &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
exit "$failed"
