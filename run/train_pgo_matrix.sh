#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_IDS="${GPU_IDS:-0}"
EXPERIMENT_SET="${EXPERIMENT_SET:-sample30_lodo}"
CONFIG_DIR="${CONFIG_DIR:-configs/temp/pgo/generated}"
PORT_BASE="${PORT_BASE:-}"
LOG_DIR="${LOG_DIR:-logs/pgo_matrix/train_$(date +%Y%m%d_%H%M%S)}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$LOG_DIR"

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
if [[ "${#GPUS[@]}" -eq 0 ]]; then
  echo "GPU_IDS is empty" >&2
  exit 1
fi

if [[ -z "$PORT_BASE" ]]; then
  if [[ "${GPUS[0]}" =~ ^[0-9]+$ ]]; then
    PORT_BASE="$((47000 + GPUS[0] * 100))"
  else
    PORT_BASE=47000
  fi
fi

list_configs() {
  case "$EXPERIMENT_SET" in
    sample10_source_lodo|sample10_lodo)
      find "$CONFIG_DIR" -maxdepth 1 -type f \( \
        -name "actionformer_pgo_sample10_source_*.yaml" -o \
        -name "cscan_transformer_pgo_sample10_source_*.yaml" -o \
        -name "cscan_mamba2_pgo_sample10_source_*.yaml" -o \
        -name "gdtad_actionformer_pgo_sample10_source_*.yaml" \
      \) | sort
      ;;
    sample30_source_lodo|sample30_lodo)
      find "$CONFIG_DIR" -maxdepth 1 -type f \( \
        -name "actionformer_pgo_sample30_source_*.yaml" -o \
        -name "cscan_transformer_pgo_sample30_source_*.yaml" -o \
        -name "cscan_mamba2_pgo_sample30_source_*.yaml" -o \
        -name "gdtad_actionformer_pgo_sample30_source_*.yaml" \
      \) | sort
      ;;
    sample10_difficulty_lodo)
      find "$CONFIG_DIR" -maxdepth 1 -type f \( \
        -name "actionformer_pgo_sample10_difficulty_*.yaml" -o \
        -name "gdtad_actionformer_pgo_sample10_difficulty_*.yaml" \
      \) | sort
      ;;
    sample30_difficulty_lodo)
      find "$CONFIG_DIR" -maxdepth 1 -type f \( \
        -name "actionformer_pgo_sample30_difficulty_*.yaml" -o \
        -name "gdtad_actionformer_pgo_sample30_difficulty_*.yaml" \
      \) | sort
      ;;
    sample10_duration_lodo)
      find "$CONFIG_DIR" -maxdepth 1 -type f \( \
        -name "actionformer_pgo_sample10_duration_*.yaml" -o \
        -name "gdtad_actionformer_pgo_sample10_duration_*.yaml" \
      \) | sort
      ;;
    sample30_duration_lodo)
      find "$CONFIG_DIR" -maxdepth 1 -type f \( \
        -name "actionformer_pgo_sample30_duration_*.yaml" -o \
        -name "gdtad_actionformer_pgo_sample30_duration_*.yaml" \
      \) | sort
      ;;
    sample10_gdtad_ablation)
      find "$CONFIG_DIR" -maxdepth 1 -type f -name "gdtad_actionformer*_pgo_sample10_source_*.yaml" | sort
      ;;
    sample30_gdtad_ablation)
      find "$CONFIG_DIR" -maxdepth 1 -type f -name "gdtad_actionformer*_pgo_sample30_source_*.yaml" | sort
      ;;
    baseline_full)
      find "$CONFIG_DIR" -maxdepth 1 -type f \( \
        -name "actionformer_pgo_sample*.yaml" -o \
        -name "cscan_transformer_pgo_sample*.yaml" -o \
        -name "cscan_mamba2_pgo_sample*.yaml" \
      \) ! -name "gdtad_*" | sort
      ;;
    gdtad_full)
      find "$CONFIG_DIR" -maxdepth 1 -type f -name "gdtad_actionformer*_pgo_sample*.yaml" | sort
      ;;
    full)
      find "$CONFIG_DIR" -maxdepth 1 -type f -name "*.yaml" | sort
      ;;
    *)
      echo "Unknown EXPERIMENT_SET: $EXPERIMENT_SET" >&2
      exit 1
      ;;
  esac
}

mapfile -t CONFIGS < <(list_configs)
if [[ "${#CONFIGS[@]}" -eq 0 ]]; then
  echo "No configs found for EXPERIMENT_SET=$EXPERIMENT_SET under $CONFIG_DIR" >&2
  exit 1
fi

launch_batch() {
  local -a batch_pids=()
  local idx="$1"
  local launched=0

  for gpu in "${GPUS[@]}"; do
    if (( idx + launched >= ${#CONFIGS[@]} )); then
      break
    fi

    local config="${CONFIGS[idx + launched]}"
    local stem
    stem="$(basename "${config%.yaml}")"
    local log_file="${LOG_DIR}/${stem}.log"
    local port="$((PORT_BASE + idx + launched))"

    echo "[train] gpu=${gpu} port=${port} config=${config} log=${log_file}"
    if [[ "$DRY_RUN" == "1" ]]; then
      launched=$((launched + 1))
      continue
    fi

    CUDA_VISIBLE_DEVICES="$gpu" \
    MASTER_PORT="$port" \
    NPROC_PER_NODE=1 \
    CONFIG="$config" \
    bash run/train_pgo_single.sh >"$log_file" 2>&1 &
    batch_pids+=("$!")
    launched=$((launched + 1))
  done

  if [[ "$DRY_RUN" == "1" ]]; then
    return
  fi

  for pid in "${batch_pids[@]}"; do
    wait "$pid"
  done
}

idx=0
while (( idx < ${#CONFIGS[@]} )); do
  launch_batch "$idx"
  idx=$((idx + ${#GPUS[@]}))
done
