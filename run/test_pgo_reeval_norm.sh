#!/usr/bin/env bash
set -euo pipefail
#
# Re-evaluate the 20 streamlined PGO experiments with fixed time-axis
# annotations, using the existing checkpoints from exps/pgo.
#
# Usage:
#   GPU_IDS=0 bash run/test_pgo_reeval_norm.sh
#   GPU_IDS=0,1,2,3 bash run/test_pgo_reeval_norm.sh
#   ONLY=1,5,11 bash run/test_pgo_reeval_norm.sh

cd "$(dirname "$0")/.."

GPU_IDS="${GPU_IDS:-0}"
IFS=',' read -r -a GPUS <<< "$GPU_IDS"
ONLY="${ONLY:-}"
ORIG_EXPS_ROOT="${ORIG_EXPS_ROOT:-exps/pgo}"
CONFIG_DIR="${CONFIG_DIR:-configs/temp/pgo/reeval_norm}"
LOG_ROOT="${LOG_ROOT:-logs/pgo_reeval_norm/test_$(date +%Y%m%d_%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/HithinkOmniSSD/user_workspace/caisihang/miniforge3/envs/tadlib/bin/python}"

declare -a MANIFEST=(
  "actionformer_pgo_sample30_source_b2|E01_AF_src_b2"
  "actionformer_pgo_sample30_source_filtered|E02_AF_src_filtered"
  "actionformer_pgo_sample30_source_other|E03_AF_src_other"
  "actionformer_pgo_sample30_source_discarded|E04_AF_src_discarded"
  "gdtad_actionformer_pgo_sample30_source_b2|E05_GDTAD_src_b2"
  "gdtad_actionformer_pgo_sample30_source_filtered|E06_GDTAD_src_filtered"
  "gdtad_actionformer_pgo_sample30_source_other|E07_GDTAD_src_other"
  "gdtad_actionformer_pgo_sample30_source_discarded|E08_GDTAD_src_discarded"
  "cscan_transformer_pgo_sample30_source_b2|E09_CSCAN-T_src_b2"
  "cscan_mamba2_pgo_sample30_source_b2|E10_CSCAN-M_src_b2"
  "gdtad_actionformer_no_align_pgo_sample30_source_b2|E11_no_align"
  "gdtad_actionformer_no_aug_pgo_sample30_source_b2|E12_no_aug"
  "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2|E13_no_basis"
  "gdtad_actionformer_no_dad_pgo_sample30_source_b2|E14_no_dad"
  "gdtad_actionformer_bases8_pgo_sample30_source_b2|E15_bases8"
  "actionformer_pgo_sample30_difficulty_hard|E16_AF_diff_hard"
  "gdtad_actionformer_pgo_sample30_difficulty_hard|E17_GDTAD_diff_hard"
  "actionformer_pgo_sample30_difficulty_easy|E18_AF_diff_easy"
  "gdtad_actionformer_pgo_sample30_difficulty_easy|E19_GDTAD_diff_easy"
  "gdtad_actionformer_domw1_pgo_sample30_source_b2|E20_domw1"
)

NUM_GPUS=${#GPUS[@]}
TOTAL=${#MANIFEST[@]}

log_info() { echo "[pgo_reeval] $(date '+%H:%M:%S') $*" >&2; }
log_err()  { echo "[pgo_reeval] $(date '+%H:%M:%S') ERROR: $*" >&2; }

mkdir -p "$LOG_ROOT"

if [[ -n "$ONLY" ]]; then
  IFS=',' read -r -a ONLY_ARR <<< "$ONLY"
fi

find_best_ckpt() {
  local ckpt_dir="$1"
  find "$ckpt_dir" -maxdepth 1 -name 'epoch_*.pth' -print 2>/dev/null \
    | awk -F'_' '{score=$NF; sub(/\.pth$/, "", score); print score "\t" $0}' \
    | sort -k1,1gr \
    | head -n 1 \
    | cut -f2-
}

test_one() {
  local gpu="$1"
  local work_dir="$2"
  local label="$3"
  local log_file="$4"

  local ckpt_dir="${ORIG_EXPS_ROOT}/${work_dir}/checkpoint"
  local ckpt=""
  if [[ -d "$ckpt_dir" ]]; then
    ckpt="$(find_best_ckpt "$ckpt_dir")"
  fi

  if [[ -z "$ckpt" ]]; then
    log_err "${label}: no checkpoint found in ${ckpt_dir}"
    return 1
  fi

  local config="${CONFIG_DIR}/${work_dir}.yaml"
  if [[ ! -f "$config" ]]; then
    log_err "${label}: config not found: ${config}"
    return 1
  fi

  log_info "test gpu=${gpu} label=${label} ckpt=$(basename "$ckpt")"

  CUDA_VISIBLE_DEVICES="$gpu" \
  MASTER_PORT="$((49100 + RANDOM % 1000))" \
  NPROC_PER_NODE=1 \
  PYTHON_BIN="$PYTHON_BIN" \
  CONFIG="$config" \
  CKPT="$ckpt" \
  bash run/test_pgo_single.sh >"$log_file" 2>&1 &

  TEST_PID=$!
}

log_info "Starting re-evaluation for up to ${TOTAL} experiments on ${NUM_GPUS} GPU(s)"

for ((batch=0; batch < (TOTAL + NUM_GPUS - 1) / NUM_GPUS; batch++)); do
  declare -a pids=()
  for ((g=0; g<NUM_GPUS; g++)); do
    idx=$((batch * NUM_GPUS + g))
    if (( idx >= TOTAL )); then
      break
    fi

    IFS='|' read -r work_dir label <<< "${MANIFEST[idx]}"
    exp_num=$((idx + 1))

    if [[ -n "$ONLY" ]]; then
      match=0
      for o in "${ONLY_ARR[@]}"; do
        if [[ "$exp_num" == "$o" ]]; then
          match=1
          break
        fi
      done
      if [[ "$match" == "0" ]]; then
        continue
      fi
    fi

    log_file="${LOG_ROOT}/test_${label}.log"
    TEST_PID=""
    if test_one "${GPUS[$g]}" "$work_dir" "$label" "$log_file"; then
      if [[ -n "$TEST_PID" ]]; then
        pids+=("$TEST_PID")
      fi
    fi
  done

  for pid in "${pids[@]}"; do
    wait "$pid" || log_err "pid ${pid} failed"
  done
done

log_info "Re-evaluation complete. Logs: ${LOG_ROOT}"
