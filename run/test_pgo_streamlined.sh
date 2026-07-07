#!/usr/bin/env bash
set -euo pipefail
#
# test_pgo_streamlined.sh
# Batch testing launcher for the 20 streamlined DRTAD PGO experiments.
# Loops through each experiment's work_dir, finds the best checkpoint,
# and runs test.py to generate result_detection.json.
#
# Usage:
#   GPU_IDS=0,1,2,3 bash run/test_pgo_streamlined.sh
#   GPU_IDS=0 bash run/test_pgo_streamlined.sh
#   ONLY=1,5,11 bash run/test_pgo_streamlined.sh       # test only specific exps

cd "$(dirname "$0")/.."

GPU_IDS="${GPU_IDS:-0}"
IFS=',' read -r -a GPUS <<< "$GPU_IDS"
ONLY="${ONLY:-}"
LOG_ROOT="${LOG_ROOT:-logs/pgo_streamlined/test_$(date +%Y%m%d_%H%M%S)}"

# ── experiment manifest ─────────────────────────────────────────────────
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

log_info() { echo "[test_streamlined] $(date '+%H:%M:%S') $*"; }
log_err()  { echo "[test_streamlined] $(date '+%H:%M:%S') ERROR: $*" >&2; }

mkdir -p "$LOG_ROOT"

# ── filter by ONLY ──────────────────────────────────────────────────────
if [[ -n "$ONLY" ]]; then
  IFS=',' read -r -a ONLY_ARR <<< "$ONLY"
fi

# ── test one experiment ─────────────────────────────────────────────────
test_one() {
  local gpu="$1"
  local work_dir="$2"
  local label="$3"
  local log_file="$4"

  # find best checkpoint
  local ckpt=""
  if [[ -d "exps/pgo/${work_dir}/checkpoint" ]]; then
    ckpt=$(ls "exps/pgo/${work_dir}/checkpoint"/epoch_*.pth 2>/dev/null | sort -t_ -k2 -nr | head -1)
  fi

  if [[ -z "$ckpt" ]]; then
    log_err "${label}: no checkpoint found in exps/pgo/${work_dir}/checkpoint/"
    return 1
  fi

  log_info "test  gpu=${gpu}  label=${label}  ckpt=$(basename "$ckpt")"

  CUDA_VISIBLE_DEVICES="$gpu" \
  MASTER_PORT="$((47100 + RANDOM % 1000))" \
  NPROC_PER_NODE=1 \
  CONFIG="configs/temp/pgo/generated/${work_dir}.yaml" \
  CKPT="$ckpt" \
  bash run/test_pgo_single.sh >"$log_file" 2>&1 &

  echo $!
}

# ── main loop ───────────────────────────────────────────────────────────
log_info "Starting batch test for up to ${TOTAL} experiments on ${NUM_GPUS} GPU(s)"

for ((batch=0; batch < (TOTAL + NUM_GPUS - 1) / NUM_GPUS; batch++)); do
  declare -a pids=()
  for ((g=0; g<NUM_GPUS; g++)); do
    local idx=$((batch * NUM_GPUS + g))
    if (( idx >= TOTAL )); then break; fi

    IFS='|' read -r work_dir label <<< "${MANIFEST[idx]}"
    local exp_num=$((idx + 1))

    # filter by ONLY
    if [[ -n "$ONLY" ]]; then
      local match=0
      for o in "${ONLY_ARR[@]}"; do
        if [[ "$exp_num" == "$o" ]]; then match=1; break; fi
      done
      if [[ "$match" == "0" ]]; then continue; fi
    fi

    local log_file="${LOG_ROOT}/test_${label}.log"
    local pid
    pid=$(test_one "${GPUS[$g]}" "$work_dir" "$label" "$log_file")
    if [[ -n "$pid" ]]; then
      pids+=("$pid")
    fi
  done

  for pid in "${pids[@]}"; do
    wait "$pid" || log_err "pid ${pid} failed"
  done
done

log_info "Testing complete. Logs: ${LOG_ROOT}"
