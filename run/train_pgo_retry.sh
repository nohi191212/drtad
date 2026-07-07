#!/usr/bin/env bash
#
# Retry failed experiments from streamlined run
# Usage: GPU_IDS=0,1,2,3 bash run/train_pgo_retry.sh
set -uo pipefail

cd "$(dirname "$0")/.."

GPU_IDS="${GPU_IDS:-0}"
IFS=',' read -r -a GPUS <<< "$GPU_IDS"
LOG_ROOT="${LOG_ROOT:-logs/pgo_streamlined/train_retry_$(date +%Y%m%d_%H%M%S)}"
CONFIG_DIR="configs/temp/pgo/generated"

export MAX_EPOCH="${MAX_EPOCH:-1}"
export EVAL_START_EPOCH="${EVAL_START_EPOCH:-1}"

# ── retry manifest: only failed experiments ──
declare -a MANIFEST=(
  "cscan_mamba2_pgo_sample30_source_b2.yaml|E10_CSCAN-M_src_b2|4.3_Main"
  "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2.yaml|E13_no_basis|4.4_Ablation"
  "gdtad_actionformer_no_dad_pgo_sample30_source_b2.yaml|E14_no_dad|4.4_Ablation"
  "gdtad_actionformer_bases8_pgo_sample30_source_b2.yaml|E15_bases8|4.4_Ablation"
  "actionformer_pgo_sample30_difficulty_hard.yaml|E16_AF_diff_hard|4.5_DiffDG"
  "gdtad_actionformer_pgo_sample30_difficulty_hard.yaml|E17_GDTAD_diff_hard|4.5_DiffDG"
  "actionformer_pgo_sample30_difficulty_easy.yaml|E18_AF_diff_easy|4.5_DiffDG"
  "gdtad_actionformer_pgo_sample30_difficulty_easy.yaml|E19_GDTAD_diff_easy|4.5_DiffDG"
  "gdtad_actionformer_domw1_pgo_sample30_source_b2.yaml|E20_domw1|4.6_Sensitivity"
)

TOTAL=${#MANIFEST[@]}
NUM_GPUS=${#GPUS[@]}
NUM_BATCHES=$(( (TOTAL + NUM_GPUS - 1) / NUM_GPUS ))

mkdir -p "$LOG_ROOT"

log_info()  { echo "[retry] $(date '+%H:%M:%S') $*"; }
log_err()   { echo "[retry] $(date '+%H:%M:%S') ERROR: $*" >&2; }

echo "══════════════════════════════════════════════════════"
echo "  Retry: ${TOTAL} failed experiments on ${NUM_GPUS} GPU(s)"
echo "  Batches: ${NUM_BATCHES}"
echo "══════════════════════════════════════════════════════"

for ((batch=0; batch<NUM_BATCHES; batch++)); do
  BATCH_START=$(date +%s)
  log_info "══════ Batch $((batch + 1))/${NUM_BATCHES} ══════"

  pids=()
  for ((g=0; g<NUM_GPUS; g++)); do
    idx=$((batch * NUM_GPUS + g))
    if (( idx >= TOTAL )); then break; fi

    IFS='|' read -r cfg label section <<< "${MANIFEST[idx]}"
    log_file="${LOG_ROOT}/${label}.log"

    log_info "launch  gpu=${GPUS[$g]}  label=${label}  config=${cfg}"

    CUDA_VISIBLE_DEVICES="${GPUS[$g]}" \
    NPROC_PER_NODE=1 \
    CONFIG="${CONFIG_DIR}/${cfg}" \
    bash run/train_pgo_single.sh >"$log_file" 2>&1 &

    pids+=("$!")
  done

  if [[ ${#pids[@]} -gt 0 ]]; then
    log_info "waiting for ${#pids[@]} process(es)..."
    failed=0
    for pid in "${pids[@]}"; do
      if wait "$pid" 2>/dev/null; then :; else
        log_err "pid ${pid} exited non-zero"
        failed=$((failed + 1))
      fi
    done
    if (( failed > 0 )); then
      log_err "${failed}/${#pids[@]} failed in batch $((batch + 1))"
    else
      log_info "batch $((batch + 1)) complete"
    fi
  fi

  BATCH_END=$(date +%s)
  log_info "Batch $((batch + 1)) elapsed: $(( (BATCH_END - BATCH_START) / 60 )) min"
done

log_info "All retry experiments complete"
log_info "Log directory: ${LOG_ROOT}"

# Quick summary
echo ""
echo "── Retry Results ──"
for ((i=0; i<TOTAL; i++)); do
  IFS='|' read -r cfg label section <<< "${MANIFEST[i]}"
  log_file="${LOG_ROOT}/${label}.log"
  if [[ -f "$log_file" ]]; then
    best=$(grep -oP 'best epoch [0-9]+ with [0-9.]+' "$log_file" 2>/dev/null | tail -1 || true)
    if [[ -n "$best" ]]; then
      printf "  %s  %s\n" "$label" "$best"
    elif grep -q "ERROR\|Traceback" "$log_file" 2>/dev/null; then
      printf "  %s  FAILED (check log)\n" "$label"
    else
      printf "  %s  (no eval)\n" "$label"
    fi
  fi
done
