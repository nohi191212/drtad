#!/usr/bin/env bash
#
# train_pgo_streamlined.sh
# Streamlined 20-experiment training launcher for DRTAD PGO DG experiments.
#
# Usage:
#   GPU_IDS=0,1,2,3 bash run/train_pgo_streamlined.sh     # full run on 4 GPUs
#   GPU_IDS=0 bash run/train_pgo_streamlined.sh            # single GPU
#   DRY_RUN=1 bash run/train_pgo_streamlined.sh            # list schedule only
#   RESUME_FROM=5 GPU_IDS=0,1,2,3 bash ...                 # skip first 4 exps

set -uo pipefail

cd "$(dirname "$0")/.."

# ── config ──────────────────────────────────────────────────────────────
GPU_IDS="${GPU_IDS:-0}"
IFS=',' read -r -a GPUS <<< "$GPU_IDS"
DRY_RUN="${DRY_RUN:-0}"
RESUME_FROM="${RESUME_FROM:-1}"
MAX_EPOCH="${MAX_EPOCH:-10}"
EVAL_START_EPOCH="${EVAL_START_EPOCH:-5}"
LOG_ROOT="${LOG_ROOT:-logs/pgo_streamlined/train_$(date +%Y%m%d_%H%M%S)}"
CONFIG_DIR="configs/temp/pgo/generated"
export MAX_EPOCH EVAL_START_EPOCH

if [[ -z "${PORT_BASE:-}" ]]; then
  if [[ "${GPUS[0]}" =~ ^[0-9]+$ ]]; then
    PORT_BASE="$((47000 + GPUS[0] * 100))"
  else
    PORT_BASE=47000
  fi
fi

# ── experiment manifest ─────────────────────────────────────────────────
declare -a MANIFEST=(
  "actionformer_pgo_sample30_source_b2.yaml|E01_AF_src_b2|4.3_Main"
  "actionformer_pgo_sample30_source_filtered.yaml|E02_AF_src_filtered|4.3_Main"
  "actionformer_pgo_sample30_source_other.yaml|E03_AF_src_other|4.3_Main"
  "actionformer_pgo_sample30_source_discarded.yaml|E04_AF_src_discarded|4.3_Main"
  "gdtad_actionformer_pgo_sample30_source_b2.yaml|E05_GDTAD_src_b2|4.3_Main"
  "gdtad_actionformer_pgo_sample30_source_filtered.yaml|E06_GDTAD_src_filtered|4.3_Main"
  "gdtad_actionformer_pgo_sample30_source_other.yaml|E07_GDTAD_src_other|4.3_Main"
  "gdtad_actionformer_pgo_sample30_source_discarded.yaml|E08_GDTAD_src_discarded|4.3_Main"
  "cscan_transformer_pgo_sample30_source_b2.yaml|E09_CSCAN-T_src_b2|4.3_Main"
  "cscan_mamba2_pgo_sample30_source_b2.yaml|E10_CSCAN-M_src_b2|4.3_Main"
  "gdtad_actionformer_no_align_pgo_sample30_source_b2.yaml|E11_no_align|4.4_Ablation"
  "gdtad_actionformer_no_aug_pgo_sample30_source_b2.yaml|E12_no_aug|4.4_Ablation"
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

# ── helpers ─────────────────────────────────────────────────────────────
log_info()  { echo "[train_streamlined] $(date '+%H:%M:%S') $*"; }
log_err()   { echo "[train_streamlined] $(date '+%H:%M:%S') ERROR: $*" >&2; }

# ── print schedule ──────────────────────────────────────────────────────
print_schedule() {
  echo ""
  echo "══════════════════════════════════════════════════════════════════"
  echo "  DRTAD Streamlined Training Schedule"
  echo "  GPUs: ${GPU_IDS} (${NUM_GPUS} devices)"
  echo "  Total experiments: ${TOTAL}"
  echo "  Batches: ${NUM_BATCHES}  |  Est. per batch: ~2h"
  echo "  Est. total wall time: ~$(( NUM_BATCHES * 2 ))h"
  echo "  Start from: Exp ${RESUME_FROM}"
  echo "══════════════════════════════════════════════════════════════════"
  echo ""

  for ((batch=0; batch<NUM_BATCHES; batch++)); do
    start_h=$((batch * 2))
    end_h=$(((batch + 1) * 2))
    echo "── Batch $((batch + 1))/${NUM_BATCHES} (t=${start_h}h–${end_h}h) ──"
    for ((g=0; g<NUM_GPUS; g++)); do
      idx=$((batch * NUM_GPUS + g))
      if (( idx < TOTAL )); then
        IFS='|' read -r cfg label section <<< "${MANIFEST[idx]}"
        printf "  GPU %-4s  %-45s  [%s]\n" "${GPUS[$g]}:" "$label" "$cfg"
      fi
    done
    echo ""
  done
  echo "══════════════════════════════════════════════════════════════════"
}

# ── main ────────────────────────────────────────────────────────────────
mkdir -p "$LOG_ROOT"

# Write experiment manifest to log dir
for ((i=0; i<TOTAL; i++)); do
  IFS='|' read -r cfg label section <<< "${MANIFEST[i]}"
  printf "%02d|%s|%s|%s\n" $((i + 1)) "$label" "$section" "$cfg"
done > "${LOG_ROOT}/experiment_manifest.tsv"

print_schedule

if [[ "$DRY_RUN" == "1" ]]; then
  log_info "Dry run complete. Set DRY_RUN=0 to execute."
  exit 0
fi

log_info "Starting ${TOTAL} experiments across ${NUM_GPUS} GPU(s)"
log_info "Log directory: ${LOG_ROOT}"
log_info "Resume from experiment: ${RESUME_FROM}"

OVERALL_START=$(date +%s)

for ((batch=0; batch<NUM_BATCHES; batch++)); do
  BATCH_START=$(date +%s)
  log_info "══════ Batch $((batch + 1))/${NUM_BATCHES} ══════"

  # ── launch this batch's experiments ──
  pids=()
  for ((g=0; g<NUM_GPUS; g++)); do
    exp_idx=$((batch * NUM_GPUS + g))
    if (( exp_idx >= TOTAL )); then break; fi

    IFS='|' read -r cfg label section <<< "${MANIFEST[exp_idx]}"
    exp_num=$((exp_idx + 1))

    if (( exp_num < RESUME_FROM )); then
      log_info "skip    #${exp_num} ${label} (RESUME_FROM=${RESUME_FROM})"
      continue
    fi

    log_file="${LOG_ROOT}/${label}.log"
    port="$((PORT_BASE + exp_idx))"

    log_info "launch  gpu=${GPUS[$g]}  port=${port}  label=${label}"
    log_info "        config=${cfg}"
    log_info "        log=${log_file}"

    CUDA_VISIBLE_DEVICES="${GPUS[$g]}" \
    MASTER_PORT="$port" \
    NPROC_PER_NODE=1 \
    CONFIG="${CONFIG_DIR}/${cfg}" \
    bash run/train_pgo_single.sh >"$log_file" 2>&1 &

    pids+=("$!")
  done

  # ── wait for all in this batch ──
  if [[ ${#pids[@]} -gt 0 ]]; then
    log_info "waiting for ${#pids[@]} process(es) in batch $((batch + 1))..."
    failed=0
    for pid in "${pids[@]}"; do
      if wait "$pid" 2>/dev/null; then
        :
      else
        log_err "pid ${pid} exited non-zero"
        failed=$((failed + 1))
      fi
    done

    if (( failed > 0 )); then
      log_err "${failed}/${#pids[@]} experiment(s) failed in batch $((batch + 1))"
    else
      log_info "batch $((batch + 1)) complete (${#pids[@]} experiments)"
    fi
  fi

  BATCH_END=$(date +%s)
  BATCH_ELAPSED=$(( (BATCH_END - BATCH_START) / 60 ))
  log_info "Batch $((batch + 1)) elapsed: ${BATCH_ELAPSED} min"
done

OVERALL_END=$(date +%s)
OVERALL_ELAPSED=$(( (OVERALL_END - OVERALL_START) / 60 ))
log_info "══════════════════════════════════════════"
log_info "All ${TOTAL} experiments complete in ${OVERALL_ELAPSED} min"
log_info "Log directory: ${LOG_ROOT}"

# ── quick summary ───────────────────────────────────────────────────────
echo ""
echo "── Quick Results Summary ──"
for ((i=0; i<TOTAL; i++)); do
  IFS='|' read -r cfg label section <<< "${MANIFEST[i]}"
  log_file="${LOG_ROOT}/${label}.log"
  if [[ -f "$log_file" ]]; then
    best=$(grep -oP 'best epoch [0-9]+ with [0-9.]+' "$log_file" 2>/dev/null | tail -1 || true)
    if [[ -n "$best" ]]; then
      printf "  %02d  %-40s  %s\n" $((i + 1)) "$label" "$best"
    else
      printf "  %02d  %-40s  (still running or no eval yet)\n" $((i + 1)) "$label"
    fi
  else
    printf "  %02d  %-40s  (log missing)\n" $((i + 1)) "$label"
  fi
done
