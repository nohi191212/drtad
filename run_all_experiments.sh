#!/usr/bin/env bash
#
# run_all_experiments.sh
# Master script: train → test → aggregate all 20 DRTAD PGO experiments.
#
# Usage:
#   bash run_all_experiments.sh              # 4-GPU full run
#   bash run_all_experiments.sh --dry-run    # print schedule only
#   bash run_all_experiments.sh --resume 5   # skip first 4 experiments
#
# Output:
#   logs/pgo_streamlined/run_<timestamp>/
#     ├── results_summary.json / .csv / .md
#     └── plots/
#
# Estimated wall time: ~10h (5 batches × ~2h on 4× A800)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ── fixed paths ─────────────────────────────────────────────────────────
PYTHON_BIN="${PYTHON_BIN:-/mnt/HithinkOmniSSD/user_workspace/caisihang/miniforge3/envs/tadlib/bin/python}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_GPUS=${#GPUS[@]}
CONFIG_DIR="${CONFIG_DIR:-configs/temp/pgo/reeval_norm_ema098}"
EXPS_ROOT="${EXPS_ROOT:-exps/pgo_reeval_norm_ema098}"
RUN_LEGACY_METRIC_EXTRACTION="${RUN_LEGACY_METRIC_EXTRACTION:-0}"
ALLOW_FAILURES="${ALLOW_FAILURES:-0}"
ONLY_BATCH="${ONLY_BATCH:-}"
export PYTHON_BIN

# ── CLI args ────────────────────────────────────────────────────────────
DRY_RUN=0
RESUME_FROM=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --resume)  RESUME_FROM="$2"; shift 2 ;;
    --only-batch) ONLY_BATCH="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# ── run timestamp ───────────────────────────────────────────────────────
RUN_TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="logs/pgo_streamlined/run_${RUN_TS}"
mkdir -p "$RUN_DIR"

# Write metadata
cat > "$RUN_DIR/run_info.txt" << EOF
run_ts: ${RUN_TS}
gpus: ${GPU_IDS}
num_gpus: ${NUM_GPUS}
resume_from: ${RESUME_FROM}
dry_run: ${DRY_RUN}
only_batch: ${ONLY_BATCH:-all}
script_dir: ${SCRIPT_DIR}
python: ${PYTHON_BIN}
config_dir: ${CONFIG_DIR}
exps_root: ${EXPS_ROOT}
run_legacy_metric_extraction: ${RUN_LEGACY_METRIC_EXTRACTION}
allow_failures: ${ALLOW_FAILURES}
EOF

log_info()  { echo "[master] $(date '+%H:%M:%S') $*" | tee -a "$RUN_DIR/master.log"; }
log_err()   { echo "[master] $(date '+%H:%M:%S') ERROR: $*" | tee -a "$RUN_DIR/master.log" >&2; }
log_phase() { echo ""; echo "══════════════════════════════════════════════" | tee -a "$RUN_DIR/master.log"; echo "[master] $(date '+%H:%M:%S') === $* ===" | tee -a "$RUN_DIR/master.log"; echo "══════════════════════════════════════════════" | tee -a "$RUN_DIR/master.log"; }

# ── manifest ────────────────────────────────────────────────────────────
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
NUM_BATCHES=$(( (TOTAL + NUM_GPUS - 1) / NUM_GPUS ))
BATCH_FIRST=0
BATCH_LAST=$((NUM_BATCHES - 1))

if [[ -n "$ONLY_BATCH" ]]; then
  if ! [[ "$ONLY_BATCH" =~ ^[0-9]+$ ]] || (( ONLY_BATCH < 1 || ONLY_BATCH > NUM_BATCHES )); then
    echo "Invalid --only-batch value: ${ONLY_BATCH}. Expected 1..${NUM_BATCHES}." >&2
    exit 1
  fi
  BATCH_FIRST=$((ONLY_BATCH - 1))
  BATCH_LAST=$((ONLY_BATCH - 1))
fi

find_best_ckpt() {
  local ckpt_dir="$1"
  find "$ckpt_dir" -maxdepth 1 -name 'epoch_*.pth' -print 2>/dev/null \
    | awk -F'_' '{score=$NF; sub(/\.pth$/, "", score); print score "\t" $0}' \
    | sort -k1,1gr \
    | head -n 1 \
    | cut -f2-
}

###############################################################################
# Phase 1: Training
###############################################################################
run_training() {
  log_phase "Phase 1: Training (${TOTAL} experiments, ${NUM_GPUS} GPUs, max 10 epochs)"

  local TRAIN_LOG_DIR="logs/pgo_streamlined/train_${RUN_TS}"
  mkdir -p "$TRAIN_LOG_DIR"

  # Export training params (overridable, but we want full 10-epoch training)
  export MAX_EPOCH="${MAX_EPOCH:-10}"
  export EVAL_START_EPOCH="${EVAL_START_EPOCH:-5}"

  log_info "MAX_EPOCH=${MAX_EPOCH}  EVAL_START_EPOCH=${EVAL_START_EPOCH}"
  log_info "CONFIG_DIR=${CONFIG_DIR}  EXPS_ROOT=${EXPS_ROOT}"
  log_info "BATCH_RANGE=$((BATCH_FIRST + 1))-$((BATCH_LAST + 1))/${NUM_BATCHES}"
  log_info "Train log dir: ${TRAIN_LOG_DIR}"

  local PORT_BASE=47000

  # Print schedule
  for ((batch=BATCH_FIRST; batch<=BATCH_LAST; batch++)); do
    echo "── Batch $((batch + 1))/${NUM_BATCHES} ──"
    for ((g=0; g<NUM_GPUS; g++)); do
      local idx=$((batch * NUM_GPUS + g))
      if (( idx < TOTAL )); then
        IFS='|' read -r cfg label section <<< "${MANIFEST[idx]}"
        printf "  GPU %-4s  %-45s  [%s]\n" "${GPUS[$g]}:" "$label" "$cfg"
      fi
    done
    echo ""
  done

  if [[ "$DRY_RUN" == "1" ]]; then
    log_info "Dry run complete (training schedule above)."
    return 0
  fi

  local OVERALL_START=$(date +%s)

  for ((batch=BATCH_FIRST; batch<=BATCH_LAST; batch++)); do
    local BATCH_START=$(date +%s)
    log_info "═══ Training Batch $((batch + 1))/${NUM_BATCHES} ═══"

    local pids=()
    for ((g=0; g<NUM_GPUS; g++)); do
      local idx=$((batch * NUM_GPUS + g))
      if (( idx >= TOTAL )); then break; fi

      IFS='|' read -r cfg label section <<< "${MANIFEST[idx]}"
      local exp_num=$((idx + 1))

      if (( exp_num < RESUME_FROM )); then
        log_info "skip  #${exp_num} ${label} (RESUME_FROM=${RESUME_FROM})"
        continue
      fi

      local log_file="${TRAIN_LOG_DIR}/${label}.log"
      local port="$((PORT_BASE + idx))"

      log_info "train gpu=${GPUS[$g]}  port=${port}  exp=${label}  cfg=${cfg}"

      CUDA_VISIBLE_DEVICES="${GPUS[$g]}" \
      MASTER_PORT="$port" \
      NPROC_PER_NODE=1 \
      CONFIG="${CONFIG_DIR}/${cfg}" \
      bash run/train_pgo_single.sh >"$log_file" 2>&1 &

      pids+=("$!")
    done

    if [[ ${#pids[@]} -gt 0 ]]; then
      log_info "waiting for ${#pids[@]} process(es)..."
      local failed=0
      for pid in "${pids[@]}"; do
        if wait "$pid" 2>/dev/null; then :; else
          log_err "pid ${pid} exited non-zero"
          failed=$((failed + 1))
        fi
      done
      if (( failed > 0 )); then
        log_err "${failed}/${#pids[@]} experiment(s) failed in batch $((batch + 1))"
        if [[ "$ALLOW_FAILURES" != "1" ]]; then
          return 1
        fi
      else
        log_info "batch $((batch + 1)) complete (${#pids[@]} experiments)"
      fi
    fi

    local BATCH_END=$(date +%s)
    log_info "Batch $((batch + 1)) elapsed: $(( (BATCH_END - BATCH_START) / 60 )) min"
  done

  local OVERALL_END=$(date +%s)
  log_info "Training finished in $(( (OVERALL_END - OVERALL_START) / 60 )) min"

  # Quick summary
  echo "" | tee -a "$RUN_DIR/master.log"
  log_info "── Training Quick Summary ──"
  local summary_first=$((BATCH_FIRST * NUM_GPUS))
  local summary_last=$(((BATCH_LAST + 1) * NUM_GPUS - 1))
  if (( summary_last >= TOTAL )); then summary_last=$((TOTAL - 1)); fi
  for ((i=summary_first; i<=summary_last; i++)); do
    IFS='|' read -r cfg label section <<< "${MANIFEST[i]}"
    local log_file="${TRAIN_LOG_DIR}/${label}.log"
    if [[ -f "$log_file" ]]; then
      local best
      best=$(grep -oP 'best epoch [0-9]+ with [0-9.]+' "$log_file" 2>/dev/null | tail -1 || true)
      if [[ -n "$best" ]]; then
        log_info "$(printf '%02d' $((i+1)))  ${label}  ${best}"
      elif grep -q "ERROR\|Traceback" "$log_file" 2>/dev/null; then
        log_err "$(printf '%02d' $((i+1)))  ${label}  FAILED"
      else
        log_info "$(printf '%02d' $((i+1)))  ${label}  (incomplete)"
      fi
    else
      log_info "$(printf '%02d' $((i+1)))  ${label}  (log missing)"
    fi
  done
}

###############################################################################
# Phase 2: Testing (load best checkpoint, run inference + eval)
###############################################################################
run_testing() {
  log_phase "Phase 2: Testing (load best checkpoint for each experiment)"

  local TEST_LOG_DIR="logs/pgo_streamlined/test_${RUN_TS}"
  mkdir -p "$TEST_LOG_DIR"
  log_info "Test log dir: ${TEST_LOG_DIR}"

  if [[ "$DRY_RUN" == "1" ]]; then
    log_info "Dry run: skipping testing."
    return 0
  fi

  local OVERALL_START=$(date +%s)

  for ((batch=BATCH_FIRST; batch<=BATCH_LAST; batch++)); do
    local BATCH_START=$(date +%s)
    log_info "═══ Test Batch $((batch + 1))/${NUM_BATCHES} ═══"

    local pids=()
    for ((g=0; g<NUM_GPUS; g++)); do
      local idx=$((batch * NUM_GPUS + g))
      if (( idx >= TOTAL )); then break; fi

      IFS='|' read -r cfg label section <<< "${MANIFEST[idx]}"
      local exp_num=$((idx + 1))
      local work_dir="${cfg%.yaml}"

      if (( exp_num < RESUME_FROM )); then
        continue
      fi

      # Find best checkpoint by the mAP score encoded in epoch_<N>_<mAP>.pth.
      local ckpt=""
      if [[ -d "${EXPS_ROOT}/${work_dir}/checkpoint" ]]; then
        ckpt="$(find_best_ckpt "${EXPS_ROOT}/${work_dir}/checkpoint")"
      fi

      if [[ -z "$ckpt" ]]; then
        log_err "${label}: no checkpoint found, skipping test"
        continue
      fi

      local log_file="${TEST_LOG_DIR}/test_${label}.log"
      local port="$((47100 + idx))"

      log_info "test  gpu=${GPUS[$g]}  exp=${label}  ckpt=$(basename "$ckpt")"

      CUDA_VISIBLE_DEVICES="${GPUS[$g]}" \
      MASTER_PORT="$port" \
      NPROC_PER_NODE=1 \
      CONFIG="${CONFIG_DIR}/${cfg}" \
      CKPT="$ckpt" \
      bash run/test_pgo_single.sh >"$log_file" 2>&1 &

      pids+=("$!")
    done

    if [[ ${#pids[@]} -gt 0 ]]; then
      log_info "waiting for ${#pids[@]} process(es)..."
      local failed=0
      for pid in "${pids[@]}"; do
        if wait "$pid" 2>/dev/null; then :; else
          log_err "pid ${pid} failed"
          failed=$((failed + 1))
        fi
      done
      if (( failed > 0 )); then
        log_err "${failed}/${#pids[@]} test process(es) failed in batch $((batch + 1))"
        if [[ "$ALLOW_FAILURES" != "1" ]]; then
          return 1
        fi
      fi
    fi

    local BATCH_END=$(date +%s)
    log_info "Test batch $((batch + 1)) elapsed: $(( (BATCH_END - BATCH_START) / 60 )) min"
  done

  local OVERALL_END=$(date +%s)
  log_info "Testing finished in $(( (OVERALL_END - OVERALL_START) / 60 )) min"
}

###############################################################################
# Phase 3: Extract metrics from logs
###############################################################################
extract_metrics() {
  log_phase "Phase 3: Extracting metrics from training/test logs"

  if [[ "$DRY_RUN" == "1" ]]; then
    log_info "Dry run: skipping metric extraction."
    return 0
  fi

  if [[ "$RUN_LEGACY_METRIC_EXTRACTION" != "1" ]]; then
    log_info "Skipping legacy metric extraction. tadlib/core/test_engine.py writes mAP into result_detection.json after testing."
    return 0
  fi

  "$PYTHON_BIN" tools/extract_metrics_from_logs.py 2>&1 | tee -a "$RUN_DIR/master.log"
}

###############################################################################
# Phase 4: Aggregate results
###############################################################################
aggregate_results() {
  log_phase "Phase 4: Aggregating results & generating tables"

  if [[ "$DRY_RUN" == "1" ]]; then
    log_info "Dry run: skipping aggregation."
    return 0
  fi

  local AGG_DIR="$RUN_DIR"
  mkdir -p "$AGG_DIR"

  "$PYTHON_BIN" tools/aggregate_results.py \
    --exps-root "$EXPS_ROOT" \
    --output-dir "$AGG_DIR" \
    --plot \
    2>&1 | tee -a "$RUN_DIR/master.log"

  log_info "Results written to: ${AGG_DIR}/"
  if [[ -f "$AGG_DIR/results_summary.md" ]]; then
    echo "" | tee -a "$RUN_DIR/master.log"
    log_info "── Final Results ──"
    cat "$AGG_DIR/results_summary.md" | tee -a "$RUN_DIR/master.log"
  fi
}

###############################################################################
# Main
###############################################################################
main() {
  echo ""
  echo "╔══════════════════════════════════════════════════════════════╗"
  echo "║   DRTAD PGO Full Experiment Pipeline                        ║"
  echo "║   Experiments: ${TOTAL}   GPUs: ${NUM_GPUS}                            ║"
  echo "║   Run dir: ${RUN_DIR}  ║"
  echo "╚══════════════════════════════════════════════════════════════╝"
  echo ""
  log_info "Pipeline started at $(date)"

  local PIPELINE_START=$(date +%s)

  # Phase 1
  local T1=$(date +%s)
  run_training
  local T2=$(date +%s)
  log_info "Phase 1 took $(( (T2 - T1) / 60 )) min"

  # Phase 2
  local T3=$(date +%s)
  run_testing
  local T4=$(date +%s)
  log_info "Phase 2 took $(( (T4 - T3) / 60 )) min"

  # Phase 3
  extract_metrics

  # Phase 4
  aggregate_results

  local PIPELINE_END=$(date +%s)
  log_info ""
  log_info "╔══════════════════════════════════════════════════════════════╗"
  log_info "║   Pipeline complete!                                        ║"
  log_info "║   Total wall time: $(( (PIPELINE_END - PIPELINE_START) / 60 )) min                                  ║"
  log_info "║   Results: ${RUN_DIR}/                                      ║"
  log_info "╚══════════════════════════════════════════════════════════════╝"

  # Send notification if wechat key is available
  if command -v notify-send &>/dev/null; then
    notify-send "DRTAD Experiments Done" "All 20 experiments complete in $(( (PIPELINE_END - PIPELINE_START) / 60 )) min" 2>/dev/null || true
  fi
}

main "$@"
