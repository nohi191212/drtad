#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_IDS="${GPU_IDS:-0}"
EXPERIMENT_GROUP="${EXPERIMENT_GROUP:-all}"
CONFIG_DIR="${CONFIG_DIR:-configs/temp/pgo/reeval_norm}"
CKPT_ROOT="${CKPT_ROOT:-exps/pgo}"
LOG_ROOT="${LOG_ROOT:-logs/drtad_validation/${EXPERIMENT_GROUP}_$(date +%Y%m%d_%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/HithinkOmniSSD/user_workspace/caisihang/miniforge3/envs/tadlib/bin/python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
ONLY="${ONLY:-}"
DRY_RUN="${DRY_RUN:-0}"
ALLOW_MISSING="${ALLOW_MISSING:-0}"
FAIL_FAST="${FAIL_FAST:-0}"
PORT_BASE="${PORT_BASE:-}"

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
if [[ "${#GPUS[@]}" -eq 0 || -z "${GPU_IDS//,/}" ]]; then
  echo "[validate_drtad] GPU_IDS is empty" >&2
  exit 1
fi

if [[ -z "$PORT_BASE" ]]; then
  if [[ "${GPUS[0]}" =~ ^[0-9]+$ ]]; then
    PORT_BASE="$((49200 + GPUS[0] * 100))"
  else
    PORT_BASE=49200
  fi
fi

log_info() { echo "[validate_drtad] $(date '+%H:%M:%S') $*" >&2; }
log_err()  { echo "[validate_drtad] $(date '+%H:%M:%S') ERROR: $*" >&2; }

usage() {
  cat <<'EOF'
Validate DRTAD/GDTAD PGO experiments without running plain ActionFormer baselines.

Environment:
  GPU_IDS=0,1                  Comma-separated GPU ids. Default: 0
  EXPERIMENT_GROUP=all          main, main_with_difficulty, ablation, or all
  CONFIG_DIR=...                Validation configs. Default: configs/temp/pgo/reeval_norm
  CKPT_ROOT=...                 Checkpoint source root. Default: exps/pgo
  LOG_ROOT=...                  Log output directory
  ONLY=1,3,M01_DRTAD_src_b2     Optional comma filter by group index, label, or config stem
  DRY_RUN=1                     Print schedule and preflight checks only
  ALLOW_MISSING=1               Skip missing configs/checkpoints instead of failing
  FAIL_FAST=1                   Stop after the first failed validation job

Examples:
  GPU_IDS=0,1 bash run/validate_drtad_main.sh
  GPU_IDS=0,1 bash run/validate_drtad_ablation.sh
  DRY_RUN=1 EXPERIMENT_GROUP=all bash run/validate_drtad.sh
  CONFIG_DIR=configs/temp/pgo/generated CKPT_ROOT=exps/pgo bash run/validate_drtad_main.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

declare -a MAIN_MANIFEST=(
  "gdtad_actionformer_pgo_sample30_source_b2|M01_DRTAD_src_b2|main"
  "gdtad_actionformer_pgo_sample30_source_filtered|M02_DRTAD_src_filtered|main"
  "gdtad_actionformer_pgo_sample30_source_other|M03_DRTAD_src_other|main"
  "gdtad_actionformer_pgo_sample30_source_discarded|M04_DRTAD_src_discarded|main"
)

declare -a DIFFICULTY_MANIFEST=(
  "gdtad_actionformer_pgo_sample30_difficulty_hard|M05_DRTAD_diff_hard|main_difficulty"
  "gdtad_actionformer_pgo_sample30_difficulty_easy|M06_DRTAD_diff_easy|main_difficulty"
)

declare -a ABLATION_MANIFEST=(
  "gdtad_actionformer_pgo_sample30_source_b2|A00_DRTAD_full_src_b2|ablation_ref"
  "gdtad_actionformer_no_align_pgo_sample30_source_b2|A01_no_align|ablation"
  "gdtad_actionformer_no_aug_pgo_sample30_source_b2|A02_no_aug|ablation"
  "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2|A03_no_basis_reg|ablation"
  "gdtad_actionformer_no_dad_pgo_sample30_source_b2|A04_no_dad|ablation"
  "gdtad_actionformer_bases8_pgo_sample30_source_b2|A05_bases8|ablation"
  "gdtad_actionformer_domw1_pgo_sample30_source_b2|A06_domw1|ablation"
)

declare -a ABLATION_VARIANT_MANIFEST=(
  "gdtad_actionformer_no_align_pgo_sample30_source_b2|A01_no_align|ablation"
  "gdtad_actionformer_no_aug_pgo_sample30_source_b2|A02_no_aug|ablation"
  "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2|A03_no_basis_reg|ablation"
  "gdtad_actionformer_no_dad_pgo_sample30_source_b2|A04_no_dad|ablation"
  "gdtad_actionformer_bases8_pgo_sample30_source_b2|A05_bases8|ablation"
  "gdtad_actionformer_domw1_pgo_sample30_source_b2|A06_domw1|ablation"
)

declare -a MANIFEST=()
case "$EXPERIMENT_GROUP" in
  main)
    MANIFEST=("${MAIN_MANIFEST[@]}")
    ;;
  main_with_difficulty)
    MANIFEST=("${MAIN_MANIFEST[@]}" "${DIFFICULTY_MANIFEST[@]}")
    ;;
  ablation)
    MANIFEST=("${ABLATION_MANIFEST[@]}")
    ;;
  all)
    MANIFEST=("${MAIN_MANIFEST[@]}" "${ABLATION_VARIANT_MANIFEST[@]}")
    ;;
  *)
    log_err "Unknown EXPERIMENT_GROUP: $EXPERIMENT_GROUP"
    usage
    exit 1
    ;;
esac

matches_only() {
  local idx="$1"
  local stem="$2"
  local label="$3"
  local token

  if [[ -z "$ONLY" ]]; then
    return 0
  fi

  IFS=',' read -r -a ONLY_TOKENS <<< "$ONLY"
  for token in "${ONLY_TOKENS[@]}"; do
    token="${token//[[:space:]]/}"
    if [[ -z "$token" ]]; then
      continue
    fi
    if [[ "$token" == "$idx" || "$token" == "$stem" || "$token" == "$label" ]]; then
      return 0
    fi
  done
  return 1
}

find_best_ckpt() {
  local ckpt_dir="$1"

  find "$ckpt_dir" -maxdepth 1 -type f -name 'epoch_*.pth' -print 2>/dev/null \
    | awk -F'_' '{
        score=$NF
        sub(/\.pth$/, "", score)
        epoch=$(NF-1)
        if (epoch !~ /^[0-9]+$/) {
          epoch=0
        }
        if (score !~ /^[0-9.]+$/) {
          score=0
        }
        print score "\t" epoch "\t" $0
      }' \
    | sort -k1,1gr -k2,2nr \
    | head -n 1 \
    | cut -f3-
}

declare -a JOBS=()
skipped=0

mkdir -p "$LOG_ROOT"

for idx in "${!MANIFEST[@]}"; do
  IFS='|' read -r stem label section <<< "${MANIFEST[$idx]}"
  display_idx="$((idx + 1))"

  if ! matches_only "$display_idx" "$stem" "$label"; then
    continue
  fi

  if [[ "$stem" != gdtad_actionformer* ]]; then
    log_err "Refusing non-DRTAD experiment entry: $stem"
    exit 1
  fi

  config="${CONFIG_DIR}/${stem}.yaml"
  ckpt_dir="${CKPT_ROOT}/${stem}/checkpoint"
  ckpt=""

  if [[ ! -f "$config" ]]; then
    if [[ "$ALLOW_MISSING" == "1" ]]; then
      log_err "skip ${label}: config not found: ${config}"
      skipped=$((skipped + 1))
      continue
    fi
    log_err "${label}: config not found: ${config}"
    exit 1
  fi

  if [[ -d "$ckpt_dir" ]]; then
    ckpt="$(find_best_ckpt "$ckpt_dir")"
  fi

  if [[ -z "$ckpt" ]]; then
    if [[ "$ALLOW_MISSING" == "1" ]]; then
      log_err "skip ${label}: no checkpoint found in ${ckpt_dir}"
      skipped=$((skipped + 1))
      continue
    fi
    log_err "${label}: no checkpoint found in ${ckpt_dir}"
    exit 1
  fi

  JOBS+=("${stem}|${label}|${section}|${config}|${ckpt}")
done

if [[ "${#JOBS[@]}" -eq 0 ]]; then
  log_err "No validation jobs selected for EXPERIMENT_GROUP=${EXPERIMENT_GROUP}"
  exit 1
fi

{
  printf "idx\tlabel\tsection\tstem\tconfig\tckpt\n"
  for idx in "${!JOBS[@]}"; do
    IFS='|' read -r stem label section config ckpt <<< "${JOBS[$idx]}"
    printf "%02d\t%s\t%s\t%s\t%s\t%s\n" "$((idx + 1))" "$label" "$section" "$stem" "$config" "$ckpt"
  done
} > "${LOG_ROOT}/validation_manifest.tsv"

log_info "Group: ${EXPERIMENT_GROUP}"
log_info "Configs: ${CONFIG_DIR}"
log_info "Checkpoints: ${CKPT_ROOT}"
log_info "Logs: ${LOG_ROOT}"
log_info "Selected jobs: ${#JOBS[@]} skipped: ${skipped} GPUs: ${GPU_IDS}"

echo ""
echo "DRTAD validation schedule"
echo "  group: ${EXPERIMENT_GROUP}"
echo "  configs: ${CONFIG_DIR}"
echo "  checkpoints: ${CKPT_ROOT}"
echo "  logs: ${LOG_ROOT}"
echo ""
for idx in "${!JOBS[@]}"; do
  IFS='|' read -r stem label section config ckpt <<< "${JOBS[$idx]}"
  printf "  %02d  %-28s  %-16s  %s\n" "$((idx + 1))" "$label" "$section" "$(basename "$ckpt")"
done
echo ""

if [[ "$DRY_RUN" == "1" ]]; then
  log_info "Dry run complete. Set DRY_RUN=0 to execute."
  exit 0
fi

failed=0
job_count="${#JOBS[@]}"
gpu_count="${#GPUS[@]}"

for ((batch_start=0; batch_start<job_count; batch_start+=gpu_count)); do
  declare -a pids=()
  declare -a labels=()

  for gpu_idx in "${!GPUS[@]}"; do
    job_idx="$((batch_start + gpu_idx))"
    if (( job_idx >= job_count )); then
      break
    fi

    IFS='|' read -r stem label section config ckpt <<< "${JOBS[$job_idx]}"
    gpu="${GPUS[$gpu_idx]}"
    port="$((PORT_BASE + job_idx))"
    log_file="${LOG_ROOT}/${label}.log"

    log_info "launch gpu=${gpu} port=${port} label=${label}"
    log_info "       config=${config}"
    log_info "       ckpt=${ckpt}"

    CUDA_VISIBLE_DEVICES="$gpu" \
    MASTER_PORT="$port" \
    NPROC_PER_NODE="$NPROC_PER_NODE" \
    PYTHON_BIN="$PYTHON_BIN" \
    CONFIG="$config" \
    CKPT="$ckpt" \
    bash run/test_pgo_single.sh >"$log_file" 2>&1 &

    pids+=("$!")
    labels+=("$label")
  done

  for pid_idx in "${!pids[@]}"; do
    if wait "${pids[$pid_idx]}"; then
      log_info "done ${labels[$pid_idx]}"
    else
      log_err "failed ${labels[$pid_idx]} pid=${pids[$pid_idx]}"
      failed=$((failed + 1))
      if [[ "$FAIL_FAST" == "1" ]]; then
        exit 1
      fi
    fi
  done
done

if (( failed > 0 )); then
  log_err "Validation finished with ${failed} failed job(s). Logs: ${LOG_ROOT}"
  exit 1
fi

log_info "Validation complete. Logs: ${LOG_ROOT}"
