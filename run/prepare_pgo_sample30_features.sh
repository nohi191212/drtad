#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/mnt/HithinkOmniSSD/user_workspace/caisihang/miniforge3/envs/tadlib/bin/python}"
MODE="${1:-all}"

ANNO="${ANNO:-data/pgo_sample30/annotations/pgo_sample30.json}"
VIDEOS="${VIDEOS:-data/pgo_sample30/videos.txt}"
OLD_FEATURE_DIR="${OLD_FEATURE_DIR:-data/pgo_sample30/mae_features_vit_b}"
FEATURE_DIR="${FEATURE_DIR:-data/pgo_sample30/mae_features_vit_b_fullid}"
MISSING_VIDEOS="${MISSING_VIDEOS:-data/pgo_sample30/videos_missing_anno_features.txt}"

export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$PWD/data/.cache/huggingface}"
export HF_HOME="${HF_HOME:-$PWD/data/.cache/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/data/.cache/matplotlib}"

usage() {
  cat <<'USAGE'
Usage:
  bash run/prepare_pgo_sample30_features.sh [all|recover|missing-list|extract-missing|verify]

Modes:
  all              Recover old truncated-name features, write the missing list,
                   extract missing annotation features, then verify coverage.
  recover          Only create full-id symlinks from the old feature directory.
  missing-list     Only validate current coverage and write the missing video list.
  extract-missing  Only run VideoMAE extraction for the missing video list.
  verify           Only validate feature coverage and feature dimensionality.

Useful environment overrides:
  CUDA_VISIBLE_DEVICES=0,1,2,3
  NPROC_PER_NODE=4
  PYTHON_BIN=/path/to/python
  OLD_FEATURE_DIR=data/pgo_sample30/mae_features_vit_b
  FEATURE_DIR=data/pgo_sample30/mae_features_vit_b_fullid
USAGE
}

recover_features() {
  echo "[prepare] Recovering full-id feature names from: ${OLD_FEATURE_DIR}"
  "$PYTHON_BIN" tools/recover_pgo_fullid_features.py \
    --anno "$ANNO" \
    --old-dir "$OLD_FEATURE_DIR" \
    --new-dir "$FEATURE_DIR" \
    --mode symlink
}

write_missing_list() {
  echo "[prepare] Writing missing annotation feature list: ${MISSING_VIDEOS}"
  set +e
  "$PYTHON_BIN" tools/validate_pgo_features.py \
    --anno "$ANNO" \
    --feature-dir "$FEATURE_DIR" \
    --videos "$VIDEOS" \
    --write-missing-videos "$MISSING_VIDEOS"
  local status=$?
  set -e
  if [[ ! -f "$MISSING_VIDEOS" ]]; then
    echo "[prepare] Missing list was not created: ${MISSING_VIDEOS}" >&2
    exit 2
  fi
  local missing_count
  missing_count="$(wc -l < "$MISSING_VIDEOS")"
  echo "[prepare] Missing annotation features listed: ${missing_count}"
  return "$status"
}

extract_missing() {
  if [[ ! -f "$MISSING_VIDEOS" ]]; then
    echo "[prepare] Missing list does not exist; generating it first."
    write_missing_list || true
  fi

  local missing_count
  missing_count="$(wc -l < "$MISSING_VIDEOS")"
  if [[ "$missing_count" == "0" ]]; then
    echo "[prepare] No missing annotation features. Skipping extraction."
    return 0
  fi

  echo "[prepare] Extracting ${missing_count} missing annotation features."
  echo "[prepare] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
  echo "[prepare] NPROC_PER_NODE=${NPROC_PER_NODE:-4}"
  bash run/extract_pgo_missing_mae_features.sh
}

verify_features() {
  echo "[prepare] Verifying feature coverage in: ${FEATURE_DIR}"
  "$PYTHON_BIN" tools/validate_pgo_features.py \
    --anno "$ANNO" \
    --feature-dir "$FEATURE_DIR" \
    --videos "$VIDEOS"
}

case "$MODE" in
  all)
    recover_features
    write_missing_list || true
    extract_missing
    verify_features
    ;;
  recover)
    recover_features
    ;;
  missing-list)
    write_missing_list || true
    ;;
  extract-missing)
    extract_missing
    ;;
  verify)
    verify_features
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage
    echo "[prepare] Unknown mode: ${MODE}" >&2
    exit 2
    ;;
esac

