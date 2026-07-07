#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

WAIT_PID="${WAIT_PID:?WAIT_PID is required}"
CONFIG="${CONFIG:?CONFIG is required}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
POLL_SECONDS="${POLL_SECONDS:-60}"
LOG_DIR="${LOG_DIR:-logs/pgo_queue}"
mkdir -p "$LOG_DIR"

stem="$(basename "${CONFIG%.yaml}")"
queue_log="${LOG_DIR}/${stem}.queue.log"

{
  echo "[queue] waiting for pid=${WAIT_PID} before launching ${CONFIG} on gpu=${CUDA_VISIBLE_DEVICES}"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep "$POLL_SECONDS"
  done
  echo "[queue] pid=${WAIT_PID} finished, launching ${CONFIG}"
  CONFIG="$CONFIG" CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" NPROC_PER_NODE="$NPROC_PER_NODE" \
    bash run/train_pgo_single.sh
} >>"$queue_log" 2>&1
