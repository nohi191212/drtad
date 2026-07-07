#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$PWD/data/.cache/huggingface}"
export HF_HOME="${HF_HOME:-$PWD/data/.cache/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/data/.cache/matplotlib}"

CONFIG="${CONFIG:-configs/temp/pgo/extract_pgo30_missing_mae_vit_b.yaml}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/HithinkOmniSSD/user_workspace/caisihang/miniforge3/envs/tadlib/bin/python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES

"$PYTHON_BIN" -m torch.distributed.run \
  --nnodes=1 \
  --nproc_per_node="$NPROC_PER_NODE" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" \
  --master_port="${MASTER_PORT:-45673}" \
  feature/extract_mae_feature.py \
  --config "$CONFIG"
