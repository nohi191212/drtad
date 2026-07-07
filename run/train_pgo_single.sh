#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$PWD/data/.cache/huggingface}"
export HF_HOME="${HF_HOME:-$PWD/data/.cache/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/data/.cache/matplotlib}"

CONFIG="${CONFIG:-configs/temp/pgo/actionformer_pgo_sample30.yaml}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/HithinkOmniSSD/user_workspace/caisihang/miniforge3/envs/tadlib/bin/python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
FIRST_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
if [[ "$FIRST_GPU" =~ ^[0-9]+$ ]]; then
  DEFAULT_MASTER_PORT="$((45670 + FIRST_GPU))"
else
  DEFAULT_MASTER_PORT=45670
fi
MASTER_PORT="${MASTER_PORT:-$DEFAULT_MASTER_PORT}"

if [[ "$NPROC_PER_NODE" == "1" ]]; then
  export RANK=0
  export WORLD_SIZE=1
  export LOCAL_RANK=0
  exec "$PYTHON_BIN" tadlib/train.py --config "$CONFIG"
fi

exec "$PYTHON_BIN" -m torch.distributed.run \
  --nnodes=1 \
  --nproc_per_node="$NPROC_PER_NODE" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" \
  --master_port="$MASTER_PORT" \
  tadlib/train.py \
  --config "$CONFIG"
