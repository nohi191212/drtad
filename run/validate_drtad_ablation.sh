#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export EXPERIMENT_GROUP="${EXPERIMENT_GROUP:-ablation}"
exec bash run/validate_drtad.sh "$@"
