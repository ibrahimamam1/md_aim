#!/usr/bin/env bash
# Run a rendered SUMO-GUI episode with a trained checkpoint.
# Usage: bash scripts/visualize_model.sh <checkpoint.zip> --arch <mlp|gru|lstm> [extra args]
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="${PWD}:/home/rgb/flow:${PYTHONPATH:-}"
export PATH="/home/rgb/miniconda3/envs/flow/bin:${PATH}"

if [ -x "/home/rgb/miniconda3/envs/flow/bin/python" ]; then
    PYTHON_CMD="/home/rgb/miniconda3/envs/flow/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
else
    PYTHON_CMD="python"
fi

if [ "$#" -lt 1 ]; then
    echo "Usage: bash scripts/visualize_model.sh <checkpoint.zip> --arch <mlp|gru|lstm> [extra args]" >&2
    exit 2
fi

CHECKPOINT="$1"
shift

exec "$PYTHON_CMD" src/eval/visualize_model.py --checkpoint "$CHECKPOINT" "$@"
