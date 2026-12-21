#!/usr/bin/env bash
# Train and evaluate MLP, GRU, and LSTM baseline policies and write a summary.
# Usage: bash scripts/sweep_arch.sh [extra args]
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

exec "$PYTHON_CMD" src/sweep_arch.py "$@"
