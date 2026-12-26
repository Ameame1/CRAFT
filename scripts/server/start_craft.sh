#!/bin/bash
# ========================================
# Start CRAFT Inference Server
# ========================================

set -e

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Set environment variables
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0

source "$PROJECT_ROOT/scripts/python_env.sh"

# Use cfg/server.yaml unless explicitly overridden.
args=(src/craft/server.py)
[[ -z "${PORT:-}" ]] || args+=(--port "$PORT")
[[ -z "${CUDA_DEVICES:-}" ]] || args+=(--cuda-devices "$CUDA_DEVICES")
[[ -z "${MODEL:-}" ]] || args+=(--model "$MODEL")

cd "$PROJECT_ROOT"
exec "$PYTHON" "${args[@]}"
