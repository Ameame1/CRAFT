#!/usr/bin/env bash
# Example: ./scripts/eval/eval.sh --dataset musique --version v2 --runs 10
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

source "$PROJECT_ROOT/scripts/python_env.sh"
args=(src/craft/run_eval.py)
[[ -z "${DATASET:-}" ]] || args+=(--dataset "$DATASET")
[[ -z "${TEMPLATE_VERSION:-}" ]] || args+=(--version "$TEMPLATE_VERSION")
[[ -z "${MODEL:-}" ]] || args+=(--model "$MODEL")
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"
exec "$PYTHON" "${args[@]}" "$@"
