#!/usr/bin/env bash
# Prepare assistant demonstrations with scripts/preprocess/prepare_sft_data.py first.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/python_env.sh"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
NUM_GPUS=${NUM_GPUS:-2}
CUDA_DEVICES=${CUDA_DEVICES:-0,1}
TEMPLATE_VERSION=${TEMPLATE_VERSION:-v1}
CONFIG_NAME=${CONFIG_NAME:-sft}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version|-v) TEMPLATE_VERSION="$2"; shift 2 ;;
        --dataset|-d) export CRAFT_SFT_DATASET="$2"; shift 2 ;;
        --model|-m) export CRAFT_SFT_MODEL="$2"; shift 2 ;;
        --gpus|-g) NUM_GPUS="$2"; shift 2 ;;
        --cuda-devices|-c) CUDA_DEVICES="$2"; shift 2 ;;
        --config|--config-name) CONFIG_NAME="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 [--version v1..v5] [--model ID] [--dataset supervised.jsonl] [--config-name sft] [--gpus N] [--cuda-devices IDS]"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export CRAFT_TEMPLATE_VERSION="$TEMPLATE_VERSION"
args=(src/craft/run_sft.py --config-name "$CONFIG_NAME")
if [[ "$NUM_GPUS" -gt 1 ]]; then
    exec "$PYTHON" -m torch.distributed.run --nproc_per_node="$NUM_GPUS" "${args[@]}"
fi
exec "$PYTHON" "${args[@]}"
