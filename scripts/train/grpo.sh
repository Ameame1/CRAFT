#!/bin/bash
# ========================================
# CRAFT GRPO Training Script
# Group Relative Policy Optimization with Judge Rewards
# ========================================
# Prerequisites:
# 1. Start scripts/server/start_judge.sh for configurations using judge rewards.
# 2. Training data available in data/train/
# ========================================
# Usage:
#   ./scripts/train/grpo.sh                    # Use config defaults (v1)
#   ./scripts/train/grpo.sh --version v2 --config-name grpo_7b_v2_20k_full_8gpu_offline --gpus 4 --cuda-devices 0,1,2,3
#   ./scripts/train/grpo.sh --judge-mode local --judge-url http://localhost:8000/v1
# ========================================

set -euo pipefail

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Set environment variables
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
# Reduce allocator fragmentation in long-context runs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Default settings
NUM_GPUS=${NUM_GPUS:-4}
CUDA_DEVICES=${CUDA_DEVICES:-"0,1,2,3"}
TEMPLATE_VERSION=${TEMPLATE_VERSION:-}
CONFIG_NAME=${CONFIG_NAME:-}
SKIP_JUDGE_CHECK=${SKIP_JUDGE_CHECK:-0}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --version|-v)
            TEMPLATE_VERSION="$2"
            shift 2
            ;;
        --gpus|-g)
            NUM_GPUS="$2"
            shift 2
            ;;
        --cuda-devices|-c)
            CUDA_DEVICES="$2"
            shift 2
            ;;
        --judge-mode)
            export JUDGE_MODE="$2"
            shift 2
            ;;
        --judge-url|-j)
            export LOCAL_JUDGE_URL="$2"
            shift 2
            ;;
        --config|--config-name)
            CONFIG_NAME="$2"
            shift 2
            ;;
        --skip-judge-check)
            SKIP_JUDGE_CHECK=1
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

CONFIG_NAME=${CONFIG_NAME:-grpo_7b_${TEMPLATE_VERSION:-v1}_20k_full_8gpu_offline}

# Only profiles with a judge reward need judge settings or a server check.
source "$PROJECT_ROOT/scripts/python_env.sh"
cd "$PROJECT_ROOT"
SETTINGS=$("$PYTHON" - "$CONFIG_NAME" <<'PYCFG'
import sys
from src.utils import load_config

config = load_config(sys.argv[1])
if not config or not config.get("dataset"):
    sys.exit(f"Missing training configuration or dataset for {sys.argv[1]}")
print(config["dataset"])
print(config.get("template_version", "v1"))
has_judge = "judge_overall_consistency_reward" in config.get("reward_funcs", [])
if has_judge:
    if config.get("template_version") == "v5":
        sys.exit("Answer-only v5 cannot use a judge reward")
    if not config.get("judge_model"):
        sys.exit("Choose a judge_model for the judge reward")
    from src.rewards.craft_rewards import resolve_judge_settings
    try:
        settings = resolve_judge_settings()
    except ValueError as exc:
        sys.exit(str(exc))
    print(config["judge_model"])
    print(settings.mode)
    print(settings.local_url)
else:
    print("-", "-", "-", sep="\n")
PYCFG
)
{
    IFS= read -r DATA_FILE
    IFS= read -r CONFIG_VERSION
    IFS= read -r EXPECTED_JUDGE
    IFS= read -r RESOLVED_JUDGE_MODE
    IFS= read -r RESOLVED_JUDGE_URL
} <<< "$SETTINGS"

TEMPLATE_VERSION=${TEMPLATE_VERSION:-${CONFIG_VERSION:-v1}}
# Validate template version
if [[ ! "$TEMPLATE_VERSION" =~ ^v[1-5]$ ]]; then
    echo "ERROR: Invalid template version: $TEMPLATE_VERSION"
    echo "Valid options: v1, v2, v3, v4, v5"
    exit 1
fi

if [[ -n "$CONFIG_VERSION" && "$CONFIG_VERSION" != "$TEMPLATE_VERSION" ]]; then
    echo "Template $TEMPLATE_VERSION conflicts with $CONFIG_VERSION in cfg/$CONFIG_NAME.yaml" >&2
    exit 1
fi

echo "=============================================="
echo "CRAFT GRPO Training"
echo "=============================================="
echo "Project root: $PROJECT_ROOT"
echo "Template version: $TEMPLATE_VERSION"
echo "Data file: $DATA_FILE"
echo "Number of GPUs: $NUM_GPUS"
echo "CUDA devices: $CUDA_DEVICES"
if [[ "$EXPECTED_JUDGE" != "-" ]]; then
    export JUDGE_MODE="$RESOLVED_JUDGE_MODE"
    echo "Judge: $EXPECTED_JUDGE ($JUDGE_MODE)"
    if [[ "$JUDGE_MODE" == local ]]; then
        export LOCAL_JUDGE_URL="$RESOLVED_JUDGE_URL"
        echo "Judge URL: $LOCAL_JUDGE_URL"
    fi
fi
echo "=============================================="

# Check if data file exists
if [ ! -f "$DATA_FILE" ]; then
    echo "ERROR: Data file not found: $DATA_FILE"
    exit 1
fi

# Check the judge only when the selected reward set uses it.
if [[ "$EXPECTED_JUDGE" == "-" ]]; then
    echo "Selected config has no judge reward; skipping judge server check"
elif [[ "$JUDGE_MODE" != local ]]; then
    echo "External judge mode selected: $JUDGE_MODE"
elif [ "$SKIP_JUDGE_CHECK" = "1" ]; then
    echo "Skipping judge server check (--skip-judge-check)"
else
    echo "Checking judge server..."
    "$PYTHON" - "$LOCAL_JUDGE_URL" "$EXPECTED_JUDGE" <<'PYJUDGE'
import sys
import requests

url, expected = sys.argv[1:]
try:
    result = requests.get(url.rstrip("/") + "/models", timeout=15)
    result.raise_for_status()
    served = [item["id"] for item in result.json()["data"]]
except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
    sys.exit(f"Cannot verify judge at {url}. Start ./scripts/server/start_judge.sh first. {exc}")
if expected not in served:
    sys.exit(f"Judge {expected} is unavailable at {url}. Served IDs: {served}")
print(f"Verified {expected} at {url}")
PYJUDGE
fi

# Set environment
export CUDA_VISIBLE_DEVICES=$CUDA_DEVICES
export CRAFT_TEMPLATE_VERSION=$TEMPLATE_VERSION
export CRAFT_DATASET=$DATA_FILE

# Run training
cd "$PROJECT_ROOT"

if [ "$NUM_GPUS" -gt 1 ]; then
    # Using the selected interpreter keeps distributed workers in the same env.
    "$PYTHON" -m torch.distributed.run --nproc_per_node=$NUM_GPUS \
        src/craft/run_grpo.py \
        --config-name "$CONFIG_NAME"
else
    # Single GPU training
    "$PYTHON" src/craft/run_grpo.py \
        --config-name "$CONFIG_NAME"
fi

echo "=============================================="
echo "GRPO Training Complete"
echo "=============================================="
