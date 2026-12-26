#!/usr/bin/env bash
# Independent 50-step 1.5B timing probe on the 20,000-example v1 dataset.
# Use matching data, hardware and run length for any overhead comparison.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/python_env.sh"
CONFIG_NAME=${CONFIG_NAME:-grpo_1p5b_no_judge_baseline}
NUM_GPUS=${NUM_GPUS:-4}
CUDA_DEVICES=${CUDA_DEVICES:-0,1,2,3}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus|-g) NUM_GPUS="$2"; shift 2 ;;
        --cuda-devices|-c) CUDA_DEVICES="$2"; shift 2 ;;
        --config|--config-name) CONFIG_NAME="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done
"$PYTHON" - "$CONFIG_NAME" <<'PY'
import sys
from src.utils import load_config

config = load_config(sys.argv[1])
if not config or not config.get('reward_funcs') or 'judge_overall_consistency_reward' in config['reward_funcs']:
    sys.exit('Use a GRPO configuration without a judge reward for this baseline.')
PY
mkdir -p logs
LOG_FILE="logs/grpo_baseline_${CONFIG_NAME}_$(date +%Y%m%d-%H%M%S)_$$.log"
./scripts/train/grpo.sh --config-name "$CONFIG_NAME" --gpus "$NUM_GPUS" \
    --cuda-devices "$CUDA_DEVICES" 2>&1 | tee "$LOG_FILE"
echo "Timing log saved to $LOG_FILE"
