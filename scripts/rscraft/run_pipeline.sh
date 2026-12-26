#!/usr/bin/env bash
# Independent v1 rejection sampling experiment. The operator starts policy and judge servers.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/python_env.sh"
PHASE=${1:-help}
CONFIG=${CONFIG:-rscraft}
if [[ $# -gt 0 ]]; then shift; fi

case "$PHASE" in
    A|sample|B|score|C|select|D|sft|pilot)
        SETTINGS=$("$PYTHON" - "$CONFIG" <<'PY'
import sys
from src.utils import load_config

cfg = load_config(sys.argv[1])
if not cfg or cfg['template_version'] != 'v1':
    sys.exit('Choose a v1 rejection sampling configuration')
print(cfg['base_model'])
print(cfg['selected_path'])
PY
)
        { IFS= read -r BASE; IFS= read -r SELECTED; } <<< "$SETTINGS"
        ;;
esac
args=(--config "$CONFIG")
if [[ -n "${LIMIT:-}" ]]; then args+=(--limit "$LIMIT"); fi

case "$PHASE" in
    A|sample)
        echo "Serve the base policy with MODEL=$BASE ./scripts/server/start_craft.sh"
        "$PYTHON" scripts/rscraft/sample_candidates.py "${args[@]}" "$@" ;;
    B|score)
        "$PYTHON" scripts/rscraft/score_candidates.py "${args[@]}" "$@" ;;
    C|select)
        "$PYTHON" scripts/rscraft/select_best.py --config "$CONFIG" "$@" ;;
    D|sft)
        NUM_GPUS=${NUM_GPUS:-4} CUDA_DEVICES=${CUDA_DEVICES:-0,1,2,3} \
            ./scripts/train/sft.sh --config sft_rscraft --version v1 \
                --model "$BASE" --dataset "$SELECTED" "$@" ;;
    E|eval)
        "$PYTHON" scripts/rscraft/stage_e_eval.py "$@" ;;
    pilot)
        # Keep a pilot separate from the full candidate, score and SFT files.
        PILOT_DIR=${PILOT_DIR:-data/train/rscraft/pilot}
        LIMIT=${LIMIT:-500}
        LIMIT="$LIMIT" bash scripts/rscraft/run_pipeline.sh A --output "$PILOT_DIR/candidates.jsonl"
        LIMIT="$LIMIT" bash scripts/rscraft/run_pipeline.sh B --input "$PILOT_DIR/candidates.jsonl" --output "$PILOT_DIR/scored.jsonl"
        bash scripts/rscraft/run_pipeline.sh C --input "$PILOT_DIR/scored.jsonl" --output "$PILOT_DIR/selected.jsonl" ;;
    help|--help|-h)
        cat <<'EOF'
Usage: scripts/rscraft/run_pipeline.sh PHASE [options]
  A  Serve Qwen/Qwen2.5-7B-Instruct on port 8002 and sample four candidates.
  B  Start the local judge on port 8000 and score eligible candidates.
  C  Select one complete, formatted demonstration per retained prompt.
  D  Free the policy GPUs, then fine-tune the base model on the selected traces.
  E  Serve the trained checkpoint and the local judge, then pass --model ID.
     Defaults to ten runs per benchmark. Supply --runs 1 for a single pass.
  pilot  Run A, B and C on a separate subset with both servers running.
EOF
        ;;
    *) echo "Unknown phase $PHASE" >&2; exit 1 ;;
esac
