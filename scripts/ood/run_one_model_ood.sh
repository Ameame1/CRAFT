#!/usr/bin/env bash
# Arguments: MODEL_PATH NEW_TAG [DATASETS...] [--max-model-len N] [--check-only]
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/python_env.sh"
exec "$PYTHON" scripts/ood/run_suite.py ood "$@"
