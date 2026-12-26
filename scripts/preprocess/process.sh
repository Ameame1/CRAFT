#!/bin/bash
# CRAFT Data Preprocessing Pipeline
#
# This script runs the full preprocessing pipeline:
#   1. Download datasets (HotpotQA, 2WikiMultiHopQA, MuSiQue)
#   2. Generate GRPO training data for all template versions (v1-v5)
#
# Usage:
#   ./scripts/preprocess/process.sh [options]
#
# Options:
#   --skip-download    Skip dataset download (use existing raw data)
#   --force-download   Force re-download even if files exist
#   --samples N        Number of samples to generate (default: 20000)
#   --versions V1 V2   Template versions to generate (default: v1 v2 v3 v4 v5)

set -e

# Get script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

source "$PROJECT_ROOT/scripts/python_env.sh"

# Default options
SKIP_DOWNLOAD=false
FORCE_DOWNLOAD=false
SAMPLES=20000
VERSIONS=(v1 v2 v3 v4 v5)

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-download)
            SKIP_DOWNLOAD=true
            shift
            ;;
        --force-download)
            FORCE_DOWNLOAD=true
            shift
            ;;
        --samples)
            SAMPLES="$2"
            shift 2
            ;;
        --versions)
            shift
            VERSIONS=()
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                VERSIONS+=("$1")
                shift
            done
            if [[ ${#VERSIONS[@]} -eq 0 ]]; then echo "--versions requires a version" >&2; exit 1; fi
            ;;
        -h|--help)
            echo "CRAFT Data Preprocessing Pipeline"
            echo ""
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --skip-download    Skip dataset download (use existing raw data)"
            echo "  --force-download   Force re-download even if files exist"
            echo "  --samples N        Number of samples to generate (default: 20000)"
            echo "  --versions V1 V2   Template versions to generate (default: v1 v2 v3 v4 v5)"
            echo "  -h, --help         Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Set PYTHONPATH
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

echo "========================================"
echo "CRAFT Data Preprocessing Pipeline"
echo "========================================"
echo "Project root: ${PROJECT_ROOT}"
echo "Samples: ${SAMPLES}"
echo "Versions: ${VERSIONS[*]}"
echo ""

cd "${PROJECT_ROOT}"

# Step 1: Download datasets
if [ "$SKIP_DOWNLOAD" = false ]; then
    echo "========================================"
    echo "Step 1: Download Datasets"
    echo "========================================"

    DOWNLOAD_ARGS=""
    if [ "$FORCE_DOWNLOAD" = true ]; then
        DOWNLOAD_ARGS="--force"
    fi

    "$PYTHON" scripts/preprocess/download_datasets.py $DOWNLOAD_ARGS
    echo ""
fi

# Step 2: Generate GRPO training data
echo "========================================"
echo "Step 2: Generate GRPO Training Data"
echo "========================================"

"$PYTHON" scripts/preprocess/generate_grpo_data.py \
    --samples "$SAMPLES" \
    --versions "${VERSIONS[@]}"

echo ""
echo "========================================"
echo "Preprocessing Complete!"
echo "========================================"
echo ""
echo "Output files in: ${PROJECT_ROOT}/data/train/grpo/"
ls -la "${PROJECT_ROOT}/data/train/grpo/" 2>/dev/null || echo "  (directory not yet created)"
