#!/bin/bash
# Gemini 2.5 Pro VLM Evaluation Script for MMAD Benchmark
#
# This script runs the Gemini 2.5 Pro vision-language model evaluation
# on the MMAD (Multimodal Industrial Anomaly Detection) benchmark.

set -e

# ============================================================================
# Configuration
# ============================================================================

# Path to service account credentials (relative to this script's directory)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CREDENTIALS_PATH="${SCRIPT_DIR}/service_account.json"

# Google Cloud settings
PROJECT_ID="lauren-staging"
LOCATION="us-central1"  # or "asia-northeast3" for Korea

# Model settings
MODEL_NAME="gemini-2.5-pro-preview-06-05"
FEW_SHOT=1

# ============================================================================
# Pre-flight checks
# ============================================================================

echo "=============================================="
echo "Gemini 2.5 Pro VLM Evaluation for MMAD"
echo "=============================================="
echo ""

# Check if credentials file exists
if [ ! -f "${CREDENTIALS_PATH}" ]; then
    echo "ERROR: Service account credentials not found!"
    echo "Expected path: ${CREDENTIALS_PATH}"
    echo ""
    echo "Please create the service_account.json file with your Google Cloud credentials."
    exit 1
fi

echo "Configuration:"
echo "  Project ID: ${PROJECT_ID}"
echo "  Location: ${LOCATION}"
echo "  Model: ${MODEL_NAME}"
echo "  Few-shot: ${FEW_SHOT}"
echo "  Credentials: ${CREDENTIALS_PATH}"
echo ""

# Set environment variable for Google Cloud authentication
export GOOGLE_APPLICATION_CREDENTIALS="${CREDENTIALS_PATH}"

# ============================================================================
# Activate virtual environment (if exists)
# ============================================================================

VENV_PATH="/mnt/mldata2/taejun/vlm-eval/mmad_env"
if [ -d "${VENV_PATH}" ]; then
    echo "Activating virtual environment: ${VENV_PATH}"
    source "${VENV_PATH}/bin/activate"
fi

# ============================================================================
# Check dependencies
# ============================================================================

echo ""
echo "Checking dependencies..."

python3 -c "import vertexai" 2>/dev/null || {
    echo "Installing google-cloud-aiplatform..."
    pip install google-cloud-aiplatform
}

python3 -c "import cv2" 2>/dev/null || {
    echo "Installing opencv-python..."
    pip install opencv-python
}

python3 -c "import PIL" 2>/dev/null || {
    echo "Installing pillow..."
    pip install pillow
}

echo "Dependencies OK"
echo ""

# ============================================================================
# Run evaluation
# ============================================================================

cd "${SCRIPT_DIR}"

echo "Starting evaluation..."
echo ""

# Parse command line arguments
DEBUG_FLAG=""
REPRODUCE_FLAG=""
VISUALIZATION_FLAG=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --debug)
            DEBUG_FLAG="--debug"
            shift
            ;;
        --reproduce)
            REPRODUCE_FLAG="--reproduce"
            shift
            ;;
        --visualization)
            VISUALIZATION_FLAG="--visualization"
            shift
            ;;
        --few-shot)
            FEW_SHOT="$2"
            shift 2
            ;;
        --model)
            MODEL_NAME="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Run the evaluation script
python3 gemini_2_5_pro_vlm_query.py \
    --project-id "${PROJECT_ID}" \
    --location "${LOCATION}" \
    --model-name "${MODEL_NAME}" \
    --few_shot_model "${FEW_SHOT}" \
    ${DEBUG_FLAG} \
    ${REPRODUCE_FLAG} \
    ${VISUALIZATION_FLAG}

echo ""
echo "=============================================="
echo "Evaluation complete!"
echo "=============================================="
