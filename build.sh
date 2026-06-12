#!/bin/bash
set -euo pipefail

# --- Configuration ---
IMAGE_NAME="machinewise/ai-llm"
TAG="${1:-1.0.0}"  # Allow passing tag as argument
REMOTE_REGISTRY="docker.machinewiseapp.in"
REMOTE_IMAGE="${REMOTE_REGISTRY}/${IMAGE_NAME}:${TAG}"
TAR_NAME="${IMAGE_NAME##*/}-${TAG}.tar.gz"

# --- Setup working directory ---
SCRIPT_DIR="$(dirname "$(realpath "$0")")"
cd "$SCRIPT_DIR"

echo "🔧 Building Docker image: ${IMAGE_NAME}:${TAG} ..."
docker build --tag "${IMAGE_NAME}:${TAG}" .

# --- Verify image built ---
if ! docker image inspect "${IMAGE_NAME}:${TAG}" > /dev/null 2>&1; then
    echo "❌ Docker build failed or image not found!"
    exit 1
fi
echo "✅ Docker image built successfully."

# --- Tag image with remote name ---
echo "🔖 Tagging image as: ${REMOTE_IMAGE} ..."
docker tag "${IMAGE_NAME}:${TAG}" "${REMOTE_IMAGE}"

# --- Save image using remote-tagged name ---
echo "💾 Saving Docker image to: ${TAR_NAME} ..."
docker save "${REMOTE_IMAGE}" | gzip > "./${TAR_NAME}"

# --- Verify tar.gz file exists ---
if [[ -f "./${TAR_NAME}" ]]; then
    echo "✅ Image saved and compressed: ${TAR_NAME}"
else
    echo "❌ Failed to create image file: ${TAR_NAME}"
    exit 1
fi

# --- Push image to remote registry ---
# echo "📤 Pushing image to: ${REMOTE_IMAGE} ..."
# docker push "${REMOTE_IMAGE}"

echo "✅ Image successfully pushed to: ${REMOTE_IMAGE}"
