#!/usr/bin/env bash
# Build the SA3 LoRA training image for linux/amd64 and push it to ECR.
#
#   docker/sa3-train/build_and_push.sh [tag]          # default tag: <ravi git sha>-sa3-<sa3 sha[:8]>
#   PUSH=0 docker/sa3-train/build_and_push.sh         # build + load locally, no push
#   FLASH_ATTN_WHEEL= docker/sa3-train/build_and_push.sh   # build flash-attn from source
#
# Env: PROFILE (default dev-sso; unset it on an EC2 box with an instance role), REGION, ACCOUNT, REPO.
set -euo pipefail

ACCOUNT=${ACCOUNT:-297416720456}
REGION=${REGION:-us-east-1}
REPO=${REPO:-ravi-sa3-train}
PROFILE=${PROFILE-dev-sso}
PUSH=${PUSH:-1}
SA3_COMMIT=${SA3_COMMIT:-77e0398c26f7d22d801ec1bb036307e8b231f741}

ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$ROOT"
RAVI_SHA=$(git rev-parse --short=12 HEAD)
if [[ -n "$(git status --porcelain -- ravi docker/sa3-train)" ]]; then
  RAVI_SHA="${RAVI_SHA}-dirty"
fi
TAG=${1:-${RAVI_SHA}-sa3-${SA3_COMMIT:0:8}}
REGISTRY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
IMAGE="${REGISTRY}/${REPO}:${TAG}"

AWS=(aws --region "$REGION")
[[ -n "$PROFILE" ]] && AWS+=(--profile "$PROFILE")

BUILD_ARGS=(--build-arg "SA3_COMMIT=${SA3_COMMIT}" --build-arg "RAVI_GIT_SHA=${RAVI_SHA}" --build-arg "RAVI_IMAGE_TAG=${IMAGE}")
if [[ -n "${FLASH_ATTN_WHEEL+x}" ]]; then
  BUILD_ARGS+=(--build-arg "FLASH_ATTN_WHEEL=${FLASH_ATTN_WHEEL}")
fi
[[ -n "${MAX_JOBS:-}" ]] && BUILD_ARGS+=(--build-arg "MAX_JOBS=${MAX_JOBS}")

if [[ "$PUSH" == "1" ]]; then
  "${AWS[@]}" ecr describe-repositories --repository-names "$REPO" >/dev/null 2>&1 \
    || "${AWS[@]}" ecr create-repository --repository-name "$REPO" \
         --image-scanning-configuration scanOnPush=true >/dev/null
  "${AWS[@]}" ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"
  OUTPUT=(--push)
else
  OUTPUT=(--load)
fi

# --provenance=false: SageMaker rejects the multi-manifest index that buildx attestations create.
docker buildx build \
  --platform linux/amd64 \
  --provenance=false \
  -f docker/sa3-train/Dockerfile \
  "${BUILD_ARGS[@]}" \
  -t "$IMAGE" -t "${REGISTRY}/${REPO}:latest" \
  "${OUTPUT[@]}" \
  .

echo "$IMAGE"
