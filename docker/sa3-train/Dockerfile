# syntax=docker/dockerfile:1.7
#
# rAvI v2: Stable Audio 3 LoRA training image (EC2 `docker run` and SageMaker Training Jobs).
# Build from the REPO ROOT (the build context must contain ravi/):
#
#   docker buildx build --platform linux/amd64 -f docker/sa3-train/Dockerfile -t ravi-sa3-train .
#
# Base image choice. SA3 pins torch==2.7.1 / torchaudio==2.7.1 from the cu126 index
# (pyproject.toml, [tool.uv.sources]) and Python 3.10 (.python-version). The suggested
# pytorch/pytorch:2.7.1-cuda12.6-cudnn9-devel ships Python 3.11 in /opt/conda (checked:
# opt/conda/lib/python3.11/site-packages/torch in the image layer), so it disagrees with
# .python-version and its torch would go unused once uv installs the locked env. We use the
# matching NVIDIA CUDA 12.6 devel base (nvcc available for a flash-attn source build) and let
# uv install Python 3.10 + the exact locked wheels (torch 2.7.1+cu126) from uv.lock.

ARG CUDA_IMAGE=nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04
FROM ghcr.io/astral-sh/uv:0.9.5 AS uv

FROM ${CUDA_IMAGE}

# Stable Audio 3 source, pinned. Recorded in the image env and in every run_meta.json.
ARG SA3_REPO=https://github.com/Stability-AI/stable-audio-3.git
ARG SA3_COMMIT=77e0398c26f7d22d801ec1bb036307e8b231f741
ARG PYTHON_VERSION=3.10
# Prebuilt Flash-Attention 2 wheel for cu126 / torch 2.7 / cp310: the exact URL the SA3
# README ("Flash Attention" section) recommends. Set to "" to build from source instead.
ARG FLASH_ATTN_WHEEL=https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.6.3+cu126torch2.7-cp310-cp310-linux_x86_64.whl
ARG FLASH_ATTN_VERSION=2.6.3
ARG MAX_JOBS=4
ARG RAVI_GIT_SHA=unknown
ARG RAVI_IMAGE_TAG=unknown

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_CACHE_DIR=/tmp/uv-cache \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/sa3/.venv

# ffmpeg: torchaudio's decoding backend (Ubuntu 22.04 ships FFmpeg 4.4); libsndfile1: soundfile.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

# --- Stable Audio 3 at the pinned commit (scripts/train_lora.py is not part of the wheel,
#     so we need the checkout, not just `pip install git+...`).
RUN git clone --filter=blob:none "${SA3_REPO}" /opt/sa3 \
 && git -C /opt/sa3 checkout --detach "${SA3_COMMIT}" \
 && test "$(git -C /opt/sa3 rev-parse HEAD)" = "${SA3_COMMIT}" \
 && test "$(cat /opt/sa3/.python-version)" = "${PYTHON_VERSION}" \
 && echo "${SA3_COMMIT}" > /opt/sa3/.sa3_commit

WORKDIR /opt/sa3

# --- Locked environment: stable-audio-3 + the `lora` extra (pytorch_lightning==2.5.5, dill),
#     torch/torchaudio 2.7.1+cu126 exactly as in uv.lock. --frozen = never re-resolve.
RUN uv python install "${PYTHON_VERSION}" \
 && uv sync --frozen --no-dev --extra lora --python "${PYTHON_VERSION}" \
 && uv export --frozen --no-dev --extra lora --no-hashes --no-emit-project -o /opt/sa3/constraints.txt \
 && sed -i '/^-/d' /opt/sa3/constraints.txt \
 && rm -rf /tmp/uv-cache

# --- Flash-Attention 2 (not declared in SA3's pyproject; README says Medium requires it).
#     Source-build fallback follows the README: no build isolation, MAX_JOBS to bound RAM.
#     flash-attn 2.6.x compiles sm_80 + sm_90 itself; sm_80 SASS runs on A10G (8.6) and L40S (8.9).
RUN if [ -n "${FLASH_ATTN_WHEEL}" ]; then \
        uv pip install --python /opt/sa3/.venv/bin/python --no-deps "${FLASH_ATTN_WHEEL}"; \
    else \
        uv pip install --python /opt/sa3/.venv/bin/python -c /opt/sa3/constraints.txt ninja packaging psutil setuptools wheel \
     && MAX_JOBS="${MAX_JOBS}" FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTENTION_SKIP_CUDA_BUILD=FALSE \
        uv pip install --python /opt/sa3/.venv/bin/python --no-build-isolation --no-deps \
            --no-binary flash-attn "flash-attn==${FLASH_ATTN_VERSION}"; \
    fi \
 && rm -rf /tmp/uv-cache

# --- Wrapper deps, constrained so nothing in the SA3 lock moves. pyyaml is unpinned here on
#     purpose: it is already in SA3's lock (6.0.3, via huggingface-hub / lightning), so the
#     constraints file decides its version; pinning another version makes the solve fail.
RUN uv pip install --python /opt/sa3/.venv/bin/python -c /opt/sa3/constraints.txt \
        "boto3==1.40.50" pyyaml \
 && rm -rf /tmp/uv-cache

ENV PATH=/opt/sa3/.venv/bin:${PATH} \
    VIRTUAL_ENV=/opt/sa3/.venv \
    SA3_ROOT=/opt/sa3 \
    SA3_COMMIT=${SA3_COMMIT} \
    RAVI_GIT_SHA=${RAVI_GIT_SHA} \
    RAVI_IMAGE_TAG=${RAVI_IMAGE_TAG} \
    HF_HOME=/opt/hf_home \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/opt/ml/code

# Build-time sanity. The CUDA kernels of flash-attn cannot be exercised without a GPU, so
# this only checks presence; ravi.train.sa3_lora imports flash_attn_func/varlen at start-up
# and refuses to train if that fails (upstream would silently fall back).
RUN python - <<'EOF'
import importlib.metadata as md, importlib.util, sys
import torch
assert sys.version_info[:2] == (3, 10), sys.version
assert torch.__version__.startswith("2.7.1"), torch.__version__
assert torch.version.cuda == "12.6", torch.version.cuda
assert importlib.util.find_spec("flash_attn") is not None, "flash_attn missing"
import pytorch_lightning, dill, torchaudio, boto3, yaml, safetensors  # noqa: F401
assert pytorch_lightning.__version__ == "2.5.5", pytorch_lightning.__version__
print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda,
      "cxx11abi", torch._C._GLIBCXX_USE_CXX11_ABI, "| flash-attn", md.version("flash-attn"),
      "| lightning", pytorch_lightning.__version__)
EOF

COPY ravi /opt/ml/code/ravi
WORKDIR /opt/ml/code

# SageMaker runs `docker run <image> train`; the wrapper ignores a leading `train`.
ENTRYPOINT ["python", "-m", "ravi.train.sa3_lora"]
