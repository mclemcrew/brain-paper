# syntax=docker/dockerfile:1.7
#
# rAvI v2: music-structure baselines (allin1 + SongFormer) in ONE image.
# Build from the REPO ROOT (the build context must contain ravi/ and docker/structure/):
#
#   DOCKER_BUILDKIT=1 docker build -f docker/structure/Dockerfile -t ravi-structure \
#       --build-arg RAVI_GIT_SHA=$(git rev-parse HEAD) .
#
# Run: see docker/structure/README.md. ENTRYPOINT is `python -m`, so the first argument is
# the module: `ravi.structure.run_allin1` or `ravi.structure.run_songformer`.
#
# Why one image and torch 2.4.0
# -----------------------------
# * SongFormer pins torch==2.4.0 / torchaudio==2.4.0 (requirements.txt @ 139b2aa).
# * allin1 1.1.0 imports NATTEN's legacy ops (natten1dqkrpb, natten1dav, ...), which were
#   removed in NATTEN 0.17.5, so it needs NATTEN <= 0.17.4. NATTEN publishes Linux wheels per
#   torch/CUDA pair on its GitHub releases; 0.17.4 has torch240cu124 (and torch250cu124).
# * Both upstreams load checkpoints with a bare torch.load(); torch >= 2.6 flips the default to
#   weights_only=True. torch 2.4.0 keeps the old default, so neither needs patching.
# => torch 2.4.0 + CUDA 12.4 satisfies both exactly; the remaining pins resolve jointly
#    (requirements-lock.txt, 93 packages, no conflicts), so two images would buy nothing.
# CUDA 12.4 supports the L40S (sm_89) on the g6e box; the DLAMI driver (>= 550) is new enough.

# Pinned by digest (the tag's single linux/amd64 manifest, pushed 2024-07-24): a re-pushed tag
# cannot change the image under us. Override BASE_IMAGE to try another base.
ARG BASE_IMAGE=pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime@sha256:393fa73fbcfd290b46483cebc29a284fcc10d5be493e3d4844f9781152c2daa4
FROM ${BASE_IMAGE}

ARG TORCH_VERSION=2.4.0
ARG TORCHAUDIO_VERSION=2.4.0
ARG TORCHVISION_VERSION=0.19.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124

# NATTEN 0.17.4 (2025-01-29), last release with the ops allin1 imports. sha256 from the
# GitHub release asset metadata.
ARG NATTEN_VERSION=0.17.4
ARG NATTEN_TAG=torch240cu124
ARG NATTEN_SHA256_CP310=e8b8f5b208b63be06add3deb0dfb278587489b6bc15a4aa07496004ca2a8d437
ARG NATTEN_SHA256_CP311=3f9fafcaf6d93888259bf255de88db75280737772d501e0c069ade7607d7bbaa

# madmom master (PyPI 0.16.1 is from 2018 and fails on Python >= 3.10 / NumPy >= 1.20).
ARG MADMOM_REPO=https://github.com/CPJKU/madmom.git
ARG MADMOM_COMMIT=27f032e8947204902c675e5e341a3faf5dc86dae
ARG CYTHON_VERSION=3.0.12

# SongFormer has no pip package: clone at a pinned commit, with its two submodules
# (src/third_party/MuQ @ 28847ea, src/third_party/musicfm @ b83ebed, as recorded upstream).
ARG SONGFORMER_REPO=https://github.com/ASLP-lab/SongFormer.git
ARG SONGFORMER_COMMIT=139b2aa3b14bd1c6d961d0994e9fc975f1ef7fd5
ARG MUQ_SUBMODULE_COMMIT=28847ea50cd31ac4b8b6a7dacc051ad7d1c7606a
ARG MUSICFM_SUBMODULE_COMMIT=b83ebedb401bcef639b26b05c0c8bee1dc2dfe71

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg: demucs reads audio through ffmpeg/ffprobe (demucs/audio.py), librosa/audioread
#         fallback for MP3. libsndfile1: soundfile. build-essential: madmom's Cython
#         extensions. git: madmom + SongFormer checkouts.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 git ca-certificates curl build-essential \
 && rm -rf /var/lib/apt/lists/*

# --- Torch family: keep the base image's torch, add torchaudio/torchvision if absent.
#     `==2.4.0` is satisfied by an installed 2.4.0 or 2.4.0+cu124, so this is a no-op when
#     the base already ships them, and pip can never swap torch out (--no-deps).
RUN python - <<EOF
import sys, torch
assert sys.version_info[:2] in ((3, 10), (3, 11)), sys.version  # lock is for 3.11; jams 0.3.4 setup.py needs `imp` (gone in 3.12)
assert torch.__version__.split("+")[0] == "${TORCH_VERSION}", torch.__version__
assert torch.version.cuda == "12.4", torch.version.cuda
EOF
RUN pip install --no-deps --index-url ${TORCH_INDEX} \
        "torch==${TORCH_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}" "torchvision==${TORCHVISION_VERSION}"

# --- Everything else, fully pinned, no resolver.
COPY docker/structure/requirements-*.txt /opt/structure/
RUN pip install --no-deps -r /opt/structure/requirements-lock.txt

# --- NATTEN wheel matching torch 2.4 + CUDA 12.4 and the interpreter.
RUN set -eux; \
    PYTAG=$(python -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")'); \
    case "$PYTAG" in cp310) SHA=${NATTEN_SHA256_CP310};; cp311) SHA=${NATTEN_SHA256_CP311};; *) exit 1;; esac; \
    WHL="natten-${NATTEN_VERSION}+${NATTEN_TAG}-${PYTAG}-${PYTAG}-linux_x86_64.whl"; \
    curl -fsSL -o "/tmp/${WHL}" \
        "https://github.com/SHI-Labs/NATTEN/releases/download/v${NATTEN_VERSION}/natten-${NATTEN_VERSION}%2B${NATTEN_TAG}-${PYTAG}-${PYTAG}-linux_x86_64.whl"; \
    echo "${SHA}  /tmp/${WHL}" | sha256sum -c -; \
    pip install --no-deps "/tmp/${WHL}"; \
    rm -f "/tmp/${WHL}"

# --- madmom @ pinned commit (with its models submodule: `madmom/__init__.py` imports
#     madmom.models). Built against the installed numpy 1.25 (no build isolation; upstream's
#     pyproject requests numpy>2 at build time, which would not match the runtime).
RUN set -eux; \
    pip install --no-deps "cython==${CYTHON_VERSION}"; \
    git clone --quiet "${MADMOM_REPO}" /tmp/madmom; \
    git -C /tmp/madmom checkout --quiet --detach "${MADMOM_COMMIT}"; \
    git -C /tmp/madmom submodule update --init --recursive --quiet; \
    test "$(git -C /tmp/madmom rev-parse HEAD)" = "${MADMOM_COMMIT}"; \
    pip install --no-deps --no-build-isolation /tmp/madmom; \
    rm -rf /tmp/madmom

# --- SongFormer @ pinned commit + submodules (MuQ, musicfm) at the SHAs it records.
RUN set -eux; \
    git clone --quiet "${SONGFORMER_REPO}" /opt/SongFormer; \
    git -C /opt/SongFormer checkout --quiet --detach "${SONGFORMER_COMMIT}"; \
    git -C /opt/SongFormer submodule update --init --recursive --quiet; \
    test "$(git -C /opt/SongFormer rev-parse HEAD)" = "${SONGFORMER_COMMIT}"; \
    test "$(git -C /opt/SongFormer/src/third_party/MuQ rev-parse HEAD)" = "${MUQ_SUBMODULE_COMMIT}"; \
    test "$(git -C /opt/SongFormer/src/third_party/musicfm rev-parse HEAD)" = "${MUSICFM_SUBMODULE_COMMIT}"; \
    git -C /opt/SongFormer submodule status > /opt/SongFormer/.submodule_status; \
    rm -rf /opt/SongFormer/.git /opt/SongFormer/src/third_party/*/.git

ENV HF_HOME=/cache/hf \
    TORCH_HOME=/cache/torch \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    SONGFORMER_HOME=/opt/SongFormer \
    SONGFORMER_COMMIT=${SONGFORMER_COMMIT} \
    MADMOM_COMMIT=${MADMOM_COMMIT} \
    NATTEN_LOG_LEVEL=error \
    PYTHONPATH=/app

# --- Build-time sanity 1: every requirement of the packages WE installed is satisfied.
#     (A global `pip check` would also judge the base image's conda tooling, whose pins we
#     do not care about.)
RUN python - <<'EOF'
import importlib.metadata as md, re
from packaging.requirements import Requirement
names = [re.split(r"[=<>!~ ]", l.strip())[0] for l in open("/opt/structure/requirements-lock.txt")
         if l.strip() and not l.lstrip().startswith("#")]
names += ["natten", "madmom", "torch", "torchaudio", "torchvision"]
bad = []
for n in names:
    for r in md.requires(n) or []:
        req = Requirement(r)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        try:
            v = md.version(req.name)
        except md.PackageNotFoundError:
            bad.append(f"{n}: missing {req}"); continue
        if req.specifier and not req.specifier.contains(v, prereleases=True):
            bad.append(f"{n}: needs {req}, have {v}")
assert not bad, "\n".join(bad)
print(f"dependency check ok ({len(names)} packages)")
EOF

# --- Build-time sanity 2: every upstream module imports (no GPU here, so no kernels run).
#     The SongFormer import is the real infer/infer.py.
RUN python - <<'EOF'
import importlib.metadata as md, sys
import torch, torchaudio, numpy
import natten.functional as nf
for op in ("natten1dqkrpb", "natten1dav", "natten2dqkrpb", "natten2dav"):
    assert hasattr(nf, op), f"NATTEN {md.version('natten')} lacks {op} (allin1 needs <= 0.17.4)"
import madmom, demucs.separate, allin1
from allin1.models import dinat  # noqa: F401  (the NATTEN import site)
sys.path[:0] = ["/opt/SongFormer/src/third_party", "/opt/SongFormer/src/SongFormer"]
import importlib
up = importlib.import_module("infer.infer")
importlib.import_module("models.SongFormer")
assert up.INPUT_SAMPLING_RATE == 24000 and up.TIME_DUR == 420
print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| torchaudio", torchaudio.__version__, "| numpy", numpy.__version__,
      "| natten", md.version("natten"), "| madmom", md.version("madmom"),
      "| allin1", md.version("allin1"), "| demucs", md.version("demucs"),
      "| transformers", md.version("transformers"), "| muq", md.version("muq"))
EOF

COPY ravi /app/ravi
WORKDIR /app

# Provenance (recorded in every output's meta). Declared last: they change on every commit, and
# an ARG used earlier would invalidate the cache of every layer after it (the heavy installs).
ARG RAVI_GIT_SHA=unknown
ARG RAVI_IMAGE_TAG=ravi-structure
ENV RAVI_GIT_SHA=${RAVI_GIT_SHA} \
    RAVI_IMAGE_TAG=${RAVI_IMAGE_TAG}

ENTRYPOINT ["python", "-m"]
CMD ["ravi.structure.run_allin1", "--help"]
