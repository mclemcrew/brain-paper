# Structure baselines image (allin1 + SongFormer)

One CUDA image that runs both structure tools over the corpus and writes the common
schema of `ravi/structure/schema.py`:

| module | tool | upstream | default input |
|---|---|---|---|
| `ravi.structure.run_allin1` | All-In-One `allin1==1.1.0` (8-fold `harmonix-all` ensemble) | PyPI + mir-aidj/all-in-one @ 18e7890 | `prepared/44100/{track_id}.wav` |
| `ravi.structure.run_songformer` | SongFormer (`SongFormer.safetensors`, HX-8Class head) | ASLP-lab/SongFormer @ 139b2aa (git, no pip package) | `prepared/44100/{track_id}.wav` |

Why one image: SongFormer pins torch 2.4.0; allin1 needs NATTEN <= 0.17.4 (the legacy
`natten1dqkrpb`/`natten1dav` ops it imports were removed in 0.17.5), and NATTEN 0.17.4 ships a
`torch240cu124` wheel. torch 2.4 also keeps `torch.load(weights_only=False)` as the default,
which both upstreams rely on. Everything else resolves jointly (`requirements-lock.txt`).
Details and file:line references are in the module docstrings.

## Build (on the g6e box, from the repo root)

```bash
cd ~/brain-paper            # repo checkout on the box
DOCKER_BUILDKIT=1 docker build -f docker/structure/Dockerfile -t ravi-structure \
    --build-arg RAVI_GIT_SHA=$(git rev-parse HEAD) .
```

The build checks the dependency set and imports allin1 (incl. its NATTEN call site), madmom,
demucs and SongFormer's real `infer/infer.py`; it does not need a GPU.

## Data layout on the host

```
/data/manifests/tracks.parquet     # repo manifests/
/data/manifests/splits.json
/data/prepared/44100/*.wav         # python -m ravi.data.prepare_audio --sr 44100
/data/mp3/*.mp3                    # optional, only for --source original (--audio-root /data/mp3)
/out/                              # results: /out/structure/{allin1,songformer}/
~/structure-cache/                 # weights: mounted at /cache (HF_HOME=/cache/hf, TORCH_HOME=/cache/torch)
```

e.g. from the laptop:

```bash
BOX=ubuntu@$(cat infra/.gpu_box_ip)
ssh $BOX 'sudo mkdir -p /data/prepared /out && sudo chown -R $USER /data /out'
rsync -a manifests $BOX:/data/
rsync -a prepared/44100 $BOX:/data/prepared/
```

## Fetch the checkpoints (once, needs network)

```bash
mkdir -p ~/structure-cache /out
RUN="docker run --rm --gpus all --shm-size 8g \
     -v /data:/data:ro -v /out:/out -v $HOME/structure-cache:/cache ravi-structure"

$RUN ravi.structure.run_allin1 --prefetch
$RUN ravi.structure.run_songformer --prefetch
```

What lands in the cache:

| tool | repo / URL | revision | files |
|---|---|---|---|
| allin1 | HF `taejunkim/allinone` | `main` (resolved commit recorded in `meta.checkpoint`) | `harmonix-fold{0..7}-*.pth` |
| allin1 | `dl.fbaipublicfiles.com/demucs/hybrid_transformer/` (torch hub, `TORCH_HOME`) | demucs 4.0.1 | `955717e8-8726e21a.th` (htdemucs) |
| SongFormer | HF `ASLP-lab/SongFormer` | `a75880ed1b73` | `SongFormer.safetensors` (md5 `5a24800e...`) |
| SongFormer | HF `minzwon/MusicFM` | `4513b38bc25a` | `msd_stats.json`, `pretrained_msd.pt` (md5 checked) |
| SongFormer | HF `OpenMuQ/MuQ-large-msd-iter` | `0562a57814f6` | `config.json`, `model.safetensors` |
| SongFormer | HF `facebook/wav2vec2-conformer-rope-large-960h-ft` | `main` | `config.json` (read by MusicFM's constructor) |

The SongFormer md5s are checked against `src/SongFormer/ckpts/md5sum.txt` from the pinned
repo on every start (`--skip-md5` to skip). After prefetching, run with `-e HF_HUB_OFFLINE=1`
so nothing is re-resolved mid-run.

## Run

```bash
RUN="docker run --rm --gpus all --shm-size 8g -e HF_HUB_OFFLINE=1 \
     -v /data:/data:ro -v /out:/out -v $HOME/structure-cache:/cache ravi-structure"
COMMON="--manifest /data/manifests/tracks.parquet --splits /data/manifests/splits.json \
        --prepared-root /data/prepared --out-root /out/structure"

# smoke test: 3 tracks each
$RUN ravi.structure.run_allin1     $COMMON --limit 3
$RUN ravi.structure.run_songformer $COMMON --limit 3

# full corpus (or add --split test / --split val, repeatable)
$RUN ravi.structure.run_allin1     $COMMON --batch-size 16
$RUN ravi.structure.run_songformer $COMMON

# ablation: original MP3 instead of the prepared WAV (writes to a separate out-root!)
$RUN ravi.structure.run_allin1 $COMMON --source original --audio-root /data/mp3 \
     --out-root /out/structure_mp3
```

The container runs as root, so `sudo chown -R $USER /out` afterwards (or rsync with sudo).

Common flags (`ravi/structure/batch.py`): `--split {train,val,test}` (repeatable),
`--track-id ID` (repeatable), `--limit N`, `--source {prepared,original}`, `--sr 44100`,
`--audio-root DIR` (MP3 remap, like `prepare_audio`), `--batch-size`, `--overwrite`,
`--device cuda:0`. allin1 only: `--model`, `--work-dir`, `--keep-byproducts`,
`--multiprocess`. SongFormer only: `--no-rule-post-processing`, `--skip-md5`,
`--songformer-home`.

## Outputs

```
/out/structure/{tool}/{track_id}.json        common schema + "timing" + "meta"
/out/structure/{tool}/_raw/{track_id}.json   the tool's own output, verbatim
/out/structure/{tool}/_failures.jsonl        one JSON line per failure (stage, error, traceback, run_id)
/out/structure/allin1/_work/                 demix/spec scratch (emptied unless --keep-byproducts)
```

* Reruns skip every track whose `{track_id}.json` exists, so a crashed or interrupted run is
  resumed by running the same command; failed tracks have no JSON and are retried.
  `_failures.jsonl` is append-only (filter by `run_id`).
* `timing.wall_s` is the per-track share of the batch wall time (allin1 batches share one
  demucs pass and one ensemble load); `timing.batch_wall_s` is the whole batch.
* `meta`: tool version (allin1 package version / SongFormer git commit), checkpoint repo,
  commit and blob sha256 from the HF cache, device + GPU name, torch/CUDA, package versions,
  input source and sample rate, `RAVI_GIT_SHA`, run id.
* The exit code is 1 if any track failed.

Evaluate (on the laptop, after copying `/out/structure` back next to `structure/human`):

```bash
python -m ravi.structure.eval --human-dir structure/human --tool-dir structure/allin1 \
    --tool allin1 --out eval/structure_allin1.md
```

## Pins and upstream problems

* **allin1** is unmaintained since 1.1.0 (2023-10-10). Its NATTEN import (models/dinat.py:10)
  breaks on NATTEN >= 0.17.5; its madmom dependency is the GitHub master (PyPI madmom 0.16.1 is
  from 2018 and fails on Python >= 3.10 / NumPy >= 1.20). We pin NATTEN 0.17.4+torch240cu124
  (sha256-checked wheel from the NATTEN GitHub release; PyPI only has an sdist that needs nvcc)
  and madmom @ 27f032e built with `--no-build-isolation` against numpy 1.25 (upstream's
  pyproject asks for numpy>2 at build time).
* **all-in-one-fix** no longer exists on PyPI; it was renamed **all-in-one-infer** (3.0.0-3.1.0,
  July 2026, openmirlab), a rewrite that replaces NATTEN with pure-PyTorch attention,
  madmom with `madmom-infer` and demucs with `demucs-infer`. We use the original package so the
  numbers are the published model's, not a reimplementation's.
* **demucs** is pinned to 4.0.1 (2023), not 4.1.0 (2026-07-11, new audio I/O).
* **SongFormer** pins torch 2.4.0, numpy 1.25.0, transformers 4.51.1 etc.; we keep its pins
  for the inference subset. Its inference worker would hang if a track ended within 1024
  samples past a multiple of 420 s (infer.py:194, `continue` without advancing); our port
  breaks out instead (no corpus track is longer than 184 s, so this never triggers here).
* **msaf 0.1.80** declares `enum34`, a Python 2 backport; it is installed but inert (the
  stdlib `enum` precedes site-packages on `sys.path`).

## Regenerating the lock

`requirements-lock.txt` is the joint resolution of `requirements-{torch,common,allin1,songformer}.txt`.
Several pins are sdist-only (demucs 4.0.1, muq 0.1.0, jams 0.3.4, julius 0.2.7, antlr4 4.9.3),
so their metadata is supplied statically instead of building them:

```bash
cat > /tmp/structure-uv.toml <<'EOF'
[[dependency-metadata]]
name = "antlr4-python3-runtime"
version = "4.9.3"
requires-dist = []
[[dependency-metadata]]
name = "jams"
version = "0.3.4"
requires-dist = ["pandas", "sortedcontainers>=2.0.0", "jsonschema>=3.0.0", "numpy>=1.8.0", "six", "decorator", "mir_eval>=0.5"]
[[dependency-metadata]]
name = "julius"
version = "0.2.7"
requires-dist = ["torch>=1.7.0"]
[[dependency-metadata]]
name = "treetable"
version = "0.2.5"
requires-dist = []
[[dependency-metadata]]
name = "demucs"
version = "4.0.1"
requires-dist = ["dora-search", "einops", "julius>=0.2.3", "lameenc>=1.2", "openunmix", "pyyaml", "torch>=1.8.1", "torchaudio>=0.8", "tqdm"]
[[dependency-metadata]]
name = "muq"
version = "0.1.0"
requires-dist = ["einops", "librosa", "nnAudio", "numpy", "soundfile", "torch", "torchaudio", "tqdm", "transformers", "easydict", "x_clip"]
EOF
cd docker/structure
NOEMIT=(); for p in torch torchaudio torchvision triton nvidia-cublas-cu12 nvidia-cuda-cupti-cu12 \
  nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
  nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nccl-cu12 nvidia-nvjitlink-cu12 nvidia-nvtx-cu12; do
  NOEMIT+=(--no-emit-package "$p"); done
uv pip compile requirements-torch.txt requirements-common.txt requirements-allin1.txt requirements-songformer.txt \
  --config-file /tmp/structure-uv.toml --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu124 \
  --exclude-newer 2026-06-01 "${NOEMIT[@]}" --no-annotate -o /tmp/lock.txt
# then replace everything below the header comment of requirements-lock.txt with /tmp/lock.txt
```
