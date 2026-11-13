# Structure baselines image (allin1 + SongFormer)

One CUDA image that runs both structure tools over the corpus and writes the common
schema of `ravi/structure/schema.py`:

| module | tool | upstream | default input |
|---|---|---|---|
| `ravi.structure.run_allin1` | All-In-One `allin1==1.1.0` (8-fold `harmonix-all` ensemble) | PyPI + mir-aidj/all-in-one @ 18e7890 | original MP3 (`{audio-root}/{audio_filename}`) |
| `ravi.structure.run_songformer` | SongFormer (`SongFormer.safetensors`, HX-8Class head) | ASLP-lab/SongFormer @ 139b2aa (git, no pip package) | original MP3 (`{audio-root}/{audio_filename}`) |

**Input source.** Both models were trained on normal-loudness commercial masters; the
prepared WAVs (-16 LUFS, <= -1 dBTP) are ~5 dB quieter than ours (~-11 LUFS). So:

* **primary run**: `--source original` (the default), all splits;
* **ablation**: `--source prepared --sr 44100` on `--split val`, for both tools, into a separate
  `--out-root`.

`meta.source` records which; with prepared input each doc's `meta.prepared_params` is the WAV
sidecar's `params` (`params_version`, target, ceiling, resampler, source size). For allin1 on
MP3s note demucs' `--clip-mode rescale`: stems of masters that exceed full scale are scaled
down per stem (see `run_allin1`'s docstring); the ablation measures that together with loudness.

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
/data/mp3/*.mp3                    # the masters, named as the manifest's audio_filename (--audio-root /data/mp3)
/data/prepared/44100/*.wav[.json]  # ablation only: python -m ravi.data.prepare_audio --sr 44100 (WAV + sidecar)
/out/                              # results: /out/structure/{allin1,songformer}/
~/structure-cache/                 # weights: mounted at /cache (HF_HOME=/cache/hf, TORCH_HOME=/cache/torch)
```

e.g. from the laptop:

```bash
BOX=ubuntu@$(cat infra/.gpu_box_ip)
ssh $BOX 'sudo mkdir -p /data/prepared /out && sudo chown -R $USER /data /out'
rsync -a manifests $BOX:/data/
rsync -a /path/to/the/mp3s/ $BOX:/data/mp3/        # the directory of the manifest's audio_path
rsync -a prepared/44100 $BOX:/data/prepared/       # ablation only (WAVs and their .wav.json sidecars)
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
| allin1 | HF `taejunkim/allinone` | `379e5fd010b3` (allin1's loader asks for `main`; the runner pins it) | `harmonix-fold{0..7}-*.pth` |
| allin1 | `dl.fbaipublicfiles.com/demucs/hybrid_transformer/` (torch hub, `TORCH_HOME`) | demucs 4.0.1 | `955717e8-8726e21a.th` (htdemucs) |
| SongFormer | HF `ASLP-lab/SongFormer` | `a75880ed1b73` | `SongFormer.safetensors` (md5 `5a24800e...`) |
| SongFormer | HF `minzwon/MusicFM` | `4513b38bc25a` | `msd_stats.json`, `pretrained_msd.pt` (md5 checked) |
| SongFormer | HF `OpenMuQ/MuQ-large-msd-iter` | `0562a57814f6` | `config.json`, `model.safetensors` (sha256 `273febab...81ccb7a6` checked) |
| SongFormer | HF `facebook/wav2vec2-conformer-rope-large-960h-ft` | `6b36ef01c644` (MusicFM's constructor asks for `main`; the runner pins it) | `config.json` |

The SongFormer md5s are checked against `src/SongFormer/ckpts/md5sum.txt` from the pinned
repo, and MuQ's `model.safetensors` against the Hub's LFS sha256 (upstream has no md5 for it),
on every start (`--skip-md5` skips both); `meta.md5_verified` says whether every file was
checked and matched. After prefetching, run with `-e HF_HUB_OFFLINE=1` so nothing is
re-resolved mid-run (pinned commits resolve from the cache offline).

## Run

```bash
RUN="docker run --rm --gpus all --shm-size 8g -e HF_HUB_OFFLINE=1 \
     -v /data:/data:ro -v /out:/out -v $HOME/structure-cache:/cache ravi-structure"
COMMON="--manifest /data/manifests/tracks.parquet --splits /data/manifests/splits.json"

# smoke test: 3 tracks each (a separate out-root, so the primary run starts clean)
$RUN ravi.structure.run_allin1     $COMMON --audio-root /data/mp3 --out-root /out/smoke --limit 3
$RUN ravi.structure.run_songformer $COMMON --audio-root /data/mp3 --out-root /out/smoke --limit 3

# primary run: original MP3s, all splits
$RUN ravi.structure.run_allin1     $COMMON --audio-root /data/mp3 --out-root /out/structure --batch-size 16
$RUN ravi.structure.run_songformer $COMMON --audio-root /data/mp3 --out-root /out/structure

# loudness ablation: prepared -16 LUFS WAVs, val split, both tools, separate out-root
ABL="--source prepared --prepared-root /data/prepared --sr 44100 --split val --out-root /out/structure_prepared"
$RUN ravi.structure.run_allin1     $COMMON $ABL --batch-size 16
$RUN ravi.structure.run_songformer $COMMON $ABL
```

The container runs as root, so `sudo chown -R $USER /out` afterwards (or rsync with sudo).

Common flags (`ravi/structure/batch.py`): `--split {train,val,test}` (repeatable),
`--track-id ID` (repeatable), `--limit N` (>= 0), `--source {original,prepared}` (default
original), `--sr 44100`, `--audio-root DIR` (MP3 remap `{DIR}/{audio_filename}`, like
`prepare_audio`; needs the manifest's `audio_filename` column), `--batch-size`, `--overwrite`,
`--max-consecutive-failures N` (default 10; 0 = never stop), `--device cuda:0`,
`--require-cuda` / `--no-require-cuda` (default on: refuse to run without CUDA rather than
fall back to CPU). An empty selection, a split listing ids the manifest lacks, or an unknown
`--track-id` is an error. allin1 only: `--model`, `--work-dir`, `--keep-byproducts`,
`--multiprocess`. SongFormer only: `--no-rule-post-processing`, `--skip-md5`,
`--songformer-home`.

## Outputs

```
/out/structure/{tool}/{track_id}.json        common schema + "timing" + "meta"
/out/structure/{tool}/_raw/{track_id}.json   the tool's own output, verbatim
/out/structure/{tool}/_failures.jsonl        one JSON line per failure (stage, error, traceback, run_id)
/out/structure/{tool}/_run/config.json       the run configuration (meta minus run_id / host)
/out/structure/allin1/_work/                 demix/spec scratch: a fresh temp dir per call, removed after;
                                             with --keep-byproducts _work/{input fingerprint}/, kept
```

* Reruns skip every track whose `{track_id}.json` exists, so a crashed or interrupted run is
  resumed by running the same command; failed tracks have no JSON and are retried.
  `_failures.jsonl` is append-only (filter by `run_id`).
* Resume guard: the first run writes `_run/config.json` (tool, checkpoints and their cache
  commits/blobs, packages, image, input source and sidecar params, ...). A later run whose
  configuration differs is refused with the differing keys listed; `--overwrite` then deletes
  the old docs and `_raw/` and starts over (with a matching configuration it only reruns the
  selected tracks). Docs without a `config.json` (older runs) are refused the same way.
  It lives in `_run/` because `ravi.structure.eval` reads every top-level `*.json`.
* `--keep-byproducts` refuses a non-empty `_work/{fingerprint}/` unless `--overwrite`, which
  empties it: allin1 silently reuses any stems/spectrograms it finds there by file stem. The
  fingerprint covers the input source, sample rate, input directories and sidecar params.
* A doc is written only if it passes a sanity check: at least one segment, and the last
  segment ends within 1.0 s of the input duration (`meta.duration_source`: `input_file` =
  soundfile on the actual input, `manifest` = fallback). Otherwise the track is a failure with
  stage `check` (its `_raw/` output is kept).
* `_raw/` for SongFormer: `segments` (= upstream's `{stem}.json`, what the doc is made from),
  `segments_before_rule_post_processing` (the same decoding without the rules) and
  `n_samples_24k`.
* `timing.wall_s` is the per-track wall time: for allin1 the batch wall time divided by the
  tracks that actually ran (batches share one demucs pass and one ensemble load); for SongFormer
  each track's own time. `timing.batch_wall_s` is the whole batch, `batch_ran` the tracks that
  ran in it.
* `meta`: tool version (allin1 package version / SongFormer git commit), checkpoint repo, pinned
  revision, commit and blob sha256 from the HF cache (`error` if a file was not in the cache),
  `md5_verified` (SongFormer), device + GPU name, torch/CUDA, package versions, `source` and
  `input_sr`, per-track `input_path`, `input_bytes`, `duration_source` and (prepared)
  `prepared_params`, `RAVI_GIT_SHA`, image tag, run id.
* After `--max-consecutive-failures` failed tracks in a row the run stops (`ABORTED` in the
  summary line). The exit code is 1 if any track failed or the run aborted; a refused resume
  exits with an error before any track runs.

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
* **SongFormer** pins torch 2.4.0, numpy 1.25.0, transformers 4.51.1 etc. We keep its pins for
  every package we install directly (`requirements-songformer.txt`), but not for transitive
  dependencies its full list also pins: the joint lock has tokenizers 0.21.4 (upstream 0.21.1),
  audioread 3.1.0 (3.0.1), joblib 1.5.3 (1.4.2) and pillow 12.2.0 (11.1.0); the
  training-only packages are dropped. Its inference worker would hang if a track ended within 1024
  samples past a multiple of 420 s (infer.py:194, `continue` without advancing); our port
  breaks out instead (no corpus track is longer than 184 s, so this never triggers here).
* **msaf 0.1.80** declares `enum34`, a Python 2 backport; it is installed but inert (the
  stdlib `enum` precedes site-packages on `sys.path`).

## Regenerating the lock

`requirements-lock.txt` is the joint resolution of `requirements-{torch,common,allin1,songformer}.txt`.
Several pins are sdist-only on PyPI (demucs 4.0.1, dora-search 0.1.12, muq 0.1.0, jams 0.3.4,
julius 0.2.7, antlr4-python3-runtime 4.9.3), so their metadata is supplied statically instead of
building them (treetable, a dora-search dependency, ships a wheel since 0.2.6):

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
name = "dora-search"
version = "0.1.12"
requires-dist = ["omegaconf", "retrying", "submitit", "treetable", "torch"]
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
