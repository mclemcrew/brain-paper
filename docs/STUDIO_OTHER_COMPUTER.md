# Studio and listening scores on another computer

The `ravi-v2` branch includes the local Studio frontend/backend, corrected ACE-Step XL conditioning, YuE2 acoustic adaptation and semantic-conditioned inference, and listening/scoring tools. Model weights, trained adapters, recordings, generated audio, listener responses and private answer keys are separate local artifacts.

## Pull the code

```sh
git fetch origin
git switch --track origin/ravi-v2
# If the branch already exists locally instead:
# git switch ravi-v2
# git pull --ff-only origin ravi-v2
```

Run the following from the repository root. Generation/training currently requires Apple Silicon macOS and PyTorch MPS. The optional models were exercised on a 48 GB Mac with the 32 GB+ workload profile. Listening-response scoring needs no GPU or model weights.

## Score the balanced listening test

Install Python 3.12 and `uv`, then:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python scripts/local_model_study.py score \
  --responses /absolute/path/to/musical-sketch-responses.json \
  --key /absolute/path/to/balanced-10k-key.json \
  --output /absolute/path/to/balanced-10k-scores.json
```

This scores all three models, including ACE and YuE, using response JSON and its matching private key. It does not need the original study folder or audio. The output must not already exist. Package identity is checked before scoring.

Transfer responses and the private key securely to the scoring computer. The original key is `.local-studio/three-model-study-20261109-corrected/private/balanced-10k-key.json`. Keep it separate from the participant ZIP. No returned participant ratings or scores are supplied by this checkout. `scripts/score_blind_listening.py` handles older caption-source/regeneration tests with a different schema, not this package.

The delivered package is `Ravi-Listening-10k-Balanced-24-Pairs.zip`: 24 pairs, eight per model, four development prompts and two seeds, base versus 10,000 updates. It replaces the uneven 18-pair review. Extract it and open `index.html`. This is development listening, not the separate held-out final evaluation.

## Start Studio

Install `uv`, Python 3.12, Node/npm, Git and `ffmpeg`/`ffprobe`. On Apple Silicon:

```sh
python3 scripts/bootstrap_studio.py
.venv/bin/python -m ravi.local.server --root .local-studio
```

Open the printed loopback URL. This bootstrap installs the Studio/SA3 environment and builds the web interface; it does not install ACE/YuE source checkouts or weights. Native builds also need Rust and Xcode command-line tools; see [the developer guide](LOCAL_STUDIO.md).

## Install ACE and YuE runtimes

Run each clone once in a new checkout; inspect existing directories instead of replacing them. Review upstream code/model licenses before downloading weights. Both packs require approximately 29 GB plus working space; downloads retain a 10 GiB reserve.

```sh
mkdir -p .local-runtime
uv venv --python 3.12 .local-runtime/torch-env
uv pip install --python .local-runtime/torch-env/bin/python \
  -r requirements/studio-torch-macos-py312.txt

git clone https://github.com/ace-step/ACE-Step-1.5.git .local-runtime/ACE-Step-1.5
git -C .local-runtime/ACE-Step-1.5 checkout --detach ca1e85fe9430179831e6bc6be790c332190a3866
git clone https://github.com/multimodal-art-projection/YuE.git .local-runtime/YuE2
git -C .local-runtime/YuE2 checkout --detach 1116bea76032bee5668e5f097294d082fa0b84f0
git clone https://github.com/Starnodes2024/ComfyUI-YuE2-Trainer.git .local-runtime/YuE2-Trainer
git -C .local-runtime/YuE2-Trainer checkout --detach 4578039513304149fdfd1c00a22783f06812997f

.venv/bin/python scripts/setup_study_models.py ace-step-xl
.venv/bin/python scripts/setup_study_models.py yue2
.venv/bin/python scripts/setup_study_models.py ace-step-xl --register .local-studio
.venv/bin/python scripts/setup_study_models.py yue2 --register .local-studio
```

The requirements file records the installed distributions from the working Python 3.12 Mac environment, including Torch 2.9.1 and Transformers 4.57.6. It is a reproducibility snapshot, not a hash-locked release or a completed clean-machine installation test. The wrapper imports the pinned source trees directly; do not install their default dependency sets over this environment.

Registration writes absolute paths for this computer. Rerun it after moving checkouts or changing stores; do not copy another computer's `backends/*.json` unchanged. For the native app, register against its actual store (normally `~/Library/Application Support/rAvI Studio`) and rebuild the app. `git pull` does not update an installed app bundle.

In Studio, choose the 32 GB+ workload and optional model, prepare a reviewed training/validation split, then train or generate. Trained adapters and historical study state require a separate artifact transfer. The study scripts preserve run IDs and some original absolute paths; they are not a portable restore tool. New collections can be created directly in Studio.

ACE uses corrected unpadded conditioning and requires config provenance on new adapters; legacy pre-fix adapters are rejected. YuE adapts the acoustic NAR model while freezing the semantic composer; semantic-conditioned playback is a transfer evaluation of text-conditioned training. Optional backends save adapter weights, not optimizer state, so exact training continuation is not implemented.

## Verify without running full models

```sh
.venv/bin/python -m pytest -q ravi/tests/test_local_model_study.py ravi/tests/test_render_provenance.py ravi/tests/test_pilot_readiness.py
npm --prefix desktop run check
npm --prefix desktop run build
```

Audit documents retain historical failures and decisions. Use this handoff for current setup and artifact receipts for actual run/package status.
