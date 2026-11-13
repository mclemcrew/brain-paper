# Local composer studio

The new app lives in `desktop/` and `ravi/local/`. Existing `web/`, AWS research scripts, paper results, and checkpoints remain separate. This is an experimental Apple Silicon pilot, not a validated 8 GB release.

For current ACE-Step XL / YuE setup and scoring on another machine, start with [Studio on another computer](STUDIO_OTHER_COMPUTER.md). The optional runtimes are separate from the SA3 bootstrap below.

## Run and build

Developer prerequisites: Apple Silicon macOS 13.3+, Python 3.12, uv, Node/npm; Rust and Xcode command-line tools for the native wrapper.

```sh
python3 scripts/bootstrap_studio.py
.venv/bin/python -m ravi.local.server --root .local-studio
```

Open the printed loopback URL. `npm run dev` alone is not the app: the Python server injects its session token and provides project operations. Build the standalone app with:

```sh
.venv/bin/python scripts/build_studio.py
```

Output: `desktop/src-tauri/target/release/bundle/macos/rAvI Studio.app`. It bundles Python, MLX, Basic Pitch's ONNX model, and the interface. Stable Audio weights are explicit downloads in Setup, not bundled. The local build is ad-hoc signed; public distribution still needs release signing/notarization and third-party notice review. The app uses its OS application-data directory; developer runs can use `.local-studio`. These are separate stores.

The bootstrap pins the Stable Audio source commit in `ravi/local/catalog.py`. Basic Pitch 0.4.0 is installed without its legacy TensorFlow dependencies because that dependency set excludes Python 3.12; our MIDI extra supplies the ONNX dependencies. Rust and npm lockfiles capture the native/frontend resolution. Python dependencies still need a release lock and clean-machine reproduction before distribution.

For a first-time composer, start with [Your first collection](COMPOSER_QUICKSTART.md). The [November onboarding audit](ONBOARDING_AUDIT_20261103.md) records fixes and remaining release gates.

## Composer workflow

1. Create a collection and import recordings. Importing copies the original; exact duplicates are detected by SHA-256. MP3 and OGG imports also get a floating-point working WAV decoded to actual EOF. Playback and edits use that fixed reference. No original file is modified.
2. Review descriptions and piece families. A filename-derived family is a suggestion, not reliable duplicate detection. Reserve validation pieces; every alternate in a family follows the same split. Imported tags and locally estimated tempos remain editable. There is no automatic cloud captioner.
3. Choose the lighter workload and Small model. Run a 20-step calibration, then train. One worker runs at a time. Preparation and codec encoding are cached by a hash of the collection and recipe. Validation audio is excluded from preparation and training.
4. Generate with the base and personal model using the same direction, seed, and duration. Audition each version. “Keep” is reversible. Validation is currently a manual listening task; no automatic quality score or early stopping is claimed.
5. Select a source and enter passage boundaries to edit. Only the selected decoded samples are replaced; 50 ms fades lie inside the region. WAV exports preserve the source sample rate and channel count for edits. They are new floating-point WAV files, not byte-identical copies of compressed source containers.
6. Convert source audio to an editable MIDI draft with Basic Pitch. Note bounds and optional sixteenth-note quantization are available. Inspect its piano-roll preview and export to the DAW. Transcription is best treated as a draft, particularly for polyphonic mixtures. Native exports use a save dialog; browser exports use browser download behavior.

## Local processing and storage

The Tauri shell starts a loopback-only service with a random session token. Host, origin, and cross-site requests are checked. The UI loads no external fonts, scripts, or analytics. Asset URLs carry a session token, and access logs are disabled. Native navigation stays on the app's loopback origin.

Training, encoding, rendering, tempo analysis, and transcription use short-lived subprocesses. On macOS these run through `sandbox-exec` with network access denied, plus Python socket audit hooks and offline Hugging Face settings. If the isolation helper is unavailable, processing fails closed. The installer is the only network-enabled worker. Downloads record the resolved model revision and SHA-256 hashes. Credentials supplied in Setup are transient and are not written into requests or command lines. Dependency/model downloads necessarily contact their upstream hosts; composer audio is never sent to them.

Project JSON and job records are replaced atomically. Assets are referenced within their project directory. Jobs interrupted by an app restart are marked interrupted. Checkpoints are offered only after the job stops and the safetensors file validates. Stop sends SIGINT, allows up to 20 seconds for saving, then terminates the worker. Previously saved checkpoints survive; an in-progress write is not guaranteed. Continuation restores weights and step count, **not optimizer state**. Closing the desktop shell closes the service's parent pipe and requests worker shutdown.

## Model and memory boundaries

| Capability | Implementation | Validation boundary |
|---|---|---|
| SA3 Small local training/rendering | Official pinned MLX runtime; rank 8, batch 1, gradient checkpointing, frozen duration conditioner, 15 s training crops, up to 30 s rendering | Physical 8 GB validation pending |
| SA3 Medium | Same adapter with 16 GB+ workload, rank 16, 30 s training crops, up to 60 s rendering | Research-adapter compatibility and quality need separate validation |
| ACE-Step 1.5 XL base | Optional pinned Torch/MPS runtime, corrected conditioning, rank-8 LoRA | Corrected 10k run completed on a 48 GB Mac; clean-machine installation remains unverified |
| YuE2-3B | Optional pinned Torch/MPS runtime; NAR acoustic LoRA, frozen semantic composer | 10k run completed on a 48 GB Mac; text-conditioned training with semantic-conditioned playback is an experimental transfer evaluation |
| Audio-to-MIDI | Bundled Basic Pitch ONNX, CPU | Not a direct symbolic generative model |
| Windows/Linux, VST3/AU | Future work | No implemented plug-in or cross-platform ML backend |

The MLX memory limits (4.5 GB / 10 GB) constrain MLX allocations, not the whole machine. Process RSS and system swap growth are recorded, but unified GPU memory and OS pressure require physical-device measurements. A 48 GB Mac running the lighter profile does not simulate an 8 GB Mac. One model worker runs at a time; the server owns no model allocation. Close memory-heavy applications for initial testing.

The local trainer uses upstream's full-mask recipe. It does **not** reproduce the paper's mixed mask schedule. Section-edit retention, dataset-size requirements, convergence, and composer preference must be evaluated before defaults are considered stable. A two-step smoke test checks execution only.

## Verification and release gates

```sh
.venv/bin/python -m pytest ravi/tests/test_local_studio.py -q
npm --prefix desktop run check
npm --prefix desktop run build
# Requires Small weights already installed; never downloads automatically:
.venv/bin/python scripts/smoke_studio.py --root .local-studio
```

The smoke creates three synthetic-tone pieces, a leak-safe split, base generation, a tiny training run, adapter generation, passage editing, and MIDI transcription. It writes `.local-studio/smoke-report.json` with hardware, wall times, RSS, swap growth, stages, and errors. It is not a music-quality experiment.

Before release, run on a physical 8 GB Apple Silicon Mac with internet disconnected: import, preparation, encoding, training to a useful checkpoint, same-seed base/adapter audition, passage edit, MIDI, WAV/MIDI export, cancel/restart, and checkpoint continuation. Record OS/chip, free disk, peak process memory, memory pressure, swap growth, latency, training time, and any OS termination. The desired overnight training budget is at most 12 hours; the app enforces a 12-hour job limit, but usefulness within that time is unproven.

Then run the planned six-composer pilot, including Michael and Ravi: observe unassisted collection preparation, metadata correction, checkpoint selection, constrained editing, and DAW export. Record completion, assistance, recoverability, perceived musical control, and preference against the base model. Do not substitute task completion or visual polish for musical utility.

## Interface rationale

The new interface separates source review, personalization, composition, and setup. It exposes musical direction, audition, passage bounds, and reversible version choice; advanced MIDI controls are disclosed on demand. These are design hypotheses informed by the earlier research discussion, not demonstrated usability findings. Composer testing should decide whether this staged structure helps or creates friction. The existing canvas was not redesigned in place.

Technical references: [official Stable Audio 3 MLX runtime](https://github.com/Stability-AI/stable-audio-3/tree/main/optimized/mlx), [Basic Pitch](https://github.com/spotify/basic-pitch), and [Tauri native webview/download API](https://docs.rs/tauri/latest/tauri/webview/struct.WebviewWindowBuilder.html).

## Recorded implementation validation

See `local-studio-validation.json` for the measured results. On the development Mac (48 GB Apple Silicon), all 823 repository tests passed with five skips. The native app built and its collection/composition screens were inspected. The packaged worker completed base generation, two-step training, adapter generation, passage editing, and MIDI export with macOS worker networking denied. The packaged training run took 17.96 seconds including preparation and encoding; short renders took 2.64–3.16 seconds. These synthetic-tone checks demonstrate execution, not useful personalization.

Checkpoint continuation reached step 3; cancellation retained a valid step-5 checkpoint. Reproduce these packaged checks after installing Small weights:

```sh
.venv/bin/python scripts/smoke_studio.py --root .local-studio --worker-binary .build/dist/ravi-local/ravi-local
.venv/bin/python scripts/check_studio_lifecycle.py
```

Worker RSS and MLX allocation peaks are distinct measurements and must not be added as if they were disjoint. Neither replaces physical-device memory-pressure testing.

## Real Ravi corpus test (2026-10-23)

The real-data acceptance run is documented in `LOCAL_STUDIO_RAVI_TEST.md`. It found and fixed compressed-audio length handling and hard clipping in the upstream WAV exporter. Generated WAVs now use floating-point samples and apply sample-peak headroom before writing, with raw peak and gain recorded on each asset. This is not a true-peak limiter or a guarantee of perceptual quality. Edits retain unchanged original samples outside the selected region, including any pre-existing over-range samples. The audio-preparation cache recipe is now v2; old compressed-audio caches are not reused.

## Metadata review update (2026-10-25)

See [Local metadata and section review](LOCAL_STUDIO_METADATA.md) for the new review workspace, optional offline CLAP draft tagger, coarse acoustic boundaries, metadata approval, and section-aware training contract. Existing pilot collections must have their training metadata approved before starting a new run. Collection notes no longer substitute for per-piece captions.
