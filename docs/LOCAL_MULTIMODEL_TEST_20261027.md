# Local multi-model engineering tests — 2026-10-27

Machine: Apple M4 Pro, 48 GiB unified memory. All audio processing, training,
checkpoint writing, and generation run on this Mac. Model/dependency downloads
are the only network operations. Python network audit hooks and Hugging Face
offline settings are enabled before loading models. No AWS jobs were launched.

These checks extend the existing SA3 Small benchmark. They do not establish
musical quality, useful personalization, or compatibility with physical 8 GB
hardware. SA3 Medium was subsequently tested locally; see the separate
[Medium benchmark](LOCAL_SA3_MEDIUM_BENCHMARK_20261027.md). Its two clips have
also been added to the shared audition page.

## Data and metadata

The separate native timing collection `daa39073e16449768d3e56f16ceb68b1`
supplies the same four training pieces and one held-out piece as the SA3 test.
Studio's existing `prepare()` and `crop_plan()` functions export 12 crops from
137.04 seconds of training music, with a 15-second crop limit, exact captions,
source boundaries, section IDs, and metadata revision. Audio is normalized to
-16 LUFS with sample-peak headroom at .98. Quiet Explosions is excluded from
training; its caption supplies the audition prompt.

Existing corpus captions are benchmark fixtures, not newly composer-approved
annotations. The original five-piece review collection is not modified.
ACE-Step receives the actual duration of each crop in its conditioning prompt,
the original caption, and instrumental lyrics. Missing key and meter are left
unspecified. Prepared FLOAT WAVs are read with soundfile to avoid a separate
TorchCodec/FFmpeg requirement. The initial zero-duration preprocessing output
is superseded by `ace-tensors-v2` and is not used for training.

## Backends

- **SA3 Small:** packaged MLX worker, rank-8 DoRA, 500 updates; see
  [the earlier benchmark](LOCAL_TRAINING_BENCHMARK_20261027.md).
- **ACE-Step 1.5 base:** official corrected trainer, MPS float32, rank-8 LoRA,
  alpha 16, batch 1, accumulation 1, one epoch / 12 updates, gradient
  checkpointing, AdamW. 5,505,024 trainable parameters. Preprocessing took
  23.41 seconds; training including load/save took 20.81 seconds (14.7 seconds
  for the epoch). Saved adapter: 22,068,928 bytes. All 384 adapter tensors are
  finite; all 192 LoRA B matrices are nonzero. Both original and loaded-adapter
  15-second renders completed in 47.44 seconds combined. Peak process RSS was
  10.91 GiB during preparation, 13.78 GiB during training, and 14.03 GiB during
  rendering. These figures alone rule out this configuration as an 8 GB target.
- **Stable Audio Open 1.0:** Diffusers on MPS float32, all generator/DiT weights
  trainable, frozen T5, duration projection and audio codec. AdamW 1e-5, batch 1,
  gradient checkpointing, uniform cosine-noise velocity objective, 12 requested
  updates. This is full-generator tuning, not adapter training or retraining
  every component of the audio system. All 12 updates completed with finite
  loss and gradient norms. The generator was saved and reloaded from disk before
  the adapted render. The complete successful process (model loading, two
  renders, encoding, training, saving and reloading) took **161.30 seconds**;
  this is not a training-only time. Peak MPS driver allocation was **18.50 GiB**,
  peak active MPS allocation 16.96 GiB, and peak RSS 4.30 GiB. These measurements
  overlap and must not be added. System-wide swap usage grew by 0.29 GiB during
  the run; that observation is not attribution of every swapped page to this
  process. This full-generator configuration is not an 8 GB training option.
  The saved generator contains 1,056,939,136 parameter elements across 445
  tensors; every tensor is finite and differs from its original checkpoint.

The SAO stochastic sampler needed a Mac compatibility shim: Brownian noise
generation runs on CPU with scalar times and bounds covering the final zero
sigma and float32 upper-bound rounding. The scheduler transfers the noise to
MPS. The stock path failed with recursive Brownian interval splitting before
training. Both audition conditions use the same corrected sampler and seed.

## Reproduction and artifacts

The new PyTorch checks are CLI engineering tools, **not yet enabled in the
native Studio training controls**. SA3 remains the app's working training path.
Do not enable a model in the UI solely because a small test completed.

```sh
./.venv/bin/python3 scripts/prepare_multimodel_local_test.py
.local-runtime/torch-env/bin/python scripts/test_local_torch_models.py ace-prepare
.local-runtime/torch-env/bin/python scripts/test_local_torch_models.py ace-train
.local-runtime/torch-env/bin/python scripts/test_local_torch_models.py ace-render
.local-runtime/torch-env/bin/python scripts/test_local_torch_models.py sao --steps 12
./.venv/bin/python3 scripts/summarize_local_model_tests.py
```

Run GPU stages sequentially. Artifacts live in `.local-studio/multimodel-test/`;
logs are `.build/ace-local-*.log` and `.build/sao-local-test.log`. The isolated
environment uses Python 3.12, torch/torchaudio 2.9.1, transformers 4.57.6,
diffusers 0.39.0, PEFT 0.21.2 and torchsde 0.2.6. Exact versions are saved with
the artifacts. Existing Studio dependencies and the native bundle are unchanged.
All six audition outputs are finite, non-silent, stereo, and 15 seconds long.
Playback copies are matched to -18 LUFS. The native Studio regression suite
passes all 17 tests. No subjective listening assessment has been performed.

Pinned source/model revisions:

| Artifact | Revision |
|---|---|
| ACE-Step source | `ca1e85fe9430179831e6bc6be790c332190a3866` |
| ACE shared VAE / Qwen encoder | `19671f406d603126926c1b7e2adc169acbcade22` |
| ACE base generator | `e432212fec32b8965a14ffa57ae653438d6abd14` |
| Stable Audio Open Diffusers weights | `f21265c1e2710b3bd2386596943f0007f55f802e` |

The audition page matches playback loudness and uses the same caption and seed
42. Update counts, architectures and samplers differ (SA3: 8 sampling steps;
ACE/SAO: 50). It is not a controlled ranking. Musical listening and a longer,
held-out evaluation remain necessary before choosing defaults for composers.
The stock SAO pipeline denoises its full 1,024-latent window (about 47.55 seconds)
and returns the requested first 15 seconds. Its rendering time therefore does
not represent an optimized short-window implementation.
