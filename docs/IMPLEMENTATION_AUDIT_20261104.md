# Local fine-tuning implementation audit — 4 November 2026

The current listening evidence does not establish a benefit from the 100-recording fine-tune. The original model remains the comparison baseline. This audit found a concrete adapter-target configuration error; it has not established that correcting it will fix the audible failures.

## Scope and evidence

Three independent adversarial reviews covered data preparation and metadata, the training wrapper and pinned upstream implementation, and adapter loading, generation, export, and listening comparisons. This was a code and artifact audit, not a new training run or a new listening study. It does not certify every part of the repository.

The completed run used exactly 100 training recordings (58.45 decoded minutes), 299 prepared latent excerpts, and 20 separate comparison recordings (9.72 minutes). All 100 training sources appear in the latent sidecars. No comparison source leaked into training, and all sidecar captions match their frozen source captions. Machine captions were not independently verified for musical accuracy.

The saved feedback contains five nonempty qualitative responses and one blank response. Two responses explicitly favor the original; none explicitly favor an adapter. These are not six forced-choice trials and should not be reported as a six-trial win rate.

## Confirmed defects and corrections

1. **Adapter targets.** Passing `--exclude seconds_total` replaced the upstream protected list. The completed run adapted 192 DiT layers, including 52 layers the reference recipe excludes. The corrected recipe restores all nine exclusions and keeps the duration conditioner frozen. Future runs target 140 DiT layers. A versioned recipe records the effective optimizer and target configuration and prevents old checkpoints from continuing under a changed recipe. Old checkpoints remain available for generation and comparison.
2. **Permission versus review.** The batch-training script marked unverified captions as reviewed to authorize training. Future imports keep `reviewed=False` and use separate explicit permission bound to audio and metadata content. Edits invalidate that permission; preparation and readiness disclose unverified authorized tracks. Historical records are retained unchanged, including their misleading legacy reviewed flag.
3. **Generation accounting.** Generation jobs inherited a generic `steps=1000` field while the renderer actually used eight sampling steps. New generation jobs record eight steps and the worker writes `effective-inference.json`, including effective duration, seed, dtype, guidance, and adapter strength.
4. **Partial adapter loading.** Upstream permits missing targets with warnings. The local wrapper now rejects invalid or incomplete adapter application before rendering. This was not the observed run's failure: all twelve adapted renders loaded all 192 layers.
5. **Selection reproducibility.** The selection script now requires a new output directory and refuses overwrite. MP3 duration handling uses decoded EOF rather than unreliable header frame counts. The previously approved selection remains frozen; five selected training recordings are shorter than the intended 15-second threshold. This limits the selection procedure but does not establish an audio-quality cause.

## Findings that constrain the diagnosis

Training on BASE and applying adapters to ARC is explicitly supported upstream. That checkpoint distinction is not itself a bug. See the [official MLX documentation](https://github.com/Stability-AI/stable-audio-3/blob/main/optimized/mlx/README.md); the audit used the locally pinned source at `77e0398c26f7d22d801ec1bb036307e8b231f741`.

The unexpected extra targets are nevertheless concerning. A hypothetical zero-update DoRA transfer changes the ARC output projection by 5.74% in relative weight norm because DoRA carries magnitudes from BASE. This is a weight-space observation, not proof of an audible cause.

The final acoustic renders have large decoder peaks near their endings before export attenuation. Final-second RMS is 6.2 and 3.2 dB above the preceding audio; corresponding original outputs decay by 16.7 and 33.4 dB. Audition copies apply uniform gain accurately. The writer and listening normalization did not create the localized endings. No fade was added to conceal them.

206 full excerpts contain 162 latent frames with 161 marked valid after upstream codec alignment. Whether that boundary convention contributes to the endings remains untested. Whole-recording captions repeated across excerpts, uncertain family grouping, limited duration, and heterogeneous musical content also remain plausible limitations. More updates alone are not justified by this evidence.

## Verification and next experiment

Local regression tests cover protected targets, stale continuation rejection before model loading, actual sampling-step accounting, explicit metadata permission, and invalid/partial adapter loading. Final checks: **83 local Python tests passed**, **7 interface workflow tests passed**, and Svelte reported **zero errors and warnings**. The native macOS app rebuilt successfully; its packaged worker rejects a stale training recipe before loading models. Adapter integration tests use the real pinned parser and Small/Medium loader functions with tiny checkpoints and a NumPy substitute for MLX; they do not establish end-to-end generated-audio quality. The running app must be restarted to use the rebuilt executable.

A useful next experiment isolates the target correction: identical corpus, captions, seed, update budget, and generation settings, with protected targets restored. Include an untouched ARC baseline, a zero-update adapter transfer control, and the old adapter at matched strengths and durations. Evaluate ending behavior as well as composer preference. This audit did not launch that experiment or establish improved music quality.

Supporting artifacts:

- `docs/DATA_AUDIT_20261103.md`
- `.local-studio/implementation-audit-20261103/training-adversarial-review.md`
- `.local-studio/implementation-audit-20261103/probe_dora_transfer.py` and `.json`
- `scripts/audit_listening_renders.py`
- `.local-studio/representative-training-20261103/audit/render-metrics.json`
