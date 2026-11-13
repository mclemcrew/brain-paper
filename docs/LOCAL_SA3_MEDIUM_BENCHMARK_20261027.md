# SA3 Medium local benchmark — 2026-10-27

Completed on Apple M4 Pro, 48 GiB RAM through Studio's packaged MLX worker.
Processing stages ran with macOS network access denied. The explicit model
download used the optimized-weight revision
`08b17423649b5714b22eab20f96bf00751f2358a`; runtime revision
`77e0398c26f7d22d801ec1bb036307e8b231f741`.

The separate store `.local-studio/medium-test-store` contains project
`28301c8a3879472baaa668be76515658`. The original native composer review collection
was verified byte-for-byte unchanged. The same four training pieces supply
137.04 seconds of audio; Quiet Explosions remains held out. Existing captions
are benchmark fixtures, not newly verified composer annotations.

Medium used the existing 16 GB+ workload profile: rank-16 DoRA, batch 1,
30-second crops, frozen duration conditioner, no caption augmentation,
full-mask training, gradient checkpointing and learning rate 1e-4. Preparation
yielded eight crops. This differs from Small's twelve 15-second crops and is
not a controlled architecture comparison or a replication of the cloud
47-second mixed-inpainting experiment. Codec alignment trims crops to whole
4,096-sample latent frames.

| Stage | Elapsed |
|---|---:|
| Prepare | 1.56 s |
| Encode | 6.25 s |
| Train updates 1–20 | 29.17 s |
| Continue updates 21–100 | 100.58 s |
| Base 15-second render | 4.20 s |
| Adapted 15-second render | 9.93 s |
| Entire benchmark with verification/handoffs | **152.90 s** |

Training stages total 129.75 seconds, approximately 1.2 seconds per update
after startup. Continuation restores adapter weights and step count, not
optimizer state. Both checkpoints have 684 finite tensors and are about
43.2 MB each. The step-100 adapter was loaded by a separate generation worker.

Peak MLX training allocation was **9.273 GiB**; sampled peak process RSS across
the run was **11.029 GiB**, during adapted generation. These measurements
overlap and must not be added. No increase in system swap usage was observed.
This configuration exceeds an 8 GB target. The 16 GB workload label is not
proof of physical 16 GB machine compatibility; testing used 48 GiB hardware.

Both renders are finite, non-silent, 15-second stereo audio at 44.1 kHz, with
the held-out caption, seed 42, eight sampling steps and adapter strength 1.
The generic generation job's `steps: 1000` field is a training default, not
its sampler count. The adapted raw decoder output exceeded full scale; the
existing FLOAT-WAV exporter applied headroom gain rather than clipping.
Listening copies are matched to -18 LUFS. Musical quality and personalization
benefit remain unassessed.

The packaged training log also contains a multiprocessing resource-tracker
argument warning from the frozen executable. Both training workers completed
successfully and saved finite checkpoints; the packaging warning remains a
separate follow-up, not evidence that training failed.

Reproduce:

```sh
./.venv/bin/python3 scripts/benchmark_composer_training.py \
  --model sa3-medium --steps 100 --store .local-studio/medium-test-store
```

The tested model weights are hard-linked into the native Studio model folder,
so Medium is available without duplicate weight storage. The test project and
adapters remain in the separate benchmark store.

Artifacts:

- `.local-studio/training-benchmark-sa3-medium-20261027-182231/listen.html`
- `.local-studio/training-benchmark-sa3-medium-20261027-182231/report.json`
- `.local-studio/training-benchmark-sa3-medium-20261027-182231/checkpoint-verification.json`
- `.local-studio/multimodel-test/listen.html` (all eight comparison clips)
- `.build/sa3-medium-local-benchmark.log`
- [Tracked report](local-sa3-medium-benchmark-20261027.json)

## Follow-up listening test

Prepared `.local-studio/medium-listening-20261027-192540/index.html` using
`scripts/build_medium_listening_test.py`. Three new prompts (acoustic guitar,
electronic bass/percussion, and piano/bells/woodwind) each use two new seeds,
yielding six base-versus-step-100-adapter pairs. A/B assignments and trial
order are randomized; base appears as A in three pairs and B in three.
Both conditions use 15 seconds, eight sampling steps, and the same seed per
pair. Twelve successful local renders and level matching took 78.58 seconds.
All playback files target -18 LUFS without peak clipping.

The interface collects 1–5 caption-fit, coherence, and usefulness ratings for
both versions, plus preference (A/B/tie/neither) and optional notes. Ratings
persist in browser storage and can be exported as JSON. Reveal is disabled
until all six pairs are rated; revealing locks ratings and exports the decoded
results. Version identity is hidden in normal UI use, not secured against
inspection of the local source/provenance. This is an exploratory, single
composer check, not a controlled population study or proof of personalization.

UI playback, mutually exclusive players, navigation and persistence were
checked in a separate QA session. `node scripts/check_listening_ui.mjs` verifies
the incomplete-rating gate, partial export without labels, completion,
preference totals, reveal locking, persistence and decoded export. The actual
session was opened at pair 1 with zero ratings. Listener results remain pending;
no synthetic QA ratings are included in the actual test.
