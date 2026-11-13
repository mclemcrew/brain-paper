# Actual 100-recording local training run

Status: **completed_listening_pending**. Source of truth: [run report](../.local-studio/representative-training-20261103/report.json).

## Scope and authorization

This run uses exactly **100 selected recordings for training**, with **20 separate comparison recordings excluded from preparation and optimization**. It starts a fresh SA3 Small adapter. It does not continue the earlier two-recording adapter. The selected list was explicitly authorized by the user after reviewing the corpus proposal.

Machine-caption drafts were authorized for this experiment without full listening review. No claim is made that 120 recordings were manually verified. The isolated project's legacy `reviewed=True` flag grants training permission; `listener_verified=False`, metadata source, provenance, and the frozen report record the distinction. Do not interpret that legacy flag as a completed human annotation audit. The run uses inherited prose captions, without inventing additional structured attributes.

## Actual data

- Training: 100 recordings, **3,507.168 decoded seconds (58.45 minutes)**.
- Comparison: 20 recordings, **583.392 decoded seconds (9.72 minutes)**.
- Planned source excerpts: 299, each up to 15 seconds.
- Verified prepared excerpts: 299.
- Verified training source count in preparation: 100.
- Exact decoded duplicates: none among the 120 imported working files.
- Family grouping: title-derived and provisional; musical near-duplicates are not ruled out.

The earlier selection report used overstated MP3 header durations. Actual import reads to decoded EOF and creates working WAVs; all training boundaries use those lengths. The selected list was not silently replaced. Five selected training recordings are shorter than 15 seconds and contribute shorter excerpts. The original feature selection's header-based sampling locations are a known limitation; this is a diversity-oriented selection, not verified genre balance.

## Recipe

SA3 Small, local MLX packaged worker, rank-8 DoRA, batch one, learning rate 1e-4, seed 42, full-mask training, frozen duration conditioner, no conditioner adapter, no caption augmentation, gradient checkpointing. One continuous run of **1,000 updates**, saving at 250, 500, 750, and 1,000. With 299 prepared excerpts this is approximately 3.34 nominal passes. This is adapter training, not full-weight fine-tuning. The 8 GB workload profile was run on the recorded 48 GB Mac; it is not physical 8 GB validation.

All processing stages run through the app's network-denied worker. Installed weights were reused locally. There were no AWS jobs or new model downloads. The native app's existing collections were not changed; this run has its own store and frozen selection/project manifests.

## Timing and listening

Training job elapsed: 389.69 seconds.
Stage timings: {"prepare": 9.93, "encode": 19.5, "train": 360.22}.
Total workflow elapsed: 453.82 seconds.
Generated samples: 18 of 18 planned.

The listening comparison uses three predeclared prompts, seeds 42 and 173, and original / step-250 / step-1,000 conditions. Each output is 15 seconds, 44.1 kHz stereo, eight sampling steps, adapter strength one when applicable. Prompt text was frozen before training and is listed in the report. Audition copies are loudness-matched within each trio; condition identities are independently randomized per group. Original exports are retained. This is an exploratory checkpoint comparison, not a structured-versus-prose ablation or an unbiased estimate of corpus-wide performance.

[Open the listening comparison](../.local-studio/representative-training-20261103/listening/index.html).

## Artifacts

- [Actual imported filenames, roles, durations, and captions](../.local-studio/representative-training-20261103/actual-imported-corpus.csv)
- [Frozen source selection](../.local-studio/representative-training-20261103/selection-frozen.json)
- [Frozen imported project](../.local-studio/representative-training-20261103/project-frozen.json)
- [Decoded-identity audit](../.local-studio/representative-training-20261103/decoded-identity-audit.json)
- Reproduction script: `scripts/train_selected_corpus.py` (refuses to overwrite this run store).

The previous timing and listening results from two or four training recordings are separate experiments. This report records the actual 100-recording run. Musical benefit remains to be established by listening.


## Composer listening results, received 3 November 2026

Original feedback timestamp: 2026-11-04T03:37:42.565Z. Preserved as `listening/composer-feedback.json`; label mapping is in `composer-feedback-resolved.json`.

| Group | Feedback resolved to model condition |
| --- | --- |
| Acoustic guitar, seed 42 | Original preferred; step 250 called mushy; step 1000 strongly disliked with an end-noise report. |
| Acoustic guitar, seed 173 | All broadly acceptable, but end noise again reported for step 1000. No exclusive winner. |
| Piano/strings, seed 42 | Original and step 1000 acceptable. No exclusive winner. |
| Piano/strings, seed 173 | Timing issue reported for step 1000. No explicit ranking of the other conditions. |
| Electronic, seed 42 | Original good; both adapted conditions called unusable. |
| Electronic, seed 173 | Blank; unreviewed. |

There are two explicit preferences, both for the original model, and no explicit preference for an adapter. These are five nonempty qualitative responses from one listener, not six forced-choice trials; do not report a win rate over all six groups. The 1000-update adapter has repeated end-noise reports on both acoustic seeds plus a timing issue on one piano/strings seed. The 250-update adapter also has negative reports, so later-checkpoint overtraining alone is not an established explanation.

This test does not demonstrate a useful adaptation benefit. Keep the original model as the default and retain the adapters as experimental artifacts. Do not prescribe additional training from these results. Next investigate the shared training/loading/rendering path and the reproducible tail artifacts before spending more compute on the same recipe. Caption errors, data selection, update strength, and implementation mismatch remain hypotheses; this listening test does not distinguish them. No new run was launched in response to the notes.
