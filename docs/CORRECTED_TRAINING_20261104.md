# Corrected local fine-tune — 4 November 2026

Completed a fresh Stable Audio 3 Small rank-8 DoRA fine-tune with the protected-target v4 recipe. This reruns the model from the disputed listening test; it does not retrain Medium, Stable Audio Open, or ACE-Step.

- Exactly the same 100 training recordings, 20 held-out recordings, captions, splits, and families as the previous run; 58.45 decoded training minutes and 299 prepared excerpts.
- Fresh adapter, seed42, 1,000 updates, batch1, learning rate0.0001. No previous adapter or optimizer state loaded.
- Four checkpoints at250/500/750/1000: each has140 adapter layers,420 finite tensors, and no protected targets. No held-out leakage.
- Training job including preparation/encoding:319.4seconds. Whole import/training/render/comparison workflow:392.28seconds (6m32s), excluding subsequent audit time.
- Local48GB Mac. Peak process RSS2.007GiB; recorded MLX peak3.264GiB. These measurements overlap and should not be added; this is not a physical8GB-machine validation.
- Eighteen new15-second stereo renders plus six reused previous-step1000 renders. Six groups compare original, corrected250, corrected1000, previous1000. Same prompts/seeds/eight sampling steps/strength1. Labels shuffled separately; playback copies loudness-matched.
- All six freshly generated originals match the previous originals sample-for-sample. All new adapted renders passed complete adapter merge verification.
- Maximum within-group audition loudness spread:1.49e-9LUFS.

## Quality remains unresolved

The target fix does not eliminate every endpoint anomaly. Corrected1000 acoustic seed42 still has a raw decoder peak5.85 (previous6.59) and final-second RMS2.87dB above its preceding body (previous6.17dB). Other examples improve numerically, but numerical peaks and tails do not establish musical usefulness. No tail fade or defect removal was applied. The earlier corrected checkpoint is included so the composer can compare update counts blindly.

The completed job proves execution and artifact integrity, not successful musical adaptation. Listening feedback is pending. Machine captions remain explicitly authorized but unverified.

## Files

Run directory: `.local-studio/corrected-training-20261104`

- `report.json`: timings, jobs, checkpoint paths, source/render inventory.
- `project-frozen.json`, `selection-frozen.json`: corpus and metadata provenance.
- `audit/verification.json`: exact predecessor match, source counts and checkpoint validation.
- `audit/render-metrics.json`: levels, endings, audition matching and weight-transfer measurements.
- `audit/baseline-reproducibility.json`: sample-identical original controls.
- `listening/index.html`: blind comparison; save notes using its download button.
- Downloaded feedback filename: `ravi-corrected-100-listening-notes.json`.

Reproduce in a new directory:

```sh
./.venv/bin/python3 scripts/train_selected_corpus.py --output .local-studio/NEW_RUN --previous-report .local-studio/representative-training-20261103/report.json
```

The script refuses to replace an existing run. Original source files and the prior run were preserved.
