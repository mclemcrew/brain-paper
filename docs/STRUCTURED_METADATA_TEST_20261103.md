# Structured metadata workflow test, 3 November 2026

The isolated local walkthrough completed in **76.10 seconds**, passing 34 checks. It used three Ravi recordings, two training families and one comparison family, the installed SA3 Small model, the packaged worker, and the 8 GB workload profile on the existing 48 GB Mac. This is not physical 8 GB validation or a fresh model-download test.

| Stage | Seconds |
| --- | ---: |
| Automatic analysis of three recordings | 25.75 |
| Preparation, encoding, and first 20 updates | 10.46 |
| Continue to 100 total updates | 24.08 |
| Original-model 15-second render | 1.58 |
| Adapted-model 15-second render | 3.17 |
| Passage edit | 4.17 |
| MIDI transcription | 2.11 |

This was adapter fine-tuning, not full-weight training. Continuation restores weights and step count, not optimizer state. Stage times exclude some orchestration, import, and export overhead.

## What passed

Real automatic analysis produced structured candidates without approving recordings. The test edited instrument candidates using existing caption fixtures, dismissed mood candidates, and left texture candidates unconfirmed. Save/reload preserved this distinction. The excerpt preview and packaged preparation worker used identical assembled text, omitting dismissed and unconfirmed details. Training reached 100 updates and produced original/adapted renders with the same prompt and seed. Generated WAVs were finite and nonempty; export bytes matched stored assets. Passage editing preserved samples outside its selected range. Original dataset files were unchanged.

The fixtures simulate composer edits for engineering verification. They are not new human listening judgments. Existing native collections were not edited.

## Caption accuracy remains unresolved

The helper returned “a sparse solo” for every recording. Leading instrument guesses were bass guitar, percussion, and organ; inherited descriptions mention acoustic guitar, electronic bass, and bell/piano/wind instrument respectively. These disagreements identify listening questions, not proven classifier errors: the reference captions also require verification. No model score was used as independent evidence of accuracy.

The current helper ranks a fixed vocabulary. The test establishes that its suggestions can be reviewed and connected to training, not that its caption quality has improved. A future prose-versus-structure experiment must hold factual content and training conditions constant. The current original-versus-adapted comparison cannot isolate the effect of caption formatting.

## Listen and review

Open `../.local-studio/structured-walkthrough-20261103/listening/index.html` in a browser. The page includes each source recording, its automatic draft, inherited reference text, and the exact engineering-test training caption. Two generated samples are randomly assigned A/B and loudness-matched for audition; unmodified exports remain in `exports/`. The answer key is a separate link. Notes can be downloaded locally; no ratings are automatically submitted or treated as approvals in Studio.

Artifacts:

- `.local-studio/structured-walkthrough-20261103/walkthrough-report.json`
- `.local-studio/structured-walkthrough-20261103/listening/index.html`
- `.local-studio/structured-walkthrough-20261103/listening/answer-key.json`
- `.local-studio/structured-walkthrough-20261103/exports/`

Reproduce with a fresh store:

```sh
./.venv/bin/python3 scripts/walkthrough_studio.py --structured --root .local-studio/structured-test-new
./.venv/bin/python3 scripts/build_structured_listening.py .local-studio/structured-test-new
```

Next useful evidence is composer listening feedback on the three caption drafts and A/B renders. Do not scale automatic approval or claim a quality gain from this engineering pass.

## Composer listening feedback

Feedback received in `listening-notes.json`, timestamp 2026-11-04T02:08:40.372Z (3 November locally), is preserved in the listening folder as `composer-feedback.json`.

The composer chose B for prompt alignment and described B as clearer in its intent. The answer key identifies B as the original model and A as the structured-metadata adapter. A was described as misty/odd and electric-sounding despite the acoustic prompt. This single prompt/seed/listener comparison favors the original model; it does not establish an overall model ranking or isolate the effect of structured metadata.

The composer identified electric rather than acoustic guitar in Gentle Touch NS. That recording was in the training split, and both its inherited prose and its structured instrument field incorrectly specified acoustic guitar according to this review. The automatic draft had suggested bass guitar, so it was not independently validated either. Incorrect training labels are a plausible contributor to the observed mismatch, not a demonstrated causal explanation. Other caption responses were blank and are not treated as approvals.

The completed run and its metadata remain unchanged for reproducibility. Before another comparison, correct the training description and instrument field together in a new revision, review the second training recording, and evaluate corrected metadata with matched prompts/seeds. Any structure-versus-prose test must use identical musical facts in both conditions.
