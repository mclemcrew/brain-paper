# Local metadata and section review

Implemented 2026-10-25. The desktop **My music** workspace supports editable descriptions and section maps, draft/reviewed states, saved revision history, bulk caption appends, and bulk approval. Sections can be auditioned, renamed, split at the playhead (or midpoint), merged, removed, and timed numerically. Unsaved edits survive polling; navigation is disabled until save/discard.

## Local suggestions

Setup offers an optional ~165 MB CLAP pack. Processing uses ONNX CPU sessions with two threads; the text encoder is released before corpus audio processing. No PyTorch or language-model runtime is added. Audio never leaves the machine. The macOS network-denied worker sandbox covers analysis; only explicit model installation can download files.

Model: [Xenova/clap-htsat-unfused](https://huggingface.co/Xenova/clap-htsat-unfused), revision `c28f2883575e590e04d3146ff0713c2448d691ba`, quantized audio/text ONNX graphs. Tokenizer and feature configuration are pinned with the graphs. Feature extraction follows the [official unfused CLAP preprocessing](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/clap/feature_extraction_clap.py): 48 kHz mono, 10-second windows, Slaney log-mel features and repeat-padding short windows.

This is **candidate ranking with templated draft captions**, not an unrestricted music-language captioner. Instrumentation, character, and texture come from a small declared vocabulary. Top-three cosine similarities are retained. Scores are not calibrated confidence probabilities. Unknown instruments and unconventional idioms may be forced into poor matches; users should write their own descriptions when that happens.

The whole recording is processed in bounded windows. Acoustic-change proposals use differences between adjacent 10-second spectral summaries. These are coarse listening aids, **not verified formal musical sections** and not the paper's all-in-one/SongFormer structure models. They do not infer repeated-section identities. Most pilot recordings received a single section; finer segmentation and comparison with existing Ravi annotations remain future work.

Analysis caches are keyed by source hash, model revision, algorithm version, and vocabulary. Restarting skips completed recordings. Regeneration updates the separate suggestion object, leaving descriptions, sections, review state, and metadata revisions unchanged. Failed/cancelled passes preserve completed per-recording caches for retry. The UI receives results when the corpus job completes.

## Training contract

- Training pieces must have approved metadata. Imported metadata and machine output are unapproved by default, including old pilot projects.
- With a section map, every section must have its own description. It replaces the whole-piece description; labels do not silently become captions.
- Sections cannot overlap or exceed the recording. Gaps are omitted. Subsecond remainders are skipped by preparation.
- Without sections, the approved whole-piece description applies to that piece. Collection notes are not a fallback training caption.
- Crops never cross section boundaries. Sidecars retain exact source times, section ID/label, caption, and metadata revision.
- Every job stores `metadata-snapshot.json`; approved content and section boundaries enter the cache hash. Changes require fresh training rather than continuing an incompatible checkpoint.
- Saved prior descriptions/sections remain in metadata history. Originals are immutable.

## Verification

- Full regression suite: **830 passed, 5 skipped**. Added cases for protecting edits, approval invalidation, atomic bulk approval, overlapping/nonfinite boundaries, exact section caption/crop alignment, and analysis cache resume.
- Svelte check: zero errors/warnings. Production UI builds.
- Safari UI inspection: recording selection, waveform, imported description, section creation, split, merge, discard, and unsaved navigation protection checked. Test edits were discarded.
- Local Ravi test: 16 recordings (about 10.2 minutes), all analyzed offline in **8.78 s**, sampled worker RSS peak **0.462 GiB**, observed swap growth **0 GiB**, on the 48 GB Apple Silicon host. Existing captions stayed identical; nothing was automatically approved.
- Report: `.local-studio/metadata-validation.json`; test project `44263c6cc32b4c85844ffc0affd2be6d` (Ravi metadata review pilot).

These are pipeline measurements, not caption-quality or structural-accuracy scores. Composer listening review and physical 8 GB validation remain pending. No new fine-tuning was performed with these machine drafts.

Run the developer UI with `.venv/bin/python -m ravi.local.server --root .local-studio`. Select **Ravi metadata review pilot**. Native application storage remains separate from the developer test store.

Final packaged verification: the rebuilt native worker analyzed all 16 recordings in **28.02 s**, with sampled peak RSS **0.488 GiB**. A cached rerun completed in **0.54 s**. Both runs preserved captions, section maps, review states, revisions, and history. The short cache run finished before a meaningful RSS sample; its recorded zero must not be interpreted as zero memory use. Report: `.local-studio/metadata-packaged-validation.json`. Native app bundle: `desktop/src-tauri/target/release/bundle/macos/rAvI Studio.app` (619.52 MiB, excluding downloadable models).

## Review safeguards update (2026-10-26)

The editor now provides session undo/redo, sticky transport controls, keyboard navigation, a playhead split action, and a next-recording action. Section edits carry a persistent `needs_review` flag until their descriptions are checked; both individual and bulk approval reject outstanding flags. Inline warnings expose invalid/overlapping ranges, missing descriptions, and omitted gaps.

`GET /api/training-preview` is session-authenticated and returns per-recording dataset roles, exact frame-based source crops/captions, approval issues, omitted gap durations, and subsecond tails. The worker calls the same `crop_plan` function, eliminating separate preview/preparation boundary logic. The preview uses source audio: resampling, loudness normalization, and silence rejection occur during preparation. Preview fixtures and tests verify alignment without training or approving user metadata.

Verification for this update: **832 passed, 5 skipped**; Svelte check has zero errors/warnings; native bundle rebuilt (619.55 MiB). In the native app, section creation, undo, redo, five-second seek, splitting at exactly 5 seconds, outstanding-description approval blocking, and discard were checked. The crop preview showed the expected three Gentle Touch intervals and sought to the final interval at 30 seconds. Quiet Explosions was explicitly labeled held out. Test edits were discarded; all five recordings remain unapproved. The app was left on Gentle Touch with playback stopped.
