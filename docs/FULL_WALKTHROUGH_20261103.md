# Fresh local composer walkthrough

Completed November 3, 2026 on the 48 GB Apple Silicon development Mac. Stable Audio 3 Small, lighter workload, existing installed weights, packaged offline worker. No model download or cloud processing. This validates operation, not useful personalization or physical 8 GB compatibility.

## What ran

A new isolated collection imported Gentle Touch NS, Beat Onslaught NS, and Moonlight on snow from the Ravi corpus. Two pieces were used for training and one family reserved for comparison. The API rehearsal checked duplicate and broken imports, draft saves without implicit approval, readiness, exact caption/excerpt alignment, calibration, continuation, original/personal generation, passage editing, transcription, Keep/Undo, and export.

The inherited corpus captions were approved as **engineering fixtures in the isolated test store**. They were not newly verified by a composer. The separate native collection named **Composer walkthrough** contains the same three recordings imported through the native file picker, with one comparison piece reserved and all descriptions left unapproved for the composer.

## Measured times

| Operation | Seconds | Detail |
|---|---:|---|
| Initial calibration | 37.08 | Preparation 27.14, codec encoding 2.12, 20 training updates 7.81 |
| Continue from 20 to 100 | 25.03 | Cached preparation reused; 80 additional updates |
| Original-model take | 1.57 | 15 s, stereo, 44.1 kHz |
| Personal-model take | 2.61 | Same prompt, seed 42, and duration; step-100 adapter |
| Passage edit | 4.19 | Replaced 5–10 s; full recording exported |
| MIDI transcription | 7.56 | Basic Pitch draft, not a symbolic generation model |
| Whole automated rehearsal | 81.19 | Includes API checks and export verification |

Training peak MLX allocation was 3.501 GiB; largest recorded worker RSS across the rehearsal was 3.636 GiB. These overlap and must not be added. They do not establish performance or memory safety on an 8 GB Mac.

## Verified outcomes

Thirty walkthrough assertions passed. The valid checkpoint reached exactly update 100. Both generated WAVs contain finite, nonzero stereo audio. The edited WAV preserves the original 48 kHz sample rate and every sample outside the selected interval. MIDI parses successfully. Downloaded bytes match stored assets, and source corpus hashes are unchanged.

Native UI checks: created a separate collection, imported all three files with the actual picker, reserved a comparison family, followed Review descriptions into the editor, created an optional section map, and undid it without saving or approving metadata. The native Save dialog showed a readable personal-take filename. The export endpoint was checked separately; completion of that native Save dialog and importing into an actual DAW were not verified in this pass.

## Fixes made during the walkthrough

- Review descriptions now collapses the guide, scrolls to the selected recording, and focuses its heading.
- Automatic comparison selection explains its three-family requirement and remains disabled until that requirement is met.
- Training shows the model, target update count, and additional updates outside the advanced disclosure. An invalid continuation target cannot launch training.
- Export filenames contain a readable description, operation, original/personal version, and short unique identifier instead of only an internal UUID. Header-unsafe characters are removed.
- Export controls have take-specific accessible names, including version and file format.

The Mac app was rebuilt and launched with these changes. Final regression suite: 32 Python tests and three frontend batch/search tests passed; Svelte check and production build passed.

## Outputs and reproduction

The isolated store is `.local-studio/full-walkthrough-20261103/`. Its `walkthrough-report.json` records checks, jobs, timing, source hashes, and output details. `native-export-check.json` records the separate packaged export check. The generated comparisons are:

- `exports/01-generate.wav`: original model.
- `exports/02-generate.wav`: step-100 personal adapter.
- `exports/03-edit.wav`: complete edited source recording.
- `exports/04-transcribe.mid`: transcription draft.

These comparisons have matched prompts/settings but are not loudness-matched or blinded. Listen before making quality judgments.

To reproduce with another new store (existing stores are refused):

```sh
.venv/bin/python scripts/walkthrough_studio.py \
  --root .local-studio/another-fresh-walkthrough \
  --models .local-studio/models \
  --corpus /Users/mclemens/Downloads/ravi_dataset
```

This is a developer acceptance script, not the supported composer CLI. It uses the caption fixture in `scripts/fixtures/walkthrough_captions.json` and references already installed weights. A first-time license/download flow still needs clean-machine testing. The user's next meaningful step is to review the native collection's descriptions and listen to the original/personal outputs; the automated run cannot make those judgments for them.
