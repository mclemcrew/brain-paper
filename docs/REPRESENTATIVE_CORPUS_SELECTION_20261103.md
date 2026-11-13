# Proposed selection from the full Ravi dataset

3 November 2026. This supersedes the first-100-filenames proposal, not any recorded experiment. No source files were changed, no metadata approved, and no training started.

## The proposal

Select **100 training recordings** (58.45 decoded minutes) and **20 separate comparison recordings** (9.72 decoded minutes) from the 725 MP3s in `/Users/mclemens/Downloads/ravi_dataset`. These are 120 distinct decoded recordings with no shared tentative title family across roles. The remaining recordings stay available.

- [Listen and inspect all 120 choices](../.local-studio/representative-corpus-20261103/index.html)
- [Exact 100-recording training list](../.local-studio/representative-corpus-20261103/train-100.csv)
- [Separate 20-recording comparison list](../.local-studio/representative-corpus-20261103/comparison-20.csv)
- [Audit of all 725 recordings](../.local-studio/representative-corpus-20261103/all-recordings.csv)
- [Selection, provenance, sampled intervals, hashes, and counts](../.local-studio/representative-corpus-20261103/selection.json)

The recommendation is a varied starting palette for a general composer workflow. It is not a verified stylistic portrait of this corpus or a claim that broad diversity is ideal for every personal adapter. If the desired result is a particular compositional voice, a narrower selection may be more useful.

## What was inspected

All 725 MP3s were decoded in full to check finite audio and compute decoded-audio hashes. Timbral, dynamic, and rhythmic descriptors were measured from up to three six-second windows (beginning, middle, end). These summarize frequency-band/cepstral behavior, level variation, spectral centroid, zero crossings, and an envelope-periodicity proxy. The latter is not a BPM estimate. No new model was downloaded and no audio was uploaded.

All 725 recordings could be matched to existing machine-caption drafts using `captions/midasheng.jsonl`, `midasheng_test.jsonl`, and explicit `pilot2_midasheng.jsonl` revisions. This corrects the earlier impression that 24 of the first 100 had no available captions: those captions were missing from the preparation manifest, not the full archive. These drafts remain unverified and their original prompts assumed instrumental music, so vocal coverage cannot be inferred from their omissions.

The separately named generated WAV in the source folder was not included in the MP3 selection pool. The original selection excluded 41 MP3s whose header-estimated lengths were under 15 seconds. Actual decoding later showed that these header estimates were overstated; some selected recordings are also under 15 seconds. The selected list remains unchanged for the authorized run. Future selection uses decoded lengths. This is a selection choice, not a statement that Studio cannot train on shorter clips. It biases the proposal away from very short gestures; we can include those deliberately if they matter to the target use.

## Why these examples

A fixed-seed, 100-cluster selection uses both local audio descriptors and broad caption-derived tags. Audio dimensions are robust-scaled and clipped, then the audio feature block is scaled by sqrt(2) relative to the caption-tag block. Clusters are not musical genres. For each cluster, the selection favors a central example while avoiding repeated tentative title families. When that constraint prevents a within-cluster choice, it uses the closest available distinct-family example.

The comparison set contains distinct tentative families and prioritizes coverage of bells/mallets, strings, winds/brass, electronics, guitar, keys, jazz, ambient, folk/acoustic, and rock where available, then adds acoustically/tag-related examples. It is a deliberately selected evaluation set, not an independent random sample suitable for unbiased population estimates. Do not train on it or use its audio as a training reference.

| Caption mentions (overlapping, unverified) | Full 725 | Training 100 | Comparison 20 |
| --- | ---: | ---: | ---: |
| Guitar | 386 | 46 | 9 |
| Piano / keyboard / organ | 186 | 24 | 4 |
| Strings / orchestra | 100 | 19 | 6 |
| Winds / brass | 101 | 22 | 6 |
| Electronic / synthesizer | 246 | 32 | 5 |
| Bell / mallet | 30 | 7 | 1 |
| Jazz / swing | 58 | 10 | 2 |
| Rock / metal / punk | 142 | 19 | 2 |
| Classical / orchestral / chamber | 43 | 11 | 2 |
| Ambient / atmospheric | 42 | 4 | 2 |
| Gentle / calm / slow | 159 | 19 | 4 |
| Energetic / driving / upbeat | 448 | 59 | 11 |

The counts describe words in machine captions, not independently confirmed instruments or styles. Multiple categories can describe one recording. Compared with filename order, the selection explicitly seeks timbral and descriptive variety, including less common strings, winds, bells, and jazz/classical material. It preserves substantial electronic and guitar representation rather than replacing the corpus's common sounds with only unusual examples.

## Remaining uncertainty

49 training filenames and 12 comparison filenames lack a descriptive title. Each remains an unresolved family, rather than falsely grouping all generic “copilot” names together. Named series are grouped conservatively after removing version markers and numerals. Neither heuristic proves musical independence. Exact duplicates are checked; near-duplicate arrangements, alternate renders, and stems still need review.

The source captions may contain wrong instruments or mood. Automatic feature measurements do not resolve those claims. This was not a human listening audit, and it does not validate the new captioner. No part of the selection has been marked composer-approved.

Before training, review the selected captions and family relationships in batches, correct or omit uncertain claims, and confirm that this palette matches the intended compositional use. Freeze the final manifest after those edits. Choose training budget from the prepared excerpt count, not the number 100. The previous two-recording adapter should not be continued for this experiment.

## Reproduction and checks

Selection script: `scripts/select_representative_corpus.py`, seed 20261103. Per-file feature caches retain file size and modification time for repeat runs; source and decoded hashes are recorded in the full selection. Regenerate the cache if the descriptor method changes. Checks confirmed exactly 100 training and 20 comparison recordings, all with caption drafts, 120 distinct decoded hashes, disjoint tentative families, and zero approved records. The CSVs are proposals and have not been imported or applied to Studio.


## Duration correction from actual import

The earlier duration figures used MP3 header frame estimates, which overstate playback length for this corpus. The authorized selection is unchanged. Actual import produced 100 training recordings totaling 3,507.168 seconds (58.45 minutes) and 299 training excerpts. The exact imported lengths and captions are recorded in `.local-studio/representative-training-20261103/actual-imported-corpus.csv`. Comparison counts and durations are in `decoded-duration-correction.json`. Earlier duration thresholds, acoustic window positions, and decoded-duplicate hashes from the selection audit should be treated as preliminary; the imported 120 recordings have now been rechecked and all have distinct decoded-audio hashes. The original acoustic feature selection is preserved, with its header-based window-position limitation recorded. The training pipeline already decodes to real EOF and uses the working WAV lengths. Future inventory scripts now measure EOF rather than trusting header estimates.
