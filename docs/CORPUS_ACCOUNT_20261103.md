# What would go into the 100-recording experiment?

Update: the first-100-files proposal below is superseded by the [full-corpus selection](REPRESENTATIVE_CORPUS_SELECTION_20261103.md): 100 training candidates plus 20 separate comparison candidates. This document remains the historical inventory of the earlier demo preparation.

Inventory prepared 3 November 2026. No import, metadata approval, split application, model download, or training was performed for this account.

## The proposed corpus, as it actually exists

| Item | Verified state |
| --- | --- |
| Original source | `/Users/mclemens/Downloads/ravi_dataset` |
| Source audio inventory | 726 audio files recursively, including 725 top-level MP3 files |
| Prepared demo directory | `.local-studio/demo-100-20261103/corpus` |
| Prepared selection | First 100 top-level MP3 filenames in sorted order |
| Recordings | 100; not established to be 100 independent compositions |
| Total duration | 3,900.82 seconds, about 65 minutes |
| Individual duration | 21.92–73.26 seconds |
| Audio format | All 48 kHz, stereo |
| Decode and integrity | All 100 decode fully with finite samples; hashes match both source files and preparation manifest |
| Duplicates | 100 distinct decoded-audio hashes; this does not exclude alternate mixes or similar compositions |
| Silence | No entirely zero-valued recordings; quiet passages and musical quality were not assessed |
| Existing machine captions | 76, attributed in the preparation manifest to `mispeech/midashenglm-7b-1021-bf16` |
| Missing descriptions | 24 |
| Approved metadata for this experiment | 0 |
| Composer feedback | One partial correction: Gentle Touch sounds like electric guitar, not acoustic |
| Native desktop collection | `100 songs · local demo` exists but contains **zero recordings** |

The prepared directory and the named desktop collection are different things. Preparing the files did not import them into that collection or train a model. Machine-caption provenance above comes from the existing manifest; this audit did not regenerate or independently verify those captions.

The ordering-based selection has no established genre, instrumentation, or stylistic balance. Calling this “100 songs representing your corpus” would be premature. We should decide whether this particular selection expresses the musical identity you want the adapter to learn before running it.

## Reviewable artifacts

- [All 100 recordings with audio players and captions](../.local-studio/corpus-account-20261103/index.html)
- [Per-recording inventory and proposed split, CSV](../.local-studio/corpus-account-20261103/inventory.csv)
- [Machine-readable inventory, hashes, and summary](../.local-studio/corpus-account-20261103/inventory.json)
- [Local training job ledger, CSV](../.local-studio/corpus-account-20261103/local-run-ledger.csv)
- [Local training job ledger with evidence paths, JSON](../.local-studio/corpus-account-20261103/local-run-ledger.json)

The inventory records every filename, duration, draft caption, caption source, integrity result, review status, suggested family, and proposed role. All rows are currently ineligible for the proposed training run. The review page is an inventory, not a metadata approval interface; corrections must eventually be saved in Studio and frozen in a new run manifest.

## Proposed split, not applied

For this **100-recording total corpus**, the provisional allocation is 80 training recordings and 20 comparison recordings. That means 80 recordings would affect the model's weights, not all 100. If the intended requirement is 100 training recordings, we need an additional comparison set from the remaining source corpus and a different manifest.

The current proposal contains 50.94 minutes of training audio and 14.07 minutes of comparison audio. It was assigned deterministically by hashing groups, not by listening or desired style coverage. No recording has yet been assigned this role in the app.

Family review is unresolved. Twenty-three filenames reduce to a generic “NS” label after removing numbering and boilerplate. The inventory conservatively keeps those together, rather than splitting potentially related pieces. This is **not evidence that they form one composition family**. The 78 provisional groups are bookkeeping groups, not 78 verified independent works. Other differently named recordings may also be related. Composer review should identify alternate takes, mixes, stems, or versions and keep each real family on one side of the split.

If every proposed training recording were approved with a whole-piece caption, the current 15-second crop rule would yield approximately 240 training excerpts. This is a planning count, not prepared training data. Section boundaries, exclusions, silence filtering, and codec alignment can change it.

## What actually ran previously

The ledger inspects saved local Studio job records under `.local-studio/jobs`, one-level isolated test stores, and the native app's data directory. Dataset counts come from each job's metadata snapshot or recorded project specification, not the current collection name. It contains 18 training/calibration job records, including one cancelled job. It is not an audit of historic AWS experiments or every possible external script.

| Run family | Source recordings used | Training / comparison | Recorded scope |
| --- | ---: | ---: | --- |
| Earlier local Ravi pilots | 16 | 12 / 4 | SA3 Small calibration and 100-update engineering runs |
| Local timing benchmark | 5 | 4 / 1 | SA3 Small, checkpoints at 20, 100, and 500 updates |
| Local Medium benchmark | 5 | 4 / 1 | SA3 Medium, checkpoints at 20 and 100 updates |
| Earlier full walkthrough | 3 | 2 / 1 | SA3 Small, 100 updates; engineering workflow |
| Structured-metadata walkthrough you listened to | 3 | 2 / 1 | SA3 Small, 100 updates; **B was original, A adapted** |
| Prepared 100-recording demo | 100 on disk | No applied split | No corresponding 100-recording training job found in the inspected records |

Additional synthetic smoke jobs are listed individually in the ledger. Separately documented SAO and ACE-Step engineering tests used the same four-training/one-comparison benchmark selection; they are described in [the multi-model report](LOCAL_MULTIMODEL_TEST_20261027.md), not represented as Studio training jobs in this ledger.

The largest actual training selection found in these Studio records was 12 recordings, not 100. The two-recording statement referred specifically to the samples in the latest listening test; it did not describe every prior local experiment. Prior fast timing results must not be presented as measurements of a 100-recording run.

## Metadata requirements before a meaningful run

Every included training passage needs a description that matches its audio. The 76 inherited captions are starting drafts, not an approved dataset. The 24 missing descriptions need composer text or draft suggestions followed by review. Do not substitute the old three-recording fixtures or automatically approve machine output to satisfy readiness.

For Gentle Touch, the recent test used an inherited acoustic-guitar caption and an acoustic-guitar structured field. Your correction applies to both. The 100-recording manifest has a different machine caption that says only “guitar and drums”; the electric-guitar correction should be retained as partial evidence without implying that the drums, mood, or entire caption have been verified. Blank listening responses for other pieces remain unreviewed.

Keep free-form descriptions and structured details consistent. Review section-local claims against the exact excerpts. Record exclusions, unresolved attributes, and alternate-family relationships explicitly. Freeze the approved manifest before training, including audio identities, bounds, final captions, formatter version, model, and split.

## Proposed experiment, for discussion

**Question:** Does adapting SA3 Small to this reviewed corpus produce music you prefer for the intended compositional use, while retaining acceptable prompt adherence?

Recommended first model: SA3 Small with the current local rank-8 adapter recipe and 15-second excerpts, because its local execution has been exercised. This does not establish physical 8 GB support. Use the original model as the baseline and start a new adapter, rather than continuing the two-recording adapter.

Do not fix “100 updates” just because the corpus contains 100 recordings. With about 240 prepared excerpts, batch size one, and one excerpt per update, 100 updates is only about 0.42 nominal passes through the training set; actual sampling coverage must be measured from the trainer. Finalize the update budget after reviewing the corpus and prepared excerpt count. Save checkpoints during one run where possible, since current cross-job continuation does not restore optimizer state.

Choose listening prompts before rendering. Include intended corpus-related sounds and a few unrelated prompts to check loss of general capability. Use matched seeds and settings, randomize sample identities, and compare prompt adherence, audible defects, and compositional usefulness separately. Multiple seeds from one prompt are not independent composers or compositions. Reserve a final prompt set if earlier listening is used to choose checkpoints.

A separate structured-versus-prose experiment should come later and use exactly the same approved musical facts. Otherwise better or worse captions, formatting, and additional training would be confounded.

**Not yet decided:** whether these first 100 files are the right selection; whether “100” means total corpus or training examples; verified family membership; final captions; training update budget; listening prompts; numeric success criterion. These are explicit open decisions, not choices that have already been made silently.

No new training is scheduled by this account. The immediate next task is to confirm the corpus definition and intended musical target, then review the inventory in manageable batches.


## Duration correction from actual import

The earlier duration figures used MP3 header frame estimates, which overstate playback length for this corpus. The authorized selection is unchanged. Actual import produced 100 training recordings totaling 3,507.168 seconds (58.45 minutes) and 299 training excerpts. The exact imported lengths and captions are recorded in `.local-studio/representative-training-20261103/actual-imported-corpus.csv`. Comparison counts and durations are in `decoded-duration-correction.json`. Earlier duration thresholds, acoustic window positions, and decoded-duplicate hashes from the selection audit should be treated as preliminary; the imported 120 recordings have now been rechecked and all have distinct decoded-audio hashes. The training pipeline already decodes to real EOF and uses the working WAV lengths. Future inventory scripts now measure EOF rather than trusting header estimates.
