# Corpus and metadata audit — 3 November 2026

Scope: selection, import, metadata approval, preparation, encoded metadata, and split accounting for `representative-training-20261103`. Existing run artifacts were read only. No training was started.

## Confirmed and addressed

1. **Machine captions were marked reviewed.** `scripts/train_selected_corpus.py` set `reviewed=True` while reporting zero listener-verified recordings. The user authorized training, so this was not unauthorized execution, but the stored review flag overstated verification. Future runs now use a separate `training_authorization` bound to the audio identity and metadata digest. Editing conditioning text invalidates permission. `reviewed` stays false. Preview and readiness disclose authorized but unverified tracks. Legacy boolean `training_authorized=True` alone does not bypass checks. Existing frozen records retain their original flags and explicit caveat.
2. **A selection rerun could replace an approved proposal.** The selection script used a fixed output directory and overwrote manifests. It now requires `--output` pointing to a new directory and refuses existing directories. The refusal was exercised against the original proposal directory; no files changed.
3. **Historical duration eligibility used incorrect compressed headers.** The frozen selection admitted five training recordings shorter than 15 seconds after decoding. Current selection code already counts decoded frames to EOF and records header duration separately (`scripts/select_representative_corpus.py`, lines 86–98). Import also creates decoded working WAVs. This repair does not retroactively make the old proposal accurate or justify silently replacing its recordings.

## Evidence that passed

- All 299 encoded training sidecars cover exactly 100 distinct training source IDs.
- No encoded sidecar refers to a frozen validation recording.
- All 299 encoded prompts match their frozen source captions. No caption-to-source mismatch was found.
- The existing decoded identity audit records 120 distinct working WAV hashes. This establishes exact decoded identity separation, not absence of alternate performances or near duplicates.
- Targeted tests: `test_local_training_authorization.py`, `test_local_readiness.py`, and `test_local_musical_details.py`: **25 passed**.

## Remaining limitations and hypotheses

- **Boundary coverage:** 206 full excerpts encode to 162 latent frames with 161 valid mask entries. The preencoder aligns its 15-second cap down to 14.954 seconds, while training uses a 162-frame crop. Other excerpt lengths range down to 1.296 seconds. Padding is explicitly masked; no inverted padding mask was found. Whether the unsupervised boundary contributes to the reported ending noise requires a controlled render comparison. The counts alone do not demonstrate that cause.
- **Caption scope:** whole-recording machine captions are repeated for each passage. The software supports section captions, but the frozen run contains no listener-verified, time-local descriptions. Correct source pairing does not establish that a caption accurately describes every excerpt.
- **Split independence:** title-derived family labels are provisional. Exact hash separation and distinct family strings do not prove that alternate mixes or musically related recordings are absent across splits. Unknown filename relationships remain unverified.
- **Selection diversity:** local descriptors and caption keyword tags provide an exploratory spread, not a validated musical taxonomy or perceptual representativeness. Regex tags can include negated instruments; held-out examples were deliberately chosen near training examples in the feature space. Do not interpret this as an unbiased generalization benchmark.
- **No quality conclusion from loss or accounting:** the accounting checks establish which recordings and captions were processed. They do not establish a useful fine-tune, and they do not explain away the composer's negative listening results.

No longer training run is justified by these checks alone. The training/inference implementation audit and matched comparisons must establish a trustworthy recipe first.
