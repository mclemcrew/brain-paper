# YuE listening follow-up, 9 November

Michael reports that the corrected ACE clips work, the previous semantic-conditioned YuE renders sound better, and the text-only base is acceptable but its 2k/10k adapters sound rough. The text-only replacement therefore failed the listening check despite passing numerical consistency tests. Retain the original semantic-conditioned YuE development renders as candidates for Ravi. All 56 source audio hashes were verified; no clips were regenerated or selected by listening score.

Michael then requested no training while boarding a plane. The newly started ACE supervisor and its worker were interrupted and verified exited. That attempt stopped during encoding, before any optimizer updates. Its logs and partial preprocessing remain preserved. Both study roots contain `COMPUTE_PAUSED.json`; no training or generation should start until Michael resumes compute.

## What the YuE audit established

Two independent implementation audits found no additional flow-sign, timestep, adapter scaling, or merge defect. At the actual timestep shift of one, 1,000 sampled times matched the training interpolation within 7.3e-8. Separate LoRA evaluation and merged evaluation of actual 2k/10k checkpoint projections agreed to approximately 1.1e-6 relative error, consistent with FP32 rounding. The VAE encoding code uses the documented posterior mean and no extra latent scaling. Its two-second overlap on each side exceeds the encoder's approximately 0.83-second theoretical receptive field.

This is code and CPU evidence. The original 406 cached latent arrays were reclaimed, so the audit could not independently reconstruct their audio or inspect their actual values. Re-encoding and reconstruction would be a future compute task, not something performed during the pause.

The training recipe supplies plausible causes of degradation, not a proven diagnosis:

- The constant learning rate is 1e-4 for 10,000 updates over 406 chunks, about 24.6 draws per chunk on average. The community trainer also offers warmup, decay and EMA; the experiment used none of those.
- Adapter changes grow with training. One sampled first-layer attention projection's update norm rises from 5.6% of the base-weight norm at 1k to 7.9% at 2k and 15.0% at 10k. This is a sampled projection, not a claim about the entire model.
- Training chunks are at most ten seconds, while listening clips are thirty seconds. Sixty-three chunks under five seconds receive 15.5% of sampling probability while representing 4.36% of audio duration.

The leading hypothesis is excessive acoustic adaptation or loss of useful pretrained behavior. The current evidence does not distinguish that from duration generalization or training-data issues. Lower loss and larger adapter changes do not establish improved musical quality.

## Interpretation for the paper

The original semantic-conditioned base-versus-adapter comparison remains a defined experimental intervention: the semantic composer stays frozen and the acoustic branch receives the adapter. Training without semantic tokens is a transfer limitation to disclose, not automatic invalidation of the listening comparison. Describe this as acoustic adaptation. Do not claim fine-tuning of semantic composition or that training and generation used identical conditioning.

The default wrapper has been restored to the original semantic generation route, including the same seed, sampler and 32-step acoustic solver. Strict adapter validation and token provenance remain. The text-only helper remains available for explicit diagnostics. Restored code was compiled; no new model run was performed after the pause.

## Cheapest next authorized test

The earlier full-corpus pilot already contains 100/250/500/1,000-step adapters in job `fab32b4d2e6f45df8b0fcdfc8f53fd3f`. Its recorded source contains the same 100 training recordings and seed 42. Compare those with the untouched base using cached identical semantic tokens and acoustic noise. That requires generation, not another training run. A separate strength comparison can test whether a smaller adapter contribution preserves quality. Neither test has been started.

If even early adapters degrade quality, inspect reconstructed training audio and ten- versus thirty-second behavior before a fresh pilot. A candidate subsequent pilot would use 1e-5 and checkpoints at 50/100/250/500, with held-out listening deciding whether to continue. This is a proposed experiment, not an approved or running job.

## Semantic training option found during research

The official real-audio semantic tokenizer is not exposed by the installed release. A community MERT-based tokenizer and jointly trained acoustic adapters do exist. Their decoder also replaces latent input/output projections, so adopting them changes the baseline and needs separate reconstruction and alignment validation. This is not a drop-in repair for tomorrow's existing comparison. [Community model card](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4), [AI Toolkit documentation](https://ostris.com/docs/ai-toolkit/models/yue2).

Machine-readable evidence is in `.local-studio/three-model-study-20261109-corrected/yue-degradation-audit.json`; pause records, source-render reuse verification and listener feedback are alongside it. The previous combined ZIP remains on hold because it contains the old defective ACE condition. No message or package has been sent to Ravi.
