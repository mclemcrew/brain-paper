# Conditioning audit, 9 November 2026

Update after listener feedback: ACE's correction passed listening. YuE's text-only adapted clips failed listening; Michael preferred the original semantic-conditioned route, which has been restored. This invalidates the proposed text-only replacement as a quality improvement. See [the YuE investigation](YUE_DEGRADATION_20261109.md). Compute is now paused at Michael's request; the just-started full ACE attempt stopped during encoding with zero optimizer updates. The entries below retain the diagnostic history.

The 9 November listening ZIP is on quality hold. Both clips in Pair 4, Session 1 were reported as musically incoherent. No archive was sent or uploaded to Ravi. The deadline for the replacement is 10 November.

Two independent agents audited inference and training before any new training. The completed old 10,000-update runs remain intact. Their mechanical completion does not validate musical quality.

## Confirmed findings

| Finding | Evidence | Correction or limitation |
| --- | --- | --- |
| ACE exposes conditioning padding in both training and generation | Pair 4 has 74 text tokens, 5 lyric tokens and 1 timbre token, but the wrapper supplied 769 positions. The pinned XL decoder discards the mask. Executing its forward with a small CPU substitute confirmed all keys remained visible. A retained cache from the same preprocessing path contains nonzero invalid states. | Shared production-handler conditioning and a decoder pre-hook remove invalid positions. Reject incompatible batch masks and padded latent sequences. Fresh adapters are required for clean evidence. |
| ACE differs from production lyric/reference formatting | Raw lyrics and a one-frame zero reference were used; production uses wrapped lyrics and learned silence covering 750 frames. | The same official handler functions now supply training and generation. No pinned upstream source or downloaded weight files were modified. |
| Blanket instrumental instructions contradict some captions | Twelve of the 100 training captions and two development prompts explicitly mention vocals. This is caption evidence, not independent audio verification. | `lyrics_for_caption` leaves transcripts unknown for affirmative vocal descriptions and retains the instrumental default otherwise. No words are invented or extracted as a complete transcript. Common negatives are handled; this remains a heuristic. |
| ACE short tails receive equal sampling weight | 54 of 184 chunks are under five seconds: 29.35% of examples, 3.75% of audio duration. | Retained as an explicit recipe limitation; its musical effect is not established. The conditioning fix does not silently change the frozen training corpus or sampling plan. |
| YuE training and previous inference differ | Training uses text-only NAR conditioning; previous synthesis includes AR-generated semantic tokens. The installed release does not expose the real-audio semantic tokenizer needed to construct paired semantic targets. | Test native text-only synthesis with the existing adapters. This is a restricted acoustic adaptation experiment, not a reproduction of the full semantic composition pipeline. |

The ACE training updates were real: steps 1–10,000 were logged and all 256 LoRA-B tensors were nonzero at 1k, 2k and 10k. No additional VAE orientation, sample-rate, or weight-loader defect was established by the audits. YuE's current `legacy_off=True` agrees with its native off-mode path; an earlier audit comment suggesting otherwise was withdrawn.

## Completed diagnostics

- ACE Pair 4 baseline with production conditioning, unchanged prompt, seed and sampler: completed.
- ACE baseline changing only padding exposure: completed; the first diagnostic-hook attempt failed and is retained separately.
- Fresh ACE 100-update pilot with corrected conditioning, followed by baseline and reloaded-adapter generation: completed. Training took 158.19 seconds; the two generations took 85.32 and 88.96 seconds. No additional swap growth was recorded.
- YuE text-only baseline, 2k and 10k adapters: all completed at 30 seconds. Each render took approximately 41–43 seconds. No listening conclusion has been assigned.
- CPU verification: 154 targeted tests passed, including actual tiny YuE training/native-inference velocity equivalence with nonzero adapters, gradient flow, ACE padding invariance, cache hashes, strict adapter merges, and vocal-caption handling.
- Final ACE `ace-xl-mps-v5` feasibility also passed in the separate correction workspace: 100 updates plus baseline and reloaded-adapter generation.
- YuE `yue2-nar-mps-v2` production inference now uses training's exact text token builder and native text-only solver. Both its base and 10k adapter outputs matched the isolated diagnostics sample-for-sample. An initial whole-WAV equality check failed because container headers differ; decoded PCM was exactly equal. That failed validator attempt is preserved, and the corrected sample-level validation passed.

The labeled review is `~/Downloads/Three-Model-Conditioning-Review-20261109/index.html`. It contains eleven gain-only loudness-matched clips, including unchanged Stable Audio controls. This is diagnostic listening, not blinded paper evaluation or checkpoint-selection ratings.

## Recovery state

`.local-studio/three-model-study-20261109-corrected/` is an isolated recovery study. The corpus, held-out families and prompts retain the original hashes. Stable Audio evidence is reused with provenance. Old YuE training is retained only for possible matched text-only evaluation. Old ACE adapters are rejected by the normal corrected inference path and remain available only through explicit diagnostic scripts.

ACE recipe `ace-xl-mps-v5` adds the shared conditioning contract and caption-derived lyric handling. Cache identity changes automatically; old caches cannot pass the new manifest/hash checks. The fresh full run remains gated on listening to the corrected baseline and pilot. The target remains 10,000 updates with earlier checkpoints retained; a larger step number is not evidence of better adaptation.

AWS dev access was verified. The existing g5.2xlarge GPU is stopped. Current us-east-1 Linux on-demand compute prices queried from AWS Pricing are $1.212/hour for g5.2xlarge and $1.861/hour for g6e.xlarge, excluding storage and transfer. No instance has been started and no dataset has been uploaded. The local pilot establishes a viable local execution path; CUDA deployment would still need its own validation.

Instrumentals do not require invented lyrics. ACE documents instrumental generation, and YuE's instrumental workflow permits empty final lyrics while using a separate model-generated score to control instrumental voices. A separate base-only YuE instrumental-planning diagnostic reached its 2,048-token cap without completing the ABC score, so it stopped without producing audio. Its raw model plan is retained. No retry or invented composition was substituted. This diagnostic changes the generation protocol and cannot substitute silently for the frozen baseline.

The recovery launcher is `scripts/run_corrected_listening_recovery.py`. It refuses to start the full run without a recorded listening verdict and hashes of the reviewed clips. After that gate, it trains fresh ACE to the amended budget, renders all development checkpoints for ACE and matched YuE, combines them with the unchanged Stable Audio controls, verifies the ZIP, and copies a distinct corrected archive into Downloads. It sends no message to Ravi. No fresh full 10,000-update ACE run has started.

Primary documentation: [ACE inference](https://github.com/ace-step/ACE-Step-1.5/blob/main/docs/en/INFERENCE.md), [YuE instrumental workflow](https://github.com/multimodal-art-projection/YuE/blob/main/skills/yue2-music/instrumental/SKILL.md). Exact pinned runtime code and local job records remain the implementation evidence.
