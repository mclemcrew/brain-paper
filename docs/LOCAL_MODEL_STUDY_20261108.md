# Local model study for Tuesday listening

## November 13 handoff

Both corrected ACE and YuE runs completed 10,000 updates. After a crash and a shortened rendering plan, the verified delivery is `Ravi-Listening-10k-Balanced-24-Pairs.zip`: eight base-versus-10k pairs per model, using four development prompts and two seeds. Intermediate checkpoint comparisons were omitted. This supersedes the uneven 18-pair quick review and the original defective-ACE package. The delivery receipt is `.local-studio/three-model-study-20261109-corrected/share/balanced-10k-delivery.json`; the key remains private. See [the other-computer handoff](STUDIO_OTHER_COMPUTER.md) for setup and scoring. The dated sections below preserve earlier states and are not current launch instructions.

## Current state: compute paused at Michael's request

Michael confirmed the ACE correction worked, preferred the previous semantic-conditioned YuE renders, and reported rough 2k/10k text-only adapters despite an acceptable base. The text-only replacement was rejected. All 56 original semantic YuE development renders are preserved and hash-verified in the correction study. See [the YuE follow-up](YUE_DEGRADATION_20261109.md) for evidence and remaining uncertainty.

Michael then requested no training while boarding a plane. A fresh ACE run had just begun; its supervisor and worker were stopped during encoding with zero optimizer updates. Both study roots now contain `COMPUTE_PAUSED.json`. No training or generation is authorized until Michael resumes. The cancelled job is `8b714cd3e43641a09e2ecab9aba3ecb3`; its reports and partial preprocessing remain intact. A later fresh start must first archive those cancelled reports and the incomplete derived cache, rather than reuse or silently overwrite them.

## Quality hold, 9 November

Do not distribute the 9 November ZIP to Ravi. The participant reported that both clips in Pair 4, Session 1 sounded incoherent. File integrity and playback checks passed, but did not establish musical quality. The archive remains preserved for diagnosis, including the copy in Downloads.

Two independent implementation audits confirmed an ACE conditioning defect in both training and generation: the wrapper padded text and lyric inputs to 769 combined encoder positions, while the pinned decoder discarded the supplied attention mask. Pair 4 had only 80 valid positions; 689 filler states remained visible. All 10,000 optimizer updates occurred, but the adapters learned under this defective conditioning. Official single-item inference avoids this consequence through unpadded inputs. The wrapper also differed from the production handler's lyric formatting and learned silence reference. Corrected conditioning is being integrated into preprocessing and generation; old caches and adapters must not be treated as corrected runs.

The unchanged base model has been rerendered with production conditioning at the same prompt, seed and sampler. A loudness-matched diagnostic is in `~/Downloads/ACE-Pair-4-Diagnostic-20261109/`. Its musical quality remains pending a listening check. A padding-only isolation render and regression checks are separate from study ratings.

YuE is also under review: its training used text-only NAR conditioning while the listening renders included generated semantic tokens. This is a confirmed conditioning mismatch, not proof that YuE has the ACE padding defect. Matched-conditioning diagnostics are required before interpreting its adapter results. No new defect has yet been established in Stable Audio by this audit.

The deadline is 10 November for Ravi. Corrected baseline and pilot listening, cache/adapter provenance, and a complete verified replacement package take priority over assuming that 10,000 steps ensures quality. No paid AWS GPU has been started.

The fixes and separate recovery workspace are documented in [the conditioning audit](CONDITIONING_AUDIT_20261109.md). Both ACE 100-update checks passed, including the final `ace-xl-mps-v5` recipe. YuE `yue2-nar-mps-v2` now uses the same text-only token builder in training and generation; this deliberately evaluates acoustic NAR adaptation without the semantic composer. A labeled eleven-clip diagnostic, including unchanged Stable Audio controls, is in `~/Downloads/Three-Model-Conditioning-Review-20261109/`. A fresh full ACE run and the replacement blind package remain pending the musical-quality listening gate. The existing 10,000-update ACE adapters are not the corrected run.

## Previous package completion record (superseded by quality hold)

All three corpus runs completed 10,000 optimizer updates. ACE finished in 19,276.55 seconds including preparation and encoding, with no additional swap growth during that run. All 160 unique development renders are complete. The overnight queue stopped only at the disk-space reserve checks for packaging; packaging was rerun successfully once space was available. The failure record remains under `attempts/overnight-package-disk-recovery/`.

The combined participant package is `listening/sa3-medium-ace-step-xl-yue2-development/`: 136 blind pairs, 272 clips, 17 eight-pair sessions. The ready-to-share archive is `share/Musical-Sketch-Listening-20261109.zip` (2.84 GB), with participant instructions and no private answer key. `share/delivery-validation.json` records its SHA-256 and successful ZIP integrity check. `combined-package-validation.json` records all clip hash/audio checks and Vivaldi playback, persistence, export and restore checks. The QA-only comment was cleared; no listener ratings were created. A message draft is in `share/Message-for-Ravi.txt`. The archive has not been sent or uploaded.

This is checkpoint-selection listening. The separate held-out evaluation remains pending development ratings and checkpoint selection; no musical-quality conclusion has been drawn.

The extension asks whether local adaptation improves the usefulness of generated musical sketches. Training and generation use the current M4 Pro with 48 GiB memory. The existing paper results remain intact. This extension supplies additional evidence only after model feasibility, development listening, and final listening are complete.

## Frozen experiment

The initial protocol is in `configs/eval/local_three_models_20261108.json`. Its frozen copy, hashes, hardware record, source inventory and prompts are under `.local-studio/three-model-study-20261108/`. The approved extension is recorded separately in `configs/eval/local_three_models_10k_amendment_20261108.json` and the study's hashed `amendments/001-extended-training.json`; the original protocol remains unchanged. The study project is `b286abc04a194eb2aea80d764f4eda36`.

Training uses the same 100 authorized human-caption-plus-genre recordings as the previous local R3 condition. Authorization is distinct from composer review. Four development families and eight final evaluation families were selected from the original paper test split. All 120 families represented by the prior local collection were excluded using the manifest's actual `alt_family` values. Development and final families do not overlap.

| Model | Fresh training target | Planned checkpoints | Full corpus time limit |
| --- | --- | --- | --- |
| Stable Audio 3 Medium | 10,000 updates | 2,000, 4,000, 6,000, 8,000, 10,000 | 7 hours |
| ACE-Step 1.5 XL base | Up to 10,000 updates | 1,000, 2,000, 4,000, 6,000, 8,000, 10,000 | 6 hours |
| YuE2-3B | Up to 10,000 updates | 1,000, 2,000, 4,000, 6,000, 8,000, 10,000 | 6 hours |

The initial YuE2 1,000-update corpus run finished in 1,169.03 training seconds. Its report and development renders are preserved under `pilots/yue2-1000-1794189111/`; source job artifacts remain in `jobs/`. The approved extension starts a fresh run with the same seed because optimizer restoration is not implemented. Four completed original-model controls are reused with unchanged prompts, seeds, duration and inference settings. Pilot adapter renders do not substitute for checkpoints from the new run. YuE2 subsequently completed all 10,000 updates with all six planned checkpoints and no swap growth, in 11,700.2 seconds including preparation and encoding. Musical quality has not yet been evaluated.

At the user's overnight continuation request, `ops/overnight_ace_first.py` takes priority over the remaining YuE2 development renders. It runs ACE feasibility and then the approved corpus training, before returning to the existing queue for all remaining development renders and the combined package. The handoff preserves nine finished YuE2 renders and all checkpoints; one unfinished render was cancelled and removed from the active journal only after its worker exited. The prior queue, failed ACE path-validation attempt, and interrupted render record are archived under `attempts/overnight-priority-handoff-1794201330/`. Live overnight state is recorded in `overnight.json` and `overnight.log` in the study directory. Training longer is a hypothesis about adaptation, not evidence of improved listening quality.

ACE feasibility subsequently passed in job `43e0ab5cb1914150bf17c7c6f6669281`: 100 optimizer updates, a nonzero saved adapter, and valid original/adapted 30-second, 48 kHz stereo renders with different hashes. The full corpus run is `6592106140f14f1db7e56badc6f2a238`. `ops/watch_overnight.py` refreshes `STATUS.txt` every 30 seconds while the supervisor is alive, and records completion or a failure for morning review. This is local status reporting, not a scheduled chat notification.

The new models must first complete 100 updates on four distinct training families, save a nonzero finite adapter, reload it in a separate worker, and generate both original and adapted 30-second stereo audio. Identical original/adapted audio, nonfinite or silent output, failed jobs, or swap growth above 4 GiB fail this check. The feasibility training limit is two hours; each feasibility render is limited to 45 minutes. Passing establishes mechanical feasibility, not musical quality.

The SA3 run starts fresh because the existing local trainer does not restore optimizer state when loading an adapter. Its recipe follows the previous 47-second, rank-16 DoRA run. ACE uses the pinned official corrected trainer, rank-8 LoRA, FP32 MPS, and 30-second chunks. YuE2 uses rank-8 LoRA on its NAR attention and MLP projections, FP32 MPS, ten-second latent chunks, and layer recomputation. Short tails of at least one second are retained. Whole-region captions remain attached to these model-specific chunks; these are not new passage annotations.

YuE2's AR semantic composer is frozen. Its training forward uses text-only acoustic conditioning, while inference uses generated semantic tokens and text. Consequently this condition tests acoustic adaptation, and cannot establish that fine-tuning improved YuE2's semantic composition. The implementation uses official inference code plus a separately pinned community trainer forward and checkpoint conversion. It does not require the community MERT encoder or fabricated lyrics.

## Listening and selection

The user requested all three models together. Once all three development sets are complete, the queue builds one combined blind package at `listening/sa3-medium-ace-step-xl-yue2-development/`. Individual packages remain internal preparation artifacts. The combined package reuses verified normalized audio through hard links, so combining the sets does not duplicate their audio storage. With every planned checkpoint available, the amended combined development package has 136 pairs.

All models use the same directions, 30-second duration and seeds 61108 and 61109. Both original and adapted versions receive exactly the same effective prompt, including the existing trigger. Each model retains its own documented sampling algorithm. These comparisons estimate an adaptation effect within each model; optimizer steps and absolute scores are not interchangeable measures of training effort across architectures.

Development packages contain every planned checkpoint that was actually saved, paired with the original model for all four development families and both seeds. With every amended target reached, that is 40 pairs for SA3 and 48 pairs each for ACE and YuE2. Repeated original renders are reused. Complete the usefulness and prompt-fit ratings for both samples; leave the defect field blank when no defect is heard. Select using adapted mean usefulness, then adapted mean prompt fit, then fewer samples with reported defects, then the earlier checkpoint. The selection command saves the response hash and checkpoint hash and refuses to replace an existing selection.

Final listening uses eight new families, two seeds, and the original plus selected adapter for each model. Three qualifying models produce 48 pairs and 96 clips, split into six eight-pair sessions. An original/adapted pair is loudness matched using gain only, with common pair loudness no higher than -18 LUFS and sample peaks no higher than 0.95. This is sample-peak headroom, not a true-peak measurement. Float WAVs preserve the result without clipping. Durations, finite samples, stereo channels and non-silence are checked before packaging.

The participant folder contains generic A/B filenames, musical directions, audio players, WAV exports, browser autosave and response import/export. Model and checkpoint identities, render paths, loudness gains and hashes remain in a separate private key. Share only the participant folder, never the study root or `private/`. Preference is A, B, both equally, or neither. The scorer keeps equal and neither counts separate and averages repeated-seed differences within family. Record who supplied each response file before interpreting it; development ratings do not become final evaluation ratings. Results are descriptive for the participating listener, without a population or DAW-productivity claim.

## Running the study

Run commands from the repository root. SA3 and YuE2 have completed their 10,000-update runs. The overnight supervisor owns ACE work; inspect its status before launching another queue.

```sh
./.venv/bin/python3 scripts/local_model_study.py status
cat .local-studio/three-model-study-20261108/overnight.json
```

The serial queue waits for the SA3 owner, renders its development set, checks ACE and YuE2 feasibility, and then trains and renders development sets for qualifying models. It records each failure in `queue.json` and does not treat a failed model as a completed condition. A queue lock prevents duplicate supervisors. Individual Metal workers also use an exclusive lock across stores. The pre-existing SA3 worker predates this lock, so the queue explicitly waits for that run to finish.

Training reports are never silently replaced. Render journals reuse completed jobs and refuse to retry failed or interrupted jobs without inspection. A corpus run stopped by its time budget may proceed with saved planned checkpoints; a run with no planned checkpoint fails. An error is not permission to substitute an older model or move to cloud compute. If a model cannot qualify, keep the failure record and use the extra week for that model.

After development listening, import the downloaded response file for each model:

```sh
./.venv/bin/python3 scripts/local_model_study.py select --model sa3-medium --responses /absolute/path/to/responses.json --key .local-studio/three-model-study-20261108/private/sa3-medium-ace-step-xl-yue2-development-key.json
./.venv/bin/python3 scripts/local_model_study.py render --model sa3-medium --role evaluation
```

Repeat those two commands for `ace-step-xl` and `yue2`, using the same combined response file and key. Selection filters the combined responses to the requested model. Then build the final package:

```sh
./.venv/bin/python3 scripts/local_model_study.py package --role evaluation --models sa3-medium ace-step-xl yue2
```

For a deliberately smaller Tuesday set, specify only the models that qualified. The package builder refuses incomplete pairs and missing frozen seeds or briefs. It does not silently reduce the requested model set. To score a returned final response file:

```sh
./.venv/bin/python3 scripts/local_model_study.py score --responses /absolute/path/to/responses.json --key .local-studio/three-model-study-20261108/private/sa3-medium-ace-step-xl-yue2-evaluation-key.json --output .local-studio/three-model-study-20261108/final-scores.json
```

## Studio and runtime setup

The source Studio now exposes the three model families through its existing collection, authorization, training, adapter selection, generation and export flow. Passage editing remains available only for the existing SA3 backend. Optional backends support adapter strength 0 or 1 and fresh training, with their limitations shown in Setup. Switching models clears the selected adapter.

ACE and YuE2 use the separate `.local-runtime/torch-env` interpreter. This avoids replacing the bundled MLX runtime. Their source checkouts and weights are pinned in `ravi/local/backends.py`; registrations are local to a Studio store and include the wrapper source directory. Register with another store using:

```sh
./.venv/bin/python3 scripts/setup_study_models.py ace-step-xl --register /absolute/path/to/studio-store
./.venv/bin/python3 scripts/setup_study_models.py yue2 --register /absolute/path/to/studio-store
```

The setup script downloads only pinned weights; it does not bootstrap a new computer's Python environment or clone the source checkouts. Existing runtime dependencies are recorded in the study's `torch-requirements.txt`. The source revisions are ACE `ca1e85fe9430179831e6bc6be790c332190a3866`, official YuE2 `1116bea76032bee5668e5f097294d082fa0b84f0`, and YuE2 trainer `4578039513304149fdfd1c00a22783f06812997f`. A separate ad-hoc-signed app was built at `.build/three-model-studio/rAvI Studio.app`, reusing the unchanged native shell and replacing its copied Python/UI resources. Its packaged server, UI assets and optional runtime catalog passed a temporary-store check. The open app remains intact. Ravi's hardware and a clean-machine installation remain unverified.

The optional checkpoints occupy approximately 29 GB. Model downloads preserve a 10 GiB free-space reserve. Listening packaging, which holds only one pair of audio clips in memory, preserves 5 GiB; this was adjusted for the overnight run to accommodate all three completed listening sets without deleting original recordings, checkpoints, or renders. The 4 GiB swap-growth stop remains unchanged. Successful ACE encoding removes its temporary resampled chunk WAVs. After successful study training, the queue records hashes and sizes in the job's `reclaimed-cache.json` and removes that job's reproducible prepared audio and encoded tensors. Source audio, metadata, adapters and listening outputs remain. Failed training caches are retained for diagnosis. Published renders and identical listening controls use hard links when supported to avoid duplicate storage. No older training runs or model packs are deleted.

Overnight disk housekeeping also removed duplicate generated app staging after byte-for-byte verification against the retained native app, plus regenerable PyInstaller caches (`build-staging-reclaimed.json`). During ACE preprocessing, redundant prepared WAVs were removed only after every ACE chunk had been written and hash-verified; the chunk WAVs used by the active encoder remained intact (`jobs/6592106140f14f1db7e56badc6f2a238/reclaimed-prepared-during-encode.json`). The completed 6k source run's reproducible cache was reclaimed using the same audited helper; its recordings, adapters, renders and job records remain in `.local-studio/v5-medium-human-20261105/`. The completed `v5-medium-20261105` and `v5-small-20261105b` runs also had only their reproducible caches reclaimed, after checking that original/decoded recordings and saved checkpoints existed. References to those per-job hash manifests are in `completed-cache-housekeeping.json`.

## Evidence for the paper

On 8 November, the initial optional-model checks stopped before training because the feasibility collection lacked a validation recording. The corrected collection contains four training families and one development validation family. Those pre-submission failures are operator setup failures, not evidence about model capability. Subsequent ACE attempts exceeded the 4 GiB swap-growth limit during model loading; the revised loader streams only the phase-required tensors and excludes unused components from training. YuE2 completed its 100-update feasibility run and adapter save/reload after correcting the documented VAE output length of `1920*T - 64` samples. Original and adapted feasibility renders are both exactly 30 seconds. All earlier attempts remain under the study's `attempts/` directory. Full-corpus training and listening results must be read from their live reports.

The primary manuscript remains `EAIM_Template/paper/main.tex`. Existing caption-source and passage-edit findings are separate experiments and remain unchanged. Add this extension to Methods and Results only after checking the training reports, selected checkpoint hashes, final private key and returned responses. Report achieved update counts, wall time, peak process memory, swap growth, model-specific training scope and failed feasibility attempts. Do not describe all three models as validated merely because all three appear in the catalog.

Software verification includes the local Studio regression suite, Svelte checking/building, and `scripts/check_optional_backends.py`. The latter tests a tiny random YuE2 model on CPU, including reference-forward parity, frozen base gradients, activation recomputation and adapter save/reload. It is not full-weight MPS evidence. Full-weight feasibility and listening results live in the study reports as they complete.

Primary implementation sources are [ACE-Step](https://github.com/ace-step/ACE-Step-1.5), [official YuE2](https://github.com/multimodal-art-projection/YuE), [YuE2 acoustic LoRA trainer](https://github.com/Starnodes2024/ComfyUI-YuE2-Trainer), and the [YuE2 checkpoint conversion](https://huggingface.co/Comfy-Org/YuE2).
