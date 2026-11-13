# rAvI local composer studio: continuation report

**Prepared:** 4 November 2026  
**Owner:** Michael Clemens  
**Repository:** `/Users/mclemens/Development/brain-paper`  
**Current instruction:** Stop experiments and provide this single-file report for another agent. **Do not treat proposed experiments below as instructions to launch them.**

## 1. Current conclusion

The local pipeline can import the corpus, preserve/edit metadata, train SA3 adapters, generate audio, audition comparisons, and export files. That establishes engineering execution, not useful personalization.

Two actual 100-recording SA3 Small runs have completed. The first had an adapter-target configuration defect. We audited and corrected that defect, reran training with the same recordings and captions, and collected a second blind listening response. **Neither corrected checkpoint was singled out as preferred.** The original model remains the defensible reference. Some outputs from the previous adapter were liked, but no reliable general quality ranking or personalization benefit is established.

The user is frustrated by inconsistent claims, unclear corpus counts, and the distinction between smoke tests and real training being blurred. Be precise about what ran, what was actually listened to, and what is still hypothetical. Do not blame the corpus, claim that more training is needed, or declare the problem fixed without evidence.

No new training was launched after receiving the corrected-run feedback. The two recent training/render orchestration processes and their audit processes completed. No additional experiment was started to prepare this report. No AWS operations were performed for these recent local runs. Current cloud resource status was not checked.

## 2. Product goal and user requirements

The goal is a composer-led, local-first tool: import a personal corpus, listen to it, write or edit descriptions, review optional automatic suggestions and section boundaries, fine-tune a model, generate or restructure music, audition versions, and export to a DAW.

Important requirements:

- Processing and composer audio stay local. Explicit setup may download models/dependencies; this is different from uploading music for processing.
- Prioritize macOS/Apple Silicon; eventual Windows/Linux support is desired. WebGPU was suggested, but the implemented training backend is MLX, not WebGPU.
- A physical 8 GB Mac is an important target. **All reported recent testing used an M4 Pro with 48 GiB unified memory.** An “8 GB workload” setting is not hardware validation.
- DAW use matters. VST/AU integration was discussed, but no working plug-in is implemented.
- Metadata editing is a central product capability. A folder of audio with inaccurate or absent descriptions is not an adequate composer workflow.
- Automatic suggestions must remain editable drafts. Human review, permission to train on unverified metadata, and inferred metadata accuracy are separate concepts.
- Onboarding should be a stepper with one concrete task at a time, little text, and clear explanations of model downloads, licenses, external pages, and what the composer needs to do.
- The user disliked the earlier web UI, excessive AI-oriented language, awkward collection names, and the collection dropdown. Hallmark was investigated as design inspiration; do not assume that a new service or hosted UI is required.
- Use plain composer-facing language; `$avoid-ai-writing` was explicitly requested. Do not use GSD skills.
- Read `AGENTS.md` and `PRODUCT.md` before interface work. Forbidden fonts: Instrument Serif, Montserrat, Playfair Display, DM Serif Display, Libre Baskerville, Cormorant Garamond, Public Sans, Poppins/Poppin, Lato, Space Grotesk, Schibsted Grotesk. Keep fonts local.
- The user explicitly requested adversarial agent review. Three agents reviewed the data, training, and inference paths during the recent audit; their conclusions are summarized below.

## 3. Historical research versus the current local application

The original project accompanies “Building My Replacement” and used Ravi Krishnaswami's advertising-music corpus for cloud research on section regeneration, caption sources, and model comparison. `docs/HANDOFF.md` begins with an October cloud handoff; its statement that training/evaluation is finished refers to that historical research, **not** to validation of the local product.

Historical research entry points are `eval/decisions.md` and `docs/experiment_map.html`. The old handoff reports cloud SA3 Medium and ACE-Step experiments, metadata arms, and mixed section-regeneration evaluations. Those claims were not revalidated during this local audit and must not be transferred to the local Small/full-mask recipe. Cloud infrastructure and prices in the old handoff are dated, not live inventory. Do not start or change AWS resources based on them.

The local product lives in `desktop/` and `ravi/local/`. Older `web/`, `training/`, and listening/research applications coexist in the repository. Do not replace them indiscriminately.

## 4. What has been implemented locally

### Application and storage

- Tauri desktop shell, Svelte frontend, loopback Python service with session-token and origin checks.
- Local project JSON, jobs, prepared audio, latent caches, checkpoints, and generated assets.
- Short-lived workers for preparation, encoding, training, generation, analysis, and transcription. Resource-heavy jobs run serially.
- On macOS, processing workers use network-denied `sandbox-exec`, Python socket audit hooks, and offline Hugging Face settings. The explicit installer is network-enabled.
- Native and development stores are separate. The standalone app uses its OS application-data directory; CLI experiments below use isolated stores in `.local-studio/`. Do not assume those experimental adapters automatically appear in the native app's collection selector.
- Original audio preserved. Compressed input gets a floating-point working WAV decoded to actual EOF. Hash checks prevent exact duplicate imports.
- Edits preserve decoded samples outside the selected region; fades are inside the region. WAV/MIDI export and Basic Pitch transcription exist. MIDI is an editable draft, especially for mixtures.

### Metadata and analysis

- Whole-piece prose, timed sections, family/split assignment, metadata revisions/history, optional musical details, and excerpt previews.
- Optional details currently include instruments, vocals, mood, texture, playing techniques, and tempo.
- Confirmed details are serialized deterministically into training text. Unconfirmed/dismissed details are omitted. Section details do not silently inherit whole-piece facts. Gaps outside described sections are excluded when sections are used.
- Suggestions are separate from composer-owned text. Content edits invalidate review; preparation and preview use matching text.
- Local CLAP-based helper ranks a fixed vocabulary and produces draft structured candidates/coarse acoustic sections. **It is not a validated free-form music captioner or a reliable musical-form analyzer.** Ranking scores are not calibrated probabilities.
- Training on unverified descriptions now requires separate explicit permission bound to audio/metadata content. That permission does not mark metadata human-reviewed.

### Onboarding and design

- Five-stage guide: Recordings → Descriptions → Comparison → Training → Listen & export.
- New collections enter the guide; existing populated collections are not forced through it. Progress/dismissal are saved in project data.
- Current stage exposes its actual task; keyboard navigation, focused headings, review counts, and unsaved-edit guards were implemented.
- Setup explains the selected model, download size, terms, and optional token help. Suggestions are optional rather than mandatory questionnaires.
- Research-informed design decisions are documented, not validated psychological claims. The five stages are workflow dependencies, not a scientifically optimal count.
- A fresh-store/no-installed-model setup was partially tested. The existing clean-install report still lists remaining download/retry/native file-picker/end-to-end first-run checks. Do not call completely fresh installation or an unassisted composer pilot fully validated.

### Release limits

This is an experimental Apple Silicon app. Windows/Linux backends, VST3/AU, physical 8 GB compatibility, signed/notarized distribution, release dependency locking, and broad composer usability/quality validation remain open. The app build is local/ad-hoc signed.

## 5. Early tests: useful engineering evidence, not 100-song trials

Several earlier fast runs led to confusion. Keep them distinct:

| Test | Actual scale and outcome | Interpretation |
|---|---|---|
| Initial packaged smoke | Synthetic tones, only a few training updates; generation/edit/MIDI/lifecycle checks | Execution only |
| SA3 Small benchmark | Four training pieces plus one held-out; 137.04 seconds, 12 crops, 500 updates | Small timing check, not a 100-song result |
| SA3 Medium local benchmark | Same four training pieces; eight 30-second-bounded crops; 20 updates then continuation to100 | Completed locally; ~152.90s whole benchmark; memory exceeds8GB target |
| ACE-Step1.5 base | Same small benchmark data;12 crops/12 updates, MPS float32 LoRA | CLI engineering test; ~20.81s training including load/save; ~13.78GiB peak training RSS; not8GB-capable in that configuration |
| Stable Audio Open1.0 | Same small corpus;12 updates of full generator/DiT weights, frozen encoder/codec | Full-generator tuning, not every component;161.30s whole load/render/train/save/reload process;18.50GiB peak MPS driver allocation; not8GB configuration |
| Structured metadata walkthrough | Three Ravi recordings: two training families and one comparison;20 then100 total updates |34 engineering checks passed in76.10s; not proof of caption accuracy or useful adaptation |

SA3 is the native app's active training path. SAO and ACE checks are isolated CLI tools, not finished native Studio backends. Medium completed locally before this audit; it was **not** rerun on the100-recording corpus after the target fix.

The structured walkthrough exposed an important label problem: the composer heard electric guitar in “Gentle Touch NS,” while inherited prose and a structured field said acoustic guitar. The automatic helper suggested bass guitar, which was also not validated. In that small blind comparison the original model was preferred. This is evidence to examine captions, not proof that structured formatting caused the bad output.

Earlier benchmark reports may describe pre-audit adapter targets and misleading generic generation `steps` fields. Do not interpret them as tests of the new v4 recipe.

## 6. Corpus accounting and selection

Source: `/Users/mclemens/Downloads/ravi_dataset`.

- Inventory identified725 MP3 recordings; one generated WAV was excluded from source selection.
- The first demo used100 filename-ordered copies, not a defensible representative selection. One initial manifest exposed76 captions and24 apparently missing; searching the complete caption archives later found coverage for all725 recordings.
- Caption sources include `captions/midasheng.jsonl` (616) and `captions/midasheng_test.jsonl` (109), plus older pilot revisions. These are machine captions, not newly reviewed annotations.
- The later selection used acoustic descriptors from beginning/middle/end windows, caption keyword tags, provisional title families, and clustering to propose100 training and20 comparison recordings. Seed20261103. This is exploratory diversity sampling, not proof of perceptual representativeness.
- Selection directory: `.local-studio/representative-corpus-20261103/`.
- User explicitly approved training that proposal. Both real100-recording runs preserved it.
- Actual decoded durations: **100 training recordings,3507.168seconds (58.45min);20 comparison recordings,583.392seconds (9.72min).**
- Exactly299 prepared excerpts cover all100 training sources; no comparison source appears in training sidecars.
-120 working-audio hashes are distinct. Title-family separation and exact hashes do not rule out musically related versions or near duplicates.

### Compressed-duration correction

MP3 header frame counts overstated duration in this dataset. Earlier selection durations/window placement used those headers; actual import/training decodes to EOF. Five selected training pieces are actually shorter than the intended15-second eligibility threshold. The original selection is retained for reproducibility; do not silently replace those files and still call the new run identical.

Current selection/import code counts actual decoded frames. The selection script requires a new output directory and refuses overwrite. Historical selection CSVs may retain estimates; actual imported-corpus records and frozen projects are authoritative for executed runs.

### Metadata limitation in the100-recording runs

Both runs use the same whole-recording machine prose repeated across excerpts. There are no newly listener-verified passage descriptions or structured-detail ablations in these runs. Every encoded prompt matches its intended frozen source caption, but correct pairing does not establish musical truth or temporal accuracy.

## 7. First actual100-recording run

Directory: `.local-studio/representative-training-20261103/`.

- SA3 Small, fresh rank8 DoRA, batch1, learning rate1e-4, seed42,1000 updates.
-15-second bounded excerpts, full-mask training, frozen duration conditioner, no caption augmentation.
- Four checkpoints:250/500/750/1000.
- Erroneous target override adapted192 DiT layers, about5.55M trainable parameters.
- Training job including preparation/encoding:389.69s. Preparation9.93s, encoding19.5s, training stage360.22s.
- Whole workflow including imports and18 renders:453.82s (7m34s).
- Peak sampled RSS1.017GiB; MLX peak3.478GiB; reported swap growth0. These memory measures overlap—do not add them.
-18 renders:3 prompts ×2 seeds × original/step250/step1000. Each15s,44.1kHz stereo,8 sampling steps, adapter strength1.
- Playback copies loudness-matched and labels independently shuffled per group. Answer keys saved separately.

The historical project erroneously stored `reviewed=True` for user-authorized machine captions. Reports explicitly said unverified; this was a provenance/review-status bug, not absence of training authorization. Do not rewrite the completed run's flags to conceal it.

### First listening feedback

Source: `/Users/mclemens/Downloads/ravi-100-listening-notes.json`.

- Acoustic seed42: original preferred; step250 mushy; step1000 criticized for noisy ending.
- Acoustic seed173: all okay, step1000 noisy ending.
- Piano/strings seed42: original and step1000 okay; no explicit winner.
- Piano/strings seed173: step1000 timing criticized.
- Electronic seed42: original good; both adapters unusable.
- Electronic seed173: blank, not reviewed.

Five nonempty qualitative responses, not six forced-choice trials. At that point two explicit preferences favored original and none explicitly favored an adapter. Do not manufacture a win rate.

## 8. Adversarial audit and implemented fixes

Three independent agents examined data, training, and inference. Root inspected and integrated fixes, and training/inference changes received follow-up review. Scope was the local pipeline and pinned upstream paths—not a proof that every repository file is correct.

Pinned Stable Audio source: `.local-runtime/stable-audio-3`, commit `77e0398c26f7d22d801ec1bb036307e8b231f741`.

### Confirmed defects addressed

1. **Target override:** `--exclude seconds_total` replaced upstream exclusions, rather than adding to them. It adapted52 layers that reference defaults protect. New recipe restores all nine exclusions: `to_timestep_embed`, `to_cond_embed`, `to_global_embed`, `to_local_embed`, `global_cond_embedder`, `project_in`, `project_out`, `preprocess_conv`, `postprocess_conv`. Corrected Small has140 DiT adapter layers.
2. **Recipe provenance/continuation:** `ravi/local/recipe.py` records effective target/optimizer settings. Version `local-mlx-fullmask-v4-protected-targets`. Recipe changes affect the cache fingerprint; old-recipe continuation is rejected. Worker rejects mismatched recipes, and missing-recipe continuation, before loading models. Old adapters remain available for comparison generation.
3. **Review semantics:** separate scoped `training_authorization` from `reviewed`. Permission binds to source/conditioning content and invalidates after changes. Future batch runs leave unverified captions unreviewed; preview/readiness disclose this status.
4. **Inference accounting:** generic job `steps=1000` had not been actual sampler count. New generation jobs record8, and `effective-inference.json` records actual seed,duration,dtype,guidance,strength.
5. **Adapter loader:** upstream can skip unmatched targets with warnings. `ravi/local/adapter_guard.py` now validates tensors, shapes, finiteness, target coverage, and actual merge counts. Invalid/partial adapters fail before rendering. Intentional no-adapter baselines and valid strength0 are allowed; unsupported gated adapters are rejected.
6. **Selection preservation:** new output required; existing proposals cannot be overwritten.

### What was not a demonstrated bug

- Official upstream intentionally trains on BASE rectified-flow weights and applies adapters to ARC inference weights. Do not call BASE→ARC inherently wrong.
- All12 adapted renders in the first run actually merged all192 intended layers. Partial loading did not cause that run's failure.
- Same-seed comparison paths used the same sampler settings: fp16,CFG1,APG1,8 steps,sigma maximum1.
- Loudness matching was numerically correct. The saved export applies linear whole-clip attenuation to avoid clipping; it does not create localized noisy endings. No fade was added to hide them.
- Optimizer defaults differed from some other templates, but the audit did not justify rewriting the learning rate, schedule, weight decay, and target scope simultaneously.

### Diagnostic evidence, not causal proof

A hypothetical zero-update BASE-norm DoRA transfer changes ARC `project_out` by5.74% relative weight norm and `postprocess_conv` by3.61%. These were among incorrectly adapted protected modules. That explains a plausible mechanism, not an audible causal conclusion.

The first run's final acoustic decoder peaks reached6.59 and5.32 near the endings, before export gain. Last-second RMS was+6.2/+3.2dB above preceding audio, while originals decayed−16.7/−33.4dB.

206 full excerpts encode to162 latent frames but161 valid mask entries, following preencoder/codec alignment. The15s cap aligns down to about14.954s. Padding is masked; no inverted mask was found. Whether this contributes to endpoint behavior remains untested.

### Verification completed

-83 local Python tests passed.
-7 frontend workflow/onboarding tests passed.
-Svelte check:0 errors,0 warnings.
-Native macOS build succeeded after allowing Metal initialization outside the execution sandbox.
-Packaged worker tested to reject stale recipes before model loading.
-Adapter tests include actual pinned parser and Small/Medium loader functions with tiny safetensors and a NumPy substitute for MLX. They verify integration behavior, not real-model musical quality.

These counts refer to the audit checkpoint, not a fresh full-repository test run during this handoff.

## 9. Corrected100-recording run

User explicitly requested retraining after the audit. Directory: `.local-studio/corrected-training-20261104/`.

Same selected audio, splits, family assignments, captions, durations, seed,1000-update budget, model, and generation settings. Fresh adapter; no old weights/optimizer state resumed. Deliberate training-method change: restore protected targets. Review flags/provenance correctly distinguish permission from review.

-100 training sources,20 comparison sources,299 excerpts; exact frozen corpus/conditioning match verified.
-140 adapter layers,420 finite tensors per checkpoint;250/500/750/1000 saved.
-Training job including preparation/encoding:319.4s (5m19s).
-Whole import/train/render/comparison workflow:392.28s (6m32s), excluding later audit time.
-Peak RSS2.007GiB; MLX peak3.264GiB. Not additive; not8GB validation.
-18 new renders: original/corrected250/corrected1000 ×3 prompts ×2 seeds.
-Six previous1000 source renders reused unchanged, producing24 listening samples total.
-All six regenerated original controls match earlier originals sample-for-sample.
-All new adapters passed complete application checks.
-Within-group playback loudness spread about1.49e-9LUFS.
-One corrected final acoustic sample still has raw peak5.85 and last-second/body RMS+2.87dB. Some other tail measures improved, but these are not musical-quality scores.

### Prompts and listening design

Seeds42 and173;15-second44.1kHz stereo output;8 sampling steps; adapter strength1.

1. “Soft acoustic guitar with a slow pulse and sparse sustained accompaniment.”
2. “Gentle piano and bowed strings, slow and reflective, without percussion.”
3. “Energetic electronic music with synthesizers, bass, and a driving drum rhythm.”

Four conditions are shuffled independently per group. Playback files are loudness-matched; underlying raw exports remain available. The interface collects a free-text response per group. It does not separately require ratings for caption fit, clarity, coherence, endings, style adaptation, and usefulness; this limits interpretation.

## 10. Latest listening feedback: authoritative current result

Source: `/Users/mclemens/Downloads/ravi-corrected-100-listening-notes.json`, timestamp `2026-11-04T18:13:48.160Z`.

| Group | Labels A/B/C/D | User's exact note |
|---|---|---|
| Acoustic42 | corrected1000 / corrected250 / previous1000 / original | “Sample C is by far the clearest...” |
| Acoustic173 | corrected1000 / corrected250 / original / previous1000 | “Sample C and sample D seemed pretty good :) A is super watery.  And D has some weird artifacts at the end.” |
| Piano/strings42 | original / previous1000 / corrected1000 / corrected250 | “Honestly all of these are pretty darn good :D ” |
| Piano/strings173 | previous1000 / corrected250 / corrected1000 / original | “A and D are the best for sure.” |
| Electronic42 | corrected250 / previous1000 / original / corrected1000 | “C is the only usable one.” |
| Electronic173 | original / previous1000 / corrected250 / corrected1000 | “A is probably the best.  Everything else is meh.” |

Interpretation:

- Neither corrected checkpoint was singled out as preferred; both are included in one all-good piano group.
- Corrected1000 acoustic173 is the “super watery” sample.
- Original wins the two electronic judgments, one explicitly “only usable.”
- Previous1000 is clearest acoustic42, shares favorable judgments acoustic173/piano173, and still has a reported ending artifact acoustic173.
- Some judgments differ from the first round on the same underlying previous renders. A sample can be clear yet have a bad ending; timing and overall preference can also differ. The comparison set and group loudness targets changed. Preserve both responses; do not dismiss one or overstate a stable ranking.
- No statistical significance, population preference, or general win rate is warranted. One composer, six qualitative groups, three prompts, two seeds.
- This feedback does not prove undertraining, overtraining, bad corpus quality, superiority of broad adapter targets, or failure of structured captions. These100-recording runs did not test structured formatting at all.

Raw notes and resolved identities are archived in the corrected listening directory. No additional training was launched after this feedback.

## 11. Metadata literature and what it did—and did not—establish

The user pointed to `https://arxiv.org/html/2611.00685v1`. A focused narrative review is in `docs/METADATA_LITERATURE_REVIEW_20261103.md`; it is not an exhaustive systematic review.

It considers structured/temporal captions, audio-to-metadata versus metadata-to-prose, FUTGA, MusicCaps, Song Describer, LP-MusicCaps, Mustango, temporal grounding, and human-AI interface research. The design inference was to keep observations, wording, temporal scope, provenance, and review state distinct.

That motivated optional structured fields and deterministic serialization, not a claim that fields improve SA3 music. The starting paper's much larger training regime is not evidence of rapid personal fine-tuning on100 songs. Structured versus prose would require identical musical facts and all other training conditions held fixed.

Open work includes caption correctness and correction burden, actual excerpt-level scope, model token limits, broader local captioner evaluation, and explicit whole-piece inheritance controls. A large corpus auto-captioning pass should not automatically approve its output.

## 12. Remaining questions and possible continuation

**These are proposals, not work currently running or newly authorized by this report.** The user asked to stop and hand off.

1. Define success with the composer: what recognizable characteristic should adaptation add, beyond general audio quality? The current broad prompts mainly expose defects and do not directly measure learning Ravi's musical identity.
2. Diagnose inference strength before spending more training time. Existing checkpoints permit a matched strength sweep. Preserve original controls, prompt/seed, sampler, duration, and raw level diagnostics.
3. Separate endpoint behavior from general musical quality: compare durations and boundary conventions deliberately. Do not hide problems with a fade and call training fixed.
4. If testing training changes, isolate one factor. A zero-update transfer control, restored-target versus broad-target control, or changed boundary handling should each have explicit reasoning and matched settings.
5. Review actual audio excerpts/captions before a caption experiment. Correct instruments and temporal scope, preserving new metadata revisions. Avoid simultaneously changing corpus selection, label facts, format, optimizer, target layers, and duration.
6. Improve evaluation fields: usefulness, intended musical trait, caption fit, coherence, and ending defects separately; allow ties/neither/unclear. More seeds and another listener can assess repeatability without treating crops as independent composers.
7. Keep Small versus Medium/SAO/ACE distinctions explicit. No corrected100-recording Medium/SAO/ACE comparison exists yet.
8. Product work remains: complete clean-install onboarding, real8GB offline tests, usable manual annotation, model setup clarity, and composer/DAW workflow validation. Interface polish cannot substitute for useful generation.

The previous assistant recommended lower adapter strength before further retraining, but **that strength sweep has not been performed**. It is not a proven remedy.

## 13. Code and artifact map

All paths below are relative to `/Users/mclemens/Development/brain-paper` unless absolute.

| Path | Purpose |
|---|---|
| `ravi/local/recipe.py` | Versioned corrected training recipe/protected targets |
| `ravi/local/worker.py` | Preparation, encoding, training/inference commands, float WAV writer, worker network policy |
| `ravi/local/jobs.py` | Serial orchestration, cache fingerprint, continuation checks, recorded job settings |
| `ravi/local/adapter_guard.py` | Complete adapter-application checks around pinned inference |
| `ravi/local/metadata.py` | Review/authorization, details, conditioning, crop plans, preview/readiness |
| `ravi/local/store.py` | Imports, decoded audio, project mutations, provenance |
| `ravi/local/analysis.py` | Local optional suggestion helper |
| `ravi/local/catalog.py` | Model/runtime pins, workload profiles |
| `desktop/src/` | Composer frontend; metadata/review/preview/onboarding components |
| `scripts/train_selected_corpus.py` |100-recording run orchestrator; requires fresh `--output`; optional previous report comparison |
| `scripts/verify_corrected_training.py` | Exact corpus comparison, fresh adapter and checkpoint checks |
| `scripts/audit_listening_renders.py` | Render levels/tails, audition scaling, DoRA weight-transfer diagnostics; no audio judging |
| `scripts/select_representative_corpus.py` | Exploratory selection; requires fresh output |
| `scripts/audit_demo_corpus.py` | Corpus accounting/decoded duration work |
| `scripts/test_local_torch_models.py` | Isolated ACE/SAO engineering tests |
| `scripts/benchmark_composer_training.py` | Earlier SA3 timing experiments |
| `scripts/walkthrough_studio.py` | Isolated workflow/structured metadata engineering test |
| `scripts/build_studio.py` | Builds Python worker and native app |
| `ravi/tests/test_local_recipe.py` | Target/continuation/sampler-record tests |
| `ravi/tests/test_local_adapter_guard*.py` | Guard and pinned-loader integration tests |
| `ravi/tests/test_local_training_authorization.py` | Permission versus review regressions |

### Recent run artifacts

Both run roots contain `report.json`, `selection-frozen.json`, `project-frozen.json`, `jobs/`, project assets/caches, and `listening/index.html` plus `answer-key.json`.

First root: `.local-studio/representative-training-20261103/`.

Additional evidence there: `actual-imported-corpus.csv`, `decoded-duration-correction.json`, `decoded-identity-audit.json`, `checkpoint-validation.json`, `audit/render-metrics.json`, and archived/resolved first feedback.

Corrected root: `.local-studio/corrected-training-20261104/`.

Additional evidence there: `audit/verification.json`, `audit/render-metrics.json`, `audit/baseline-reproducibility.json`, `listening/composer-feedback.json`, `listening/composer-feedback-resolved.json`. All24 playback files and source paths are retained. Its listening page was opened in the default browser; no claim is made about which tab is currently visible.

Independent training-audit artifacts: `.local-studio/implementation-audit-20261103/training-adversarial-review.md`, `probe_dora_transfer.py`, `probe_dora_transfer.json`.

Logs: `.build/corrected-training-20261104.log`, `.build/implementation-audit-build.log`.

Model storage: `.local-studio/models`; experiment stores link to installed models. Pinned upstream runtime: `.local-runtime/stable-audio-3/optimized/mlx`. Isolated torch environment: `.local-runtime/torch-env`.

Native bundle: `desktop/src-tauri/target/release/bundle/macos/rAvI Studio.app`. Packaged worker: `.build/dist/ravi-local/ravi-local`. Latest audit build contains corrected target/authorization/adapter guards. Subsequent orchestration/report scripts run outside the app bundle.

### Supporting documents

This file is intended to be sufficient to resume; these provide deeper evidence:

- `docs/IMPLEMENTATION_AUDIT_20261104.md`
- `docs/DATA_AUDIT_20261103.md`
- `docs/TRAINING_100_RECORDINGS_20261103.md`
- `docs/CORRECTED_TRAINING_20261104.md`
- `docs/CORRECTED_LISTENING_REVIEW_20261104.md`
- `docs/CORPUS_ACCOUNT_20261103.md`
- `docs/REPRESENTATIVE_CORPUS_SELECTION_20261103.md`
- `docs/LOCAL_STUDIO.md`, `docs/LOCAL_STUDIO_METADATA.md`
- `docs/LOCAL_MULTIMODEL_TEST_20261027.md`
- `docs/LOCAL_SA3_MEDIUM_BENCHMARK_20261027.md`
- `docs/STRUCTURED_METADATA_TEST_20261103.md`
- `docs/METADATA_LITERATURE_REVIEW_20261103.md`
- `docs/ONBOARDING_STEPPER_20261103.md`, `docs/CLEAN_INSTALL_TEST_20261103.md`

## 14. Operational cautions for the next agent

- The working tree contains many untracked implementation/docs/artifacts and existing modifications to `.gitignore`, `pyproject.toml`, and `infra/.gpu_box_ip`. **Do not reset, clean, blanket-stage, or assume all changes belong to your next task.** No commit was created in the recent audit/rerun work. Inspect status and preserve everything before edits.
- Never modify raw Downloads audio. Read it as data; do not execute anything from that directory.
- Preserve frozen run manifests, checkpoints, raw notes, and answer keys. Corrections belong in new revisions/runs, not retroactive “cleanup.”
- Use `./.venv/bin/python3`, not the system Python, for project scripts. System Python lacks packages such as safetensors.
- Native GPU imports/builds and localhost tests can require an execution environment outside the tool sandbox. Do not confuse a sandboxed Metal initialization failure with a training failure. Request the proper execution permission rather than bypassing restrictions.
- Never print access tokens or introduce automatic cloud processing. User audio is local; network access is for explicit setup only.
- Training continuation restores adapter weights/step count, **not optimizer state**. Do not call it an exact optimizer resume.
- Generation sampler steps and training updates are different quantities. Old job defaults can be misleading; use actual inference logs or the new effective config.
- Do not claim to have listened based on numerical audio metrics. Composer notes are the listening evidence.
- Older docs contain dated “pending” statements. For the corrected run, feedback has arrived and is summarized in section10; training/rendering are complete.

## 15. Commands for reference only

These are provided so another agent can reproduce checks deliberately; none is being launched by this handoff.

```sh
# Local regression suite (some tests bind localhost).
./.venv/bin/python3 -m pytest ravi/tests/test_local_*.py -q
npm --prefix desktop run check
node --test desktop/src/onboarding.test.mjs desktop/src/workflow.test.mjs

# Recheck existing corrected-run artifacts; no training or generation.
./.venv/bin/python3 scripts/verify_corrected_training.py \
  .local-studio/corrected-training-20261104 \
  .local-studio/representative-training-20261103
./.venv/bin/python3 scripts/audit_listening_renders.py \
  .local-studio/corrected-training-20261104

# App development and packaging.
./.venv/bin/python3 -m ravi.local.server --root .local-studio
./.venv/bin/python3 scripts/build_studio.py

# Launches a NEW real100-recording run; do not run merely to read this report.
./.venv/bin/python3 scripts/train_selected_corpus.py \
  --output .local-studio/NEW_UNIQUE_RUN_DIRECTORY \
  --previous-report .local-studio/representative-training-20261103/report.json
```

**Stopping point:** All requested recent training and listening-result decoding are complete. The user wants another agent to take over from this report. The central unresolved problem is useful, controllable musical adaptation—not whether a training process can finish quickly.
