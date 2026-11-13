# Mac training fix: recipe v5 (5 November 2026)

**Status:** diagnosis complete; recipe v5 implemented and reviewed; Mac training runs in progress.
Listening results are not in yet. Nothing below is a claim about sound quality except where it
quotes the composer.

## Problem

Cloud SA3 Medium adapters (`runs_local/adapters/{A,B,E}_tier1`) sounded good to the composer.
Mac-trained SA3 Small adapters (`.local-studio/corrected-training-20261104/`) sounded worse than
the original model: "super watery", "mushy", odd or noisy endings, electronic prompts "unusable".
Both paths generate the same way (post-trained ARC weights, 8 steps, CFG 1, APG 1), so the
difference is in training.

## Method

Three adversarial reviewers (two Sonnet, one Haiku) audited the Mac data, training and inference
paths independently. Root verified the leading claims in code, then ran forward-only diagnostics
and diagnostic renders. No training was used to diagnose.

## Findings

### 1. Wrong inpaint-mask conditioning during Mac training (confirmed)

SA3 models take a local conditioning input: a mask channel (1 = keep the given audio, 0 =
generate) plus 256 context channels.

- Torch inference with no inpainting builds an all-zeros mask (`stable_audio_3/model.py:281-282`).
- The torch trainer uses `FULL_MASK` = zeros for 80% of steps and computes loss only where the
  mask is 0 (`stable_audio_3/training/diffusion.py:405-417`, `models/inpainting.py:198-199`).
- MLX generation passes `local_add_cond=None`, which becomes zeros (`models/defs/dit_mlx.py:257`).
- The upstream MLX trainer fed **ones** with silent context on every step
  (`optimized/mlx/scripts/lora_train_mlx.py:461-470`). Its documentation cites a parity check
  against a different trainer ("underfit"), not against the shipped torch code.

Forward-only check (`scripts/diagnose_local_training.py`): SA3 Small **base** weights, 64 cached
training latents, 5 fixed noise levels, identical noise, prompt and duration token per pair; only
the mask changed. Results: `.local-studio/diagnostics-20261105/mask-regime-sm-music.json`.

| Noise level t | Median loss, ones (Mac trainer) | Median loss, zeros (generation) | Zeros lower |
|---|---|---|---|
| 0.1 | 34.95 | 0.99 | 98.4% |
| 0.3 | 6.79 | 0.72 | 98.4% |
| 0.5 | 2.57 | 0.61 | 98.4% |
| 0.7 | 1.33 | 0.62 | 98.4% |
| 0.9 | 0.81 | 0.66 | 96.9% |
| All (320 pairs) | 4.65 | 0.68 | 98.1% |

A Sonnet reviewer audited this script before its result was used (Gate A). Accepted caveat: the
torch trainer never computes loss where the mask is 1, so the "ones" regimes are untrained either
way and the loss comparison supports, rather than proves, the code evidence. The decision rests
on the code path; the measurement agrees with it.

Interpretation: the Mac adapter spent its updates compensating for a conditioning state that
never occurs at generation, most strongly at low noise, where fine timbral detail is decided.
This is a plausible mechanism for "watery" and "mushy", not yet a listening result.

### 2. Endings: two separate causes (confirmed by renders)

Renders: `.local-studio/diagnostics-20261105/ending/` (acoustic prompt, seeds 42 and 173,
`ending-metrics.json`).

| Render | Final second vs body | Final 0.25 s vs body | Loudest point |
|---|---|---|---|
| Original model, 15.0 s | −16.6 / −33.0 dB | −28.7 / −40.3 dB | mid-clip |
| Corrected step 1000, 15.0 s | +2.8 / −2.1 dB | +7.3 / −2.6 dB | 14.96 s (seed 42) |
| Corrected step 1000, 14.8 s | +1.8 / −0.7 dB | +0.6 / −0.5 dB | mid-clip |
| Cloud B 6k on this Mac, Medium, 30 s | −12.9 dB | −65.7 dB | mid-clip |

- **Last-instant spike:** each 15 s excerpt encoded to 162 latent frames with 161 valid. The
  162nd frame was never trained but is always generated. Stopping at 14.8 s removes the spike.
- **No fade-out:** the adapter plays at full level to the cut at both lengths, while the original
  model and the cloud adapter fade. Mac preparation cut every recording into 15 s pieces and
  normalized **each piece** to −16 LUFS, which boosted fades and quiet tails (up to +43 dB) and
  taught "pieces end loud, mid-phrase". 68 of 299 excerpts were under 5 s.

### 3. The cloud adapter renders correctly on this Mac

The liked cloud adapter (B, 6000 steps) loads through the app's inference path with all 228
layers merged and ends with a natural fade. The Mac renderer is therefore not the problem.

### 4. Not the cause

- The November "protected targets" fix. The liked cloud adapter adapted those same layers
  (`exclude: [seconds_total]`, 684 tensors), and the Mac runs were poor both before and after.
- BASE-to-ARC weight transfer. Both paths train on base weights and generate with ARC.
- Captions. They reach the trainer intact (8–15 words, no truncation), though they remain
  unverified machine drafts.

## Recipe v5 (`local-mlx-v5-cloud-matched`)

| Setting | v4 (Mac, poor) | v5 | Cloud B_tier1 |
|---|---|---|---|
| Generation mask in training | ones | **zeros** (tracked patch) | zeros (80%) |
| Loudness | per 15 s excerpt | **one gain per recording**, −16 LUFS, ≤ −1 dBTP (`ravi/data/prepare_audio.normalise`) | one gain per recording |
| Examples | 15 s tiles, tails ≥ 1 s | **whole described regions**, split evenly only above 120 s | clips ≤ 47 s |
| Trainer window | 162 frames (1 never valid) | **whole frames**: 161 / 322 / 506 | 47 s |
| Short pieces padded with | zeros | **encoded silence** | silence extension |
| Timestep sampler | uniform | trunc_logit_normal | trunc_logit_normal |
| Effective-length shift | off | on | on |
| AdamW β2 / weight decay | .999 / 0 | .95 / .01 | .95 / .01 |
| Gradient clipping | 1.0 | off | off |
| Adapted layers | 140 (9 protected) | all but duration conditioner | all but duration conditioner |
| Trigger | none | `rvkr`, every caption; added to prompts for v5 adapters | `rvkr`, every caption |
| Model / rank / window | Small / 8 / 15 s | per profile; **32gb profile: Medium / 16 / 47 s** | Medium / 16 / 47 s |

Recorded differences from the cloud run: fp16 rather than bf16 base weights (the MLX trainer has
no bf16 path); full-generation mask only, where the cloud also sampled 10% random and 10% causal
inpaint masks; no caption augmentation, since the Mac captions are single prose fields.

The duration token keeps the upstream convention: an example's full length, even when the
trainer sees a window of it. A reviewer suggested capping it at the window length. That was
rejected, because labelling a mid-piece window as a complete piece would teach the model not to
end, the defect being fixed. The 32gb profile's 47 s window instead lets most pieces in this
corpus (median 32.3 s, 75th percentile 35.6 s) fit whole.

Code: `ravi/local/{recipe,catalog,metadata,worker,jobs}.py`,
`ravi/local/runtime_patches/lora_train_mlx_gen_mask.patch`, `scripts/apply_runtime_patches.py`
(hooked into `bootstrap_studio.py` and `build_studio.py`), `scripts/train_selected_corpus.py`,
`scripts/render_local.py`, `scripts/diagnose_local_training.py`.

## Review gates

**Gate A (diagnostic script, Sonnet):** trustworthy with fixes. Accepted: the loss result is
supporting evidence (above). Rejected: the claim that the trainer used different prompts; the
run's `prompt.json` matches the script's default exactly.

**Gate B (v5 code):** `/code-review high` plus Sonnet and Haiku domain reviewers. Fixed:

- 47 s window (new 32gb profile)
- gradient clipping off, matching the cloud
- no trigger at strength 0, so strength 0 equals the original model
- the patch check moved to job submission
- the orchestrator refuses a packaged worker without the patch and reads `request.json`
- `render_local --trigger`
- the patch script checks its apply result, and bootstrap reverses patches before switching commits

Rejected: capping `seconds_total` (above).

Noted but not changed tonight, as they predate this work:

- empty job folders on rejected submissions
- a preview reload that stops audition playback on save
- an unguarded log parse
- duplicated argument building in the diagnostic scripts

**Gate C (R1 listening page, Haiku):** pass on identity leaks, shuffling, provenance, durations,
and within-group loudness (0.000 LU spread). Flag kept deliberately: group "acoustic, seed 42"
plays about 9 dB quieter than the others. The matcher keeps every sample below clipping, and the
v4 sample's +7 dB end spike (the diagnosed defect) sets that group's level. Limiting it would hide
the defect under comparison.

**Gate C (R2 listening page, Haiku):** these checks pass.

- Shuffling: "original" falls on four different letters.
- Audio provenance: all 24 files match their source render (r = 1.00000 after one gain).
- Durations: all files are exactly 30.000 s.
- Within-group loudness: 0.00 LU spread, peaks ≤ 0.95.
- File format: identical, so file size gives nothing away.

The auditor marked render-to-checkpoint as unverified because generate jobs carry no `checkpoints` field. Root checked the jobs' `request.json` `adapter_path` instead: 24 of 24 match their answer-key step.

Flags kept:

- The "Reveal identities after listening" link. It is the same design as R1, and the composer is the only listener.
- Step 6000 on letter A in four of six groups. This is chance under a random shuffle, and reshuffling after inspection was avoided.
- The electronic prompt groups sit 0.7 LU below the others. This affects comparisons across groups only.

**Gate C (R3 listening page, Haiku):** these checks pass.

- Provenance: all 30 files match their source render (r = 1.00000).
- Checkpoints: the 18 renders labelled with this run's checkpoints load those checkpoints. The six `previous_step6000` renders load R2's step-6000 file.
- Trigger: every adapter prompt starts with `rvkr, `, and the six original-model prompts have no trigger.
- Durations: all files are 30.000 s.
- Loudness: within-group spread is 0.00 LU, with peaks ≤ 0.95.
- File format is identical across letters.

Fixed: the intro said "Captions are machine drafts", which is false for R3. The template (`train_selected_corpus.py`, `INTRO`) now states the caption source and names the earlier-run adapter plainly. R3's page text was corrected in place, so its letters and answer key are unchanged.

Rejected:

- Reshuffling. `random.SystemRandom()` shuffles each group independently. The previous adapter on A in four of six groups (uncorrected p ≈ 0.017 across many tests) is chance.
- A "−1 dBTP contradiction". That limit applies to the prepared training audio, not to model renders.

A re-review of the Gate B fixes (Sonnet) returned SAFE. Its one minor finding was fixed: the
packaged-worker guard now runs before any folder is created.

**Tests:** 96 local Python tests pass; Svelte check: 0 errors, 0 warnings.

## Runs

| Run | Settings | Status |
|---|---|---|
| R1 | Small, 8gb, v5, 1000 updates, seed 42 | complete: `.local-studio/v5-small-20261105b/`; 100 whole-piece examples, 192 adapted layers, mask zeros (trainer log); training 358 s, MLX peak 3.33 GB; listening page `listening/index.html` (original, v5 250, v5 1000, v4 corrected 1000), awaiting composer |
| R2 | Medium, 32gb (47 s, rank 16, 228 layers), v5, 6000 updates, seed 42, **machine captions** (MiDashengLM; the cloud arm D source) | complete: `.local-studio/v5-medium-20261105/`; trainer log confirms crop 506, 228 layers, mask zeros; training 10 864 s (3.0 h), MLX peak 9.6 GB; listening page `listening/index.html` (original, 2000, 4000, 6000; 30 s), awaiting composer |
| R3 | Same as R2, **human caption + genre tag** built by the cloud arm B builder (`ravi.captions.make_arms.build_caption('B')`); 8 junk-caption tracks use the cloud's ID3-tag fallback | complete: `.local-studio/v5-medium-human-20261105/`; same 100 recordings as R2 (matched by SHA-256), all 100 captions differ; trainer log confirms crop 506, mask zeros; training 10 690 s, MLX peak 9.6 GB; listening page has 5 conditions (original, 2000, 4000, 6000, R2 at 6000), awaiting composer |

### R2 numeric checks (not quality claims)

Loss by 1000-update block: 0.555, 0.547, 0.538, 0.531, 0.525, 0.516. Median gradient norm
0.08–0.11, maximum 1.56, with no clipping. Steady, no instability.

Endings (`.local-studio/v5-medium-20261105/ending-metrics.json`; dB relative to the clip body;
the final 0.25 s range across both seeds):

| Prompt | Original | 2000 | 4000 | 6000 |
|---|---|---|---|---|
| Acoustic guitar | −49 / −75 | −59 / −86 | −66 / −32 | −36 / −52 |
| Piano and strings | −50 / −50 | −67 / −81 | −51 / −52 | −46 / −53 |
| Electronic | −41 / −28 | −37 / −71 | −14 / −14 | −8 / −10 |

No render peaks in its final instant. Acoustic and piano renders fade at every checkpoint. At 4000
and 6000 updates the electronic renders hold full level through the last second (−0.6 to +0.5 dB)
and stop within the final quarter second. Whether that is a learned abrupt ending or a fault is a
listening question.

### R3 numeric checks (not quality claims)

Loss by 1000-update block: 0.555, 0.547, 0.538, 0.531, 0.525, 0.515. This is the same as R2 to
three decimals. Maximum gradient norm 3.15.

Endings on the three generic prompts (`.local-studio/v5-medium-human-20261105/ending-metrics.json`).
Each cell gives the final 0.25 s relative to the body, for seed 42 / seed 173.

| Prompt | R3 2000 | R3 4000 | R3 6000 | R2 6000 |
|---|---|---|---|---|
| Acoustic guitar | −34 / −36 | −22 / −6 | −13 / −45 | −36 / −52 |
| Piano and strings | −40 / −51 | −36 / −33 | −16 / −23 | −46 / −53 |
| Electronic | −45 / −54 | −13 / −9 | −15 / −21 | −8 / −10 |

From 4000 updates on, R3's final second sits within about 3 dB of the body in most renders, even
for acoustic and piano. R2 fades those. A first explanation was that R3 copies the corpus. The
corpus excerpts (measured on the prepared training audio) rule that out. Their median final
second is −44 dB, and only 3 of 100 end within 12 dB of the body. R3 learned louder endings than
its training data has.

Next hypothesis: a prompt-style mismatch. The generic prompts read like machine captions, and R3
was trained on human-style captions. Check: `.local-studio/caption-style-check-20261105/` renders
3 held-out recordings (cello, guitar, electronic) × 2 seeds, with each adapter prompted in its own
caption style. Original-model renders use both styles.

### Caption-style check (held-out recordings)

`.local-studio/caption-style-check-20261105/` (`renders.json`, `ending-metrics.json`) tested 3
held-out recordings (cello, guitar, electronic) × 2 seeds at 30 s. Each adapter at 6000 updates
was prompted in its own training caption style, with `rvkr`. The original model was prompted in
both styles. Median final second relative to the body:

| Original, machine wording | Original, human wording | R2, machine captions | R3, human captions |
|---|---|---|---|
| −19.1 dB | −22.4 dB | −3.0 dB | −11.9 dB |

No render peaks in its final 0.1 s. Which adapter ends louder varies by recording: R2 on cello and
electronic seed 42, R3 on guitar and electronic seed 173. The prompt-style hypothesis is
therefore not supported. Both 6000-update adapters end louder than the original model and than
the corpus, so this is a tendency R2 and R3 share.

Candidate cause, shared by both runs and untested: 19 of the 100 examples are longer than the 47 s
window (90th percentile 61.5 s, maximum 95.2 s). Random crops of those usually end mid-music, so
about 18% of updates show a window ending at full level. A second candidate is repetition: each
piece is seen about 60 times by 6000 updates, and the 2000-update checkpoints fade more cleanly on
the generic prompts. Possible fixes are deferred until the composer has listened. They are to
split examples above 47 s into whole-window parts, or to choose an earlier checkpoint.

### Metadata comparison on the Mac

The cloud research compared caption sources on the same audio (`eval/decisions.md`): A trigger
only, B human caption + genre, C ID3 tags + BPM, D machine captions, E human + sections. All Mac
runs before R3 used machine captions only, the Mac equivalent of arm D. R2 versus R3 repeats the
D-versus-B comparison on the Mac with everything else held fixed. The composer authorized
training on the manifest human captions (5 Nov), labelled not listener-verified.

Differences from the cloud B run that remain in R3: 100 recordings rather than 580 clips, so each
piece is seen about 60 times in 6000 updates against about 10 in the cloud; fp16; full-generation
mask only; no caption augmentation. Earlier checkpoints (2000, 4000) are rendered because of the
repetition.

## Disk

Free space was 1.6 GB, which blocked the first R1 attempt at the job's disk check. With the
composer's approval, these were deleted:

- the uv, npm and Trash caches
- `.local-runtime/models/{stable-audio-open,ace-step}` (earlier engineering tests)
- `.local-studio/multimodel-test/sao-transformer`

Free space afterwards: about 18 GB. The failed attempt's folder `.local-studio/v5-small-20261105`
holds imported audio only and was kept.
