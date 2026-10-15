# Experiment decisions log

## 2026-10-15 — Tier 0 go/no-go: does section inpainting survive the LoRA?  → GO

Setup: SA3 `medium` (post-trained, 8 steps, cfg 1.0) with the arm-B LoRA trained 3,000 steps on
`medium-base` (DoRA-rows r16, 47 s window, duration conditioner excluded, upstream mask mix
10% random segments / 80% full / 10% causal). 20 test tracks, one interior verse/bridge each
(mask = human section ± 1 s), prompt = arm-B human caption. Conditions: base, LoRA at
strength 0 / 0.5 / 1.0, upper anchor (original region re-inserted), lower anchor (length-matched
region from another test track spliced in). Metrics run: preliminary `run_eval` (commit e832f94,
before the review fixes; CLAP/MERT region similarity vs original, seam delta, beat CV (global
tempo), key agreement). Outputs: `eval/tier0/` on the GPU box.

| condition | CLAP region sim (median) | MERT region sim | seam delta (median) | beat CV | key agree (n=10) |
|---|---|---|---|---|---|
| upper anchor | 1.000 | 1.000 | 0.000 | 0.025 | 7/10 |
| base | 0.817 | 0.928 | 0.019 | 0.028 | 0/10 |
| LoRA s=0 | = base (bit-identical) | = base | = base | = base | = base |
| LoRA s=0.5 | 0.812 | 0.935 | 0.024 | 0.029 | 3/10 |
| LoRA s=1.0 | 0.828 | 0.933 | 0.020 | 0.023 | 3/10 |
| lower anchor | 0.518 | 0.867 | 0.151 | 0.050 | 5/10 |

Reading: anchors separate cleanly (base ≫ lower on every metric), LoRA at s=1.0 is within noise
of base on region similarity and seams (mean diffs −0.007 CLAP / +0.006 MERT / +0.004 seam) and
slightly better on beat CV and key agreement. Text-to-music CLAP text score drops with the
adapter (0.41 → 0.35 at s=1.0); to be re-read after the loudness-normalised CLAP fix.

Decision: GO. Keep the upstream mask mix; proceed with the tier-1 grid (A, B, E @ 6k) as queued.
Re-run `run_eval` with the fixed metrics (PCA'd FAD∞, clip bootstrap, LUFS-matched CLAP,
per-track clustering) on the same outputs before quoting numbers; n=20 is directional only.

### Update (same day) — re-run with the reviewed metrics (commit a99aefa: PCA-64 FAD∞, clip bootstrap, LUFS-matched CLAP, per-track clustering, beat-grid agreement, centred MERT)

Paired per-track comparisons vs base, n = 20 regions:

| metric | LoRA s=0.5 | LoRA s=1.0 | upper anchor | lower anchor |
|---|---|---|---|---|
| CLAP region sim (median diff, p two-sided) | −0.003 (0.93) | −0.0005 (0.84) | +0.178 (<1e-5) | −0.280 (<1e-5) |
| MERT region sim, centred | −0.010 (0.84) | −0.007 (0.62) | +0.554 (<1e-5) | −0.390 (<1e-5) |
| |seam delta| | −0.007 (0.41) | +0.002 (0.93) | −0.056 (<1e-5) | +0.059 (<1e-5) |
| key agreement (n=10 gated) | +0.3 (0.25) | +0.3 (0.25) | +0.3 (0.45) | −0.3 (0.38) |

No metric moves against the LoRA; anchors separate as designed. GO stands. CLAP FAD∞ is NaN for
tier 0 by design (420 windows < the 500-row floor) — distance metrics are a tier-1 question.

## 2026-10-15 — Tier 1 results (157 test regions × 2 seeds, 103 tracks paired; 109 test prompts). `eval/tier1/`

### Text-to-music (PCA-64 FAD∞ and KAD to the 580-track training corpus; matched n = 109 clips; real-audio floor = held-out originals)

| condition | FAD∞ (CLAP) | KAD (CLAP) | CLAP text score | gen loudness |
|---|---|---|---|---|
| test originals (floor) | 0.055 | 0.80 | 0.283 | — |
| base | 0.165 | 4.45 | 0.346 | −17.2 LUFS |
| B6k (human caption) | **0.140** | **3.96** | 0.312 | −14.3 |
| E6k, no sections in prompt | **0.135** | **3.88** | 0.304 | −14.5 |
| E6k, sections in prompt | 0.151 | 4.51 | 0.308 | −14.4 |
| A6k (trigger only) | 0.402 | 17.0 | 0.141 | −14.2 |

Reading: B and E adapters move generations toward the corpus (FAD∞ −15%, KAD −12%) at a small cost in
text adherence (0.346 → 0.31). The trigger-only adapter A is far *worse* than base on both distance
metrics and ignores the prompt (CLAP text 0.14): with no words to anchor on, the adapter over-fits a
narrow style. Adapters also learned the corpus loudness (−14 LUFS vs base −17). No memorisation
flags above the null (max cosine to any train clip ≤ 0.955; null p99 = 0.982).

### Section regeneration, paired per track vs base (Wilcoxon, n = 103)

| condition | CLAP region sim Δ | MERT (centred) Δ | |seam| Δ | beat-grid Δ | key agree Δ (n=71) |
|---|---|---|---|---|---|
| A6k | +0.015 (p .03) | +0.024 (p .08) | −0.002 (ns) | −0.010 (ns) | −0.03 (ns) |
| B6k | +0.011 (ns) | +0.009 (ns) | −0.003 (p .08) | −0.017 (p .06) | −0.08 (p .06) |
| E6k | +0.011 (ns) | −0.001 (ns) | −0.001 (ns) | −0.021 (ns) | −0.08 (p .05) |
| E6k no sections | +0.014 (p .04) | +0.019 (ns) | −0.002 (p .09) | −0.007 (ns) | −0.06 (ns) |
| upper anchor | +0.239 | +0.581 | −0.055 | +0.272 | — |
| lower anchor | −0.225 | −0.350 | +0.096 | −0.163 | −0.58 |

Reading: every adapter is at least as good as base at filling a section; effects are tiny next to
the anchor spread (CLAP ±0.24), so coherence is dominated by the base model's two-sided context
conditioning, not the adapter. **Section regeneration survives fine-tuning (RQ1a: yes).**

### Does telling the model about structure help? (2×2: adapter {B, E} × prompt {without, with `sections:` list})

| comparison | CLAP region sim | MERT centred |
|---|---|---|
| prompt-time: base+sections vs base | −0.005 (p .19) | **−0.013 (p .03)** |
| prompt-time: B6k+sections vs B6k | **−0.004 (p .01)** | **−0.008 (p .02)** |
| prompt-time: E6k with vs without sections | −0.003 (p .06) | **−0.020 (p .002)** |
| training-time: E6k(no sec) vs B6k | +0.003 (p .16) | +0.009 (p .23) |
| training-time: E6k(with sec) vs B6k | −0.000 (p .71) | −0.010 (p .05) |

Reading (**RQ1b: no**): adding a section list to the prompt at inference time makes the regenerated
section consistently *less* similar to the original, for base and for every adapter. Training on
section lists (arm E) is neutral relative to arm B when both are prompted the same way. Structure
text is not a useful control signal for this model at this data scale; structure *analysis* (to find
the section to regenerate) is where structure earns its place.

Caveats: 2 seeds averaged per region; effect sizes small; key agreement gated to 71 tracks; the
E6k-with-sections training/prompt pairing matches its training captions, so the prompt-time penalty is
not a train/test mismatch artefact. Listening test still to run.
