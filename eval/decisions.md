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
