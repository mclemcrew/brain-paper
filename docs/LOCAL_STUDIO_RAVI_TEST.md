# Local Ravi corpus acceptance test

On 2026-10-23 the packaged Stable Audio 3 Small worker completed a real-music acceptance test on this 48 GB Apple Silicon Mac, using the lighter workload profile. All processing workers had macOS network access denied. The dataset was read from `/Users/mclemens/Downloads/ravi_dataset`; source files were not modified.

All 725 MP3s decoded to finite samples without errors. Training used 12 distinct piece families (6.82 minutes), producing 36 clips capped at 15 seconds. Four separate families (3.38 minutes) were held out. Selection used the existing manifest and train/validation splits, spread across genre buckets. Existing captions were reused, not newly verified by a composer. This heterogeneous subset tests functionality; it is not a controlled style-learning study.

| Check | Result |
|---|---|
| 20-step calibration, including preparation and encoding | 29.88 seconds |
| Continue from step 20 to step 100 | 24.66 seconds |
| Peak MLX allocation across jobs | 3.4 GiB |
| Peak sampled worker RSS across jobs | 4.018 GiB |
| Observed system swap growth | 0 GiB |
| Matched generations | Three prompts, each rendered with base, step-20, and step-100 models |
| Passage edit | Seconds 8–16 replaced; length and every outside sample preserved against the decoded working WAV |
| Training separation | Prepared audio contains only the 12 training pieces |
| Source integrity | Original hashes unchanged for all 16 imported files |
| MIDI | Export completed, 500 detected notes; accuracy not evaluated |
| Regression suite | 825 passed, five skipped |

RSS and MLX allocations can overlap. These numbers must not be added as if disjoint, and the workload setting does not simulate a physical 8 GB computer.

## Failures exposed and corrected

The initial run failed the exact edit-preservation check. In this environment libsndfile reported roughly 4.98 seconds more than the actual decoded sample length for every corpus MP3. Its block iterator trusted that estimate and could emit extra frames. Three ffprobe spot checks agreed with the shorter decoded duration to within MP3 framing differences. Imports now retain the original compressed file and create a canonical floating-point working WAV using reads until actual EOF. Preparation and editing also stop at decoded EOF. Existing compressed imports are upgraded before jobs start; the v2 cache recipe prevents reuse of earlier prepared data. A VBR MP3 regression fixture covers import and frame counts.

The first listening renders also exposed hard clipping in the upstream PCM16 WAV writer. Some personalized outputs had substantial full-scale saturation. The app now applies gain reduction before writing a floating-point WAV, recording the raw peak and applied gain. Re-rendering the same checkpoints verified the fix without additional training. Raw model peaks reached approximately 3.28, so the gain correction is material. This correction removes export-induced hard clipping; it does not establish that the learned musical content is good or that the training recipe is optimal. Edited source regions outside the selection retain their original levels, even when the original already exceeds full scale.

## Listen and inspect

Open `../.local-studio/ravi-real-20261023/listen.html` from this directory. It contains nine audition clips with A/B/C labels shuffled separately for each prompt, plus the original/edit pair and a downloadable MIDI draft. Audition copies are loudness matched within each prompt with sufficient sample-peak headroom; matching was checked to within 0.05 LU. The app's original render files are preserved separately. Judge prompt fit, musical continuity, audible artifacts, and preference before opening `listening-answer-key.json`.

Detailed evidence is in `.local-studio/ravi-real-20261023/`: `report.json`, `decode-audit.json`, `run.log`, `rerender.log`, and `tests.log`. Initial failed results are retained as `failed-before-fix.json` and `before-export-fix.json`. The compact tracked summary is `local-studio-ravi-validation.json`. The native app was rebuilt with both fixes.

To reproduce on this machine with the Small weights installed:

```sh
.venv/bin/python scripts/test_studio_ravi.py
.venv/bin/python scripts/rerender_studio_ravi.py
```

The first command limits its acceptance test to 30 minutes and creates a new project; the second re-renders its existing checkpoints and makes level-matched audition files. Neither downloads models or uploads audio. Outcomes still requiring evidence are musical usefulness, MIDI transcription accuracy, DAW workflow usability, and physical 8 GB compatibility. The next useful step is to listen to the blinded comparisons before choosing a longer run or a different learning rate.
