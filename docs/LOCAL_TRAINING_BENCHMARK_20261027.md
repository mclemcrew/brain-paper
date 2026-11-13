# Local training timing — 2026-10-27

Completed on Apple M4 Pro, 48 GiB RAM, using the packaged native worker, offline. Stable Audio 3 Small, MLX, 8 GB workload profile, rank-8 DoRA, batch 1, 15-second crops, frozen duration conditioner, full-mask recipe, learning rate 1e-4. The workload profile does not establish compatibility with physical 8 GB hardware.

Separate native collection: **Training timing benchmark · 2026-10-27 15:34** (`daa39073e16449768d3e56f16ceb68b1`). Its four training pieces contain 137.04 seconds of source music, yielding 12 clips. Quiet Explosions (63.576 seconds) was held out. Existing whole-piece captions were used as benchmark fixtures; no new musical/metadata accuracy claim is made. The five-piece composer review collection was checked byte-for-byte unchanged after completion.

| Stage | Measured elapsed time |
|---|---:|
| Audio preparation, including packaged worker startup | 19.75 s |
| Audio encoding | 2.06 s |
| Initial training, steps 1–20 | 7.74 s |
| Continue step 20 → 100 | 23.82 s |
| Continue step 100 → 500 | 114.69 s |
| Base-model 15-second generation | 1.55 s |
| Step-100 adapter 15-second generation | 3.09 s |
| Step-500 adapter 15-second generation | 2.60 s |
| End-to-end script, including handoffs/checks/audition copies | **177.67 s** |

Total training-stage time: 146.25 seconds. Continuations restore weights and step counts, not optimizer state. Preparation/encoding were cached for both continuations. Later training ran at about 3.5 steps/s. Do not extrapolate preprocessing cost to larger corpora from this small fixture; training cost also depends on crop length, rank, device load, and model.

Training peak MLX allocation: 3.50 GiB. Sampled training-worker RSS peak: 1.972 GiB. Sampled RSS across all stages peaked at 3.763 GiB during adapter generation. RSS and MLX allocation are different overlapping measurements; do not add them. Observed system swap growth was zero, not a claim that the machine had zero pre-existing swap use.

Saved validated checkpoints at steps 20, 100, and 500. Three renders use the held-out piece's existing description, seed 42, 15 seconds, eight sampling steps, adapter strength 1. The generic job record's `steps` field is a training default and does not specify the generation sampler count.

All three outputs are finite, non-silent, stereo, 44.1 kHz, and 15 seconds long. Audition copies are matched to -18 LUFS; sample peaks are below .98. These checks do not measure musical quality or prove useful personalization. Labels are visible, so this is not a blind listening test. Five hundred steps revisit a very small corpus many times and may overfit.

Audition: `.local-studio/training-benchmark-20261027-153430/listen.html`.
Full report: `.local-studio/training-benchmark-20261027-153430/report.json`.
Reproduction script: `scripts/benchmark_composer_training.py` (creates a new separate benchmark collection on each run).
