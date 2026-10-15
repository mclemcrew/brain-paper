# Evaluation image (CLAP + MERT embeddings, FAD∞ / KAD, seam / beat / key metrics)

One image for plan Phase 4 (and the Phase 2.3 Tier-0 go/no-go): `python -m ravi.eval.run_eval`
reads the inference outputs of `ravi.eval.sa3_infer` (and ACE-Step outputs laid out the same
way), computes per-condition text-to-music and per-region inpainting metrics, and writes the
tables the paper reads.

| extractor | checkpoint | pinned revision | audio in | rows |
|---|---|---|---|---|
| `clap` | HF `lukewys/laion_clap` / `music_audioset_epoch_15_esc_90.14.pt` (LAION-CLAP music: music + AudioSet + LAION-Audio-630k; `amodel='HTSAT-base'`, non-fusion), sha256 `fae3e9c0…6dedd` | `b3708341862f` | 48 kHz mono, 10 s windows, 1 s hop | 512-d, unit norm; text tower too |
| `mert` | HF `m-a-p/MERT-v1-95M` (`trust_remote_code`) | `12af15fef9d0` | 24 kHz mono, 5 s windows, 1 s hop | 768-d, layer 12 mean over each window |

Stack: `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` (digest-pinned, the captioner's base;
Python 3.11, torch/torchaudio 2.6.0+cu124), torchvision 0.21.0+cu124, `laion-clap==1.1.7`,
`transformers==4.52.4`, `librosa==0.11.0`, `scipy==1.15.3`, `numpy==1.26.4` (laion-clap needs
numpy < 2), everything else pinned in `requirements.txt`. Every metric definition, with the
upstream calls it relies on, is in the module docstrings: `ravi/eval/embed.py`,
`ravi/eval/metrics.py`, `ravi/eval/seams.py`, `ravi/eval/stats.py`, `ravi/eval/run_eval.py`.

## Build (on the g6e box, from the repo root)

```bash
cd ~/brain-paper
DOCKER_BUILDKIT=1 docker build -f docker/eval/Dockerfile -t ravi-eval \
    --build-arg RAVI_GIT_SHA=$(git rev-parse HEAD) .
```

The build asserts the base's Python/torch/torchaudio/CUDA versions, checks that every installed
package's requirements are met, imports the laion_clap / transformers (MERT's HuBERT classes) /
librosa / scipy symbols ravi.eval uses and runs both `--help`s. It needs no GPU and downloads no
weights.

## Weights (once, into the HF cache volume)

laion_clap fetches `roberta-base` (tokenizer + text encoder) from the hub by that name at load
time, so it goes into the cache too. ~2.4 GB (CLAP) + 0.4 GB (MERT) + 0.5 GB (RoBERTa).

```bash
mkdir -p /data/hf
docker run --rm -v /data/hf:/hf --entrypoint huggingface-cli ravi-eval \
    download lukewys/laion_clap music_audioset_epoch_15_esc_90.14.pt \
    --revision b3708341862f581175dba5c356a4ebf74a9b6651
docker run --rm -v /data/hf:/hf --entrypoint huggingface-cli ravi-eval \
    download m-a-p/MERT-v1-95M --revision 12af15fef9d0ac838c3f475bfbbf26d2060dd4f5
docker run --rm -v /data/hf:/hf --entrypoint huggingface-cli ravi-eval download roberta-base

# verify the CLAP checkpoint (the extractor also checks this sha256 on every load)
sha256sum /data/hf/hub/models--lukewys--laion_clap/snapshots/b3708341862f581175dba5c356a4ebf74a9b6651/music_audioset_epoch_15_esc_90.14.pt
# fae3e9c087f2909c28a09dc31c8dfcdacbc42ba44c70e972b58c1bd1caf6dedd
```

Without the cache the first run downloads the same files itself. A local copy of the CLAP
checkpoint can be passed instead with `--clap-ckpt /path/music_audioset_epoch_15_esc_90.14.pt`.
After the downloads, `-e HF_HUB_OFFLINE=1` keeps runs off the network.

Self-test (loads both models, embeds a tone and noise, embeds two prompts, checks the cache
round trip; GPU optional):

```bash
docker run --rm --gpus all -v /data/hf:/hf -v ~/brain-paper/eval:/app/eval ravi-eval \
    ravi.eval.embed --self-test --cache-dir /app/eval/.emb_cache
```

## Eval layout

`run_eval` reads one directory per condition; `sa3_infer` writes exactly this when `--out` points
at `eval/{condition}/inpaint` or `eval/{condition}/gen`:

```
eval/base/inpaint/{track}_sec{i}_{label}_{start}-{end}_{raw,spliced,orig}.wav + .json
eval/base/gen/{seed}_{slug}.wav + .json
eval/B/inpaint/strength0/…  strength0.5/…  strength1/…   # --lora-strength 0 0.5 1 sweep
eval/B/gen/…
```

A `strength{v}/` sweep becomes the conditions `B@strength0`, `B@strength0.5`, `B@strength1`.
`upper`, `lower` and `test_orig` are reserved names (anchors and the real-audio reference).
For example (in the `ravi-sa3-train` image, see `docker/sa3-train/SMOKE.md` §6):

```bash
python -m ravi.eval.sa3_infer inpaint --audio prepared/44100/TRACK.wav \
    --segments labels_json/TRACK.json --all-interior --prompt "$(cat data/arms/B/test/TRACK.txt)" \
    --out eval/base/inpaint
python -m ravi.eval.sa3_infer generate --prompt-file test_prompts.txt --seed 0 --duration 47 \
    --out eval/base/gen
```

Inputs besides the layout:

* `--test-audio prepared/44100`: the test originals `{track_id}.wav` (lower-anchor donors and
  the `test_orig` text-to-music reference row);
* `--train-dir prepared/44100 --splits manifests/splits.json`: the training corpus, the FAD /
  KAD reference set and the memorisation set (only `splits["train"]` ids are read; a train id
  that is also in val/test, or a test caption track inside the reference set, stops the run);
* `--test-captions data/arms/B/test`: `{track_id}.txt` captions (make_arms format) for
  `test_orig`, and a fallback prompt for a generated clip without a sidecar (by stem).

## Run

```bash
docker run --rm --gpus all -v /data/hf:/hf \
    -v ~/brain-paper/eval:/app/eval \
    -v /data/ravi-corpus/prepared:/app/prepared:ro \
    -v ~/brain-paper/manifests:/app/manifests:ro \
    -v ~/brain-paper/data/arms:/app/data/arms:ro \
    ravi-eval ravi.eval.run_eval \
        --eval-root eval --base base \
        --test-audio prepared/44100 \
        --train-dir prepared/44100 --splits manifests/splits.json \
        --test-captions data/arms/B/test \
        --cache-dir eval/.emb_cache
```

Smoke (first 2 regions / clips / train files per condition, CLAP only):

```bash
docker run --rm --gpus all -v /data/hf:/hf -v ~/brain-paper/eval:/app/eval \
    -v /data/ravi-corpus/prepared:/app/prepared:ro -v ~/brain-paper/manifests:/app/manifests:ro \
    ravi-eval ravi.eval.run_eval --eval-root eval --test-audio prepared/44100 \
        --train-dir prepared/44100 --splits manifests/splits.json \
        --extractors clap --limit 2 --n-boot 1000 --out-dir eval/_smoke
```

Useful options: `--variant raw` (score the unspliced model output instead of `_spliced`),
`--conditions base,B@strength1`, `--no-anchors`, `--mert-layer 4`, `--tempo global`,
`--key-gate 1.1`, `--memo-thresh 0.95`, `--device cpu`. Without `--gpus` both extractors run
on CPU (slow for the training corpus: ~19,500 s of audio → ~19k CLAP and ~19k MERT windows; the
embeddings are cached by file sha256, so this is paid once).

## Outputs (in `--out-dir`, default `--eval-root`)

| file | rows | contents |
|---|---|---|
| `metrics_regions.parquet` | condition × region | `region_sim_{clap,mert}`, `seam_score_{start,end}` (+ `_orig_`), `seam_delta_{start,end}`, `seam_delta`, `beat_cv_{start,end}`, `beat_cv`, `beat_cv_orig`, `beat_cv_delta`, `key_agree` (1/0/NaN = gated), `key_conf_orig`, `key_orig`, `key_gen`, region geometry; `lower_donor` for the lower anchor |
| `metrics_gen.parquet` | condition × generated clip | `prompt`, `clap_text`, `memo_max_{clap,mert}`, `memo_track_*`, `memo_flag_*` |
| `metrics_summary.csv` | condition | `n_regions`, `{metric}_{n,mean,median}`, `n_gen`, `fad_*`, `fad_inf_*` (+ slope, R²), `kad_*`, `clap_text_{mean,median}`, `memo_max_*`, `memo_flagged_*` |
| `comparisons.csv` | metric × condition pair | Wilcoxon signed-rank on paired regions (or clips, by stem): `n`, `median_diff` (a − b) with bootstrap 95% CI, `p_two_sided`, `p_greater`, `p_less`, `p_a_better`, `p_a_worse`, `p_holm` (Holm over all pairs of that metric); `a` is the non-base condition when `base` is involved |
| `metrics_meta.json` | — | inputs, extractor configurations, reference sizes, KAD bandwidth, lower-anchor donors, settings, package versions |

Go/no-go (plan Phase 2.3): read the `B@strength1` vs `base` rows of `comparisons.csv` for
`region_sim_clap`, `region_sim_mert` and `seam_delta` (`p_a_worse`: one-sided "worse than base")
and `fad_inf_*` / `kad_*` in `metrics_summary.csv`.

## Choices to report in the paper

* **FAD∞ draws without replacement** (default). Gui et al. 2024 / fadtk draw with replacement,
  which extrapolates to the full-sample FAD and keeps its O(1/N) bias; without replacement the
  intercept estimates the population FAD (both are unit-tested on Gaussians with a known answer).
* **KAD bandwidth from the reference set** (as the KAD paper states; kadtk 1.1.0's code takes the
  median of the eval set) so the kernel is the same for every condition; unbiased estimator,
  α = 100.
* **Beat tracking with a time-varying tempo** (`--tempo local`): librosa's default single-tempo
  tracker keeps a constant period across a tempo jump, so its IBI CV cannot see one.
* **Key gate**: confidence ratio ≥ 1.1 *and* best correlation ≥ 0.6 (the ratio alone passes
  white noise).
* Memorisation uses window embeddings (any generated window vs any training window).
