"""Run SongFormer (Hao et al. 2026, arXiv:2510.02797) over the corpus.

Usage (inside the ``docker/structure`` image; see its README)::

    python -m ravi.structure.run_songformer \
        --manifest /data/manifests/tracks.parquet --audio-root /data/mp3 \
        --out-root /out/structure [--split test] [--limit 5]

    python -m ravi.structure.run_songformer --prefetch   # download all weights into HF_HOME

SongFormer has no pip package. The image clones github.com/ASLP-lab/SongFormer
at a pinned commit (``SONGFORMER_HOME``, default ``/opt/SongFormer``) with its
two submodules (``src/third_party/MuQ``, ``src/third_party/musicfm``). The
official inference entry is ``src/SongFormer/infer/infer.py`` (driven by
``src/SongFormer/infer.sh``): a multi-process queue worker whose per-file body
is inlined in ``inference()``, so it cannot be called per file. This module

* imports that upstream module and reuses its definitions verbatim
  (``rule_post_processing``, ``load_checkpoint``, ``INPUT_SAMPLING_RATE``,
  ``TIME_DUR``, ``AFTER_DOWNSAMPLING_FRAME_RATES``, ``DATASET_LABEL``,
  ``DATASET_IDS``, the label-mask tables and ``postprocess_functional_structure``),
* loads the models once exactly as ``inference()`` does (infer.py:116-157) with
  the ``main()`` defaults ``win_size=hop_size=420, num_classes=128``
  (infer.py:362-371) and rule post-processing on (infer.sh),
* and runs a line-for-line port of the per-file body (infer.py:166-321) that
  returns the segment list instead of writing ``{stem}.json``.

The deliberate changes:

* upstream skips a window shorter than 1025 samples with ``continue`` without
  advancing ``i`` (infer.py:194), which loops forever when a track's length is
  within 1024 samples past a multiple of 420 s. Such a window can only be the
  last one, so we ``break`` instead; audio shorter than 1025 samples (no window
  at all) raises ``ValueError`` instead of dividing 0/0.
* the result is ``{"segments": [...], "segments_before_rule_post_processing":
  [...], ...}``: ``segments`` is exactly what upstream writes to ``{stem}.json``
  (and what goes into the common schema); the other list is the same
  ``postprocess_functional_structure`` output before ``rule_post_processing``,
  kept in ``_raw/`` so the rules' effect can be measured without a rerun.

The HF model card's ``AutoModel.from_pretrained(..., trust_remote_code=True)``
path is the same algorithm (modeling_songformer.py, rev a75880e) but bundles
MuQ+MusicFM in a 2.7 GB ``model.safetensors`` and depends on transformers'
remote-code loading internals; we use the GitHub entry instead.

Input and sample rate: SongFormer works on 24 kHz mono. ``librosa.load(path,
sr=24000)`` (infer.py:168) downmixes stereo to mono (librosa's default
``mono=True`` averages channels) and resamples (soxr_hq), so any rate and
channel count is accepted. The primary run feeds the original MP3 masters
(``--source original``, default), the loudness the model was trained on; the
prepared 44.1 kHz WAV (``--source prepared``, ~5 dB quieter) is the ablation,
run on ``--split val`` for both tools. librosa decodes MP3 through soundfile
(libsndfile >= 1.1, mpg123) or, failing that, audioread/ffmpeg.

Weights (all via the HF cache, revisions pinned below; md5s checked against
``src/SongFormer/ckpts/md5sum.txt`` from the repo):

* ``ASLP-lab/SongFormer``: ``SongFormer.safetensors`` (EMA weights; the .pt is
  the same content).
* ``minzwon/MusicFM``: ``msd_stats.json``, ``pretrained_msd.pt``
  (``utils/fetch_pretrained.py`` downloads these into ``ckpts/MusicFM``).
* ``OpenMuQ/MuQ-large-msd-iter`` via ``MuQ.from_pretrained`` (infer.py:121);
  upstream has no md5 for it, so ``model.safetensors`` is checked against the
  Hub's LFS sha256 (:data:`MUQ_SHA256`).
* ``facebook/wav2vec2-conformer-rope-large-960h-ft`` ``config.json``, which
  ``MusicFM25Hz.__init__`` reads with ``Wav2Vec2ConformerConfig.from_pretrained``
  and no revision (musicfm_25hz.py, ``is_flash=False``); we pin it to
  :data:`W2V2_CONFIG_REV` for the duration of that constructor.

``MusicFM25Hz`` loads ``pretrained_msd.pt`` with a bare ``torch.load``; the
upstream README's patch (``weights_only=False``) is only needed for torch >= 2.6.
The image uses torch 2.4.0, SongFormer's own pin.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ravi.structure import batch, schema

TOOL = "songformer"

SONGFORMER_REPO = "ASLP-lab/SongFormer"
SONGFORMER_REV = "a75880ed1b7375ac71860ec6c4fc9c899cf99515"  # HF model repo, 2026-05-14
SONGFORMER_CKPT = "SongFormer.safetensors"
MUSICFM_REPO = "minzwon/MusicFM"
MUSICFM_REV = "4513b38bc25ad1d227b1980819b9691ba97f4d87"
MUQ_REPO = "OpenMuQ/MuQ-large-msd-iter"  # infer.py:121
MUQ_REV = "0562a57814f6f8bbd9fdea0a25921a2fce1a841a"
#: sha256 of model.safetensors at MUQ_REV (HF LFS oid; upstream ships no md5 for MuQ)
MUQ_SHA256 = "273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6"
W2V2_CONFIG_REPO = "facebook/wav2vec2-conformer-rope-large-960h-ft"  # musicfm_25hz.py
W2V2_CONFIG_REV = "6b36ef01c6443c67ae7ed0822876d091ab50e4aa"  # 2023-03-21
#: shortest window upstream processes (infer.py:194: ``end_idx - start_idx <= 1024`` is skipped)
MIN_WINDOW_SAMPLES = 1025

# infer.py main() -> init_args (infer.py:362-371)
WIN_SIZE = 420
HOP_SIZE = 420
NUM_CLASSES = 128
MODEL_NAME = "SongFormer"  # --model in infer.sh
CONFIG_NAME = "SongFormer.yaml"  # --config_path in infer.sh

log = logging.getLogger("ravi.structure.run_songformer")


def songformer_home(home: str | Path | None = None) -> Path:
    return Path(home or os.environ.get("SONGFORMER_HOME", "/opt/SongFormer"))


def _setup_sys_path(home: Path) -> None:
    # infer.sh: cwd=src/SongFormer and PYTHONPATH=../third_party:$PYTHONPATH. With an
    # empty $PYTHONPATH the trailing ':' adds the cwd, which is how `dataset`, `models`
    # and `postprocessing` resolve upstream. We add both directories explicitly.
    for p in (home / "src" / "SongFormer", home / "src" / "third_party"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def load_upstream(home: Path):
    """Import ``src/SongFormer/infer/infer.py`` (module-level code only: imports, the
    ``scipy.inf`` monkey patch for msaf, constants, helper functions)."""
    if not (home / "src" / "SongFormer" / "infer" / "infer.py").is_file():
        raise FileNotFoundError(f"SongFormer checkout not found under {home} (set SONGFORMER_HOME)")
    _setup_sys_path(home)
    return importlib.import_module("infer.infer")


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Assets:
    ckpt: Path
    msd_stats: Path
    pretrained_msd: Path
    muq_weights: Path | None = None
    #: True iff every weight file was checked against a reference digest and matched
    md5_verified: bool = False


def _read_md5sums(home: Path) -> dict[str, str]:
    p = home / "src" / "SongFormer" / "ckpts" / "md5sum.txt"
    out = {}
    if p.is_file():
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                out[parts[1]] = parts[0]
    return out


def fetch_assets(home: Path, *, verify_md5: bool = True) -> Assets:
    from huggingface_hub import hf_hub_download

    ckpt = Path(hf_hub_download(SONGFORMER_REPO, SONGFORMER_CKPT, revision=SONGFORMER_REV))
    msd_stats = Path(hf_hub_download(MUSICFM_REPO, "msd_stats.json", revision=MUSICFM_REV))
    pretrained_msd = Path(hf_hub_download(MUSICFM_REPO, "pretrained_msd.pt", revision=MUSICFM_REV))
    # MuQ (fetched by MuQ.from_pretrained) and the conformer config MusicFM reads.
    hf_hub_download(MUQ_REPO, "config.json", revision=MUQ_REV)
    muq_weights = Path(hf_hub_download(MUQ_REPO, "model.safetensors", revision=MUQ_REV))
    hf_hub_download(W2V2_CONFIG_REPO, "config.json", revision=W2V2_CONFIG_REV)
    verified = False
    if verify_md5:
        sums = _read_md5sums(home)
        verified = True
        for rel, path in (
            (SONGFORMER_CKPT, ckpt),
            ("MusicFM/msd_stats.json", msd_stats),
            ("MusicFM/pretrained_msd.pt", pretrained_msd),
        ):
            want = sums.get(rel)
            if want is None:
                log.warning("no upstream md5 for %s", rel)
                verified = False
                continue
            got = batch.file_digest(path, "md5")
            if got != want:
                raise RuntimeError(f"md5 mismatch for {rel}: {got} != upstream {want} ({path})")
            log.info("md5 ok %s", rel)
        got = batch.file_digest(muq_weights, "sha256")
        if got != MUQ_SHA256:
            raise RuntimeError(f"sha256 mismatch for {MUQ_REPO}/model.safetensors: {got} != {MUQ_SHA256} "
                               f"({muq_weights})")
        log.info("sha256 ok %s/model.safetensors", MUQ_REPO)
    return Assets(ckpt=ckpt, msd_stats=msd_stats, pretrained_msd=pretrained_msd,
                  muq_weights=muq_weights, md5_verified=verified)


@contextlib.contextmanager
def pinned_from_pretrained(cls: Any, repo_id: str, revision: str):
    """Within the block, ``cls.from_pretrained(repo_id)`` without a revision gets ``revision``."""
    had_own = "from_pretrained" in vars(cls)
    own = vars(cls).get("from_pretrained")
    orig = cls.from_pretrained  # bound to cls

    def from_pretrained(name: Any, *args: Any, **kwargs: Any):
        if str(name) == repo_id and kwargs.get("revision") is None:
            kwargs["revision"] = revision
        return orig(name, *args, **kwargs)

    cls.from_pretrained = staticmethod(from_pretrained)
    try:
        yield
    finally:
        if had_own:
            cls.from_pretrained = own
        else:
            del cls.from_pretrained


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class SongFormerRunner:
    """Models loaded once; ``__call__(path)`` -> ``[{label, start, end}, ...]``."""

    def __init__(self, home: Path, device: str, assets: Assets, *, rule_post_processing: bool = True):
        up = load_upstream(home)
        import numpy as np
        import torch
        from ema_pytorch import EMA
        from omegaconf import OmegaConf

        self.up, self.np, self.torch = up, np, torch
        self.device = device
        self.rule_post_processing = rule_post_processing
        self.win_size, self.hop_size, self.num_classes = WIN_SIZE, HOP_SIZE, NUM_CLASSES

        # --- infer.py:120-150 -------------------------------------------------
        self.muq = up.MuQ.from_pretrained(MUQ_REPO, revision=MUQ_REV).to(device).eval()
        # MusicFM25Hz(is_flash=False) reads this config with no revision; pin it.
        from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
            Wav2Vec2ConformerConfig,
        )

        with pinned_from_pretrained(Wav2Vec2ConformerConfig, W2V2_CONFIG_REPO, W2V2_CONFIG_REV):
            musicfm = up.MusicFM25Hz(
                is_flash=False,
                stat_path=str(assets.msd_stats),
                model_path=str(assets.pretrained_msd),
            )
        self.musicfm = musicfm.to(device)
        self.musicfm.eval()

        module = importlib.import_module("models." + MODEL_NAME)
        Model = getattr(module, "Model")
        self.hp = OmegaConf.load(str(home / "src" / "SongFormer" / "configs" / CONFIG_NAME))
        model = Model(self.hp)
        ckpt = up.load_checkpoint(checkpoint_path=str(assets.ckpt))
        if ckpt.get("model_ema", None) is not None:
            log.info("Loading EMA model parameters")
            model_ema = EMA(model, include_online_model=False)
            model_ema.load_state_dict(ckpt["model_ema"])
            model.load_state_dict(model_ema.ema_model.state_dict())
        else:
            log.info("No EMA model parameters found, using original model")
            model.load_state_dict(ckpt["model"])
        model.to(device)
        model.eval()
        self.model = model

        # --- infer.py:152-157 -------------------------------------------------
        self.dataset_id2label_mask = {}
        for key, allowed_ids in up.DATASET_ID_ALLOWED_LABEL_IDS.items():
            self.dataset_id2label_mask[key] = np.ones(self.num_classes, dtype=bool)
            self.dataset_id2label_mask[key][allowed_ids] = False

    def __call__(self, item: str | Path) -> dict[str, Any]:
        """``{"segments", "segments_before_rule_post_processing", "rule_post_processing",
        "n_samples_24k"}``; ``segments`` is what upstream writes to ``{stem}.json``."""
        up, np, torch = self.up, self.np, self.torch
        import librosa

        device = self.device
        INPUT_SAMPLING_RATE = up.INPUT_SAMPLING_RATE
        TIME_DUR = up.TIME_DUR
        AFTER_DOWNSAMPLING_FRAME_RATES = up.AFTER_DOWNSAMPLING_FRAME_RATES
        muq, musicfm, model = self.muq, self.musicfm, self.model
        num_classes = self.num_classes

        # --- port of infer.py:166-321 (per-file body of inference()) ----------
        with torch.no_grad():
            wav, sr = librosa.load(str(item), sr=INPUT_SAMPLING_RATE)
            audio = torch.tensor(wav).to(device)

            win_size = self.win_size
            hop_size = self.hop_size
            total_len = ((audio.shape[0] // INPUT_SAMPLING_RATE) // TIME_DUR) * TIME_DUR + TIME_DUR
            total_frames = math.ceil(total_len * AFTER_DOWNSAMPLING_FRAME_RATES)

            logits = {
                "function_logits": np.zeros([total_frames, num_classes]),
                "boundary_logits": np.zeros([total_frames]),
            }
            logits_num = {
                "function_logits": np.zeros([total_frames, num_classes]),
                "boundary_logits": np.zeros([total_frames]),
            }

            lens = 0
            i = 0
            while True:
                start_idx = i * INPUT_SAMPLING_RATE
                end_idx = min((i + win_size) * INPUT_SAMPLING_RATE, audio.shape[-1])
                if start_idx >= audio.shape[-1]:
                    break
                if end_idx - start_idx <= 1024:
                    break  # upstream: `continue` (never advances i -> hangs); only the last window can be this short
                audio_seg = audio[start_idx:end_idx]

                # MuQ embedding
                muq_output = muq(audio_seg.unsqueeze(0), output_hidden_states=True)
                muq_embd_420s = muq_output["hidden_states"][10]
                del muq_output
                torch.cuda.empty_cache()

                # MusicFM embedding
                _, musicfm_hidden_states = musicfm.get_predictions(audio_seg.unsqueeze(0))
                musicfm_embd_420s = musicfm_hidden_states[10]
                del musicfm_hidden_states
                torch.cuda.empty_cache()

                wraped_muq_embd_30s = []
                wraped_musicfm_embd_30s = []

                for idx_30s in range(i, i + hop_size, 30):
                    start_idx_30s = idx_30s * INPUT_SAMPLING_RATE
                    end_idx_30s = min(
                        (idx_30s + 30) * INPUT_SAMPLING_RATE,
                        audio.shape[-1],
                        (i + hop_size) * INPUT_SAMPLING_RATE,
                    )
                    if start_idx_30s >= audio.shape[-1]:
                        break
                    if end_idx_30s - start_idx_30s <= 1024:
                        continue
                    wraped_muq_embd_30s.append(
                        muq(
                            audio[start_idx_30s:end_idx_30s].unsqueeze(0),
                            output_hidden_states=True,
                        )["hidden_states"][10]
                    )
                    torch.cuda.empty_cache()
                    wraped_musicfm_embd_30s.append(
                        musicfm.get_predictions(audio[start_idx_30s:end_idx_30s].unsqueeze(0))[1][10]
                    )
                    torch.cuda.empty_cache()

                wraped_muq_embd_30s = torch.concatenate(wraped_muq_embd_30s, dim=1)
                wraped_musicfm_embd_30s = torch.concatenate(wraped_musicfm_embd_30s, dim=1)
                all_embds = [
                    wraped_musicfm_embd_30s,
                    wraped_muq_embd_30s,
                    musicfm_embd_420s,
                    muq_embd_420s,
                ]

                if len(all_embds) > 1:
                    embd_lens = [x.shape[1] for x in all_embds]
                    max_embd_len = max(embd_lens)
                    min_embd_len = min(embd_lens)
                    if abs(max_embd_len - min_embd_len) > 4:
                        raise ValueError(f"Embedding shapes differ too much: {max_embd_len} vs {min_embd_len}")

                    for idx in range(len(all_embds)):
                        all_embds[idx] = all_embds[idx][:, :min_embd_len, :]

                embd = torch.concatenate(all_embds, axis=-1)

                dataset_label = up.DATASET_LABEL
                dataset_ids = torch.Tensor(up.DATASET_IDS).to(device, dtype=torch.long)
                msa_info, chunk_logits = model.infer(
                    input_embeddings=embd,
                    dataset_ids=dataset_ids,
                    label_id_masks=torch.Tensor(
                        self.dataset_id2label_mask[up.DATASET_LABEL_TO_DATASET_ID[dataset_label]]
                    )
                    .to(device, dtype=bool)
                    .unsqueeze(0)
                    .unsqueeze(0),
                    with_logits=True,
                )

                start_frame = int(i * AFTER_DOWNSAMPLING_FRAME_RATES)
                end_frame = start_frame + min(
                    math.ceil(hop_size * AFTER_DOWNSAMPLING_FRAME_RATES),
                    chunk_logits["boundary_logits"][0].shape[0],
                )

                logits["function_logits"][start_frame:end_frame, :] += (
                    chunk_logits["function_logits"][0].detach().cpu().numpy()
                )
                logits["boundary_logits"][start_frame:end_frame] = (
                    chunk_logits["boundary_logits"][0].detach().cpu().numpy()
                )
                logits_num["function_logits"][start_frame:end_frame, :] += 1
                logits_num["boundary_logits"][start_frame:end_frame] += 1
                lens += end_frame - start_frame

                i += hop_size
            if lens == 0:  # no window of >= 1025 samples: upstream would divide 0/0 below
                raise ValueError(f"audio shorter than {MIN_WINDOW_SAMPLES} samples "
                                 f"({audio.shape[-1]} samples at {INPUT_SAMPLING_RATE} Hz): {item}")
            logits["function_logits"] /= logits_num["function_logits"]
            logits["boundary_logits"] /= logits_num["boundary_logits"]

            logits["function_logits"] = torch.from_numpy(logits["function_logits"][:lens]).unsqueeze(0)
            logits["boundary_logits"] = torch.from_numpy(logits["boundary_logits"][:lens]).unsqueeze(0)

            msa_infer_output = up.postprocess_functional_structure(logits, self.hp)

            assert msa_infer_output[-1][-1] == "end"
            pre_rules = _to_segments(msa_infer_output)  # extra: kept in _raw only
            if self.rule_post_processing:
                msa_infer_output = up.rule_post_processing(msa_infer_output)
            msa_json = _to_segments(msa_infer_output)
        return {
            "segments": msa_json,
            "segments_before_rule_post_processing": pre_rules,
            "rule_post_processing": self.rule_post_processing,
            "n_samples_24k": int(audio.shape[-1]),
        }


def _to_segments(msa_infer_output: Sequence[Sequence[Any]]) -> list[dict[str, Any]]:
    # infer.py:304-321: [(time, label), ..., (t_end, "end")] -> [{label, start, end}, ...]
    msa_json = []
    for idx in range(len(msa_infer_output) - 1):
        msa_json.append(
            {
                "label": msa_infer_output[idx][1],
                "start": msa_infer_output[idx][0],
                "end": msa_infer_output[idx + 1][0],
            }
        )
    return msa_json


def make_analyzer(runner: SongFormerRunner):
    """Tracks run one at a time, so each result carries its own wall time
    (:class:`batch.Timed`); ``timing.batch_wall_s`` is the whole batch."""

    def analyze(tracks: Sequence[batch.Track]) -> list[Any]:
        out: list[Any] = []
        for t in tracks:
            t0 = time.perf_counter()
            try:
                r: Any = runner(t.audio_path)
            except Exception as e:  # noqa: BLE001 - logged per track by batch.run
                r = e
            out.append(batch.Timed(r, time.perf_counter() - t0))
        return out

    return analyze


def convert(raw: Any, track: batch.Track, duration: float | None) -> dict[str, Any]:
    # raw: the runner's dict (from_songformer reads its "segments"), or a bare segment list
    return schema.from_songformer(raw, track.track_id, duration=duration)


def build_meta(home: Path, device: str, assets: Assets, args: argparse.Namespace,
               tracks: Sequence[batch.Track] = ()) -> dict[str, Any]:
    meta = batch.runtime_meta(
        device, packages=["muq", "transformers", "x-transformers", "ema-pytorch", "msaf", "librosa", "numpy"]
    )
    sub = home / ".submodule_status"
    meta.update(
        {
            "tool": TOOL,
            "tool_version": os.environ.get("SONGFORMER_COMMIT"),  # no releases; the pinned git commit
            "songformer_submodules": sub.read_text().strip().splitlines() if sub.is_file() else None,
            "model": MODEL_NAME,
            "config": CONFIG_NAME,
            "checkpoint": batch.hf_cached_file_info(SONGFORMER_REPO, SONGFORMER_CKPT, SONGFORMER_REV),
            "musicfm": [batch.hf_cached_file_info(MUSICFM_REPO, f, MUSICFM_REV)
                        for f in ("msd_stats.json", "pretrained_msd.pt")],
            "muq": batch.hf_cached_file_info(MUQ_REPO, "model.safetensors", MUQ_REV),
            "w2v2_config": batch.hf_cached_file_info(W2V2_CONFIG_REPO, "config.json", W2V2_CONFIG_REV),
            "md5_verified": assets.md5_verified,
            "win_size": WIN_SIZE,
            "hop_size": HOP_SIZE,
            "rule_post_processing": not args.no_rule_post_processing,
            "model_input": "24 kHz mono (librosa.load(sr=24000), channel mean)",
            **batch.input_meta(tracks, source=args.source, sr=args.sr),
        }
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run SongFormer over the corpus.")
    batch.add_common_args(ap, default_sr=44100, default_batch_size=1)
    ap.add_argument("--songformer-home", type=Path, default=None,
                    help="SongFormer checkout (default $SONGFORMER_HOME or /opt/SongFormer)")
    ap.add_argument("--no-rule-post-processing", action="store_true",
                    help="disable upstream's rule post-processing (infer.py --no_rule_post_processing)")
    ap.add_argument("--skip-md5", action="store_true",
                    help="skip the md5/sha256 checks of the downloaded weights (meta.md5_verified=false)")
    ap.add_argument("--prefetch", action="store_true", help="download weights and exit")
    args = ap.parse_args(argv)
    batch.configure_logging(args.log_level)

    home = songformer_home(args.songformer_home)
    if args.prefetch:
        fetch_assets(home, verify_md5=not args.skip_md5)
        return 0

    device = batch.resolve_device(args.device, require_cuda=args.require_cuda)
    try:
        tracks = batch.tracks_from_args(args)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from e
    assets = fetch_assets(home, verify_md5=not args.skip_md5)
    out_dir = args.out_root / TOOL
    meta = build_meta(home, device, assets, args, tracks)
    try:  # before the early exit below, so a changed configuration is never "already done"
        batch.check_config(out_dir, meta, overwrite=args.overwrite)
    except batch.ConfigMismatch as e:
        raise SystemExit(f"error: {e}") from e
    todo, _ = batch.pending(tracks, out_dir, args.overwrite)
    if not todo:  # avoid loading ~3 GB of models for nothing
        print(f"{TOOL}: all {len(tracks)} selected tracks already done in {out_dir}")
        return 0
    runner = SongFormerRunner(home, device, assets, rule_post_processing=not args.no_rule_post_processing)
    summary = batch.run(
        tracks,
        tool=TOOL,
        out_dir=out_dir,
        analyze=make_analyzer(runner),
        convert=convert,
        meta=meta,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        max_consecutive_failures=args.max_consecutive_failures,
    )
    print(summary.line())
    return 1 if (summary.failed or summary.aborted) else 0


if __name__ == "__main__":
    raise SystemExit(main())
