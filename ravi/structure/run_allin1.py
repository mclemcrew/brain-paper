"""Run All-In-One (``allin1``, Kim & Nam 2023) over the corpus.

Usage (inside the ``docker/structure`` image; see its README)::

    python -m ravi.structure.run_allin1 \
        --manifest /data/manifests/tracks.parquet --audio-root /data/mp3 \
        --out-root /out/structure [--split test] [--limit 5] [--batch-size 16]

    python -m ravi.structure.run_allin1 --prefetch   # download weights into HF_HOME / TORCH_HOME

Upstream API used (allin1 1.1.0, github.com/mir-aidj/all-in-one @ 18e7890)::

    allin1.analyze(paths, out_dir=None, visualize=False, sonify=False,
                   model='harmonix-all', device='cuda' if available else 'cpu',
                   include_activations=False, include_embeddings=False,
                   demix_dir='./demix', spec_dir='./spec', keep_byproducts=False,
                   overwrite=False, multiprocess=True)
        -> AnalysisResult | list[AnalysisResult]           # src/allin1/analyze.py:21-35

    AnalysisResult(path: Path, bpm: int, beats: list[float], downbeats: list[float],
                   beat_positions: list[int], segments: list[Segment(start, end, label)],
                   activations=None, embeddings=None)       # src/allin1/typings.py:23-39

One ``analyze`` call per batch: it runs HTDemucs once for the batch (a
``python -m demucs.separate`` subprocess), extracts madmom spectrograms, loads
the 8-fold ``harmonix-all`` ensemble and runs inference per file
(analyze.py:116-149). Batching amortises the demucs start-up and the ensemble
load. Results come back sorted by path (helpers.py:65-76, analyze.py:152), so
they are matched to tracks by resolved path, not by position.

Input: the original MP3 master (``--source original``, default; with
``--audio-root`` when the MP3s are mounted somewhere other than the manifest's
``audio_path``). The model was trained on Harmonix, i.e. normal-loudness
commercial masters, and our prepared WAVs are ~5 dB quieter (-16 LUFS vs
~-11 LUFS). allin1's log spectrogram (``LogarithmicSpectrogramProcessor(mul=1,
add=1)`` on int16-scaled stems) is not gain invariant, so the primary run feeds
the masters on all splits; ``--source prepared --sr 44100 --split val`` (same
for SongFormer) is the loudness ablation. ``meta.source`` records which.

* allin1 is 44.1 kHz end to end: demucs resamples every input to
  ``model.samplerate`` = 44100, and the spectrogram front end is hard-wired to
  44.1 kHz stems (``FramedSignalProcessor(frame_size=2048, fps=int(44100/441))``,
  spectrogram.py:27-30). Our MP3s are 48 kHz (manifest ``sample_rate``), so
  demucs resamples them internally (ffmpeg ``-ar``); the prepared WAV was
  resampled once, with a long swr filter.
* Timeline: demucs decodes the MP3 with ffmpeg, as the human labels'
  evaluation and every other pipeline stage do (``-map 0:a:0``). The allin1
  README recommends converting MP3 to WAV first because decoder offsets of
  20-40 ms vary between decoders; with one decoder (ffmpeg) throughout, that
  does not apply here.
* Caveat for MP3 input (clip mode): the masters peak above 0 dBTP. demucs
  saves stems with ``--clip-mode rescale`` (default, demucs/separate.py:104,
  audio.py:218), which scales a stem down *per stem* when it exceeds full
  scale, changing the relative stem levels the model sees on loud tracks. The
  prepared WAV (<= -1 dBTP) avoids that; the val ablation measures the net
  effect of both differences (loudness and clipping).

Install constraints (pinned in docker/structure/):

* NATTEN: allin1 imports the legacy ops ``natten.functional.natten1dqkrpb /
  natten1dav / natten2dqkrpb / natten2dav`` (models/dinat.py:10). They exist up
  to NATTEN 0.17.4 (deprecated, with a warning) and were removed in 0.17.5, so
  NATTEN must be <= 0.17.4. Linux wheels are CUDA- and torch-specific
  (``natten-0.17.4+torch240cu124``) and come from the NATTEN GitHub release, not
  PyPI (PyPI has only the source tarball, which needs nvcc).
* madmom: PyPI's 0.16.1 (2018) is broken on Python >= 3.10 / NumPy >= 1.20, and
  allin1's README says to install madmom from GitHub. We pin CPJKU/madmom
  @ 27f032e (2024-08-25) and build its Cython extensions with
  ``--no-build-isolation`` against the image's NumPy (its pyproject asks for
  numpy>2 at build time, which would not match our numpy 1.25 runtime).
* torch.load: the checkpoints are loaded with plain ``torch.load(path,
  map_location=device)`` (models/loaders.py:55); torch >= 2.6 defaults to
  ``weights_only=True``, which may reject the pickled config. We use torch
  2.4.0, where the default is still ``False``.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Sequence

from ravi.structure import batch, schema

TOOL = "allin1"
HF_REPO = "taejunkim/allinone"
#: HF commit of taejunkim/allinone (2023-10-30); allin1's loader asks for `main`
#: (models/loaders.py:53), :func:`pin_checkpoint_revision` makes it ask for this.
HF_REV = "379e5fd010b3fdd0ee8381ff8cbcfa51d70b5c19"
DEMUCS_MODEL = "htdemucs"
DEMUCS_WEIGHTS = "955717e8-8726e21a.th"  # demucs 4.0.1 remote/htdemucs.yaml + files.txt
GLOB_CHARS = frozenset("*?")  # allin1.helpers.expand_paths treats these as glob patterns

log = logging.getLogger("ravi.structure.run_allin1")


def result_to_json(r: Any) -> dict[str, Any]:
    """``allin1.AnalysisResult`` -> the dict allin1 itself would save (helpers.py:95-119)."""
    return {
        "path": str(r.path),
        "bpm": None if r.bpm is None else float(r.bpm),
        "beats": [float(x) for x in r.beats],
        "downbeats": [float(x) for x in r.downbeats],
        "beat_positions": [int(x) for x in r.beat_positions],
        "segments": [{"start": float(s.start), "end": float(s.end), "label": str(s.label)} for s in r.segments],
    }


def _resolved(p: Any) -> Path:
    # allin1.utils.mkpath: Path(path).expanduser().resolve()
    return Path(p).expanduser().resolve()


def pin_checkpoint_revision(revision: str = HF_REV) -> None:
    """Make allin1's ``hf_hub_download(repo_id=HF_REPO, filename=...)`` (no
    revision, models/loaders.py:53) resolve the pinned commit instead of ``main``.
    Idempotent; other repos pass through unchanged."""
    from allin1.models import loaders

    orig = loaders.hf_hub_download
    if getattr(orig, "_ravi_pinned_revision", None) == revision:
        return
    orig = getattr(orig, "_ravi_orig", orig)

    def pinned(*args: Any, **kwargs: Any):
        repo = kwargs.get("repo_id", args[0] if args else None)
        if repo == HF_REPO and kwargs.get("revision") is None:
            kwargs["revision"] = revision
        return orig(*args, **kwargs)

    pinned._ravi_pinned_revision = revision  # type: ignore[attr-defined]
    pinned._ravi_orig = orig  # type: ignore[attr-defined]
    loaders.hf_hub_download = pinned


def prepare_work_dir(base: Path, fingerprint: str, *, keep_byproducts: bool, overwrite: bool) -> Path:
    """Scratch for demix/spec. allin1 reuses any stems/spectrogram it finds there
    by file stem (demix.py:13-24, spectrogram.py:15-20), whatever produced them.

    Without ``keep_byproducts`` each call gets a fresh temp dir under ``base``
    (see :func:`make_analyzer`), so ``base`` is returned as is. With it, the
    byproducts live in ``base/{fingerprint}`` (fingerprint of source, sample
    rate, input directories and sidecar params), and a non-empty one is refused
    unless ``overwrite``, which empties it: stale stems would be reused silently.
    """
    base = Path(base)
    if not keep_byproducts:
        return base
    scoped = base / fingerprint
    if scoped.is_dir() and any(scoped.iterdir()):
        if not overwrite:
            raise SystemExit(f"error: --keep-byproducts work dir {scoped} is not empty; allin1 would reuse "
                             f"the stems/spectrograms in it. Pass --overwrite to empty it, or another --work-dir")
        log.warning("--overwrite: emptying %s", scoped)
        shutil.rmtree(scoped)
    scoped.mkdir(parents=True, exist_ok=True)
    return scoped


def make_analyzer(
    *,
    model: str,
    device: str,
    work_dir: Path,
    keep_byproducts: bool = False,
    multiprocess: bool = False,
):
    import allin1

    work_dir = Path(work_dir)

    def analyze(tracks: Sequence[batch.Track]) -> list[Any]:
        out: list[Any] = [None] * len(tracks)
        call: list[tuple[int, batch.Track]] = []
        for i, t in enumerate(tracks):
            # allin1 checks the *resolved* path (mkpath, then expand_paths), so check that.
            if GLOB_CHARS & set(str(_resolved(t.audio_path))):
                out[i] = ValueError(f"path contains a glob character allin1 would expand: "
                                    f"{_resolved(t.audio_path)}")
            else:
                call.append((i, t))
        if call:
            # allin1 reuses any stems/spectrogram it finds under demix_dir/spec_dir by
            # file stem (demix.py:13-24, spectrogram.py:15-20). A failed call leaves them
            # behind, so unless byproducts are wanted each call gets a fresh scratch dir.
            if keep_byproducts:
                scratch, cleanup = work_dir, False
            else:
                work_dir.mkdir(parents=True, exist_ok=True)
                scratch, cleanup = Path(tempfile.mkdtemp(prefix="call-", dir=work_dir)), True
            try:
                results = allin1.analyze(
                    [str(t.audio_path) for _, t in call],
                    out_dir=None,  # we write our own outputs (raw + common schema)
                    model=model,
                    device=device,
                    include_activations=False,
                    include_embeddings=False,
                    demix_dir=scratch / "demix",
                    spec_dir=scratch / "spec",
                    keep_byproducts=keep_byproducts,
                    multiprocess=multiprocess,
                )
            finally:
                if cleanup:
                    shutil.rmtree(scratch, ignore_errors=True)
            if not isinstance(results, list):
                results = [results]
            by_path = {_resolved(r.path): r for r in results}
            for i, t in call:
                r = by_path.get(_resolved(t.audio_path))
                out[i] = result_to_json(r) if r is not None else KeyError(
                    f"allin1 returned no result for {t.audio_path}")
        return out

    return analyze


def convert(raw: dict[str, Any], track: batch.Track, duration: float | None) -> dict[str, Any]:
    return schema.from_allin1(raw, track_id=track.track_id, duration=duration)


def prefetch(model: str) -> None:
    """Download the ensemble checkpoints (HF cache) and HTDemucs weights (torch hub cache)."""
    from allin1.models.loaders import ENSEMBLE_MODELS, NAME_TO_FILE
    from huggingface_hub import hf_hub_download

    names = ENSEMBLE_MODELS.get(model, [model])
    for name in names:
        log.info("allin1 checkpoint %s",
                 hf_hub_download(repo_id=HF_REPO, filename=NAME_TO_FILE[name], revision=HF_REV))
    from demucs.pretrained import get_model

    get_model(DEMUCS_MODEL)  # torch.hub cache: $TORCH_HOME/hub/checkpoints/<DEMUCS_WEIGHTS>
    log.info("demucs %s weights ok", DEMUCS_MODEL)


def build_meta(model: str, device: str, args: argparse.Namespace,
               tracks: Sequence[batch.Track] = ()) -> dict[str, Any]:
    from allin1.models.loaders import ENSEMBLE_MODELS, NAME_TO_FILE

    names = ENSEMBLE_MODELS.get(model, [model])
    meta = batch.runtime_meta(device, packages=["allin1", "demucs", "natten", "madmom", "librosa", "numpy"])
    meta.update(
        {
            "tool": TOOL,
            "tool_version": meta["packages"].get("allin1"),
            "model": model,
            "checkpoint_revision": HF_REV,
            "checkpoint": [batch.hf_cached_file_info(HF_REPO, NAME_TO_FILE[n], HF_REV) for n in names],
            "demucs_model": DEMUCS_MODEL,
            "demucs_weights": DEMUCS_WEIGHTS,
            **batch.input_meta(tracks, source=args.source, sr=args.sr),
            "multiprocess": args.multiprocess,
        }
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run allin1 (All-In-One) over the corpus.")
    batch.add_common_args(ap, default_sr=44100, default_batch_size=16)
    ap.add_argument("--model", default="harmonix-all", help="allin1 pretrained model name")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="demix/spec scratch (default {out-root}/allin1/_work)")
    ap.add_argument("--keep-byproducts", action="store_true",
                    help="keep demixed stems and spectrograms (in {work-dir}/{input fingerprint}/; "
                         "a non-empty one is refused unless --overwrite)")
    ap.add_argument("--multiprocess", action="store_true",
                    help="allin1's multiprocessing Pool for spectrograms (forks after CUDA init; off by default)")
    ap.add_argument("--prefetch", action="store_true", help="download weights and exit")
    args = ap.parse_args(argv)
    batch.configure_logging(args.log_level)

    if args.prefetch:
        prefetch(args.model)
        return 0

    device = batch.resolve_device(args.device, require_cuda=args.require_cuda)
    out_dir = args.out_root / TOOL
    try:
        tracks = batch.tracks_from_args(args)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from e
    # Fetch (or confirm cached) weights up front so a download failure stops the run
    # before any track is attempted, and the provenance in meta reads a warm cache.
    prefetch(args.model)
    pin_checkpoint_revision()
    meta = build_meta(args.model, device, args, tracks)
    try:
        batch.check_config(out_dir, meta, overwrite=args.overwrite)
    except batch.ConfigMismatch as e:
        raise SystemExit(f"error: {e}") from e
    work_dir = prepare_work_dir(
        args.work_dir or (out_dir / "_work"),
        batch.input_fingerprint(tracks, source=args.source, sr=args.sr),
        keep_byproducts=args.keep_byproducts,
        overwrite=args.overwrite,
    )
    analyze = make_analyzer(
        model=args.model,
        device=device,
        work_dir=work_dir,
        keep_byproducts=args.keep_byproducts,
        multiprocess=args.multiprocess,
    )
    summary = batch.run(
        tracks,
        tool=TOOL,
        out_dir=out_dir,
        analyze=analyze,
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
