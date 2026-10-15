"""Shared batch driver for the structure tools (allin1, SongFormer).

The tool runners (:mod:`ravi.structure.run_allin1`,
:mod:`ravi.structure.run_songformer`) only supply two callables:

* ``analyze(tracks) -> [raw, ...]`` -- run the tool on a chunk of
  :class:`Track` objects and return one JSON-serialisable raw result per track,
  in input order. An element may be an ``Exception`` instance to fail just that
  track; raising fails the whole chunk, which is then retried one track at a
  time so a single bad file cannot sink a batch.
* ``convert(raw, track, duration) -> doc`` -- turn a raw result into the common
  schema (:func:`ravi.structure.schema.from_allin1` / ``from_songformer``).

This module does everything else: select manifest rows (``--split``,
``--track-id``, ``--limit``), resolve the input audio (prepared WAV or the
original MP3, with an ``--audio-root`` remap like
:mod:`ravi.data.prepare_audio`), skip tracks whose output already exists, write

* ``{out_root}/{tool}/{track_id}.json``      -- common schema + ``timing`` + ``meta``
* ``{out_root}/{tool}/_raw/{track_id}.json`` -- the tool's own output, verbatim
* ``{out_root}/{tool}/_failures.jsonl``      -- one line per failed track, append-only

and keep going after failures. Outputs are written atomically (temp file +
``os.replace``), so an interrupted run never leaves a truncated JSON that a
rerun would mistake for a finished track. ``ravi.structure.eval`` reads only
the top-level ``*.json`` files, so ``_raw/`` and ``_failures.jsonl`` are
invisible to it.

Nothing here imports torch or the tools, so it is unit-testable anywhere.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import math
import os
import platform
import socket
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from ravi.structure import schema

log = logging.getLogger("ravi.structure.batch")

SPLITS = ("train", "val", "test")
SOURCES = ("prepared", "original")
FAILURES_NAME = "_failures.jsonl"
RAW_DIRNAME = "_raw"

__all__ = [
    "Track",
    "RunSummary",
    "load_tracks",
    "select_rows",
    "resolve_audio_path",
    "output_path",
    "raw_path",
    "failures_path",
    "pending",
    "run",
    "add_common_args",
    "tracks_from_args",
    "configure_logging",
    "runtime_meta",
    "hf_cached_file_info",
    "file_digest",
]


# ---------------------------------------------------------------------------
# Track selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Track:
    track_id: str
    audio_path: Path
    duration_s: float | None = None  # manifest duration (of the original MP3)


def _read_splits(path: str | Path) -> dict[str, set[str]]:
    data = json.loads(Path(path).read_text())
    missing = [s for s in SPLITS if s not in data]
    if missing:
        raise ValueError(f"{path}: missing split(s) {missing}")
    return {s: set(map(str, data[s])) for s in SPLITS}


def select_rows(
    df: Any,
    *,
    splits: Mapping[str, set[str]] | None = None,
    split: Sequence[str] | None = None,
    track_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> Any:
    """Filter a manifest DataFrame. Keeps manifest order; ``limit`` applies last."""
    out = df
    if split:
        if splits is None:
            raise ValueError("split filter requested but no splits mapping given")
        wanted: set[str] = set()
        for s in split:
            if s not in splits:
                raise ValueError(f"unknown split {s!r}; expected one of {SPLITS}")
            wanted |= splits[s]
        out = out[out["track_id"].isin(wanted)]
    if track_ids:
        unknown = set(track_ids) - set(df["track_id"])
        if unknown:
            raise ValueError(f"track_id(s) not in manifest: {sorted(unknown)}")
        out = out[out["track_id"].isin(set(track_ids))]
    if limit is not None:
        out = out.head(limit)
    return out


def resolve_audio_path(
    row: Any,
    *,
    source: str = "prepared",
    prepared_root: str | Path = "prepared",
    sr: int = 44100,
    audio_root: str | Path | None = None,
) -> Path:
    """Input file for one manifest row.

    ``prepared``: ``{prepared_root}/{sr}/{track_id}.wav`` (naming of
    :mod:`ravi.data.prepare_audio`). ``original``: the manifest ``audio_path``,
    or ``{audio_root}/{audio_filename}`` when the MP3s live elsewhere (e.g. a
    bind mount on the GPU box).
    """
    if source == "prepared":
        return Path(prepared_root) / str(int(sr)) / f"{row.track_id}.wav"
    if source == "original":
        if audio_root is not None:
            return Path(audio_root) / str(row.audio_filename)
        return Path(str(row.audio_path))
    raise ValueError(f"source must be one of {SOURCES}, got {source!r}")


def load_tracks(
    manifest: str | Path,
    *,
    splits_path: str | Path | None = None,
    split: Sequence[str] | None = None,
    track_ids: Sequence[str] | None = None,
    limit: int | None = None,
    source: str = "prepared",
    prepared_root: str | Path = "prepared",
    sr: int = 44100,
    audio_root: str | Path | None = None,
) -> list[Track]:
    import pandas as pd  # local: keeps `import ravi.structure.batch` light

    df = pd.read_parquet(manifest)
    for col in ("track_id", "audio_path", "duration_s"):
        if col not in df.columns:
            raise ValueError(f"{manifest}: missing column {col!r}")
    splits = _read_splits(splits_path) if split else None
    df = select_rows(df, splits=splits, split=split, track_ids=track_ids, limit=limit)
    tracks = []
    for row in df.itertuples(index=False):
        dur = row.duration_s
        tracks.append(
            Track(
                track_id=str(row.track_id),
                audio_path=resolve_audio_path(
                    row, source=source, prepared_root=prepared_root, sr=sr, audio_root=audio_root
                ),
                duration_s=None if dur is None or (isinstance(dur, float) and math.isnan(dur)) else float(dur),
            )
        )
    return tracks


# ---------------------------------------------------------------------------
# Output layout
# ---------------------------------------------------------------------------


def output_path(out_dir: str | Path, track_id: str) -> Path:
    return Path(out_dir) / f"{track_id}.json"


def raw_path(out_dir: str | Path, track_id: str) -> Path:
    return Path(out_dir) / RAW_DIRNAME / f"{track_id}.json"


def failures_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / FAILURES_NAME


def pending(tracks: Iterable[Track], out_dir: str | Path, overwrite: bool = False) -> tuple[list[Track], list[Track]]:
    """Split into (todo, already_done) by presence of the output JSON."""
    todo, done = [], []
    for t in tracks:
        (done if (not overwrite and output_path(out_dir, t.track_id).exists()) else todo).append(t)
    return todo, done


def _utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "item") and callable(o.item):  # numpy scalar / 0-d tensor
        return o.item()
    if hasattr(o, "tolist") and callable(o.tolist):  # numpy array
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _save_doc(doc: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    schema.save(doc, tmp)  # validates and writes
    os.replace(tmp, path)


class FailureLog:
    """Append-only JSONL. Reruns retry failed tracks (they have no output JSON)."""

    def __init__(self, path: Path, tool: str, run_id: str):
        self.path, self.tool, self.run_id = path, tool, run_id
        self.count = 0

    def write(self, track: Track, stage: str, exc: BaseException | str) -> None:
        if isinstance(exc, BaseException):
            err = f"{type(exc).__name__}: {exc}"
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        else:
            err, tb = str(exc), None
        rec = {
            "time_utc": _utcnow(),
            "run_id": self.run_id,
            "tool": self.tool,
            "track_id": track.track_id,
            "audio_path": str(track.audio_path),
            "stage": stage,
            "error": err,
            "traceback": tb,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        self.count += 1
        log.error("FAILED %s [%s] %s", track.track_id, stage, err)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

AnalyzeFn = Callable[[Sequence[Track]], Sequence[Any]]
ConvertFn = Callable[[Any, Track, "float | None"], dict]


@dataclass
class RunSummary:
    tool: str
    run_id: str
    selected: int = 0
    skipped: int = 0
    written: int = 0
    failed: int = 0
    failed_ids: list[str] = field(default_factory=list)

    def line(self) -> str:
        return (f"{self.tool}: selected {self.selected}  skipped {self.skipped}  "
                f"written {self.written}  failed {self.failed}")


def _chunks(xs: Sequence[Track], n: int) -> Iterator[Sequence[Track]]:
    n = max(1, int(n))
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def probe_duration(track: Track) -> float | None:
    """Duration of the actual input file (soundfile), else the manifest value."""
    try:
        import soundfile as sf

        return float(sf.info(str(track.audio_path)).duration)
    except Exception:  # noqa: BLE001 - e.g. MP3 on an old libsndfile
        return track.duration_s


def run(
    tracks: Sequence[Track],
    *,
    tool: str,
    out_dir: str | Path,
    analyze: AnalyzeFn,
    convert: ConvertFn,
    meta: Mapping[str, Any] | None = None,
    batch_size: int = 1,
    overwrite: bool = False,
    save_raw: bool = True,
    run_id: str | None = None,
    duration_fn: Callable[[Track], float | None] = probe_duration,
) -> RunSummary:
    """Run ``analyze``/``convert`` over ``tracks``; see module docstring."""
    if tool not in schema.TOOLS or tool == "human":
        raise ValueError(f"tool must be a structure tool in {schema.TOOLS}, got {tool!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or f"{_dt.datetime.now(_dt.timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    failures = FailureLog(failures_path(out_dir), tool, run_id)
    summary = RunSummary(tool=tool, run_id=run_id, selected=len(tracks))
    base_meta = dict(meta or {})
    base_meta["run_id"] = run_id

    todo, done = pending(tracks, out_dir, overwrite)
    summary.skipped = len(done)
    log.info("%s: %d selected, %d already done, %d to run (batch size %d) -> %s",
             tool, len(tracks), len(done), len(todo), batch_size, out_dir)

    runnable = []
    for t in todo:
        if not Path(t.audio_path).is_file():
            failures.write(t, "input", FileNotFoundError(f"input audio not found: {t.audio_path}"))
            summary.failed_ids.append(t.track_id)
        else:
            runnable.append(t)

    def _attempt(chunk: Sequence[Track]) -> list[tuple[Track, Any, dict]]:
        started = _utcnow()
        t0 = time.perf_counter()
        results = list(analyze(chunk))
        wall = time.perf_counter() - t0
        if len(results) != len(chunk):
            raise RuntimeError(f"analyze returned {len(results)} results for {len(chunk)} tracks")
        timing = {
            "started_utc": started,
            "wall_s": round(wall / len(chunk), 3),  # batch wall time shared equally
            "batch_wall_s": round(wall, 3),
            "batch_size": len(chunk),
        }
        return [(t, r, timing) for t, r in zip(chunk, results)]

    n_done = 0
    for chunk in _chunks(runnable, batch_size):
        try:
            outcomes = _attempt(chunk)
        except Exception as e:  # noqa: BLE001
            if len(chunk) == 1:
                failures.write(chunk[0], "analyze", e)
                summary.failed_ids.append(chunk[0].track_id)
                continue
            log.warning("%s: batch of %d failed (%s: %s); retrying one by one",
                        tool, len(chunk), type(e).__name__, e)
            outcomes = []
            for t in chunk:
                try:
                    outcomes.extend(_attempt([t]))
                except Exception as e1:  # noqa: BLE001
                    failures.write(t, "analyze", e1)
                    summary.failed_ids.append(t.track_id)

        for t, raw, timing in outcomes:
            if isinstance(raw, BaseException):
                failures.write(t, "analyze", raw)
                summary.failed_ids.append(t.track_id)
                continue
            try:
                if save_raw:
                    _atomic_write_text(raw_path(out_dir, t.track_id),
                                       json.dumps(raw, indent=1, default=_json_default) + "\n")
                doc = dict(convert(raw, t, duration_fn(t)))
                if doc.get("tool") != tool or doc.get("track_id") != t.track_id:
                    raise ValueError(f"converter returned tool={doc.get('tool')!r} "
                                     f"track_id={doc.get('track_id')!r}")
                doc["timing"] = timing
                doc["meta"] = {**base_meta, "input_path": str(t.audio_path)}
                _save_doc(doc, output_path(out_dir, t.track_id))
                summary.written += 1
                n_done += 1
                log.info("[%d/%d] %s %.2fs  %d segments", n_done, len(runnable), t.track_id,
                         timing["wall_s"], len(doc["segments"]))
            except Exception as e:  # noqa: BLE001
                failures.write(t, "convert", e)
                summary.failed_ids.append(t.track_id)

    summary.failed = len(summary.failed_ids)
    log.info(summary.line())
    if summary.failed:
        log.info("failures logged to %s", failures.path)
    return summary


# ---------------------------------------------------------------------------
# CLI plumbing shared by the runners
# ---------------------------------------------------------------------------


def add_common_args(ap: argparse.ArgumentParser, *, default_sr: int = 44100, default_batch_size: int = 1) -> None:
    g = ap.add_argument_group("track selection / IO")
    g.add_argument("--manifest", type=Path, default=Path("manifests/tracks.parquet"))
    g.add_argument("--splits", type=Path, default=Path("manifests/splits.json"),
                   help="splits JSON (used only with --split)")
    g.add_argument("--split", action="append", choices=SPLITS,
                   help="only tracks in this split (repeatable; union)")
    g.add_argument("--track-id", action="append", dest="track_ids", help="only this track (repeatable)")
    g.add_argument("--limit", type=int, default=None, help="only the first N selected rows")
    g.add_argument("--source", choices=SOURCES, default="prepared",
                   help="prepared: {prepared-root}/{sr}/{track_id}.wav; original: the MP3")
    g.add_argument("--prepared-root", type=Path, default=Path("prepared"))
    g.add_argument("--sr", type=int, default=default_sr, help="prepared WAV sample rate directory")
    g.add_argument("--audio-root", type=Path, default=None,
                   help="directory holding the MP3s if it differs from the manifest's audio_path "
                        "(--source original only)")
    g.add_argument("--out-root", type=Path, default=Path("structure"),
                   help="outputs go to {out-root}/{tool}/")
    g.add_argument("--overwrite", action="store_true", help="re-run tracks that already have output")
    g.add_argument("--batch-size", type=int, default=default_batch_size)
    g.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    g.add_argument("--log-level", default="INFO")


def tracks_from_args(args: argparse.Namespace) -> list[Track]:
    return load_tracks(
        args.manifest,
        splits_path=args.splits,
        split=args.split,
        track_ids=args.track_ids,
        limit=args.limit,
        source=args.source,
        prepared_root=args.prepared_root,
        sr=args.sr,
        audio_root=args.audio_root,
    )


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def resolve_device(device: str | None) -> str:
    if device:
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ---------------------------------------------------------------------------
# Provenance helpers (meta field)
# ---------------------------------------------------------------------------


def _pkg_version(name: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def runtime_meta(device: str, packages: Iterable[str] = ()) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "device": device,
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "ravi_git_sha": os.environ.get("RAVI_GIT_SHA"),
        "image_tag": os.environ.get("RAVI_IMAGE_TAG"),
        "packages": {p: _pkg_version(p) for p in packages},
    }
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["torch_cuda"] = torch.version.cuda
        if str(device).startswith("cuda") and torch.cuda.is_available():
            idx = torch.device(device).index or 0
            meta["gpu"] = torch.cuda.get_device_name(idx)
    except ImportError:
        pass
    return meta


def file_digest(path: str | Path, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def hf_cached_file_info(repo_id: str, filename: str, revision: str | None = None) -> dict[str, Any]:
    """Where a Hugging Face file resolved to in the local cache, without network.

    The cache layout is ``.../snapshots/<commit>/<filename>`` -> ``../../blobs/<etag>``;
    for LFS files the etag is the file's sha256.
    """
    info: dict[str, Any] = {"repo_id": repo_id, "filename": filename, "revision": revision}
    try:
        from huggingface_hub import try_to_load_from_cache

        p = try_to_load_from_cache(repo_id, filename, revision=revision)
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
        return info
    if isinstance(p, str):
        path = Path(p)
        info["commit"] = path.parent.name if path.parent.parent.name == "snapshots" else None
        info["blob"] = Path(os.path.realpath(path)).name
    return info
