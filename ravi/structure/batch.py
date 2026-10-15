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
``--track-id``, ``--limit``), resolve the input audio (the original MP3 by
default, with an ``--audio-root`` remap like :mod:`ravi.data.prepare_audio`;
or the prepared WAV with ``--source prepared``), skip tracks whose output
already exists, write

* ``{out_root}/{tool}/{track_id}.json``      -- common schema + ``timing`` + ``meta``
* ``{out_root}/{tool}/_raw/{track_id}.json`` -- the tool's own output, verbatim
* ``{out_root}/{tool}/_failures.jsonl``      -- one line per failed track, append-only
* ``{out_root}/{tool}/_run/config.json``     -- the run configuration (``meta``
  minus run id / host / timestamps); a rerun whose configuration differs is
  refused unless ``--overwrite``, which then clears the old outputs

and keep going after failures (up to ``--max-consecutive-failures`` in a row).
Outputs are written atomically (temp file + ``os.replace``), so an interrupted
run never leaves a truncated JSON that a rerun would mistake for a finished
track. Every written doc passes a sanity check first (non-empty segments,
last segment end within :data:`END_TOL_S` of the input duration); a doc that
fails it is a failure, not an output. ``ravi.structure.eval`` reads only the
top-level ``*.json`` files, so ``_raw/``, ``_run/`` and ``_failures.jsonl`` are
invisible to it.

Input source: the models were trained on normal-loudness commercial masters,
so the primary run feeds the original MP3s (``--source original``, default) on
all splits. The prepared WAVs (-16 LUFS, <= -1 dBTP; ~5 dB quieter than the
masters) are an ablation (``--source prepared``, run on ``--split val`` for
both tools). ``meta.source`` records which; for prepared inputs each doc's
``meta.prepared_params`` is the WAV sidecar's ``params`` (``params_version``,
target, ceiling, resampler, source size).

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
DEFAULT_SOURCE = "original"
FAILURES_NAME = "_failures.jsonl"
RAW_DIRNAME = "_raw"
CONFIG_RELPATH = Path("_run") / "config.json"
#: meta keys that legitimately change between runs of one configuration (md5_verified
#: records whether a check ran; the weights themselves are identified by their cache blobs)
CONFIG_EXCLUDE = frozenset({"run_id", "host", "started_utc", "time_utc", "md5_verified", "ravi_git_sha", "image_tag", "python"})  # code/image identity is not a result-affecting config; torch/package versions and device are
#: sanity check: |last segment end - input duration| must be below this (seconds)
END_TOL_S = 1.0

__all__ = [
    "Track",
    "Timed",
    "RunSummary",
    "ConfigMismatch",
    "load_tracks",
    "select_rows",
    "resolve_audio_path",
    "output_path",
    "raw_path",
    "failures_path",
    "config_path",
    "check_config",
    "input_meta",
    "input_fingerprint",
    "sanity_check",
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
    #: ``params`` of the prepared WAV's ``{track_id}.wav.json`` sidecar (``--source prepared``)
    prepared_params: dict | None = field(default=None, compare=False, hash=False)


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
    """Filter a manifest DataFrame. Keeps manifest order; ``limit`` applies last.

    Raises if ``limit`` is negative, if a requested split names track ids the
    manifest does not have, or if a ``--track-id`` is not in the manifest. An
    empty result is the caller's to reject (:func:`load_tracks` does)."""
    if limit is not None and int(limit) < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    out = df
    if split:
        if splits is None:
            raise ValueError("split filter requested but no splits mapping given")
        wanted: set[str] = set()
        for s in split:
            if s not in splits:
                raise ValueError(f"unknown split {s!r}; expected one of {SPLITS}")
            wanted |= splits[s]
        missing = wanted - set(map(str, df["track_id"]))
        if missing:
            raise ValueError(f"{len(missing)} track id(s) of split(s) {list(split)} not in the manifest: "
                             f"{sorted(missing)[:5]}{' ...' if len(missing) > 5 else ''}")
        out = out[out["track_id"].isin(wanted)]
    if track_ids:
        unknown = set(track_ids) - set(df["track_id"])
        if unknown:
            raise ValueError(f"track_id(s) not in manifest: {sorted(unknown)}")
        out = out[out["track_id"].isin(set(track_ids))]
    if limit is not None:
        out = out.head(int(limit))
    return out


def resolve_audio_path(
    row: Any,
    *,
    source: str = DEFAULT_SOURCE,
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


def read_prepared_params(wav_path: str | Path) -> dict | None:
    """``params`` of ``{wav}.json`` (written by :mod:`ravi.data.prepare_audio`), or None."""
    side = Path(wav_path).with_name(Path(wav_path).name + ".json")
    try:
        params = json.loads(side.read_text()).get("params")
    except (OSError, ValueError, AttributeError):
        return None
    return params if isinstance(params, dict) else None


def load_tracks(
    manifest: str | Path,
    *,
    splits_path: str | Path | None = None,
    split: Sequence[str] | None = None,
    track_ids: Sequence[str] | None = None,
    limit: int | None = None,
    source: str = DEFAULT_SOURCE,
    prepared_root: str | Path = "prepared",
    sr: int = 44100,
    audio_root: str | Path | None = None,
) -> list[Track]:
    import pandas as pd  # local: keeps `import ravi.structure.batch` light

    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    df = pd.read_parquet(manifest)
    need = ["track_id", "audio_path", "duration_s"]
    if source == "original" or audio_root is not None:
        need.append("audio_filename")
    for col in need:
        if col not in df.columns:
            raise ValueError(f"{manifest}: missing column {col!r}")
    splits = _read_splits(splits_path) if split else None
    df = select_rows(df, splits=splits, split=split, track_ids=track_ids, limit=limit)
    if len(df) == 0:
        raise ValueError(f"no tracks selected from {manifest} (split={split}, track_ids={track_ids}, "
                         f"limit={limit})")
    tracks = []
    for row in df.itertuples(index=False):
        dur = row.duration_s
        path = resolve_audio_path(row, source=source, prepared_root=prepared_root, sr=sr, audio_root=audio_root)
        tracks.append(
            Track(
                track_id=str(row.track_id),
                audio_path=path,
                duration_s=None if dur is None or (isinstance(dur, float) and math.isnan(dur)) else float(dur),
                prepared_params=read_prepared_params(path) if source == "prepared" else None,
            )
        )
    return tracks


#: per-file entries of a prepared sidecar's params (excluded from the run-level summary)
_PER_FILE_PARAMS = ("source_name", "source_bytes")


def input_meta(tracks: Sequence[Track], *, source: str, sr: int | None) -> dict[str, Any]:
    """Run-level description of the input audio, for ``meta`` (and hence the run config).

    ``prepared_params`` is the sidecar ``params`` shared by the selected WAVs
    (per-file name/size dropped): one dict when they agree, a list of the
    distinct ones otherwise, None without sidecars. Nothing here depends on how
    many tracks are selected, so resuming with another ``--split``/``--limit``
    keeps the same configuration."""
    out: dict[str, Any] = {"source": source, "input_sr": int(sr) if source == "prepared" and sr else None}
    if source == "prepared":
        distinct: dict[str, Any] = {}
        for t in tracks:
            if t.prepared_params is None:
                continue
            common = {k: v for k, v in t.prepared_params.items() if k not in _PER_FILE_PARAMS}
            distinct.setdefault(json.dumps(common, sort_keys=True), common)
        vals = [distinct[k] for k in sorted(distinct)]
        out["prepared_params"] = None if not vals else vals[0] if len(vals) == 1 else vals
    return out


def input_fingerprint(tracks: Sequence[Track], *, source: str, sr: int | None) -> str:
    """Short hash of (source, sr, input directories, sidecar params): scopes byproduct dirs."""
    import hashlib

    key = {
        **input_meta(tracks, source=source, sr=sr),
        "input_dirs": sorted({str(Path(t.audio_path).parent) for t in tracks}),
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Output layout
# ---------------------------------------------------------------------------


def output_path(out_dir: str | Path, track_id: str) -> Path:
    return Path(out_dir) / f"{track_id}.json"


def raw_path(out_dir: str | Path, track_id: str) -> Path:
    return Path(out_dir) / RAW_DIRNAME / f"{track_id}.json"


def failures_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / FAILURES_NAME


def config_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / CONFIG_RELPATH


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
    # tolist first: an ndarray also has .item(), which raises for size > 1;
    # numpy scalars and 0-d arrays/tensors tolist() to a Python scalar.
    if hasattr(o, "tolist") and callable(o.tolist):
        return o.tolist()
    if hasattr(o, "item") and callable(o.item):
        return o.item()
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


# ---------------------------------------------------------------------------
# Run configuration (resume guard)
# ---------------------------------------------------------------------------


class ConfigMismatch(RuntimeError):
    """The output directory holds results of a different run configuration."""


def run_config(meta: Mapping[str, Any]) -> dict[str, Any]:
    """``meta`` minus the keys that change between runs of one configuration, as plain JSON."""
    cfg = {k: v for k, v in meta.items() if k not in CONFIG_EXCLUDE}
    return json.loads(json.dumps(cfg, sort_keys=True, default=_json_default))


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(d, Mapping):
        out: dict[str, Any] = {}
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out or {prefix: {}}
    return {prefix: d}


def config_diff(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    a, b = _flatten(old), _flatten(new)
    missing = object()
    lines = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, missing), b.get(k, missing)
        if va != vb:
            fa = "<absent>" if va is missing else json.dumps(va)
            fb = "<absent>" if vb is missing else json.dumps(vb)
            lines.append(f"  {k}: {fa} -> {fb}")
    return lines


def _existing_docs(out_dir: Path) -> list[Path]:
    return sorted(p for p in out_dir.glob("*.json") if not p.name.startswith("."))


def clear_outputs(out_dir: str | Path) -> int:
    """Delete the docs and raw outputs (``_failures.jsonl`` is kept: append-only, per run_id)."""
    out_dir = Path(out_dir)
    n = 0
    for p in _existing_docs(out_dir):
        p.unlink()
        n += 1
    raw = out_dir / RAW_DIRNAME
    if raw.is_dir():
        for p in raw.glob("*.json"):
            p.unlink()
    cfg = config_path(out_dir)
    if cfg.exists():
        cfg.unlink()
    return n


def check_config(out_dir: str | Path, meta: Mapping[str, Any], *, overwrite: bool = False) -> dict[str, Any]:
    """Write ``_run/config.json`` on the first run; refuse to resume a different configuration.

    If the stored configuration differs from ``meta`` (or outputs exist without
    one), raise :class:`ConfigMismatch` listing the differences, unless
    ``overwrite``: then the old docs and raw outputs are deleted and the new
    configuration is written. Idempotent for a matching configuration.
    """
    out_dir = Path(out_dir)
    cfg = run_config(meta)
    path = config_path(out_dir)
    old: dict[str, Any] | None = None
    if path.exists():
        old = json.loads(path.read_text())
        if old == cfg:
            return cfg
        problem = f"{out_dir} holds results of a different configuration ({path}):\n" + "\n".join(
            config_diff(old, cfg))
    else:
        docs = _existing_docs(out_dir) if out_dir.is_dir() else []
        if not docs:
            _atomic_write_text(path, json.dumps(cfg, indent=1, sort_keys=True) + "\n")
            return cfg
        problem = (f"{out_dir} holds {len(docs)} result(s) but no {CONFIG_RELPATH}, so their "
                   f"configuration is unknown")
    if not overwrite:
        raise ConfigMismatch(problem + "\nrerun with --overwrite to discard them, or use another --out-root")
    n = clear_outputs(out_dir)
    log.warning("%s\n--overwrite: deleted %d old result(s)", problem, n)
    _atomic_write_text(path, json.dumps(cfg, indent=1, sort_keys=True) + "\n")
    return cfg


# ---------------------------------------------------------------------------
# Output sanity check
# ---------------------------------------------------------------------------


def sanity_check(doc: Mapping[str, Any], duration: float | None, tol: float = END_TOL_S) -> None:
    """Raise ``ValueError`` unless the doc has segments that end at the input's end."""
    segs = doc.get("segments") or []
    if not segs:
        raise ValueError("tool returned no segments")
    if duration is not None:
        last_end = max(float(s["end"]) for s in segs)
        if not abs(last_end - float(duration)) < tol:
            raise ValueError(f"last segment ends at {last_end:.3f}s but the input lasts {float(duration):.3f}s "
                             f"(tolerance {tol}s)")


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


@dataclass(frozen=True)
class Timed:
    """An ``analyze`` result element carrying its own per-track wall time
    (for tools that process a batch one track at a time, e.g. SongFormer)."""

    result: Any
    wall_s: float


@dataclass
class RunSummary:
    tool: str
    run_id: str
    selected: int = 0
    skipped: int = 0
    written: int = 0
    failed: int = 0
    failed_ids: list[str] = field(default_factory=list)
    aborted: str | None = None

    def line(self) -> str:
        s = (f"{self.tool}: selected {self.selected}  skipped {self.skipped}  "
             f"written {self.written}  failed {self.failed}")
        return s + (f"  ABORTED ({self.aborted})" if self.aborted else "")


class _Abort(Exception):
    pass


def _chunks(xs: Sequence[Track], n: int) -> Iterator[Sequence[Track]]:
    n = max(1, int(n))
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def probe_duration_source(track: Track) -> tuple[float | None, str]:
    """(duration, where it came from): the input file via soundfile, else the manifest."""
    try:
        import soundfile as sf

        return float(sf.info(str(track.audio_path)).duration), "input_file"
    except Exception:  # noqa: BLE001 - e.g. MP3 on an old libsndfile
        return track.duration_s, ("manifest" if track.duration_s is not None else "none")


def probe_duration(track: Track) -> float | None:
    """Duration of the actual input file (soundfile), else the manifest value."""
    return probe_duration_source(track)[0]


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
    duration_fn: Callable[[Track], Any] = probe_duration_source,
    max_consecutive_failures: int = 10,
) -> RunSummary:
    """Run ``analyze``/``convert`` over ``tracks``; see module docstring.

    ``duration_fn`` returns the input duration or ``(duration, source)``; it
    goes to ``convert`` and the sanity check, and ``source`` to
    ``meta.duration_source``. After ``max_consecutive_failures`` failed tracks
    in a row (0: never) the run stops with ``summary.aborted`` set: something
    systematic (a bad mount, a broken GPU) is wrong, and continuing would only
    fill ``_failures.jsonl``. Raises :class:`ConfigMismatch` (before running
    anything) if ``out_dir`` holds results of a different configuration.
    """
    if tool not in schema.TOOLS or tool == "human":
        raise ValueError(f"tool must be a structure tool in {schema.TOOLS}, got {tool!r}")
    if max_consecutive_failures < 0:
        raise ValueError("max_consecutive_failures must be >= 0")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_meta = dict(meta or {})
    check_config(out_dir, base_meta, overwrite=overwrite)
    run_id = run_id or f"{_dt.datetime.now(_dt.timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    failures = FailureLog(failures_path(out_dir), tool, run_id)
    summary = RunSummary(tool=tool, run_id=run_id, selected=len(tracks))
    base_meta["run_id"] = run_id
    streak = 0

    def _fail(t: Track, stage: str, exc: BaseException | str) -> None:
        nonlocal streak
        failures.write(t, stage, exc)
        summary.failed_ids.append(t.track_id)
        streak += 1
        if max_consecutive_failures and streak >= max_consecutive_failures:
            raise _Abort(f"{streak} consecutive failures, last: {t.track_id} [{stage}]")

    todo, done = pending(tracks, out_dir, overwrite)
    summary.skipped = len(done)
    log.info("%s: %d selected, %d already done, %d to run (batch size %d) -> %s",
             tool, len(tracks), len(done), len(todo), batch_size, out_dir)

    def _attempt(chunk: Sequence[Track]) -> list[tuple[Track, Any, dict]]:
        started = _utcnow()
        t0 = time.perf_counter()
        results = list(analyze(chunk))
        wall = time.perf_counter() - t0
        if len(results) != len(chunk):
            raise RuntimeError(f"analyze returned {len(results)} results for {len(chunk)} tracks")
        # A per-track share counts only the tracks that actually produced a result
        # (an Exception element was rejected before or during the tool call).
        n_ran = sum(not isinstance(r.result if isinstance(r, Timed) else r, BaseException) for r in results)
        out = []
        for t, r in zip(chunk, results):
            if isinstance(r, Timed):
                r, wall_s = r.result, r.wall_s
            else:
                wall_s = wall / max(n_ran, 1)
            timing = {
                "started_utc": started,
                "wall_s": round(wall_s, 3),
                "batch_wall_s": round(wall, 3),
                "batch_size": len(chunk),
                "batch_ran": n_ran,
            }
            out.append((t, r, timing))
        return out

    n_done = 0
    try:
        runnable = []
        for t in todo:
            if not Path(t.audio_path).is_file():
                _fail(t, "input", FileNotFoundError(f"input audio not found: {t.audio_path}"))
            else:
                runnable.append(t)

        for chunk in _chunks(runnable, batch_size):
            try:
                outcomes = _attempt(chunk)
            except Exception as e:  # noqa: BLE001
                if len(chunk) == 1:
                    _fail(chunk[0], "analyze", e)
                    continue
                log.warning("%s: batch of %d failed (%s: %s); retrying one by one",
                            tool, len(chunk), type(e).__name__, e)
                outcomes = []
                for t in chunk:
                    try:
                        outcomes.extend(_attempt([t]))
                    except Exception as e1:  # noqa: BLE001
                        _fail(t, "analyze", e1)

            for t, raw, timing in outcomes:
                if isinstance(raw, BaseException):
                    _fail(t, "analyze", raw)
                    continue
                stage = "convert"
                try:
                    if save_raw:
                        _atomic_write_text(raw_path(out_dir, t.track_id),
                                           json.dumps(raw, indent=1, default=_json_default) + "\n")
                    dur = duration_fn(t)
                    dur, dur_src = dur if isinstance(dur, tuple) else (dur, "duration_fn")
                    doc = dict(convert(raw, t, dur))
                    if doc.get("tool") != tool or doc.get("track_id") != t.track_id:
                        raise ValueError(f"converter returned tool={doc.get('tool')!r} "
                                         f"track_id={doc.get('track_id')!r}")
                    stage = "check"
                    sanity_check(doc, dur)
                    stage = "write"
                    doc["timing"] = timing
                    doc["meta"] = {
                        **base_meta,
                        "input_path": str(t.audio_path),
                        "input_bytes": Path(t.audio_path).stat().st_size,
                        "duration_source": dur_src,
                    }
                    if t.prepared_params is not None:
                        doc["meta"]["prepared_params"] = t.prepared_params
                    _save_doc(doc, output_path(out_dir, t.track_id))
                except Exception as e:  # noqa: BLE001
                    _fail(t, stage, e)
                    continue
                streak = 0
                summary.written += 1
                n_done += 1
                log.info("[%d/%d] %s %.2fs  %d segments", n_done, len(runnable), t.track_id,
                         timing["wall_s"], len(doc["segments"]))
    except _Abort as e:
        summary.aborted = str(e)
        log.error("%s: aborting run: %s (--max-consecutive-failures %d)", tool, e, max_consecutive_failures)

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
    g.add_argument("--limit", type=_nonneg_int, default=None, help="only the first N selected rows")
    g.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE,
                   help="original (default, primary run): the MP3 master; "
                        "prepared (ablation): {prepared-root}/{sr}/{track_id}.wav")
    g.add_argument("--prepared-root", type=Path, default=Path("prepared"))
    g.add_argument("--sr", type=int, default=default_sr, help="prepared WAV sample rate directory")
    g.add_argument("--audio-root", type=Path, default=None,
                   help="directory holding the MP3s ({audio-root}/{audio_filename}) if it differs from "
                        "the manifest's audio_path (--source original only)")
    g.add_argument("--out-root", type=Path, default=Path("structure"),
                   help="outputs go to {out-root}/{tool}/")
    g.add_argument("--overwrite", action="store_true",
                   help="re-run tracks that already have output; if the stored run configuration "
                        "differs, delete all old outputs first")
    g.add_argument("--batch-size", type=int, default=default_batch_size)
    g.add_argument("--max-consecutive-failures", type=_nonneg_int, default=10,
                   help="stop the run after this many failed tracks in a row (0: never)")
    g.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    g.add_argument("--require-cuda", action=argparse.BooleanOptionalAction, default=True,
                   help="refuse to run unless the device is a CUDA device and CUDA is available "
                        "(default on; --no-require-cuda for CPU debugging)")
    g.add_argument("--log-level", default="INFO")


def _nonneg_int(s: str) -> int:
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {v}")
    return v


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


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def resolve_device(device: str | None, require_cuda: bool = False) -> str:
    """``device`` or the default (cuda if available, else cpu). With
    ``require_cuda``, raise ``SystemExit`` unless that is a usable CUDA device:
    a silent CPU fallback would take days and still record plausible outputs."""
    cuda = _cuda_available()
    dev = device or ("cuda" if cuda else "cpu")
    if require_cuda and not (cuda and str(dev).startswith("cuda")):
        raise SystemExit(f"error: CUDA required but device={dev!r}, torch.cuda.is_available()={cuda} "
                         f"(pass --no-require-cuda to run anyway)")
    return dev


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
    elif p is None:
        info["error"] = "not in the local HF cache"
    else:  # huggingface_hub's _CACHED_NO_EXIST sentinel
        info["error"] = "cached as non-existent on the Hub"
    return info
