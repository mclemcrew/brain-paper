"""Common JSON schema for section-structure outputs (human labels and tools).

Every structure source -- Jessica Strauss's Audacity labels, allin1 and
SongFormer -- is stored as one JSON file per track with this shape::

    {
      "track_id":  str,                 # full audio filename stem
      "tool":      "human" | "allin1" | "songformer",
      "bpm":       float | null,
      "beats":     [float, ...] | null, # seconds
      "downbeats": [float, ...] | null, # seconds
      "segments":  [{"start": float, "end": float, "label": str}, ...],
      "duration":  float | null         # optional; audio duration in seconds
    }

Segment labels are stored *raw* (as the source emitted them, only lower-cased
and stripped). Mapping to a common vocabulary happens at evaluation time in
:mod:`ravi.structure.label_map`, so the JSON files stay a faithful record of
what each tool said.

Times are seconds from the start of the decoded audio. Segments are sorted by
start, have ``end > start`` and ``start >= 0``; overlaps larger than
:data:`OVERLAP_TOL` are rejected.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

TOOLS = ("human", "allin1", "songformer")
OVERLAP_TOL = 1e-3  # seconds; float noise between contiguous segments

__all__ = [
    "TOOLS",
    "make_doc",
    "validate",
    "save",
    "load",
    "from_allin1",
    "from_songformer",
    "from_human",
]


def _norm_label(label: Any) -> str:
    return str(label).strip().lower()


def _float_list(xs: Iterable[Any] | None) -> list[float] | None:
    if xs is None:
        return None
    return [float(x) for x in xs]


def _opt_float(x: Any) -> float | None:
    if x is None:
        return None
    f = float(x)
    return f if math.isfinite(f) else None


def _seg_to_dict(seg: Any) -> dict[str, Any]:
    """Accept a mapping, a dataclass/namedtuple-like object, or a 3-tuple."""
    if isinstance(seg, Mapping):
        start, end, label = seg["start"], seg["end"], seg["label"]
    elif hasattr(seg, "start") and hasattr(seg, "end") and hasattr(seg, "label"):
        start, end, label = seg.start, seg.end, seg.label
    elif isinstance(seg, (tuple, list)) and len(seg) == 3:
        start, end, label = seg
    else:
        raise TypeError(f"cannot interpret segment {seg!r}")
    return {"start": float(start), "end": float(end), "label": _norm_label(label)}


def make_doc(
    track_id: str,
    tool: str,
    segments: Iterable[Any],
    *,
    bpm: float | None = None,
    beats: Iterable[float] | None = None,
    downbeats: Iterable[float] | None = None,
    duration: float | None = None,
) -> dict[str, Any]:
    doc = {
        "track_id": str(track_id),
        "tool": tool,
        "bpm": _opt_float(bpm),
        "beats": _float_list(beats),
        "downbeats": _float_list(downbeats),
        "segments": sorted((_seg_to_dict(s) for s in segments), key=lambda s: (s["start"], s["end"])),
        "duration": _opt_float(duration),
    }
    validate(doc)
    return doc


def validate(doc: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` if ``doc`` does not follow the schema."""
    for key in ("track_id", "tool", "segments"):
        if key not in doc:
            raise ValueError(f"structure doc missing required key {key!r}")
    if not isinstance(doc["track_id"], str) or not doc["track_id"]:
        raise ValueError("track_id must be a non-empty string")
    if doc["tool"] not in TOOLS:
        raise ValueError(f"tool must be one of {TOOLS}, got {doc['tool']!r}")
    for key in ("beats", "downbeats"):
        v = doc.get(key)
        if v is not None and not isinstance(v, list):
            raise ValueError(f"{key} must be a list or null")
    segs = doc["segments"]
    if not isinstance(segs, list):
        raise ValueError("segments must be a list")
    tid = doc["track_id"]
    prev_end = None
    prev_start = -math.inf
    for i, s in enumerate(segs):
        for k in ("start", "end", "label"):
            if k not in s:
                raise ValueError(f"{tid}: segment {i} missing {k!r}")
        start, end = float(s["start"]), float(s["end"])
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"{tid}: segment {i} has non-finite time")
        if start < 0:
            raise ValueError(f"{tid}: segment {i} starts before 0 ({start})")
        if end <= start:
            raise ValueError(f"{tid}: segment {i} has end <= start ({start}, {end})")
        if start < prev_start:
            raise ValueError(f"{tid}: segments not sorted by start at index {i}")
        if prev_end is not None and start < prev_end - OVERLAP_TOL:
            raise ValueError(
                f"{tid}: segment {i} overlaps previous by {prev_end - start:.4f}s (> {OVERLAP_TOL}s)"
            )
        prev_start, prev_end = start, end


def save(doc: Mapping[str, Any], path: str | Path) -> Path:
    validate(doc)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(doc), indent=2) + "\n")
    return p


def load(path: str | Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text())
    doc.setdefault("bpm", None)
    doc.setdefault("beats", None)
    doc.setdefault("downbeats", None)
    doc.setdefault("duration", None)
    validate(doc)
    return doc


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------


def _as_mapping(result: Any) -> Mapping[str, Any]:
    """allin1 results come as a JSON dict, a path to its JSON, or an
    ``allin1.AnalysisResult`` dataclass."""
    if isinstance(result, Mapping):
        return result
    if isinstance(result, (str, Path)):
        return json.loads(Path(result).read_text())
    if is_dataclass(result):
        return asdict(result)
    return {k: getattr(result, k) for k in ("path", "bpm", "beats", "downbeats", "segments") if hasattr(result, k)}


def _stem(path: Any) -> str:
    return Path(str(path)).stem


def from_allin1(result: Any, track_id: str | None = None, duration: float | None = None) -> dict[str, Any]:
    """Convert one allin1 analysis result.

    allin1 JSON fields: ``path, bpm, beats, downbeats, beat_positions,
    segments[{start, end, label}]`` with labels from ``allin1.HARMONIX_LABELS``
    (start, end, intro, outro, break, bridge, inst, solo, verse, chorus).
    ``beat_positions`` is dropped (derivable from beats/downbeats). If
    ``track_id`` is not given it is the stem of ``result["path"]``.
    """
    r = _as_mapping(result)
    if track_id is None:
        if not r.get("path"):
            raise ValueError("allin1 result has no 'path'; pass track_id explicitly")
        track_id = _stem(r["path"])
    return make_doc(
        track_id,
        "allin1",
        r["segments"],
        bpm=r.get("bpm"),
        beats=r.get("beats"),
        downbeats=r.get("downbeats"),
        duration=duration,
    )


def from_songformer(result: Any, track_id: str, duration: float | None = None) -> dict[str, Any]:
    """Convert one SongFormer result: a list of ``{start, end, label}`` with
    labels intro, verse, pre-chorus, chorus, bridge, inst, silence, outro.
    A dict with a ``segments`` key or a path to the JSON file is also
    accepted. SongFormer gives no beats or tempo."""
    if isinstance(result, (str, Path)):
        result = json.loads(Path(result).read_text())
    if isinstance(result, Mapping):
        result = result["segments"]
    return make_doc(track_id, "songformer", result, duration=duration)


def from_human(segments: Iterable[Any], track_id: str, duration: float | None = None) -> dict[str, Any]:
    """Convert normalised human segments (``ravi.structure.labels.Segment``
    objects, dicts or ``(start, end, label)`` tuples)."""
    return make_doc(track_id, "human", segments, duration=duration)
