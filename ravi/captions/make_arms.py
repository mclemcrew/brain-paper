"""Build the caption-arm training directories (plan Phase 1 steps 7-8, Phase 3 arm table).

For every arm and split this writes ``{out_root}/{arm}/{split}/`` with, per track,

* ``{track_id}.wav``: a link (symlink by default, ``--link hardlink`` or ``--copy``) to
  the prepared WAV when the track fits in the 46.997 s window, otherwise a WAV cropped
  to the window (:mod:`ravi.captions.windows`) plus ``{track_id}.window.json``;
* ``{track_id}.txt``: the caption, fields joined with ``FIELD_SEP`` ("␞", U+241E) as
  :mod:`ravi.train.caption_aug` expects, trigger ``rvkr`` first, ``sections:`` last.

plus ``{out_root}/{arm}/manifest.csv``, ``{out_root}/{arm}/acestep_metadata.csv`` and
``{out_root}/arms_summary.json``. Every arm gets the identical track list and the
identical audio window per track (asserted), so the caption is the only variable.

Arms (Phase 3):

=====  =====================================================================
A      ``rvkr``
B      ``rvkr␞{human caption}␞{genre tag}``; junk caption -> ``rvkr␞{genre tag or ID3 tags}``
C      ``rvkr␞{ID3 tokens, comma-joined}␞{bpm} bpm`` (bpm omitted if unknown)
D      ``rvkr␞{auto-caption}`` from ``--autocaptions`` JSONL (missing track = error)
E      B + ``sections: {labels inside the window}``; SongFormer labels for tracks without
       human labels when ``--songformer-dir`` has them, else the field is omitted
F      ``rvkr␞Genre: …␞Mood: {first clause of human caption}␞BPM: …␞Sections: …``
=====  =====================================================================

Section lists drop ``unlabeled`` filler segments. SongFormer labels are translated to
the human vocabulary (``inst`` -> transition, ``pre-chorus`` -> verse, ``silence``
dropped) so arm E's caption vocabulary does not depend on the label source.

Example::

    python -m ravi.captions.make_arms --manifest manifests/tracks.parquet \\
        --splits manifests/splits.json --labels-dir ~/Downloads/labels \\
        --prepared-root prepared --sr 44100 --out-root data/arms --arms A,B,C,E \\
        --split train,val
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import soundfile as sf

from ravi.captions.windows import WIN_S, Window, choose_window
from ravi.data.build_manifest import JUNK_RE
from ravi.structure import schema
from ravi.structure.labels import UNLABELED, Segment, parse_audacity_labels
from ravi.train.caption_aug import FIELD_SEP, JOIN_SEP, CaptionAugConfig, check_trigger, join_fields

log = logging.getLogger("ravi.captions.make_arms")

TRIGGER = "rvkr"
ALL_ARMS = ("A", "B", "C", "D", "E", "F")
SECTIONS_PREFIX = "sections:"
#: SongFormer label -> human (Strauss) vocabulary for captions; None = drop.
SONGFORMER_TO_HUMAN: Mapping[str, str | None] = {
    "intro": "intro",
    "verse": "verse",
    "pre-chorus": "verse",
    "prechorus": "verse",
    "chorus": "chorus",
    "bridge": "bridge",
    "inst": "transition",
    "outro": "outro",
    "silence": None,
}
_SUBTYPE_DTYPE = {"PCM_16": "int16", "PCM_24": "int32", "PCM_32": "int32", "FLOAT": "float32", "DOUBLE": "float64"}
_CLAUSE_RE = re.compile(r"[,;:.!?]|\s[-–—]\s")


# --------------------------------------------------------------------------- fields


def clean_field(text: Any) -> str:
    """One caption field: no FIELD_SEP, no newlines, single spaces."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).replace(FIELD_SEP, " ")
    return " ".join(s.split())


def _is_missing(x: Any) -> bool:
    if x is None:
        return True
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def genre_tag(row: Mapping[str, Any]) -> str:
    """The human genre tag, or "" if missing or a junk placeholder ("No Audio", "NA")."""
    tag = clean_field(row.get("human_genre_tag"))
    if not tag or JUNK_RE.search(tag):
        return ""
    return tag


def id3_tags(row: Mapping[str, Any]) -> str:
    toks = row.get("id3_genre_tokens")
    if isinstance(toks, str):
        toks = [toks]
    elif not isinstance(toks, (list, tuple, np.ndarray)):
        return ""
    toks = [clean_field(t) for t in toks]
    return ", ".join(t for t in toks if t)


def bpm_value(row: Mapping[str, Any]) -> int | None:
    b = row.get("id3_bpm")
    if _is_missing(b):
        return None
    b = int(round(float(b)))
    return b if b > 0 else None


def first_clause(caption: str) -> str:
    caption = clean_field(caption)
    head = _CLAUSE_RE.split(caption, maxsplit=1)[0].strip()
    return head or caption


def section_labels(segments: Sequence[Segment]) -> list[str]:
    return [s.label for s in segments if s.label != UNLABELED]


@dataclass
class Caption:
    fields: list[str]
    fallbacks: list[str] = field(default_factory=list)  # counted in n_fallbacks
    omitted: list[str] = field(default_factory=list)  # fields left out because data is missing

    @property
    def text(self) -> str:
        return FIELD_SEP.join(self.fields)

    @property
    def rendered(self) -> str:
        return join_fields(self.fields, JOIN_SEP)


def _human_fields(row: Mapping[str, Any], cap: Caption) -> None:
    """Arm B body: [human caption, genre tag], with the junk-caption fallback."""
    tag = genre_tag(row)
    if bool(row.get("caption_is_junk")):
        if tag:
            cap.fields.append(tag)
            cap.fallbacks.append("junk_caption->genre_tag")
        else:
            tags = id3_tags(row)
            if tags:
                cap.fields.append(tags)
                cap.fallbacks.append("junk_caption->id3_tags")
            else:
                cap.fallbacks.append("junk_caption->trigger_only")
        return
    cap.fields.append(clean_field(row.get("human_caption")))
    if tag:
        cap.fields.append(tag)
    else:
        cap.omitted.append("genre_tag")


def build_caption(
    arm: str,
    row: Mapping[str, Any],
    sections: Sequence[str] | None,
    sections_source: str = "human",
    autocaption: str | None = None,
) -> Caption:
    """Caption for one track in one arm. ``sections`` are the window's section labels
    (None or empty: no section information)."""
    cap = Caption([TRIGGER])
    if arm == "A":
        pass
    elif arm == "B":
        _human_fields(row, cap)
    elif arm == "C":
        tags = id3_tags(row)
        if tags:
            cap.fields.append(tags)
        else:
            cap.fallbacks.append("no_id3_tags")
        bpm = bpm_value(row)
        if bpm is not None:
            cap.fields.append(f"{bpm} bpm")
        else:
            cap.omitted.append("bpm")
    elif arm == "D":
        text = clean_field(autocaption)
        if not text:
            raise ValueError(f"arm D: no auto-caption for {row.get('track_id')!r}")
        cap.fields.append(text)
    elif arm == "E":
        _human_fields(row, cap)
        if sections:
            cap.fields.append(f"{SECTIONS_PREFIX} {', '.join(sections)}")
            if sections_source != "human":
                cap.fallbacks.append(f"sections_from_{sections_source}")
        else:
            cap.omitted.append("sections")
    elif arm == "F":
        tag = genre_tag(row)
        if not tag:
            tag = id3_tags(row)
            if tag:
                cap.fallbacks.append("genre->id3_tags")
        if tag:
            cap.fields.append(f"Genre: {tag}")
        else:
            cap.omitted.append("genre")
        if bool(row.get("caption_is_junk")) or not clean_field(row.get("human_caption")):
            cap.omitted.append("mood")
        else:
            cap.fields.append(f"Mood: {first_clause(row.get('human_caption'))}")
        bpm = bpm_value(row)
        if bpm is not None:
            cap.fields.append(f"BPM: {bpm}")
        else:
            cap.omitted.append("bpm")
        if sections:
            cap.fields.append(f"Sections: {', '.join(sections)}")
            if sections_source != "human":
                cap.fallbacks.append(f"sections_from_{sections_source}")
        else:
            cap.omitted.append("sections")
    else:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ALL_ARMS}")
    cap.fields = [f for f in cap.fields if f]
    _validate_caption(cap)
    return cap


def _validate_caption(cap: Caption) -> None:
    cfg = CaptionAugConfig()
    check_trigger(cap.text, cfg)
    for f in cap.fields:
        assert FIELD_SEP not in f and "\n" not in f, f
    tails = [i for i, f in enumerate(cap.fields) if f.lower().startswith(SECTIONS_PREFIX)]
    assert all(i == len(cap.fields) - 1 for i in tails), cap.fields


def acestep_columns(cap: Caption) -> tuple[str, str]:
    """(Caption, lyrics) for ACE-Step: non-section fields joined with ', '; the section
    list as lyric tags ``[intro] [verse] ...``."""
    body, lyrics = [], ""
    for f in cap.fields:
        if f.lower().startswith(SECTIONS_PREFIX):
            labs = [x.strip() for x in f.split(":", 1)[1].split(",") if x.strip()]
            lyrics = " ".join(f"[{x}]" for x in labs)
        else:
            body.append(f)
    return JOIN_SEP.join(body), lyrics


# --------------------------------------------------------------------------- inputs


def load_split_ids(splits_path: Path, splits: Sequence[str]) -> dict[str, list[str]]:
    data = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    out = {}
    for s in splits:
        if s not in data or not isinstance(data[s], list):
            raise KeyError(f"{splits_path}: no split {s!r}")
        out[s] = sorted(str(t) for t in data[s])
    seen: dict[str, str] = {}
    for s, ids in out.items():
        for t in ids:
            if t in seen:
                raise ValueError(f"track {t!r} is in both {seen[t]!r} and {s!r}")
            seen[t] = s
    return out


def load_autocaptions(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            tid, cap = rec.get("track_id"), rec.get("caption")
            if not tid or not isinstance(cap, str):
                raise ValueError(f"{path}:{n}: need 'track_id' and string 'caption'")
            out[str(tid)] = cap
    return out


def load_songformer_segments(path: Path) -> list[Segment]:
    doc = schema.load(path)
    segs = []
    for s in doc["segments"]:
        lab = str(s["label"]).strip().lower()
        if lab not in SONGFORMER_TO_HUMAN:
            raise KeyError(f"{path}: unknown SongFormer label {lab!r}")
        mapped = SONGFORMER_TO_HUMAN[lab]
        if mapped is not None:
            segs.append(Segment(float(s["start"]), float(s["end"]), mapped))
    return segs


@dataclass
class TrackPlan:
    track_id: str
    split: str
    row: dict
    wav: Path
    sr: int
    n_frames_total: int
    subtype: str
    segments_source: str  # human | songformer | none
    window: Window
    start_frame: int
    n_frames: int

    @property
    def window_start(self) -> float:
        return self.start_frame / self.sr

    @property
    def window_end(self) -> float:
        return (self.start_frame + self.n_frames) / self.sr


def plan_track(
    row: Mapping[str, Any],
    split: str,
    prepared_root: Path,
    sr: int,
    labels_dir: Path | None,
    songformer_dir: Path | None,
    win_s: float = WIN_S,
) -> TrackPlan:
    tid = str(row["track_id"])
    wav = Path(prepared_root) / str(sr) / f"{tid}.wav"
    if not wav.is_file():
        raise FileNotFoundError(f"prepared WAV missing: {wav}")
    info = sf.info(str(wav))
    if info.samplerate != sr:
        raise ValueError(f"{wav}: sample rate {info.samplerate} != --sr {sr}")
    duration = info.frames / sr

    segments: list[Segment] = []
    source = "none"
    if bool(row.get("has_labels")):
        lp = row.get("labels_path")
        if _is_missing(lp) or not lp:
            raise ValueError(f"{tid}: has_labels but no labels_path")
        lp = Path(labels_dir) / Path(str(lp)).name if labels_dir else Path(str(lp))
        if not lp.is_file():
            raise FileNotFoundError(f"{tid}: label file missing: {lp}")
        segments = parse_audacity_labels(lp, duration)
        source = "human"
    elif songformer_dir is not None:
        sp = Path(songformer_dir) / f"{tid}.json"
        if sp.is_file():
            segments = load_songformer_segments(sp)
            source = "songformer"

    win = choose_window(segments, duration, win_s)
    if win.cropped:
        n = int(round(win_s * sr))
        start_frame = min(int(round(win.start * sr)), info.frames - n)
        if start_frame < 0 or n > info.frames:
            raise ValueError(f"{tid}: cannot crop {n} frames from {info.frames}")
    else:
        start_frame, n = 0, info.frames
    return TrackPlan(tid, split, dict(row), wav, sr, info.frames, info.subtype, source, win, start_frame, n)


# --------------------------------------------------------------------------- outputs


def _place_audio(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"unknown link mode {mode!r}")


def read_crop(tp: TrackPlan) -> np.ndarray:
    dtype = _SUBTYPE_DTYPE.get(tp.subtype, "float32")
    data, _ = sf.read(str(tp.wav), start=tp.start_frame, frames=tp.n_frames, dtype=dtype, always_2d=True)
    if len(data) != tp.n_frames:
        raise RuntimeError(f"{tp.wav}: read {len(data)} frames, expected {tp.n_frames}")
    return data


def write_crop(tp: TrackPlan, data: np.ndarray, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    sf.write(str(dst), data, tp.sr, subtype=tp.subtype if tp.subtype in _SUBTYPE_DTYPE else None)
    meta = {
        "track_id": tp.track_id,
        "source_wav": str(tp.wav),
        "sr": tp.sr,
        "window_start": tp.window_start,
        "window_end": tp.window_end,
        "start_frame": tp.start_frame,
        "n_frames": tp.n_frames,
        "source_frames": tp.n_frames_total,
        "segments_source": tp.segments_source,
        "segments": [  # relative to the cropped audio
            {"start": s.start - tp.window_start, "end": s.end - tp.window_start, "label": s.label}
            for s in tp.window.segments
        ],
    }
    dst.with_name(f"{tp.track_id}.window.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _prepare_arm_dir(d: Path, overwrite: bool) -> None:
    if d.exists() and any(d.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{d} exists and is not empty; pass --overwrite to rebuild it")
        if not (d / "manifest.csv").is_file():
            raise FileExistsError(f"{d} has no manifest.csv; refusing to delete a directory make_arms did not write")
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)


def _summ(xs: Sequence[float]) -> dict[str, float | None]:
    if not xs:
        return {"mean": None, "median": None}
    return {"mean": round(statistics.fmean(xs), 3), "median": float(statistics.median(xs))}


def make_arms(
    manifest: Path,
    splits_path: Path,
    prepared_root: Path,
    out_root: Path,
    arms: Sequence[str],
    splits: Sequence[str] = ("train", "val"),
    sr: int = 44100,
    labels_dir: Path | None = None,
    autocaptions: Path | None = None,
    songformer_dir: Path | None = None,
    link_mode: str = "symlink",
    limit: int | None = None,
    overwrite: bool = False,
    win_s: float = WIN_S,
) -> dict:
    arms = [a.strip().upper() for a in arms if a.strip()]
    bad = [a for a in arms if a not in ALL_ARMS]
    if bad or not arms:
        raise ValueError(f"unknown arms {bad}; choose from {ALL_ARMS}")
    if len(set(arms)) != len(arms):
        raise ValueError(f"duplicate arms in {arms}")
    auto = None
    if "D" in arms:
        if autocaptions is None:
            raise ValueError("arm D needs --autocaptions")
        auto = load_autocaptions(Path(autocaptions))

    df = pd.read_parquet(manifest)
    if df.track_id.duplicated().any():
        raise ValueError(f"{manifest}: duplicate track_id")
    rows = {str(r["track_id"]): r for r in df.to_dict("records")}
    split_ids = load_split_ids(Path(splits_path), splits)
    missing = [t for ids in split_ids.values() for t in ids if t not in rows]
    if missing:
        raise KeyError(f"{len(missing)} split tracks not in manifest, e.g. {missing[:3]}")

    # Deterministic order: manifest order, restricted to the selected splits.
    split_of = {t: s for s, ids in split_ids.items() for t in ids}
    selected = [t for t in df.track_id.astype(str) if t in split_of]
    if limit is not None:
        selected = selected[: int(limit)]
    if auto is not None:
        miss = [t for t in selected if not clean_field(auto.get(t))]
        if miss:
            raise KeyError(f"arm D: {len(miss)} tracks have no auto-caption in {autocaptions}, e.g. {miss[:3]}")
    for t in selected:
        if FIELD_SEP in t or "/" in t:
            raise ValueError(f"track_id {t!r} cannot be used as a file name")

    out_root = Path(out_root)
    for arm in arms:
        _prepare_arm_dir(out_root / arm, overwrite)
        for s in splits:
            (out_root / arm / s).mkdir(parents=True, exist_ok=True)

    records: dict[str, list[dict]] = {a: [] for a in arms}
    source_counts: Counter = Counter()
    for tid in selected:
        tp = plan_track(rows[tid], split_of[tid], prepared_root, sr, labels_dir, songformer_dir, win_s)
        source_counts[tp.segments_source] += 1
        sections = section_labels(tp.window.segments)
        crop = read_crop(tp) if tp.window.cropped else None
        for arm in arms:
            cap = build_caption(arm, tp.row, sections, tp.segments_source, auto.get(tid) if auto else None)
            d = out_root / arm / tp.split
            wav_dst = d / f"{tid}.wav"
            if crop is not None:
                write_crop(tp, crop, wav_dst)
            else:
                _place_audio(tp.wav, wav_dst, link_mode)
            wav_dst.with_suffix(".txt").write_text(cap.text + "\n", encoding="utf-8")
            records[arm].append(
                {
                    "track_id": tid,
                    "split": tp.split,
                    "window_start": round(tp.window_start, 6),
                    "window_end": round(tp.window_end, 6),
                    "caption": cap.text,
                    "caption_tokens_est": len(cap.rendered.split()),
                    "file": f"{tp.split}/{wav_dst.name}",
                    "cropped": tp.window.cropped,
                    "segments_source": tp.segments_source,
                    "fallbacks": ";".join(cap.fallbacks),
                    "omitted": ";".join(cap.omitted),
                    "_cap": cap,
                    "_bpm": bpm_value(tp.row),
                }
            )

    # Every arm: identical tracks per split and identical audio windows.
    def key(recs: Iterable[dict]) -> list[tuple]:
        return [(r["split"], r["track_id"], r["window_start"], r["window_end"]) for r in recs]

    ref = key(records[arms[0]])
    for arm in arms[1:]:
        assert key(records[arm]) == ref, f"arm {arm} track set/windows differ from arm {arms[0]}"

    summary: dict[str, Any] = {
        "win_s": win_s,
        "sr": sr,
        "splits": list(splits),
        "limit": limit,
        "link_mode": link_mode,
        "n_tracks": len(selected),
        "segments_source": dict(sorted(source_counts.items())),
        "arms": {},
    }
    cols = ["track_id", "split", "window_start", "window_end", "caption", "caption_tokens_est",
            "file", "cropped", "segments_source", "fallbacks", "omitted"]
    for arm in arms:
        recs = records[arm]
        with open(out_root / arm / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(recs)
        with open(out_root / arm / "acestep_metadata.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["File", "BPM", "Key", "Caption", "lyrics"])
            for r in recs:
                c, lyr = acestep_columns(r["_cap"])
                w.writerow([r["file"], "" if r["_bpm"] is None else r["_bpm"], "", c, lyr])
        fb = Counter(f for r in recs for f in r["_cap"].fallbacks)
        om = Counter(f for r in recs for f in r["_cap"].omitted)
        words = [r["caption_tokens_est"] for r in recs]
        summary["arms"][arm] = {
            "n_tracks": {s: sum(r["split"] == s for r in recs) for s in splits},
            "caption_words": _summ(words),
            "n_fallbacks": sum(1 for r in recs if r["_cap"].fallbacks),
            "fallbacks": dict(sorted(fb.items())),
            "omitted_fields": dict(sorted(om.items())),
            "n_cropped": sum(1 for r in recs if r["cropped"]),
        }
        if fb or om:
            log.info("arm %s: fallbacks %s, omitted fields %s", arm, dict(fb), dict(om))
    (out_root / "arms_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for p in out_root.rglob("*"):
        assert FIELD_SEP not in p.name, p
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, default=Path("manifests/tracks.parquet"))
    ap.add_argument("--splits", type=Path, default=Path("manifests/splits.json"))
    ap.add_argument("--labels-dir", type=Path, default=None,
                    help="directory holding the Audacity label files (default: labels_path from the manifest)")
    ap.add_argument("--prepared-root", type=Path, default=Path("prepared"))
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--out-root", type=Path, default=Path("data/arms"))
    ap.add_argument("--arms", default="A,B,C,E")
    ap.add_argument("--autocaptions", type=Path, default=None, help="JSONL {track_id, caption}; required for arm D")
    ap.add_argument("--songformer-dir", type=Path, default=None,
                    help="structure/songformer/{track_id}.json, used for tracks without human labels")
    ap.add_argument("--split", default="train,val")
    ap.add_argument("--link", choices=("symlink", "hardlink", "copy"), default="symlink",
                    help="how uncropped WAVs are placed in the arm dirs")
    ap.add_argument("--copy", action="store_true", help="shorthand for --link copy")
    ap.add_argument("--limit", type=int, default=None, help="first N selected tracks (manifest order)")
    ap.add_argument("--win-s", type=float, default=WIN_S)
    ap.add_argument("--overwrite", action="store_true", help="rebuild arm dirs that already exist")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    summary = make_arms(
        manifest=a.manifest,
        splits_path=a.splits,
        prepared_root=a.prepared_root,
        out_root=a.out_root,
        arms=a.arms.split(","),
        splits=[s.strip() for s in a.split.split(",") if s.strip()],
        sr=a.sr,
        labels_dir=a.labels_dir.expanduser() if a.labels_dir else None,
        autocaptions=a.autocaptions,
        songformer_dir=a.songformer_dir,
        link_mode="copy" if a.copy else a.link,
        limit=a.limit,
        overwrite=a.overwrite,
        win_s=a.win_s,
    )
    json.dump(summary, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
