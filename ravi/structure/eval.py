"""Evaluate automatic structure analysis (allin1 / SongFormer) against the
human section labels.

Usage::

    python -m ravi.structure.eval --human-dir structure/human \\
        --tool-dir structure/allin1 --tool allin1 \\
        --out eval/structure_allin1.md [--per-label]

Inputs are directories of :mod:`ravi.structure.schema` JSON files; tracks are
matched on the ``track_id`` field. Outputs (next to ``--out``):

* ``<stem>.md``            summary table (+ per-label section with ``--per-label``)
* ``<stem>.csv``           one row per track, every metric
* ``<stem>_summary.csv``   aggregated metrics
* ``<stem>_per_label.csv`` pooled per-class precision/recall (``--per-label``)

Both documents are checked with :func:`ravi.structure.schema.validate` first
(unsorted or overlapping segments raise ``ValueError``).

Per track, the human segmentation is the reference and defines the evaluated
span ``[T0, T1]``: its *labelled extent*. Leading and trailing ``unlabeled``
segments (audio the annotator did not label, e.g. a 1 s head or an early stop)
are stripped, so ``T0`` is the start of the first labelled segment and ``T1``
the end of the last one; interior ``unlabeled`` segments become
:data:`label_map.PAD_LABEL`. Both segmentations are shifted by ``-T0`` and the
estimate is cropped to the span; if it starts after the span start or stops
before its end by at most :data:`EDGE_SNAP_S` its first/last segment is
stretched to the edge, otherwise an ``ignore`` padding segment is inserted.
Interior gaps in a segmentation are filled with ``ignore`` padding. A
reference with no labelled segment is skipped (``skip_reason = "empty
reference"``), as is an estimate with no segments (``"empty estimate"``); both
are counted in the report and excluded from the aggregates.

Metrics (``mir_eval.segment``, verified against mir_eval 0.8.2):

* ``hr05_*``, ``hr3_*``   boundary hit rate P/R/F at 0.5 s and 3 s,
  ``detection(trim=False)``: includes the trivial boundaries at T0 and T1.
* ``hr05t_*``, ``hr3t_*`` same with ``trim=True`` (first and last boundary
  removed from both sides). Tracks whose *reference* has no interior boundary
  (single-segment tracks) get NaN and are excluded from aggregates. If the
  estimate has no interior boundary but the reference does, mir_eval's
  convention applies (P = R = F = 0).
* ``pw_*``                pairwise frame-clustering P/R/F at 0.1 s frames on
  the raw labels (tool vocabulary vs human vocabulary; label identity only).
  Same formula and frame sampling as ``mir_eval.segment.pairwise``, except
  that frames labelled ``unlabeled`` or :data:`label_map.PAD_LABEL` on either
  side are dropped instead of forming a cluster of their own.
* ``acc_coarse``, ``acc_fine`` frame-level label accuracy at
  :data:`FRAME_HZ` Hz (frame centres) after mapping both sides with the
  pre-registered :mod:`ravi.structure.label_map`; frames where either side is
  ``ignore`` are dropped; NaN if no frame is left.

Aggregates over tracks: mean, median and a percentile-bootstrap 95% CI of the
mean (resampling tracks, fixed seed).
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import mir_eval
import numpy as np

from ravi.structure import label_map as lm
from ravi.structure import schema
from ravi.structure.labels import UNLABELED

log = logging.getLogger(__name__)

WINDOWS = {"hr05": 0.5, "hr3": 3.0}
FRAME_HZ = 10.0
PAIRWISE_FRAME_S = 0.1
EDGE_SNAP_S = 1.0
MIN_SEG_S = 1e-3
N_BOOT = 10_000
SEED = 0
#: Raw labels meaning "no annotation here": never a cluster, never scored.
NO_LABEL = frozenset({UNLABELED, lm.PAD_LABEL})

PRF = ("p", "r", "f")
METRICS: list[str] = (
    [f"{k}_{m}" for k in WINDOWS for m in PRF]
    + [f"{k}t_{m}" for k in WINDOWS for m in PRF]
    + [f"pw_{m}" for m in PRF]
    + ["acc_coarse", "acc_fine"]
)
METRIC_DESC = {
    "hr05": "Boundary HR@0.5 s (incl. 0 and end)",
    "hr3": "Boundary HR@3 s (incl. 0 and end)",
    "hr05t": "Boundary HR@0.5 s (trivial boundaries removed)",
    "hr3t": "Boundary HR@3 s (trivial boundaries removed)",
    "pw": "Pairwise frame clustering",
    "acc_coarse": "Frame label accuracy, coarse 4-class",
    "acc_fine": "Frame label accuracy, fine",
}


# ---------------------------------------------------------------------------
# Segment alignment
# ---------------------------------------------------------------------------


def align_to_span(
    segments: Sequence[Mapping[str, Any]], t_end: float, snap: float = EDGE_SNAP_S
) -> tuple[np.ndarray, list[str]]:
    """Return contiguous ``(intervals, labels)`` exactly covering ``[0, t_end]``.

    Crops to the span, fills interior gaps with :data:`label_map.PAD_LABEL`,
    and stretches or pads the edges as described in the module docstring.
    """
    segs: list[list[Any]] = []
    for s in segments:
        a, b = max(0.0, float(s["start"])), min(t_end, float(s["end"]))
        if b - a < MIN_SEG_S:
            continue
        if segs and a < segs[-1][1]:  # residual float overlap: cut back
            a = segs[-1][1]
            if b - a < MIN_SEG_S:
                continue
        if segs and a - segs[-1][1] >= MIN_SEG_S:
            segs.append([segs[-1][1], a, lm.PAD_LABEL])
        elif segs:
            a = segs[-1][1]
        segs.append([a, b, s["label"]])
    if not segs:
        return np.array([[0.0, t_end]]), [lm.PAD_LABEL]
    if segs[0][0] > 0:
        if segs[0][0] <= snap:
            segs[0][0] = 0.0
        else:
            segs.insert(0, [0.0, segs[0][0], lm.PAD_LABEL])
    if segs[-1][1] < t_end:
        if t_end - segs[-1][1] <= snap:
            segs[-1][1] = t_end
        else:
            segs.append([segs[-1][1], t_end, lm.PAD_LABEL])
    intervals = np.array([[a, b] for a, b, _ in segs], dtype=float)
    return intervals, [lab for _, _, lab in segs]


def labelled_extent(
    segments: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], float, float] | None:
    """Strip leading/trailing ``unlabeled`` segments; interior ones -> PAD.

    Returns ``(segments, t0, t1)`` with ``[t0, t1]`` the labelled extent, or
    ``None`` if nothing is labelled.
    """
    segs = [dict(s) for s in segments]
    is_lab = [str(s["label"]).strip().lower() not in NO_LABEL for s in segs]
    if not any(is_lab):
        return None
    i0 = is_lab.index(True)
    i1 = len(is_lab) - 1 - is_lab[::-1].index(True)
    core = segs[i0 : i1 + 1]
    for s, lab in zip(core, is_lab[i0 : i1 + 1]):
        if not lab:
            s["label"] = lm.PAD_LABEL
    return core, float(core[0]["start"]), max(float(s["end"]) for s in core)


def _shift(segments: Sequence[Mapping[str, Any]], t0: float) -> list[dict[str, Any]]:
    return [{**s, "start": float(s["start"]) - t0, "end": float(s["end"]) - t0} for s in segments]


def pairwise_ignoring(
    ref_int: np.ndarray,
    ref_lab: Sequence[str],
    est_int: np.ndarray,
    est_lab: Sequence[str],
    frame_size: float = PAIRWISE_FRAME_S,
) -> tuple[float, float, float]:
    """``mir_eval.segment.pairwise`` with :data:`NO_LABEL` frames dropped.

    Frames are sampled exactly as mir_eval does; a frame is kept only if
    neither side labels it ``unlabeled``/PAD. Pair counts come from the
    contingency table (identical to mir_eval's agreement matrices). NaN if
    fewer than two frames survive or a side has no agreeing pair.
    """
    _, y_ref = mir_eval.util.intervals_to_samples(ref_int, list(ref_lab), sample_size=frame_size)
    _, y_est = mir_eval.util.intervals_to_samples(est_int, list(est_lab), sample_size=frame_size)
    n = min(len(y_ref), len(y_est))
    keep = [i for i in range(n) if y_ref[i] not in NO_LABEL and y_est[i] not in NO_LABEL]
    nan3 = (float("nan"),) * 3
    if len(keep) < 2:
        return nan3
    r = np.asarray(mir_eval.util.index_labels([y_ref[i] for i in keep])[0])
    e = np.asarray(mir_eval.util.index_labels([y_est[i] for i in keep])[0])

    def n_pairs(counts: np.ndarray) -> float:
        counts = counts.astype(np.int64)
        return float((counts * (counts - 1)).sum() / 2)

    n_ref, n_est = n_pairs(np.bincount(r)), n_pairs(np.bincount(e))
    n_match = n_pairs(np.bincount(r * (int(e.max()) + 1) + e))
    if n_ref == 0 or n_est == 0:
        return nan3
    p, rc = n_match / n_est, n_match / n_ref
    return p, rc, float(mir_eval.util.f_measure(p, rc))


def frame_labels(intervals: np.ndarray, labels: Sequence[str], t_end: float, hz: float = FRAME_HZ) -> list[str]:
    """Label at each frame centre ``(i + 0.5) / hz`` for frames inside ``[0, t_end)``."""
    n = int(math.floor(t_end * hz + 1e-9))
    times = (np.arange(n) + 0.5) / hz
    idx = np.searchsorted(intervals[:, 0], times, side="right") - 1
    idx = np.clip(idx, 0, len(labels) - 1)
    return [labels[i] for i in idx]


def frame_accuracy(
    ref_frames: Sequence[str], est_frames: Sequence[str], ref_tool: str, est_tool: str, scheme: str
) -> tuple[float, int, list[tuple[str, str]]]:
    """Accuracy over frames where neither side maps to ``ignore``.

    Returns ``(accuracy or NaN, n_valid_frames, valid (ref, est) pairs)``.
    """
    pairs = []
    for r, e in zip(ref_frames, est_frames):
        rc, ec = lm.map_label(r, ref_tool, scheme), lm.map_label(e, est_tool, scheme)
        if rc == lm.IGNORE or ec == lm.IGNORE:
            continue
        pairs.append((rc, ec))
    if not pairs:
        return float("nan"), 0, pairs
    return sum(r == e for r, e in pairs) / len(pairs), len(pairs), pairs


# ---------------------------------------------------------------------------
# Per-track evaluation
# ---------------------------------------------------------------------------


def evaluate_track(
    ref_doc: Mapping[str, Any], est_doc: Mapping[str, Any], tool: str, ref_tool: str = "human"
) -> dict[str, Any]:
    """All metrics for one track. ``tool`` names the estimate's vocabulary."""
    schema.validate(ref_doc)
    schema.validate(est_doc)
    ref_segs = lm.preprocess_segments(list(ref_doc["segments"]), ref_tool)
    est_segs = lm.preprocess_segments(list(est_doc["segments"]), tool)
    row: dict[str, Any] = {"track_id": ref_doc["track_id"]}
    extent = labelled_extent(ref_segs)
    if extent is None or not est_segs:
        row.update({m: float("nan") for m in METRICS})
        row.update(n_frames_coarse=0, n_frames_fine=0, _pairs={})
        row["skip_reason"] = "empty reference" if extent is None else "empty estimate"
        return row
    ref_core, t0, t1 = extent
    t_end = t1 - t0
    ref_int, ref_lab = align_to_span(_shift(ref_core, t0), t_end)
    est_int, est_lab = align_to_span(_shift(est_segs, t0), t_end)
    est_lab = [lab if lab == lm.PAD_LABEL else lm.normalize_label(lab, tool) for lab in est_lab]

    ref_b = mir_eval.util.intervals_to_boundaries(ref_int)
    est_b = mir_eval.util.intervals_to_boundaries(est_int)
    row.update(
        duration=t_end,
        span_start=t0,
        span_end=t1,
        n_ref_segments=len(ref_lab),
        n_est_segments=len(est_lab),
        n_ref_interior_bounds=max(0, len(ref_b) - 2),
        n_est_interior_bounds=max(0, len(est_b) - 2),
        skip_reason="",
    )

    for key, win in WINDOWS.items():
        p, r, f = mir_eval.segment.detection(ref_int, est_int, window=win, trim=False)
        row.update({f"{key}_p": p, f"{key}_r": r, f"{key}_f": f})
        if row["n_ref_interior_bounds"] == 0:
            p = r = f = float("nan")
        else:
            with warnings.catch_warnings():
                # mir_eval warns when the estimate has no interior boundary; it then
                # scores P = R = F = 0, which is the intended convention here.
                warnings.filterwarnings("ignore", message="Estimated intervals are empty")
                p, r, f = mir_eval.segment.detection(ref_int, est_int, window=win, trim=True)
        row.update({f"{key}t_p": p, f"{key}t_r": r, f"{key}t_f": f})
    if row["n_ref_interior_bounds"] == 0:
        row["skip_reason"] = "no interior reference boundary (trimmed HR = NaN)"

    if t_end >= 2 * PAIRWISE_FRAME_S:
        p, r, f = pairwise_ignoring(ref_int, ref_lab, est_int, est_lab, PAIRWISE_FRAME_S)
    else:
        p = r = f = float("nan")
    row.update(pw_p=p, pw_r=r, pw_f=f)

    ref_frames = frame_labels(ref_int, ref_lab, t_end)
    est_frames = frame_labels(est_int, est_lab, t_end)
    row["_pairs"] = {}
    for scheme in ("coarse", "fine"):
        acc, n, pairs = frame_accuracy(ref_frames, est_frames, ref_tool, tool, scheme)
        row[f"acc_{scheme}"] = acc
        row[f"n_frames_{scheme}"] = n
        row["_pairs"][scheme] = pairs
    return row


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def bootstrap_ci(values: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05) -> tuple[float, float]:
    x = np.asarray([v for v in values if not math.isnan(v)], dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def aggregate(rows: Sequence[Mapping[str, Any]], n_boot: int = N_BOOT, seed: int = SEED) -> list[dict[str, Any]]:
    out = []
    for m in METRICS:
        vals = [float(r[m]) for r in rows if not math.isnan(float(r[m]))]
        lo, hi = bootstrap_ci(vals, n_boot, seed)
        out.append(
            {
                "metric": m,
                "n_tracks": len(vals),
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "median": float(np.median(vals)) if vals else float("nan"),
                "ci95_lo": lo,
                "ci95_hi": hi,
            }
        )
    return out


def per_label(rows: Sequence[Mapping[str, Any]], scheme: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Pooled (all valid frames of all tracks) per-class P/R/F and confusion."""
    classes = lm.COARSE_CLASSES if scheme == "coarse" else lm.FINE_CLASSES
    conf = {r: {e: 0 for e in classes} for r in classes}
    for row in rows:
        for r, e in row.get("_pairs", {}).get(scheme, []):
            conf[r][e] += 1
    out = []
    for c in classes:
        tp = conf[c][c]
        n_ref = sum(conf[c].values())
        n_est = sum(conf[r][c] for r in classes)
        p = tp / n_est if n_est else float("nan")
        r = tp / n_ref if n_ref else float("nan")
        f = 2 * p * r / (p + r) if n_est and n_ref and (p + r) > 0 else (0.0 if n_est and n_ref else float("nan"))
        out.append({"scheme": scheme, "class": c, "precision": p, "recall": r, "f": f, "ref_frames": n_ref, "est_frames": n_est})
    return out, conf


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def load_dir(directory: str | Path, expected_tool: str) -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    files = sorted(Path(directory).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no *.json files in {directory}")
    for p in files:
        doc = schema.load(p)
        if doc["tool"] != expected_tool:
            raise ValueError(f"{p}: tool is {doc['tool']!r}, expected {expected_tool!r}")
        if doc["track_id"] in docs:
            raise ValueError(f"duplicate track_id {doc['track_id']!r} in {directory}")
        docs[doc["track_id"]] = doc
    return docs


def _fmt(x: Any, nd: int = 3) -> str:
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (_fmt(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def render_markdown(
    tool: str,
    summary: Sequence[Mapping[str, Any]],
    counts: Mapping[str, Any],
    label_rows: Sequence[Mapping[str, Any]] | None = None,
    confusions: Mapping[str, Mapping[str, Mapping[str, int]]] | None = None,
    n_boot: int = N_BOOT,
) -> str:
    lines = [
        f"# Structure analysis vs human labels: {tool}",
        "",
        f"- Tracks evaluated: {counts['n_eval']} (human: {counts['n_human']}, {tool}: {counts['n_tool']}; "
        f"missing in {tool}: {counts['missing_tool']}, {tool}-only: {counts['missing_human']})",
        f"- Single-segment reference tracks (excluded from trimmed HR): {counts['n_no_interior']}",
        f"- Skipped (all metrics NaN): empty reference {counts.get('n_empty_reference', 0)}, "
        f"empty {tool} estimate {counts.get('n_empty_estimate', 0)}",
        f"- Label map fingerprint: `{lm.fingerprint()}`; mir_eval {mir_eval.__version__}; "
        f"frames {FRAME_HZ:g} Hz; bootstrap {n_boot} resamples, seed {SEED}; edge snap {EDGE_SNAP_S:g} s",
        "",
        "| Metric | P | R | F / Acc | n tracks | median | 95% CI (mean) |",
        "|---|---|---|---|---|---|---|",
    ]
    by = {s["metric"]: s for s in summary}
    for key in list(WINDOWS) + [f"{k}t" for k in WINDOWS] + ["pw"]:
        p, r, f = by[f"{key}_p"], by[f"{key}_r"], by[f"{key}_f"]
        lines.append(
            f"| {METRIC_DESC[key]} | {_fmt(p['mean'])} | {_fmt(r['mean'])} | {_fmt(f['mean'])} | {f['n_tracks']} "
            f"| {_fmt(f['median'])} | [{_fmt(f['ci95_lo'])}, {_fmt(f['ci95_hi'])}] |"
        )
    for key in ("acc_coarse", "acc_fine"):
        s = by[key]
        lines.append(
            f"| {METRIC_DESC[key]} | | | {_fmt(s['mean'])} | {s['n_tracks']} | {_fmt(s['median'])} "
            f"| [{_fmt(s['ci95_lo'])}, {_fmt(s['ci95_hi'])}] |"
        )
    lines += ["", "P/R/F and accuracy are means over tracks; median and CI refer to F (or accuracy)."]
    if label_rows is not None and confusions is not None:
        for scheme in ("coarse", "fine"):
            lines += [
                "",
                f"## Per-class ({scheme}, pooled frames)",
                "",
                "| Class | Precision | Recall | F | ref frames | est frames |",
                "|---|---|---|---|---|---|",
            ]
            for r in (x for x in label_rows if x["scheme"] == scheme):
                lines.append(
                    f"| {r['class']} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['f'])} "
                    f"| {r['ref_frames']} | {r['est_frames']} |"
                )
            conf = confusions[scheme]
            classes = list(conf)
            lines += ["", f"Confusion ({scheme}; rows = human, columns = {tool}):", ""]
            lines.append("| human \\ " + tool + " | " + " | ".join(classes) + " |")
            lines.append("|---" * (len(classes) + 1) + "|")
            for rc in classes:
                lines.append(f"| {rc} | " + " | ".join(str(conf[rc][ec]) for ec in classes) + " |")
    return "\n".join(lines) + "\n"


def run(
    human_dir: str | Path,
    tool_dir: str | Path,
    tool: str,
    out: str | Path,
    per_label_report: bool = False,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    human = load_dir(human_dir, "human")
    est = load_dir(tool_dir, tool)
    common = sorted(set(human) & set(est))
    if not common:
        raise ValueError("no track_id in common between human and tool directories")
    rows = [evaluate_track(human[t], est[t], tool) for t in common]
    summary = aggregate(rows, n_boot)
    counts = {
        "n_eval": len(rows),
        "n_human": len(human),
        "n_tool": len(est),
        "missing_tool": len(set(human) - set(est)),
        "missing_human": len(set(est) - set(human)),
        "n_no_interior": sum(1 for r in rows if r.get("n_ref_interior_bounds", -1) == 0),
        "n_empty_reference": sum(1 for r in rows if r["skip_reason"] == "empty reference"),
        "n_empty_estimate": sum(1 for r in rows if r["skip_reason"] == "empty estimate"),
    }
    label_rows = confusions = None
    if per_label_report:
        label_rows, confusions = [], {}
        for scheme in ("coarse", "fine"):
            lr, conf = per_label(rows, scheme)
            label_rows += lr
            confusions[scheme] = conf

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(tool, summary, counts, label_rows, confusions, n_boot))
    stem = out.with_suffix("")
    track_fields = [
        "track_id", "duration", "span_start", "span_end", "n_ref_segments", "n_est_segments", "n_ref_interior_bounds",
        "n_est_interior_bounds", *METRICS, "n_frames_coarse", "n_frames_fine", "skip_reason",
    ]
    _write_csv(stem.with_suffix(".csv"), rows, track_fields)
    _write_csv(Path(f"{stem}_summary.csv"), summary, ["metric", "n_tracks", "mean", "median", "ci95_lo", "ci95_hi"])
    if label_rows is not None:
        _write_csv(Path(f"{stem}_per_label.csv"), label_rows, ["scheme", "class", "precision", "recall", "f", "ref_frames", "est_frames"])
    return {"rows": rows, "summary": summary, "counts": counts, "per_label": label_rows}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--human-dir", required=True)
    ap.add_argument("--tool-dir", required=True)
    ap.add_argument("--tool", required=True, choices=["allin1", "songformer"])
    ap.add_argument("--out", required=True, help="markdown path, e.g. eval/structure_allin1.md")
    ap.add_argument("--per-label", action="store_true", help="add pooled per-class precision/recall")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    res = run(args.human_dir, args.tool_dir, args.tool, args.out, args.per_label, args.n_boot)
    c = res["counts"]
    log.info("evaluated %d tracks (%d missing in %s); wrote %s", c["n_eval"], c["missing_tool"], args.tool, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
