"""Phase 4 evaluation driver: per-condition text-to-music and section-inpainting metrics.

Layout read (``--eval-root``, default ``eval``)::

    eval/{condition}/inpaint/{track}_sec{i}_{label}_{start}-{end}_{raw,spliced,orig}.wav + .json
    eval/{condition}/gen/{stem}.wav (+ {stem}.json from ``ravi.eval.sa3_infer generate``)

A condition whose ``inpaint/`` (or ``gen/``) holds ``strength{v}/`` subdirectories (a
``sa3_infer --lora-strength`` sweep) expands to one condition per strength, named
``{condition}@strength{v}``. Directories starting with ``.`` or ``_`` are ignored; ``upper``,
``lower`` and ``test_orig`` are reserved.

Inputs besides the layout: ``--test-audio`` (the test originals, ``{track_id}.wav``, for the
lower anchor's donor audio and the ``test_orig`` text-to-music reference), ``--train-dir`` with
``--splits`` (the training corpus = the FAD/KAD reference set and the memorisation set; the
script refuses a reference set that contains a test track), ``--test-captions``
(``{track_id}.txt``, e.g. ``data/arms/B/test``: captions for ``test_orig`` and a fallback prompt
for generated clips without a sidecar, looked up by the clip's stem).

**Inpainting** (one row per condition x region in ``metrics_regions.parquet``). Regions are the
sidecars of ``sa3_infer inpaint`` (``section`` present; continuations are skipped); the region is
``mask_in_context`` of the sidecar (samples of the context-window WAVs), falling back to
``regenerated_region`` and then to ``mask`` minus the context start. The evaluated audio is
``{stem}_spliced.wav`` (``--variant raw`` for the unspliced model output) against
``{stem}_orig.wav`` (the source context). Metrics: ``region_sim_{clap,mert}`` (cosine of the
pooled embeddings of the regenerated vs the original region audio), ``seam_score_{start,end}``,
``seam_delta_{start,end}`` and their mean ``seam_delta`` (:mod:`ravi.eval.seams`, seams at the two
mask edges), ``beat_cv`` (mean of the two seams' IBI CV, whole-context beat tracking),
``beat_cv_orig`` and ``beat_cv_delta = beat_cv - beat_cv_orig``, and ``key_agree`` (1/0, NaN when
gated: the key of the regenerated region vs the key of the original context *outside* the mask,
gated on that context's confidence) with ``key_conf_orig``, ``key_orig``, ``key_gen``.
Two anchor conditions are always added (``--no-anchors`` to skip): ``upper`` = the ``_orig``
context itself (identity: region similarity 1, seam delta 0) and ``lower`` = the original context
with the region replaced by a same-length cut from the middle of a *different* test track
(:func:`ravi.eval.masks.lower_anchor`, spliced with :func:`ravi.eval.masks.splice` and the 50 ms
in-mask crossfades of ``sa3_infer``). The donor is the next track (sorted ids, wrapping) among
the evaluated regions' tracks, read from ``--test-audio`` (or, if missing there, from the donor's
own ``_orig`` context).

**Text-to-music** (``metrics_gen.parquet``, one row per clip): ``clap_text`` (cosine of the clip's
CLAP audio embedding and its prompt's text embedding; prompt from the sidecar's
``prompt_rendered``), and per extractor the memorisation check (max cosine of any of the clip's
windows to any training window, nearest training track, ``memo_flag`` > 0.95). Per condition,
FAD, FAD∞ (without replacement, :func:`ravi.eval.metrics.fad_inf`) and KAD (unbiased, sigma =
median within the reference) of the clips' window embeddings against the training corpus'
window embeddings; the sample size ``n`` of FAD∞ therefore counts (overlapping, 1 s hop) windows,
as fadtk counts frames, not clips. ``test_orig`` (the test originals with their captions) is the
real-audio reference row: its FAD∞/KAD against the corpus is the floor a generator can reach
with real held-out music.

**Outputs** (``--out-dir``, default ``--eval-root``): ``metrics_regions.parquet``,
``metrics_gen.parquet``, ``metrics_summary.csv`` (one row per condition), ``comparisons.csv``
(every pair of conditions on every per-region metric and on ``clap_text`` paired by clip stem,
:func:`ravi.eval.stats.paired_compare`, ``d = a - b``, with ``a`` the non-base condition when
``base`` is involved; ``p_a_better`` / ``p_a_worse`` are the one-sided p-values in the metric's
better/worse direction; ``p_holm`` = Holm over all pairs of the same metric) and
``metrics_meta.json`` (inputs, extractor configurations, versions). Deterministic: sorted inputs,
seeded draws, no timestamps in the tables. ``--limit N`` keeps the first N regions (sorted ids),
generated clips per condition and training files.

Example (``docker/eval/README.md``)::

    python -m ravi.eval.run_eval --eval-root eval --base base \\
        --test-audio prepared/44100 --train-dir prepared/44100 --splits manifests/splits.json \\
        --test-captions data/arms/B/test --cache-dir eval/.emb_cache
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ravi.eval import metrics as M
from ravi.eval import seams as S
from ravi.eval import stats as ST
from ravi.eval.masks import DEFAULT_XFADE_S, lower_anchor, seconds_to_samples, splice

RESERVED = ("upper", "lower", "test_orig")
DEFAULT_EXTRACTORS = ("clap", "mert")
DEFAULT_BASE = "base"

# metric -> +1 if higher is better, -1 if lower is better
REGION_METRICS: dict[str, int] = {
    "region_sim_clap": +1,
    "region_sim_mert": +1,
    "seam_delta": -1,
    "beat_cv": -1,
    "beat_cv_delta": -1,
    "key_agree": +1,
}
GEN_METRICS: dict[str, int] = {"clap_text": +1}


# --------------------------------------------------------------------------- discovery


@dataclass
class Region:
    region_id: str  # sidecar stem
    track_id: str
    section_index: int | None
    label: str | None
    m0: int  # mask start in context samples
    m1: int
    mask_start_s: float | None  # track seconds
    mask_end_s: float | None
    context_start_sample: int | None
    sidecar: Path
    files: dict[str, Path] = field(default_factory=dict)


@dataclass
class Condition:
    name: str
    inpaint_dir: Path | None
    gen_dir: Path | None


def _subconditions(name: str, d: Path | None) -> dict[str, Path]:
    if d is None or not d.is_dir():
        return {}
    subs = sorted(p for p in d.iterdir() if p.is_dir() and p.name.startswith("strength"))
    if subs:
        return {f"{name}@{p.name}": p for p in subs}
    return {name: d}


def discover_conditions(root: Path) -> list[Condition]:
    found: dict[str, Condition] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if d.name.startswith((".", "_")):
            continue
        if d.name in RESERVED:
            raise SystemExit(f"{d}: condition name {d.name!r} is reserved for anchors/references")
        inp = _subconditions(d.name, d / "inpaint")
        gen = _subconditions(d.name, d / "gen")
        for name in sorted(set(inp) | set(gen)):
            found[name] = Condition(name, inp.get(name), gen.get(name))
    return list(found.values())


def _first(d: dict, *keys: str) -> Any:
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return None
    return d


def _mask_in_context(meta: dict, sr: int) -> tuple[int, int]:
    mic = meta.get("mask_in_context")
    if isinstance(mic, dict) and "start_sample" in mic and "end_sample" in mic:
        return int(mic["start_sample"]), int(mic["end_sample"])
    rr = meta.get("regenerated_region")
    if isinstance(rr, dict):
        if "start_sample" in rr and "end_sample" in rr:
            return int(rr["start_sample"]), int(rr["end_sample"])
        if "start_s" in rr and "end_s" in rr:
            return seconds_to_samples(rr["start_s"], sr), seconds_to_samples(rr["end_s"], sr)
    mask, ctx = meta.get("mask"), meta.get("context") or {}
    if isinstance(mask, dict) and "start_s" in mask and "end_s" in mask:
        c0 = float(ctx.get("start_s", 0.0))
        return seconds_to_samples(float(mask["start_s"]) - c0, sr), seconds_to_samples(float(mask["end_s"]) - c0, sr)
    raise ValueError("sidecar has no mask_in_context / regenerated_region / mask")


def _wav_info(path: Path) -> tuple[int, int]:
    import soundfile as sf

    info = sf.info(str(path))
    return int(info.samplerate), int(info.frames)


def read_regions(inpaint_dir: Path, variant: str) -> dict[str, Region]:
    """Inpainting sidecars of one condition, keyed by stem."""
    out: dict[str, Region] = {}
    for js in sorted(inpaint_dir.glob("*.json")):
        try:
            meta = json.loads(js.read_text())
        except json.JSONDecodeError as e:
            raise SystemExit(f"{js}: bad JSON ({e})") from None
        if not isinstance(meta, dict) or "section" not in meta or meta.get("command") not in (None, "inpaint"):
            continue
        stem = js.stem
        files = {k: js.with_name(f"{stem}_{k}.wav") for k in ("raw", "spliced", "orig")}
        gen = files[variant]
        if not gen.exists():
            raise SystemExit(f"{js}: missing {gen.name}")
        sr, n = _wav_info(gen)
        m0, m1 = _mask_in_context(meta, sr)
        if not 0 <= m0 < m1 <= n:
            raise SystemExit(f"{js}: mask [{m0}, {m1}) outside the {n}-sample context")
        sec = meta.get("section") or {}
        out[stem] = Region(
            region_id=stem,
            track_id=str(meta.get("track_id") or re.sub(r"_sec\d+_.*$", "", stem)),
            section_index=sec.get("index"),
            label=sec.get("label"),
            m0=m0,
            m1=m1,
            mask_start_s=_first(meta, "mask", "start_s"),
            mask_end_s=_first(meta, "mask", "end_s"),
            context_start_sample=_first(meta, "context", "start_sample"),
            sidecar=js,
            files={k: p for k, p in files.items() if p.exists()},
        )
    return out


def read_gen(gen_dir: Path, captions_dir: Path | None) -> list[dict[str, Any]]:
    """Generated clips of one condition with their prompts (sorted by stem)."""
    from ravi.eval.sa3_infer import render_prompt

    clips = []
    for wav in sorted(gen_dir.glob("*.wav")):
        meta_path = wav.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        prompt = meta.get("prompt_rendered") or (render_prompt(meta["prompt"]) if meta.get("prompt") else None)
        if prompt is None and captions_dir is not None and (captions_dir / f"{wav.stem}.txt").exists():
            prompt = render_prompt((captions_dir / f"{wav.stem}.txt").read_text(encoding="utf-8"))
        clips.append({"stem": wav.stem, "path": wav, "prompt": prompt, "seed": meta.get("seed")})
    return clips


# --------------------------------------------------------------------------- audio


def load(path: Path) -> tuple[np.ndarray, int]:
    from ravi.eval.sa3_infer import load_audio

    return load_audio(path)


def match_rate(audio: np.ndarray, sr: int, target_sr: int, channels: int) -> np.ndarray:
    from ravi.eval.sa3_infer import to_model_audio

    a, _ = to_model_audio(audio, sr, target_sr, channels)
    return a


# --------------------------------------------------------------------------- region metrics


class OrigCache:
    """Per-region analysis of the original context, shared by all conditions."""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, Any]] = {}


def region_row(
    cond: str, reg: Region, gen_ctx: np.ndarray, orig_ctx: np.ndarray, sr: int,
    extractors: dict[str, Any], cache: OrigCache, args: argparse.Namespace,
) -> dict[str, Any]:
    if gen_ctx.shape != orig_ctx.shape:
        raise SystemExit(f"{cond}/{reg.region_id}: generated context {gen_ctx.shape} != original {orig_ctx.shape}")
    m0, m1 = reg.m0, reg.m1
    seams_t = [m0 / sr, m1 / sr]
    oc = cache.data.setdefault(reg.region_id, {})
    if "novelty" not in oc:
        oc["novelty"] = S.novelty_curve(orig_ctx, sr, args.kernel_s)
        oc["beats"] = S.beat_times(orig_ctx, sr, args.tempo)
        outside = np.concatenate([orig_ctx[:m0], orig_ctx[m1:]])
        oc["key"] = S.estimate_key(outside, sr) if outside.shape[0] > sr else S.KeyEstimate(None, None, None, math.nan, math.nan, math.nan)
        oc["outside"] = outside
    row: dict[str, Any] = {
        "condition": cond,
        "region_id": reg.region_id,
        "track_id": reg.track_id,
        "section_index": reg.section_index,
        "label": reg.label,
        "mask_start_s": reg.mask_start_s,
        "mask_end_s": reg.mask_end_s,
        "mask_in_context_start_s": m0 / sr,
        "mask_in_context_end_s": m1 / sr,
        "region_s": (m1 - m0) / sr,
        "sr": sr,
    }
    gen_region, orig_region = gen_ctx[m0:m1], orig_ctx[m0:m1]
    for name, ex in extractors.items():
        e = ex.embed([gen_region, orig_region], sr=sr)
        row[f"region_sim_{name}"] = float(M.region_similarity(e[:1], e[1:])[0])
    g_nov = S.novelty_curve(gen_ctx, sr, args.kernel_s)
    gs = S.seam_score(gen_ctx, sr, seams_t, args.seam_window_s, args.seam_tol_s, novelty=g_nov)
    os_ = S.seam_score(orig_ctx, sr, seams_t, args.seam_window_s, args.seam_tol_s, novelty=oc["novelty"])
    for i, side in enumerate(("start", "end")):
        row[f"seam_score_{side}"] = float(gs[i])
        row[f"seam_score_orig_{side}"] = float(os_[i])
        row[f"seam_delta_{side}"] = float(gs[i] - os_[i])
    row["seam_delta"] = float(np.nanmean(gs - os_)) if np.isfinite(gs - os_).any() else math.nan
    g_beats = S.beat_times(gen_ctx, sr, args.tempo)
    gcv = S.beat_regularity(gen_ctx, sr, seams_t, args.beat_window_s, beats=g_beats)
    ocv = S.beat_regularity(orig_ctx, sr, seams_t, args.beat_window_s, beats=oc["beats"])
    for i, side in enumerate(("start", "end")):
        row[f"beat_cv_{side}"] = float(gcv[i])
    row["beat_cv"] = float(np.nanmean(gcv)) if np.isfinite(gcv).any() else math.nan
    row["beat_cv_orig"] = float(np.nanmean(ocv)) if np.isfinite(ocv).any() else math.nan
    row["beat_cv_delta"] = row["beat_cv"] - row["beat_cv_orig"]
    agree, conf = S.key_agreement(gen_region, oc["outside"], sr, args.key_gate, context_key=oc["key"])
    row["key_agree"] = math.nan if agree is None else float(agree)
    row["key_conf_orig"] = float(conf)
    row["key_orig"] = oc["key"].key
    row["key_gen"] = S.estimate_key(gen_region, sr).key if agree is not None else None
    return row


def lower_anchor_ctx(reg: Region, orig_ctx: np.ndarray, sr: int, donor: Region,
                     test_audio: Path | None) -> tuple[np.ndarray, str]:
    """The original context with the region replaced by a cut from the donor track."""
    src = None
    if test_audio is not None:
        p = test_audio / f"{donor.track_id}.wav"
        if p.exists():
            a, dsr = load(p)
            src, how = match_rate(a, dsr, sr, orig_ctx.shape[1]), f"test-audio:{p.name}"
    if src is None:
        if "orig" not in donor.files:
            raise SystemExit(f"lower anchor: no audio for donor track {donor.track_id!r}")
        a, dsr = load(donor.files["orig"])
        src, how = match_rate(a, dsr, sr, orig_ctx.shape[1]), f"orig-context:{donor.files['orig'].name}"
    fill = lower_anchor(src, reg.m1 - reg.m0)
    if fill.shape[1] != orig_ctx.shape[1]:
        fill = np.repeat(fill[:, :1], orig_ctx.shape[1], axis=1)
    return splice(orig_ctx, fill.astype(orig_ctx.dtype), reg.m0, reg.m1, seconds_to_samples(DEFAULT_XFADE_S, sr)), how


# --------------------------------------------------------------------------- text-to-music


def t2m_condition(
    cond: str, clips: list[dict[str, Any]], extractors: dict[str, Any], ref: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [{"condition": cond, "stem": c["stem"], "prompt": c["prompt"], "seed": c.get("seed"),
             "file": str(c["path"])} for c in clips]
    summary: dict[str, Any] = {"n_gen": len(clips)}
    if not clips:
        return rows, summary
    paths = [c["path"] for c in clips]
    for name, ex in extractors.items():
        chunks = ex.embed_chunks(paths)
        pooled = np.stack([ex.pool(c) for c in chunks])
        if name == "clap":
            have = [i for i, c in enumerate(clips) if c["prompt"]]
            if have:
                te = ex.embed_text([clips[i]["prompt"] for i in have])
                sc = M.clap_text_audio_score(te, pooled[have])
                for j, i in enumerate(have):
                    rows[i]["clap_text"] = float(sc[j])
            for r in rows:
                r.setdefault("clap_text", math.nan)
        gen_rows = np.concatenate(chunks)
        owner = np.concatenate([np.full(c.shape[0], i) for i, c in enumerate(chunks)])
        if name in ref:
            r = ref[name]
            memo = M.memorisation_check(gen_rows, r["rows"], args.memo_thresh)
            for i in range(len(clips)):
                sel = np.flatnonzero(owner == i)
                k = sel[int(np.argmax(memo.max_cos[sel]))]
                rows[i][f"memo_max_{name}"] = float(memo.max_cos[k])
                rows[i][f"memo_track_{name}"] = r["owner_ids"][int(memo.nearest[k])]
                rows[i][f"memo_flag_{name}"] = bool(memo.max_cos[k] > args.memo_thresh)
            summary[f"memo_max_{name}"] = float(np.max(memo.max_cos))
            summary[f"memo_flagged_{name}"] = int(sum(rows[i][f"memo_flag_{name}"] for i in range(len(clips))))
            summary[f"n_windows_{name}"] = int(gen_rows.shape[0])
            summary[f"fad_{name}"] = M.fad(r["stats"], gen_rows) if gen_rows.shape[0] >= 2 else math.nan
            if gen_rows.shape[0] >= 4:
                fi = M.fad_inf(r["stats"], gen_rows, replace=False, seed=args.seed)
                summary[f"fad_inf_{name}"], summary[f"fad_inf_slope_{name}"], summary[f"fad_inf_r2_{name}"] = fi.score, fi.slope, fi.r2
            else:
                summary[f"fad_inf_{name}"] = math.nan
            summary[f"kad_{name}"] = M.kad(r["kad"], gen_rows) if gen_rows.shape[0] >= 2 else math.nan
    if "clap_text" in rows[0]:
        vals = np.array([r["clap_text"] for r in rows], dtype=float)
        summary["clap_text_mean"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else math.nan
        summary["clap_text_median"] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else math.nan
    return rows, summary


def build_reference(train_paths: list[Path], train_ids: list[str], extractors: dict[str, Any],
                    args: argparse.Namespace) -> dict[str, Any]:
    ref: dict[str, Any] = {}
    if not train_paths:
        return ref
    for name, ex in extractors.items():
        chunks = ex.embed_chunks(train_paths)
        rows = np.concatenate(chunks).astype(np.float64)
        owner_ids = [tid for tid, c in zip(train_ids, chunks) for _ in range(c.shape[0])]
        ref[name] = {
            "rows": rows,
            "owner_ids": owner_ids,
            "stats": M.gaussian_stats(rows),
            "kad": M.kad_reference(rows, seed=args.seed),
            "n_files": len(train_paths),
        }
    return ref


# --------------------------------------------------------------------------- comparisons


def compare_all(order: list[str], table, key: str, metrics: dict[str, int], family: str, base: str,
                args: argparse.Namespace) -> list[dict[str, Any]]:

    out: list[dict[str, Any]] = []
    if table is None or len(table) == 0:
        return out
    present = [c for c in order if c in set(table["condition"])]
    for metric, direction in metrics.items():
        if metric not in table.columns:
            continue
        wide = table.pivot(index=key, columns="condition", values=metric).astype(float)
        rows = []
        for i, a in enumerate(present):
            for b in present[i + 1 :]:
                ca, cb = (b, a) if a == base else (a, b)
                if ca not in wide.columns or cb not in wide.columns:
                    continue
                r = ST.paired_compare(wide[ca].to_numpy(float), wide[cb].to_numpy(float), n_boot=args.n_boot, seed=args.seed)
                better, worse = ("p_greater", "p_less") if direction > 0 else ("p_less", "p_greater")
                rows.append({"family": family, "metric": metric, "higher_is_better": direction > 0,
                             "cond_a": ca, "cond_b": cb, "vs_base": base in (ca, cb), **r,
                             "p_a_better": r[better], "p_a_worse": r[worse]})
        adj = ST.holm([r["p_two_sided"] for r in rows])
        for r, p in zip(rows, adj):
            r["p_holm"] = float(p)
        out += rows
    return out


# --------------------------------------------------------------------------- main


def summarise_regions(df, order: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if df is None or len(df) == 0:
        return out
    cols = list(REGION_METRICS) + ["seam_score_start", "seam_score_end", "beat_cv_orig"]
    for cond, g in df.groupby("condition", sort=False):
        s: dict[str, Any] = {"n_regions": int(len(g))}
        for c in cols:
            if c not in g.columns:
                continue
            v = g[c].to_numpy(float)
            ok = np.isfinite(v)
            s[f"{c}_n"] = int(ok.sum())
            s[f"{c}_mean"] = float(v[ok].mean()) if ok.any() else math.nan
            s[f"{c}_median"] = float(np.median(v[ok])) if ok.any() else math.nan
        out[cond] = s
    return out


def resolve_train(args: argparse.Namespace) -> tuple[list[Path], list[str], list[str]]:
    if args.train_dir is None:
        return [], [], []
    tdir = Path(args.train_dir)
    test_ids: list[str] = []
    if args.splits:
        sp = json.loads(Path(args.splits).read_text())
        ids = list(sp["train"])
        test_ids = list(sp.get("test", []))
        leak = sorted(set(ids) & (set(test_ids) | set(sp.get("val", []))))
        if leak:
            raise SystemExit(f"splits: {len(leak)} train ids also in val/test, e.g. {leak[0]!r}")
        paths = [tdir / f"{i}.wav" for i in ids]
        missing = [p for p in paths if not p.exists()]
        if missing and not args.limit:
            raise SystemExit(f"--train-dir: {len(missing)} of {len(paths)} train WAVs missing, e.g. {missing[0]}")
        pairs = [(p, i) for p, i in zip(paths, ids) if p.exists()]
    else:
        pairs = [(p, p.stem) for p in sorted(tdir.glob("*.wav"))]
    if args.limit:
        pairs = pairs[: args.limit]
    return [p for p, _ in pairs], [i for _, i in pairs], test_ids


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ravi.eval.run_eval", description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval-root", default="eval")
    ap.add_argument("--out-dir", default=None, help="default: --eval-root")
    ap.add_argument("--base", default=DEFAULT_BASE, help="the no-LoRA control condition")
    ap.add_argument("--conditions", default=None, help="comma list (default: all discovered)")
    ap.add_argument("--test-audio", default=None, help="test originals {track_id}.wav")
    ap.add_argument("--train-dir", default=None, help="training corpus WAVs {track_id}.wav (FAD/KAD reference)")
    ap.add_argument("--splits", default=None, help="manifests/splits.json: selects the train ids, guards leakage")
    ap.add_argument("--test-captions", default=None, help="{track_id}.txt captions for the test originals")
    ap.add_argument("--variant", choices=("spliced", "raw"), default="spliced")
    ap.add_argument("--extractors", default=",".join(DEFAULT_EXTRACTORS))
    ap.add_argument("--cache-dir", default=None, help="embedding cache (default: {eval-root}/.emb_cache)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--clap-ckpt", default=None, help="local music_audioset_epoch_15_esc_90.14.pt (default: HF hub)")
    ap.add_argument("--mert-layer", type=int, default=12)
    ap.add_argument("--no-anchors", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N regions / clips / train files")
    ap.add_argument("--kernel-s", type=float, default=S.DEFAULT_KERNEL_S)
    ap.add_argument("--seam-window-s", type=float, default=1.0)
    ap.add_argument("--seam-tol-s", type=float, default=0.3)
    ap.add_argument("--beat-window-s", type=float, default=4.0)
    ap.add_argument("--tempo", choices=("local", "global"), default="local")
    ap.add_argument("--key-gate", type=float, default=S.KEY_CONF_GATE)
    ap.add_argument("--memo-thresh", type=float, default=0.95)
    ap.add_argument("--n-boot", type=int, default=ST.DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=M.DEFAULT_SEED)
    return ap


def default_extractor_factory(name: str, args: argparse.Namespace):
    from ravi.eval import embed as E

    kw: dict[str, Any] = {"cache_dir": args.cache_dir, "device": args.device}
    if name == "clap":
        kw["ckpt"] = args.clap_ckpt
    elif name == "mert":
        kw["layer"] = args.mert_layer
    return E.get_extractor(name, **kw)


def _versions() -> dict[str, str | None]:
    import importlib

    out = {}
    for m in ("numpy", "scipy", "librosa", "pandas", "soundfile", "torch", "torchaudio", "transformers", "laion_clap"):
        try:
            out[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception:  # noqa: BLE001 - optional in the test env
            out[m] = None
    return out


def main(argv: Sequence[str] | None = None,
         extractor_factory: Callable[[str, argparse.Namespace], Any] | None = None) -> int:
    import pandas as pd

    args = build_parser().parse_args(argv)
    root = Path(args.eval_root)
    if not root.is_dir():
        raise SystemExit(f"--eval-root {root}: not a directory")
    out_dir = Path(args.out_dir) if args.out_dir else root
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cache_dir is None:
        args.cache_dir = str(root / ".emb_cache")
    factory = extractor_factory or default_extractor_factory
    names = [n for n in args.extractors.split(",") if n]
    extractors = {n: factory(n, args) for n in names}
    test_audio = Path(args.test_audio) if args.test_audio else None
    captions = Path(args.test_captions) if args.test_captions else None

    conds = discover_conditions(root)
    if args.conditions:
        want = [c.strip() for c in args.conditions.split(",") if c.strip()]
        unknown = sorted(set(want) - {c.name for c in conds})
        if unknown:
            raise SystemExit(f"--conditions: not found under {root}: {unknown}")
        conds = [c for c in conds if c.name in want]
    if not conds:
        raise SystemExit(f"no conditions under {root} (expected {{condition}}/inpaint or {{condition}}/gen)")
    names_order = [c.name for c in conds]
    if args.base in names_order:
        names_order = [args.base] + [n for n in names_order if n != args.base]
    else:
        print(f"[run_eval] WARNING: base condition {args.base!r} not found; comparisons have no base", flush=True)

    # ---- inpainting
    regions_by_cond = {c.name: read_regions(c.inpaint_dir, args.variant) for c in conds if c.inpaint_dir}
    union: dict[str, Region] = {}
    for name in names_order:
        for rid, reg in regions_by_cond.get(name, {}).items():
            union.setdefault(rid, reg)
    region_ids = sorted(union)
    if args.limit:
        region_ids = region_ids[: args.limit]
    for rid in region_ids:  # all conditions must agree on the region geometry
        for name, regs in regions_by_cond.items():
            if rid in regs and (regs[rid].m0, regs[rid].m1) != (union[rid].m0, union[rid].m1):
                raise SystemExit(f"{name}/{rid}: mask differs from {union[rid].sidecar}")
    cache = OrigCache()
    region_rows: list[dict[str, Any]] = []
    anchor_src: dict[str, str] = {}
    tracks = sorted({union[r].track_id for r in region_ids})
    first_by_track = {}
    for rid in region_ids:
        first_by_track.setdefault(union[rid].track_id, union[rid])
    for rid in region_ids:
        reg = union[rid]
        if "orig" not in reg.files:
            raise SystemExit(f"{reg.sidecar}: missing {rid}_orig.wav (the original context)")
        orig, sr = load(reg.files["orig"])
        for name in names_order:
            r = regions_by_cond.get(name, {}).get(rid)
            if r is None:
                continue
            gen, gsr = load(r.files[args.variant])
            if gsr != sr:
                raise SystemExit(f"{name}/{rid}: {gsr} Hz vs original context {sr} Hz")
            region_rows.append(region_row(name, r, gen, orig, sr, extractors, cache, args))
        if not args.no_anchors:
            region_rows.append(region_row("upper", reg, orig.copy(), orig, sr, extractors, cache, args))
            if len(tracks) >= 2:
                donor = first_by_track[tracks[(tracks.index(reg.track_id) + 1) % len(tracks)]]
                low, how = lower_anchor_ctx(reg, orig, sr, donor, test_audio)
                anchor_src[rid] = f"{donor.track_id} ({how})"
                row = region_row("lower", reg, low, orig, sr, extractors, cache, args)
                row["lower_donor"] = anchor_src[rid]
                region_rows.append(row)
        print(f"[run_eval] region {rid}: done", flush=True)
    regions_df = pd.DataFrame(region_rows)
    order = names_order + ([] if args.no_anchors else ["upper", "lower"])

    # ---- text-to-music
    train_paths, train_ids, test_ids = resolve_train(args)
    gen_by_cond = {c.name: read_gen(c.gen_dir, captions) for c in conds if c.gen_dir}
    if args.limit:
        gen_by_cond = {k: v[: args.limit] for k, v in gen_by_cond.items()}
    ref = build_reference(train_paths, train_ids, extractors, args) if gen_by_cond or test_audio else {}
    gen_rows: list[dict[str, Any]] = []
    gen_summary: dict[str, dict[str, Any]] = {}
    for name in names_order:
        if name in gen_by_cond:
            rows, summ = t2m_condition(name, gen_by_cond[name], extractors, ref, args)
            gen_rows += rows
            gen_summary[name] = summ
    if test_audio is not None and captions is not None:
        from ravi.eval.sa3_infer import render_prompt

        ids = sorted(p.stem for p in captions.glob("*.txt") if (test_audio / f"{p.stem}.wav").exists())
        if test_ids:
            stray = sorted(set(ids) - set(test_ids))
            if stray:
                raise SystemExit(f"--test-captions: {len(stray)} tracks are not in the test split, e.g. {stray[0]!r}")
        if set(ids) & set(train_ids):
            raise SystemExit("test originals overlap the FAD reference set")
        if args.limit:
            ids = ids[: args.limit]
        clips = [{"stem": i, "path": test_audio / f"{i}.wav",
                  "prompt": render_prompt((captions / f"{i}.txt").read_text(encoding="utf-8"))} for i in ids]
        if clips:
            rows, summ = t2m_condition("test_orig", clips, extractors, ref, args)
            gen_rows += rows
            gen_summary["test_orig"] = summ
            order.append("test_orig")
    gen_df = pd.DataFrame(gen_rows)

    # ---- outputs
    regions_df.to_parquet(out_dir / "metrics_regions.parquet", index=False)
    gen_df.to_parquet(out_dir / "metrics_gen.parquet", index=False)
    reg_summary = summarise_regions(regions_df, order)
    summary_rows = []
    for name in order:
        if name not in reg_summary and name not in gen_summary:
            continue
        summary_rows.append({"condition": name, "is_base": name == args.base,
                             "is_anchor": name in ("upper", "lower"),
                             **reg_summary.get(name, {}), **gen_summary.get(name, {})})
    pd.DataFrame(summary_rows).to_csv(out_dir / "metrics_summary.csv", index=False)
    comps = compare_all(order, regions_df if len(regions_df) else None, "region_id", REGION_METRICS, "inpaint", args.base, args)
    gen_cmp_df = gen_df[gen_df["condition"] != "test_orig"] if len(gen_df) else None
    comps += compare_all(order, gen_cmp_df, "stem", GEN_METRICS, "t2m", args.base, args)
    pd.DataFrame(comps).to_csv(out_dir / "comparisons.csv", index=False)
    meta = {
        "tool": "ravi.eval.run_eval",
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "conditions": order,
        "base": args.base,
        "n_regions": len(region_ids),
        "variant": args.variant,
        "extractors": {n: (ex.config() if hasattr(ex, "config") else {}) for n, ex in extractors.items()},
        "reference": {n: {"n_files": r["n_files"], "n_windows": int(r["rows"].shape[0]),
                          "kad_bandwidth": r["kad"].bandwidth} for n, r in ref.items()},
        "lower_anchor_donors": anchor_src,
        "settings": {k: getattr(args, k) for k in ("kernel_s", "seam_window_s", "seam_tol_s", "beat_window_s",
                                                   "tempo", "key_gate", "memo_thresh", "n_boot", "seed", "limit")},
        "fad_inf": {"replace": False, "n_steps": 25, "min_n": "min(500, N // 2)"},
        "kad": {"estimator": "unbiased", "kernel": "rbf", "bandwidth": "median pairwise distance within the reference",
                "scale": M.KAD_SCALE},
        "versions": _versions(),
    }
    (out_dir / "metrics_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"[run_eval] wrote {out_dir}/metrics_regions.parquet ({len(regions_df)} rows), metrics_gen.parquet "
          f"({len(gen_df)} rows), metrics_summary.csv, comparisons.csv ({len(comps)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
