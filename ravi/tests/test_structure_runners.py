"""Batch driver for the structure tools: selection, skipping, failure logging.

The real tools need a GPU image; here a fake ``analyze`` stands in. The runner
modules are imported too, to check they stay importable without torch/allin1
and that their adapters behave (allin1 path matching, SongFormer per-track
errors)."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from ravi.structure import batch, run_allin1, run_songformer, schema

IDS = ["0001_copilot.mp3 Agent X NS", "0002_a", "0003_b", "0004_c", "0005_d"]


def _segments(dur: float = 30.0) -> list[dict]:
    return [{"start": 0.0, "end": dur / 2, "label": "Verse"}, {"start": dur / 2, "end": dur, "label": "chorus"}]


@pytest.fixture
def corpus(tmp_path: Path):
    """Manifest + splits + empty prepared WAV placeholders for IDS."""
    mp3_dir = tmp_path / "mp3"
    mp3_dir.mkdir()
    df = pd.DataFrame(
        {
            "track_id": IDS,
            "audio_filename": [f"{t}.mp3" for t in IDS],
            "audio_path": [f"/nonexistent/{t}.mp3" for t in IDS],
            "duration_s": [30.0, 31.0, 32.0, 33.0, 34.0],
        }
    )
    manifest = tmp_path / "tracks.parquet"
    df.to_parquet(manifest, index=False)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": IDS[:3], "val": [IDS[3]], "test": [IDS[4]], "seed": 1}))
    prepared = tmp_path / "prepared"
    (prepared / "44100").mkdir(parents=True)
    for t in IDS:
        (prepared / "44100" / f"{t}.wav").touch()
        (mp3_dir / f"{t}.mp3").touch()
    return types.SimpleNamespace(root=tmp_path, manifest=manifest, splits=splits, prepared=prepared, mp3=mp3_dir)


def _tracks(c, **kw):
    return batch.load_tracks(c.manifest, prepared_root=c.prepared, splits_path=c.splits, **kw)


def fake_convert(raw, track, duration):
    return schema.from_songformer(raw, track.track_id, duration=duration)


class FakeTool:
    """Returns two segments per track; ``fail`` ids raise (whole call) or come back as an
    Exception element (``soft_fail``)."""

    def __init__(self, fail=(), soft_fail=(), bad_output=()):
        self.fail, self.soft_fail, self.bad_output = set(fail), set(soft_fail), set(bad_output)
        self.calls: list[list[str]] = []

    def __call__(self, tracks):
        ids = [t.track_id for t in tracks]
        self.calls.append(ids)
        if self.fail & set(ids):
            raise RuntimeError(f"boom in {sorted(self.fail & set(ids))}")
        out = []
        for t in tracks:
            if t.track_id in self.soft_fail:
                out.append(ValueError("soft"))
            elif t.track_id in self.bad_output:
                out.append([{"start": 5.0, "end": 1.0, "label": "verse"}])  # end < start
            else:
                out.append(_segments(t.duration_s))
        return out


def _run(c, tool_fn, tracks=None, **kw):
    kw.setdefault("tool", "songformer")
    kw.setdefault("out_dir", c.root / "out" / kw["tool"])
    kw.setdefault("convert", fake_convert)
    kw.setdefault("duration_fn", lambda t: t.duration_s)
    return batch.run(tracks if tracks is not None else _tracks(c), analyze=tool_fn, **kw)


def _failures(out_dir: Path) -> list[dict]:
    p = batch.failures_path(out_dir)
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_load_tracks_prepared_paths_and_order(corpus):
    tr = _tracks(corpus)
    assert [t.track_id for t in tr] == IDS
    assert tr[0].audio_path == corpus.prepared / "44100" / f"{IDS[0]}.wav"
    assert tr[1].duration_s == 31.0


def test_split_filter_union_and_limit(corpus):
    assert [t.track_id for t in _tracks(corpus, split=["test"])] == [IDS[4]]
    assert [t.track_id for t in _tracks(corpus, split=["val", "test"])] == IDS[3:]
    assert [t.track_id for t in _tracks(corpus, split=["train"], limit=2)] == IDS[:2]
    assert [t.track_id for t in _tracks(corpus, track_ids=[IDS[2]])] == [IDS[2]]
    with pytest.raises(ValueError, match="not in manifest"):
        _tracks(corpus, track_ids=["nope"])


def test_original_source_with_audio_root_remap(corpus):
    tr = _tracks(corpus, source="original", audio_root=corpus.mp3)
    assert tr[0].audio_path == corpus.mp3 / f"{IDS[0]}.mp3"
    tr = _tracks(corpus, source="original")
    assert tr[0].audio_path == Path(f"/nonexistent/{IDS[0]}.mp3")


def test_cli_args_round_trip(corpus):
    import argparse

    ap = argparse.ArgumentParser()
    batch.add_common_args(ap)
    args = ap.parse_args(["--manifest", str(corpus.manifest), "--splits", str(corpus.splits),
                          "--prepared-root", str(corpus.prepared), "--split", "train", "--limit", "1"])
    assert [t.track_id for t in batch.tracks_from_args(args)] == [IDS[0]]


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def test_writes_schema_docs_with_timing_meta_and_raw(corpus):
    tool = FakeTool()
    s = _run(corpus, tool, meta={"tool_version": "x"}, batch_size=2)
    out = corpus.root / "out" / "songformer"
    assert (s.written, s.failed, s.skipped) == (5, 0, 0)
    assert tool.calls == [IDS[:2], IDS[2:4], IDS[4:]]
    doc = schema.load(batch.output_path(out, IDS[0]))
    assert doc["tool"] == "songformer" and doc["track_id"] == IDS[0]
    assert doc["segments"][0]["label"] == "verse"  # converter lower-cases
    assert doc["duration"] == 30.0
    assert doc["timing"]["batch_size"] == 2 and doc["timing"]["wall_s"] >= 0
    assert doc["meta"]["tool_version"] == "x" and doc["meta"]["run_id"] == s.run_id
    assert doc["meta"]["input_path"].endswith(f"{IDS[0]}.wav")
    assert json.loads(batch.raw_path(out, IDS[0]).read_text()) == _segments(30.0)
    # eval reads only top-level *.json: exactly the 5 docs, no temp files left behind
    assert sorted(p.stem for p in out.glob("*.json")) == sorted(IDS)
    assert not list(out.rglob("*.tmp"))
    assert not batch.failures_path(out).exists()


def test_skips_existing_outputs_and_overwrite(corpus):
    _run(corpus, FakeTool(), batch_size=10)
    tool = FakeTool()
    s = _run(corpus, tool, batch_size=10)
    assert (s.skipped, s.written) == (5, 0) and tool.calls == []
    # remove one output -> only that one reruns
    batch.output_path(corpus.root / "out" / "songformer", IDS[3]).unlink()
    s = _run(corpus, tool, batch_size=10)
    assert tool.calls == [[IDS[3]]] and (s.skipped, s.written) == (4, 1)
    s = _run(corpus, FakeTool(), overwrite=True)
    assert (s.skipped, s.written) == (0, 5)


def test_batch_failure_falls_back_to_single_tracks_and_continues(corpus):
    tool = FakeTool(fail={IDS[1]})
    s = _run(corpus, tool, batch_size=3)
    out = corpus.root / "out" / "songformer"
    assert s.written == 4 and s.failed == 1 and s.failed_ids == [IDS[1]]
    # chunk 1 failed as a whole, then retried one by one; chunk 2 untouched
    assert tool.calls == [IDS[:3], [IDS[0]], [IDS[1]], [IDS[2]], IDS[3:]]
    assert not batch.output_path(out, IDS[1]).exists()
    (rec,) = _failures(out)
    assert rec["track_id"] == IDS[1] and rec["stage"] == "analyze" and rec["tool"] == "songformer"
    assert "RuntimeError: boom" in rec["error"] and "Traceback" in rec["traceback"]
    assert rec["run_id"] == s.run_id
    # rerun retries only the failure; the log is append-only
    tool2 = FakeTool(fail={IDS[1]})
    _run(corpus, tool2, batch_size=3)
    assert tool2.calls == [[IDS[1]]]
    assert len(_failures(out)) == 2


def test_soft_failure_bad_output_and_missing_input(corpus):
    (corpus.prepared / "44100" / f"{IDS[4]}.wav").unlink()
    tool = FakeTool(soft_fail={IDS[0]}, bad_output={IDS[2]})
    s = _run(corpus, tool, batch_size=5)
    out = corpus.root / "out" / "songformer"
    assert s.written == 2 and sorted(s.failed_ids) == sorted([IDS[0], IDS[2], IDS[4]])
    stages = {r["track_id"]: r["stage"] for r in _failures(out)}
    assert stages == {IDS[4]: "input", IDS[0]: "analyze", IDS[2]: "convert"}
    assert tool.calls == [IDS[:4]]  # missing input never reaches the tool
    # the raw output of a convert failure is kept for debugging; no doc written
    assert batch.raw_path(out, IDS[2]).exists() and not batch.output_path(out, IDS[2]).exists()


def test_wrong_result_count_is_a_failure(corpus):
    s = _run(corpus, lambda tracks: [_segments()], tracks=_tracks(corpus)[:2], batch_size=2)
    # the 2-track call is rejected, then each single call returns 1 result -> fine
    assert s.written == 2 and s.failed == 0


def test_converter_must_match_tool_and_track(corpus):
    def wrong(raw, track, duration):
        return schema.from_songformer(raw, "someone_else", duration=duration)

    s = _run(corpus, FakeTool(), convert=wrong, tracks=_tracks(corpus)[:1])
    assert s.failed == 1 and _failures(corpus.root / "out" / "songformer")[0]["stage"] == "convert"


def test_rejects_unknown_tool(corpus):
    with pytest.raises(ValueError):
        _run(corpus, FakeTool(), tool="human")


def test_probe_duration_reads_wav_and_falls_back(tmp_path):
    p = tmp_path / "x.wav"
    sf.write(p, np.zeros((44100 * 2, 2), np.float32), 44100)
    assert batch.probe_duration(batch.Track("x", p, 9.0)) == pytest.approx(2.0)
    assert batch.probe_duration(batch.Track("y", tmp_path / "missing.wav", 9.0)) == 9.0


# ---------------------------------------------------------------------------
# Runner adapters (no torch / allin1 / SongFormer needed)
# ---------------------------------------------------------------------------


@dataclass
class _Seg:
    start: float
    end: float
    label: str


@dataclass
class _Result:  # shape of allin1.typings.AnalysisResult
    path: Path
    bpm: int
    beats: list
    downbeats: list
    beat_positions: list
    segments: list
    activations: object = None
    embeddings: object = None


def test_allin1_adapter_matches_results_by_path(corpus, monkeypatch):
    calls = []

    def fake_analyze(paths, **kw):
        calls.append((list(paths), kw))
        # allin1 resolves and *sorts* paths and returns results in that order
        rs = sorted(Path(p).expanduser().resolve() for p in paths)
        return [
            _Result(p, np.int64(120), [np.float64(0.5), 1.0], [0.5], [1, 2],
                    [_Seg(np.float64(0.0), 1.0, "start"), _Seg(1.0, 2.0, "Chorus")])
            for p in rs
        ]

    monkeypatch.setitem(sys.modules, "allin1", types.SimpleNamespace(analyze=fake_analyze))
    analyze = run_allin1.make_analyzer(model="harmonix-all", device="cpu", work_dir=corpus.root / "w")
    tracks = list(reversed(_tracks(corpus)[:3]))
    tracks.append(batch.Track("glob?", corpus.root / "what?.wav"))
    out = analyze(tracks)
    assert [Path(o["path"]).name for o in out[:3]] == [t.audio_path.name for t in tracks[:3]]
    assert isinstance(out[3], ValueError)  # never passed to allin1
    (paths, kw), = calls
    assert len(paths) == 3 and kw["out_dir"] is None and kw["device"] == "cpu"
    # fresh per-call scratch under work_dir, removed afterwards
    assert kw["demix_dir"].parent.parent == corpus.root / "w" and kw["demix_dir"].name == "demix"
    assert kw["keep_byproducts"] is False and not kw["demix_dir"].parent.exists()
    raw = out[0]
    assert raw["bpm"] == 120.0 and isinstance(raw["beats"][0], float)
    json.dumps(raw)  # plain JSON types only
    doc = run_allin1.convert(raw, tracks[0], 2.0)
    assert doc["tool"] == "allin1" and doc["track_id"] == tracks[0].track_id
    assert [s["label"] for s in doc["segments"]] == ["start", "chorus"] and doc["bpm"] == 120.0


def test_allin1_end_to_end_with_fake_module(corpus, monkeypatch):
    def fake_analyze(paths, **kw):
        return [_Result(Path(p).resolve(), 100, [0.6], [0.6], [1], [_Seg(0.0, 3.0, "verse")]) for p in sorted(paths)]

    monkeypatch.setitem(sys.modules, "allin1", types.SimpleNamespace(analyze=fake_analyze))
    analyze = run_allin1.make_analyzer(model="harmonix-all", device="cpu", work_dir=corpus.root / "w")
    s = batch.run(_tracks(corpus), tool="allin1", out_dir=corpus.root / "out" / "allin1", analyze=analyze,
                  convert=run_allin1.convert, batch_size=4, duration_fn=lambda t: t.duration_s)
    assert s.written == 5
    doc = schema.load(batch.output_path(corpus.root / "out" / "allin1", IDS[0]))
    assert doc["beats"] == [0.6] and doc["bpm"] == 100.0


def test_songformer_adapter_isolates_per_track_errors(corpus):
    def runner(path):
        if "0002" in str(path):
            raise RuntimeError("cuda oom")
        return [{"label": "intro", "start": 0.0, "end": 4.0}, {"label": "pre-chorus", "start": 4.0, "end": 9.5}]

    analyze = run_songformer.make_analyzer(runner)
    out = analyze(_tracks(corpus)[:3])
    assert isinstance(out[1], RuntimeError) and out[0][1]["label"] == "pre-chorus"
    doc = run_songformer.convert(out[0], _tracks(corpus)[0], 9.5)
    assert doc["tool"] == "songformer" and doc["beats"] is None and len(doc["segments"]) == 2
