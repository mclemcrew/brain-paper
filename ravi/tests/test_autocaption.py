"""ravi.captions.autocaption: prompt, post-processing, audio prep, JSONL resume.

The model call is mocked (FakeBackend): no torch/transformers needed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from ravi.captions import autocaption as ac

IDS = ["0001_copilot.mp3 Agent X NS", "0002_a", "0003_b", "0004_c"]


# ------------------------------------------------------------------ prompt


def test_prompt_exact_text():
    assert ac.build_prompt(15) == (
        "Caption this instrumental music in at most 15 words: genre, mood, main instruments, "
        "tempo feel. Instrumental, no lyrics, no BPM numbers. One line."
    )
    assert "at most 8 words" in ac.build_prompt(8)
    with pytest.raises(ValueError):
        ac.build_prompt(0)


# ------------------------------------------------------------------ post-processing


@pytest.mark.parametrize(
    "raw, want",
    [
        ('"An upbeat electronic track with punchy drums."', "an upbeat electronic track with punchy drums"),
        ("“Warm jazz trio, brushed drums.”", "warm jazz trio, brushed drums"),
        ("Caption: Dreamy ambient pads, slow and spacious.", "dreamy ambient pads, slow and spacious"),
        ("\n\nWarm jazz trio, brushed drums.\nSecond line here", "warm jazz trio, brushed drums"),
        ("EDM banger, energetic, big synth leads.", "EDM banger, energetic, big synth leads"),
        ("Lo-fi beat", "lo-fi beat"),
    ],
)
def test_postprocess_single_line_quotes_period_case(raw, want):
    assert ac.postprocess(raw, 15).caption == want


@pytest.mark.parametrize(
    "raw, want, stripped",
    [
        ("Upbeat house groove at 124 BPM, bright synths", "upbeat house groove, bright synths", ["at 124 BPM"]),
        ("Mellow lo-fi hip hop at around 85 bpm, dusty piano", "mellow lo-fi hip hop, dusty piano",
         ["at around 85 bpm"]),
        ("EDM banger (128bpm), energetic", "EDM banger, energetic", ["128bpm"]),
        ("Driving techno, 128-132 BPM, dark", "driving techno, dark", ["128-132 BPM"]),
        ("Funk at 110 beats per minute with slap bass", "funk with slap bass", ["at 110 beats per minute"]),
        ("A 90-bpm boom bap beat", "boom bap beat", ["A 90-bpm"]),
    ],
)
def test_postprocess_strips_bpm(raw, want, stripped):
    r = ac.postprocess(raw, 15)
    assert r.caption == want
    assert r.bpm_stripped == stripped


def test_postprocess_keeps_numbers_without_bpm():
    r = ac.postprocess("80s synthwave with retro drums", 15)
    assert r.caption == "80s synthwave with retro drums" and r.bpm_stripped == []


def test_word_cap_cuts_at_last_comma_boundary():
    raw = ("Driving rock instrumental featuring distorted electric guitars, pounding drums, "
           "bass and an anthemic uplifting energetic mood throughout.")
    r = ac.postprocess(raw, 15)
    # 17 words; longest prefix <= 15 ending at a boundary is before "and" (10 words)
    assert r.caption == "driving rock instrumental featuring distorted electric guitars, pounding drums, bass"
    assert r.truncated and r.n_words == 10 and r.n_words_before_cap == 17


def test_word_cap_cuts_before_conjunction():
    raw = "Calm ambient piano piece with soft strings and gentle pads evoking a dreamy nostalgic late night mood"
    r = ac.postprocess(raw, 15)
    assert r.caption == "calm ambient piano piece with soft strings and gentle pads"
    assert r.n_words == 10


def test_word_cap_hard_cut_drops_dangling_words():
    # No boundary in the upper half of the budget -> hard cut; trailing "the" is dropped.
    r = ac.postprocess("w1 w2 w3 w4 w5 w6 w7 w8 w9 the w11 w12", 10)
    assert r.caption == "w1 w2 w3 w4 w5 w6 w7 w8 w9"
    assert r.truncated and r.n_words == 9


def test_word_cap_ignores_boundaries_below_half_budget():
    # The only comma is after word 2 (< ceil(10/2)), so the cut is hard at 10.
    r = ac.postprocess("Ambient drone, w3 w4 w5 w6 w7 w8 w9 w10 w11 w12", 10)
    assert r.n_words == 10 and r.caption.endswith("w10")


def test_word_cap_noop_when_short_and_strips_trailing_comma():
    r = ac.postprocess("Soft piano, ", 15)
    assert r.caption == "soft piano" and not r.truncated


@pytest.mark.parametrize("max_words", [3, 5, 8, 15])
def test_word_cap_always_respected(max_words):
    raw = "Bright, bouncy, funky, retro disco groove with slap bass, strings, horns and claps all night long"
    r = ac.postprocess(raw, max_words)
    assert 1 <= r.n_words <= max_words
    assert not r.caption.endswith((",", ";", ":", "."))


def test_postprocess_empty():
    assert ac.postprocess("  \n\"\" ", 15).caption == ""


# ------------------------------------------------------------------ audio


def test_resample_mono_44k_to_16k():
    sr = 44100
    t = np.arange(sr * 2) / sr
    x = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    y = ac.resample_mono(x, sr, 16000)
    assert y.dtype == np.float32 and y.ndim == 1 and y.shape[0] == 32000
    assert abs(np.sqrt(np.mean(y[1000:-1000] ** 2)) - np.sqrt(0.5)) < 0.01


def test_load_track_audio_crop_and_sr_check(tmp_path: Path):
    p = tmp_path / "a.wav"
    sf.write(p, np.zeros((44100 * 3, 2), dtype=np.float32), 44100, subtype="FLOAT")
    y, src, fed = ac.load_track_audio(p, 44100, 16000, None)
    assert src == pytest.approx(3.0) and fed == pytest.approx(3.0) and y.shape == (48000,)
    y, src, fed = ac.load_track_audio(p, 44100, 16000, 1.5)
    assert src == pytest.approx(3.0) and fed == pytest.approx(1.5)
    with pytest.raises(ValueError, match="sample rate"):
        ac.load_track_audio(p, 48000, 16000, None)


def test_strip_prompt_tokens():
    inp = np.array([[0, 5, 6], [7, 8, 9]])
    full = np.array([[0, 5, 6, 1, 2], [7, 8, 9, 3, 4]])
    assert ac.strip_prompt_tokens(full, inp).tolist() == [[1, 2], [3, 4]]
    new_only = np.array([[1, 2], [3, 4]])
    assert ac.strip_prompt_tokens(new_only, inp).tolist() == [[1, 2], [3, 4]]


# ------------------------------------------------------------------ driver with a fake model


class FakeBackend:
    name = "midasheng"
    hf_id = ac.MIDASHENG_ID
    revision = ac.MIDASHENG_REVISION
    sample_rate = 16000
    max_audio_s = None

    def __init__(self, fail_batches: bool = False, fail_len: int | None = None):
        self.calls: list[tuple[int, str]] = []
        self.lengths: list[int] = []
        self.fail_batches = fail_batches
        self.fail_len = fail_len

    def generate(self, audios, prompt):
        self.calls.append((len(audios), prompt))
        if self.fail_batches and len(audios) > 1:
            raise RuntimeError("CUDA out of memory (fake)")
        out = []
        for a in audios:
            assert a.dtype == np.float32 and a.ndim == 1
            if self.fail_len is not None and a.shape[0] == self.fail_len:
                raise RuntimeError("bad clip (fake)")
            self.lengths.append(a.shape[0])
            out.append(f'"Upbeat funk at 120 BPM with slap bass, {a.shape[0] // 16000} s."')
        return out


@pytest.fixture
def corpus(tmp_path: Path):
    pd.DataFrame({"track_id": IDS}).to_parquet(tmp_path / "tracks.parquet")
    d = tmp_path / "prepared" / "44100"
    d.mkdir(parents=True)
    for i, t in enumerate(IDS):
        sf.write(d / f"{t}.wav", np.zeros((44100 * (i + 1), 2), dtype=np.float32), 44100, subtype="FLOAT")
    return tmp_path


def _cfg(root: Path, **kw) -> ac.RunConfig:
    base = dict(manifest=root / "tracks.parquet", prepared_root=root / "prepared", sr=44100,
                out=root / "captions" / "midasheng.jsonl")
    base.update(kw)
    return ac.RunConfig(**base)


def _records(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_run_writes_schema_and_prompt(corpus: Path):
    be = FakeBackend()
    s = ac.run(_cfg(corpus, limit=2), backend=be)
    assert s == {"selected": 2, "skipped": 0, "ok": 2, "failed": 0}
    recs = _records(corpus / "captions" / "midasheng.jsonl")
    assert [r["track_id"] for r in recs] == IDS[:2]
    assert set(recs[0]) == {"track_id", "caption", "raw", "model", "n_words", "audio_seconds", "elapsed_s"}
    assert recs[0]["caption"] == "upbeat funk with slap bass, 1 s"
    assert recs[0]["raw"].startswith('"Upbeat funk at 120 BPM')
    assert recs[1]["audio_seconds"] == pytest.approx(2.0) and recs[0]["model"] == ac.MIDASHENG_ID
    assert recs[0]["n_words"] == len(recs[0]["caption"].split())
    assert all(p == ac.build_prompt(15) for _, p in be.calls)
    assert be.lengths == [16000, 32000]  # 44.1 kHz stereo -> 16 kHz mono
    meta = json.loads((corpus / "captions" / "midasheng.jsonl.meta.json").read_text())
    assert meta["revision"] == ac.MIDASHENG_REVISION and meta["prompt"] == ac.build_prompt(15)


def test_resume_skips_done_and_limit_is_stable(corpus: Path):
    out = corpus / "captions" / "midasheng.jsonl"
    ac.run(_cfg(corpus, limit=2), backend=FakeBackend())
    with pytest.raises(FileExistsError):
        ac.run(_cfg(corpus), backend=FakeBackend())
    be = FakeBackend()
    assert ac.run(_cfg(corpus, limit=2, resume=True), backend=be)["ok"] == 0
    assert be.calls == []
    be = FakeBackend()
    s = ac.run(_cfg(corpus, resume=True), backend=be)
    assert s == {"selected": 4, "skipped": 2, "ok": 2, "failed": 0}
    assert [r["track_id"] for r in _records(out)] == IDS
    assert len(be.calls) == 2


def test_resume_repairs_torn_tail(corpus: Path):
    out = corpus / "captions" / "midasheng.jsonl"
    ac.run(_cfg(corpus, limit=2), backend=FakeBackend())
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"track_id": "0003_b", "capt')  # crash mid-write
    ac.run(_cfg(corpus, resume=True), backend=FakeBackend())
    recs = _records(out)
    assert [r["track_id"] for r in recs] == IDS


def test_resume_rejects_corrupt_middle_line(corpus: Path):
    out = corpus / "captions" / "midasheng.jsonl"
    out.parent.mkdir(parents=True)
    out.write_text('{"track_id": "0002_a", "caption": "x", "model": "%s"}\nnot json\n' % ac.MIDASHENG_ID)
    with pytest.raises(ValueError, match="not valid JSON"):
        ac.run(_cfg(corpus, resume=True), backend=FakeBackend())


def test_resume_rejects_changed_settings(corpus: Path):
    ac.run(_cfg(corpus, limit=1), backend=FakeBackend())
    with pytest.raises(ValueError, match="max_words"):
        ac.run(_cfg(corpus, resume=True, max_words=10), backend=FakeBackend())


def test_resume_rejects_other_model_records(corpus: Path):
    out = corpus / "captions" / "midasheng.jsonl"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({"track_id": IDS[0], "caption": "x", "model": ac.QWEN_ID}) + "\n")
    with pytest.raises(ValueError, match="Qwen"):
        ac.run(_cfg(corpus, resume=True), backend=FakeBackend())


def test_failures_logged_and_retried_on_resume(corpus: Path):
    (corpus / "prepared" / "44100" / f"{IDS[1]}.wav").unlink()
    be = FakeBackend(fail_len=48000)  # IDS[2] is 3 s -> 48000 samples at 16 kHz
    s = ac.run(_cfg(corpus), backend=be)
    assert s["ok"] == 2 and s["failed"] == 2
    fails = _records(corpus / "captions" / "_failures.jsonl")
    assert [(f["track_id"], f["stage"]) for f in fails] == [(IDS[1], "load"), (IDS[2], "generate")]
    assert all(f["model"] == ac.MIDASHENG_ID and f["error"] for f in fails)
    # Fix the inputs; --resume retries exactly the failed ids.
    sf.write(corpus / "prepared" / "44100" / f"{IDS[1]}.wav", np.zeros((44100, 2), np.float32), 44100)
    be = FakeBackend()
    s = ac.run(_cfg(corpus, resume=True), backend=be)
    assert s == {"selected": 4, "skipped": 2, "ok": 2, "failed": 0}
    assert sorted(r["track_id"] for r in _records(corpus / "captions" / "midasheng.jsonl")) == sorted(IDS)


def test_batch_failure_falls_back_to_single_items(corpus: Path):
    be = FakeBackend(fail_batches=True)
    s = ac.run(_cfg(corpus, batch_size=3), backend=be)
    assert s["ok"] == 4 and s["failed"] == 0
    assert [n for n, _ in be.calls] == [3, 1, 1, 1, 1]


def test_empty_caption_is_a_failure(corpus: Path):
    class Empty(FakeBackend):
        def generate(self, audios, prompt):
            return ['""' for _ in audios]

    s = ac.run(_cfg(corpus, limit=1), backend=Empty())
    assert s["failed"] == 1 and not (corpus / "captions" / "midasheng.jsonl").exists()
    f = _records(corpus / "captions" / "_failures.jsonl")[0]
    assert f["stage"] == "postprocess" and f["raw"] == '""'


def test_track_id_selection_and_unknown(corpus: Path):
    be = FakeBackend()
    ac.run(_cfg(corpus, track_ids=[IDS[3], IDS[0]]), backend=be)
    assert [r["track_id"] for r in _records(corpus / "captions" / "midasheng.jsonl")] == [IDS[3], IDS[0]]
    with pytest.raises(KeyError):
        ac.select_tracks(IDS, ["nope"], None)


def test_max_audio_seconds_crop(corpus: Path):
    be = FakeBackend()
    ac.run(_cfg(corpus, max_audio_seconds=2.0), backend=be)
    assert be.lengths == [16000, 32000, 32000, 32000]
    recs = _records(corpus / "captions" / "midasheng.jsonl")
    assert [r["audio_seconds"] for r in recs] == [1.0, 2.0, 2.0, 2.0]


def test_cli_parses_and_requires_paths(corpus: Path, monkeypatch):
    seen = {}
    monkeypatch.setattr(ac, "run", lambda cfg: seen.setdefault("cfg", cfg) and {"failed": 0})
    rc = ac.main(["--manifest", str(corpus / "tracks.parquet"), "--prepared-root", str(corpus / "prepared"),
                  "--sr", "44100", "--out", str(corpus / "c.jsonl"), "--model", "qwen-omni", "--limit", "3",
                  "--track-id", IDS[0], IDS[1], "--max-words", "12", "--batch-size", "2", "--resume"])
    cfg = seen["cfg"]
    assert rc == 0 and cfg.model == "qwen-omni" and cfg.limit == 3 and cfg.track_ids == IDS[:2]
    assert cfg.max_words == 12 and cfg.batch_size == 2 and cfg.resume
    with pytest.raises(SystemExit):
        ac.main(["--sr", "44100"])


def test_qwen_spec_caps_audio_at_300s():
    assert ac.SPECS["qwen-omni"].max_audio_s == 300.0
    assert ac.SPECS["midasheng"].max_audio_s is None
    assert ac.SPECS["midasheng"].sample_rate == ac.SPECS["qwen-omni"].sample_rate == 16000
