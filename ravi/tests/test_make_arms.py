import csv
import json
import os

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from ravi.captions import make_arms as ma
from ravi.captions.windows import WIN_S, choose_window, clip_segments
from ravi.structure.labels import Segment
from ravi.train.caption_aug import FIELD_SEP, CaptionAugConfig, augment_caption, check_trigger

SR = 8000  # small files; the window logic is sample-rate agnostic


# --------------------------------------------------------------------------- windows


def test_short_track_uses_whole_track():
    segs = [Segment(0, 5, "intro"), Segment(5, 5.6, "transition"), Segment(5.6, 30, "verse")]
    w = choose_window(segs, 30.0)
    assert (w.start, w.end, w.cropped) == (0.0, 30.0, False)
    assert [s.label for s in w.segments] == ["intro", "verse"]  # 0.6 s sliver dropped


def test_exactly_window_length_is_not_cropped():
    w = choose_window([], WIN_S)
    assert (w.start, w.end, w.cropped) == (0.0, WIN_S, False)


def test_long_track_starts_at_zero_and_drops_sliver_after_cut():
    # boundary at 46.5: the window [0, 46.997] keeps only 0.497 s of the outro -> dropped
    segs = [Segment(0, 10, "intro"), Segment(10, 46.5, "verse"), Segment(46.5, 80, "outro")]
    w = choose_window(segs, 80.0)
    assert w.cropped and w.start == 0.0 and w.end == pytest.approx(WIN_S)
    assert [s.label for s in w.segments] == ["intro", "verse"]
    assert w.segments[-1].end == 46.5


def test_long_track_boundary_near_47_keeps_overlapping_sections_clipped():
    segs = [Segment(0, 8, "intro"), Segment(8, 40, "verse"), Segment(40, 47.2, "transition"),
            Segment(47.2, 90, "verse")]
    w = choose_window(segs, 90.0)
    assert w.start == 0.0 and w.end == pytest.approx(WIN_S)
    assert [s.label for s in w.segments] == ["intro", "verse", "transition"]
    assert w.segments[-1].end == pytest.approx(WIN_S)
    assert all(w.start <= s.start < s.end <= w.end for s in w.segments)


def test_long_track_shifts_when_both_edges_land_on_boundaries():
    # [10, 56.997] starts at a boundary and ends 0.003 s from one; [0, 46.997] ends 13 s from one
    segs = [Segment(0, 10, "intro"), Segment(10, 57, "verse"), Segment(57, 70, "outro")]
    w = choose_window(segs, 70.0)
    assert w.start == pytest.approx(10.0) and w.end == pytest.approx(10 + WIN_S)
    assert [s.label for s in w.segments] == ["verse"]


def test_long_track_prefers_zero_on_near_ties():
    # [53.003, 100] ends on the track end (cost 6.997 < 13.003 for start 0) but is not
    # clean (start 7 s from a boundary), so the window stays at 0
    segs = [Segment(0, 30, "verse"), Segment(30, 60, "verse"), Segment(60, 100, "outro")]
    w = choose_window(segs, 100.0)
    assert w.start == 0.0
    # boundary at 47.5: start 0.503 (end on the boundary) costs the same 0.503 -> tie -> 0
    segs = [Segment(0, 47.5, "verse"), Segment(47.5, 100, "outro")]
    w = choose_window(segs, 100.0)
    assert w.start == 0.0 and [s.label for s in w.segments] == ["verse"]
    # an intro ending at 0.4 s makes start 0.4 clean on both edges (end 47.397 vs 47.5)
    segs = [Segment(0, 0.4, "intro"), Segment(0.4, 47.5, "verse"), Segment(47.5, 100, "outro")]
    w = choose_window(segs, 100.0)
    assert w.start == pytest.approx(0.4) and [s.label for s in w.segments] == ["verse"]


def test_long_track_without_labels_starts_at_zero():
    w = choose_window([], 120.0)
    assert (w.start, w.end, w.cropped, w.segments) == (0.0, pytest.approx(WIN_S), True, ())


def test_window_is_deterministic_and_within_track():
    segs = [Segment(0, 3, "intro"), Segment(3, 50, "verse"), Segment(50, 100.5, "bridge"),
            Segment(100.5, 140, "outro")]
    a, b = choose_window(segs, 140.0), choose_window(list(segs), 140.0)
    assert a == b
    assert 0 <= a.start and a.end <= 140.0 and a.duration == pytest.approx(WIN_S)


def test_clip_segments_min_overlap():
    segs = [Segment(0, 10, "intro"), Segment(10, 11.0, "transition"), Segment(11, 20, "verse")]
    assert [s.label for s in clip_segments(segs, 0, 20)] == ["intro", "transition", "verse"]
    assert [s.label for s in clip_segments(segs, 10.5, 20)] == ["verse"]


# --------------------------------------------------------------------------- captions


def row(**kw):
    base = dict(
        track_id="0001_copilot.mp3 Agent X NS",
        human_caption="A fast-paced electronic track, with energetic synths.",
        human_genre_tag="Electronic",
        caption_is_junk=False,
        id3_genre_tokens=np.array(["Electronic", "Mysterious"], dtype=object),
        id3_bpm=pd.NA,
    )
    base.update(kw)
    return base


JUNK = dict(human_caption="No Audio", human_genre_tag="No Audio", caption_is_junk=True)
SECTIONS = ["intro", "verse", "transition", "verse", "outro"]


def fields(cap):
    return cap.text.split(FIELD_SEP)


def test_arm_A():
    assert ma.build_caption("A", row(), SECTIONS).text == "rvkr"


def test_arm_B_and_junk_fallbacks():
    cap = ma.build_caption("B", row(), SECTIONS)
    assert fields(cap) == ["rvkr", "A fast-paced electronic track, with energetic synths.", "Electronic"]
    assert not cap.fallbacks
    cap = ma.build_caption("B", row(**JUNK), SECTIONS)
    assert fields(cap) == ["rvkr", "Electronic, Mysterious"]
    assert cap.fallbacks == ["junk_caption->id3_tags"]
    cap = ma.build_caption("B", row(caption_is_junk=True, human_caption="NA", human_genre_tag="Jazz"), None)
    assert fields(cap) == ["rvkr", "Jazz"] and cap.fallbacks == ["junk_caption->genre_tag"]


def test_arm_C_bpm_present_and_omitted():
    cap = ma.build_caption("C", row(id3_bpm=120), None)
    assert fields(cap) == ["rvkr", "Electronic, Mysterious", "120 bpm"]
    cap = ma.build_caption("C", row(), None)
    assert fields(cap) == ["rvkr", "Electronic, Mysterious"] and cap.omitted == ["bpm"]


def test_arm_D_requires_caption():
    cap = ma.build_caption("D", row(), None, autocaption="Calm piano\nwith strings␞x")
    assert fields(cap) == ["rvkr", "Calm piano with strings x"]
    with pytest.raises(ValueError):
        ma.build_caption("D", row(), None, autocaption="  ")


def test_arm_E_sections_tail_and_omission():
    cap = ma.build_caption("E", row(), SECTIONS)
    assert fields(cap)[-1] == "sections: intro, verse, transition, verse, outro"
    assert fields(cap)[:3] == fields(ma.build_caption("B", row(), None))
    cap = ma.build_caption("E", row(), [])
    assert not any(f.startswith("sections") for f in fields(cap)) and cap.omitted == ["sections"]
    cap = ma.build_caption("E", row(**JUNK), ["verse"], sections_source="songformer")
    assert fields(cap) == ["rvkr", "Electronic, Mysterious", "sections: verse"]
    assert cap.fallbacks == ["junk_caption->id3_tags", "sections_from_songformer"]


def test_arm_E_survives_augmentation_with_sections_last():
    cap = ma.build_caption("E", row(), SECTIONS)
    cfg = CaptionAugConfig(enabled=True, p_drop_field=1.0)
    for seed in range(20):
        out = augment_caption(cap.text, np.random.default_rng(seed), cfg)
        assert out.startswith("rvkr, ") and out.endswith("sections: intro, verse, transition, verse, outro")


def test_arm_F_fields_and_omissions():
    cap = ma.build_caption("F", row(id3_bpm=96), ["intro", "verse"])
    assert fields(cap) == ["rvkr", "Genre: Electronic", "Mood: A fast-paced electronic track",
                           "BPM: 96", "Sections: intro, verse"]
    cap = ma.build_caption("F", row(**JUNK), None)
    assert fields(cap) == ["rvkr", "Genre: Electronic, Mysterious"]
    assert set(cap.omitted) == {"mood", "bpm", "sections"} and cap.fallbacks == ["genre->id3_tags"]


def test_every_caption_passes_trigger_check():
    for arm in ma.ALL_ARMS:
        cap = ma.build_caption(arm, row(**JUNK), None, autocaption="x")
        check_trigger(cap.text, CaptionAugConfig())


def test_acestep_columns():
    cap = ma.build_caption("E", row(), ["intro", "verse"])
    c, lyr = ma.acestep_columns(cap)
    assert c == "rvkr, A fast-paced electronic track, with energetic synths., Electronic"
    assert lyr == "[intro] [verse]"
    assert ma.acestep_columns(ma.build_caption("A", row(), None)) == ("rvkr", "")


def test_unknown_arm():
    with pytest.raises(ValueError):
        ma.build_caption("Z", row(), None)


# --------------------------------------------------------------------------- end to end


def _tone(seconds, sr=SR):
    t = np.arange(int(round(seconds * sr))) / sr
    x = 0.1 * np.sin(2 * np.pi * 220 * t)
    return np.stack([x, x], axis=1)


@pytest.fixture
def corpus(tmp_path):
    ids = {
        "0001_copilot.mp3 Short NS": 30.0,  # labelled, short
        "0002_copilot.mp3 Long. Title NS": 80.0,  # labelled, long, dot in name
        "0003_copilot.mp3 Junk NS": 20.0,  # junk caption, labelled
        "0004_copilot.mp3 Nolabel NS": 60.0,  # no labels, songformer available
        "0005_copilot.mp3 Nothing NS": 10.0,  # no labels, no songformer
        "0006_copilot.mp3 Test NS": 25.0,  # test split, must never appear
    }
    labels = tmp_path / "labels"
    labels.mkdir()
    prep = tmp_path / "prepared" / str(SR)
    prep.mkdir(parents=True)
    sfdir = tmp_path / "songformer"
    sfdir.mkdir()
    rows = []
    for i, (tid, dur) in enumerate(ids.items()):
        sf.write(str(prep / f"{tid}.wav"), _tone(dur), SR, subtype="PCM_16")
        (prep / f"{tid}.wav.json").write_text("{}")  # sidecar, not audio
        has = tid[:4] in ("0001", "0002", "0003", "0006")
        lp = f"/elsewhere/labels/{tid}.mp3_labels.txt"
        if has:
            text = {
                "0001": "0\t10\tintro\n10\t30\tverse\n",
                "0002": "0\t8\tintro\n8\t40\tverse\n40\t47.2\ttransiton\n47.2\t80\tverse\n",
                "0003": "0\t20\tverse\n",
                "0006": "0\t25\tverse\n",
            }[tid[:4]]
            (labels / f"{tid}.mp3_labels.txt").write_text(text)
        junk = tid.startswith("0003")
        rows.append(dict(
            track_id=tid, duration_s=dur,
            human_caption="No Audio" if junk else f"Caption {i}, with a comma",
            human_genre_tag="No Audio" if junk else "Pop",
            caption_is_junk=junk,
            id3_genre_tokens=["Pop", "Fun"], id3_bpm=pd.NA if i % 2 else 110,
            labels_path=lp if has else None, has_labels=has,
        ))
    df = pd.DataFrame(rows)
    df["id3_bpm"] = df["id3_bpm"].astype("Int64")
    df.to_parquet(tmp_path / "tracks.parquet")
    (sfdir / "0004_copilot.mp3 Nolabel NS.json").write_text(json.dumps({
        "track_id": "0004_copilot.mp3 Nolabel NS", "tool": "songformer", "bpm": None, "beats": None,
        "downbeats": None, "duration": 60.0,
        "segments": [{"start": 0, "end": 1.5, "label": "silence"}, {"start": 1.5, "end": 20, "label": "intro"},
                     {"start": 20, "end": 60, "label": "inst"}]}))
    tids = list(ids)
    (tmp_path / "splits.json").write_text(json.dumps(
        {"train": [tids[1], tids[2], tids[4], tids[3]], "val": [tids[0]], "test": [tids[5]], "seed": 1}))
    (tmp_path / "auto.jsonl").write_text(
        "\n".join(json.dumps({"track_id": t, "caption": f"auto {t[:4]}"}) for t in tids) + "\n")
    return tmp_path, tids


def run(tmp_path, arms=("A", "B", "C", "D", "E", "F"), **kw):
    args = dict(
        manifest=tmp_path / "tracks.parquet", splits_path=tmp_path / "splits.json",
        prepared_root=tmp_path / "prepared", out_root=tmp_path / "arms", arms=list(arms),
        sr=SR, labels_dir=tmp_path / "labels", autocaptions=tmp_path / "auto.jsonl",
        songformer_dir=tmp_path / "songformer",
    )
    args.update(kw)
    return ma.make_arms(**args)


def read_manifest(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_end_to_end(corpus):
    tmp, tids = corpus
    summary = run(tmp)
    out = tmp / "arms"
    sets = {}
    for arm in ma.ALL_ARMS:
        m = read_manifest(out / arm / "manifest.csv")
        sets[arm] = [(r["split"], r["track_id"], r["window_start"], r["window_end"]) for r in m]
        assert {r["track_id"] for r in m} == set(tids[:5])  # test track excluded
        for r in m:
            wav = out / arm / r["file"]
            assert wav.exists()
            assert wav.with_suffix(".txt").read_text(encoding="utf-8").strip() == r["caption"]
            assert int(r["caption_tokens_est"]) == len(r["caption"].replace(FIELD_SEP, ", ").split())
        assert summary["arms"][arm]["n_tracks"] == {"train": 4, "val": 1}
        assert summary["arms"][arm]["n_cropped"] == 2
    assert all(v == sets["A"] for v in sets.values())

    # no file name contains the field separator; no sidecars were copied
    names = [p.name for p in out.rglob("*")]
    assert not any(FIELD_SEP in n for n in names)
    assert not any(n.endswith(".wav.json") for n in names)

    # cropped WAV length == window
    long_wav = out / "B" / "train" / f"{tids[1]}.wav"
    assert not long_wav.is_symlink()
    info = sf.info(str(long_wav))
    meta = json.loads((out / "B" / "train" / f"{tids[1]}.window.json").read_text())
    assert info.frames == meta["n_frames"] == round(WIN_S * SR)
    assert info.subtype == "PCM_16"
    assert meta["window_end"] - meta["window_start"] == pytest.approx(info.frames / SR)
    src, _ = sf.read(str(tmp / "prepared" / str(SR) / f"{tids[1]}.wav"), dtype="int16")
    got, _ = sf.read(str(long_wav), dtype="int16")
    s0 = meta["start_frame"]
    assert np.array_equal(got, src[s0:s0 + info.frames])

    # short tracks are symlinks to the prepared WAV
    short = out / "A" / "val" / f"{tids[0]}.wav"
    assert short.is_symlink()
    assert os.path.realpath(short) == os.path.realpath(tmp / "prepared" / str(SR) / f"{tids[0]}.wav")
    # with_suffix keeps the dotted title intact
    assert (out / "A" / "train" / "0002_copilot.mp3 Long. Title NS.txt").exists()

    e = {r["track_id"]: r["caption"] for r in read_manifest(out / "E" / "manifest.csv")}
    assert e[tids[1]].endswith("sections: intro, verse, transition")  # labels inside the window only
    assert e[tids[2]] == FIELD_SEP.join(["rvkr", "Pop, Fun", "sections: verse"])  # junk -> id3 tags
    assert e[tids[3]].endswith("sections: intro, transition")  # songformer, mapped
    assert "sections" not in e[tids[4]]
    se = summary["arms"]["E"]
    assert se["fallbacks"] == {"junk_caption->id3_tags": 1, "sections_from_songformer": 1}
    assert se["omitted_fields"] == {"sections": 1}
    assert summary["segments_source"] == {"human": 3, "none": 1, "songformer": 1}

    with open(out / "E" / "acestep_metadata.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["File", "BPM", "Key", "Caption", "lyrics"]
    by = {r["File"]: r for r in rows}
    r = by[f"train/{tids[1]}.wav"]
    assert r["lyrics"] == "[intro] [verse] [transition]" and FIELD_SEP not in r["Caption"] and r["Key"] == ""
    assert json.loads((out / "arms_summary.json").read_text())["arms"]["D"]["n_tracks"]["train"] == 4


def test_limit_overwrite_and_copy(corpus):
    tmp, tids = corpus
    run(tmp, arms=["A", "B"], limit=2)
    with pytest.raises(FileExistsError):
        run(tmp, arms=["A", "B"], limit=2)
    s = run(tmp, arms=["A", "B"], limit=2, overwrite=True, link_mode="copy")
    assert s["n_tracks"] == 2
    short = tmp / "arms" / "A" / "val" / f"{tids[0]}.wav"
    assert short.exists() and not short.is_symlink()


def test_missing_autocaption_is_an_error(corpus):
    tmp, tids = corpus
    (tmp / "auto.jsonl").write_text(json.dumps({"track_id": tids[0], "caption": "x"}) + "\n")
    with pytest.raises(KeyError):
        run(tmp, arms=["A", "D"])


def test_missing_wav_is_an_error(corpus):
    tmp, tids = corpus
    (tmp / "prepared" / str(SR) / f"{tids[0]}.wav").unlink()
    with pytest.raises(FileNotFoundError):
        run(tmp, arms=["A"])


def test_cli(corpus, capsys):
    tmp, _ = corpus
    rc = ma.main(["--manifest", str(tmp / "tracks.parquet"), "--splits", str(tmp / "splits.json"),
                  "--labels-dir", str(tmp / "labels"), "--prepared-root", str(tmp / "prepared"),
                  "--sr", str(SR), "--out-root", str(tmp / "arms"), "--arms", "A,B,C,E",
                  "--split", "train,val", "--limit", "3"])
    assert rc == 0
    s = json.loads(capsys.readouterr().out)
    assert set(s["arms"]) == {"A", "B", "C", "E"} and s["n_tracks"] == 3
