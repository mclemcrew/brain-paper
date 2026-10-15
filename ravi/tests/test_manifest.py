import shutil
import subprocess

import pandas as pd
import pytest

from ravi.data.build_manifest import (
    assign_families,
    build_manifest,
    is_ignored_name,
    is_junk_caption,
    parse_description,
    parse_filename,
    parse_id3_genre,
)


@pytest.mark.parametrize(
    "name,track_id,title,flag",
    [
        ("0001_copilot.mp3 Agent X NS.mp3", "0001_copilot.mp3 Agent X NS", "Agent X", "NS"),
        ("0007_copilot NS.mp3", "0007_copilot NS", "", "NS"),
        ("0213_copilot.mp3.mp3", "0213_copilot.mp3", "", None),
        ("0207_copilot.mp3", "0207_copilot", "", None),
        ("0097_copilot.mp3 Thoughts Rushing NS NXLIC 8-30-17.mp3", "0097_copilot.mp3 Thoughts Rushing NS NXLIC 8-30-17", "Thoughts Rushing", "NXLIC"),
        ("0100_copilot.mp3 Rest assured XLIC 9-07.mp3", "0100_copilot.mp3 Rest assured XLIC 9-07", "Rest assured", "XLIC"),
        ("0101_copilot XLIC 12-20-2010.mp3", "0101_copilot XLIC 12-20-2010", "", "XLIC"),
        ("0102_copilot.mp3 Is That A Challenge- NS.mp3", "0102_copilot.mp3 Is That A Challenge- NS", "Is That A Challenge-", "NS"),
        ("0103_copilot.mp3 Sound Collage op 18 NS.mp3", "0103_copilot.mp3 Sound Collage op 18 NS", "Sound Collage op 18", "NS"),
        ("0104_copilot.mp3 NSYNC Tribute.mp3", "0104_copilot.mp3 NSYNC Tribute", "NSYNC Tribute", None),
    ],
)
def test_parse_filename(name, track_id, title, flag):
    pn = parse_filename(name)
    assert (pn.track_id, pn.copilot_id, pn.title, pn.license_flag) == (track_id, name[:4], title, flag)


def test_parse_filename_rejects_unknown():
    with pytest.raises(ValueError):
        parse_filename("Cello.wav")


@pytest.mark.parametrize(
    "raw,tokens,refs,aka",
    [
        ("Pop, Fun, Light", ["Pop", "Fun", "Light"], [], False),
        ("Fun, Pop, [ALT] 0014", ["Fun", "Pop"], ["0014"], False),
        ("Light, Pop [ALT] 0072 0073", ["Light", "Pop"], ["0072", "0073"], False),
        ("Fun, Pop, Vocals, [AKA]", ["Fun", "Pop", "Vocals"], [], True),
        ("Pop, Latin, Fun, Sexy, Vocals [ALT} 3223", ["Pop", "Latin", "Fun", "Sexy", "Vocals"], ["3223"], False),
        ("Pop, Light, Fun [AKA] 2 beep", ["Pop", "Light", "Fun"], [], True),
        ("Rock [ALT] 0100 electronic version", ["Rock"], ["0100"], False),
        ("Pop,, Pop , ", ["Pop"], [], False),
        ("", [], [], False),
    ],
)
def test_parse_id3_genre(raw, tokens, refs, aka):
    assert parse_id3_genre(raw) == (tokens, refs, aka)


def test_families_union_find():
    ids = ["0001", "0002", "0003", "0004", "0005", "0207", "0207", "0006"]
    refs = [["0002"], [], ["0004"], ["0002"], ["9999"], [], [], []]
    fam, missing = assign_families(ids, refs)
    assert fam[0] == fam[1] == fam[2] == fam[3]  # chain 0001-0002-0004-0003
    assert fam[5] == fam[6]                      # duplicate copilot id
    assert len({fam[0], fam[4], fam[5], fam[7]}) == 4  # singletons get their own ids
    assert sorted(set(fam)) == list(range(len(set(fam))))  # dense
    assert missing == ["0005->9999"]


def test_families_deterministic_under_permutation():
    ids = ["0003", "0001", "0002"]
    fam, _ = assign_families(ids, [["0001"], [], []])
    assert fam == [0, 0, 1]


@pytest.mark.parametrize(
    "caption,tag,junk",
    [
        ("No Audio", "No Audio", True),
        ("NoNo Audio", "No Audio", True),
        ("There's no audio clip for audio 207.", "NA", True),
        ("Not working.", "Not working.", True),
        ("Label not found", "Label not found.", True),
        ("NA", "NA", True),
        ("", "Rock", True),
        ("   ", "Rock", True),
        ("A bright pop track", "NA", True),
        ("A bright pop track", "Pop", False),
        ("Nadia's waltz on a national stage", "Folk", False),
        ("Dreamy synths", "", False),
        ("A calm piano audio with strings", "Classical", False),  # "piano audio" is not "no audio"
        ("Mono audio, lo-fi", "Lo-fi", False),
        ("No audio found.", "NA", True),
        ("Something", "N/A", True),
        ("Something", " n/a. ", True),
        ("Banana split", "Nashville", False),
    ],
)
def test_junk_caption(caption, tag, junk):
    assert is_junk_caption(caption, tag) is junk


def test_parse_description(tmp_path):
    p = tmp_path / "d_description.txt"
    p.write_text("description:\nA fast track.\ngenre-tags:\nElectronic\nprocessed: true")
    assert parse_description(p) == {"description": "A fast track.", "genre-tags": "Electronic", "processed": "true"}
    p.write_text("description:\n\ngenre-tags:\n\nprocessed: true")
    assert parse_description(p)["description"] == ""
    p.write_text("description:\ngenre-tags:\nRock\n")
    assert parse_description(p) == {"description": "", "genre-tags": "Rock"}


@pytest.mark.parametrize("name", ["a.txt.bak", "Cello_description.txt", "Users:jessica:x.txt", "s:Desktop:y.txt", ".DS_Store"])
def test_ignored_names(name):
    assert is_ignored_name(name)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_build_manifest_end_to_end(tmp_path):
    from mutagen.id3 import ID3, TBPM, TCON

    audio, desc, labs = tmp_path / "audio", tmp_path / "desc", tmp_path / "labels"
    for d in (audio, desc, labs):
        d.mkdir()
    names = ["0001_copilot.mp3 Song A NS.mp3", "0002_copilot.mp3", "0002_copilot.mp3 Dup.mp3", "0003_copilot XLIC.mp3"]
    genres = ["Pop, Fun [ALT] 0003", "Rock [AKA]", "Rock", "Jazz [AKA]"]
    for n, g in zip(names, genres):
        p = audio / n
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=3:sample_rate=48000",
             "-ac", "2", "-b:a", "128k", str(p)],
            check=True,
        )
        tags = ID3()
        tags.add(TCON(encoding=3, text=[g]))
        if n.startswith("0001"):
            tags.add(TBPM(encoding=3, text=["120"]))
        tags.save(p)
    (audio / "notes.txt.bak").write_text("ignore me")
    stem = lambda n: n[:-4]
    (desc / f"{stem(names[0])}_description.txt").write_text("description:\nUpbeat pop.\ngenre-tags:\nPop\nprocessed: true")
    (desc / f"{stem(names[1])}_description.txt").write_text("description:\nNo Audio\ngenre-tags:\nNo Audio\nprocessed: true")
    (labs / f"{names[0]}_labels.txt").write_text("0\t1\tintro\n1\t2\tverse\n2\t3.5\toutro\n")
    (labs / f"{names[3]}_labels.txt").write_text("0.8\t2\tverse\n")
    (labs / "Cello.wav_labels.txt").write_text("0\t1\tintro\n")

    df = build_manifest(audio, desc, labs, workers=2).set_index("audio_filename")
    assert len(df) == 4
    a = df.loc[names[0]]
    assert a.title == "Song A" and a.license_flag == "NS" and a.id3_bpm == 120
    assert list(a.id3_alt_refs) == ["0003"] and list(a.id3_genre_tokens) == ["Pop", "Fun"]
    assert a.has_labels and a.n_segments == 3 and a.n_interior == 1
    assert a.duration_s == pytest.approx(3.0, abs=0.1) and a.sample_rate == 48000
    assert a.segment_labels[-1] == "outro"  # 3.5 clamped to duration
    assert not a.caption_is_junk
    assert df.loc[names[1]].caption_is_junk
    assert df.loc[names[2]].caption_is_junk and pd.isna(df.loc[names[2]].desc_path)  # missing description
    assert df.loc[names[1]].alt_family == df.loc[names[2]].alt_family  # duplicate copilot id
    assert df.loc[names[0]].alt_family == df.loc[names[3]].alt_family  # [ALT] ref
    assert df.alt_family.nunique() == 2
    assert list(df.loc[names[3]].segment_labels) == ["unlabeled", "verse"]  # 1 s tail < 2 s: not filled
