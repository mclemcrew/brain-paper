"""Optional: runs only when the real corpus directories exist on this machine."""

import os
from pathlib import Path

import pytest

AUDIO = Path(os.environ.get("RAVI_AUDIO_DIR", "~/Downloads/ravi_dataset")).expanduser()
DESC = Path(os.environ.get("RAVI_DESC_DIR", "~/Downloads/descriptions")).expanduser()
LABELS = Path(os.environ.get("RAVI_LABELS_DIR", "~/Downloads/labels")).expanduser()

pytestmark = pytest.mark.skipif(
    not (AUDIO.is_dir() and DESC.is_dir() and LABELS.is_dir()), reason="real corpus directories not present"
)


@pytest.fixture(scope="module")
def manifest():
    from ravi.data.build_manifest import build_manifest

    return build_manifest(AUDIO, DESC, LABELS)


def test_counts(manifest):
    df = manifest
    print(f"rows={len(df)} has_labels={int(df.has_labels.sum())} junk={int(df.caption_is_junk.sum())} "
          f"families={df.alt_family.nunique()}")
    assert len(df) == 725
    assert abs(int(df.has_labels.sum()) - 673) <= 2
    assert abs(int(df.caption_is_junk.sum()) - 53) <= 2
    assert df.track_id.is_unique
    assert (df.sample_rate == 48000).all()


def test_duplicate_ids_share_family(manifest):
    for cid in ("0207", "0564"):
        fams = manifest.loc[manifest.copilot_id == cid, "alt_family"]
        assert len(fams) == 2 and fams.nunique() == 1


def test_splits_on_real_data(manifest):
    from ravi.data.splits import make_splits

    s = make_splits(manifest)  # asserts invariants internally
    assert len(s["test"]) >= 100
