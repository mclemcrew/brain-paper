import numpy as np
import pandas as pd
import pytest

from ravi.data.splits import GENRES, _apportion, check_splits, coarse_genre, eligible_mask, make_splits

TAGS = ["Rock", "Electronic", "Folk", "Ambient", "Jazz", "Cinematic", "Pop", "No Audio"]


def synthetic_manifest(n_fam=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for fam in range(n_fam):
        size = int(rng.choice([1, 1, 1, 1, 2, 3, 6]))
        tag = TAGS[int(rng.integers(len(TAGS)))]
        for k in range(size):
            junk = tag == "No Audio"
            has = (not junk) and rng.random() < 0.95
            nseg = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.05, 0.05, 0.3, 0.3, 0.2, 0.1])) if has else 0
            rows.append(
                dict(
                    track_id=f"{fam:04d}_{k}",
                    alt_family=fam,
                    human_genre_tag=tag,
                    caption_is_junk=junk,
                    has_labels=has,
                    n_segments=nseg,
                    n_interior=int(rng.integers(1, nseg - 1)) if nseg >= 3 and rng.random() < 0.9 else 0,
                    duration_s=float(rng.uniform(15, 90)),
                )
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("seed", [20261014, 1, 2, 3])
def test_split_invariants(seed):
    df = synthetic_manifest(seed=seed)
    s = make_splits(df, seed=seed)
    check_splits(df, s)  # also run inside make_splits
    split_of = {t: k for k in ("train", "val", "test") for t in s[k]}
    fam_split = df.assign(split=df.track_id.map(split_of)).groupby("alt_family").split.nunique()
    assert (fam_split == 1).all()
    el = dict(zip(df.track_id, eligible_mask(df)))
    assert all(el[t] for t in s["test"] + s["val"])
    # every family in val/test is wholly eligible
    for k in ("val", "test"):
        fams = set(df[df.track_id.isin(s[k])].alt_family)
        assert eligible_mask(df[df.alt_family.isin(fams)]).all()
    n = len(df)
    assert abs(len(s["test"]) - round(0.15 * n)) <= 2
    assert abs(len(s["val"]) - round(0.05 * n)) <= 2
    assert len(s["train"]) + len(s["val"]) + len(s["test"]) == n


def test_split_is_deterministic():
    df = synthetic_manifest()
    assert make_splits(df, seed=7) == make_splits(df, seed=7)
    assert make_splits(df, seed=7)["test"] != make_splits(df, seed=8)["test"]


def test_check_splits_catches_family_leak():
    df = pd.DataFrame(dict(
        track_id=["a", "b", "c"], alt_family=[0, 0, 1], has_labels=True, n_segments=4,
        n_interior=1, duration_s=30.0, human_genre_tag="Rock", caption_is_junk=False,
    ))
    with pytest.raises(AssertionError, match="span"):
        check_splits(df, {"train": ["a", "c"], "val": [], "test": ["b"]})


def test_check_splits_catches_ineligible_test():
    df = pd.DataFrame(dict(
        track_id=["a", "b"], alt_family=[0, 1], has_labels=[True, False], n_segments=[4, 0],
        n_interior=[1, 0], duration_s=30.0, human_genre_tag="Rock", caption_is_junk=False,
    ))
    with pytest.raises(AssertionError, match="ineligible"):
        check_splits(df, {"train": ["a"], "val": [], "test": ["b"]})


def test_family_with_one_ineligible_member_stays_in_train():
    df = synthetic_manifest()
    bad_fam = df.alt_family.max() + 1
    extra = pd.DataFrame([
        dict(track_id="x1", alt_family=bad_fam, human_genre_tag="Rock", caption_is_junk=False,
             has_labels=True, n_segments=5, n_interior=2, duration_s=40.0),
        dict(track_id="x2", alt_family=bad_fam, human_genre_tag="Rock", caption_is_junk=False,
             has_labels=True, n_segments=5, n_interior=2, duration_s=10.0),  # too short
    ])
    df = pd.concat([df, extra], ignore_index=True)
    for seed in range(5):
        s = make_splits(df, seed=seed)
        assert {"x1", "x2"} <= set(s["train"])


@pytest.mark.parametrize(
    "tag,bucket",
    [("Rock", "rock"), ("Indie Rock", "rock"), ("Rocksteady", "pop/other"), ("Electro-Rock", "rock"),
     ("Chillwave", "electronic"), ("Folktronica", "electronic"), ("Folk", "folk/acoustic"),
     ("Latin Jazz", "jazz"), ("Contemporary Classical", "classical/cinematic"), ("Cinematic", "classical/cinematic"),
     ("Dark Ambient", "ambient"), ("Pop", "pop/other"), ("No Audio", "pop/other"), ("", "unknown")],
)
def test_coarse_genre(tag, bucket):
    assert coarse_genre(tag) == bucket
    assert coarse_genre(tag, junk=True) == "unknown"
    assert bucket in GENRES


def test_apportion_respects_caps():
    q = _apportion(10, {"a": 0.5, "b": 0.5}, {"a": 2, "b": 100})
    assert q == {"a": 2, "b": 8}
    assert sum(_apportion(10, {"a": 1, "b": 1}, {"a": 3, "b": 3}).values()) == 6
