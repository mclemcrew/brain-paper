"""Tests for ravi.train.caption_aug (no torch needed)."""

from __future__ import annotations

import itertools
import pickle
from collections import Counter

import numpy as np
import pytest

from ravi.train import caption_aug as ca
from ravi.train.caption_aug import CaptionAugConfig, CaptionAugHook, augment_caption, split_fields

CAPTION = "rvkr, Upbeat Acoustic Pop, Ukulele And Claps, Bright"
N = 10_000


def draws(caption, cfg, seed=0, n=N):
    rng = np.random.default_rng(seed)
    return [augment_caption(caption, rng, cfg) for _ in range(n)]


def fields(s):
    return [f.strip() for f in s.split(",")] if s else []


def test_deterministic_with_seed():
    cfg = CaptionAugConfig()
    assert draws(CAPTION, cfg, seed=7, n=200) == draws(CAPTION, cfg, seed=7, n=200)
    assert draws(CAPTION, cfg, seed=7, n=200) != draws(CAPTION, cfg, seed=8, n=200)


def test_trigger_preserved_and_fields_conserved():
    cfg = CaptionAugConfig(p_empty=0.1)
    orig = fields(CAPTION)
    for out in draws(CAPTION, cfg):
        if out == "":
            continue
        f = fields(out)
        assert f[0] == "rvkr"
        rest = [x.lower() for x in f[1:]]
        assert len(rest) in (len(orig) - 1, len(orig) - 2)
        assert set(rest) <= {x.lower() for x in orig[1:]}
        assert len(set(rest)) == len(rest)


def test_default_has_no_empty_caption_because_upstream_does_cfg_dropout():
    # cfg_dropout_prob=0.1 in stable_audio_3/training/diffusion.py:55 / dit.py:441-450
    assert CaptionAugConfig().p_empty == 0.0
    assert "" not in draws(CAPTION, CaptionAugConfig(), n=2000)


def _rate(xs):
    return sum(xs) / len(xs)


def test_probabilities_approximately_honoured():
    cfg = CaptionAugConfig(p_empty=0.1, p_drop_field=0.1, p_lowercase=0.5)
    outs = draws(CAPTION, cfg, seed=123)
    n_rest = len(fields(CAPTION)) - 1
    empty = [o == "" for o in outs]
    kept = [o for o in outs if o]
    dropped = [len(fields(o)) - 1 < n_rest for o in kept]
    lowered = [all(x == x.lower() for x in fields(o)[1:]) for o in kept]
    # 10k draws: binomial sd <= 0.005, so +-0.02 is ~4 sd
    assert abs(_rate(empty) - 0.1) < 0.015
    assert abs(_rate(dropped) - 0.1) < 0.015
    assert abs(_rate(lowered) - 0.5) < 0.02


def test_shuffle_uniform_over_permutations():
    cfg = CaptionAugConfig(p_drop_field=0.0, p_lowercase=0.0)
    outs = draws("rvkr, a, b, c", cfg, seed=5)
    counts = Counter(tuple(fields(o)[1:]) for o in outs)
    assert set(counts) == set(itertools.permutations(["a", "b", "c"]))
    for c in counts.values():
        assert abs(c / N - 1 / 6) < 0.02


def test_drop_is_uniform_over_non_trigger_fields():
    cfg = CaptionAugConfig(p_drop_field=1.0, p_lowercase=0.0)
    outs = draws("rvkr, a, b, c", cfg, seed=9)
    missing = Counter(({"a", "b", "c"} - set(fields(o)[1:])).pop() for o in outs)
    for c in missing.values():
        assert abs(c / N - 1 / 3) < 0.02


def test_trigger_never_lowercased_or_dropped():
    cfg = CaptionAugConfig(p_drop_field=1.0, p_lowercase=1.0)
    for out in draws("RVKR, A, B", cfg, n=500):
        assert fields(out)[0] == "RVKR"


def test_trigger_only_caption():
    cfg = CaptionAugConfig(p_drop_field=1.0, p_lowercase=1.0)
    assert set(draws("rvkr", cfg, n=100)) == {"rvkr"}


def test_atomic_sections_tail_kept_in_order():
    cap = "rvkr, calm piano, strings, sections: intro, verse, transition, verse, outro"
    assert split_fields(cap, ("sections:",))[-1] == "sections: intro, verse, transition, verse, outro"
    cfg = CaptionAugConfig(p_drop_field=0.0)
    for out in draws(cap, cfg, n=500):
        assert "sections: intro, verse, transition, verse, outro" in out


def test_disabled_is_identity():
    cfg = CaptionAugConfig(enabled=False)
    assert augment_caption("rvkr,a ,  b", np.random.default_rng(0), cfg) == "rvkr,a ,  b"


def test_whitespace_normalised():
    cfg = CaptionAugConfig(shuffle=False, p_lowercase=0.0, p_drop_field=0.0)
    assert augment_caption("rvkr,a ,  b,,", np.random.default_rng(0), cfg) == "rvkr, a, b"


def test_config_validation():
    with pytest.raises(ValueError):
        CaptionAugConfig(p_lowercase=1.5)
    with pytest.raises(ValueError):
        CaptionAugConfig.from_dict({"p_shuffle": 0.5})
    cfg = CaptionAugConfig.from_dict({"atomic_tail_prefixes": "sections:"})
    assert cfg.atomic_tail_prefixes == ("sections:",)
    assert CaptionAugConfig.from_dict(CaptionAugConfig().to_dict()) == CaptionAugConfig()


# --------------------------------------------------------------------------- hook


def test_hook_reads_sibling_txt_like_upstream(tmp_path, monkeypatch):
    wav = tmp_path / "0915_copilot.mp3.wav"
    wav.write_bytes(b"")
    (tmp_path / "0915_copilot.mp3.txt").write_text("  rvkr, a, b \n")
    hook = CaptionAugHook(CaptionAugConfig())
    # main process (demo batch): unaugmented, stripped like train_lora.py:81
    monkeypatch.setattr(ca, "_in_dataloader_worker", lambda: False)
    assert hook({"path": str(wav)}, None) == {"prompt": "rvkr, a, b"}
    # missing caption -> upstream reject marker
    assert hook({"path": str(tmp_path / "nope.wav")}, None) == {"__reject__": True}
    # worker: augmented, trigger kept
    monkeypatch.setattr(ca, "_in_dataloader_worker", lambda: True)
    np.random.seed(0)
    outs = {hook({"path": str(wav)}, None)["prompt"] for _ in range(200)}
    assert all(o.startswith("rvkr") for o in outs)
    assert len(outs) > 1


def test_hook_worker_stream_follows_numpy_global_seed(tmp_path, monkeypatch):
    wav = tmp_path / "x.wav"
    (tmp_path / "x.txt").write_text(CAPTION)
    monkeypatch.setattr(ca, "_in_dataloader_worker", lambda: True)
    hook = CaptionAugHook({"seed": 3})

    def stream(global_seed):
        np.random.seed(global_seed)
        return [hook({"path": str(wav)})["prompt"] for _ in range(50)]

    assert stream(1) == stream(1)
    assert stream(1) != stream(2)


def test_hook_pickles():
    hook = CaptionAugHook({"p_lowercase": 0.25})
    clone = pickle.loads(pickle.dumps(hook))
    assert clone.cfg == hook.cfg


def test_verify_upstream_caption_fn(tmp_path):
    good = tmp_path / "train_lora.py"
    good.write_text("from pathlib import Path\n\n\n" + ca.UPSTREAM_CAPTION_FN_SOURCE)
    ca.verify_upstream_caption_fn(good)
    bad = tmp_path / "bad.py"
    bad.write_text(ca.UPSTREAM_CAPTION_FN_SOURCE.replace(".strip()", ""))
    with pytest.raises(RuntimeError):
        ca.verify_upstream_caption_fn(bad)


def test_patch_train_lora_module():
    class M:
        def caption_metadata_fn(info, audio):  # noqa: N805
            return {}

    hook = ca.patch_train_lora_module(M, CaptionAugConfig())
    assert M.caption_metadata_fn is hook


def test_patch_pre_encoded_dataset_augments_prompt_once(monkeypatch):
    monkeypatch.setattr(ca, "_in_dataloader_worker", lambda: True)

    class DS:
        def __getitem__(self, idx):
            return "latents", {"prompt": "rvkr, a, b, c"}

    ca.patch_pre_encoded_dataset(DS, CaptionAugConfig(p_drop_field=0.0, p_lowercase=0.0))
    ca.patch_pre_encoded_dataset(DS, CaptionAugConfig())  # idempotent
    np.random.seed(0)
    outs = {DS()[0][1]["prompt"] for _ in range(100)}
    assert all(o.startswith("rvkr, ") and len(fields(o)) == 4 for o in outs)
    assert len(outs) > 1
