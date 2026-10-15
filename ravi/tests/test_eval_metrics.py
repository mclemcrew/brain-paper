"""Tests for ravi.eval.{metrics,seams,stats,embed,run_eval} on synthetic signals.

No model downloads: CLAP/MERT are replaced by a deterministic band-energy extractor that goes
through the real windowing / pooling / caching code of :class:`ravi.eval.embed.Extractor`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from scipy import linalg
from scipy.stats import wilcoxon

from ravi.eval import embed as E
from ravi.eval import metrics as M
from ravi.eval import run_eval as R
from ravi.eval import seams as S
from ravi.eval import stats as ST

SR = 22050
C4, E4, G4, F4, A4, B4, D5, C5, A3 = 261.63, 329.63, 392.0, 349.23, 440.0, 493.88, 587.33, 523.25, 220.0


# --------------------------------------------------------------------------- signals


def chord(freqs, dur, sr=SR, amp=0.1):
    t = np.arange(int(round(dur * sr))) / sr
    y = np.zeros_like(t)
    for f in freqs:
        for k in (1, 2, 3, 4):
            y += amp / k * np.sin(2 * np.pi * f * k * t)
    return y.astype(np.float32)


def clicks(segments, sr=SR):
    out = []
    for bpm, dur in segments:
        y = np.zeros(int(dur * sr), np.float32)
        per = int(round(sr * 60 / bpm))
        burst = (np.hanning(200) * np.sin(2 * np.pi * 1000 * np.arange(200) / sr)).astype(np.float32)
        for i in range(0, len(y) - 200, per):
            y[i : i + 200] += burst
        out.append(y)
    return np.concatenate(out)


C_PROG = np.concatenate([chord([C4, E4, G4], 2), chord([F4, A4, C5], 2), chord([G4, B4, D5], 2), chord([C4, E4, G4], 2)])


# --------------------------------------------------------------------------- FAD


def test_fad_identical_sets_is_zero():
    x = np.random.default_rng(0).normal(size=(300, 12))
    assert M.fad(x, x) == pytest.approx(0.0, abs=1e-8)


def test_fad_increases_with_mean_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(2000, 8))
    base = rng.normal(size=(2000, 8))
    vals = [M.fad(ref, base + s) for s in (0.0, 0.25, 0.5, 1.0, 2.0)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    # the mean term dominates: shift s in all 8 dims adds ~8 s^2
    assert vals[-1] - vals[0] == pytest.approx(8 * 4.0, rel=0.05)


def test_frechet_matches_scipy_sqrtm_full_rank():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(80, 6)), 1.5 * rng.normal(size=(90, 6)) + 0.3
    sx, sy = M.gaussian_stats(x), M.gaussian_stats(y)
    covmean = linalg.sqrtm(sx.cov @ sy.cov).real
    ref = (sx.mu - sy.mu) @ (sx.mu - sy.mu) + np.trace(sx.cov) + np.trace(sy.cov) - 2 * np.trace(covmean)
    assert M.fad(x, y) == pytest.approx(float(ref), rel=1e-9)


def test_frechet_rank_deficient_is_real_and_nonnegative():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(10, 40)), rng.normal(size=(12, 40))  # n < d: singular covariances
    v = M.fad(x, y)
    assert np.isfinite(v) and v >= 0
    assert M.fad(x, x) == pytest.approx(0.0, abs=1e-8)


def test_fad_accepts_precomputed_reference_stats():
    rng = np.random.default_rng(4)
    ref, gen = rng.normal(size=(500, 5)), rng.normal(size=(200, 5)) + 0.2
    assert M.fad(M.gaussian_stats(ref), gen) == pytest.approx(M.fad(ref, gen), rel=1e-12)


def _gauss_trials(d=16, n=400, shift=0.25, trials=12):
    mu = np.full(d, shift)
    ref = M.GaussianStats(np.zeros(d), np.eye(d), 10**9)  # the exact reference distribution
    gens = [np.random.default_rng(100 + s).normal(size=(n, d)) + mu for s in range(trials)]
    return ref, gens, float(mu @ mu)


def test_fad_inf_with_replacement_recovers_full_sample_fad():
    """fadtk's bootstrap (rows drawn with replacement) extrapolates to the full-sample FAD."""
    ref, gens, _ = _gauss_trials()
    res = [M.fad_inf(ref, g, replace=True, seed=i) for i, g in enumerate(gens)]
    inf = np.array([r.score for r in res])
    full = np.array([r.fad_full for r in res])
    assert np.mean(inf) == pytest.approx(np.mean(full), rel=0.03)
    assert np.median(np.abs(inf - full) / full) < 0.15


def test_fad_inf_without_replacement_removes_sample_size_bias():
    ref, gens, true = _gauss_trials()
    res = [M.fad_inf(ref, g, replace=False, seed=i, n_draws=3) for i, g in enumerate(gens)]
    inf = np.array([r.score for r in res])
    full = np.array([r.fad_full for r in res])
    assert np.mean(full) - true > 0.15  # plain FAD at n=400, d=16 is biased upwards (~1.16 vs 1.0)
    assert abs(np.mean(inf) - true) < 0.5 * (np.mean(full) - true)


def test_fad_inf_sizes_and_validation():
    g = np.random.default_rng(5).normal(size=(50, 3))
    r = M.fad_inf(g, g + 0.5, sizes=[10, 20, 30, 40, 50])
    assert [p[0] for p in r.points] == [10, 20, 30, 40, 50]
    assert r.replace is False
    with pytest.raises(ValueError):
        M.fad_inf(g, g, sizes=[10, 60])  # > N without replacement
    with pytest.raises(ValueError):
        M.fad_inf(g, g[:3])
    assert M.fad_inf(g, g + 1, seed=7).score == M.fad_inf(g, g + 1, seed=7).score  # deterministic


# --------------------------------------------------------------------------- KAD


def test_kad_identical_sets():
    x = np.random.default_rng(6).normal(size=(60, 8))
    assert M.kad(x, x, estimator="biased") == pytest.approx(0.0, abs=1e-12)
    ref = M.kad_reference(x)
    gamma = 1 / (2 * ref.bandwidth**2)
    d2 = ((x[:, None] - x[None]) ** 2).sum(-1)
    k = np.exp(-gamma * d2)
    off = (k.sum() - np.trace(k)) / (60 * 59)
    expected = -2 * M.KAD_SCALE * (1 - off) / 60  # U-statistic on identical sets (docstring)
    assert M.kad(x, x) == pytest.approx(expected, rel=1e-9)
    assert abs(M.kad(x, x)) < 2 * M.KAD_SCALE / 60


def test_kad_nonnegative_and_grows_with_shift():
    rng = np.random.default_rng(7)
    ref = rng.normal(size=(300, 8))
    kr = M.kad_reference(ref)
    vals = [M.kad(kr, rng.normal(size=(300, 8)) + s) for s in (0.0, 0.5, 1.0, 2.0)]
    assert abs(vals[0]) < 0.5 and all(v >= 0 for v in vals[1:])
    assert all(b > a for a, b in zip(vals, vals[1:]))
    for s in range(5):  # the V-statistic is >= 0 always
        y = np.random.default_rng(50 + s).normal(size=(40, 8)) * (1 + s / 4)
        assert M.kad(ref, y, estimator="biased") >= 0


def test_kad_bandwidth_from_reference_and_reuse():
    rng = np.random.default_rng(8)
    ref, gen = rng.normal(size=(200, 4)), 3 * rng.normal(size=(150, 4))
    kr = M.kad_reference(ref)
    assert kr.bandwidth == pytest.approx(M.median_pairwise_distance(ref))
    assert M.kad(kr, gen) == pytest.approx(M.kad(ref, gen), rel=1e-12)
    # a manual RBF MMD^2_u with sigma from the reference
    g = 1 / (2 * kr.bandwidth**2)
    kxx = np.exp(-g * ((ref[:, None] - ref[None]) ** 2).sum(-1))
    kyy = np.exp(-g * ((gen[:, None] - gen[None]) ** 2).sum(-1))
    kxy = np.exp(-g * ((ref[:, None] - gen[None]) ** 2).sum(-1))
    m, n = len(ref), len(gen)
    mmd = (kxx.sum() - m) / (m * (m - 1)) + (kyy.sum() - n) / (n * (n - 1)) - 2 * kxy.mean()
    assert M.kad(kr, gen) == pytest.approx(100 * mmd, rel=1e-9)
    with pytest.raises(ValueError):
        M.kad(ref, gen, kernel="nope")


# --------------------------------------------------------------------------- cosine metrics


def test_cosine_metrics_paired():
    a = np.array([[1.0, 0, 0], [0, 2.0, 0], [1, 1, 0]])
    b = np.array([[2.0, 0, 0], [0, 0, 1.0], [-1, -1, 0]])
    assert M.region_similarity(a, b) == pytest.approx([1.0, 0.0, -1.0])
    assert M.clap_text_audio_score(a, a) == pytest.approx([1, 1, 1])
    with pytest.raises(ValueError):
        M.region_similarity(a, b[:2])


def test_memorisation_check_finds_copy():
    rng = np.random.default_rng(9)
    train = rng.normal(size=(5000, 16))
    gen = rng.normal(size=(4, 16))
    gen[2] = train[4321] * 3.0  # a scaled copy: cosine 1
    gen[3] = train[17] + 0.05 * rng.normal(size=16)
    res = M.memorisation_check(gen, train, thresh=0.95)
    assert res.nearest[2] == 4321 and res.max_cos[2] == pytest.approx(1.0)
    assert res.nearest[3] == 17 and res.flagged[3]
    assert not res.flagged[0] and not res.flagged[1]
    assert res.max_cos[0] < 0.95


# --------------------------------------------------------------------------- seams


def test_checkerboard_kernel():
    k = S.checkerboard_kernel(5)
    assert k.shape == (10, 10)
    assert np.abs(k).sum() == pytest.approx(1.0)
    assert k[0, 0] > 0 and k[0, -1] < 0 and k.sum() == pytest.approx(0.0, abs=1e-12)


def test_seam_score_detects_hard_cut():
    a = chord([C4, E4, G4], 10)
    b = chord([330.0, 415.3, 523.25], 10)
    smooth = np.concatenate([a, a])
    cut = np.concatenate([a, b])
    s_smooth = S.seam_score(smooth, SR, [10.0])[0]
    s_cut = S.seam_score(cut, SR, [10.0])[0]
    assert s_cut > 0.2 and abs(s_smooth) < 0.05 and s_cut > s_smooth + 0.2
    # away from the seam the cut track has no peak
    assert S.seam_score(cut, SR, [5.0])[0] < 0.05
    # novelty frame rate
    assert S.novelty_curve(cut, SR).shape[0] == pytest.approx(200, abs=2)


def test_seam_delta_zero_for_identical_and_positive_for_new_seam():
    a, b = chord([C4, E4, G4], 8), chord([330.0, 415.3, 523.25], 8)
    orig = np.concatenate([a, a])
    gen = np.concatenate([a, b])
    assert S.seam_delta(orig, orig, SR, [8.0]) == pytest.approx([0.0], abs=1e-12)
    assert S.seam_delta(gen, orig, SR, [8.0])[0] > 0.2
    # a real boundary in the original is subtracted
    assert S.seam_delta(gen, gen, SR, [8.0]) == pytest.approx([0.0], abs=1e-12)
    # stereo input is downmixed
    st = np.stack([orig, orig], axis=1)
    assert S.seam_score(st, SR, [8.0]) == pytest.approx(S.seam_score(orig, SR, [8.0]))


def test_beat_regularity_click_track_vs_tempo_jump():
    steady = clicks([(120, 20)])
    jump = clicks([(120, 10), (80, 10)])
    cv_steady = S.beat_regularity(steady, SR, [10.0])[0]
    cv_jump = S.beat_regularity(jump, SR, [10.0])[0]
    assert cv_steady < 0.05
    assert cv_jump > 0.1 and cv_jump > 3 * cv_steady
    # the global-tempo tracker keeps a constant period across the jump (why "local" is default)
    assert S.beat_regularity(jump, SR, [10.0], tempo="global")[0] < 0.05
    # fewer than 3 beats in the window -> NaN
    assert np.isnan(S.beat_regularity(steady, SR, [10.0], beats=np.array([9.0, 10.0]))[0])
    # metrical level does not matter for the CV
    b = np.arange(0, 20, 0.5)
    assert S.beat_regularity(steady, SR, [10.0], beats=b)[0] == pytest.approx(
        S.beat_regularity(steady, SR, [10.0], beats=b[::2])[0], abs=1e-12)


def test_estimate_key_on_chords():
    k = S.estimate_key(C_PROG, SR)
    assert k.key == "C major" and k.confidence >= S.KEY_CONF_GATE and k.r_best >= S.KEY_MIN_R
    am = S.estimate_key(chord([A3, C4, E4], 4), SR)
    assert am.key == "A minor"
    assert S.estimate_key(np.zeros(SR * 2, np.float32), SR).key is None


def test_key_agreement_major_vs_minor_triad():
    assert S.key_agreement(chord([C4, E4, G4], 4), C_PROG, SR)[0] is True
    agree, conf = S.key_agreement(chord([A3, C4, E4], 4), C_PROG, SR)
    assert agree is False and conf >= 1.1
    # gated: noise context has no reliable key
    noise = (0.1 * np.random.default_rng(0).standard_normal(SR * 4)).astype(np.float32)
    assert S.key_agreement(C_PROG, noise, SR)[0] is None
    # gated by the ratio alone: a lone triad context is below 1.1
    agree, conf = S.key_agreement(C_PROG, chord([C4, E4, G4], 4), SR, conf_gate=10.0)
    assert agree is None


# --------------------------------------------------------------------------- stats


def test_paired_compare_known_data():
    rng = np.random.default_rng(10)
    b = rng.normal(size=40)
    a = b + 1.0 + 0.1 * rng.normal(size=40)
    r = ST.paired_compare(a, b, n_boot=2000)
    assert r["n"] == 40 and r["n_nonzero"] == 40
    assert r["median_diff"] == pytest.approx(np.median(a - b))
    assert 0.9 < r["ci_low"] <= r["median_diff"] <= r["ci_high"] < 1.1
    assert r["p_greater"] < 1e-6 and r["p_less"] > 0.99
    assert r["p_two_sided"] == pytest.approx(wilcoxon(a - b).pvalue)
    assert r["p_greater"] == pytest.approx(wilcoxon(a, b, alternative="greater").pvalue)
    # small exact case: d = [1, 2, 3, 4, 5] -> one-sided exact p = 1/32
    r = ST.paired_compare([1, 2, 3, 4, 5], [0, 0, 0, 0, 0])
    assert r["p_greater"] == pytest.approx(1 / 32) and r["p_two_sided"] == pytest.approx(2 / 32)


def test_paired_compare_nan_and_ties():
    r = ST.paired_compare([1.0, np.nan, 3.0, 2.0], [1.0, 5.0, np.nan, 2.0])
    assert r["n"] == 2 and r["n_nonzero"] == 0
    assert np.isnan(r["p_two_sided"]) and r["median_diff"] == 0.0
    with pytest.raises(ValueError):
        ST.paired_compare([1, 2], [1])
    a = np.arange(30.0)
    assert ST.paired_compare(a + 1, a, n_boot=500) == ST.paired_compare(a + 1, a, n_boot=500)


def test_holm():
    adj = ST.holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    adj = ST.holm([0.5, np.nan, 0.01])
    assert adj[0] == pytest.approx(0.5) and np.isnan(adj[1]) and adj[2] == pytest.approx(0.02)
    assert ST.holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])  # 2 x 0.8 capped at 1, then monotone
    assert ST.holm([0.04, 0.03]) == pytest.approx([0.06, 0.06])


# --------------------------------------------------------------------------- embed (fake model)


class FakeExtractor(E.Extractor):
    """Log band energies of each window: deterministic, cheap, spectrally meaningful."""

    name = "fake"
    sr = 8000
    normalize_pooled = True

    def __init__(self, cache_dir=None, window_s=2.0, hop_s=1.0, tag="fake"):
        super().__init__(window_s, hop_s, cache_dir, batch_size=4)
        self.name = tag
        self.calls = 0
        self.text_calls = 0

    @property
    def dim(self):
        return 8

    def _embed_windows(self, windows):
        self.calls += 1
        lens = {w.shape[0] for w in windows}
        assert len(lens) == 1, "windows in one batch must share a length"
        out = []
        for w in windows:
            spec = np.abs(np.fft.rfft(w * np.hanning(w.shape[0])))
            v = np.log1p(np.array([b.mean() for b in np.array_split(spec, 8)]))
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.stack(out)

    def embed_text(self, texts):
        self.text_calls += 1
        out = []
        for t in texts:
            v = np.zeros(8)
            for i, ch in enumerate(t.encode()):
                v[(ch + i) % 8] += 1
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.stack(out)


def test_window_starts():
    assert E.window_starts(5, 10, 3) == [0]
    assert E.window_starts(10, 10, 3) == [0]
    assert E.window_starts(25, 10, 5) == [0, 5, 10, 15]
    assert E.window_starts(27, 10, 5) == [0, 5, 10, 15, 17]
    with pytest.raises(ValueError):
        E.window_starts(0, 10, 5)


def test_extractor_windows_pool_and_cache(tmp_path):
    ex = FakeExtractor(cache_dir=tmp_path / "cache")
    t = np.arange(int(5.5 * 16000)) / 16000
    y = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    ch = ex.embed_chunks([y], sr=16000)[0]
    assert ch.shape == (5, 8)  # starts 0,1,2,3 s + an end-aligned window at 3.5 s
    calls = ex.calls
    again = ex.embed_chunks([y], sr=16000)[0]
    assert ex.calls == calls and np.array_equal(ch, again)  # served from the cache
    wav = tmp_path / "x.wav"
    sf.write(wav, np.stack([y, y], 1), 16000, subtype="FLOAT")
    from_file = ex.embed([wav])
    assert from_file.shape == (1, 8) and np.linalg.norm(from_file[0]) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(from_file[0], ex.embed([y], sr=16000)[0], atol=1e-5)
    files = list((tmp_path / "cache" / ex.cache_id).glob("*.npz"))
    assert len(files) == 2  # one array key, one file key
    other = FakeExtractor(cache_dir=tmp_path / "cache", hop_s=0.5)
    assert other.cache_id != ex.cache_id
    with pytest.raises(ValueError):
        ex.embed([y])  # array without sr


def test_real_extractor_configs_without_models():
    clap = E.ClapExtractor()
    mert = E.MertExtractor(layer=4)
    assert clap.sr == 48000 and clap.window_s == 10.0 and clap.dim == 512
    assert mert.sr == 24000 and mert.window_s == 5.0 and mert.config()["layer"] == 4
    assert clap.cache_id.startswith("clap-music-") and mert.cache_id.startswith("mert-v1-95m-")
    with pytest.raises(ValueError):
        E.ClapExtractor(window_s=12.0)
    with pytest.raises(ValueError):
        E.MertExtractor(layer=13)
    with pytest.raises(ValueError):
        E.get_extractor("vggish")


# --------------------------------------------------------------------------- run_eval end to end

EVAL_SR = 16000


def _track(seed: int, dur: float = 14.0) -> np.ndarray:
    """A short stereo 'song': four 3.5 s chords with a soft click pulse."""
    roots = [[C4, E4, G4], [F4, A4, C5], [G4, B4, D5], [A3, C4, E4]]
    rng = np.random.default_rng(seed)
    order = rng.permutation(4)
    y = np.concatenate([chord([f * (1 + 0.02 * seed) for f in roots[i]], dur / 4, sr=EVAL_SR) for i in order])
    y = y + 0.5 * clicks([(100 + 10 * seed, dur)], sr=EVAL_SR)[: y.size]
    return np.stack([y, 0.9 * y], 1).astype(np.float32)


def _write_region(d: Path, stem: str, ctx: np.ndarray, gen: np.ndarray, m0: int, m1: int, track: str, idx: int):
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / f"{stem}_orig.wav", ctx, EVAL_SR, subtype="FLOAT")
    sf.write(d / f"{stem}_spliced.wav", gen, EVAL_SR, subtype="FLOAT")
    sf.write(d / f"{stem}_raw.wav", gen, EVAL_SR, subtype="FLOAT")
    meta = {
        "tool": "ravi.eval.sa3_infer", "command": "inpaint", "track_id": track,
        "section": {"index": idx, "label": "verse", "start_s": m0 / EVAL_SR + 1, "end_s": m1 / EVAL_SR - 1},
        "mask": {"start_s": m0 / EVAL_SR, "end_s": m1 / EVAL_SR, "start_sample": m0, "end_sample": m1},
        "context": {"start_s": 0.0, "end_s": ctx.shape[0] / EVAL_SR, "start_sample": 0, "end_sample": ctx.shape[0]},
        "mask_in_context": {"start_s": m0 / EVAL_SR, "end_s": m1 / EVAL_SR, "start_sample": m0, "end_sample": m1},
    }
    (d / f"{stem}.json").write_text(json.dumps(meta))


def _layout(tmp_path: Path) -> dict[str, Path]:
    from ravi.eval.masks import splice

    root = tmp_path / "eval"
    test_audio = tmp_path / "test_audio"
    train = tmp_path / "train"
    caps = tmp_path / "captions"
    for p in (test_audio, train, caps):
        p.mkdir(parents=True)
    tracks = [f"t{i}" for i in range(3)]
    rng = np.random.default_rng(0)
    for i, tid in enumerate(tracks):
        x = _track(i)
        sf.write(test_audio / f"{tid}.wav", x, EVAL_SR, subtype="FLOAT")
        (caps / f"{tid}.txt").write_text(f"rvkr␞calm chords {i}␞Pop", encoding="utf-8")
        m0, m1 = int(4.0 * EVAL_SR), int(9.0 * EVAL_SR)
        stem = f"{tid}_sec{1}_verse_{m0 / EVAL_SR:.1f}-{m1 / EVAL_SR:.1f}"
        noise = (0.2 * rng.standard_normal((m1 - m0, 2))).astype(np.float32)
        near = x[m0:m1] + (0.01 * rng.standard_normal((m1 - m0, 2))).astype(np.float32)
        _write_region(root / "base" / "inpaint", stem, x, splice(x, noise, m0, m1, 800), m0, m1, tid, 1)
        _write_region(root / "B" / "inpaint", stem, x, splice(x, near, m0, m1, 800), m0, m1, tid, 1)
    for i in range(4):
        sf.write(train / f"tr{i}.wav", _track(10 + i), EVAL_SR, subtype="FLOAT")
    (tmp_path / "splits.json").write_text(json.dumps({"train": [f"tr{i}" for i in range(4)], "val": [], "test": tracks}))
    for cond, scale in (("base", 1.0), ("B", 0.2)):
        g = root / cond / "gen"
        g.mkdir(parents=True)
        for s in range(3):
            y = _track(20 + s, 6.0) if cond == "B" else (scale * rng.standard_normal((6 * EVAL_SR, 2))).astype(np.float32)
            stem = f"{s}_calm-chords-abc{s}"
            sf.write(g / f"{stem}.wav", y, EVAL_SR, subtype="FLOAT")
            (g / f"{stem}.json").write_text(json.dumps({"prompt": f"rvkr␞calm chords {s}", "prompt_rendered": f"rvkr, calm chords {s}", "seed": s}))
    return {"root": root, "test_audio": test_audio, "train": train, "caps": caps, "splits": tmp_path / "splits.json"}


def _argv(p: dict[str, Path], *extra: str) -> list[str]:
    return ["--eval-root", str(p["root"]), "--test-audio", str(p["test_audio"]), "--train-dir", str(p["train"]),
            "--splits", str(p["splits"]), "--test-captions", str(p["caps"]), "--extractors", "clap,mert",
            "--n-boot", "200", *extra]


def _factory(made: dict):
    def f(name, args):
        ex = FakeExtractor(cache_dir=args.cache_dir, tag=f"fake-{name}")
        made[name] = ex
        return ex
    return f


def test_run_eval_end_to_end(tmp_path):
    p = _layout(tmp_path)
    made: dict = {}
    assert R.main(_argv(p), extractor_factory=_factory(made)) == 0
    root = p["root"]
    reg = pd.read_parquet(root / "metrics_regions.parquet")
    assert sorted(reg["condition"].unique()) == ["B", "base", "lower", "upper"]
    assert len(reg) == 4 * 3
    up = reg[reg.condition == "upper"]
    assert np.allclose(up["region_sim_clap"], 1.0) and np.allclose(up["seam_delta"], 0.0)
    assert np.allclose(up["beat_cv_delta"].fillna(0.0), 0.0)
    for c in ("region_sim_mert", "seam_delta_start", "seam_delta_end", "beat_cv", "key_conf_orig", "key_agree"):
        assert c in reg.columns
    by = reg.set_index(["condition", "track_id"])
    for t in ("t0", "t1", "t2"):
        assert by.loc[("B", t), "region_sim_clap"] > by.loc[("base", t), "region_sim_clap"]
        assert by.loc[("lower", t), "region_sim_clap"] < 1.0
    low = reg[reg.condition == "lower"]
    assert low["lower_donor"].str.startswith(("t1", "t2", "t0")).all()
    assert (low.set_index("track_id")["lower_donor"].str.split(" ").str[0] != low.set_index("track_id").index).all()

    gen = pd.read_parquet(root / "metrics_gen.parquet")
    assert sorted(gen["condition"].unique()) == ["B", "base", "test_orig"]
    assert gen["clap_text"].notna().all()
    assert {"memo_max_clap", "memo_track_mert", "memo_flag_clap"} <= set(gen.columns)
    assert set(gen["memo_track_clap"]) <= {f"tr{i}" for i in range(4)}

    summ = pd.read_csv(root / "metrics_summary.csv").set_index("condition")
    assert list(summ.index) == ["base", "B", "upper", "lower", "test_orig"]
    for c in ("fad_clap", "fad_inf_clap", "kad_mert", "region_sim_clap_mean", "clap_text_mean"):
        assert c in summ.columns
    assert summ.loc["base", "n_regions"] == 3 and summ.loc["base", "n_gen"] == 3
    assert summ.loc["B", "fad_clap"] < summ.loc["base", "fad_clap"]  # B's clips look like the corpus

    comp = pd.read_csv(root / "comparisons.csv")
    rs = comp[(comp.metric == "region_sim_clap")]
    pairs = {(a, b) for a, b in zip(rs.cond_a, rs.cond_b)}
    assert ("B", "base") in pairs and ("upper", "base") in pairs and ("lower", "base") in pairs
    assert ("B", "upper") in pairs and ("upper", "lower") in pairs and len(rs) == 6
    row = rs[(rs.cond_a == "B") & (rs.cond_b == "base")].iloc[0]
    assert row.n == 3 and row.median_diff > 0 and row.p_a_better == pytest.approx(1 / 8)
    assert set(comp.metric) >= {"region_sim_clap", "region_sim_mert", "seam_delta", "beat_cv", "clap_text"}
    t2m = comp[comp.metric == "clap_text"]
    assert len(t2m) == 1 and t2m.iloc[0].cond_a == "B" and t2m.iloc[0].n == 3
    assert "p_holm" in comp.columns
    meta = json.loads((root / "metrics_meta.json").read_text())
    assert meta["reference"]["clap"]["n_files"] == 4 and meta["fad_inf"]["replace"] is False

    # deterministic, and the second run is served from the embedding cache
    first = {f: (root / f).read_bytes() for f in ("metrics_summary.csv", "comparisons.csv")}
    calls = {k: v.calls for k, v in made.items()}
    made2: dict = {}
    assert R.main(_argv(p), extractor_factory=_factory(made2)) == 0
    assert {f: (root / f).read_bytes() for f in first} == first
    assert all(v.calls == 0 for v in made2.values()) and calls["clap"] > 0
    assert pd.read_parquet(root / "metrics_regions.parquet").equals(reg)


def test_run_eval_limit_and_guards(tmp_path):
    p = _layout(tmp_path)
    out = tmp_path / "out"
    assert R.main(_argv(p, "--limit", "1", "--no-anchors", "--out-dir", str(out)), extractor_factory=_factory({})) == 0
    reg = pd.read_parquet(out / "metrics_regions.parquet")
    assert sorted(reg["condition"]) == ["B", "base"] and reg["track_id"].nunique() == 1
    gen = pd.read_parquet(out / "metrics_gen.parquet")
    assert (gen.groupby("condition").size() == 1).all()
    # a training id that is also a test id is refused
    sp = json.loads(p["splits"].read_text())
    sp["train"].append("t0")
    p["splits"].write_text(json.dumps(sp))
    with pytest.raises(SystemExit, match="also in val/test"):
        R.main(_argv(p), extractor_factory=_factory({}))
    # a reserved condition name is refused
    (p["root"] / "upper" / "inpaint").mkdir(parents=True)
    with pytest.raises(SystemExit, match="reserved"):
        R.main(_argv(p), extractor_factory=_factory({}))


def test_run_eval_strength_sweep_and_mask_fallback(tmp_path):
    p = _layout(tmp_path)
    root = p["root"]
    # B's sweep: move inpaint/ files into strength0.5 and strength1
    src = root / "B" / "inpaint"
    files = sorted(src.iterdir())
    for s in ("strength0.5", "strength1"):
        (src / s).mkdir()
        for f in files:
            (src / s / f.name).write_bytes(f.read_bytes())
    for f in files:
        f.unlink()
    # drop mask_in_context from one base sidecar: falls back to mask - context start
    js = sorted((root / "base" / "inpaint").glob("*.json"))[0]
    meta = json.loads(js.read_text())
    meta.pop("mask_in_context")
    js.write_text(json.dumps(meta))
    conds = [c.name for c in R.discover_conditions(root)]
    assert conds == ["B", "B@strength0.5", "B@strength1", "base"]  # B's gen/ is not swept
    regs = R.read_regions(root / "base" / "inpaint", "spliced")
    r = regs[js.stem]
    assert (r.m0, r.m1) == (int(4.0 * EVAL_SR), int(9.0 * EVAL_SR))
    assert R.main(_argv(p, "--extractors", "clap"), extractor_factory=_factory({})) == 0
    summ = pd.read_csv(root / "metrics_summary.csv")
    assert list(summ["condition"])[:4] == ["base", "B", "B@strength0.5", "B@strength1"]
