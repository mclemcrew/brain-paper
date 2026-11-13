import copy
import json

import pytest

from ravi.local.store import atomic_json, digest
from ravi.eval.render_provenance import validate_render_evidence, historical_reuse_allowed


def fixture(tmp_path):
    job = tmp_path / "jobs/testjob"
    job.mkdir(parents=True)
    (job / "render.wav").write_bytes(b"existing-audio")
    effective = {"prompt_sent": "rvkr, Piano", "seconds": 30, "seed": 4, "adapter_path": None,
                 "inference_steps": 32, "cfg": 1., "precision": "fp32", "cot": "off",
                 "sampling": {"min_tokens": 751, "max_tokens": 751}, "semantic_timing": {}}
    atomic_json(job / "effective-inference.json", effective)
    row = {"model": "yue2", "prompt_id": "dev1", "prompt": "Piano", "family": "family1",
           "role": "development", "seconds": 30, "checkpoint_id": None, "checkpoint_step": 0,
           "condition": "original", "effective_prompt": "rvkr, Piano", "seed": 4,
           "path": str(job / "render.wav"), "effective_config_path": str(job / "effective-inference.json"),
           "job_id": "testjob", "sha256": digest(job / "render.wav"),
           "inference_settings": {k: effective[k] for k in ("inference_steps", "cfg", "precision", "cot", "sampling")}}
    prompt = {"id": "dev1", "prompt": "Piano", "family": "family1", "role": "development"}
    return row, prompt, {"render_seconds": 30, "render_seeds": [4]}, effective


def test_legacy_reuse_requires_explicit_decision(tmp_path):
    row, prompt, config, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="explicit"):
        validate_render_evidence(tmp_path, row, prompt, config, "yue2", None)
    validate_render_evidence(tmp_path, row, prompt, config, "yue2", None, allow_historical=True)


@pytest.mark.parametrize("change", ["prompt", "sampler", "text-only", "config"])
def test_same_audio_hash_does_not_hide_changed_generation_contract(tmp_path, change):
    row, prompt, config, effective = fixture(tmp_path)
    if change == "prompt": row["prompt"] = "Drums"
    if change == "sampler":
        effective["cfg"] = 9.; row["inference_settings"]["cfg"] = 9.
    if change == "text-only":
        effective["conditioning_mode"] = "text-only"; row["inference_settings"]["conditioning_mode"] = "text-only"
    if change == "config": effective["seed"] = 5
    atomic_json(tmp_path / "jobs/testjob/effective-inference.json", effective)
    with pytest.raises(ValueError):
        validate_render_evidence(tmp_path, row, prompt, config, "yue2", None, allow_historical=True)


def test_explicit_reuse_is_bound_to_the_whole_render_manifest(tmp_path):
    manifest = tmp_path / "yue2-development-renders.json"
    atomic_json(manifest, [{"evidence": "original"}])
    atomic_json(tmp_path / "historical-render-reuse.json", {"models": {"yue2": {
        "role": "development", "decision": "Keep original semantic comparison",
        "render_manifest_sha256": digest(manifest)}}})
    assert historical_reuse_allowed(tmp_path, "yue2", "development")
    atomic_json(manifest, [{"evidence": "changed"}])
    with pytest.raises(ValueError, match="manifest changed"):
        historical_reuse_allowed(tmp_path, "yue2", "development")
