"""Check a listening render against its frozen prompt and generation evidence."""
import json
from pathlib import Path

from ravi.local.store import digest


INFERENCE_FIELDS = ("inference_steps", "cfg", "apg", "sigma_max", "dit_dtype", "precision",
                    "lyrics", "cot", "sampling", "conditioning_contract", "lyrics_policy",
                    "conditioning_mode", "semantic_composer_used")


def historical_reuse_allowed(root, model, role):
    record = Path(root) / "historical-render-reuse.json"
    if not record.exists():
        return False
    entry = json.loads(record.read_text()).get("models", {}).get(model)
    if not entry or entry.get("role") != role or not entry.get("decision"):
        return False
    rows = Path(root) / f"{model}-{role}-renders.json"
    if digest(rows) != entry["render_manifest_sha256"]:
        raise ValueError("Historical render manifest changed after the explicit reuse decision")
    return True


def validate_render_evidence(root, row, prompt, config, model, checkpoint, *, allow_historical=False):
    expected = {"model": model, "prompt_id": prompt["id"], "prompt": prompt["prompt"],
                "family": prompt["family"], "role": prompt["role"], "seconds": config["render_seconds"],
                "checkpoint_id": checkpoint["id"] if checkpoint else None,
                "checkpoint_step": checkpoint["step"] if checkpoint else 0,
                "condition": "adapted" if checkpoint else "original",
                "effective_prompt": "rvkr, " + prompt["prompt"]}
    if any(row.get(key) != value for key, value in expected.items()) or row.get("seed") not in config["render_seeds"]:
        raise ValueError("Render metadata differs from the frozen prompt, condition, or protocol")
    audio, effective_path = Path(row["path"]), Path(row["effective_config_path"])
    if audio.resolve() != (effective_path.parent / "render.wav").resolve() or audio.parent.name != row["job_id"]:
        raise ValueError("Render audio and effective configuration belong to different jobs")
    if digest(audio) != row["sha256"]:
        raise ValueError("Render audio changed")
    effective = json.loads(effective_path.read_text())
    for key, value in (("prompt_sent", row["effective_prompt"]), ("seed", row["seed"]), ("seconds", row["seconds"])):
        if effective.get(key) != value:
            raise ValueError("Effective generation inputs differ from the recorded render")
    settings = {key: effective[key] for key in INFERENCE_FIELDS if key in effective}
    if settings != row["inference_settings"]:
        raise ValueError("Effective generation settings changed or were relabeled")
    fixed = {"sa3-medium": {"inference_steps": 8, "cfg": 1., "apg": 1., "sigma_max": 1., "dit_dtype": "fp16"},
             "ace-step-xl": {"inference_steps": 50, "cfg": 7., "precision": "fp32"},
             "yue2": {"inference_steps": 32, "cfg": 1., "precision": "fp32", "cot": "off"}}[model]
    if any(effective.get(key) != value for key, value in fixed.items()):
        raise ValueError("Render sampler differs from this study's declared inference protocol")
    if bool(effective.get("adapter_path")) != bool(checkpoint):
        raise ValueError("Render adapter condition does not match the comparison")
    if checkpoint:
        weights = Path(root) / checkpoint["path"]
        if digest(weights) != row["checkpoint_sha256"] or digest(Path(effective["adapter_path"])) != row["checkpoint_sha256"]:
            raise ValueError("Render checkpoint provenance does not match the selected weights")
    spec_path = effective_path.parent / "infer.json"
    if row.get("effective_config_sha256") and row.get("generation_spec_sha256"):
        if digest(effective_path) != row["effective_config_sha256"] or digest(spec_path) != row["generation_spec_sha256"]:
            raise ValueError("Generation evidence changed after rendering")
        spec = json.loads(spec_path.read_text())
        if model != "sa3-medium" and (not row.get("wrapper_source_sha256") or
                row["wrapper_source_sha256"] != spec.get("wrapper_source", {}).get("sha256")):
            raise ValueError("Render lacks matching worker source provenance")
    elif not allow_historical:
        raise ValueError("Legacy render requires an explicit preserved-protocol reuse decision")
    if model == "ace-step-xl":
        from ravi.local.ace_conditioning import CONDITIONING_CONTRACT
        from ravi.local.vocal_conditioning import lyrics_for_caption
        if (effective.get("conditioning_contract") != CONDITIONING_CONTRACT
                or effective.get("lyrics_policy") != "caption-vocal-presence-v1"
                or effective.get("lyrics") != lyrics_for_caption(row["effective_prompt"])):
            raise ValueError("ACE render does not use the corrected conditioning and lyric policy")
        if checkpoint:
            from ravi.local.ace_backend import validate_adapter_conditioning
            validate_adapter_conditioning(Path(root) / checkpoint["path"])
    if model == "yue2":
        mode = effective.get("conditioning_mode")
        legacy_semantic = mode is None and "semantic_timing" in effective and "sampling" in effective
        if mode != "semantic" and not (allow_historical and legacy_semantic):
            raise ValueError("YuE render does not use the retained semantic-conditioned protocol")
