import json

import pytest

from ravi.local.ace_backend import adapter_config_record, validate_adapter_conditioning
from ravi.local.ace_conditioning import CONDITIONING_CONTRACT
from ravi.local.store import digest


def recipe():
    return {"conditioning_contract": CONDITIONING_CONTRACT, "rank": 8, "alpha": 16, "dropout": .1}


def config():
    return {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "lora_dropout": .1,
            "target_modules": ["v_proj", "q_proj", "o_proj", "k_proj"],
            "rank_pattern": {}, "alpha_pattern": {}, "use_rslora": False, "use_dora": False}


def write_checkpoint(root, *, peft_config=None, training_recipe=None):
    weights = root / "adapter_model.safetensors"
    weights.write_bytes(b"weights")
    (root / "adapter_config.json").write_text(json.dumps(config() if peft_config is None else peft_config))
    saved_recipe = recipe() if training_recipe is None else training_recipe
    record = {"recipe": saved_recipe, "weights_sha256": digest(weights),
              **adapter_config_record(root, saved_recipe)}
    (root / "checkpoint.json").write_text(json.dumps(record))
    return weights, record


def test_old_adapter_cannot_be_published_as_corrected_inference(tmp_path):
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"weights")
    with pytest.raises(ValueError, match="provenance"):
        validate_adapter_conditioning(weights)
    record = tmp_path / "checkpoint.json"
    record.write_text(json.dumps({"recipe":{"name":"ace-xl-mps-v3"}, "weights_sha256":digest(weights)}))
    with pytest.raises(ValueError, match="diagnostic use only"):
        validate_adapter_conditioning(weights)
    record.write_text(json.dumps({"recipe":recipe(),
                                 "weights_sha256":digest(weights)}))
    with pytest.raises(ValueError, match="legacy unverified config provenance"):
        validate_adapter_conditioning(weights)
    weights, _ = write_checkpoint(tmp_path)
    validate_adapter_conditioning(weights)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash check"):
        validate_adapter_conditioning(weights)


def test_new_checkpoint_records_exact_config_and_accepts_target_order(tmp_path):
    weights, record = write_checkpoint(tmp_path)
    assert record["adapter_config_sha256"] == digest(tmp_path / "adapter_config.json")
    assert record["adapter_config_provenance"] == "recorded-at-checkpoint-save"
    validate_adapter_conditioning(weights)


@pytest.mark.parametrize("change", ["modify", "remove"])
def test_config_file_change_rejected_with_unchanged_weights(tmp_path, change):
    weights, record = write_checkpoint(tmp_path)
    path = tmp_path / "adapter_config.json"
    if change == "modify":
        altered = config()
        altered["lora_alpha"] = 32
        path.write_text(json.dumps(altered))
    else:
        path.unlink()
    assert digest(weights) == record["weights_sha256"]
    with pytest.raises(ValueError, match="config failed.*hash check"):
        validate_adapter_conditioning(weights)


@pytest.mark.parametrize("field,value", [
    ("r", 16), ("r", True), ("lora_alpha", 32), ("lora_alpha", float("nan")),
    ("lora_dropout", .2), ("target_modules", ["q_proj"]),
    ("target_modules", "all-linear"), ("target_modules", ["q_proj", "q_proj", "k_proj", "v_proj", "o_proj"]),
    ("peft_type", "IA3"), ("rank_pattern", {"q_proj": 4}),
    ("alpha_pattern", {"q_proj": 8}), ("use_rslora", True), ("use_dora", True),
])
def test_recipe_mismatch_rejected_even_when_config_hash_matches(tmp_path, field, value):
    weights, record = write_checkpoint(tmp_path)
    altered = config()
    altered[field] = value
    path = tmp_path / "adapter_config.json"
    path.write_text(json.dumps(altered))
    record["adapter_config_sha256"] = digest(path)
    (tmp_path / "checkpoint.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="adapter config"):
        validate_adapter_conditioning(weights)


def test_explicit_recipe_targets_are_checked(tmp_path):
    custom_recipe = {**recipe(), "target_modules": ["q_proj", "v_proj"]}
    custom_config = {**config(), "target_modules": ["v_proj", "q_proj"]}
    weights, _ = write_checkpoint(tmp_path, peft_config=custom_config, training_recipe=custom_recipe)
    validate_adapter_conditioning(weights)


def test_legacy_record_is_not_modified_or_retroactively_certified(tmp_path):
    weights, record = write_checkpoint(tmp_path)
    record.pop("adapter_config_sha256")
    record.pop("adapter_config_provenance")
    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps(record))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="legacy unverified"):
        validate_adapter_conditioning(weights)
    assert path.read_bytes() == before


def test_validator_cannot_hash_another_file_than_peft_will_load(tmp_path):
    weights, _ = write_checkpoint(tmp_path)
    other = tmp_path / "other.safetensors"
    other.write_bytes(weights.read_bytes())
    with pytest.raises(ValueError, match="canonical"):
        validate_adapter_conditioning(other)


def test_config_record_rejects_missing_or_inconsistent_config(tmp_path):
    with pytest.raises(ValueError, match="missing adapter_config"):
        adapter_config_record(tmp_path, recipe())
    (tmp_path / "adapter_config.json").write_text(json.dumps({**config(), "r": 4}))
    with pytest.raises(ValueError, match="saved recipe"):
        adapter_config_record(tmp_path, recipe())
