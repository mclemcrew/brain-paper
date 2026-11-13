"""Provenance checks prevent old or mixed ACE conditioning from being trained."""
import json

import pytest

from ravi.local.ace_backend import validate_training_cache
from ravi.local.ace_conditioning import CONDITIONING_CONTRACT
from ravi.local.store import digest


@pytest.fixture
def cache(tmp_path):
    tensors = tmp_path / "tensors"
    tensors.mkdir()
    # This validator deliberately checks content hashes without loading model
    # tensors or importing Torch. Tensor-schema checks belong to preprocessing.
    for filename, content in (("first.pt", b"first encoded example"), ("second.pt", b"second encoded example")):
        (tensors / filename).write_bytes(content)
    spec = {"latents_dir": str(tmp_path), "cache_key": "frozen-source-and-recipe-key",
            "recipe": {"name": "corrected-ace", "rank": 8}}
    ready = {
        "conditioning_contract": CONDITIONING_CONTRACT,
        "cache_key": spec["cache_key"], "recipe": dict(spec["recipe"]), "examples": 2,
        "tensors": [{"filename": path.name, "sha256": digest(path)} for path in sorted(tensors.glob("*.pt"))],
    }
    (tmp_path / "ready.json").write_text(json.dumps(ready))
    return tmp_path, spec, ready


def write_ready(root, ready):
    (root / "ready.json").write_text(json.dumps(ready))


def test_complete_corrected_cache_is_accepted_without_torch_loading(cache):
    _, spec, _ = cache
    assert validate_training_cache(spec) == 2


@pytest.mark.parametrize("contract", [None, "legacy-fixed-padding", "unrecognized-future-contract"])
def test_old_or_unknown_conditioning_is_rejected_even_with_correct_hashes(cache, contract):
    root, spec, ready = cache
    if contract is None:
        ready.pop("conditioning_contract")
    else:
        ready["conditioning_contract"] = contract
    write_ready(root, ready)
    with pytest.raises(ValueError, match="conditioning cache predates"):
        validate_training_cache(spec)


def test_no_completion_marker_rejects_partial_encoding(cache):
    root, spec, _ = cache
    (root / "ready.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        validate_training_cache(spec)


@pytest.mark.parametrize("change", ["cache_key", "recipe"])
def test_source_or_recipe_mismatch_rejects_otherwise_valid_tensors(cache, change):
    _, spec, _ = cache
    if change == "recipe":
        spec["recipe"] = {**spec["recipe"], "rank": 16}
    else:
        spec["cache_key"] = "different-training-sources"
    with pytest.raises(ValueError, match="does not match"):
        validate_training_cache(spec)


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate", "wrong_count", "empty_manifest", "modified"])
def test_cache_cannot_silently_mix_drop_or_replace_examples(cache, change):
    root, spec, ready = cache
    if change == "missing":
        (root / "tensors/first.pt").unlink()
    elif change == "extra":
        (root / "tensors/old-run.pt").write_bytes(b"legacy tensor")
    elif change == "duplicate":
        ready["tensors"].append(dict(ready["tensors"][0]))
        ready["examples"] = 3
    elif change == "wrong_count":
        ready["examples"] = 1
    elif change == "empty_manifest":
        ready["tensors"] = []
    else:
        (root / "tensors/first.pt").write_bytes(b"replaced tensor")
    write_ready(root, ready)
    with pytest.raises(ValueError):
        validate_training_cache(spec)


def test_manifest_cannot_redirect_to_another_cache(cache):
    root, spec, ready = cache
    ready["tensors"][0]["filename"] = "../another-cache/first.pt"
    write_ready(root, ready)
    with pytest.raises(ValueError):
        validate_training_cache(spec)
