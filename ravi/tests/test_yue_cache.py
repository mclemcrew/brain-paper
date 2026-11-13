"""Pure-file YuE provenance checks; no Torch, arrays, models, or GPU loaded."""
import json

import pytest

from ravi.local.store import digest
from ravi.local.yue_backend import YUE_CACHE_CONTRACT, setup, validate_training_cache


@pytest.fixture
def cache(tmp_path):
    items = []
    for name in ("first.npy", "second.npy"):
        path = tmp_path / name
        # Integrity validation hashes bytes; tensor semantics are a separate
        # encoder contract and do not require a runtime import in these tests.
        path.write_bytes(("encoded payload " + name).encode())
        items.append({"path": name, "sha256": digest(path), "caption": "Piano", "frames": 250})
    spec = {"latents_dir": str(tmp_path), "cache_key": "source-snapshot",
            "recipe": {"name": "yue-cache-test", "crop_seconds": 10}}
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(items))
    ready = {"cache_contract": YUE_CACHE_CONTRACT, "recipe": dict(spec["recipe"]),
             "cache_key": spec["cache_key"], "examples": len(items), "dataset_sha256": digest(dataset)}
    (tmp_path / "ready.json").write_text(json.dumps(ready))
    return tmp_path, spec, items, ready


def write_manifest(root, items, ready):
    (root / "dataset.json").write_text(json.dumps(items))
    ready["dataset_sha256"] = digest(root / "dataset.json")
    (root / "ready.json").write_text(json.dumps(ready))


def test_verified_cache_returns_items_without_importing_torch(cache, monkeypatch):
    _, spec, items, _ = cache
    monkeypatch.setitem(__import__("sys").modules, "torch", None)
    assert validate_training_cache(spec) == items


@pytest.mark.parametrize("field", ["ready.json", "dataset.json"])
def test_partial_cache_has_no_training_permission(cache, field):
    root, spec, _, _ = cache
    (root / field).unlink()
    with pytest.raises(ValueError, match="incomplete"):
        validate_training_cache(spec)


@pytest.mark.parametrize("failure", ["legacy", "unknown_contract", "source_key", "recipe", "count", "boolean_count"])
def test_completion_receipt_must_describe_this_cache(cache, failure):
    root, spec, _, ready = cache
    if failure == "legacy": ready.pop("cache_contract")
    elif failure == "unknown_contract": ready["cache_contract"] = "future-unrecognized-contract"
    elif failure == "source_key": ready["cache_key"] = "other-source"
    elif failure == "recipe": ready["recipe"]["crop_seconds"] = 30
    elif failure == "count": ready["examples"] = 1
    else: ready["examples"] = True
    (root / "ready.json").write_text(json.dumps(ready))
    with pytest.raises(ValueError):
        validate_training_cache(spec)


def test_changed_caption_manifest_cannot_reuse_completion_receipt(cache):
    root, spec, items, _ = cache
    items[0]["caption"] = "Unrelated lyrics"
    (root / "dataset.json").write_text(json.dumps(items))
    with pytest.raises(ValueError, match="manifest failed"):
        validate_training_cache(spec)


@pytest.mark.parametrize("failure", ["missing", "extra", "duplicate", "changed_last", "missing_hash", "empty", "bad_caption", "bad_frames", "non_object"])
def test_no_missing_mixed_or_modified_examples_are_accepted(cache, failure):
    root, spec, items, ready = cache
    if failure == "missing": (root / items[0]["path"]).unlink()
    elif failure == "extra": (root / "old-run.npy").write_bytes(b"other run")
    elif failure == "duplicate":
        items.append(dict(items[0])); ready["examples"] = 3
    elif failure == "changed_last": (root / items[-1]["path"]).write_bytes(b"different tensor")
    elif failure == "missing_hash": items[-1].pop("sha256")
    elif failure == "empty": items.clear(); ready["examples"] = 0
    elif failure == "bad_caption": items[0]["caption"] = None
    elif failure == "bad_frames": items[0]["frames"] = True
    else: items[0] = "not an item"
    write_manifest(root, items, ready)
    with pytest.raises(ValueError):
        validate_training_cache(spec)


@pytest.mark.parametrize("name", ["../first.npy", "/tmp/first.npy", "nested/first.npy", "..\\first.npy", "first.pt"])
def test_manifest_paths_cannot_escape_or_change_tensor_type(cache, name):
    root, spec, items, ready = cache
    items[0]["path"] = name
    write_manifest(root, items, ready)
    with pytest.raises(ValueError, match="local .npy filenames"):
        validate_training_cache(spec)


@pytest.mark.parametrize("filename", ["first.npy", "dataset.json", "ready.json"])
def test_symlinks_cannot_redirect_verified_cache_files(cache, filename):
    root, spec, _, _ = cache
    path = root / filename
    target = root / (filename + ".real")
    path.rename(target)
    path.symlink_to(target.name)
    with pytest.raises(ValueError):
        validate_training_cache(spec)


def test_direct_yue_setup_honors_pause_before_runtime_imports(tmp_path, monkeypatch):
    (tmp_path / "COMPUTE_PAUSED.json").write_text("{}")
    monkeypatch.setitem(__import__("sys").modules, "torch", None)
    # No backend config exists; the pause must be checked before reading it.
    with pytest.raises(ValueError, match="Compute is paused"):
        setup({"root": str(tmp_path)})
