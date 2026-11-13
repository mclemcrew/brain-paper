import json
import sys

import pytest

from ravi.local.compute_control import require_compute_unpaused
from ravi.local.jobs import Jobs
from ravi.local.store import Store


def test_explicit_pause_blocks_submission_before_project_or_worker_access(tmp_path):
    (tmp_path / "COMPUTE_PAUSED.json").write_text("{}")
    jobs = Jobs(Store(tmp_path), None)
    for kind in ("train", "generate", "prepare", "calibrate", "edit"):
        with pytest.raises(ValueError, match="paused"):
            jobs.submit({"kind": kind, "project_id": "does-not-exist"})
    assert not list((tmp_path / "jobs").glob("*/request.json"))


def test_direct_worker_respects_pause_before_dispatch(tmp_path, monkeypatch):
    from ravi.local import worker
    (tmp_path / "COMPUTE_PAUSED.json").write_text("{}")
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"stage": "train", "root": str(tmp_path)}))
    monkeypatch.setattr(sys, "argv", ["worker", str(path)])
    monkeypatch.setattr(worker, "offline", lambda: pytest.fail("Worker advanced beyond pause"))
    with pytest.raises(ValueError, match="paused"):
        worker.main()


def test_no_pause_record_does_not_create_one(tmp_path):
    require_compute_unpaused(tmp_path)
    assert not (tmp_path / "COMPUTE_PAUSED.json").exists()


@pytest.mark.parametrize("module", ["ace_backend", "yue_backend"])
def test_direct_optional_setup_blocks_before_runtime_imports(tmp_path, module):
    from importlib import import_module
    (tmp_path / "COMPUTE_PAUSED.json").write_text("{}")
    with pytest.raises(ValueError, match="paused"):
        import_module("ravi.local." + module).setup({"root": str(tmp_path)})
