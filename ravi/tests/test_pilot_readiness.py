import pytest

from ravi.local.store import atomic_json, digest
from ravi.eval.pilot_readiness import require_reviewed_pilot


def test_full_run_cannot_use_100_update_or_changed_pilot_evidence(tmp_path):
    atomic_json(tmp_path / "pilot-plan.json", {"models": ["ace-step-xl"], "max_pilot_updates": 1000})
    require_reviewed_pilot(tmp_path, "ace-step-xl", 1000)
    with pytest.raises(ValueError, match="reviewed 1000"):
        require_reviewed_pilot(tmp_path, "ace-step-xl", 10000)
    weights = tmp_path / "weights"; weights.write_bytes(b"checkpoint")
    base = tmp_path / "base.wav"; base.write_bytes(b"base")
    adapted = tmp_path / "adapted.wav"; adapted.write_bytes(b"adapted")
    review = {"model": "ace-step-xl", "status": "accepted", "step": 100, "reviewer": "listener",
              "feedback": "usable", "checkpoint_path": str(weights), "checkpoint_sha256": digest(weights),
              "renders": [{"condition": c, "path": str(p), "sha256": digest(p)}
                          for c, p in [("original", base), ("adapted", adapted)]]}
    path = tmp_path / "ace-step-xl-pilot-listening.json"
    atomic_json(path, review)
    with pytest.raises(ValueError, match="1000 updates"):
        require_reviewed_pilot(tmp_path, "ace-step-xl", 10000)
    review["step"] = 1000; atomic_json(path, review)
    require_reviewed_pilot(tmp_path, "ace-step-xl", 10000)
    adapted.write_bytes(b"other audio")
    with pytest.raises(ValueError, match="audio changed"):
        require_reviewed_pilot(tmp_path, "ace-step-xl", 10000)
