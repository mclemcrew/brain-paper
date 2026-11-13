"""The user's 1,000-update listening stop before a full corrected run."""
import json
from pathlib import Path

from ravi.local.store import digest


def require_reviewed_pilot(root, model, target_steps):
    root = Path(root)
    plan_path = root / "pilot-plan.json"
    if not plan_path.exists():
        return
    plan = json.loads(plan_path.read_text())
    if model not in plan["models"] or target_steps <= plan["max_pilot_updates"]:
        return
    receipt = root / f"{model}-pilot-listening.json"
    if not receipt.exists():
        raise ValueError("A reviewed 1000-update pilot is required before the full run")
    review = json.loads(receipt.read_text())
    if (review.get("status") != "accepted" or review.get("model") != model
            or review.get("step") != plan["max_pilot_updates"]
            or not review.get("reviewer") or not review.get("feedback")):
        raise ValueError("Pilot listening has not accepted this model at 1000 updates")
    if digest(Path(review["checkpoint_path"])) != review["checkpoint_sha256"]:
        raise ValueError("Reviewed pilot checkpoint changed")
    renders = review.get("renders", [])
    if {r.get("condition") for r in renders} != {"original", "adapted"}:
        raise ValueError("Pilot review must identify both the base and adapted audio")
    for render in renders:
        if digest(Path(render["path"])) != render["sha256"]:
            raise ValueError("Reviewed pilot audio changed")
