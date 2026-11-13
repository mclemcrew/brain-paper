"""Enforce an explicit study pause before workers or model setup can start."""
from pathlib import Path


def require_compute_unpaused(root):
    if (Path(root).resolve() / "COMPUTE_PAUSED.json").exists():
        raise ValueError("Compute is paused at the user's request; training and generation must wait until they resume")
