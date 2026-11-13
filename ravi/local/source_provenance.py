"""Archive the optional worker implementation and detect changes before a stage."""
from pathlib import Path
import hashlib
import json


def _files(root):
    root = Path(root).resolve()
    paths = sorted((root / "ravi/local").rglob("*.py"))
    if not paths or not (root / "ravi/local/worker.py").is_file():
        raise ValueError("Optional worker source is unavailable; rebuild or register the current checkout")
    if any(path.is_symlink() for path in paths):
        raise ValueError("Worker source archive requires regular source files")
    return {str(path.relative_to(root)): path for path in paths}


def capture_wrapper_source(root, archive):
    root, archive = Path(root).resolve(), Path(archive)
    hashes = {}
    for name, path in _files(root).items():
        data = path.read_bytes()
        target = archive / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    identity = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"schema": 1, "root": str(root), "archive": str(archive.resolve()),
            "files": hashes, "sha256": identity, "recorded_at": "job-submission"}


def verify_wrapper_source(receipt, executing_root):
    if not receipt or receipt.get("schema") != 1 or receipt.get("recorded_at") != "job-submission":
        raise ValueError("Optional worker lacks source provenance; create a new job with the current application")
    if Path(receipt["root"]).resolve() != Path(executing_root).resolve():
        raise ValueError("Executing worker does not match the submitted source root")
    files = _files(executing_root)
    if set(files) != set(receipt["files"]):
        raise ValueError("Worker source file set changed after job submission")
    for name, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["files"][name]:
            raise ValueError("Worker source changed after job submission; preserve this attempt and start a new job")
    identity = hashlib.sha256(json.dumps(receipt["files"], sort_keys=True).encode()).hexdigest()
    if identity != receipt["sha256"]:
        raise ValueError("Worker source receipt failed its identity check")
