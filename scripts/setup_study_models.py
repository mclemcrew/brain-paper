"""Download pinned study checkpoints. Does not load models or process audio."""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import atomic_json
from ravi.local.backends import PACKS, ACE_REVISION, YUE_REVISION, YUE_TRAINER, download


def main():
    from huggingface_hub import HfApi, snapshot_download
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PACKS)
    parser.add_argument("--destination", type=Path, default=ROOT / ".local-runtime/models")
    parser.add_argument("--register", type=Path, help="Register this runtime with a Studio store, without downloading")
    args = parser.parse_args()
    root = args.destination.resolve() / args.model
    root.mkdir(parents=True, exist_ok=True)
    if args.register:
        import subprocess
        source = ROOT / (".local-runtime/ACE-Step-1.5" if args.model == "ace-step-xl" else ".local-runtime/YuE2")
        commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if commit != (ACE_REVISION if args.model == "ace-step-xl" else YUE_REVISION): raise SystemExit("Source revision mismatch")
        interpreter = ROOT / ".local-runtime/torch-env/bin/python"
        if not interpreter.is_file(): raise SystemExit("Pinned PyTorch runtime is missing")
        config = {
            "schema": 1, "model_id": args.model, "python": str(interpreter),
            "source_dir": str(source), "source_revision": commit, "model_dir": str(root),
            "wrapper_dir": str(ROOT)}
        if args.model == "yue2":
            trainer = ROOT / ".local-runtime/YuE2-Trainer"
            trainer_commit = subprocess.check_output(["git", "-C", str(trainer), "rev-parse", "HEAD"], text=True).strip()
            if trainer_commit != YUE_TRAINER: raise SystemExit("YuE2 trainer revision mismatch")
            config.update(trainer_dir=str(trainer), trainer_revision=trainer_commit)
        atomic_json(args.register.resolve() / "backends" / f"{args.model}.json", config)
        print("Registered optional runtime with " + str(args.register))
        return
    download(args.model, root)
    print("Installed " + str(root), flush=True)


if __name__ == "__main__": main()
