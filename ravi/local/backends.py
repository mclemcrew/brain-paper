"""Pinned optional runtimes, separate from the bundled SA3/MLX worker."""
from __future__ import annotations

import json
from pathlib import Path

ACE_REVISION = "ca1e85fe9430179831e6bc6be790c332190a3866"
ACE_WEIGHTS = "220c1166efbdd9583eafcb12eb160594bbfcb241"
ACE_SHARED = "19671f406d603126926c1b7e2adc169acbcade22"
YUE_REVISION = "1116bea76032bee5668e5f097294d082fa0b84f0"
YUE_TRAINER = "4578039513304149fdfd1c00a22783f06812997f"
YUE_WEIGHTS = "2f76ca75e6ee094169de899cc7fc99d6887e2196"
PACKS = {
    "ace-step-xl": [
        ("ACE-Step/Ace-Step1.5", ACE_SHARED, "", ["vae/*", "Qwen3-Embedding-0.6B/*"]),
        ("ACE-Step/acestep-v15-xl-base", ACE_WEIGHTS, "acestep-v15-xl-base", ["*.json", "*.py", "*.pt", "*.safetensors"]),
    ],
    "yue2": [("Comfy-Org/YuE2", YUE_WEIGHTS, "", ["checkpoints/yue2_3b_bf16.safetensors"])],
}


def download(model_id, root, token=None):
    import fnmatch
    import shutil
    from huggingface_hub import HfApi, snapshot_download
    from .store import atomic_json
    from .worker import announce
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    records, missing = [], 0
    for repo, revision, folder, patterns in PACKS[model_id]:
        info = HfApi(token=token).model_info(repo, revision=revision, files_metadata=True)
        files = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in patterns)]
        for f in files:
            path = root / folder / f.rfilename
            if not path.exists() or path.stat().st_size != f.size: missing += f.size or 0
        records.append({"repo": repo, "revision": revision, "folder": folder, "patterns": patterns,
                        "files": [{"name": f.rfilename, "size": f.size} for f in files]})
    if shutil.disk_usage(root).free < missing + 10*2**30:
        raise ValueError("Insufficient disk space; 10 GiB must remain after the download")
    atomic_json(root / "download-plan.json", records)
    for i, r in enumerate(records):
        announce(f"Downloading {r['repo']}", progress=i/len(records))
        snapshot_download(r["repo"], revision=r["revision"], local_dir=root/r["folder"],
                          allow_patterns=r["patterns"], max_workers=2, token=token)
    for r in records:
        for f in r["files"]:
            if (root/r["folder"]/f["name"]).stat().st_size != f["size"]:
                raise RuntimeError("Incomplete model download")
    atomic_json(root / "installed.json", {"model": model_id, "packs": records})


def runtime_config(root: Path, model_id: str):
    path = root / "backends" / f"{model_id}.json"
    if not path.is_file():
        return None
    config = json.loads(path.read_text())
    if config.get("model_id") != model_id or config.get("schema") != 1:
        raise ValueError("Invalid optional runtime registration")
    return config


def readiness(root: Path, model_id: str):
    try:
        config = runtime_config(root, model_id)
        if not config: return "Install this model's optional Mac runtime first."
        for key in ("python", "source_dir", "model_dir", "wrapper_dir"):
            if not Path(config[key]).is_absolute() or not Path(config[key]).exists():
                return f"The optional runtime is missing {key}."
        if not (Path(config["model_dir"]) / "installed.json").is_file():
            return "Download this model's pinned weights in Setup."
        expected = ACE_REVISION if model_id == "ace-step-xl" else YUE_REVISION
        if config.get("source_revision") != expected:
            return "Runtime revision does not match the pinned wrapper."
        if model_id == "yue2" and (config.get("trainer_revision") != YUE_TRAINER or not Path(config.get("trainer_dir", "")).is_dir()):
            return "The pinned YuE2 trainer is missing."
        receipt = json.loads((Path(config["model_dir"]) / "installed.json").read_text())
        if receipt.get("model") != model_id or [(p["repo"], p["revision"]) for p in receipt["packs"]] != [(p[0], p[1]) for p in PACKS[model_id]]:
            return "Installed weights do not match the pinned model."
        for pack in receipt["packs"]:
            for f in pack["files"]:
                path = Path(config["model_dir"]) / pack["folder"] / f["name"]
                if not path.is_file() or path.stat().st_size != f["size"]:
                    return "The model download is incomplete."
        return None
    except (ValueError, KeyError, OSError):
        return "The optional runtime registration is invalid."


def recipe(model_id: str):
    if model_id == "yue2":
        return {"name": "yue2-nar-mps-v4-semantic", "runtime_commit": YUE_REVISION,
                "trainer_commit": YUE_TRAINER, "model_revision": YUE_WEIGHTS,
                "device": "mps", "precision": "fp32", "adapter_type": "lora",
                "target_preset": "nar_attn_mlp", "rank": 8, "alpha": 16, "dropout": .1,
                "learning_rate": 1e-4, "batch_size": 1, "gradient_accumulation": 1,
                "gradient_checkpointing": True, "optimizer": "adamw", "scheduler": "constant",
                "crop_seconds": 10, "examples": "contiguous latent chunks, preserve tails >=1 s",
                "trigger": "rvkr", "optimizer_resume": False, "inference_steps": 32,
                "scope": "NAR acoustic adaptation; AR semantic composer frozen",
                "training_conditioning": "text only, cot off; no semantic encoder",
                "inference_conditioning": "native semantic tokens plus text, cot off; experimental transfer from text-only training",
                "conditioning_mode": "semantic", "semantic_composer_used": True,
                "cache_contract": "yue-acoustic-cache-v2",
                "lyrics": "", "training_validation": "experimental"}
    if model_id != "ace-step-xl":
        raise ValueError("This model's training implementation is not registered")
    return {"name": "ace-xl-mps-v6", "runtime_commit": ACE_REVISION,
            "model_revision": ACE_WEIGHTS, "shared_revision": ACE_SHARED,
            "model_variant": "xl_base", "device": "mps", "precision": "fp32",
            "adapter_type": "lora", "rank": 8, "alpha": 16, "dropout": .1,
            "adapter_config_provenance": "recorded-at-checkpoint-save",
            "learning_rate": 1e-4, "batch_size": 1, "gradient_accumulation": 1,
            "gradient_checkpointing": True, "optimizer": "adamw", "scheduler": "constant",
            "crop_seconds": 30, "examples": "contiguous chunks of prepared regions; no invented lyrics",
            "trigger": "rvkr", "optimizer_resume": False, "inference_steps": 50,
            "cfg": 7.0, "lyrics": "unknown transcript for vocal captions; [Instrumental] otherwise",
            "lyrics_policy": "caption-vocal-presence-v1", "training_validation": "experimental",
            "conditioning_contract": "ace-handler-conditioning-v1",
            "conditioning": "shared production handler; unpadded text; wrapped lyrics; learned silence750; decoder padding guard",
            "weight_loading": "stream phase-required tensors to Metal; encoder-only preprocessing, decoder-only training"}


def effective_prompt(spec):
    prompt = spec["prompt"]
    trigger = spec.get("trigger")
    if spec.get("adapter_path") and trigger and float(spec.get("strength", 1)) > 0:
        prefix = trigger + ", "
        if prompt != trigger and not prompt.startswith(prefix): prompt = prefix + prompt
    return prompt


def verify_runtime(config):
    """Fail before loading weights if a registered source checkout was changed."""
    import subprocess
    paths = [(config["source_dir"], config["source_revision"])]
    if config["model_id"] == "yue2": paths.append((config["trainer_dir"], config["trainer_revision"]))
    for path, expected in paths:
        actual = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", path, "diff", "--name-only", "HEAD"], text=True).strip()
        if actual != expected or dirty: raise ValueError("Optional model source differs from its registered revision")
