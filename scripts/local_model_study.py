"""Freeze and execute the Mac-only extension without changing previous studies.

Use the existing Studio Jobs path for every model. Long jobs write a persistent
report; rerunning a completed stage never silently creates another training run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import Store, atomic_json, digest
from ravi.eval.render_provenance import INFERENCE_FIELDS, historical_reuse_allowed, validate_render_evidence

DEFAULT_ROOT = ROOT / ".local-studio/three-model-study-20261108"
CONFIG = ROOT / "configs/eval/local_three_models_20261108.json"


def select_families(records, excluded_families, test_ids, seed, count):
    """One record per eligible family, deterministic before any renders exist."""
    eligible = {}
    for row in records:
        family = str(row["alt_family"])
        if family in excluded_families or row["track_id"] not in test_ids:
            continue
        if row.get("caption_is_junk") or not str(row.get("human_caption", "")).strip():
            continue
        eligible.setdefault(family, []).append(row)
    order = sorted(eligible, key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest())
    if len(order) < count:
        raise ValueError(f"Only {len(order)} eligible families for {count} requested")
    return [sorted(eligible[f], key=lambda r: r["track_id"])[0] for f in order[:count]]


def freeze(root):
    import pandas as pd
    from ravi.captions.make_arms import build_caption
    from ravi.local.metadata import edit_track, preview
    from ravi.local.catalog import hardware, weight_files
    if root.exists():
        raise ValueError("Study directory already exists; refusing to replace frozen data")
    config = json.loads(CONFIG.read_text())
    source_path = ROOT / config["training_source"]
    source = json.loads(source_path.read_text())
    old_store = Store(source_path.parent)
    rows = pd.read_parquet(ROOT / "manifests/tracks.parquet").to_dict("records")
    by_name = {r["audio_filename"]: r for r in rows}
    excluded = {str(by_name[t["name"]]["alt_family"]) for t in source["tracks"]}
    split = json.loads((ROOT / "manifests/splits.json").read_text())
    selected = select_families(rows, excluded, set(split["test"]), config["selection_seed"], 12)
    store = Store(root)
    p = store.create("Paper extension · three local model families")
    p.update(profile="32gb", model_id="sa3-medium", description=config["question"])
    inventory = []
    for original in source["tracks"]:
        if original["split"] != "train":
            continue
        t = copy.deepcopy(original)
        t["family"] = "catalog-" + str(by_name[t["name"]]["alt_family"])
        for field in ("path", "original_path"):
            src = old_store.asset_path(source["id"], t[field])
            dst = store.asset_path(p["id"], t[field])
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists(): os.link(src, dst)
        if digest(store.asset_path(p["id"], t["original_path"])) != t["sha256"]:
            raise ValueError("Original audio hash changed")
        edit_track(t, {"training_authorized": True})
        p["tracks"].append(t)
        inventory.append({"id": t["id"], "family": t["family"], "role": "train",
                          "sha256": t["sha256"], "caption": t["caption"], "filename": t["name"]})
    if len(p["tracks"]) != 100:
        raise ValueError("Expected exactly 100 original training recordings")
    store.save(p)
    prompts = []
    for i, row in enumerate(selected):
        audio = Path(row["audio_path"])
        if not audio.exists(): audio = Path("/Users/mclemens/Downloads/ravi_dataset") / row["audio_filename"]
        p = store.import_file(p["id"], audio, row["audio_filename"])["project"]
        track = next(t for t in p["tracks"] if t["sha256"] == digest(audio))
        cap = build_caption("B", row, None)
        caption = ", ".join(cap.fields[1:])
        role = "development" if i < 4 else "evaluation"
        ident = ("dev" + str(i+1)) if i < 4 else ("test" + str(i-3))
        track.update(split="validation", family="catalog-" + str(row["alt_family"]),
                     caption=caption, reviewed=False, study_role=role)
        store.save(p)
        prompts.append({"id": ident, "role": role, "family": track["family"],
                        "track_id": track["id"], "prompt": caption})
        inventory.append({"id": track["id"], "family": track["family"], "role": role,
                          "sha256": track["sha256"], "caption": caption, "filename": track["name"]})
    train_families = {r["family"] for r in inventory if r["role"] == "train"}
    held_families = {r["family"] for r in inventory if r["role"] != "train"}
    if train_families & held_families or len(held_families) != 12:
        raise ValueError("Alternate-family leakage")
    models = root / "models"
    models.mkdir()
    for name in weight_files("sa3-medium"):
        src = next((folder / name for folder in (ROOT / ".local-studio/medium-test-store/models", ROOT / ".local-studio/models") if (folder / name).is_file()), None)
        if src is None: raise FileNotFoundError(name)
        (models / name).symlink_to(src.resolve())
    atomic_json(root / "protocol.json", config)
    atomic_json(root / "inventory.json", inventory)
    atomic_json(root / "prompts.json", prompts)
    atomic_json(root / "project-frozen.json", p)
    atomic_json(root / "study.json", {"study_id": config["study_id"], "project_id": p["id"],
        "hardware": hardware(), "training_source_sha256": digest(source_path),
        "protocol_sha256": digest(root / "protocol.json"), "inventory_sha256": digest(root / "inventory.json"),
        "prompts_sha256": digest(root / "prompts.json"), "project_sha256": digest(root / "project-frozen.json"),
        "training_recordings": 100, "development_families": 4, "evaluation_families": 8,
        "family_overlap": [], "preview": preview(p)})
    print(json.dumps({"root": str(root), "project_id": p["id"], "training": 100, "development": 4, "evaluation": 8}), flush=True)


def verify_frozen(root):
    study = json.loads((root / "study.json").read_text())
    for name, key in (("protocol", "protocol"), ("inventory", "inventory"), ("prompts", "prompts"), ("project-frozen", "project")):
        if digest(root / f"{name}.json") != study[f"{key}_sha256"]:
            raise ValueError(f"Frozen {name} changed")
    frozen = json.loads((root / "project-frozen.json").read_text())
    if Store(root).get(study["project_id"])["tracks"] != frozen["tracks"]:
        raise ValueError("Study collection changed; freeze a new study instead of reusing this protocol")
    for amendment in study.get("protocol_amendments", []):
        if digest(root/amendment["path"]) != amendment["sha256"]:
            raise ValueError("Frozen protocol amendment changed")
    return study


def effective_protocol(root, study=None):
    study = study or verify_frozen(root)
    config = json.loads((root/"protocol.json").read_text())
    for reference in study.get("protocol_amendments", []):
        path = root/reference["path"]
        if digest(path) != reference["sha256"]: raise ValueError("Frozen protocol amendment changed")
        amendment = json.loads(path.read_text())
        if amendment["base_protocol_sha256"] != study["protocol_sha256"]:
            raise ValueError("Amendment belongs to another protocol")
        for model, plan in amendment["models"].items():
            if model not in config["models"] or set(plan) != {"steps","checkpoints","hours"}:
                raise ValueError("Amendment may change only model training budgets and checkpoints")
            if type(plan["steps"]) is not int or not 1 <= plan["steps"] <= 10000:
                raise ValueError("Invalid amended step budget")
            if not plan["checkpoints"] or any(type(n) is not int or not 1 <= n <= plan["steps"] for n in plan["checkpoints"]):
                raise ValueError("Invalid amended checkpoint schedule")
            config["models"][model] = plan
    return config


def wait_job(jobs, job, hours, keep_budget_checkpoints=False):
    started, last, budget_stop = time.monotonic(), -1, False
    while jobs.active:
        if time.monotonic() - started > hours * 3600 and jobs.active["status"] != "cancelling":
            budget_stop = True
            jobs.cancel(job["id"])
        elapsed = int(time.monotonic() - started)
        if elapsed // 60 != last:
            last = elapsed // 60
            j = next(j for j in jobs.list() if j["id"] == job["id"])
            print(json.dumps({k: j.get(k) for k in ("id", "stage", "status", "step", "elapsed_seconds", "message")}), flush=True)
        time.sleep(1)
    result = next(j for j in jobs.list() if j["id"] == job["id"])
    if budget_stop and result["status"] == "cancelled" and keep_budget_checkpoints:
        result["budget_limited"] = True
    elif result["status"] != "completed": raise RuntimeError(result["message"])
    return result


def train(root, model):
    from ravi.local.jobs import Jobs
    study = verify_frozen(root)
    ensure_idle(root)
    if model != "sa3-medium":
        feasibility_report = root / f"{model}-feasibility.json"
        if not feasibility_report.exists() or json.loads(feasibility_report.read_text()).get("status") != "passed":
            raise ValueError("Pass the four-recording feasibility check before corpus training")
    plan = effective_protocol(root, study)["models"][model]
    from ravi.eval.pilot_readiness import require_reviewed_pilot
    require_reviewed_pilot(root, model, plan["steps"])
    report_path = root / f"{model}-training.json"
    if report_path.exists(): raise ValueError("Training report exists; inspect it instead of silently restarting")
    jobs = Jobs(Store(root), ROOT / ".local-runtime/stable-audio-3/optimized/mlx")
    report = {"model": model, "status": "starting", "started": time.time(), "fresh_run": True,
              "plan": plan, "protocol_amendments": study.get("protocol_amendments", [])}
    atomic_json(report_path, report)
    try:
        job = jobs.submit({"project_id": study["project_id"], "model_id": model,
                           "kind": "train", "steps": plan["steps"], "checkpoint_steps": plan["checkpoints"], "seed": 42})
        report.update(status="running", job_id=job["id"])
        atomic_json(report_path, report)

        report["job"] = wait_job(jobs, job, plan["hours"], keep_budget_checkpoints=True)
        report["checkpoints"] = [c for c in jobs.checkpoints(study["project_id"]) if c["job_id"] == job["id"] and c["step"] in plan["checkpoints"]]
        if not report["checkpoints"] or (not report["job"].get("budget_limited") and {c["step"] for c in report["checkpoints"]} != set(plan["checkpoints"])):
            raise ValueError("Missing planned checkpoints")
        report["budget_limited"] = report["job"].get("budget_limited", False)
        report.update(status="trained_listening_pending", finished=time.time())
    except BaseException as exc:
        report.update(status="failed", error=str(exc), finished=time.time())
        raise
    finally:
        jobs.close()
        atomic_json(report_path, report)


def ensure_idle(root):
    """Do not let a second Jobs instance mark the live owner's work interrupted."""
    if (root / "COMPUTE_PAUSED.json").exists():
        raise ValueError("Compute is paused at the user's request; do not start training or generation until they resume")
    for path in (root / "jobs").glob("*/job.json"):
        job = json.loads(path.read_text())
        if job["status"] in ("queued", "running", "cancelling"):
            raise ValueError(f"Study job {job['id']} is still active; wait for its owner")


def audio_check(path, seconds):
    import numpy as np
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] != 2 or abs(len(audio)/sr-seconds) > 1/sr:
        raise ValueError("Audio does not match requested stereo duration")
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
        raise ValueError("Audio is silent or nonfinite")
    return {"sha256": digest(path), "seconds": len(audio)/sr, "sample_rate": sr,
            "sample_peak": float(np.max(np.abs(audio)))}


def reclaim_cache(root, job_id):
    """Discard only reproducible study intermediates after successful training."""
    job_dir = root/"jobs"/job_id
    job = json.loads((job_dir/"job.json").read_text())
    if job["kind"] != "train" or job["status"] not in ("completed", "cancelled"):
        raise ValueError("Only finished training caches may be reclaimed")
    spec = json.loads((job_dir/"request.json").read_text())
    allowed = (Store(root).project_dir(spec["project_id"])/"cache").resolve()
    report_path = job_dir/"reclaimed-cache.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["status"] == "completed": return
    else:
        files = []
        for key in ("prepared_dir", "latents_dir"):
            directory = Path(spec[key]).resolve()
            if not directory.is_relative_to(allowed): raise ValueError("Cache path escapes the study project")
            for path in directory.rglob("*"):
                if path.is_symlink(): raise ValueError("Unexpected symlink in disposable cache")
                if path.is_file() and (path.suffix in (".wav", ".pt", ".npy", ".npz") or path.name == "ready.json"):
                    files.append({"path":str(path.relative_to(root)),"sha256":digest(path),"bytes":path.stat().st_size})
        report = {"status":"reclaiming","files":files,"bytes":sum(f["bytes"] for f in files),
                  "reason":"Regenerable study intermediates; source audio, metadata and adapters retained"}
        atomic_json(report_path,report)
    for item in report["files"]:
        path = (root/item["path"]).resolve()
        if not path.is_relative_to(allowed): raise ValueError("Invalid cache reclamation record")
        if path.exists():
            if digest(path) != item["sha256"]: raise ValueError("Cache changed during reclamation")
            path.unlink()
    report.update(status="completed",finished=time.time())
    atomic_json(report_path,report)


def feasibility_tracks(source):
    chosen, families = [], set()
    for track in sorted(source["tracks"], key=lambda t: t["id"]):
        if track["split"] == "train" and track["family"] not in families:
            chosen.append(copy.deepcopy(track)); families.add(track["family"])
        if len(chosen) == 4: break
    if len(chosen) != 4: raise ValueError("Need four distinct training families")
    validation = next((t for t in source["tracks"] if t["split"] == "validation"
                       and t.get("study_role") == "development" and t["family"] not in families), None)
    if validation is None: raise ValueError("Need a separate development validation recording")
    return [*chosen, copy.deepcopy(validation)]


def feasibility(root, model):
    from ravi.local.jobs import Jobs
    if model == "sa3-medium": raise ValueError("SA3 already has measured local training evidence")
    study = verify_frozen(root)
    ensure_idle(root)
    report_path = root / f"{model}-feasibility.json"
    if report_path.exists(): raise ValueError("Feasibility report exists; inspect it before another attempt")
    store = Store(root)
    source = store.get(study["project_id"])
    chosen = feasibility_tracks(source)
    project = store.create(f"{model} · four-recording feasibility")
    project.update(profile="32gb", model_id=model, tracks=chosen, description=source["description"])
    for track in chosen:
        for field in ("path", "original_path"):
            dest = store.asset_path(project["id"], track[field])
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists(): os.link(store.asset_path(source["id"], track[field]), dest)
    store.save(project)
    report = {"model": model, "status": "running", "project_id": project["id"],
              "training_ids": [t["id"] for t in chosen if t["split"] == "train"],
              "validation_ids": [t["id"] for t in chosen if t["split"] == "validation"],
              "started": time.time(), "jobs": []}
    atomic_json(report_path, report)
    jobs = Jobs(store, ROOT / ".local-runtime/stable-audio-3/optimized/mlx")
    try:
        job = jobs.submit({"project_id": project["id"], "model_id": model, "kind": "train", "steps": 100, "seed": 42})
        report["training_job_id"] = job["id"]
        atomic_json(report_path, report)
        trained = wait_job(jobs, job, 2)
        report["jobs"].append(trained)
        if trained.get("swap_growth_gb", 0) > 4: raise ValueError("Feasibility exceeded 4 GiB swap growth")
        cp = next(c for c in jobs.checkpoints(project["id"]) if c["job_id"] == job["id"] and c["step"] == 100)
        prompt = json.loads((root / "prompts.json").read_text())[0]["prompt"]
        hashes = []
        for condition in ("original", "adapted"):
            request = {"project_id": project["id"], "model_id": model, "kind": "generate",
                       "prompt": "rvkr, " + prompt, "seconds": 30, "seed": 61108}
            if condition == "adapted": request["adapter_id"] = cp["id"]
            render_job = jobs.submit(request)
            report[condition + "_job_id"] = render_job["id"]
            atomic_json(report_path, report)
            result = wait_job(jobs, render_job, .75)
            report["jobs"].append(result)
            path = root / "jobs" / result["id"] / "render.wav"
            report[condition] = audio_check(path, 30)
            hashes.append(report[condition]["sha256"])
            if result.get("swap_growth_gb", 0) > 4: raise ValueError("Generation exceeded 4 GiB swap growth")
        if hashes[0] == hashes[1]: raise ValueError("Reloaded adapter produced identical audio to the original")
        report.update(status="passed", checkpoint=cp, finished=time.time(),
                      interpretation="Mechanical feasibility only. Musical quality requires listening.")
    except BaseException as exc:
        report.update(status="failed", error=str(exc), finished=time.time())
        raise
    finally:
        jobs.close()
        atomic_json(report_path, report)


def render(root, model, role, *, checkpoint_steps=None):
    from ravi.local.jobs import Jobs
    study = verify_frozen(root)
    ensure_idle(root)
    config = effective_protocol(root, study)
    training = json.loads((root / f"{model}-training.json").read_text())
    if training["status"] != "trained_listening_pending": raise ValueError("Training did not finish successfully")
    checkpoints = training["checkpoints"]
    if checkpoint_steps is not None:
        requested = set(checkpoint_steps)
        checkpoints = [c for c in checkpoints if c['step'] in requested]
        if not requested or {c['step'] for c in checkpoints} != requested:
            raise ValueError('Requested render checkpoints are unavailable')
    if role == "evaluation":
        selection = json.loads((root / f"{model}-selection.json").read_text())
        checkpoints = [c for c in checkpoints if c["id"] == selection["checkpoint_id"]]
        if len(checkpoints) != 1 or digest(root / checkpoints[0]["path"]) != selection["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint is missing or changed")
    prompts = [p for p in json.loads((root / "prompts.json").read_text()) if p["role"] == role]
    path = root / f"{model}-{role}-renders.json"
    journal_path = root / f"{model}-{role}-journal.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else {}
    jobs = Jobs(Store(root), ROOT / ".local-runtime/stable-audio-3/optimized/mlx")
    try:
        for prompt in prompts:
            for seed in config["render_seeds"]:
                for cp in [None, *checkpoints]:
                    key = f"{prompt['id']}:{seed}:{cp['id'] if cp else 'original'}"
                    previous = next((r for r in rows if r["render_key"] == key), None)
                    if previous:
                        validate_render_evidence(root, previous, prompt, config, model, cp,
                            allow_historical=historical_reuse_allowed(root, model, role))
                        continue
                    if key in journal:
                        result = next(j for j in jobs.list() if j["id"] == journal[key])
                        if result["status"] != "completed": raise ValueError("Recorded render failed or was interrupted; inspect its job before retrying")
                    else:
                        request = {"project_id": study["project_id"], "model_id": model, "kind": "generate",
                                   "prompt": "rvkr, " + prompt["prompt"], "seconds": config["render_seconds"], "seed": seed}
                        if cp: request["adapter_id"] = cp["id"]
                        job = jobs.submit(request)
                        journal[key] = job["id"]
                        atomic_json(journal_path, journal)
                        result = wait_job(jobs, job, .75)
                    job_dir = root / "jobs" / result["id"]
                    audio = job_dir / "render.wav"
                    checked = audio_check(audio, config["render_seconds"])
                    effective = json.loads((job_dir / "effective-inference.json").read_text())
                    settings = {k: effective[k] for k in INFERENCE_FIELDS if k in effective}
                    inference_spec = json.loads((job_dir/"infer.json").read_text())
                    rows.append({"render_key": key, "model": model, "condition": "adapted" if cp else "original",
                        "prompt_id": prompt["id"], "prompt": prompt["prompt"], "family": prompt["family"], "role": role,
                        "seed": seed, "seconds": config["render_seconds"], "path": str(audio),
                        "checkpoint_id": cp["id"] if cp else None, "checkpoint_step": cp["step"] if cp else 0,
                        "checkpoint_sha256": digest(root/cp["path"]) if cp else None,
                        "effective_prompt": effective["prompt_sent"], "inference_settings": settings,
                        "effective_config_path": str(job_dir/"effective-inference.json"),
                        "effective_config_sha256": digest(job_dir/"effective-inference.json"),
                        "generation_spec_sha256": digest(job_dir/"infer.json"),
                        "wrapper_source_sha256": inference_spec.get("wrapper_source", {}).get("sha256"),
                        "job_id": result["id"], **checked})
                    atomic_json(path, rows)
    finally:
        jobs.close()
    return rows


def package(root, models, role):
    from ravi.eval.local_model_listening import build_package
    study = verify_frozen(root)
    rows = []
    config = effective_protocol(root, study)
    prompts = [p["id"] for p in json.loads((root / "prompts.json").read_text()) if p["role"] == role]
    prompt_records = {p["id"]: p for p in json.loads((root / "prompts.json").read_text()) if p["role"] == role}
    for model in models:
        renders = json.loads((root / f"{model}-{role}-renders.json").read_text())
        training = json.loads((root / f"{model}-training.json").read_text())
        expected_cps = {c["id"] for c in training["checkpoints"]}
        if role == "evaluation": expected_cps = {json.loads((root / f"{model}-selection.json").read_text())["checkpoint_id"]}
        expected = {(p, s, c) for p in prompts for s in config["render_seeds"] for c in {None, *expected_cps}}
        if {(r["prompt_id"], r["seed"], r["checkpoint_id"]) for r in renders} != expected:
            raise ValueError("Listening renders are incomplete")
        for r in renders:
            checkpoint = next((cp for cp in training["checkpoints"] if cp["id"] == r["checkpoint_id"]), None)
            validate_render_evidence(root, r, prompt_records[r["prompt_id"]], config, model, checkpoint,
                allow_historical=historical_reuse_allowed(root, model, role))
        if role == "development":
            for adapted in (r for r in renders if r["condition"] == "adapted"):
                original = next(r for r in renders if r["condition"] == "original" and r["prompt_id"] == adapted["prompt_id"] and r["seed"] == adapted["seed"])
                tag = model + "@" + str(adapted["checkpoint_step"])
                rows.extend([{**r, "backend_model": model, "model": tag} for r in (original, adapted)])
        else: rows.extend(renders)
    name = "-".join(models) + "-" + role
    reuse = {}
    if len(models) > 1:
        for model in models:
            old_key = root/"private"/f"{model}-{role}-key.json"
            if old_key.exists():
                for pair in json.loads(old_key.read_text())["pairs"].values():
                    for sample in pair.values():
                        audio = root/"listening"/f"{model}-{role}"/sample["filename"]
                        reuse[sample["playback_sha256"]] = audio
    result = build_package(rows, root/"listening"/name, root/"private"/(name+"-key.json"), study["study_id"], reuse_audio=reuse)
    atomic_json(root/"listening"/name/"package-report.json", result)
    print(json.dumps({**result, "path": str(root/"listening"/name)}), flush=True)


def select(root, model, responses, key_path=None):
    from ravi.eval.local_model_listening import score_responses
    verify_frozen(root)
    path = root / f"{model}-selection.json"
    if path.exists(): raise ValueError("Selection is already frozen")
    key_path = key_path or root/"private"/f"{model}-development-key.json"
    key = json.loads(key_path.read_text())
    response = json.loads(responses.read_text())
    score_responses(response, key)  # Validate package identity and scale bounds.
    scores = {}
    for pair_id, pair in key["pairs"].items():
        if pair["A"].get("backend_model", pair["A"]["model"]) != model: continue
        for sample in ("A", "B"):
            rating = response.get("answers", {}).get(pair_id, {}).get(sample, {})
            if not rating.get("usefulness") or not rating.get("prompt_fit"):
                raise ValueError("Rate usefulness and prompt fit for every development sample before selection")
        label = next(label for label in ("A", "B") if pair[label]["condition"] == "adapted")
        row = pair[label]
        rating = response.get("answers", {}).get(pair_id, {}).get(label, {})
        if not rating.get("usefulness") or not rating.get("prompt_fit"):
            raise ValueError("Rate usefulness and prompt fit for every development sample before selection")
        group = scores.setdefault(row["checkpoint_id"], {"step": row["checkpoint_step"], "usefulness": [], "prompt_fit": [], "defects": 0, "sha256": row["checkpoint_sha256"]})
        for field in ("usefulness", "prompt_fit"): group[field].append(int(rating[field]))
        group["defects"] += bool(str(rating.get("defects", "")).strip())
    for s in scores.values():
        for field in ("usefulness", "prompt_fit"): s[field] = sum(s[field])/len(s[field])
    if not scores: raise ValueError("The listening key has no development pairs for this model")
    winner = min(scores, key=lambda c: (-scores[c]["usefulness"], -scores[c]["prompt_fit"], scores[c]["defects"], scores[c]["step"]))
    atomic_json(path, {"model": model, "checkpoint_id": winner, "checkpoint_sha256": scores[winner]["sha256"],
        "step": scores[winner]["step"], "scores": scores, "response_sha256": digest(responses),
        "key_sha256": digest(key_path), "selected": time.time(), "basis": "Development ratings only"})
    print(json.dumps({"model": model, "selected_step": scores[winner]["step"]}))


def queue(root):
    """One CPU supervisor. Model work is serial; failures remain visible."""
    import fcntl
    lock = (root / "queue.lock").open("a")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: raise ValueError("A study queue is already running")
    report_path = root / "queue.json"
    report = {"pid": os.getpid(), "started": time.time(), "status": "waiting_for_sa3", "stages": {}}
    atomic_json(report_path, report)
    deadline = time.monotonic() + 8*3600
    while True:
        training = json.loads((root / "sa3-medium-training.json").read_text())
        if training["status"] not in ("running", "starting"): break
        if time.monotonic() > deadline: raise TimeoutError("SA3 owner did not finish within eight hours")
        time.sleep(15)
    def stage(name, action):
        report.update(status="running", current_stage=name)
        atomic_json(report_path, report)
        try:
            action()
            report["stages"][name] = {"status": "completed", "finished": time.time()}
            return True
        except Exception as exc:
            report["stages"][name] = {"status": "failed", "error": str(exc), "finished": time.time()}
            return False
        finally:
            atomic_json(report_path, report)
    def development(model):
        trained = json.loads((root/f"{model}-training.json").read_text())
        if trained["status"] == "trained_listening_pending": reclaim_cache(root, trained["job_id"])
        render(root, model, "development")
        dest = root/"listening"/f"{model}-development"
        if not dest.exists(): package(root, [model], "development")
        elif not (root/"private"/f"{model}-development-key.json").exists():
            raise ValueError("Incomplete package exists; inspect before rebuilding")
    stage("sa3-medium-development", lambda: development("sa3-medium"))
    eligible = []
    for model in ("ace-step-xl", "yue2"):
        path = root / f"{model}-feasibility.json"
        if path.exists():
            prior = json.loads(path.read_text())
            passed = prior["status"] == "passed"
            report["stages"][model+"-feasibility"] = {"status":"completed" if passed else "failed", "previous_report":str(path), "error":prior.get("error")}
        else:
            passed = stage(model+"-feasibility", lambda m=model: feasibility(root, m))
        if passed:
            feasibility_report = json.loads(path.read_text())
            reclaim_cache(root, feasibility_report["training_job_id"])
            eligible.append(model)
    for model in sorted(eligible, key=lambda m: (m != "yue2", m)):
        path = root / f"{model}-training.json"
        if path.exists():
            prior = json.loads(path.read_text())
            trained = prior["status"] == "trained_listening_pending"
            report["stages"][model+"-training"] = {"status":"completed" if trained else "failed", "previous_report":str(path), "error":prior.get("error")}
        else:
            trained = stage(model+"-training", lambda m=model: train(root, m))
        if trained: stage(model+"-development", lambda m=model: development(m))
    all_models = ["sa3-medium", "ace-step-xl", "yue2"]
    if all((root/"private"/f"{model}-development-key.json").exists() for model in all_models):
        combined = root/"listening"/("-".join(all_models)+"-development")
        if not combined.exists(): stage("combined-development", lambda: package(root, all_models, "development"))
        report["combined_listening_path"] = str(combined) if combined.exists() else None
    failures = [name for name, stage in report["stages"].items() if stage["status"] == "failed"]
    report.update(status="needs_attention" if failures else "awaiting_development_ratings", failures=failures, finished=time.time())
    report.pop("current_stage", None)
    atomic_json(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "train", "feasibility", "render", "package", "select", "score", "queue", "status"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", choices=["sa3-medium", "ace-step-xl", "yue2"], default="sa3-medium")
    parser.add_argument("--models", nargs="+", choices=["sa3-medium", "ace-step-xl", "yue2"])
    parser.add_argument("--role", choices=["development", "evaluation"], default="development")
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "freeze": freeze(root)
    elif args.command == "train": train(root, args.model)
    elif args.command == "feasibility": feasibility(root, args.model)
    elif args.command == "render": render(root, args.model, args.role)
    elif args.command == "package": package(root, args.models or [args.model], args.role)
    elif args.command == "queue": queue(root)
    elif args.command == "select":
        if not args.responses: parser.error("select requires --responses")
        select(root, args.model, args.responses, args.key)
    elif args.command == "score":
        if not all((args.responses, args.key, args.output)): parser.error("score requires --responses, --key and --output")
        from ravi.eval.local_model_listening import score_responses
        if args.output.exists(): raise ValueError("Score output already exists")
        atomic_json(args.output, score_responses(json.loads(args.responses.read_text()), json.loads(args.key.read_text())))
    else:
        verify_frozen(root)
        for path in sorted(root.glob("*.json")):
            if path.name.endswith(("-training.json", "-feasibility.json")) or path.name == "queue.json":
                report = json.loads(path.read_text())
                info = {"file": path.name, **{k:report[k] for k in ("status", "current_stage", "error", "job_id") if k in report}}
                if report.get("job_id"):
                    job = json.loads((root/"jobs"/report["job_id"]/"job.json").read_text())
                    info.update({k:job.get(k) for k in ("step", "elapsed_seconds", "swap_growth_gb")})
                print(json.dumps(info))


if __name__ == "__main__": main()
