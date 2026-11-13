import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from ravi.eval.local_model_listening import build_package, score_responses, validate_rows
from ravi.local.backends import effective_prompt
from ravi.local.store import atomic_json, digest, Store
from scripts.local_model_study import select_families, ensure_idle, select, reclaim_cache, feasibility_tracks, effective_protocol


def records(tmp_path):
    t = np.arange(8000)/8000
    rows = []
    for seed in (1, 2):
        for condition, amplitude in (("original", .1), ("adapted", .4)):
            path = tmp_path/f"secret-model-{condition}-{seed}.wav"
            sf.write(path, np.column_stack([amplitude*np.sin(2*np.pi*440*t)]*2), 8000, subtype="FLOAT")
            rows.append(dict(model="secret-model", condition=condition, prompt_id="p1", seed=seed,
                prompt="Gentle <strings>", family="held-out", seconds=1, effective_prompt="rvkr, Gentle strings",
                inference_settings={"steps": 8}, path=str(path), checkpoint_id="cp" if condition=="adapted" else None,
                checkpoint_step=2000 if condition=="adapted" else 0, checkpoint_sha256="checkpoint-hash"))
    return rows


def test_feasibility_preserves_four_training_families_and_development_validation():
    from ravi.local.metadata import readiness
    source = {"profile":"32gb", "tracks":[dict(id=str(i), name=f"Track {i}", family=str(i),
        split="train", caption="Quiet piano", reviewed=True, sample_rate=44100, duration=30) for i in range(6)]}
    source["tracks"] += [dict(id="final",split="validation",family="final",study_role="evaluation"),
                          dict(id="dev",split="validation",family="dev",study_role="development")]
    subset = feasibility_tracks(source)
    result = readiness({**source,"tracks":subset})
    assert result["ready"] and result["counts"]["train_tracks"] == 4
    assert result["counts"]["validation_tracks"] == 1
    assert result["counts"]["training_clips"] == 4
    assert subset[-1]["id"] == "dev"
    subset[0]["caption"] = "Changed"
    assert source["tracks"][0]["caption"] == "Quiet piano"
    source["tracks"].pop()
    with pytest.raises(ValueError,match="development validation"): feasibility_tracks(source)


def test_explicit_amendment_extends_budget_without_changing_frozen_data_protocol(tmp_path):
    original = {"render_seeds":[1,2], "models":{"yue2":{"steps":1000,"checkpoints":[1000],"hours":6}}}
    atomic_json(tmp_path/"protocol.json",original)
    base_hash=digest(tmp_path/"protocol.json")
    amendment={"base_protocol_sha256":base_hash,"models":{"yue2":{"steps":10000,"checkpoints":[1000,2000,4000,6000,8000,10000],"hours":6}}}
    path=tmp_path/"amendment.json";atomic_json(path,amendment)
    study={"protocol_sha256":base_hash,"protocol_amendments":[{"path":"amendment.json","sha256":digest(path)}]}
    active=effective_protocol(tmp_path,study)
    assert active["models"]["yue2"]["steps"]==10000
    assert active["render_seeds"]==[1,2]
    assert json.loads((tmp_path/"protocol.json").read_text())==original
    amendment["models"]["yue2"]["steps"]=9000;atomic_json(path,amendment)
    with pytest.raises(ValueError,match="amendment changed"):effective_protocol(tmp_path,study)


def test_family_selection_uses_actual_family_and_original_test_split():
    rows = [dict(track_id=f"t{i}", alt_family=str(i//2), human_caption="Music", caption_is_junk=False) for i in range(20)]
    selected = select_families(rows, {"1", "3"}, {f"t{i}" for i in range(2,20)}, 42, 5)
    assert selected == select_families(list(reversed(rows)), {"3", "1"}, {f"t{i}" for i in range(2,20)}, 42, 5)
    assert len({r["alt_family"] for r in selected}) == 5
    assert not {r["alt_family"] for r in selected} & {"0", "1", "3"}


def test_pairs_reject_changed_conditioning_and_incomplete_controls(tmp_path):
    rows = records(tmp_path)
    validate_rows(rows)
    bad = copy.deepcopy(rows); bad[1]["effective_prompt"] = "different"
    with pytest.raises(ValueError, match="effective_prompt"): validate_rows(bad)
    with pytest.raises(ValueError, match="Incomplete"): validate_rows(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"): validate_rows(rows+[rows[0]])


def test_blind_package_keeps_identity_private_and_scores_within_family(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=100*2**30))
    rows = records(tmp_path)
    destination, private = tmp_path/"participant", tmp_path/"private/key.json"
    report = build_package(rows, destination, private, "study")
    assert report["pairs"] == 2
    public = (destination/"index.html").read_text()+(destination/"study.json").read_text()
    for secret in ("secret-model", "original", "adapted", "checkpoint-hash", str(tmp_path)):
        assert secret not in public
    assert "Gentle &lt;strings&gt;" in public
    key = json.loads(private.read_text())
    response = {"study_id":"study", "package_id":report["package_id"], "answers":{}}
    for pair_id, pair in key["pairs"].items():
        adapted = next(k for k in pair if pair[k]["condition"] == "adapted")
        response["answers"][pair_id] = {"keep":adapted, **{label:{"usefulness":5 if label==adapted else 2, "prompt_fit":3} for label in pair}}
        assert abs(pair["A"]["playback_lufs"] - pair["B"]["playback_lufs"]) < .1
    result = score_responses(response, key)
    assert result["counts"]["secret-model"]["adapted"] == 2
    assert len(result["family_results"]) == 1
    assert result["family_results"][0]["usefulness_deltas"] == 3
    response["answers"] = {}
    assert score_responses(response,key)["counts"]["secret-model"]["unanswered"] == 2
    with pytest.raises(ValueError, match="replace"): build_package(rows,destination,private,"study")


def test_failed_package_leaves_no_partial_directory(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=100*2**30))
    rows = records(tmp_path)
    sf.write(rows[-1]["path"], np.zeros((8000,2)), 8000)
    with pytest.raises(ValueError, match="silent"):
        build_package(rows,tmp_path/"public",tmp_path/"private.json","study")
    assert not (tmp_path/"public").exists()
    assert not (tmp_path/"private.json").exists()


def test_combined_package_reuses_verified_audio_without_exposing_old_labels(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=100*2**30))
    rows=records(tmp_path)
    build_package(rows,tmp_path/"first",tmp_path/"first-key.json","study")
    first=json.loads((tmp_path/"first-key.json").read_text())
    reuse={r["playback_sha256"]:tmp_path/"first"/r["filename"] for p in first["pairs"].values() for r in p.values()}
    build_package(rows,tmp_path/"combined",tmp_path/"combined-key.json","study",reuse_audio=reuse)
    combined=json.loads((tmp_path/"combined-key.json").read_text())
    for pair in combined["pairs"].values():
        for r in pair.values():
            assert (tmp_path/"combined"/r["filename"]).stat().st_ino == reuse[r["playback_sha256"]].stat().st_ino


def test_trigger_is_added_once_and_original_is_not_silently_changed():
    assert effective_prompt({"prompt":"rvkr, piano","adapter_path":"cp","trigger":"rvkr"}) == "rvkr, piano"
    assert effective_prompt({"prompt":"piano","adapter_path":"cp","trigger":"rvkr"}) == "rvkr, piano"
    assert effective_prompt({"prompt":"piano","trigger":"rvkr"}) == "piano"


def test_active_study_owner_is_not_marked_interrupted(tmp_path):
    path=tmp_path/"jobs/abc/job.json"
    atomic_json(path,{"id":"abc","status":"running"})
    with pytest.raises(ValueError, match="still active"): ensure_idle(tmp_path)
    assert json.loads(path.read_text())["status"] == "running"


def test_selection_uses_development_ratings_and_earlier_tie(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.local_model_study.verify_frozen", lambda _: {})
    pairs, answers = {}, {}
    for step in (4000,2000):
        pair_id=str(step)
        pairs[pair_id]={"A":dict(model="m",family="f",condition="original"),
            "B":dict(model="m",family="f",condition="adapted",checkpoint_id=pair_id,checkpoint_step=step,checkpoint_sha256="hash"+pair_id)}
        answers[pair_id]={"A":{"usefulness":"3","prompt_fit":"4"},"B":{"usefulness":"4","prompt_fit":"4"},"keep":"B"}
    pairs["other"]={"A":dict(model="other",family="f",condition="original"),
        "B":dict(model="other",family="f",condition="adapted",checkpoint_id="wrong",checkpoint_step=10,checkpoint_sha256="otherhash")}
    answers["other"]={"A":{"usefulness":"1","prompt_fit":"1"},"B":{"usefulness":"5","prompt_fit":"5"},"keep":"B"}
    atomic_json(tmp_path/"private/m-development-key.json",dict(study_id="s",package_id="p",pairs=pairs))
    response=tmp_path/"responses.json"
    atomic_json(response,dict(study_id="s",package_id="p",answers=answers))
    select(tmp_path,"m",response)
    assert json.loads((tmp_path/"m-selection.json").read_text())["step"] == 2000
    with pytest.raises(ValueError, match="frozen"): select(tmp_path,"m",response)


def test_cache_reclamation_retains_originals_checkpoints_and_provenance(tmp_path):
    store=Store(tmp_path);p=store.create("study")
    base=store.project_dir(p["id"])
    audio=base/"cache/key/audio";latent=base/"cache/key/latents"
    audio.mkdir(parents=True);latent.mkdir()
    (audio/"prepared.wav").write_bytes(b"generated")
    (latent/"latent.pt").write_bytes(b"encoded")
    atomic_json(audio/"source.json",{"source_track":"original"})
    atomic_json(latent/"ready.json",{"ready":True})
    original=base/"original.wav";original.write_bytes(b"original")
    jobdir=tmp_path/"jobs/train"
    atomic_json(jobdir/"job.json",dict(kind="train",status="completed"))
    atomic_json(jobdir/"request.json",dict(project_id=p["id"],prepared_dir=str(audio),latents_dir=str(latent)))
    (jobdir/"checkpoint.safetensors").write_bytes(b"adapter")
    reclaim_cache(tmp_path,"train")
    assert original.read_bytes()==b"original"
    assert (jobdir/"checkpoint.safetensors").read_bytes()==b"adapter"
    assert (audio/"source.json").exists()
    assert not (audio/"prepared.wav").exists() and not (latent/"ready.json").exists()
    report=json.loads((jobdir/"reclaimed-cache.json").read_text())
    assert report["status"]=="completed" and len(report["files"])==3
    reclaim_cache(tmp_path,"train")  # Completed reclamation is idempotent.


def test_cache_reclamation_refuses_original_path(tmp_path):
    store=Store(tmp_path);p=store.create("study")
    atomic_json(tmp_path/"jobs/train/job.json",dict(kind="train",status="completed"))
    atomic_json(tmp_path/"jobs/train/request.json",dict(project_id=p["id"],prepared_dir=str(store.project_dir(p["id"])),latents_dir=str(tmp_path)))
    with pytest.raises(ValueError,match="escapes"): reclaim_cache(tmp_path,"train")
