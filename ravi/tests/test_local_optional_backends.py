import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from ravi.local import catalog as catalog_module
from ravi.local.backends import readiness, ACE_REVISION, PACKS
from ravi.local.jobs import Jobs
from ravi.local.store import Store, atomic_json


def test_yue_decoder_offset_does_not_shorten_requested_audio():
    from ravi.local.yue_backend import inference_frames
    # The failed 750-frame render had 1,439,936 samples at 48 kHz.
    assert inference_frames(30) == 751
    for seconds in (1, 15, 30, 30.001, 60):
        frames = inference_frames(seconds)
        assert 1920*frames-64 >= round(seconds*48000)
        assert 1920*(frames-1)-64 < round(seconds*48000)


def test_unregistered_and_malformed_runtimes_stay_visible_but_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog_module, "hardware", lambda: {"apple_silicon":True})
    atomic_json(tmp_path/"backends/ace-step-xl.json", {"schema":99})
    catalog = {m["id"]:m for m in catalog_module.catalog(tmp_path/"models",None)}
    assert not catalog["ace-step-xl"]["ready"]
    assert not catalog["ace-step-xl"]["installable"]
    assert catalog["ace-step-xl"]["capabilities"] == []
    assert not catalog["yue2"]["ready"]


def test_readiness_checks_pinned_weight_receipt_and_file_sizes(tmp_path):
    model_dir=tmp_path/"weights";model_dir.mkdir()
    atomic_json(tmp_path/"backends/ace-step-xl.json", dict(schema=1,model_id="ace-step-xl",
        python=__import__('sys').executable,source_dir=str(tmp_path),wrapper_dir=str(tmp_path),
        model_dir=str(model_dir),source_revision=ACE_REVISION))
    packs=[]
    for i,(repo,revision,folder,patterns) in enumerate(PACKS["ace-step-xl"]):
        path=model_dir/f"weight-{i}";path.write_bytes(b"weights")
        packs.append(dict(repo=repo,revision=revision,folder="",files=[dict(name=path.name,size=7)]))
    atomic_json(model_dir/"installed.json",dict(model="ace-step-xl",packs=packs))
    assert readiness(tmp_path,"ace-step-xl") is None
    (model_dir/"weight-0").write_bytes(b"partial")
    (model_dir/"weight-1").write_bytes(b"x")
    assert "incomplete" in readiness(tmp_path,"ace-step-xl")
    packs[0]["revision"]="wrong"
    atomic_json(model_dir/"installed.json",dict(model="ace-step-xl",packs=packs))
    assert "pinned model" in readiness(tmp_path,"ace-step-xl")


def test_peft_directory_step_and_broken_checkpoint_handling(tmp_path):
    store=Store(tmp_path);project=store.create("Test")
    atomic_json(tmp_path/"jobs/training/job.json",dict(id="training",project_id=project["id"],
        kind="train",status="completed",created=0,model_id="ace-step-xl"))
    path=tmp_path/"jobs/training/checkpoints/step=250/adapter_model.safetensors"
    path.parent.mkdir(parents=True)
    save_file({"weight":np.ones((2,2),dtype=np.float32)},path)
    broken=tmp_path/"jobs/training/checkpoints/step=500/adapter_model.safetensors"
    broken.parent.mkdir();broken.write_bytes(b"not a checkpoint")
    cps=Jobs(store,None).checkpoints(project["id"])
    assert len(cps)==1 and cps[0]["step"]==250 and cps[0]["model_id"]=="ace-step-xl"


def test_capabilities_reject_edit_before_starting_optional_worker(tmp_path,monkeypatch):
    store=Store(tmp_path);project=store.create("Test")
    project.update(model_id="ace-step-xl",profile="32gb");store.save(project)
    monkeypatch.setattr("ravi.local.jobs.catalog",lambda *args:[dict(id="ace-step-xl",ready=True,capabilities=["train","generate","prepare"])])
    with pytest.raises(ValueError,match="does not support edit"):
        Jobs(store,None).submit(dict(project_id=project["id"],kind="edit"))
    assert not list((tmp_path/"jobs").glob("*/request.json"))
