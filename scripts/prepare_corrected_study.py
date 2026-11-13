"""Prepare an isolated correction run with the same frozen corpus and prompts."""
from pathlib import Path
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ravi.local.store import Store, atomic_json, digest
from ravi.local.backends import recipe
from scripts.local_model_study import DEFAULT_ROOT, verify_frozen

source = DEFAULT_ROOT
destination = ROOT/'.local-studio/three-model-study-20261109-corrected'
study = verify_frozen(source)
if destination.exists(): raise ValueError('Correction directory already exists; refusing to replace it')
destination.mkdir()

def copy_record_or_link_audio(src,dst):
    src,dst=Path(src),Path(dst)
    if src.suffix.lower() in {'.wav','.mp3','.flac','.safetensors','.npy','.pt'}:
        os.link(src,dst)
    else:
        shutil.copy2(src,dst)

for name in ['protocol.json','inventory.json','prompts.json','project-frozen.json']:
    shutil.copy2(source/name,destination/name)
for name in ['amendments','backends']:
    shutil.copytree(source/name,destination/name)
(destination/'models').mkdir()
for path in (source/'models').iterdir():
    (destination/'models'/path.name).symlink_to(path.resolve())
project=json.loads((source/'project-frozen.json').read_text())
old_store,new_store=Store(source),Store(destination)
for track in project['tracks']:
    for field in ['path','original_path']:
        old=old_store.asset_path(project['id'],track[field])
        new=new_store.asset_path(project['id'],track[field])
        new.parent.mkdir(parents=True,exist_ok=True)
        if not new.exists(): os.link(old,new)
new_store.save(project)
study.update(study_id=study['study_id']+'-conditioning-correction-20261109',
             correction_parent=str(source),correction_created=time.time())
atomic_json(destination/'study.json',study)

# These training results remain preserved. YuE reuse is conditional on matched
# text-only diagnostics; its previous semantic-conditioned renders are not copied.
for model in ['sa3-medium','yue2']:
    report=json.loads((source/f'{model}-training.json').read_text())
    job=report['job_id']
    shutil.copytree(source/'jobs'/job,destination/'jobs'/job,copy_function=copy_record_or_link_audio)
    report['reuse_provenance']={'source':str(source/f'{model}-training.json'),
        'sha256':digest(source/f'{model}-training.json'),
        'restriction':'Unchanged Stable Audio controls' if model=='sa3-medium' else 'Historical semantic-conditioned candidates only; no assumption that text-only diagnostics pass listening'}
    atomic_json(destination/f'{model}-training.json',report)
shutil.copy2(source/'sa3-medium-development-renders.json',destination/'sa3-medium-development-renders.json')
atomic_json(destination/'correction-plan.json',{
    'status':'prepared_quality_gate_pending','parent':str(source),
    'deadline':'2026-11-10 America/Chicago','created':time.time(),
    'same_frozen_corpus':True,'same_frozen_prompts':True,
    'ace_recipe':recipe('ace-step-xl'),
    'ace_plan':'Fresh feasibility followed by fresh 10000 updates; preserve checkpoints at 1000,2000,4000,6000,8000,10000',
    'yue_plan':'Listen to matched text-only baseline and existing adapters before choosing or running replacement generation',
    'sa3_plan':'Reuse hash-verified original development renders and completed checkpoints',
    'quality_gate':'User listening confirmation of usable corrected baseline and pilot; no musical-quality inference from numeric validity',
    'old_zip':'Preserved on quality hold; no distribution',
})
verify_frozen(destination)
print(destination)
