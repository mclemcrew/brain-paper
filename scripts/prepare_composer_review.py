"""Copy a five-piece review collection into native storage, without overwriting data.

Model files are immutable hard links when on the same filesystem, copies otherwise.
Project/audio files are independent copies. No downloads or metadata approval.
"""
from pathlib import Path
import copy
import json
import os
import shutil
import sys
import time
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ravi.local.store import Store, atomic_json, digest
from ravi.local.analysis import FILES, pack_status
from ravi.local.catalog import catalog

SOURCE=Path(__file__).resolve().parents[1]/'.local-studio'
DEST=Path.home()/'Library/Application Support/org.ravi.composer-studio'
SOURCE_ID='44263c6cc32b4c85844ffc0affd2be6d'
SELECTION=[
 ('09687160e2e662449eeb6b5f','Quiet acoustic texture; check whether the suggested bass-guitar tag is appropriate.'),
 ('cf0480ed8347a4bd011d3dcb','Driving electronic material; check whether the sparse-solo description misses layers.'),
 ('b679e9f110e9cebfcb5ebdd8','Gentler instrumental material; compare the existing piano/bell description with the organ suggestion.'),
 ('a93084b87c301f7eacb4007c','Reported changes in energy and instrumentation; locate the actual boundaries by listening.'),
 ('392b927a05d8c4c5e87b61a4','Reported percussion/chime development; reserved for later held-out comparison.'),
]

def main():
    source=Store(SOURCE); target=Store(DEST)
    marker=SOURCE/'composer-review-ready.json'
    if marker.exists():
        report=json.loads(marker.read_text())
        if target.project_dir(report['project_id']).joinpath('project.json').exists():
            print(json.dumps(report,indent=2));return
    original=source.get(SOURCE_ID)
    pid=uuid.uuid4().hex
    staging=DEST/'projects'/('.review-'+pid)
    staging.mkdir(parents=True)
    p={'id':pid,'name':'Start here · five Ravi pieces','description':
       'Listen to each piece, check the machine draft, describe meaningful sections, then save and approve. '
       'The fifth piece stays held out. Existing descriptions are inherited corpus metadata, not newly verified.',
       'tracks':[],'assets':[],'selected_asset':None,'selection_history':[],
       'profile':'8gb','model_id':'sa3-small','created':time.time(),'updated':time.time()}
    notes=[]
    for index,(tid,question) in enumerate(SELECTION):
        t=copy.deepcopy(next(t for t in original['tracks'] if t['id']==tid))
        t.update(reviewed=False, metadata_source='Existing corpus description · review pending',
                 split='validation' if index==4 else 'train')
        for rel in {t['path'],t['original_path']}:
            src=source.asset_path(SOURCE_ID,rel);dst=staging/rel
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
            if digest(src)!=digest(dst):raise RuntimeError('Audio copy verification failed')
        p['tracks'].append(t)
        notes.append({'name':t['name'],'id':tid,'review_prompt':question,'split':t['split']})
    model_files=[p.name for p in (SOURCE/'models').glob('*.npz')]+['sa3-small.json']+[f'tagger/{f}' for f in FILES]
    linked=0
    for relative in model_files:
        src=SOURCE/'models'/relative;dst=DEST/'models'/relative
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            if digest(src)!=digest(dst):raise RuntimeError(f'Existing model differs; left unchanged: {dst}')
            continue
        if src.suffix=='.json':shutil.copy2(src,dst)
        else:
            try:os.link(src,dst);linked+=1
            except OSError:shutil.copy2(src,dst)
    atomic_json(staging/'project.json',p)
    staging.rename(target.project_dir(pid))
    runtime=Path('desktop/src-tauri/resources/ravi-local/_internal/sa3-mlx').resolve()
    report={'project_id':pid,'native_root':str(DEST),'name':p['name'],'recordings':notes,
            'hard_linked_immutable_models':linked,'tagger':pack_status(DEST),
            'models':catalog(DEST/'models',runtime),'review_complete':False}
    atomic_json(marker,report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
