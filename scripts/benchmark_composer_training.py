"""Timed local training on a separate five-piece benchmark collection.
Existing captions are accepted solely as benchmark fixtures, not composer-reviewed labels.
"""
from pathlib import Path
import copy
import html
import json
import os
import shutil
import sys
import time
import uuid
import argparse
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ravi.local.store import Store, atomic_json, digest
from ravi.local.jobs import Jobs
from ravi.local.catalog import hardware
from ravi.local.metadata import preview

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', choices=['sa3-small','sa3-medium'], default='sa3-small')
parser.add_argument('--steps', type=int, choices=[100,500], default=500)
parser.add_argument('--store', type=Path)
args=parser.parse_args()
NATIVE=Path.home()/'Library/Application Support/org.ravi.composer-studio'
DATA=args.store.resolve() if args.store else NATIVE
OUT=ROOT/'.local-studio'/('training-benchmark-'+args.model+'-'+time.strftime('%Y%m%d-%H%M%S'))
OUT.mkdir(parents=True)
store=Store(DATA)
source_store=Store(NATIVE)
source_id='284804caa550439393c6080ba970bd37'
source=source_store.get(source_id)
source_bytes=(source_store.project_dir(source_id)/'project.json').read_bytes()
binary=ROOT/'.build/dist/ravi-local/ravi-local'
# Check persisted jobs before constructing Jobs, which performs crash recovery.
if any(json.loads(path.read_text())['status'] in ('queued','running','cancelling')
       for path in (DATA/'jobs').glob('*/job.json')):
    raise RuntimeError('An existing studio job is active; finish it before benchmarking.')
jobs=Jobs(store,binary.parent/'_internal/sa3-mlx',worker_binary=binary)
p=store.create(args.model+' timing benchmark · '+time.strftime('%Y-%m-%d %H:%M'))
p.update(model_id=args.model, profile='16gb' if args.model=='sa3-medium' else '8gb')
p['description']='Timing benchmark with existing whole-piece corpus captions; not a new composer review. Four training pieces, one held out.'
for t in source['tracks']:
    t=copy.deepcopy(t)
    for rel in {t['path'],t.get('original_path',t['path'])}:
        dst=store.asset_path(p['id'],rel);dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source_store.asset_path(source_id,rel),dst)
    t.update(sections=[], reviewed=True, metadata_source='Benchmark fixture · existing caption, not composer-verified',metadata_revision=1,metadata_history=[])
    p['tracks'].append(t)
store.save(p)
report={'status':'running','project_id':p['id'],'output':str(OUT),'hardware':hardware(),'jobs':[],
        'model_id':args.model,'profile':p['profile'],'target_steps':args.steps,
        'purpose':'Local timing and audition only; existing corpus captions are not newly verified.',
        'training_seconds':sum(t['duration'] for t in p['tracks'] if t['split']=='train'),
        'held_out_seconds':sum(t['duration'] for t in p['tracks'] if t['split']=='validation'),
        'preview':preview(p),'checkpoints':{},'renders':[]}
started=time.monotonic()
def persist():atomic_json(OUT/'report.json',report)
def run(kind,**extra):
    j=jobs.submit({'kind':kind,'project_id':p['id'],'seconds':15,'seed':42,**extra})
    print('Started',kind,j['id'],flush=True)
    while jobs.active:
        if time.monotonic()-started>900:
            jobs.cancel(j['id']);raise TimeoutError('15-minute benchmark limit reached')
        time.sleep(.5)
    record=next(x for x in jobs.list() if x['id']==j['id'])
    report['jobs'].append(record);persist()
    print(json.dumps({k:record.get(k) for k in ('kind','status','steps','elapsed_seconds','stage_seconds','peak_rss_gb','peak_mlx_gb','message')}),flush=True)
    if record['status']!='completed':raise RuntimeError(record['message'])
    return record
try:
    persist()
    run('calibrate')
    cp20=jobs.checkpoints(p['id'])[0];report['checkpoints']['20']=cp20
    run('train',steps=100,adapter_id=cp20['id'])
    cp100=jobs.checkpoints(p['id'])[0];report['checkpoints']['100']=cp100
    if args.steps==500:
        run('train',steps=500,adapter_id=cp100['id'])
        cp500=jobs.checkpoints(p['id'])[0];report['checkpoints']['500']=cp500
    held=next(t for t in p['tracks'] if t['split']=='validation')
    report['prompt']=held['caption']
    auditions=[('base',''),('step100',cp100['id'])]
    if args.steps==500: auditions.append(('step500',cp500['id']))
    for label,adapter in auditions:
        j=run('generate',prompt=held['caption'],adapter_id=adapter)
        a=next(a for a in store.get(p['id'])['assets'] if a['id']==j['id'])
        original=store.asset_path(p['id'],a['path'])
        y,sr=sf.read(original,dtype='float32',always_2d=True)
        if not np.isfinite(y).all() or np.max(np.abs(y))<1e-6:raise RuntimeError('Invalid/silent generated audio')
        sf.write(OUT/(label+'.wav'),y,sr,subtype='FLOAT')
        report['renders'].append({'condition':label,'asset':a,'lufs':float(pyln.Meter(sr).integrated_loudness(y)),
                                  'peak':float(np.max(np.abs(y))),'seconds':len(y)/sr})
    target=min(-18.,min(r['lufs']+20*np.log10(.98/max(r['peak'],1e-9)) for r in report['renders']))
    for r in report['renders']:
        y,sr=sf.read(OUT/(r['condition']+'.wav'),dtype='float32',always_2d=True)
        y*=10**((target-r['lufs'])/20)
        sf.write(OUT/(r['condition']+'-matched.wav'),y,sr,subtype='FLOAT')
    report['audition_lufs']=target
    report['source_collection_unchanged']=(source_store.project_dir(source_id)/'project.json').read_bytes()==source_bytes
    assert report['source_collection_unchanged']
    report['status']='completed_listening_pending'
    report['total_seconds']=round(time.monotonic()-started,2)
    persist()
    rows=''.join(f'<section><h2>{html.escape(r["condition"])}</h2><audio controls preload="none" src="{r["condition"]}-matched.wav"></audio></section>' for r in report['renders'])
    (OUT/'listen.html').write_text('<!doctype html><meta charset="utf-8"><title>Local training audition</title><style>body{font:18px system-ui;max-width:760px;margin:40px auto;padding:20px}section{margin:30px 0}audio{width:100%}</style><h1>Local training audition</h1><p>Same prompt, seed 42, 15 seconds; playback files matched to '+f'{target:.1f}'+' LUFS. Labels are visible; this is not a blind evaluation.</p><p>'+html.escape(held['caption'])+'</p>'+rows+'<p>Existing corpus captions; musical quality and personalization improvement remain unverified. Longer training may overfit this small collection.</p>')
    print('REPORT',OUT/'report.json',flush=True)
    audition=OUT/'listen.html'
    audition.write_text(audition.read_text().replace('Local training audition',
        html.escape(args.model)+' local training audition'))
except BaseException as e:
    report.update(status='failed',error=str(e),total_seconds=round(time.monotonic()-started,2));persist();raise
finally:jobs.close()
