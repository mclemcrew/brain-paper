"""Bounded real-corpus acceptance test; all model processing uses the frozen offline worker."""
from pathlib import Path
import hashlib
import html
import json
import random
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ravi.local.store import Store, atomic_json, digest
from ravi.local.jobs import Jobs
from ravi.local.catalog import hardware

SOURCE=Path('/Users/mclemens/Downloads/ravi_dataset')
DATA=ROOT/'.local-studio'
OUT=DATA/'ravi-real-20261023'
OUT.mkdir(exist_ok=True)
manifest=pd.read_parquet(ROOT/'manifests/tracks.parquet')
splits=json.loads((ROOT/'manifests/splits.json').read_text())
report={'hardware':hardware(),'purpose':'Real-music local acceptance test, not a quality or 8 GB compatibility claim',
        'recipe':'sa3-small / 8gb workload / rank 8 / 15-second crops / full-mask training',
        'max_wall_seconds':1800,'jobs':[],'inventory':[],'selected':[],'checks':{}}
started=time.monotonic()
for path in sorted(SOURCE.glob('*.mp3')):
    try:
        info=sf.info(path)
        report['inventory'].append({'filename':path.name,'duration':info.duration,'sample_rate':info.samplerate,'channels':info.channels})
    except Exception as exc:report['inventory'].append({'filename':path.name,'error':str(exc)})
assert len(report['inventory'])==725
assert not any('error' in x for x in report['inventory'])
assert {r['audio_filename'] for _,r in manifest.iterrows()}=={x['filename'] for x in report['inventory']}
# Use existing family groups and official splits; round-robin genre buckets gives
# wider codec/content coverage than selecting the first dozen filenames.
used=set()
def choose(split,count):
    candidates=manifest[manifest.track_id.isin(splits[split])].sort_values('track_id')
    buckets={}
    for _,r in candidates.iterrows():
        if not isinstance(r.human_caption,str) or not r.human_caption.strip() or r.caption_is_junk:continue
        genre=str(r.id3_genre_raw).split(',')[0].strip()
        buckets.setdefault(genre,[]).append(r)
    chosen=[]
    while len(chosen)<count:
        progress=False
        for genre in sorted(buckets):
            while buckets[genre]:
                row=buckets[genre].pop(0)
                if int(row.alt_family) in used:continue
                used.add(int(row.alt_family));chosen.append(row);progress=True;break
            if len(chosen)==count:break
        if not progress:raise RuntimeError('Insufficient distinct families')
    return chosen
train=choose('train',12)
val=choose('val',4)
store=Store(DATA)
p=store.create('Ravi real-music pilot · 12 train / 4 held out')
report['project_id']=p['id']
for split,rows in [('train',train),('validation',val)]:
    for row in rows:
        path=SOURCE/row.audio_filename
        sha=digest(path)
        result=store.import_file(p['id'],path)
        track=next(t for t in result['project']['tracks'] if t['sha256']==sha)
        store.update(p['id'],{'track':{'id':track['id'],'caption':row.human_caption,'family':f'corpus-family-{row.alt_family}','split':split,'reviewed':True}})  # Test fixture only; not a new human caption audit.
        report['selected'].append({'track_id':row.track_id,'asset_id':track['id'],'filename':row.audio_filename,
            'family':int(row.alt_family),'split':split,'caption':row.human_caption,'caption_source':'existing manifests/tracks.parquet human_caption; not newly audited',
            'sha256':sha,'duration':track['duration']})
p=store.get(p['id'])
binary=ROOT/'.build/dist/ravi-local/ravi-local'
jobs=Jobs(store,binary.parent/'_internal/sa3-mlx',worker_binary=binary)
def persist():atomic_json(OUT/'report.json',report)
def run(kind,**extra):
    request={'kind':kind,'project_id':p['id'],'seconds':15,'seed':42,**extra}
    job=jobs.submit(request)
    while jobs.active:
        if time.monotonic()-started>1800:
            jobs.cancel(job['id']);raise RuntimeError('30-minute acceptance-test limit reached')
        time.sleep(.5)
    result=next(j for j in jobs.list() if j['id']==job['id'])
    report['jobs'].append(result);persist()
    print(kind,result['status'],result['elapsed_seconds'],'seconds',result.get('peak_mlx_gb'),'GB MLX',flush=True)
    if result['status']!='completed':raise RuntimeError(result['message'])
    return result
assets=[]
try:
    run('calibrate')
    cp20=jobs.checkpoints(p['id'])[0]
    run('train',steps=100,adapter_id=cp20['id'])
    cp100=jobs.checkpoints(p['id'])[0]
    report['checkpoints']={'step20':cp20,'step100':cp100}
    held=[t for t in p['tracks'] if t['split']=='validation']
    for i,t in enumerate(held[:3]):
        for name,adapter in [('base',''),('step20',cp20['id']),('step100',cp100['id'])]:
            j=run('generate',prompt=t['caption'],seed=42+i,adapter_id=adapter)
            a=next(a for a in store.get(p['id'])['assets'] if a['id']==j['id'])
            assets.append({'task':i,'condition':name,'asset':a,'prompt':t['caption'],'source_id':t['id']})
    t=held[0]
    j=run('edit',source_id=t['id'],start=8,end=16,prompt=t['caption'],adapter_id=cp100['id'])
    edit=next(a for a in store.get(p['id'])['assets'] if a['id']==j['id'])
    before,sr=sf.read(store.asset_path(p['id'],t['path']),dtype='float32',always_2d=True)
    after,sr2=sf.read(store.asset_path(p['id'],edit['path']),dtype='float32',always_2d=True)
    report['checks']['edit_outside_selection_exact']=(sr==sr2 and before.shape==after.shape and np.array_equal(before[:8*sr],after[:8*sr]) and np.array_equal(before[16*sr:],after[16*sr:]))
    assert report['checks']['edit_outside_selection_exact']
    run('transcribe',source_id=held[1]['id'],min_note=36,max_note=96,bpm=120)
    report['audio_statistics']=[]
    for a in store.get(p['id'])['assets']:
        path=store.asset_path(p['id'],a['path'])
        if path.suffix=='.wav':
            y,_=sf.read(path,dtype='float32');assert np.isfinite(y).all() and np.max(np.abs(y))>1e-6
            report['audio_statistics'].append({'asset_id':a['id'],'peak':float(abs(y).max()),'rms_dbfs':float(20*np.log10(max(1e-12,np.sqrt(np.mean(y.astype('float64')**2))))),'near_full_scale_fraction':float(np.mean(abs(y)>=.999))})
    report['checks']['audio_finite_and_non_silent']=True
    report['checks']['source_hashes_unchanged']=all(digest(SOURCE/t['filename'])==t['sha256'] for t in report['selected'])
    assert report['checks']['source_hashes_unchanged']
    # Check cache provenance, not just the project split declarations.
    calibration=report['jobs'][0]
    spec=json.loads((DATA/'jobs'/calibration['id']/'request.json').read_text())
    metas=[json.loads(f.read_text()) for f in Path(spec['prepared_dir']).glob('*.json') if f.name!='preparation.json']
    actual={m['source_track'] for m in metas}
    expected={t['id'] for t in p['tracks'] if t['split']=='train'}
    report['checks']['prepared_training_only']=actual==expected
    report['prepared_clips']=len(metas)
    assert actual==expected
    report['renders']=assets
    rng=random.Random(781)
    rows=[];answer_key=[]
    for i in range(3):
        versions=[a for a in assets if a['task']==i];rng.shuffle(versions)
        cells=[]
        for label,a in zip('ABC',versions):
            path=store.asset_path(p['id'],a['asset']['path'])
            relative=Path('..')/'projects'/p['id']/a['asset']['path']
            cells.append(f'<td>{label}<audio controls preload="none" src="{html.escape(str(relative))}"></audio><a download href="{html.escape(str(relative))}">Save WAV</a></td>')
            answer_key.append({'task':i+1,'label':label,'condition':a['condition'],'asset_id':a['asset']['id']})
        rows.append(f'<h2>Prompt {i+1}</h2><p>{html.escape(versions[0]["prompt"])}</p><table><tr>'+''.join(cells)+'</tr></table>')
    original_url=str(Path('..')/'projects'/p['id']/t['path'])
    edit_url=str(Path('..')/'projects'/p['id']/edit['path'])
    midi_asset=next(a for a in store.get(p['id'])['assets'] if a['kind']=='transcribe')
    midi_url=str(Path('..')/'projects'/p['id']/midi_asset['path'])
    report['midi_note_count']=len(midi_asset['notes'])
    rows.append(f'<h2>Passage edit: seconds 8–16</h2><p>Original decoded reference</p><audio controls preload="none" src="{original_url}"></audio><p>Edited version, unchanged outside the selection</p><audio controls preload="none" src="{edit_url}"></audio><a href="{edit_url}" download>Save edited WAV</a><h2>MIDI draft</h2><p>Different held-out piece; review the transcription in your DAW.</p><a href="{midi_url}" download>Save MIDI draft</a>')
    (OUT/'listen.html').write_text('<!doctype html><meta charset="utf-8"><title>Ravi local comparison</title><style>body{max-width:1100px;margin:40px auto;font:16px system-ui;background:#f5f4ee;color:#263a35}audio{display:block;width:320px;margin:15px 0}td{padding:12px}p{line-height:1.6}</style><h1>Ravi local model comparison</h1><p>Three matched prompts and seeds. A/B/C labels are shuffled within each row. Listen for prompt fit, musical continuity, artifacts, and preference. The answer key is separate. These short runs do not establish useful personalization.</p>'+''.join(rows))
    atomic_json(OUT/'listening-answer-key.json',answer_key)
    report['status']='passed'
except BaseException as exc:
    report['status']='failed';report['error']=str(exc);raise
finally:
    jobs.close();report['elapsed_seconds']=round(time.monotonic()-started,2);persist()
print('Results:',OUT,flush=True)
