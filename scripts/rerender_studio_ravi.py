"""Re-render existing real-data checkpoints after export fixes; do not retrain."""
from pathlib import Path
import html
import json
import random
import sys
import time
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from ravi.local.store import Store,atomic_json
from ravi.local.jobs import Jobs
DATA=ROOT/'.local-studio';OUT=DATA/'ravi-real-20261023'
r=json.loads((OUT/'report.json').read_text())
atomic_json(OUT/'before-export-fix.json',r)
s=Store(DATA);p=s.get(r['project_id']);binary=ROOT/'.build/dist/ravi-local/ravi-local'
jobs=Jobs(s,binary.parent/'_internal/sa3-mlx',worker_binary=binary)
new_jobs=[];new_renders=[];statistics=[]
def run(kind,**request):
    j=jobs.submit({'kind':kind,'project_id':p['id'],**request});deadline=time.monotonic()+300
    while jobs.active:
        if time.monotonic()>deadline:jobs.cancel(j['id']);raise RuntimeError('Render timeout')
        time.sleep(.5)
    result=next(x for x in jobs.list() if x['id']==j['id']);new_jobs.append(result)
    assert result['status']=='completed',result['message']
    a=next(a for a in s.get(p['id'])['assets'] if a['id']==j['id'])
    y,sr=sf.read(s.asset_path(p['id'],a['path']),dtype='float32',always_2d=True)
    assert np.isfinite(y).all()
    statistics.append({'asset_id':a['id'],'peak':float(abs(y).max()),'near_full_scale_fraction':float(np.mean(abs(y)>=.999)), 'render_levels':a.get('render_levels')})
    print(kind,round(result['elapsed_seconds'],2),'s',a.get('render_levels'),flush=True)
    return a
try:
    for old in r['renders']:
        spec=json.loads((DATA/'jobs'/old['asset']['id']/'request.json').read_text())
        a=run('generate',prompt=spec['prompt'],seed=spec['seed'],seconds=spec['seconds'],adapter_id=spec.get('adapter_id',''))
        assert a['render_levels']['applied_gain']>0
        assert statistics[-1]['peak']<=.980001
        new_renders.append({**old,'asset':a})
    old_edit=next(j for j in r['jobs'] if j['kind']=='edit')
    spec=json.loads((DATA/'jobs'/old_edit['id']/'request.json').read_text())
    source=next(t for t in p['tracks'] if t['path']==spec['source_path'])
    edit=run('edit',source_id=source['id'],start=8,end=16,prompt=spec['prompt'],seed=spec['seed'],adapter_id=spec['adapter_id'])
    before,sr=sf.read(s.asset_path(p['id'],source['path']),dtype='float32',always_2d=True)
    after,sr2=sf.read(s.asset_path(p['id'],edit['path']),dtype='float32',always_2d=True)
    assert sr==sr2 and before.shape==after.shape and np.array_equal(before[:8*sr],after[:8*sr]) and np.array_equal(before[16*sr:],after[16*sr:])
    r['jobs']=[j for j in r['jobs'] if j['kind'] not in ('generate','edit')]+new_jobs
    r['renders']=new_renders;r['audio_statistics']=statistics
    r['checks']['generated_wav_export_no_hard_clipping']=True
    r.pop('paired_output_differences',None)
    rows=[];key=[];rng=random.Random(781);listening=OUT/'level-matched';listening.mkdir(exist_ok=True)
    for task in range(3):
        versions=[a for a in new_renders if a['task']==task];rng.shuffle(versions)
        signals=[]
        for version in versions:
            y,sr=sf.read(s.asset_path(p['id'],version['asset']['path']),always_2d=True)
            loudness=float(pyln.Meter(sr).integrated_loudness(y));peak=float(abs(y).max())
            signals.append((y,sr,loudness,peak))
        target=min([-18.,*[l+20*np.log10(.98/max(1e-12,peak)) for _,_,l,peak in signals]])
        cells=[]
        for label,version,(y,sr,loudness,peak) in zip('ABC',versions,signals):
            gain=10**((target-loudness)/20);name=f'prompt-{task+1}-{label}.wav'
            sf.write(listening/name,y*gain,sr,subtype='FLOAT')
            cells.append(f'<td>{label}<audio controls preload="none" src="level-matched/{name}"></audio><a download href="level-matched/{name}">Save WAV</a></td>')
            key.append({'task':task+1,'label':label,'condition':version['condition'],'asset_id':version['asset']['id'],'target_lufs':target,'audition_gain_db':target-loudness})
        rows.append(f'<h2>Prompt {task+1}</h2><p>{html.escape(versions[0]["prompt"])}</p><p>Matched to {target:.1f} LUFS.</p><table><tr>'+''.join(cells)+'</tr></table>')
    def link(path):return str(Path('..')/'projects'/p['id']/path)
    midi=next(a for a in p['assets'] if a['kind']=='transcribe')
    rows.append(f'<h2>Passage edit: seconds 8–16</h2><p>Original decoded reference</p><audio controls preload="none" src="{link(source["path"])}"></audio><p>Edited version. These two preserve original level; only the selection changes.</p><audio controls preload="none" src="{link(edit["path"])}"></audio><a href="{link(edit["path"])}" download>Save edited WAV</a><h2>MIDI draft</h2><p>From a different held-out piece; review the detected notes in your DAW.</p><a href="{link(midi["path"])}" download>Save MIDI draft</a>')
    (OUT/'listen.html').write_text('<!doctype html><meta charset="utf-8"><title>Ravi local comparison</title><style>body{max-width:1100px;margin:40px auto;font:16px system-ui;background:#f5f4ee;color:#263a35}audio{display:block;width:320px;margin:15px 0}td{padding:12px}p{line-height:1.6}</style><h1>Ravi local model comparison</h1><p>Matched prompts and seeds; A/B/C shuffled within each row. Audition copies are loudness matched without hard clipping. Listen for prompt fit, musical continuity, artifacts, and preference. The answer key is separate. These short runs do not establish useful personalization.</p>'+''.join(rows))
    atomic_json(OUT/'listening-answer-key.json',key)
    r['status']='technical_checks_passed_listening_pending';r['listening']='Level-matched blinded A/B/C; see listen.html'
    atomic_json(OUT/'report.json',r)
finally:jobs.close()
