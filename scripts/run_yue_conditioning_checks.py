"""Serialize three YuE diagnostics after the corrected ACE pilot releases Metal."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import atomic_json

study = ROOT / '.local-studio/three-model-study-20261108'
destination = study / 'diagnostics/yue-matched-conditioning'
destination.mkdir(exist_ok=False)
report = {'status':'waiting_for_ace_pilot', 'pid':os.getpid(), 'started':time.time(), 'renders':[]}
atomic_json(destination/'report.json',report)
try:
    while True:
        pilot = json.loads((study/'diagnostics/corrected-ace-pilot/report.json').read_text())
        if pilot['status'] != 'running': break
        if time.time()-report['started'] > 3600:
            raise TimeoutError('ACE pilot did not release diagnostic queue within one hour')
        time.sleep(5)
    rows = json.loads((study/'yue2-development-renders.json').read_text())
    selected = [row for row in rows if row['prompt_id']=='dev4' and row['seed']==61109]
    original = next(row for row in selected if row['condition']=='original')
    adapted = [row for row in selected if row['condition']=='adapted']
    # Choose declared checkpoints, never select on the resulting sound.
    training = json.loads((study/'yue2-training.json').read_text())
    checkpoints = {cp['id']:cp for cp in training['checkpoints']}
    targets = [('base',original)]
    for step in (2000,10000):
        cp = next(cp for cp in checkpoints.values() if cp['step']==step)
        row = next(row for row in adapted if row['render_key'].endswith(':'+cp['id']))
        targets.append((str(step)+'-updates',row))
    for label,row in targets:
        report.update(status='running',current=label)
        atomic_json(destination/'report.json',report)
        with (destination/(label+'.log')).open('w') as log:
            subprocess.run([str(ROOT/'.local-runtime/torch-env/bin/python'),
                str(ROOT/'scripts/diagnose_yue_conditioning.py'), '--spec',
                str(study/'jobs'/row['job_id']/'infer.json'), '--output',str(destination/label),
                '--conditioning','text-only'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=2700)
        result = json.loads((destination/label/'diagnostic.json').read_text())
        report['renders'].append({'label':label,'status':result['status'],
            'path':str(destination/label/'render.wav'),'source_job_id':row['job_id']})
        atomic_json(destination/'report.json',report)
    report['status']='completed_listening_pending'
except BaseException as exc:
    report.update(status='failed',error=str(exc))
    raise
finally:
    report['finished']=time.time()
    atomic_json(destination/'report.json',report)
