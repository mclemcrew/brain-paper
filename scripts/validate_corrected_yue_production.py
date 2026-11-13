"""Validate Studio YuE output against the isolated matched-conditioning checks."""
from pathlib import Path
import json
import hashlib
import sys
import time
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ravi.local.jobs import Jobs
from ravi.local.store import Store,atomic_json,digest
from scripts.local_model_study import wait_job,audio_check,verify_frozen

source=ROOT/'.local-studio/three-model-study-20261108'
root=ROOT/'.local-studio/three-model-study-20261109-corrected'
report_path=root/'yue-production-validation.json'
if report_path.exists(): raise ValueError('Validation report already exists')
report={'status':'waiting_for_instrumental_diagnostic','started':time.time(),'renders':[]}
atomic_json(report_path,report)
jobs=None
try:
    deadline=time.monotonic()+1500
    while True:
        p=source/'diagnostics/yue-instrumental-base/diagnostic.json'
        if p.exists() and json.loads(p.read_text())['status']!='running':break
        if time.monotonic()>deadline:raise TimeoutError('Instrumental diagnostic did not release GPU queue')
        time.sleep(5)
    study=verify_frozen(root)
    jobs=Jobs(Store(root),ROOT/'.local-runtime/stable-audio-3/optimized/mlx')
    training=json.loads((root/'yue2-training.json').read_text())
    cp=next(c for c in training['checkpoints'] if c['step']==10000)
    prompt=next(p['prompt'] for p in json.loads((root/'prompts.json').read_text()) if p['id']=='dev4')
    for label,adapter in [('base',None),('10000-updates',cp)]:
        request={'project_id':study['project_id'],'model_id':'yue2','kind':'generate',
                 'prompt':'rvkr, '+prompt,'seed':61109,'seconds':30}
        if adapter:request['adapter_id']=adapter['id']
        job=jobs.submit(request)
        report.update(status='running',current=label,job_id=job['id'])
        atomic_json(report_path,report)
        result=wait_job(jobs,job,.75)
        path=root/'jobs'/job['id']/'render.wav'
        check=audio_check(path,30)
        reference=source/'diagnostics/yue-matched-conditioning'/label/'render.wav'
        effective=json.loads((path.parent/'effective-inference.json').read_text())
        if effective['conditioning_mode']!='text-only' or effective['semantic_composer_used']:
            raise ValueError('Production conditioning does not match training')
        identical=digest(reference)==check['sha256']
        actual_audio,actual_sr=sf.read(path,dtype='float32',always_2d=True)
        reference_audio,reference_sr=sf.read(reference,dtype='float32',always_2d=True)
        samples_identical=actual_sr==reference_sr and np.array_equal(actual_audio,reference_audio)
        report['renders'].append({'label':label,'job_id':job['id'],'audio':check,
            'reference':str(reference),'reference_sha256':digest(reference),
            'byte_identical_to_diagnostic':identical,'pcm_identical_to_diagnostic':samples_identical,
            'pcm_sha256':hashlib.sha256(actual_audio.tobytes()).hexdigest(),
            'reference_pcm_sha256':hashlib.sha256(reference_audio.tobytes()).hexdigest(),'job':result})
        atomic_json(report_path,report)
        if not samples_identical:raise ValueError('Production audio samples differ from the controlled diagnostic; inspect before publication')
    report['status']='passed_listening_pending'
except BaseException as exc:
    report.update(status='failed',error=str(exc))
    raise
finally:
    if jobs is not None:jobs.close()
    report['finished']=time.time()
    atomic_json(report_path,report)
