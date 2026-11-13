"""Run a separate 100-update conditioning-fix pilot without altering old reports."""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.jobs import Jobs
from ravi.local.store import Store, atomic_json
from ravi.local.backends import recipe
from scripts.local_model_study import DEFAULT_ROOT, ensure_idle, wait_job, audio_check

root = DEFAULT_ROOT
out = root / 'diagnostics/corrected-ace-pilot'
out.mkdir(exist_ok=False)
ensure_idle(root)
old = json.loads((root / 'ace-step-xl-feasibility.json').read_text())
project_id = old['project_id']
report = {'status':'running', 'started':time.time(), 'project_id':project_id,
          'recipe':recipe('ace-step-xl'), 'steps':100,
          'purpose':'Fresh conditioning-corrected pilot; mechanical validation and listening required before extending',
          'jobs':[]}
jobs = Jobs(Store(root), ROOT / '.local-runtime/stable-audio-3/optimized/mlx')
try:
    job = jobs.submit({'project_id':project_id, 'model_id':'ace-step-xl', 'kind':'train',
                       'steps':100, 'checkpoint_steps':[1,100], 'seed':42})
    report['training_job_id'] = job['id']
    atomic_json(out/'report.json', report)
    report['jobs'].append(wait_job(jobs, job, 2))
    cp = next(c for c in jobs.checkpoints(project_id) if c['job_id']==job['id'] and c['step']==100)
    report['checkpoint'] = cp
    prompt = next(p['prompt'] for p in json.loads((root/'prompts.json').read_text()) if p['id']=='dev4')
    for condition in ['original','adapted']:
        request = {'project_id':project_id,'model_id':'ace-step-xl','kind':'generate',
                   'prompt':'rvkr, '+prompt, 'seconds':30, 'seed':61109}
        if condition=='adapted': request['adapter_id']=cp['id']
        job = jobs.submit(request)
        report[condition+'_job_id']=job['id']
        atomic_json(out/'report.json',report)
        report['jobs'].append(wait_job(jobs,job,.75))
        report[condition]=audio_check(root/'jobs'/job['id']/'render.wav',30)
    if report['original']['sha256']==report['adapted']['sha256']:
        raise ValueError('Reloaded pilot adapter produced identical audio')
    report['status']='mechanical_checks_passed_listening_pending'
except BaseException as exc:
    report.update(status='failed',error=str(exc))
    raise
finally:
    jobs.close()
    report['finished']=time.time()
    atomic_json(out/'report.json',report)
