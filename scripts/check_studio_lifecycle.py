"""Continue and cancel real training after smoke_studio.py succeeds."""
from pathlib import Path
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import Store, atomic_json
from ravi.local.jobs import Jobs
root = ROOT / '.local-studio'
report = json.loads((root / 'smoke-report.json').read_text())
pid = report['jobs'][1]['project_id']
binary = ROOT / '.build/dist/ravi-local/ravi-local'
jobs = Jobs(Store(root), binary.parent / '_internal/sa3-mlx', worker_binary=binary)
cp = jobs.checkpoints(pid)[0]
results = []
try:
    for cancel in (False, True):
        job = jobs.submit({'kind': 'train', 'project_id': pid, 'adapter_id': cp['id'],
                           'steps': 10000 if cancel else cp['step'] + 1})
        deadline = time.monotonic() + 180
        requested = False
        while jobs.active:
            if time.monotonic() > deadline:
                jobs.cancel(job['id'])
                raise RuntimeError('Lifecycle check timed out')
            if cancel and not requested and jobs.active.get('step', 0) > cp['step']:
                jobs.cancel(job['id'])
                requested = True
            time.sleep(.2)
        saved = next(j for j in jobs.list() if j['id'] == job['id'])
        assert saved['status'] == ('cancelled' if cancel else 'completed'), saved['message']
        candidates = [c for c in jobs.checkpoints(pid) if c['job_id'] == job['id']]
        assert candidates, 'No valid checkpoint retained'
        cp = candidates[0]
        results.append({'operation': 'cancel' if cancel else 'continue', 'job': saved, 'saved_step': cp['step']})
        print(results[-1]['operation'], saved['status'], 'checkpoint', cp['step'], flush=True)
finally:
    jobs.close()
    atomic_json(root / 'lifecycle-report.json', results)
