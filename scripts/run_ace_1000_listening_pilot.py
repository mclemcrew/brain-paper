"""Run the authorized full-corpus pilot, then stop for listening at 1000 updates."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import Store, atomic_json, digest
from ravi.local.jobs import Jobs
from ravi.local.backends import recipe
from scripts.local_model_study import ensure_idle, verify_frozen, wait_job, audio_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='ace-1000-pilot-20261110')
    parser.add_argument('--model', choices=['ace-step-xl', 'yue2'], default='ace-step-xl')
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in ('.', '..'):
        raise ValueError('Run name must be a single directory name')
    root = ROOT / '.local-studio/three-model-study-20261109-corrected'
    ensure_idle(root)
    study = verify_frozen(root)
    plan = json.loads((root / 'pilot-plan.json').read_text())
    if plan['max_pilot_updates'] != 1000:
        raise ValueError('Expected the user-approved 1000-update stop')
    out = root / 'diagnostics' / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'starting', 'started': time.time(), 'pid': os.getpid(),
              'project_id': study['project_id'], 'model': args.model,
              'steps': 1000, 'checkpoint_steps': [100, 250, 500, 1000],
              'recipe': recipe(args.model), 'renders': [],
              'full_run_authorized': False, 'training_recordings': 100}
    def save():
        atomic_json(out / 'report.json', report)
        (root / 'STATUS.txt').write_text(
            f"{args.model} 1000-UPDATE PILOT: {report['status']}\n"
            f"Report: {out / 'report.json'}\n"
            'Full training remains blocked pending listening.\n')
    save()
    jobs = Jobs(Store(root), ROOT / '.local-runtime/stable-audio-3/optimized/mlx')
    try:
        job = jobs.submit({'project_id': study['project_id'], 'model_id': args.model,
                           'kind': 'train', 'steps': 1000,
                           'checkpoint_steps': report['checkpoint_steps'], 'seed': 42})
        report.update(status='training', training_job_id=job['id'])
        save()
        report['training_job'] = wait_job(jobs, job, 3)
        checkpoints = [c for c in jobs.checkpoints(study['project_id']) if c['job_id'] == job['id']]
        if {c['step'] for c in checkpoints} != set(report['checkpoint_steps']):
            raise ValueError('Missing requested pilot checkpoints')
        report['checkpoints'] = checkpoints
        cp = next(c for c in checkpoints if c['step'] == 1000)
        report.update(status='rendering', checkpoint_sha256=digest(root / cp['path']))
        save()
        prompts = [p for p in json.loads((root / 'prompts.json').read_text()) if p['role'] == 'development']
        for prompt in prompts:
            for condition in ['original', 'adapted']:
                request = {'project_id': study['project_id'], 'model_id': args.model,
                           'kind': 'generate', 'prompt': 'rvkr, ' + prompt['prompt'],
                           'seconds': 30, 'seed': 61109}
                if condition == 'adapted':
                    request['adapter_id'] = cp['id']
                job = jobs.submit(request)
                report['active_render_job_id'] = job['id']
                save()
                wait_job(jobs, job, .75)
                directory = root / 'jobs' / job['id']
                audio = directory / 'render.wav'
                row = {'prompt_id': prompt['id'], 'prompt': prompt['prompt'],
                       'condition': condition, 'seed': 61109, 'path': str(audio),
                       'job_id': job['id'], **audio_check(audio, 30),
                       'effective_config_sha256': digest(directory / 'effective-inference.json'),
                       'generation_spec_sha256': digest(directory / 'request.json')}
                report['renders'].append(row)
                save()
        report.update(status='listening_pending', finished=time.time())
        report.pop('active_render_job_id', None)
    except BaseException as exc:
        report.update(status='needs_attention', error=str(exc), finished=time.time())
        raise
    finally:
        jobs.close()
        save()


if __name__ == '__main__':
    main()
