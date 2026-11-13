"""Execute the approved corrected 10k runs serially, then prepare Ravi's ZIP."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import atomic_json, digest
from ravi.local.backends import recipe
from ravi.eval.pilot_readiness import require_reviewed_pilot
from scripts.local_model_study import ensure_idle, verify_frozen, effective_protocol, train, render, package


def verify_completed_training(root, model, plan, expected_recipe):
    """Resume rendering only after every finished training checkpoint verifies."""
    report = json.loads((root / f'{model}-training.json').read_text())
    if (report.get('status') != 'trained_listening_pending' or report.get('budget_limited')
            or {c['step'] for c in report['checkpoints']} != set(plan['checkpoints'])):
        raise ValueError(f'{model} has not completed its requested training schedule')
    job = json.loads((root / 'jobs' / report['job_id'] / 'job.json').read_text())
    if job['status'] != 'completed' or job.get('step') != 10000 or job['recipe'] != expected_recipe:
        raise ValueError(f'{model} training completion or recipe changed')
    for cp in report['checkpoints']:
        path = root / cp['path']
        sidecar = path.parent / 'checkpoint.json' if model == 'ace-step-xl' else path.with_suffix('.json')
        record = json.loads(sidecar.read_text())
        if (record['step'] != cp['step'] or record['recipe'] != expected_recipe
                or record['weights_sha256'] != digest(path)):
            raise ValueError(f'{model} checkpoint changed or is incomplete')
        if model == 'ace-step-xl':
            from ravi.local.ace_backend import validate_adapter_conditioning
            validate_adapter_conditioning(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--resume-rendering', action='store_true',
                        help='Verify completed training and resume missing renders without retraining')
    args = parser.parse_args()
    root = ROOT / '.local-studio/three-model-study-20261109-corrected'
    ensure_idle(root)
    verify_frozen(root)
    decision = json.loads((root / 'approved-10k-plan.json').read_text())
    if decision['status'] != 'authorized' or decision['models'] != ['ace-step-xl', 'yue2']:
        raise ValueError('Missing full-run authorization')
    plans = effective_protocol(root)['models']
    for model in decision['models']:
        require_reviewed_pilot(root, model, 10000)
        if recipe(model) != decision['recipes'][model] or plans[model]['steps'] != 10000:
            raise ValueError('Recipe or training budget differs from the approved plan')
        if args.resume_rendering:
            verify_completed_training(root, model, plans[model], decision['recipes'][model])
        elif (root / f'{model}-training.json').exists():
            raise ValueError('Prior training report still occupies the destination')
    if shutil.disk_usage(root).free < 11 * 1024**3:
        raise ValueError('Need 11 GiB free for checkpoints, renders and delivery archive')
    if args.check_only:
        print('Ready: both reviewed pilots, unchanged recipes, frozen dataset, 10k budgets and disk checked')
        return
    status_path = root / 'approved-10k-progress.json'
    if status_path.exists() and not args.resume_rendering:
        raise ValueError('Progress record exists; inspect it before restarting')
    if args.resume_rendering:
        status = json.loads(status_path.read_text())
        if status['plan_sha256'] != digest(root / 'approved-10k-plan.json'):
            raise ValueError('Approved plan changed since the original run')
        status.setdefault('resumptions', []).append({'time': time.time(), 'previous_pid': status['pid'],
            'reason': 'Computer crash during rendering; completed training verified; no retraining'})
        status.update(status='running', pid=os.getpid())
        status.pop('error', None)
    else:
        status = {'status': 'running', 'pid': os.getpid(), 'started': time.time(),
                  'plan_sha256': digest(root / 'approved-10k-plan.json'), 'completed_stages': []}
    def save():
        atomic_json(status_path, status)
        (root / 'STATUS.txt').write_text(f"APPROVED 10K RUNS: {status['status']}\nStage: {status.get('stage')}\nSee approved-10k-progress.json and approved-10k.log.\n")
    def stage(name, action):
        status.update(stage=name, updated=time.time())
        save()
        action()
        status['completed_stages'].append({'stage': name, 'finished': time.time()})
        save()
    try:
        for model in decision['models']:
            if not args.resume_rendering:
                stage(model + '-10000-updates', lambda model=model: train(root, model))
            report = json.loads((root / f'{model}-training.json').read_text())
            if report.get('budget_limited') or {c['step'] for c in report['checkpoints']} != set(plans[model]['checkpoints']):
                raise ValueError(f'{model} did not complete the requested 10k schedule')
        for model in decision['models']:
            stage(model + '-development-renders', lambda model=model: render(root, model, 'development'))
        models = ['sa3-medium', 'ace-step-xl', 'yue2']
        stage('combined-listening-package', lambda: package(root, models, 'development'))
        folder = root / 'listening' / ('-'.join(models) + '-development')
        result = json.loads((folder / 'package-report.json').read_text())
        share = root / 'share'
        share.mkdir(exist_ok=True)
        archive = share / 'Musical-Sketch-Listening-Corrected-10k.zip'
        download = Path.home() / 'Downloads' / archive.name
        if archive.exists() or download.exists():
            raise ValueError('Refusing to replace an existing delivery archive')
        files = [p for p in folder.iterdir() if p.is_file()]
        if shutil.disk_usage(root).free < sum(p.stat().st_size for p in files) + 5*1024**3:
            raise ValueError('ZIP would risk the 5 GiB free-space reserve; package remains available')
        status.update(stage='zip-and-verify')
        save()
        partial = archive.with_suffix('.zip.partial')
        instructions = (f"Extract the whole ZIP, then open index.html. Keep the WAV files beside it.\n"
            f"{result['pairs']} pairs in {(result['pairs']+7)//8} sessions. Take breaks and export responses after each session.\n"
            "This is development listening for checkpoint selection. The final paper evaluation remains separate.\n"
            "Audio is loudness matched within each pair. Save responses and return them separately.\n")
        with zipfile.ZipFile(partial, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
            for path in sorted(files):
                zipped.write(path, path.name)
            zipped.writestr('START-HERE.txt', instructions)
        with zipfile.ZipFile(partial) as zipped:
            if zipped.testzip() is not None or any('key.json' in n.lower() or 'private' in n.lower() for n in zipped.namelist()):
                raise ValueError('Archive integrity or participant privacy validation failed')
        partial.rename(archive)
        # Both locations are on the same Mac volume; retain a single copy's disk usage.
        os.link(archive, download)
        if digest(archive) != digest(download):
            raise ValueError('Downloads archive verification failed')
        receipt = {'status': 'development_package_complete', 'archive': str(download),
                   'sha256': digest(download), 'pairs': result['pairs'], 'clips': result['clips'],
                   'sent_to_ravi': False, 'final_evaluation_complete': False,
                   'musical_quality_at_10k': 'Awaiting listening; 1k feedback does not certify later checkpoints'}
        atomic_json(share / 'corrected-10k-delivery.json', receipt)
        status.update(status='development_package_complete', archive=str(download), finished=time.time())
    except BaseException as exc:
        status.update(status='needs_attention', error=str(exc), finished=time.time())
        raise
    finally:
        save()
        message = ('Corrected three-model listening ZIP is ready in Downloads.' if status['status'] == 'development_package_complete'
                   else 'The corrected 10k listening run needs attention. Check approved-10k-progress.json.')
        subprocess.run(['/usr/bin/osascript', '-e',
            'on run argv\n display notification (item 1 of argv) with title "Ravi listening test" sound name "Glass"\nend run',
            message], check=False)


if __name__ == '__main__':
    main()
