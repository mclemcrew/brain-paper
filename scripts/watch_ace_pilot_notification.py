"""Notify the local user when the authorized pilot finishes or needs attention."""
import json
import argparse
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
study = ROOT / '.local-studio/three-model-study-20261109-corrected'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-name', default='ace-1000-pilot-20261110')
args = parser.parse_args()
if Path(args.run_name).name != args.run_name or args.run_name in ('.', '..'):
    raise ValueError('Run name must be a single directory name')
report_path = study / 'diagnostics' / args.run_name / 'report.json'
receipt = study / 'notifications' / (args.run_name + '.json')

if not receipt.exists():
    while True:
        if not report_path.exists():
            time.sleep(2)
            continue
        report = json.loads(report_path.read_text())
        model = 'YuE' if report.get('model') == 'yue2' else 'ACE-Step XL'
        status = report['status']
        if status in ('listening_pending', 'needs_attention'):
            message = (f'{model} finished 1,000 updates and its listening renders are ready. '
                       'Full training is stopped for review.' if status == 'listening_pending' else
                       f'The {model} pilot needs attention. Check its report before restarting.')
            break
        pid = report.get('pid')
        if pid:
            result = subprocess.run(['/bin/ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
            if result.returncode or 'run_ace_1000_listening_pilot.py' not in result.stdout:
                status = 'supervisor_exited'
                message = f'The {model} pilot stopped unexpectedly. Check its report before restarting.'
                break
        time.sleep(15)
    # Pass text as argv, never interpolate it into AppleScript source.
    result = subprocess.run(['/usr/bin/osascript', '-e',
        'on run argv\n display notification (item 1 of argv) with title "Ravi listening pilot" sound name "Glass"\nend run',
        message], capture_output=True, text=True)
    receipt.write_text(json.dumps({'time': time.time(), 'status': status,
        'notification_requested': result.returncode == 0, 'error': result.stderr,
        'message': message, 'report': str(report_path)}, indent=2) + '\n')
