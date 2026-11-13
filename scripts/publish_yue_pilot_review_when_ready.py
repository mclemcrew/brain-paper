"""Refresh the combined local review after the fresh YuE pilot stops."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
study = ROOT / '.local-studio/three-model-study-20261109-corrected'
report = study / 'diagnostics/yue-1000-pilot-20261110/report.json'
while True:
    data = json.loads(report.read_text())
    if data['status'] not in ('starting', 'training', 'rendering'):
        break
    process = subprocess.run(['/bin/ps', '-p', str(data['pid']), '-o', 'command='], capture_output=True, text=True)
    if process.returncode or 'run_ace_1000_listening_pilot.py' not in process.stdout:
        raise RuntimeError('YuE supervisor exited without a final report; review was not relabeled')
    time.sleep(15)
result = subprocess.run([sys.executable, str(ROOT / 'scripts/build_1000_pilot_review.py')], capture_output=True, text=True)
(study / 'notifications/yue-review-publication.json').write_text(json.dumps({
    'time': time.time(), 'pilot_status': data['status'], 'returncode': result.returncode,
    'output': result.stdout, 'error': result.stderr}, indent=2) + '\n')
if result.returncode:
    raise RuntimeError(result.stderr)
if data['status'] == 'listening_pending':
    subprocess.run(['/usr/bin/osascript', '-e',
        'display notification "Fresh YuE samples have been added to the review in Downloads. Reload the page to listen." with title "Three-model listening review" sound name "Glass"'], check=False)
