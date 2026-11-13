"""Finish only missing YuE 10k comparisons, then publish the 8/8/8 review."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import atomic_json
from scripts.local_model_study import ensure_idle, render


def main():
    root = ROOT / '.local-studio/three-model-study-20261109-corrected'
    ensure_idle(root)
    status_path = root / 'balanced-10k-progress.json'
    if status_path.exists():
        raise ValueError('A balanced-review attempt already exists; inspect it first')
    status = {'status': 'rendering', 'pid': os.getpid(), 'started': time.time(),
              'model': 'yue2', 'checkpoint_steps': [10000], 'training': False}
    def save():
        atomic_json(status_path, status)
        (root / 'STATUS.txt').write_text(f"BALANCED 8/8/8 REVIEW: {status['status']}\nOnly missing YuE base/10k clips; no training or intermediate renders.\n")
    save()
    try:
        render(root, 'yue2', 'development', checkpoint_steps=[10000])
        status['status'] = 'packaging'
        save()
        subprocess.run([sys.executable, str(ROOT / 'scripts/build_quick_ravi_review.py'), '--balanced'], check=True)
        receipt = json.loads((root / 'share/balanced-10k-delivery.json').read_text())
        status.update(status='ready_for_ravi', archive=receipt['archive'], finished=time.time())
        # Preserve the earlier package, but make its replacement explicit.
        (Path.home() / 'Downloads/Ravi-Listening-10k-Quick-Review-SUPERSEDED.txt').write_text(
            'Use Ravi-Listening-10k-Balanced-24-Pairs.zip for Ravi.\n'
            'It contains 8/8/8 pairs and replaces the uneven 18-pair quick review.\n')
    except BaseException as exc:
        status.update(status='needs_attention', error=str(exc), finished=time.time())
        raise
    finally:
        save()
        message = ('Verified 8/8/8 listening ZIP is ready in Downloads: Ravi-Listening-10k-Balanced-24-Pairs.zip.'
                   if status['status'] == 'ready_for_ravi' else 'The balanced listening review needs attention; check balanced-10k-progress.json.')
        subprocess.run(['/usr/bin/osascript', '-e',
            'on run argv\n display notification (item 1 of argv) with title "Ravi listening review" sound name "Glass"\nend run', message], check=False)


if __name__ == '__main__':
    main()
