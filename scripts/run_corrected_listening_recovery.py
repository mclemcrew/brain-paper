"""After recorded listening feedback, finish the corrected development package."""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ravi.local.store import atomic_json,digest
from ravi.local.backends import recipe
from scripts.local_model_study import ensure_idle,verify_frozen,train,render,package

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=ROOT/'.local-studio/three-model-study-20261109-corrected')
parser.add_argument('--check-only',action='store_true')
args=parser.parse_args()
root=args.root.resolve()
if (root/'COMPUTE_PAUSED.json').exists():
    raise ValueError('Compute is paused by the user; no training or generation may start until they resume')
verify_frozen(root)
from ravi.eval.pilot_readiness import require_reviewed_pilot
require_reviewed_pilot(root, 'ace-step-xl', 10000)
gate=root/'listening-readiness.json'
if not gate.is_file():raise ValueError('Musical-quality listening feedback is pending; no long run started')
feedback=json.loads(gate.read_text())
if feedback.get('ace-step-xl')!='usable' or feedback.get('yue2')!='semantic-candidates':
    raise ValueError('Require ACE listening acceptance and the selected semantic YuE candidate route')
if not feedback.get('reviewer') or not feedback.get('feedback'):
    raise ValueError('Record the actual reviewer and feedback, not an inferred approval')
if len({item['path'] for item in feedback.get('reviewed_audio',[])})<4:
    raise ValueError('Record the ACE and YuE baseline/adapter audio actually reviewed')
for item in feedback['reviewed_audio']:
    if digest(Path(item['path']))!=item['sha256']:raise ValueError('Reviewed audio changed')
for model in ['ace-step-xl','yue2']:
    if feedback['recipes'][model]!=recipe(model):raise ValueError('Recipe changed since listening review')
feasibility=json.loads((root/'ace-step-xl-feasibility.json').read_text())
if feasibility['status']!='passed':raise ValueError('Corrected ACE feasibility did not pass')
reuse=json.loads((root/'yue-semantic-reuse.json').read_text())
if not reuse['all_audio_hashes_verified'] or digest(root/'yue2-development-renders.json')!=reuse['source_sha256']:
    raise ValueError('Retained semantic YuE development evidence changed')
if args.check_only:
    print('Ready for corrected ACE training and all-model development generation')
    raise SystemExit(0)
ensure_idle(root)
status_path=root/'recovery.json'
if status_path.exists():raise ValueError('Recovery report exists; inspect before restarting')
status={'status':'running','pid':os.getpid(),'started':time.time(),'steps':[],
        'listening_feedback_sha256':digest(gate),'ace_recipe':recipe('ace-step-xl'),'yue_recipe':recipe('yue2')}

def stage(name,action):
    status.update(stage=name,updated=time.time())
    atomic_json(status_path,status)
    (root/'STATUS.txt').write_text(f'CORRECTED RECOVERY RUNNING\nStage: {name}\nSee recovery.json and recovery.log. Final paper evaluation remains separate.\n')
    action()
    status['steps'].append({'stage':name,'finished':time.time()})
    atomic_json(status_path,status)

try:
    stage('fresh-ACE-10000-updates',lambda:train(root,'ace-step-xl'))
    stage('ACE-all-development-checkpoints',lambda:render(root,'ace-step-xl','development'))
    # Retain the original semantic-conditioned comparison selected after the
    # text-only diagnostic failed listening. package() rechecks every audio hash.
    models=['sa3-medium','ace-step-xl','yue2']
    stage('combined-blind-development-package',lambda:package(root,models,'development'))
    folder=root/'listening'/('-'.join(models)+'-development')
    share=root/'share';share.mkdir(exist_ok=True)
    name='Musical-Sketch-Listening-Corrected-20261109.zip'
    archive=share/name
    if archive.exists():raise ValueError('Refusing to replace an existing share archive')
    package_report=json.loads((folder/'package-report.json').read_text())
    pair_count=package_report['pairs']
    session_count=(pair_count+7)//8
    instructions=('Extract the complete ZIP, then open index.html in a browser. Keep the audio files alongside it.\n'
        'This is development listening for checkpoint selection, not the separate final evaluation.\n'
        f'There are {pair_count} pairs in {session_count} sessions. Take breaks. Rate usefulness and fit, record audible defects, and choose A/B/equal/neither.\n'
        'Export a response backup after each session. Browser autosave is local to that browser and folder.\n'
        'Keep response files; send them back separately when ready. No messages are sent automatically.\n')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as zipped:
        for path in sorted(folder.iterdir()):
            if path.is_file():zipped.write(path,path.name)
        zipped.writestr('START-HERE.txt',instructions)
    with zipfile.ZipFile(archive) as zipped:
        if zipped.testzip() is not None:raise ValueError('ZIP integrity check failed')
        if any('private' in n.lower() or 'key.json' in n.lower() for n in zipped.namelist()):
            raise ValueError('Private answer key found in participant archive')
    copied=Path.home()/'Downloads'/name
    if copied.exists():raise ValueError('Refusing to replace the Downloads archive')
    shutil.copy2(archive,copied)
    if digest(archive)!=digest(copied):raise ValueError('Downloads copy hash mismatch')
    atomic_json(share/'delivery-validation.json',{'status':'development_package_complete',
        'archive':str(archive),'downloads':str(copied),'sha256':digest(archive),
        'bytes':archive.stat().st_size,'zip_crc_passed':True,'sent_to_ravi':False,
        'final_evaluation_complete':False,'listening_feedback_sha256':digest(gate)})
    status.update(status='development_package_complete',archive=str(copied))
except BaseException as exc:
    status.update(status='needs_attention',error=str(exc))
    raise
finally:
    status.update(updated=time.time(),finished=time.time())
    atomic_json(status_path,status)
    (root/'STATUS.txt').write_text(f"{status['status']}\nStage: {status.get('stage')}\nArchive: {status.get('archive','not ready')}\nError: {status.get('error','none')}\nNo message sent to Ravi.\n")
