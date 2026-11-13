"""Train the explicitly authorized 100-recording proposal, locally, with a frozen manifest."""
from pathlib import Path
import argparse, hashlib, html, json, random, sys, time
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from ravi.local.store import Store,atomic_json,digest
from ravi.local.jobs import Jobs
from ravi.local.metadata import preview, edit_track
from ravi.local.catalog import hardware
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--previous-report',type=Path)
parser.add_argument('--model',choices=['sa3-small','sa3-medium'],default='sa3-small')
parser.add_argument('--profile',choices=['8gb','16gb','32gb'],default=None,help='default: 8gb for Small, 16gb for Medium')
parser.add_argument('--steps',type=int,default=1000)
parser.add_argument('--render-steps',default='250,1000',help='checkpoint steps to render next to the original model')
parser.add_argument('--render-seconds',type=int,default=15)
parser.add_argument('--stage-hours',type=float,default=1.0,help='per-job wall-clock budget')
parser.add_argument('--source-worker',action='store_true',help='run ravi.local.worker from source with the patched .local-runtime trainer instead of the packaged binary')
parser.add_argument('--captions',choices=['machine','human-genre'],default='machine',help="machine: MiDashengLM drafts (cloud arm D source); human-genre: manifest human caption + genre tag, built by the cloud's arm-B builder")
parser.add_argument('--medium-models',type=Path,default=Path('.local-studio/medium-test-store/models'))
args=parser.parse_args()
PROFILE=args.profile or ('16gb' if args.model=='sa3-medium' else '8gb')
RENDER_STEPS=[int(x) for x in args.render_steps.split(',')]
assert args.steps in RENDER_STEPS and all(0<x<=args.steps for x in RENDER_STEPS)
DATA=args.output.resolve()
previous=json.loads(args.previous_report.read_text()) if args.previous_report else None
INTRO=('Training captions: '+('human descriptions with a genre tag, not listener-verified.' if args.captions=='human-genre' else 'machine drafts, not listener-verified.')+' Each group compares the original model with this run\'s adapters'+(', and with the final adapter from an earlier run' if previous else '')+', using the same seed and prompt.')
if previous and (previous['model']!=args.model or previous['seed']!=42 or previous['target_updates']!=args.steps):
 raise ValueError('Previous comparison must match model, seed, and training budget.')
SELECTION=ROOT/'.local-studio/representative-corpus-20261103/selection.json'
SOURCE=Path('/Users/mclemens/Downloads/ravi_dataset')
if DATA.exists():raise SystemExit('Refusing to replace an existing run store.')
if not args.source_worker:
 bundled=ROOT/'.build/dist/ravi-local/_internal/sa3-mlx/scripts/lora_train_mlx.py'
 if not bundled.is_file() or '--gen-mask' not in bundled.read_text():
  raise SystemExit('The packaged worker is missing or predates recipe v5; rebuild with scripts/build_studio.py or pass --source-worker.')
DATA.mkdir()
if args.model=='sa3-small':(DATA/'models').symlink_to((ROOT/'.local-studio/models').resolve(),target_is_directory=True)
else:
 from ravi.local.catalog import weight_files
 (DATA/'models').mkdir()
 for name in weight_files(args.model):
  src=next((d/name for d in (ROOT/'.local-studio/models',(ROOT/args.medium_models)) if (d/name).is_file()),None)
  if src is None:raise SystemExit(f'Missing {name}; install the Medium model pack first.')
  (DATA/'models'/name).symlink_to(src.resolve())
selection=json.loads(SELECTION.read_text())
if previous and previous['selection_sha256'] != digest(SELECTION):raise ValueError('Previous corpus differs.')
rows=[r for r in selection['recordings'] if r['role'] in ('train','comparison')]
def arm_b_caption(filename):
 """Cloud arm B text without the trigger (the trainer prepends 'rvkr, ')."""
 from ravi.captions.make_arms import build_caption
 row=MANIFEST.loc[filename].to_dict();cap=build_caption('B',row,None)
 assert cap.fields[0]=='rvkr' and len(cap.fields)>1,(filename,cap.fallbacks)
 return ', '.join(cap.fields[1:]),cap.fallbacks
if args.captions=='human-genre':
 import pandas as pd
 MANIFEST=pd.read_parquet(ROOT/'manifests/tracks.parquet').set_index('audio_filename')
assert sum(r['role']=='train' for r in rows)==100 and sum(r['role']=='comparison' for r in rows)==20
assert len({r['pcm_sha256'] for r in rows})==120
assert not {r['family'] for r in rows if r['role']=='train'} & {r['family'] for r in rows if r['role']=='comparison'}
atomic_json(DATA/'selection-frozen.json',selection)
report={'status':'importing','purpose':'User-authorized real 100-recording training run; machine captions not fully listener-verified',
 'captions':args.captions,'hardware':hardware(),'model':args.model,'profile':PROFILE,'target_updates':args.steps,'seed':42,
 'training_recordings':100,'comparison_recordings':20,'listener_verified_recordings':0,
 'selection_sha256':digest(SELECTION),'jobs':[],'renders':[],
 'prompts':['Soft acoustic guitar with a slow pulse and sparse sustained accompaniment.',
            'Gentle piano and bowed strings, slow and reflective, without percussion.',
            'Energetic electronic music with synthesizers, bass, and a driving drum rhythm.'],
 'render_seeds':[42,173],'render_seconds':args.render_seconds,'render_steps':RENDER_STEPS,'sampler_steps':8,'adapter_strength':1,
 'worker':'source' if args.source_worker else 'packaged',
 'approval_semantics':'User explicitly authorized training on these machine drafts. Permission is bound to this metadata; reviewed remains false until composer review.',
 'provenance_note':'Title-derived families and generic filename relationships are provisional. No guaranteed musical near-duplicate exclusion.'}
started=time.monotonic()
def persist():atomic_json(DATA/'report.json',report)
store=Store(DATA);p=store.create('Ravi · 100 training + 20 comparison · machine captions')
p['profile'],p['model_id']=PROFILE,args.model
p['description']=report['purpose'];store.save(p);report['project_id']=p['id'];persist()
for n,r in enumerate(rows):
 path=SOURCE/r['filename']
 if digest(path)!=r['sha256']:raise RuntimeError('Source changed: '+r['filename'])
 p=store.import_file(p['id'],path,r['filename'])['project']
 track=next(t for t in p['tracks'] if t['sha256']==r['sha256'])
 if args.captions=='human-genre':
  text,fallbacks=arm_b_caption(r['filename'])
  source='User-authorized manifest human caption + genre tag (cloud arm B); not listener-verified'
  provenance={'file':'manifests/tracks.parquet','builder':'ravi.captions.make_arms.build_caption(B)','fallbacks':fallbacks}
 else:
  text,source=r['caption'],'User-authorized machine draft; not listener-verified'
  provenance={'file':r['caption_file'],'model':r['caption_model']}
 track.update(caption=text,split='train' if r['role']=='train' else 'validation',family=r['family'],
              reviewed=False,metadata_source=source,metadata_revision=1,
              listener_verified=False,caption_provenance=provenance,
              sections=[],musical_details={})
 edit_track(track, {'training_authorized': True})
 store.save(p)
 if (n+1)%20==0:print('Imported',n+1,'/120',flush=True)
# Freeze actual imported assignments and conditioning, not merely the intended selection.
p=store.get(p['id']);assert sum(t['split']=='train' for t in p['tracks'])==100
assert sum(t['split']=='validation' for t in p['tracks'])==20
atomic_json(DATA/'project-frozen.json',p)
report['preview']=preview(p);report['source_training_seconds']=sum(t['duration'] for t in p['tracks'] if t['split']=='train')
report['planned_training_clips']=report['preview']['training_clips'];report['status']='training';persist()
print('FROZEN',json.dumps({k:report[k] for k in ['training_recordings','comparison_recordings','source_training_seconds','planned_training_clips','target_updates']}),flush=True)
if args.source_worker:jobs=Jobs(store,ROOT/'.local-runtime/stable-audio-3/optimized/mlx')
else:
 binary=ROOT/'.build/dist/ravi-local/ravi-local'
 jobs=Jobs(store,binary.parent/'_internal/sa3-mlx',worker_binary=binary)
report['recipe']=__import__('ravi.local.recipe',fromlist=['training_recipe']).training_recipe(PROFILE);persist()
def run(kind,**extra):
 job=jobs.submit({'project_id':p['id'],'kind':kind,'seed':42,'seconds':args.render_seconds,'model_id':args.model,**extra})
 last='';deadline=time.monotonic()+args.stage_hours*3600
 while jobs.active:
  current=next(j for j in jobs.list() if j['id']==job['id'])
  message=f"{kind}: {current['message']} step={current.get('step','-')} elapsed={current.get('elapsed_seconds',0)}s"
  if current['message']!=last:
   print(message,flush=True);last=current['message']
  if time.monotonic()>deadline:jobs.cancel(job['id']);raise TimeoutError('Stage budget reached; checkpoints retained')
  time.sleep(1)
 result=next(j for j in jobs.list() if j['id']==job['id']);report['jobs'].append(result);persist()
 print(kind,result['status'],result['elapsed_seconds'],'seconds',flush=True)
 if result['status']!='completed':raise RuntimeError(result['message'])
 return result
try:
 trained=run('train',steps=args.steps)
 cps={c['step']:c for c in jobs.checkpoints(p['id']) if c['job_id']==trained['id']}
 assert set(RENDER_STEPS).issubset(cps),sorted(cps)
 report['checkpoints']=cps
 spec=json.loads((DATA/'jobs'/trained['id']/'request.json').read_text())
 sidecars=[json.loads(f.read_text()) for f in Path(spec['prepared_dir']).glob('*.json') if f.name!='preparation.json']
 train_ids={t['id'] for t in p['tracks'] if t['split']=='train'};held_ids={t['id'] for t in p['tracks'] if t['split']=='validation'}
 assert {s['source_track'] for s in sidecars}==train_ids
 assert not {s['source_track'] for s in sidecars}&held_ids
 expected={(t['id'],c['start'],c['end']):c['caption'] for t in report['preview']['tracks'] if t['split']=='train' for c in t['clips']}
 assert all(s['text']==expected[(s['source_track'],s['source_start'],s['source_end'])] for s in sidecars)
 report.update(actual_training_clips=len(sidecars),actual_training_sources=len({s['source_track'] for s in sidecars}),comparison_leakage=False,
               status='rendering',nominal_passes=args.steps/len(sidecars));persist()
 out=DATA/'listening';out.mkdir();answer={};cards=[]
 for pi,prompt in enumerate(report['prompts']):
  for seed in report['render_seeds']:
   renders=[]
   for condition,adapter in [('original','')]+[(f'step{k}',cps[k]['id']) for k in RENDER_STEPS]:
    result=run('generate',prompt=prompt,seed=seed,adapter_id=adapter)
    asset=next(a for a in store.get(p['id'])['assets'] if a['id']==result['id'])
    path=store.asset_path(p['id'],asset['path']);y,sr=sf.read(path,always_2d=True)
    assert sr==44100 and y.shape==(args.render_seconds*sr,2) and np.isfinite(y).all() and np.max(np.abs(y))>1e-6
    level=float(pyln.Meter(sr).integrated_loudness(y));assert np.isfinite(level)
    row={'prompt_index':pi,'seed':seed,'condition':condition,'path':str(path),'lufs':level,'peak':float(np.max(np.abs(y)))}
    report['renders'].append(row);renders.append((row,y,sr));persist()
   if previous:
    prior=next(r for r in previous['renders'] if r['prompt_index']==pi and r['seed']==seed and r['condition']==f'step{args.steps}')
    if previous['prompts'][pi]!=prompt or previous['render_seconds']!=args.render_seconds or previous['sampler_steps']!=8:raise ValueError('Previous generation settings differ.')
    y,sr=sf.read(prior['path'],always_2d=True)
    assert sr==44100 and y.shape==(args.render_seconds*sr,2) and np.isfinite(y).all()
    row={**prior,'condition':f'previous_step{args.steps}','reused_from':str(args.previous_report.resolve())}
    report['renders'].append(row);renders.append((row,y,sr));persist()
   target=min([-18.]+[r['lufs']+20*np.log10(.95/r['peak']) for r,_,_ in renders]);random.SystemRandom().shuffle(renders)
   group=f'prompt{pi+1}-seed{seed}';players=''
   assert len(renders)<=6
   for label,(r,y,sr) in zip('ABCDEF',renders):
    name=f'{group}-{label}.wav';sf.write(out/name,y*10**((target-r['lufs'])/20),sr,subtype='FLOAT')
    answer[name]=r;players+=f'<label>Sample {label}<audio controls preload="none" src="{name}"></audio></label>'
   cards.append(f'<article><h2>Prompt {pi+1}, seed {seed}</h2><p>{html.escape(prompt)}</p>{players}<label>Which follows the prompt? Which would you use? Any defects?<textarea data-key="{group}"></textarea></label></article>')
 atomic_json(out/'answer-key.json',answer)
 (out/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Ravi '''+html.escape(args.output.name)+''' comparison</title><style>body{max-width:850px;margin:3rem auto;padding:0 1rem;font:17px/1.5 system-ui;background:#fafaf8;color:#222}article{padding:1rem 0;border-bottom:1px solid #ccc}label{display:block;margin:1rem 0}audio,textarea{width:100%}textarea{min-height:90px;font:inherit}button{font:inherit;padding:.7rem}</style><h1>100-recording training comparison</h1><p>100 recordings used for training; 20 excluded for comparison. '''+INTRO+''' Labels are independently shuffled per group; audition copies are loudness-matched.</p>'''+''.join(cards)+'''<p>Save your notes before closing. They stay local.</p><button id="download">Download listening notes</button><p><a href="answer-key.json">Reveal identities after listening</a></p><script>document.getElementById('download').onclick=()=>{const answers={};document.querySelectorAll('[data-key]').forEach(e=>answers[e.dataset.key]=e.value);const url=URL.createObjectURL(new Blob([JSON.stringify({date:new Date().toISOString(),answers},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='ravi-'+document.title.replace(/[^a-z0-9]+/gi,'-').toLowerCase()+'-notes.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};</script></html>''')
 assert all(digest(SOURCE/r['filename'])==r['sha256'] for r in rows)
 report.update(status='completed_listening_pending',source_files_unchanged=True,total_seconds=round(time.monotonic()-started,2));persist()
 print('COMPLETE',DATA/'report.json',flush=True)
except BaseException as exc:
 report.update(status='failed',error=str(exc),total_seconds=round(time.monotonic()-started,2));persist();raise
finally:jobs.close()
