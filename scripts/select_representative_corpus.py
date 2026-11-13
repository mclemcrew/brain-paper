"""Local, reproducible exploratory corpus selection; never approves captions or trains."""
from pathlib import Path
import argparse, csv, hashlib, html, json, math, re, sys, time
from collections import Counter, defaultdict
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft
from scipy.fft import dct
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, default=Path('/Users/mclemens/Downloads/ravi_dataset'))
parser.add_argument('--output', type=Path, required=True, help='New directory; existing proposals are never replaced.')
args = parser.parse_args()
SOURCE=args.source.resolve()
OUT=args.output.resolve()
OUT.mkdir(parents=True, exist_ok=False)
SEED=20261103
PATTERNS={
 'guitar':r'guitar', 'piano_keys':r'piano|keyboard|organ', 'strings':r'string|violin|cello|orchestr',
 'winds_brass':r'flute|woodwind|wind instrument|sax|trumpet|trombone|brass|clarinet',
 'electronic':r'electronic|synth|techno|house|edm', 'percussion':r'drum|percussion|rhythm|beat',
 'bass':r'\bbass\b', 'bell_mallet':r'bell|chime|vibraphone|marimba|xylophone',
 'rock':r'\brock\b|metal|punk', 'jazz':r'jazz|swing', 'classical':r'classical|orchestr|chamber',
 'ambient':r'ambient|atmospheric|soundscape|meditat', 'folk_acoustic':r'folk|acoustic|country',
 'funk_groove':r'funk|groov', 'energetic':r'energetic|driving|upbeat|fast|lively',
 'gentle':r'gentle|calm|soft|slow|sooth|peaceful|relax', 'tense_dark':r'tense|dark|dramatic|ominous|urgency',
 'sparse':r'sparse|solo|minimal', 'dense':r'dense|layered|ensemble|complex',
}
captions={}
# Full corpus sources, then explicit pilot revision; pilot v1 is deliberately not preferred.
for name in ['midasheng.jsonl','midasheng_test.jsonl','pilot2_midasheng.jsonl']:
 f=ROOT/'captions'/name
 for line in f.read_text().splitlines():
  if not line.strip():continue
  item=json.loads(line);text=item.get('caption','').strip()
  bad=not text or 'no bpm numbers' in text.lower() or 'at most 15 words' in text.lower()
  if not bad:captions[item['track_id']]={**item,'caption_file':str(f.relative_to(ROOT))}

def title_and_family(name):
 title=re.sub(r'^\d+_copilot(?:\.mp3)?\s*','',Path(name).stem,flags=re.I)
 title=re.sub(r'\s*NS$','',title,flags=re.I).strip(' _-.')
 if not title: return name, 'unresolved:'+name, 'generic filename; relationship unresolved'
 # Conservative grouping of title series / numbered variants; not proof of common composition.
 family=re.sub(r'(?i)\b(?:alt|mix|version|ver|take)\b.*$','',title)
 family=re.sub(r'\d+','',family)
 family=re.sub(r'[^a-z]+',' ',family.lower()).strip()
 return title,family or 'unresolved:'+name,'title-derived family; needs composer check'

def acoustic(path,duration):
 vectors=[];bounds=[]
 with sf.SoundFile(path) as f:
  for start in sorted(set([0.,max(0.,duration/2-3),max(0.,duration-6)])):
   f.seek(round(start*f.samplerate));y=f.read(round(6*f.samplerate),dtype='float32',always_2d=True).mean(axis=1)
   g=math.gcd(f.samplerate,12000); y=resample_poly(y,12000//g,f.samplerate//g)
   if len(y)<1024:raise ValueError('Too short for descriptors')
   freq,_,z=stft(y,fs=12000,nperseg=512,noverlap=256,boundary=None)
   power=np.abs(z)**2
   edges=np.geomspace(40,5800,25)
   bands=np.array([power[(freq>=a)&(freq<b)].mean(axis=0) if np.any((freq>=a)&(freq<b)) else power[np.argmin(np.abs(freq-(a+b)/2))] for a,b in zip(edges,edges[1:])])
   cep=dct(np.log(bands+1e-10),axis=0,norm='ortho')[1:13]
   rms=np.sqrt(np.mean(y*y)); env=np.sqrt(np.mean(np.pad(y,(0,(-len(y))%256)).reshape(-1,256)**2,axis=1))
   ac=np.correlate(env-env.mean(),env-env.mean(),'full')[len(env)-1:]; ac/=max(ac[0],1e-12)
   rhythm=float(np.max(ac[12:70])) if len(ac)>70 else 0
   centroid=(freq[:,None]*power).sum(axis=0)/np.maximum(power.sum(axis=0),1e-12)
   vectors.append(np.r_[cep.mean(axis=1),cep.std(axis=1),np.log10(rms+1e-8),np.std(env)/(rms+1e-8),
                            centroid.mean()/6000,np.mean(np.abs(np.diff(np.signbit(y)))),rhythm])
   bounds.append([round(start,3),round(min(duration,start+6),3)])
 return np.mean(vectors,axis=0).tolist(),bounds

started=time.monotonic();rows=[];features=[]
cache=OUT/'analysis-cache.json'
old=json.loads(cache.read_text()) if cache.exists() else {}
paths=sorted(SOURCE.glob('*.mp3'))
for n,path in enumerate(paths):
 stat=path.stat(); cache_key=f'v3:{stat.st_size}:{stat.st_mtime_ns}'
 if path.name in old and old[path.name]['cache_key']==cache_key:
  r=old[path.name]['row'];v=old[path.name]['features']
 else:
  title,family,note=title_and_family(path.name)
  r={'filename':path.name,'title':title,'family':family,'family_status':note,'error':''}
  v=[]
  try:
   raw=hashlib.sha256(path.read_bytes()).hexdigest(); pcm=hashlib.sha256();peak=0;actual_frames=0
   with sf.SoundFile(path) as f:
    r.update(seconds=f.frames/f.samplerate,sample_rate=f.samplerate,channels=f.channels,sha256=raw)
    pcm.update(f'{f.samplerate}:{f.channels}'.encode())
    while True:
     b=f.read(65536,dtype='float32',always_2d=True)
     if not len(b):break
     actual_frames+=len(b)
     if not np.isfinite(b).all():raise ValueError('Nonfinite decoded samples')
     pcm.update(b.tobytes());peak=max(peak,float(np.max(np.abs(b))))
   r.update(header_seconds=r['seconds'],seconds=actual_frames/r['sample_rate'],pcm_sha256=pcm.hexdigest(),silent=peak==0)
   if peak==0:raise ValueError('Entirely silent')
   v,bounds=acoustic(path,r['seconds']);r['sampled_intervals']=bounds
  except Exception as exc:r['error']=str(exc)
  old[path.name]={'cache_key':cache_key,'row':r,'features':v}
 row=dict(r);cap=captions.get(path.stem,{})
 row.update(caption=cap.get('caption',''),caption_model=cap.get('model',''),caption_file=cap.get('caption_file',''),reviewed=False,
            composer_feedback='Electric guitar, not acoustic; other attributes not reviewed.' if path.name.startswith('0003_') else '')
 row['tags']=[k for k,pattern in PATTERNS.items() if re.search(pattern,row['caption'],re.I)]
 rows.append(row);features.append(v)
 if (n+1)%50==0:
  cache.write_text(json.dumps(old));print(f'Analyzed {n+1}/{len(paths)}',flush=True)
cache.write_text(json.dumps(old))
# Eligible: decoded, non-silent, >=15s; keep one representative of exact PCM duplicates.
seen=set();eligible=[]
for i,r in enumerate(rows):
 r['role']='reserve';r['selection_reason']='Not selected in this proposal'
 if r['error'] or r.get('seconds',0)<15:r['role']='excluded';r['selection_reason']=r['error'] or 'Under 15 seconds';continue
 if r['pcm_sha256'] in seen:r['role']='duplicate';r['selection_reason']='Exact decoded duplicate';continue
 seen.add(r['pcm_sha256']);eligible.append(i)
a=np.array([features[i] for i in eligible]);med=np.median(a,axis=0);scale=np.quantile(a,.75,axis=0)-np.quantile(a,.25,axis=0)
a=np.clip((a-med)/np.maximum(scale,.1),-4,4)/np.sqrt(a.shape[1])
t=np.array([[int(k in rows[i]['tags']) for k in PATTERNS] for i in eligible],float)
# Scale the normalized audio block by sqrt(2) and caption-tag block by 1; realized contributions depend on feature variance.
t=t/np.sqrt(max(1,t.shape[1]));x=np.c_[np.sqrt(2)*a,t]
centers,labels=kmeans2(x,100,iter=60,minit='++',seed=SEED)
# Choose central examples with distinct tentative families, including duplicates across title groups.
used_families=set();chosen=[]
for cluster in sorted(range(100),key=lambda c:int(np.sum(labels==c))):
 candidates=np.argsort(cdist(x,centers[cluster:cluster+1]).ravel())
 pool=[int(j) for j in candidates if labels[j]==cluster]+[int(j) for j in candidates if labels[j]!=cluster]
 j=next(j for j in pool if rows[eligible[j]]['family'] not in used_families and j not in chosen)
 chosen.append(j);used_families.add(rows[eligible[j]]['family'])
# Twenty independent-family comparison examples near representative centers, spread across the 100 centers.
held=[]
# Give the comparison set at least one available example of each priority caption category.
priority=['bell_mallet','strings','winds_brass','electronic','guitar','piano_keys','jazz','ambient','folk_acoustic','rock']
nearest_train=cdist(x,x[chosen]).min(axis=1)
for tag in priority:
 if any(tag in rows[eligible[h]]['tags'] for h in held):continue
 options=[k for k in np.argsort(nearest_train) if rows[eligible[k]]['family'] not in used_families and tag in rows[eligible[k]]['tags']]
 if options:
  h=int(options[0]);held.append(h);used_families.add(rows[eligible[h]]['family'])
for j in chosen:
 if len(held)>=20:break
 distances=np.linalg.norm(x-x[j],axis=1)
 h=next(int(k) for k in np.argsort(distances) if rows[eligible[k]]['family'] not in used_families and k not in chosen and k not in held)
 held.append(h);used_families.add(rows[eligible[h]]['family'])

for j in chosen+held:
 r=rows[eligible[j]];r['role']='train' if j in chosen else 'comparison';r['cluster']=int(labels[j]);r['selection_reason']='Central acoustic/caption-feature example with distinct tentative family' if j in chosen else 'Acoustically/tag-related comparison with distinct tentative family'
# Related title families are not eligible to migrate to the opposite split later without review.
selected_families={rows[eligible[j]]['family']:rows[eligible[j]]['role'] for j in chosen+held}
for r in rows:
 if r['role']=='reserve' and r['family'] in selected_families:r['selection_reason']='Related title family reserved alongside '+selected_families[r['family']]
coverage={role:{tag:sum(tag in r['tags'] for r in rows if (role=='corpus' or r['role']==role)) for tag in PATTERNS} for role in ['corpus','train','comparison']}
summary={'source':str(SOURCE),'mp3_recordings':len(rows),'eligible_distinct_audio':len(eligible),'roles':dict(Counter(r['role'] for r in rows)),
 'captioned':sum(bool(r['caption']) for r in rows),'unreviewed_captions':True,'seed':SEED,
 'training_seconds':sum(r['seconds'] for r in rows if r['role']=='train'),'comparison_seconds':sum(r['seconds'] for r in rows if r['role']=='comparison'),
 'selected_missing_captions':[r['filename'] for r in rows if r['role'] in ['train','comparison'] and not r['caption']],
 'coverage':coverage,'elapsed_seconds':round(time.monotonic()-started,2),
 'not_scanned_as_corpus':[p.name for p in SOURCE.iterdir() if p.is_file() and p.suffix.lower() not in ['.mp3']],
 'limitations':['Not a listening audit. Captions are machine drafts.', 'Audio descriptors sample beginning, middle, and end, six seconds each.',
 'Exact decoded duplicates and title families checked; musical near-duplicates and generic filenames remain unresolved.',
 'Clusters describe feature similarity, not verified genres. Selection is diversity-oriented, not statistically representative of listener judgments.',
 'No caption approvals, imports, training, or new model downloads.']}
(OUT/'selection.json').write_text(json.dumps({'summary':summary,'recordings':rows},indent=2))
for filename,subset in [('all-recordings.csv',rows),('train-100.csv',[r for r in rows if r['role']=='train']),('comparison-20.csv',[r for r in rows if r['role']=='comparison'])]:
 with (OUT/filename).open('w') as f:
  keys=['filename','title','role','seconds','family','family_status','caption','caption_file','caption_model','tags','reviewed','composer_feedback','selection_reason','sha256','error']
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(subset)
esc=html.escape
cards=[]
for role,label in [('train','100 proposed training recordings'),('comparison','20 separate comparison recordings')]:
 cards.append(f'<h2>{label}</h2>')
 for r in rows:
  if r['role']!=role:continue
  cards.append(f'<article data-role="{role}"><h3>{esc(r["filename"])}</h3><p>{r["seconds"]:.1f}s · {esc(", ".join(r["tags"]))}</p><audio controls preload="none" src="{(SOURCE/r["filename"]).as_uri()}"></audio><p>{esc(r["caption"]) or "No caption available"}</p><p>{esc(r["composer_feedback"])}</p><small>Machine caption, not approved. Family: {esc(r["family"])} ({esc(r["family_status"])}).</small></article>')
(OUT/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Proposed Ravi selection</title><style>body{max-width:900px;margin:3rem auto;padding:0 1rem;font:17px/1.5 system-ui;background:#fafaf8;color:#222}article{padding:1rem 0;border-bottom:1px solid #ccc}audio{width:100%}small{color:#555}</style><h1>Proposed Ravi selection</h1><p>100 training recordings plus 20 separate comparison recordings, selected from all 725 MP3s using local audio descriptors and existing machine-caption tags. These are proposals for listening review, not approved training data.</p><label>Find a recording, instrument, or mood <input id="find" type="search"></label><label> Show <select id="role"><option value="">All 120</option value="train">Training 100</option><option value="comparison">Comparison 20</option></select></label><p id="count" aria-live="polite"></p>'''+''.join(cards)+'''<script>function filter(){let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=!(a.textContent.toLowerCase().includes(document.getElementById('find').value.toLowerCase())&&(!document.getElementById('role').value||a.dataset.role===document.getElementById('role').value));if(!a.hidden)n++});document.getElementById('count').textContent=n+' recordings shown'}document.getElementById('find').oninput=filter;document.getElementById('role').onchange=filter;filter();</script></html>''')
assert sum(r['role']=='train' for r in rows)==100
assert sum(r['role']=='comparison' for r in rows)==20
assert not ({r['family'] for r in rows if r['role']=='train'} & {r['family'] for r in rows if r['role']=='comparison'})
print(json.dumps(summary,indent=2),flush=True)
