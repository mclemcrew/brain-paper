"""Read-only source audit; writes review artifacts, never imports or trains."""
from pathlib import Path
import csv, hashlib, html, json, re, sys
from collections import Counter, defaultdict
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ravi.local.store import family_name
source=Path('/Users/mclemens/Downloads/ravi_dataset')
demo=ROOT/'.local-studio/demo-100-20261103'
out=ROOT/'.local-studio/corpus-account-20261103';out.mkdir(exist_ok=True)
manifest=json.loads((demo/'source-manifest.json').read_text())
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
rows=[]
for item in manifest['sources']:
 name=item['name']; path=demo/'corpus'/name; original=source/name
 clean=re.sub(r'^\d+_copilot(?:\.mp3)?\s*','',name,flags=re.I)
 clean=re.sub(r'\s+NS(?=\.mp3$)','',clean,flags=re.I)
 row={'filename':name,'title':Path(clean).stem,'proposed_family':family_name(clean),
      'family_review': 'unresolved generic filename; grouped conservatively' if Path(clean).stem.lower() in {'ns', 'copilot', ''} else 'filename-based suggestion; unverified',
      'caption':item.get('existing_machine_caption') or '', 'caption_model':item.get('caption_model') or '',
      'review_status':'not reviewed','composer_feedback':'Electric guitar, not acoustic (first listening review).' if name.startswith('0003_') else '',
      'source_exists':original.exists(),'copy_sha256':sha(path),'manifest_match':False,'source_match':False,
      'seconds':0,'sample_rate':0,'channels':0,'decode_ok':False,'silent':False,'pcm_sha256':'','error':''}
 row['manifest_match']=row['copy_sha256']==item['sha256']
 row['source_match']=original.exists() and sha(original)==row['copy_sha256']
 try:
  digest=hashlib.sha256(); peak=0.;frames=0
  with sf.SoundFile(path) as f:
   row.update(seconds=f.frames/f.samplerate,sample_rate=f.samplerate,channels=f.channels)
   digest.update(f'{f.samplerate}:{f.channels}'.encode())
   while True:
    block=f.read(65536,dtype='float32',always_2d=True)
    if not len(block):break
    if not np.isfinite(block).all():raise ValueError('Nonfinite samples')
    digest.update(block.tobytes());peak=max(peak,float(np.max(np.abs(block))));frames+=len(block)
   row['header_seconds']=row['seconds'];row['seconds']=frames/f.samplerate
  row.update(decode_ok=True,silent=peak==0,pcm_sha256=digest.hexdigest())
 except Exception as exc:row['error']=str(exc)
 rows.append(row)
# Group exact decoded duplicates as well as filename-suggested families.
parent=list(range(len(rows)))
def find(i):
 while parent[i]!=i:i=parent[i]
 return i
for i,a in enumerate(rows):
 for j,b in enumerate(rows[:i]):
  if a['proposed_family']==b['proposed_family'] or (a['pcm_sha256'] and a['pcm_sha256']==b['pcm_sha256']):parent[find(i)]=find(j)
groups=defaultdict(list)
for i in range(len(rows)):groups[find(i)].append(i)
group_order=sorted(groups.values(),key=lambda ids:hashlib.sha256('|'.join(sorted(rows[i]['filename'] for i in ids)).encode()).hexdigest())
held=set();target=round(len(rows)*.2)
for ids in group_order:
 if len(held)<target:held.update(ids)
for i,row in enumerate(rows):
 row['proposed_split']='comparison' if i in held else 'train'
 row['proposed_split_applied']=False
 row['training_eligible_now']=False
 row['max_15s_clips_if_whole_track_approved']=int(row['seconds']//15)+(1 if row['seconds']%15>=1 else 0)
original_mp3=sorted(p.name for p in source.glob('*.mp3'))
all_audio=[p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in {'.wav','.mp3','.flac','.aif','.aiff','.ogg','.m4a'}]
summary={'selected_files':len(rows),'source_audio_files_recursive':len(all_audio),'source_top_level_mp3':len(original_mp3),
 'selection_is_first_100_sorted_mp3':sorted(r['filename'] for r in rows)==original_mp3[:100],
 'total_seconds':sum(r['seconds'] for r in rows),'min_seconds':min(r['seconds'] for r in rows),'max_seconds':max(r['seconds'] for r in rows),
 'captioned':sum(bool(r['caption']) for r in rows),'missing_captions':sum(not r['caption'] for r in rows),
 'approved_for_this_run':0,'partial_composer_feedback':sum(bool(r['composer_feedback']) for r in rows),
 'decode_success':sum(r['decode_ok'] for r in rows),'exact_silence':sum(r['silent'] for r in rows),
 'all_manifest_and_source_hashes_match':all(r['manifest_match'] and r['source_match'] for r in rows),
 'sample_rates':dict(Counter(r['sample_rate'] for r in rows)),'channels':dict(Counter(r['channels'] for r in rows)),
 'unique_pcm':len(set(r['pcm_sha256'] for r in rows if r['pcm_sha256'])),
 'generic_filename_count':sum(r['family_review'].startswith('unresolved') for r in rows),
 'group_count':len(groups),'multi_file_groups':[[rows[i]['filename'] for i in ids] for ids in groups.values() if len(ids)>1],
 'proposed_split':dict(Counter(r['proposed_split'] for r in rows)),
 'split_seconds':{split:sum(r['seconds'] for r in rows if r['proposed_split']==split) for split in ['train','comparison']},
 'estimated_train_clips':sum(r['max_15s_clips_if_whole_track_approved'] for r in rows if r['proposed_split']=='train'),
 'status':'Inventory only. Proposed split not applied. No training authorized by this report.'}
(out/'inventory.json').write_text(json.dumps({'summary':summary,'recordings':rows},indent=2))
with (out/'inventory.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
esc=html.escape
body=''
for n,r in enumerate(rows,1):
 body+=f'<tr><td>{n}</td><td>{esc(r["filename"])}<br><audio controls preload="none" src="{(demo/"corpus"/r["filename"]).as_uri()}"></audio></td><td>{r["seconds"]:.1f}s</td><td>{esc(r["proposed_split"])}</td><td>{esc(r["caption"]) or "No caption"}<p>{esc(r["composer_feedback"])}</p></td><td>Not reviewed</td></tr>'
(out/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><title>100-recording corpus account</title><style>body{font:16px/1.5 system-ui;margin:2rem;color:#222}table{border-collapse:collapse;width:100%}td,th{text-align:left;vertical-align:top;padding:1rem;border-bottom:1px solid #ccc}audio{width:260px}th{position:sticky;top:0;background:white}td:nth-child(5){min-width:260px}</style><h1>100-recording corpus account</h1><p>Inventory and proposed split only. None of these recordings is approved for the proposed training run. Captions are inherited machine drafts; the guitar correction is partial composer feedback. Listen here; use Studio to save reviewed metadata.</p><p>'''+esc(json.dumps(summary['proposed_split']))+''' proposed. Family grouping is based on filenames and exact decoded duplicates; musical relationships still need review.</p><table><thead><tr><th>#</th><th>Recording</th><th>Duration</th><th>Proposed role</th><th>Draft caption and feedback</th><th>Review</th></tr></thead><tbody>'''+body+'</tbody></table></html>')
print(json.dumps(summary,indent=2))
