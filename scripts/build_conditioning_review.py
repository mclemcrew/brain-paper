"""Build a loudness-matched, explicitly nonblind diagnostic review in Downloads."""
from pathlib import Path
import html
import json
import sys

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import atomic_json, digest

study = ROOT / '.local-studio/three-model-study-20261108'
out = Path.home() / 'Downloads/Three-Model-Conditioning-Review-20261109'
out.mkdir(exist_ok=False)
pilot = json.loads((study/'diagnostics/corrected-ace-pilot/report.json').read_text())
if pilot['status'] != 'mechanical_checks_passed_listening_pending':
    raise ValueError('Corrected ACE pilot is incomplete')
yue = json.loads((study/'diagnostics/yue-matched-conditioning/report.json').read_text())
if yue['status'] != 'completed_listening_pending':
    raise ValueError('YuE diagnostics are incomplete')

groups = [('ACE: previous inputs versus corrected inputs',[
    ('Previous base',study/'jobs/015fd760957441a3a1d97ee067b0ff48/render.wav'),
    ('Padding fix alone, base',study/'diagnostics/pair004-20261109/padding-only-base-v2/render.wav'),
    ('Corrected base',study/'jobs'/pilot['original_job_id']/'render.wav'),
    ('Fresh corrected 100-update pilot',study/'jobs'/pilot['adapted_job_id']/'render.wav')])]
for model,label in [('yue2','YuE: previous semantic-conditioned renders'),('sa3-medium','Stable Audio: unchanged controls')]:
    rows = json.loads((study/f'{model}-development-renders.json').read_text())
    cp = next(c for c in json.loads((study/f'{model}-training.json').read_text())['checkpoints'] if c['step']==10000)
    selected = [r for r in rows if r['prompt_id']=='dev4' and r['seed']==61109]
    base = next(r for r in selected if r['condition']=='original')
    adapted = next(r for r in selected if r['render_key'].endswith(':'+cp['id']))
    groups.append((label,[('Base',Path(base['path'])),('10,000 updates',Path(adapted['path']))]))
groups.insert(2,('YuE: text-only inputs matching training',[
    (r['label'],Path(r['path'])) for r in yue['renders']]))

sections,records = [],[]
for group_index,(title,rows) in enumerate(groups):
    clips=[]
    for label,source in rows:
        audio,sr=sf.read(source,dtype='float32',always_2d=True)
        if sr<=0 or audio.shape!=(round(30*sr),2) or not np.isfinite(audio).all():
            raise ValueError('Unexpected diagnostic audio shape or values')
        loudness=float(pyln.Meter(sr).integrated_loudness(audio));peak=float(np.abs(audio).max())
        if not np.isfinite(loudness) or peak<1e-5: raise ValueError('Invalid diagnostic audio')
        clips.append((label,source,audio,sr,loudness,peak))
    target=min([-18.]+[lu+20*np.log10(.95/peak) for _,_,_,_,lu,peak in clips])
    cards=[]
    for index,(label,source,audio,sr,lu,peak) in enumerate(clips):
        name=f'group-{group_index+1}-clip-{index+1}.wav'
        gain=10**((target-lu)/20);matched=audio*gain
        sf.write(out/name,matched,sr,subtype='FLOAT')
        records.append({'group':title,'label':label,'source':str(source),'source_sha256':digest(source),
                        'filename':name,'playback_sha256':digest(out/name),'gain_db':target-lu,'lufs':target})
        cards.append(f'<article><h3>{html.escape(label)}</h3><audio controls preload="none" src="{name}"></audio></article>')
    sections.append(f'<section><h2>{html.escape(title)}</h2>{"".join(cards)}</section>')
atomic_json(out/'provenance.json',records)
(out/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Three-model conditioning review</title><style>body{font:17px/1.55 system-ui,sans-serif;background:#f6f4ee;color:#242721;max-width:900px;margin:40px auto;padding:24px}section{background:white;padding:24px;margin:24px 0;border:1px solid #d7d9cf;border-radius:12px}article{padding:8px 0 18px}audio{width:100%}h3{font-size:1.05rem}</style><h1>Conditioning checks</h1><p><strong>Diagnostic review only. The previous ZIP is on hold.</strong> These labeled clips help diagnose implementation problems. They are not blind paper ratings.</p><p>All use development direction 4, seed 61109, 30 seconds. Audio is gain-only loudness matched within each section. No clip has been selected because it sounds better.</p><p><strong>Direction:</strong> A high-energy, upbeat audio that's fast-paced, featuring dynamic electronic sounds, Electronic.</p><p>Listen for a recognizable musical idea, a stable pulse, clear instruments and audible defects. ACE has a fresh 100-update pilot. YuE uses the existing adapters with matching text-only conditioning. Stable Audio controls are unchanged. These changes have not yet been approved through listening.</p>'''+''.join(sections)+'''<script>document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',()=>document.querySelectorAll('audio').forEach(b=>{if(a!==b)b.pause()})))</script></html>''')
print(out/'index.html')
