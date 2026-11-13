"""Build an offline listening sheet from a completed structured walkthrough."""
from pathlib import Path
import argparse
import html
import json
import random
import shutil
import numpy as np
import soundfile as sf
import pyloudnorm as pyln

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
root = args.root.resolve()
report = json.loads((root / 'walkthrough-report.json').read_text())
if not report['complete']: raise SystemExit('Complete the walkthrough first.')
project = json.loads((root / 'projects' / report['project_id'] / 'project.json').read_text())
out = root / 'listening'; out.mkdir(exist_ok=True)
esc = html.escape
cards = []
for i, item in enumerate(report['suggestions']):
    track = next(t for t in project['tracks'] if t['name'] == item['name'])
    target = out / f'source-{i+1}.wav'
    shutil.copyfile(root / 'projects' / project['id'] / track['path'], target)
    suggestion = item['suggestion']
    captions = [c['caption'] for t in report['preview']['tracks'] if t['name'] == item['name'] for c in t['clips']]
    cards.append(f'''<article><h2>{esc(item['name'])}</h2><audio controls src="{target.name}"></audio>
    <h3>Automatic draft, not verified</h3><p>{esc(suggestion['caption'])}</p>
    <h3>Existing reference description, not newly verified</h3><p>{esc(item['reference'])}</p>
    <details><summary>Text used in the engineering test</summary><pre>{esc(captions[0])}</pre></details>
    <label>What is incorrect or missing?<textarea data-key="caption-{i}"></textarea></label></article>''')
# Match loudness for audition copies; never alter exported renders.
exports = [Path(x['path']) for x in report['exports'] if x['path'].endswith('.wav')][:2]
audios = [sf.read(p, always_2d=True) for p in exports]
levels = [pyln.Meter(sr).integrated_loudness(y) for y,sr in audios]
if not all(np.isfinite(levels)): raise ValueError('Cannot loudness-match silent or invalid audio.')
# Common target lowered if necessary to avoid clipping either sample.
target_lufs = min([-18.] + [float(level + 20*np.log10(.95 / max(np.max(np.abs(y)), 1e-12))) for level,(y,sr) in zip(levels,audios)])
order = [0,1]; random.SystemRandom().shuffle(order)
key = {}
for label, index in zip(['A', 'B'], order):
    y,sr = audios[index]
    sf.write(out / f'{label}.wav', y * 10**((target_lufs-levels[index])/20), sr, subtype='FLOAT')
    key[label] = {'condition': 'Original model' if index == 0 else 'Structured-metadata adapter', 'source': str(exports[index])}
(out / 'answer-key.json').write_text(json.dumps(key, indent=2))
page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Ravi metadata listening test</title>
<style>body{max-width:850px;margin:3rem auto;padding:0 1rem;font:17px/1.6 system-ui;color:#202424;background:#fafaf8}article{padding:1.5rem 0;border-bottom:1px solid #ccc}audio,textarea{width:100%}textarea{min-height:90px;font:inherit}pre{white-space:pre-wrap}label{display:block}button{padding:.7rem;font:inherit}</style>
<h1>Listen and check the descriptions</h1><p>This is a three-recording engineering test. Automatic suggestions and inherited reference captions may both be wrong. Listen before judging. Nothing here approves metadata in Studio.</p>'''+''.join(cards)+'''
<h2>Original model or adapted model?</h2><p>These samples use the same prompt and seed. Labels are randomized and audition copies are loudness-matched. This comparison does not isolate structured formatting from fine-tuning.</p>
<p>Prompt: Soft acoustic guitar with a slow pulse and sparse sustained accompaniment.</p>
<label>Sample A<audio controls src="A.wav"></audio></label><label>Sample B<audio controls src="B.wav"></audio></label>
<label>Which follows the prompt? A, B, no difference, or unclear.<textarea data-key="alignment"></textarea></label>
<label>Which would you use in a composition, and why?<textarea data-key="usefulness"></textarea></label>
<label>Any audible defects?<textarea data-key="defects"></textarea></label>
<p>Your notes stay in this page until you download them. They are not sent anywhere.</p><button id="download">Download listening notes</button>
<p><a href="answer-key.json">Reveal sample identities after listening</a></p>
<script>document.getElementById('download').onclick=()=>{const answers={};document.querySelectorAll('[data-key]').forEach(e=>answers[e.dataset.key]=e.value);const blob=new Blob([JSON.stringify({date:new Date().toISOString(),answers},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='listening-notes.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};</script></html>'''
(out/'index.html').write_text(page)
print(out/'index.html')
