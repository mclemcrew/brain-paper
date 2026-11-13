"""Build a blind listening page: base vs machine-caption adapter vs human-caption adapter.

Twenty comparison captions (human-caption prompt, seed 42) from the local CLAP eval
renders. Each block shows the caption, a 15 s excerpt of the reference recording
(unblinded) and three loudness-matched clips lettered A/B/C in a per-block random
order. The answer key is written to a separate file the page never embeds.
"""
from pathlib import Path
import argparse
import html
import json
import random
import numpy as np
import soundfile as sf
import pyloudnorm as pyln

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / '.local-studio/eval-20261105/full'
CONDITIONS = {'base-medium': 'Medium base (no adapter)',
              'r2': 'R2 machine-caption adapter (6000 updates)',
              'r3': 'R3 human-caption adapter (6000 updates)'}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, default=ROOT / '.local-studio/listening-caption-source-20261106')
parser.add_argument('--prompt-source', default='human', choices=['human', 'machine'])
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--target-lufs', type=float, default=-18.0)
args = parser.parse_args()
out = args.out.resolve(); (out / 'clips').mkdir(parents=True, exist_ok=True)
captions = json.loads((EVAL / 'captions.json').read_text())
rng = random.SystemRandom()
esc = html.escape


def load(path):
    y, sr = sf.read(path, dtype='float32', always_2d=True)
    return y, sr


def excerpt(y, sr, seconds=15.0):
    n = round(seconds * sr)
    if len(y) <= n: return y
    start = max(0, min(len(y) // 3, len(y) - n))
    return y[start:start + n]


def match(y, sr, target):
    level = pyln.Meter(sr).integrated_loudness(y)
    if not np.isfinite(level): raise ValueError('silent or invalid audio')
    gain = 10 ** ((target - level) / 20)
    peak = float(np.max(np.abs(y)) * gain)
    if peak > 0.95: gain *= 0.95 / peak  # never clip an audition copy
    return (y * gain).astype(np.float32), level


key, blocks = {}, []
for item in captions:
    cid = item['caption_id']
    ref_y, ref_sr = load(item['original'])
    ref_y, _ = match(excerpt(ref_y, ref_sr), ref_sr, args.target_lufs)
    sf.write(out / 'clips' / f'{cid}_reference.wav', ref_y, ref_sr, subtype='PCM_16')
    order = list(CONDITIONS); rng.shuffle(order)
    players = []
    for letter, cond in zip('ABC', order):
        src = EVAL / 'renders' / cond / args.prompt_source / f'{cid}_s{args.seed}.wav'
        y, sr = load(src)
        y, level = match(y, sr, args.target_lufs)
        name = f'{cid}_{letter}.wav'
        sf.write(out / 'clips' / name, y, sr, subtype='PCM_16')
        key[f'{cid}_{letter}'] = {'condition': cond, 'label': CONDITIONS[cond], 'source': str(src), 'lufs_before': level}
        players.append(f'<div class="clip"><b>{letter}</b><audio controls preload="none" src="clips/{name}"></audio>'
                       f'<label class="chk"><input type="checkbox" data-key="{cid}.unusable.{letter}"> unusable</label></div>')
    radios = lambda q: ''.join(f'<label><input type="radio" name="{cid}.{q}" data-key="{cid}.{q}" value="{v}"> {v}</label>' for v in ['A', 'B', 'C', 'none'])
    blocks.append(f'''<article id="{cid}"><h2>{cid[1:].lstrip('0') or '0'} of 20</h2>
<p class="cap"><b>Caption:</b> {esc(item[args.prompt_source])}</p>
<div class="clip ref"><b>Reference recording (excerpt)</b><audio controls preload="none" src="clips/{cid}_reference.wav"></audio></div>
{''.join(players)}
<fieldset><legend>Closest to the reference recording / your catalog</legend>{radios('closest')}</fieldset>
<fieldset><legend>Best match to the caption</legend>{radios('caption')}</fieldset>
<label>Notes (optional)<textarea data-key="{cid}.notes" rows="2"></textarea></label></article>''')

(out / 'answer-key.json').write_text(json.dumps({'prompt_source': args.prompt_source, 'seed': args.seed, 'target_lufs': args.target_lufs, 'clips': key}, indent=2))
page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Blind listening: caption source</title>
<style>body{{max-width:820px;margin:2rem auto;padding:0 1rem;font:17px/1.55 system-ui;color:#202424;background:#fafaf8}}
article{{padding:1.2rem 0;border-bottom:1px solid #ccc}}h2{{font-size:1.1rem;margin:.2rem 0}}.cap{{background:#eef0ea;padding:.5rem .8rem;border-radius:6px}}
.clip{{display:grid;grid-template-columns:3.5rem 1fr auto;gap:.6rem;align-items:center;margin:.35rem 0}}.ref{{grid-template-columns:auto 1fr;color:#555}}
audio{{width:100%}}fieldset{{border:1px solid #ccc;border-radius:6px;margin:.5rem 0;padding:.3rem .8rem}}fieldset label{{margin-right:1.2rem}}
textarea{{width:100%;font:inherit}}label{{display:block}}.chk{{white-space:nowrap;font-size:.9rem}}button{{padding:.7rem 1rem;font:inherit}}#name{{font:inherit;padding:.3rem}}
.sticky{{position:sticky;top:0;background:#fafaf8;padding:.5rem 0;border-bottom:2px solid #202424;z-index:2}}</style>
<div class="sticky"><label>Your name <input id="name" data-key="listener" placeholder="first name"></label></div>
<h1>Which clip belongs to this catalog?</h1>
<p>Twenty blocks. Each block has one caption from the comparison set, a 15-second excerpt of the recording that caption describes (the reference), and three 15-second clips A, B and C generated from the same caption and seed. The three clips come from three different model configurations; the letters are shuffled in every block and the key is in a separate file. All audition copies are loudness-matched, so do not judge by level.</p>
<p><b>Questions per block.</b> <i>Closest</i>: which clip sounds most like it came from the reference recording's catalog (instrumentation, production, feel), not which is prettiest. <i>Caption</i>: which clip best matches the words of the caption. <i>Unusable</i>: tick a clip you would not keep in a session even as a sketch (broken audio, wrong genre entirely, unlistenable artifact). Choose <i>none</i> when you cannot tell. Notes are optional; a few words about why are the most useful thing you can leave.</p>
<p>Listen alone and do not compare notes with the other listener until both of you have downloaded your answers. Answers are saved in this browser as you go. When finished, press the button; nothing is sent anywhere.</p>
{''.join(blocks)}
<p><button id="download">Download my answers</button></p>
<p style="color:#777;font-size:.9rem">Reveal the key only after both listeners have downloaded: <code>answer-key.json</code> next to this page.</p>
<script>
const KEY='caption-source-20261106';
const all=()=>document.querySelectorAll('[data-key]');
function state(){{const s={{}};all().forEach(e=>{{if(e.type==='radio'){{if(e.checked)s[e.dataset.key]=e.value}}else if(e.type==='checkbox')s[e.dataset.key]=e.checked;else s[e.dataset.key]=e.value}});return s}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(state()))}}catch(e){{}}}}
function restore(){{try{{const s=JSON.parse(localStorage.getItem(KEY)||'{{}}');all().forEach(e=>{{if(!(e.dataset.key in s))return;if(e.type==='radio')e.checked=(e.value===s[e.dataset.key]);else if(e.type==='checkbox')e.checked=!!s[e.dataset.key];else e.value=s[e.dataset.key]}})}}catch(e){{}}}}
restore();all().forEach(e=>e.addEventListener('input',save));all().forEach(e=>e.addEventListener('change',save));
document.getElementById('download').onclick=()=>{{const s=state();const name=(s.listener||'listener').trim().toLowerCase().replace(/[^a-z0-9]+/g,'-');
const blob=new Blob([JSON.stringify({{page:KEY,date:new Date().toISOString(),answers:s}},null,2)],{{type:'application/json'}});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`listening-notes-${{name}}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}};
</script></html>'''
(out / 'index.html').write_text(page)
print(out / 'index.html')
