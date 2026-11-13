"""Regenerate a passage of three held-out recordings through the studio job queue
(base vs the R3 human-caption adapter) and build a blind A/B listening page.

Jobs go through ravi.local.jobs.Jobs.submit(kind="edit"), so the sandboxed worker
path is the one the app uses. The answer key is a separate file.
"""
from pathlib import Path
import glob, html, json, random, shutil, sys, time
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.jobs import Jobs
from ravi.local.store import Store, atomic_json

STORE = ROOT / '.local-studio/v5-medium-human-20261105'
RUNTIME = ROOT / '.local-runtime/stable-audio-3/optimized/mlx'
OUT = ROOT / '.local-studio/listening-regen-20261106'
PICK = ['c06', 'c12', 'c15']          # no training-family overlap, 31-40 s
ADAPTER_STEP = 6000
PASSAGE_S, SEED = 8.0, 42
esc = html.escape

captions = {c['caption_id']: c for c in json.loads((ROOT / '.local-studio/eval-20261105/full/captions.json').read_text())}
store = Store(STORE)
project = json.loads(Path(glob.glob(str(STORE / 'projects/*/project.json'))[0]).read_text())
pid = project['id']
jobs = Jobs(store, RUNTIME)
adapter = next(c for c in jobs.checkpoints(pid) if c['step'] == ADAPTER_STEP)
OUT.mkdir(parents=True, exist_ok=True); (OUT / 'clips').mkdir(exist_ok=True)
rng = random.SystemRandom()
report = {'store': str(STORE), 'project_id': pid, 'adapter': adapter, 'seed': SEED, 'passage_s': PASSAGE_S, 'items': []}
key, blocks = {}, []
try:
    for cid in PICK:
        cap = captions[cid]
        track = next(t for t in project['tracks'] if t['sha256'] == cap['sha256'])
        dur = track['duration']
        start = round(dur / 2 - PASSAGE_S / 2, 2); end = round(start + PASSAGE_S, 2)
        prompt = cap['human']
        item = {'caption_id': cid, 'track_id': track['id'], 'name': track['name'], 'duration': dur, 'start': start, 'end': end, 'prompt': prompt, 'renders': {}}
        orig = store.asset_path(pid, track['path'])
        shutil.copyfile(orig, OUT / 'clips' / f'{cid}_original.wav')
        conds = ['base', 'r3']; rng.shuffle(conds)
        for letter, cond in zip('AB', conds):
            req = {'kind': 'edit', 'project_id': pid, 'source_id': track['id'], 'start': start, 'end': end, 'prompt': prompt, 'seed': SEED}
            if cond == 'r3': req['adapter_id'] = adapter['id']
            t0 = time.monotonic(); job = jobs.submit(req)
            while jobs.active:
                if time.monotonic() - t0 > 900: jobs.cancel(job['id']); raise TimeoutError(cid)
                time.sleep(.5)
            job = next(j for j in jobs.list() if j['id'] == job['id'])
            if job['status'] != 'completed': raise RuntimeError(f"{cid} {cond}: {job['message']}")
            asset = next((a for a in store.get(pid)['assets'] if a['id'] == job['id']), None)
            src = store.asset_path(pid, asset['path']) if asset else Path(jobs.root) / job['id'] / 'edited.wav'
            y, sr = sf.read(src, dtype='float32', always_2d=True)
            assert np.isfinite(y).all() and abs(len(y) / sr - dur) < 0.05, (len(y) / sr, dur)
            name = f'{cid}_{letter}.wav'
            sf.write(OUT / 'clips' / name, y, sr, subtype='PCM_16')
            key[f'{cid}_{letter}'] = {'condition': cond, 'job_id': job['id'], 'elapsed_s': job['elapsed_seconds'], 'source': str(src)}
            item['renders'][letter] = {'file': name, 'job_id': job['id'], 'elapsed_s': job['elapsed_seconds']}
            print(f'{cid} {letter} done in {job["elapsed_seconds"]} s', flush=True)
        report['items'].append(item)
        atomic_json(OUT / 'provenance.json', report)
        players = ''.join(f'<div class="clip"><b>{L}</b><audio controls preload="none" src="clips/{cid}_{L}.wav"></audio>'
                          f'<label class="chk"><input type="checkbox" data-key="{cid}.usable.{L}"> usable as a draft</label></div>' for L in 'AB')
        radios = lambda q, vals: ''.join(f'<label><input type="radio" name="{cid}.{q}" data-key="{cid}.{q}" value="{v}"> {v}</label>' for v in vals)
        blocks.append(f'''<article id="{cid}"><h2>{esc(track['name'])}</h2>
<p class="cap"><b>Passage replaced:</b> {start:.1f} to {end:.1f} s of {dur:.1f} s. <b>Direction given:</b> {esc(prompt)}</p>
<div class="clip ref"><b>Original</b><audio controls preload="none" src="clips/{cid}_original.wav"></audio></div>
{players}
<fieldset><legend>Which regenerated passage fits the piece better</legend>{radios('fits', ['A', 'B', 'none'])}</fieldset>
<fieldset><legend>Can you hear the splice points</legend>{radios('splice', ['A', 'B', 'both', 'neither'])}</fieldset>
<label>Notes (optional)<textarea data-key="{cid}.notes" rows="2"></textarea></label></article>''')
finally:
    jobs.close()
(OUT / 'answer-key.json').write_text(json.dumps(key, indent=2))
page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Blind listening: passage regeneration</title>
<style>body{{max-width:820px;margin:2rem auto;padding:0 1rem;font:17px/1.55 system-ui;color:#202424;background:#fafaf8}}
article{{padding:1.2rem 0;border-bottom:1px solid #ccc}}h2{{font-size:1.1rem;margin:.2rem 0}}.cap{{background:#eef0ea;padding:.5rem .8rem;border-radius:6px}}
.clip{{display:grid;grid-template-columns:3.5rem 1fr auto;gap:.6rem;align-items:center;margin:.35rem 0}}.ref{{grid-template-columns:auto 1fr;color:#555}}
audio{{width:100%}}fieldset{{border:1px solid #ccc;border-radius:6px;margin:.5rem 0;padding:.3rem .8rem}}fieldset label{{margin-right:1.2rem}}
textarea{{width:100%;font:inherit}}label{{display:block}}.chk{{white-space:nowrap;font-size:.9rem}}button{{padding:.7rem 1rem;font:inherit}}#name{{font:inherit;padding:.3rem}}
.sticky{{position:sticky;top:0;background:#fafaf8;padding:.5rem 0;border-bottom:2px solid #202424;z-index:2}}</style>
<div class="sticky"><label>Your name <input id="name" data-key="listener" placeholder="first name"></label></div>
<h1>Which regenerated passage would you keep?</h1>
<p>Three recordings from the comparison set. In each, the studio replaced an eight-second passage in the middle of the piece, using the recording's own caption as the direction and the same seed, once with the original model and once with a personal adapter trained in the studio. Everything outside the passage is the original audio, so listen for the passage itself and for the two join points. Letters are shuffled per recording; the key is in a separate file. Levels are untouched, so the clips may differ in loudness inside the passage.</p>
<p><b>Questions.</b> <i>Fits</i>: which regenerated passage sounds like it belongs in this piece. <i>Splice</i>: whether you can hear where the new audio starts or ends. <i>Usable as a draft</i>: you would keep the edited recording in a session as a starting point. Notes about why are the most useful thing you can leave. Listen alone; compare notes only after both of you have downloaded.</p>
{''.join(blocks)}
<p><button id="download">Download my answers</button></p>
<p style="color:#777;font-size:.9rem">Reveal the key only after both listeners have downloaded: <code>answer-key.json</code> next to this page.</p>
<script>
const KEY='regen-20261106';
const all=()=>document.querySelectorAll('[data-key]');
function state(){{const s={{}};all().forEach(e=>{{if(e.type==='radio'){{if(e.checked)s[e.dataset.key]=e.value}}else if(e.type==='checkbox')s[e.dataset.key]=e.checked;else s[e.dataset.key]=e.value}});return s}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(state()))}}catch(e){{}}}}
function restore(){{try{{const s=JSON.parse(localStorage.getItem(KEY)||'{{}}');all().forEach(e=>{{if(!(e.dataset.key in s))return;if(e.type==='radio')e.checked=(e.value===s[e.dataset.key]);else if(e.type==='checkbox')e.checked=!!s[e.dataset.key];else e.value=s[e.dataset.key]}})}}catch(e){{}}}}
restore();all().forEach(e=>e.addEventListener('input',save));all().forEach(e=>e.addEventListener('change',save));
document.getElementById('download').onclick=()=>{{const s=state();const name=(s.listener||'listener').trim().toLowerCase().replace(/[^a-z0-9]+/g,'-');
const blob=new Blob([JSON.stringify({{page:KEY,date:new Date().toISOString(),answers:s}},null,2)],{{type:'application/json'}});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`listening-notes-${{name}}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}};
</script></html>'''
(OUT / 'index.html').write_text(page)
print('LISTEN', OUT / 'index.html')
