"""Publish verified pilot audio together in a local, labeled listening review."""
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
from ravi.eval.render_provenance import validate_render_evidence, historical_reuse_allowed, INFERENCE_FIELDS
from scripts.local_model_study import effective_protocol, verify_frozen


def build():
    root = ROOT / '.local-studio/three-model-study-20261109-corrected'
    verify_frozen(root)
    config = effective_protocol(root)
    prompts = {p['id']: p for p in json.loads((root / 'prompts.json').read_text())}
    out = Path.home() / 'Downloads/Three-Model-1000-Update-Review'
    out.mkdir(exist_ok=True)
    groups = []
    reports = [('ACE-Step XL · fresh 1,000 updates', 'ace', 'ace-1000-pilot-20261110-restart1')]
    fresh_yue = root / 'diagnostics/yue-1000-pilot-20261110/report.json'
    fresh_ready = fresh_yue.exists() and json.loads(fresh_yue.read_text())['status'] == 'listening_pending'
    if fresh_ready:
        reports.append(('YuE · fresh 1,000 updates · semantic-conditioned playback', 'yue-fresh', 'yue-1000-pilot-20261110'))
    for title, slug, run in reports:
        report = json.loads((root / 'diagnostics' / run / 'report.json').read_text())
        if report['status'] != 'listening_pending':
            raise ValueError('Pilot is not ready for listening')
        checkpoint = next(c for c in report['checkpoints'] if c['step'] == 1000)
        rows = []
        for saved in report['renders']:
            row = dict(saved)
            directory = Path(row['path']).parent
            if digest(directory / 'request.json') != row['generation_spec_sha256']:
                raise ValueError('Original generation request changed')
            effective = directory / 'effective-inference.json'
            settings = json.loads(effective.read_text())
            spec = json.loads((directory / 'infer.json').read_text())
            prompt = prompts[row['prompt_id']]
            cp = checkpoint if row['condition'] == 'adapted' else None
            row.update(model=report['model'], family=prompt['family'], role=prompt['role'],
                       checkpoint_id=cp['id'] if cp else None, checkpoint_step=1000 if cp else 0,
                       checkpoint_sha256=report['checkpoint_sha256'] if cp else None,
                       effective_prompt='rvkr, ' + prompt['prompt'], effective_config_path=str(effective),
                       inference_settings={k: settings[k] for k in INFERENCE_FIELDS if k in settings},
                       generation_spec_sha256=digest(directory / 'infer.json'),
                       wrapper_source_sha256=spec['wrapper_source']['sha256'])
            validate_render_evidence(root, row, prompt, config, report['model'], cp)
            rows.append(row)
        groups.append((title, slug, rows, 1000))
    for model, title, slug, step in [
        ('yue2', 'YuE · earlier 1,000 updates · semantic-conditioned playback', 'yue-earlier', 1000),
        ('sa3-medium', 'SA3 Medium · existing 10,000-update control', 'sa3', 10000)]:
        archived = root / 'attempts/before-approved-10k'
        records_root = archived if model == 'yue2' and (archived / f'{model}-development-renders.json').exists() else root
        rows = json.loads((records_root / f'{model}-development-renders.json').read_text())
        selected = [r for r in rows if r['seed'] == 61109 and r['checkpoint_step'] in (0, step)]
        checkpoints = json.loads((records_root / f'{model}-training.json').read_text())['checkpoints']
        reuse_allowed = historical_reuse_allowed(records_root, model, 'development')
        for row in selected:
            cp = next(c for c in checkpoints if c['id'] == row['checkpoint_id']) if row['condition'] == 'adapted' else None
            validate_render_evidence(root, row, prompts[row['prompt_id']], config, model, cp,
                                     allow_historical=reuse_allowed)
        groups.append((title, slug, selected, step))
    sections, records = [], []
    for title, slug, rows, step in groups:
        cards = []
        for prompt_id in ('dev4', 'dev1', 'dev2', 'dev3'):
            clips = []
            for condition in ('original', 'adapted'):
                matches = [r for r in rows if r['prompt_id'] == prompt_id and r['condition'] == condition]
                if len(matches) != 1:
                    raise ValueError('Expected exactly one clip per condition and direction')
                row = matches[0]
                audio, sr = sf.read(row['path'], dtype='float32', always_2d=True)
                if audio.shape != (30 * sr, 2) or not np.isfinite(audio).all():
                    raise ValueError('Invalid audio duration, channels or values')
                lu = float(pyln.Meter(sr).integrated_loudness(audio))
                peak = float(np.abs(audio).max())
                if not np.isfinite(lu) or peak < 1e-5:
                    raise ValueError('Silent or invalid audio')
                clips.append((row, audio, sr, lu, peak))
            target = min([-18.] + [lu + 20 * np.log10(.95 / peak) for _, _, _, lu, peak in clips])
            players = []
            for row, audio, sr, lu, peak in clips:
                name = f'{slug}-{prompt_id}-{row["condition"]}.wav'
                sf.write(out / name, audio * 10 ** ((target-lu)/20), sr, subtype='FLOAT')
                playback, rate = sf.read(out / name, always_2d=True)
                if rate != sr or not np.isfinite(playback).all() or np.abs(playback).max() > .951:
                    raise ValueError('Playback verification failed')
                records.append({'group': title, 'source': row, 'filename': name,
                                'playback_sha256': digest(out / name), 'gain_db': target-lu,
                                'target_lufs': target})
                label = 'Base model' if row['condition'] == 'original' else f'{step:,} updates'
                players.append(f'<div><h4>{label}</h4><audio aria-label="{html.escape(title)} {prompt_id} {label}" controls preload="none" src="{name}"></audio></div>')
            key = slug + '-' + prompt_id
            cards.append(f'<article><h3>Direction {prompt_id[-1]}</h3><p>{html.escape(prompts[prompt_id]["prompt"])}</p><div class="pair">{"".join(players)}</div><label for="{key}">Listening notes</label><textarea id="{key}" placeholder="Which has a clearer musical idea? Any distortion, muddiness or lost structure?"></textarea></article>')
        sections.append(f'<section id="{slug}"><h2>{html.escape(title)}</h2>{"".join(cards)}</section>')
    atomic_json(out / 'provenance.json', records)
    yue_status = json.loads(fresh_yue.read_text())['status'] if fresh_yue.exists() else 'not_started'
    status = ('Fresh YuE pilot is included below.' if fresh_ready else
              'Fresh YuE pilot is running separately. The YuE clips below are from the earlier run.'
              if yue_status in ('starting', 'training', 'rendering') else
              'Fresh YuE pilot is not ready; check its run report. The YuE clips below are from the earlier run.')
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>1,000-update listening review</title><style>
body{font:17px/1.55 system-ui,sans-serif;background:#f6f4ee;color:#242721;max-width:1000px;margin:24px auto;padding:24px}nav{display:flex;gap:20px;flex-wrap:wrap}a{color:#315a43}section{margin-top:42px}article{background:white;padding:24px;margin:18px 0;border:1px solid #d7d9cf;border-radius:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}audio{width:100%}h4{margin-bottom:8px}textarea{box-sizing:border-box;width:100%;min-height:80px;font:inherit;margin-top:8px;padding:10px}label{display:block;margin-top:18px}button{font:inherit;padding:10px 18px;cursor:pointer}h1{line-height:1.2}@media(max-width:640px){.pair{grid-template-columns:1fr}body{padding:12px}}
</style></head><body><h1>Listen before the longer run</h1><p>ACE-Step XL completed 1,000 updates. Start with Direction 4—the electronic prompt that exposed the earlier problem—then listen across the other three directions.</p><p><strong>STATUS</strong></p><p>Each pair uses the same prompt, seed 61109 and 30-second duration. Playback is gain-only loudness matched within each pair. These labeled development checks are not blind paper ratings. More updates do not automatically mean better music.</p><p>YuE adapts the acoustic model; its semantic composer remains frozen. Training uses text conditioning and this playback uses semantic conditioning.</p><nav>NAV</nav><p><button id="export">Download listening notes</button> <span id="save-status" role="status">Notes save in this browser when available.</span></p>SECTIONS<script>
const key='ravi-1000-review-v1';let notes={};try{notes=JSON.parse(localStorage.getItem(key)||'{}')}catch{}
document.querySelectorAll('textarea').forEach(t=>{t.value=notes[t.id]||'';t.addEventListener('input',()=>{notes[t.id]=t.value;try{localStorage.setItem(key,JSON.stringify(notes));document.getElementById('save-status').textContent='Notes saved in this browser.'}catch{document.getElementById('save-status').textContent='Use Download listening notes to keep your notes.'}})});
document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',()=>document.querySelectorAll('audio').forEach(b=>{if(a!==b)b.pause()})));
document.getElementById('export').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify({review:key,exported:new Date().toISOString(),notes},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='1000-update-listening-notes.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
</script></body></html>'''
    nav = ' · '.join(f'<a href="#{slug}">{html.escape(title.split(" · ")[0])}{" (earlier)" if slug == "yue-earlier" else ""}</a>' for title, slug, _, _ in groups)
    (out / 'index.html').write_text(page.replace('STATUS', status).replace('NAV', nav).replace('SECTIONS', ''.join(sections)))
    print(json.dumps({'page': str(out / 'index.html'), 'clips': len(records), 'fresh_yue_included': fresh_ready}))


if __name__ == '__main__':
    build()
