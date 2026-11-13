"""Reproducible fresh-store composer workflow through the real loopback API.

Reuses installed weights and runs the packaged offline worker. Fixture approval
is for engineering validation only; this does not rate captions or music quality.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ravi.local.server import AppServer
from ravi.local.store import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='New, isolated store; existing projects are refused')
    parser.add_argument('--models', type=Path, default=REPO / '.local-studio/models')
    parser.add_argument('--captions', type=Path, default=Path(__file__).parent / 'fixtures/walkthrough_captions.json')
    parser.add_argument('--corpus', type=Path, default=Path.home() / 'Downloads/ravi_dataset')
    parser.add_argument('--structured', action='store_true', help='Exercise local suggestions and structured caption preparation')
    args = parser.parse_args()
    root = args.root.resolve()
    if list((root / 'projects').glob('*/project.json')):
        parser.error('Use a fresh store; existing collections will not be changed.')
    if not args.models.is_dir(): parser.error('Installed local model directory required')
    root.mkdir(parents=True, exist_ok=True)
    (root / 'models').symlink_to(args.models.resolve(), target_is_directory=True)
    binary = REPO / '.build/dist/ravi-local/ravi-local'
    runtime = binary.parent / '_internal/sa3-mlx'
    server = AppServer(('127.0.0.1', 0), root, runtime=runtime)
    server.jobs.worker_binary = binary
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    report = {'complete': False, 'purpose': 'Engineering walkthrough, not human caption approval or musical quality evaluation',
              'root': str(root), 'jobs': [], 'checks': [], 'exports': [], 'sources': []}
    started = time.monotonic()
    def persist(): atomic_json(root / 'walkthrough-report.json', report)
    def request(route, body=None, raw=None):
        headers = {'X-Ravi-Token': server.token}
        data = raw
        if body is not None:
            data = json.dumps(body).encode(); headers['Content-Type'] = 'application/json'
        with urlopen(Request(base + '/api/' + route, data=data, headers=headers), timeout=60) as response:
            content = response.read()
            return json.loads(content) if response.headers.get_content_type() == 'application/json' else content
    def check(condition, name):
        if not condition: raise AssertionError(name)
        report['checks'].append(name); persist()
    def run(kind, **extra):
        job = request('jobs', {'project_id': pid, 'kind': kind,
            'prompt': 'Soft acoustic guitar with a slow pulse and sparse sustained accompaniment.',
            'seconds': 15, 'seed': 42, **extra})
        deadline = time.monotonic() + 600
        last_message = None
        while True:
            current = next(j for j in request('state')['jobs'] if j['id'] == job['id'])
            if current['message'] != last_message:
                print(kind, current['message'], flush=True); last_message = current['message']
            if current['status'] not in ('queued', 'running', 'cancelling'): break
            if time.monotonic() > deadline:
                request('cancel', {'id': job['id']}); raise TimeoutError(f'{kind} exceeded 10 minutes')
            time.sleep(1)
        report['jobs'].append(current); persist()
        check(current['status'] == 'completed', f'{kind} completed ({current["id"]})')
        print(kind, current['elapsed_seconds'], 'seconds', flush=True)
        return current
    try:
        state = request('state'); report['hardware'] = state['hardware']
        check(not state['projects'], 'Fresh collection store')
        check(next(m for m in state['models'] if m['id'] == 'sa3-small')['ready'], 'Installed Small available without download')
        p = request('projects', {'name': 'Fresh walkthrough — three Ravi pieces (test fixtures)'})
        pid = p['id']; report['project_id'] = pid
        check(not request('readiness?' + urlencode({'project_id': pid}))['ready'], 'Empty collection cannot train')
        names = ['0003_copilot.mp3 Gentle Touch NS.mp3', '0004_copilot.mp3 Beat Onslaught NS.mp3', '0354_copilot.mp3 Moonlight on snow.mp3']
        for name in names:
            source = args.corpus / name
            report['sources'].append({'name': name, 'sha256': digest(source)})
            result = request('import?' + urlencode({'project_id': pid, 'name': name}), raw=source.read_bytes())
            p = result['project']
        duplicate = request('import?' + urlencode({'project_id': pid, 'name': names[0]}), raw=(args.corpus / names[0]).read_bytes())
        check(duplicate['duplicate'] and len(duplicate['project']['tracks']) == 3, 'Duplicate import does not add a fourth recording')
        try:
            request('import?' + urlencode({'project_id': pid, 'name': 'broken.wav'}), raw=b'not audio')
            raise AssertionError('Broken audio accepted')
        except HTTPError as exc:
            check(exc.code == 400, 'Broken audio returns actionable client error')
        p = request('split', {'project_id': pid})
        check(len([t for t in p['tracks'] if t['split'] == 'validation']) == 1, 'One of three families reserved for comparison')
        # Use inherited descriptions, explicitly as fixtures, not new listening judgments.
        inherited = json.loads(args.captions.read_text())
        structured = {}
        if args.structured:
            run('analyze')
            p = next(x for x in request('state')['projects'] if x['id'] == pid)
            report['suggestions'] = [{'name': t['name'], 'reference': inherited[t['name']],
                                      'suggestion': t.get('suggestion')} for t in p['tracks']]
            check(all(t.get('suggestion', {}).get('musical_details') for t in p['tracks']), 'Real local analysis supplies structured candidates')
            check(all(not t.get('reviewed') for t in p['tracks']), 'Automatic analysis approves no recordings')
            fixture_instruments = ['acoustic guitar', 'electronic bass', 'bell, piano, wind instrument']
            for t, instruments in zip(p['tracks'], fixture_instruments):
                candidate = t['suggestion']['musical_details']['instruments']
                # Simulate editing a candidate using inherited reference text, not a new listening judgment.
                structured[t['name']] = {'instruments': {**candidate, 'value': instruments,
                    'reviewed': True, 'source': 'Inherited caption engineering fixture'},
                    'mood': {**t['suggestion']['musical_details']['mood'], 'value': '', 'dismissed': True},
                    'texture': t['suggestion']['musical_details']['texture']}

        for t in p['tracks']:
            caption = inherited[t['name']]
            edited = request('project', {'project_id': pid, 'track': {'id': t['id'], 'caption': caption, **({'musical_details': structured[t['name']]} if args.structured else {})}})
            saved = next(x for x in edited['tracks'] if x['id'] == t['id'])
            check(saved['caption'] == caption and not saved.get('reviewed'), f'Draft round trip without approval: {t["name"]}')
            request('project', {'project_id': pid, 'track': {'id': t['id'], 'reviewed': True}})
        report['caption_provenance'] = 'Inherited five-piece review collection, approved in isolated test fixture only; not newly audited by a composer.'
        ready = request('readiness?' + urlencode({'project_id': pid}))
        report['readiness'] = ready
        check(ready['ready'], 'Reviewed fixture and comparison split pass readiness')
        preview = request('training-preview?' + urlencode({'project_id': pid}))
        from ravi.local.metadata import conditioning_text
        check(all(c['caption'] == conditioning_text(inherited[t['name']], structured.get(t['name'], {}))
                  for t in preview['tracks'] for c in t['clips']), 'Exact assembled captions appear beside source excerpts')
        report['preview'] = preview

        trial = run('calibrate')
        if args.structured:
            job_spec = json.loads((root / 'jobs' / trial['id'] / 'prepare.json').read_text())
            sidecars = [json.loads(f.read_text()) for f in Path(job_spec['prepared_dir']).glob('*.json') if f.name != 'preparation.json']
            expected = {c['caption'] for t in preview['tracks'] if t['split'] == 'train' for c in t['clips']}
            check(bool(sidecars) and all(x['text'] in expected and x['caption_format'] == 'musical-details-v1' for x in sidecars),
                  'Packaged worker prepares the exact structured preview text')
            report['prepared_captions'] = sidecars
        cp = next(c for c in request('checkpoints?' + urlencode({'project_id': pid})) if c['job_id'] == trial['id'])
        check(cp['step'] == 20, 'Calibration exposes a valid 20-update checkpoint')
        trained = run('train', steps=100, adapter_id=cp['id'])
        cp = next(c for c in request('checkpoints?' + urlencode({'project_id': pid})) if c['job_id'] == trained['id'])
        check(cp['step'] == 100, 'Continuation reaches target 100, not 120')
        run('generate')
        run('generate', adapter_id=cp['id'])
        source = p['tracks'][0]
        run('edit', source_id=source['id'], start=5, end=10, adapter_id=cp['id'])
        run('transcribe', source_id=source['id'], min_note=36, max_note=96, bpm=120)
        final = next(x for x in request('state')['projects'] if x['id'] == pid)
        renders = [a for a in final['assets'] if not a['path'].endswith('.mid')]
        kept = request('select', {'project_id': pid, 'asset_id': renders[1]['id']})
        check(kept['selected_asset'] == renders[1]['id'], 'Keep personal take')
        check(request('select', {'project_id': pid, 'undo': True})['selected_asset'] is None, 'Undo keep restores prior selection')
        exports = root / 'exports'; exports.mkdir()
        for i, asset in enumerate(final['assets']):
            payload = request('asset?' + urlencode({'project_id': pid, 'asset_id': asset['id'], 'download': '1'}))
            ext = Path(asset['path']).suffix
            target = exports / f'{i + 1:02d}-{asset["kind"] if "kind" in asset else "take"}{ext}'
            target.write_bytes(payload)
            check(hashlib.sha256(payload).hexdigest() == digest(server.store.asset_path(pid, asset['path'])), f'Export bytes match asset {i + 1}')
            info = {'path': str(target), 'bytes': len(payload)}
            if ext == '.wav':
                audio, sr = sf.read(target, always_2d=True)
                check(np.isfinite(audio).all() and np.max(np.abs(audio)) > 0, f'Export {i + 1} is finite, nonempty audio')
                info.update(sample_rate=sr, channels=audio.shape[1], seconds=len(audio)/sr)
            else:
                import mido
                midi = mido.MidiFile(target)
                info['tracks'] = len(midi.tracks)
            report['exports'].append(info)
        original, sr = sf.read(server.store.asset_path(pid, source['path']), always_2d=True)
        edit, edit_sr = sf.read(server.store.asset_path(pid, renders[2]['path']), always_2d=True)
        check(sr == edit_sr and np.array_equal(original[:5*sr], edit[:5*sr]) and np.array_equal(original[10*sr:], edit[10*sr:]), 'Passage edit preserves samples outside selected region')
        check(all(digest(args.corpus / x['name']) == x['sha256'] for x in report['sources']), 'Original corpus files unchanged')
        report['complete'] = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report['wall_seconds'] = round(time.monotonic() - started, 2)
        persist(); server.shutdown(); server.server_close(); thread.join(timeout=5)
        print('Report:', root / 'walkthrough-report.json', flush=True)


if __name__ == '__main__': main()
