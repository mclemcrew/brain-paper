"""Package every available 10k comparison without further model computation."""
from pathlib import Path
import argparse
from html.parser import HTMLParser
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import atomic_json, digest
from ravi.eval.local_model_listening import build_package
from ravi.eval.render_provenance import validate_render_evidence, historical_reuse_allowed
from scripts.local_model_study import effective_protocol, verify_frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--balanced', action='store_true')
    args = parser.parse_args()
    root = ROOT / '.local-studio/three-model-study-20261109-corrected'
    study = verify_frozen(root)
    config = effective_protocol(root)
    prompts = {p['id']: p for p in json.loads((root / 'prompts.json').read_text())}
    folder = Path.home() / ('Downloads/Ravi-Listening-10k-Balanced-24-Pairs' if args.balanced else 'Downloads/Ravi-Listening-10k-Quick-Review')
    archive = folder.with_suffix('.zip')
    if folder.exists() or archive.exists():
        raise ValueError('Refusing to overwrite an existing review')
    rows, coverage = [], {}
    for model in ['sa3-medium', 'ace-step-xl', 'yue2']:
        training = json.loads((root / f'{model}-training.json').read_text())
        if training['status'] != 'trained_listening_pending':
            raise ValueError('Training did not finish')
        cp = next(c for c in training['checkpoints'] if c['step'] == 10000)
        existing = json.loads((root / f'{model}-development-renders.json').read_text())
        adapted = [r for r in existing if r['checkpoint_id'] == cp['id']]
        model_rows = []
        for row in adapted:
            originals = [r for r in existing if r['condition'] == 'original'
                         and r['prompt_id'] == row['prompt_id'] and r['seed'] == row['seed']]
            if len(originals) != 1:
                raise ValueError('Missing or ambiguous base comparison')
            for item, checkpoint in [(originals[0], None), (row, cp)]:
                validate_render_evidence(root, item, prompts[item['prompt_id']], config, model, checkpoint,
                    allow_historical=historical_reuse_allowed(root, model, 'development'))
                model_rows.append(item)
        rows.extend(model_rows)
        coverage[model] = {'pairs': len(adapted), 'prompts': sorted({r['prompt_id'] for r in adapted}),
                           'seeds': sorted({r['seed'] for r in adapted}), 'checkpoint_step': 10000}
    expected = {'sa3-medium': 8, 'ace-step-xl': 8, 'yue2': 8 if args.balanced else 2}
    if {m: c['pairs'] for m, c in coverage.items()} != expected:
        raise ValueError('Available coverage changed; inspect before publishing')
    if args.balanced and any(c['prompts'] != ['dev1', 'dev2', 'dev3', 'dev4'] or c['seeds'] != [61108, 61109] for c in coverage.values()):
        raise ValueError('Models do not have matching prompt and seed coverage')
    tag = 'balanced-10k' if args.balanced else 'quick-10k'
    private = root / 'private' / (tag + '-key.json')
    result = build_package(rows, folder, private, study['study_id'] + '-' + tag)
    instructions = '''RAVI LISTENING REVIEW

1. Extract the entire ZIP into a folder.
2. Open index.html in a browser. Keep all WAV files beside it.
3. Compare A and B against each direction. Rate usefulness and fit, note defects,
   and choose A, B, both equally, or neither.
4. Click Download responses after each session and when finished.
5. Return the downloaded JSON response file to Michael.

There are 18 pairs in three sessions (8, 8, and 2 pairs). Each clip lasts
30 seconds: 18 minutes of audio before replaying or rating. Take breaks.
Playback is loudness matched within each pair. The sample order is randomized.
The package runs locally; responses are not uploaded or sent automatically.

This is a shortened development review of available base-versus-10k comparisons,
not the complete planned study or held-out final paper evaluation. Prompt coverage
is uneven across models; the results should not be used as an overall model ranking.
'''
    if args.balanced:
        instructions = instructions.replace('18 pairs in three sessions (8, 8, and 2 pairs)', '24 pairs in three sessions of 8 pairs')
        instructions = instructions.replace('18 minutes of audio', '24 minutes of audio')
        instructions = instructions.replace('This is a shortened development review of available base-versus-10k comparisons,\nnot the complete planned study or held-out final paper evaluation. Prompt coverage\nis uneven across models; the results should not be used as an overall model ranking.',
            'This is a balanced development review: 8 base-versus-10k pairs per model,\nusing the same four directions and two seeds. Intermediate checkpoints are omitted.\nThis is not the separate held-out final paper evaluation.')
    (folder / 'START-HERE.txt').write_text(instructions)
    class CheckPage(HTMLParser):
        def __init__(self):
            super().__init__(); self.sources = []
        def handle_starttag(self, tag, attrs):
            if tag == 'audio': self.sources.append(dict(attrs)['src'])
    page = (folder / 'index.html').read_text()
    parser = CheckPage(); parser.feed(page)
    if len(parser.sources) != result['clips'] or any(not (folder / name).is_file() for name in parser.sources):
        raise ValueError('Participant page has missing audio')
    subprocess.run(['node', '--check'], input=page.split('<script>')[1].split('</script>')[0], text=True, check=True)
    files = sorted(p for p in folder.iterdir() if p.is_file())
    partial = archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(partial, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
        for path in files: zipped.write(path, path.name)
    with zipfile.ZipFile(partial) as zipped:
        if zipped.testzip() is not None or set(zipped.namelist()) != {p.name for p in files}:
            raise ValueError('ZIP integrity or file inventory mismatch')
        for path in files:
            with zipped.open(path.name) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest(path):
                    raise ValueError('ZIP content differs from the verified review')
        if any('private' in n.lower() or 'key.json' in n.lower() for n in zipped.namelist()):
            raise ValueError('Private key found in participant archive')
    partial.rename(archive)
    share = root / 'share'; share.mkdir(exist_ok=True)
    os.link(archive, share / archive.name)
    receipt = {'status': 'ready_for_ravi_development_review', 'created': time.time(),
               'archive': str(archive), 'folder': str(folder), 'sha256': digest(archive),
               'bytes': archive.stat().st_size, **result, 'coverage': coverage,
               'selection_rule': 'All completed 10k-versus-base pairs available when the user requested immediate wrap-up; no selection by perceived quality.',
               'limitations': 'YuE includes only dev1 with two seeds. Uneven coverage is not suitable for overall model ranking. This is development review, not final held-out evaluation.',
               'all_sources_and_protocols_verified': True, 'zip_contents_verified': True,
               'sent_to_ravi': False, 'full_planned_render_grid_complete': False}
    if args.balanced:
        receipt.update(selection_rule='Four frozen development prompts times two seeds per model; base versus 10k only. No selection by perceived quality.',
                       limitations='Intermediate checkpoints omitted. This is development review, not held-out final evaluation.',
                       balanced_10k_grid_complete=True)
    atomic_json(share / (tag + '-delivery.json'), receipt)
    (root / 'STATUS.txt').write_text(f"LISTENING REVIEW READY\n{archive}\n{result['pairs']} pairs; coverage: {expected}.\nAll model compute stopped.\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
