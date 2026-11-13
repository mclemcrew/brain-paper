"""Export the existing timing fixtures through Studio's exact metadata preparation.

No approval is inferred for the composer's original review collection.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.store import Store, atomic_json
from ravi.local.worker import prepare, offline


def main():
    offline()
    store = Store(Path.home() / 'Library/Application Support/org.ravi.composer-studio')
    project = store.get('daa39073e16449768d3e56f16ceb68b1')
    out = ROOT / '.local-studio/multimodel-test'
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'metadata-snapshot.json', project)
    prepare({'project': project, 'root': str(store.root), 'profile': '8gb',
             'prepared_dir': str(out / 'audio')})
    samples = []
    for wav in sorted((out / 'audio').glob('*.wav')):
        meta = json.loads(wav.with_suffix('.json').read_text())
        samples.append({'audio_path': str(wav), 'filename': wav.name,
                        'caption': meta['text'], 'lyrics': '[Instrumental]',
                        'duration': meta['source_end'] - meta['source_start'],
                        'is_instrumental': True,
                        'bpm': meta.get('bpm', ''), 'source': meta})
    atomic_json(out / 'ace-dataset.json', {'samples': samples})
    atomic_json(out / 'heldout.json', [t for t in project['tracks'] if t['split'] == 'validation'])
    print(f'Exported {len(samples)} training crops; held-out audio excluded: {out}')


if __name__ == '__main__':
    main()
