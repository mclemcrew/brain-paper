"""Verify local render files and build a level-matched audition page."""
from pathlib import Path
import html
import json
import argparse
import numpy as np
import soundfile as sf
import pyloudnorm as pyln

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.local-studio/multimodel-test'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--medium-directory', type=Path)
    args = parser.parse_args()
    sources = {
        'SA3 Small · base': ROOT/'.local-studio/training-benchmark-20261027-153430/base.wav',
        'SA3 Small · 500 updates': ROOT/'.local-studio/training-benchmark-20261027-153430/step500.wav',
        'ACE-Step base · original': OUT/'ace-base.wav',
        'ACE-Step base · 12 LoRA updates': OUT/'ace-trained.wav',
        'Stable Audio Open · original': OUT/'sao-base.wav',
        'Stable Audio Open · 12 full-generator updates': OUT/'sao-trained.wav',
    }
    if args.medium_directory:
        medium = json.loads((args.medium_directory/'report.json').read_text())
        if medium['status'] != 'completed_listening_pending' or medium['model_id'] != 'sa3-medium':
            raise ValueError('Provide a completed SA3 Medium benchmark directory')
        sources.update({'SA3 Medium · base': args.medium_directory/'base.wav',
                        'SA3 Medium · 100 updates': args.medium_directory/'step100.wav'})
    records = []
    for label, path in sources.items():
        y, sr = sf.read(path, dtype='float32', always_2d=True)
        peak = float(np.max(np.abs(y)))
        assert np.isfinite(y).all() and peak > 1e-6, path
        assert y.shape[1] == 2 and abs(len(y)/sr-15) < .05, path
        loudness = float(pyln.Meter(sr).integrated_loudness(y))
        assert np.isfinite(loudness), path
        records.append(dict(label=label, source=str(path), sample_rate=sr,
                            seconds=len(y)/sr, peak=peak, lufs=loudness))
    target = min(-18., min(r['lufs']+20*np.log10(.98/r['peak']) for r in records))
    rows = []
    for i, r in enumerate(records):
        y, sr = sf.read(r['source'], dtype='float32', always_2d=True)
        y *= 10**((target-r['lufs'])/20)
        name = f'audition-{i}.wav'
        sf.write(OUT/name, y, sr, subtype='FLOAT')
        rows.append(f'<section><h2>{html.escape(r["label"])}</h2><audio controls preload="none" src="{name}"></audio></section>')
    report = {'audition_lufs':target,'renders':records,
              'quality_assessed':False,'note':'Unequal update counts and architectures; not a controlled model ranking.'}
    (OUT/'audio-verification.json').write_text(json.dumps(report,indent=2))
    prompt = json.loads((OUT/'heldout.json').read_text())[0]['caption']
    (OUT/'listen.html').write_text('<!doctype html><meta charset="utf-8"><title>Local model checks</title>'
        '<style>body{font:17px system-ui;max-width:800px;margin:40px auto;padding:20px;background:#faf9f6;color:#242424}'
        'section{margin:28px 0}h2{font-size:20px}audio{width:100%}</style><h1>Local model auditions</h1>'
        '<p>Same held-out caption and seed 42; 15-second stereo exports. Playback copies matched to '
        f'{target:.1f} LUFS. Originals and checkpoints remain separate.</p><p>{html.escape(prompt)}</p>'
        '<p>These are short engineering tests. Update counts differ; SA3 uses 8 sampling steps, '
        'ACE-Step and Stable Audio Open use 50. This is not a model ranking or evidence of better personalization. '
        'Listen for musical coherence, caption fit, timbre, artifacts, and whether the adaptation helps your intent.</p>'
        + ''.join(rows))
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
