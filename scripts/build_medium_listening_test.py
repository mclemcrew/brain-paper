"""Generate a local, single-listener blinded Medium comparison. No training."""
from pathlib import Path
import itertools
import json
import random
import secrets
import sys
import time
import numpy as np
import soundfile as sf
import pyloudnorm as pyln

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.jobs import Jobs
from ravi.local.store import Store, atomic_json

PROMPTS = [
    'Instrumental acoustic guitar with a gentle fingerpicked melody, warm natural tone, sparse accompaniment, and a calm intimate atmosphere. No vocals.',
    'Instrumental electronic music with a driving bass pulse, crisp syncopated percussion, and brief high synthesizer accents. Energetic and tense. No vocals.',
    'A sparse instrumental passage for soft piano, delicate bells, and a sustained woodwind melody. Quiet, spacious, and slightly mysterious. No drums or vocals.',
]


def main():
    data = ROOT/'.local-studio/medium-test-store'
    source = json.loads((ROOT/'.local-studio/training-benchmark-sa3-medium-20261027-182231/report.json').read_text())
    out = ROOT/'.local-studio'/('medium-listening-'+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    store = Store(data)
    if any(json.loads(p.read_text())['status'] in ('running','queued','cancelling') for p in (data/'jobs').glob('*/job.json')):
        raise RuntimeError('Finish the active local job first')
    binary = ROOT/'.build/dist/ravi-local/ravi-local'
    jobs = Jobs(store, binary.parent/'_internal/sa3-mlx', worker_binary=binary)
    random_seed = secrets.randbits(64)
    rng = random.Random(random_seed)
    cases = list(itertools.product(range(len(PROMPTS)), [1701,2903]))
    rng.shuffle(cases)
    assignments = ['base']*3 + ['adapted']*3
    rng.shuffle(assignments)
    report = {'id':out.name,'status':'running','question':'Does the existing 100-update Medium adapter improve composer preference across these prompts?',
        'scope':'Exploratory single-listener check; six pairs from three prompts and two seeds. No general quality claim.',
        'model':'sa3-medium','checkpoint':source['checkpoints']['100'],
        'randomization_seed':random_seed,'seconds':15,'sampling_steps':8,'adapter_strength':1,
        'prompts':PROMPTS,'pairs':[],'jobs':[],'ratings':None}
    started = time.monotonic()
    def save(): atomic_json(out/'provenance.json', report)
    try:
        save()
        for i,(prompt_index, seed) in enumerate(cases):
            pair = {'id':f'pair-{i+1:02d}','prompt':PROMPTS[prompt_index],'seed':seed,'clips':{},'mapping':{}}
            # Balance generation order too; A/B assignment is independent of filenames/jobs.
            order = ['base','adapted'] if i%2==0 else ['adapted','base']
            for condition in order:
                request = {'kind':'generate','project_id':source['project_id'], 'prompt':pair['prompt'],'seconds':15,'seed':seed}
                if condition=='adapted': request['adapter_id']=source['checkpoints']['100']['id']
                job = jobs.submit(request)
                while jobs.active:
                    if time.monotonic()-started > 600:
                        jobs.cancel(job['id']); raise TimeoutError('Ten-minute generation limit reached')
                    time.sleep(.25)
                job = next(j for j in jobs.list() if j['id']==job['id'])
                report['jobs'].append(job);save()
                if job['status']!='completed': raise RuntimeError(job['message'])
                asset = next(a for a in store.get(source['project_id'])['assets'] if a['id']==job['id'])
                y,sr = sf.read(store.asset_path(source['project_id'],asset['path']),dtype='float32',always_2d=True)
                assert sr==44100 and y.shape==(661500,2) and np.isfinite(y).all()
                peak=float(np.max(np.abs(y)));assert peak>1e-6
                lufs=float(pyln.Meter(sr).integrated_loudness(y));assert np.isfinite(lufs)
                letter='A' if condition==assignments[i] else 'B'
                filename=f'{pair["id"]}-{letter.lower()}.wav'
                sf.write(out/filename,y,sr,subtype='FLOAT')
                pair['clips'][letter]={'file':filename,'lufs':lufs,'peak':peak,'job_id':job['id']}
                pair['mapping'][letter]=condition
                print(f'Generated {i+1}/6 {letter}',flush=True)
            report['pairs'].append(pair);save()
        # One global target preserves equal loudness within every pair without clipping.
        target=min(-18.,min(c['lufs']+20*np.log10(.98/c['peak']) for p in report['pairs'] for c in p['clips'].values()))
        for pair in report['pairs']:
            for clip in pair['clips'].values():
                path=out/clip['file'];y,sr=sf.read(path,dtype='float32',always_2d=True)
                y*=10**((target-clip['lufs'])/20)
                assert np.max(np.abs(y))<.981
                sf.write(path,y,sr,subtype='FLOAT')
                clip['playback_lufs']=float(pyln.Meter(sr).integrated_loudness(y))
                assert abs(clip['playback_lufs']-target)<.05
        report.update(status='ready_for_listener',elapsed_seconds=round(time.monotonic()-started,2),target_lufs=target)
        save()
        public={'id':report['id'],'pairs':[{'id':p['id'],'prompt':p['prompt'],
                'files':{k:v['file'] for k,v in p['clips'].items()}} for p in report['pairs']]}
        key={p['id']:p['mapping'] for p in report['pairs']}
        template=(ROOT/'scripts/listening_test.html').read_text()
        (out/'index.html').write_text(template.replace('__DATA__',json.dumps(public).replace('<','\\u003c'))
            .replace('__KEY__',json.dumps(key)))
        print('LISTEN',out/'index.html',flush=True)
    except BaseException as exc:
        report.update(status='failed',error=repr(exc));save();raise
    finally: jobs.close()


if __name__=='__main__': main()
