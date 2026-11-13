"""Read existing renders; measure levels and DoRA transfer without generating audio.

Run: .venv/bin/python3 scripts/audit_listening_renders.py [run_directory]
Only writes run_directory/audit/render-metrics.json. Does not rate musical quality.
"""
from pathlib import Path
import json
import sys
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]


def rms(y):
    return float(np.sqrt(np.mean(np.square(y))))


def weight2d(y):
    y = y.astype(np.float32)
    return y if y.ndim == 2 else y.transpose(0, 2, 1).reshape(y.shape[0], -1)


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / '.local-studio/representative-training-20261103'
    answers = json.loads((run / 'listening/answer-key.json').read_text())
    rows = []
    groups = {}
    for name, entry in answers.items():
        asset = Path(entry['path'])
        source_run = Path(entry['reused_from']).parent if entry.get('reused_from') else run
        job = source_run / 'jobs' / asset.stem
        y, sr = sf.read(asset, always_2d=True)
        audition, audition_sr = sf.read(run / 'listening' / name, always_2d=True)
        assert sr == audition_sr and y.shape == audition.shape
        spec = json.loads((job / 'infer.json').read_text())
        log = (job / 'infer.log').read_text()
        level = float(pyln.Meter(sr).integrated_loudness(audition))
        scale = float(np.sum(y * audition) / np.sum(y * y))
        row = dict(entry, audition=name, job_id=asset.stem,
                   duration_seconds=len(y)/sr, finite=bool(np.isfinite(y).all()),
                   levels=json.loads((job/'render.levels.json').read_text()),
                   peak_time_seconds=int(np.argmax(np.max(np.abs(y), axis=1)))/sr,
                   final_second_vs_body_db=20*np.log10(max(rms(y[-sr:]),1e-30)/max(rms(y[:-sr]),1e-30)),
                   final_100ms_rms=rms(y[-sr//10:]),
                   audition_lufs=level, audition_peak=float(np.max(np.abs(audition))),
                   audition_gain=scale,
                   audition_linear_scaling_max_error=float(np.max(np.abs(audition-y*scale))),
                   spec={key:spec.get(key) for key in ['prompt','seed','seconds','strength','adapter_path','model_id']},
                   inference_log_settings=[line for line in log.splitlines() if any(token in line for token in ['steps  ', 'cfg ', 'lora:', 'strength ', 'σmax='])])
        rows.append(row)
        groups.setdefault(name.rsplit('-',1)[0], []).append(level)
    transfer = []
    base = np.load(ROOT/'.local-studio/models/dit_sm-music-base_f16.npz')
    arc = np.load(ROOT/'.local-studio/models/dit_sm-music_f16.npz')
    for step in [250, 1000]:
        checkpoint = next(run.rglob(f'*step={step}-*.safetensors'))
        with safe_open(checkpoint, framework='numpy') as adapter:
            cfg = json.loads(adapter.metadata()['lora_config'])
            for key in adapter.keys():
                if not key.endswith('.lora_A'):
                    continue
                prefix = key.removesuffix('.lora_A')
                layer = prefix.split('.parametrizations.')[0]
                weight_key = layer.removeprefix('model.').replace('.to_local_embed.0','.to_local_embed.seq.0').replace('.to_local_embed.2','.to_local_embed.seq.2')+'.weight'
                if weight_key not in base or weight_key not in arc:
                    transfer.append({'step':step,'layer':layer,'missing':True})
                    continue
                wb, wa = weight2d(base[weight_key]), weight2d(arc[weight_key])
                nb, na = np.linalg.norm(wb,axis=1,keepdims=True), np.linalg.norm(wa,axis=1,keepdims=True)
                delta = (cfg['alpha']/cfg['rank']) * (adapter.get_tensor(prefix+'.lora_B') @ adapter.get_tensor(key))
                mag = adapter.get_tensor(prefix+'.magnitude').reshape(-1,1)
                result = {'step':step,'layer':layer,
                          'base_to_arc_relative_distance':float(np.linalg.norm(wb-wa)/np.linalg.norm(wa)),
                          'hypothetical_zero_update_transfer_relative_delta':float(np.linalg.norm(wa*(nb/(na+1e-12)-1))/np.linalg.norm(wa))}
                for label, weight in [('base', wb), ('arc', wa)]:
                    v = weight+delta
                    merged = v/(np.linalg.norm(v,axis=1,keepdims=True)+1e-12)*mag
                    result[label+'_trained_relative_delta'] = float(np.linalg.norm(merged-weight)/np.linalg.norm(weight))
                transfer.append(result)
    result = {'interpretation':'Measurements are not listening judgments or causal proof. Zero-update transfer uses BASE initial row norms, not a saved zero-step adapter.',
              'renders':rows,'trio_lufs_spreads':{g:max(v)-min(v) for g,v in groups.items()},'dora_transfer':transfer}
    out = run/'audit/render-metrics.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(out)
    print('renders:',len(rows),'max LUFS spread:',max(result['trio_lufs_spreads'].values()),'adapter layers checked:',len(transfer))


if __name__ == '__main__':
    main()
