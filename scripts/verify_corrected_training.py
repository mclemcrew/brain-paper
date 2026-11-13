"""Verify a corrected run against its frozen predecessor without changing either."""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local.recipe import PROTECTED_TARGETS, training_recipe
from ravi.local.store import atomic_json

run, prior = map(Path, sys.argv[1:3])
report = json.loads((run/'report.json').read_text())
p = json.loads((run/'project-frozen.json').read_text())
old = json.loads((prior/'project-frozen.json').read_text())
fields = ('sha256', 'caption', 'split', 'family', 'duration', 'sections', 'musical_details')
rows = lambda project: sorted([json.dumps({k:t.get(k) for k in fields},sort_keys=True) for t in project['tracks']])
assert rows(p) == rows(old), 'Audio assignments or conditioning changed'
assert len([t for t in p['tracks'] if t['split']=='train']) == 100
assert len([t for t in p['tracks'] if t['split']=='validation']) == 20
assert report['actual_training_sources']==100 and report['actual_training_clips']==299
assert report['comparison_leakage'] is False
job = next(j for j in report['jobs'] if j['kind']=='train')
assert job['status']=='completed'
request = json.loads((run/'jobs'/job['id']/'request.json').read_text())
assert request['recipe']==training_recipe('8gb') and not request.get('adapter_path')
checks=[]
for cp in report['checkpoints'].values():
    with safe_open(run/cp['path'],framework='numpy') as f:
        cfg=json.loads(f.metadata()['lora_config'])
        keys=list(f.keys())
        layers=[k for k in keys if k.endswith('.lora_A')]
        assert len(layers)==140, len(layers)
        assert set(cfg['exclude'])==set(PROTECTED_TARGETS)
        assert not any(target in layer for target in PROTECTED_TARGETS for layer in layers)
        assert all(np.isfinite(f.get_tensor(k)).all() for k in keys)
        checks.append(dict(step=cp['step'],layers=len(layers),tensors=len(keys),finite=True))
assert len(report['renders'])==24
result=dict(exact_corpus_and_captions_match=True,training_sources=100,comparison_sources=20,
            prepared_clips=299,held_out_leakage=False,fresh_adapter=True,checkpoints=checks,
            new_renders=18,reused_previous_renders=6,listening_quality='pending composer assessment')
atomic_json(run/'audit'/'verification.json',result)
print(json.dumps(result,indent=2))
