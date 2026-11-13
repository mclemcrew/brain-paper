"""Real Ravi corpus metadata smoke test; no uploads and no training approval implied."""
from pathlib import Path
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ravi.local.store import Store, atomic_json
from ravi.local.jobs import Jobs

root=Path('.local-studio').resolve()
store=Store(root)
reference=store.get('910790e186844cc4ad2659f5cc070dff')
p=store.create('Ravi metadata review pilot')
for t in reference['tracks']:
    result=store.import_file(p['id'],store.asset_path(reference['id'],t['original_path']),t['name'])
    p=result['project']
    store.update(p['id'],{'track':{'id':t['id'],'caption':t['caption'],'family':t['family']}})
manager=Jobs(store,None)
job=manager.submit({'kind':'analyze','project_id':p['id']})
deadline=time.monotonic()+1800
while manager.active:
    if time.monotonic()>deadline:
        manager.cancel(job['id']);raise TimeoutError('Analysis exceeded 30 minutes')
    time.sleep(1)
record=next(j for j in manager.list() if j['id']==job['id'])
assert record['status']=='completed',record
updated=store.get(p['id'])
assert all(t['caption']==next(r['caption'] for r in reference['tracks'] if r['id']==t['id']) for t in updated['tracks'])
assert all(not t.get('reviewed') and t.get('suggestion') for t in updated['tracks'])
report={'project_id':p['id'],'job':record,'tracks':[{'name':t['name'],'duration':t['duration'],'suggestion':t['suggestion']} for t in updated['tracks']],
        'manual_captions_preserved':True,'automatic_approval':False,'quality_review':'pending composer listening'}
atomic_json(root/'metadata-validation.json',report)
print(json.dumps({'project_id':p['id'],'tracks':len(updated['tracks']),'elapsed_seconds':record['elapsed_seconds'],'peak_rss_gb':record['peak_rss_gb']}))
