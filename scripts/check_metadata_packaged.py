"""Verify frozen offline analysis, cache resume, and preservation of composer metadata."""
from pathlib import Path
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ravi.local.store import Store, atomic_json
from ravi.local.jobs import Jobs
root=Path('.local-studio').resolve()
store=Store(root)
pid=json.loads((root/'metadata-validation.json').read_text())['project_id']
before=store.get(pid)
binary=Path('.build/dist/ravi-local/ravi-local').resolve()
jobs=Jobs(store,None,worker_binary=binary)
records=[]
try:
    for force in (True,False):
        j=jobs.submit({'kind':'analyze','project_id':pid,'force_analysis':force})
        deadline=time.monotonic()+600
        while jobs.active:
            if time.monotonic()>deadline:
                jobs.cancel(j['id']);raise TimeoutError('Packaged analysis exceeded 10 minutes')
            time.sleep(.5)
        record=next(x for x in jobs.list() if x['id']==j['id'])
        assert record['status']=='completed',record
        records.append(record)
    after=store.get(pid)
    for old,new in zip(before['tracks'],after['tracks'],strict=True):
        for key in ('caption','sections','reviewed','metadata_revision','metadata_history'):
            assert old.get(key)==new.get(key),(old['name'],key)
    report={'project_id':pid,'packaged':True,'tracks':len(after['tracks']),
            'manual_metadata_preserved':True,'jobs':records}
    atomic_json(root/'metadata-packaged-validation.json',report)
    print(json.dumps({'tracks':len(after['tracks']),'runs':[{'seconds':j['elapsed_seconds'],'peak_rss_gb':j['peak_rss_gb']} for j in records]}))
finally:jobs.close()
