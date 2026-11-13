"""Score blind listening answers against the withheld key.

Works for both pages built on 2026-11-06:
  listening-caption-source-*: per block keys <cid>.closest, <cid>.caption (A/B/C/none), <cid>.unusable.<L>
  listening-regen-*:          per block keys <cid>.fits (A/B/none), <cid>.splice (A/B/both/neither), <cid>.usable.<L>
Usage: score_blind_listening.py <page_dir> [--out <json>]   (reads every listening-notes-*.json in page_dir)
"""
from pathlib import Path
import argparse, collections, json, re

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('page_dir', type=Path)
ap.add_argument('--out', type=Path)
a = ap.parse_args()
d = a.page_dir.resolve()
key = json.loads((d / 'answer-key.json').read_text())
clips = key.get('clips', key)                      # caption-source nests under "clips"
cond = {k: v['condition'] for k, v in clips.items()}   # "<cid>_<L>" -> condition
notes = sorted(d.glob('listening-notes-*.json'))
if not notes: raise SystemExit('no listening-notes-*.json in ' + str(d))
conditions = sorted(set(cond.values()))
blocks = sorted({k.split('_')[0] for k in cond})
result = {'page': d.name, 'n_blocks': len(blocks), 'conditions': conditions, 'listeners': {}}
per_listener_choice = {}
for n in notes:
    ans = json.loads(n.read_text())['answers']
    who = (ans.get('listener') or n.stem.replace('listening-notes-', '')).strip()
    r = {'choice': {}, 'flags': collections.Counter(), 'splice': collections.Counter(), 'answered_blocks': 0, 'notes': {}}
    for q in ('closest', 'caption', 'fits'):
        c = collections.Counter()
        for b in blocks:
            v = ans.get(f'{b}.{q}')
            if v is None: continue
            c[cond[f'{b}_{v}'] if v in 'ABC' and f'{b}_{v}' in cond else 'none'] += 1
        if c: r['choice'][q] = dict(c)
    for b in blocks:
        if any(k.startswith(b + '.') and ans.get(k) not in (None, '', False) for k in ans): r['answered_blocks'] += 1
        for k, v in ans.items():
            m = re.match(rf'{b}\.(unusable|usable)\.([ABC])$', k)
            if m and v: r['flags'][f'{m.group(1)}:{cond[f"{b}_{m.group(2)}"]}'] += 1
        s = ans.get(f'{b}.splice')
        if s:
            if s in 'AB': r['splice'][cond[f'{b}_{s}']] += 1
            else: r['splice'][s] += 1
        if ans.get(f'{b}.notes'): r['notes'][b] = ans[f'{b}.notes']
    r['flags'] = dict(r['flags']); r['splice'] = dict(r['splice'])
    result['listeners'][who] = r
    per_listener_choice[who] = {q: {b: ans.get(f'{b}.{q}') for b in blocks} for q in ('closest', 'caption', 'fits')}
# agreement between the first two listeners, per question: same condition chosen in the same block
names = list(per_listener_choice)
if len(names) >= 2:
    x, y = per_listener_choice[names[0]], per_listener_choice[names[1]]
    agree = {}
    for q in ('closest', 'caption', 'fits'):
        both = [b for b in blocks if x[q][b] and y[q][b]]
        same = sum(1 for b in both if (cond.get(f'{b}_{x[q][b]}'), cond.get(f'{b}_{y[q][b]}')) == (cond.get(f'{b}_{x[q][b]}'), cond.get(f'{b}_{x[q][b]}')) and cond.get(f'{b}_{x[q][b]}') == cond.get(f'{b}_{y[q][b]}'))
        if both: agree[q] = {'both_answered': len(both), 'same_condition': same}
    result['agreement'] = {'listeners': names[:2], **agree}
out = a.out or (d / 'scores.json')
out.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
