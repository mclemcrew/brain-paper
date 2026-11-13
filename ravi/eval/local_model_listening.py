"""Private provenance and an identity-free, portable paired listening package."""
from __future__ import annotations

import hashlib
import html
import json
import random
import secrets
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from ravi.local.store import atomic_json, digest

# Packaging holds only one audio pair in memory; model downloads retain their
# separate 10 GiB reserve. Keep 5 GiB free while publishing local audio files.
LISTENING_RESERVE_BYTES = 5 * 2**30


def validate_rows(rows):
    groups = {}
    for row in rows:
        key = (row["model"], row["prompt_id"], row["seed"])
        if row["condition"] not in ("original", "adapted"):
            raise ValueError("Final listening requires original/adapted pairs")
        conditions = groups.setdefault(key, {})
        if row["condition"] in conditions: raise ValueError("Duplicate listening condition")
        conditions[row["condition"]] = row
    if not groups: raise ValueError("No listening renders")
    for group in groups.values():
        if set(group) != {"original", "adapted"}: raise ValueError("Incomplete pair")
        a, b = group["original"], group["adapted"]
        for field in ("prompt", "family", "seconds", "effective_prompt", "inference_settings"):
            if a[field] != b[field]: raise ValueError(f"Pair differs in {field}")
    return groups


def build_package(rows, destination: Path, private_key: Path, study_id: str, reuse_audio=None):
    """Publish only a complete package; failed normalization leaves no partial UI."""
    import shutil
    if destination.exists() or private_key.exists(): raise ValueError("Refusing to replace a listening package or answer key")
    if private_key.resolve().is_relative_to(destination.resolve()): raise ValueError("Answer key must remain outside the participant package")
    sizes = [Path(r["path"]).stat().st_size for r in rows]
    reuse_audio = reuse_audio or {}
    for sha, path in reuse_audio.items():
        if digest(path) != sha: raise ValueError("Reusable listening audio changed")
    required = max(sizes, default=0) if reuse_audio else sum(sizes)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < required + LISTENING_RESERVE_BYTES:
        raise ValueError("Insufficient listening-package space while retaining 5 GiB free")
    temporary = destination.with_name("."+destination.name+"-"+secrets.token_hex(6))
    temporary_key = private_key.with_name("."+private_key.name+"-"+secrets.token_hex(6))
    try:
        result = _build_package(rows, temporary, temporary_key, study_id, reuse_audio)
        temporary.rename(destination)
        temporary_key.rename(private_key)
        return result
    finally:
        if temporary.exists(): shutil.rmtree(temporary)
        if temporary_key.exists(): temporary_key.unlink()


def _build_package(rows, destination: Path, private_key: Path, study_id: str, reuse_audio=None):
    groups = validate_rows(rows)
    if destination.exists() or private_key.exists():
        raise ValueError("Refusing to replace a listening package or answer key")
    if private_key.resolve().is_relative_to(destination.resolve()):
        raise ValueError("The answer key must remain outside the participant package")
    destination.mkdir(parents=True)
    random_seed = secrets.randbits(128)
    rng = random.Random(random_seed)
    ordered = list(groups.items())
    rng.shuffle(ordered)
    flips = [bool(i % 2) for i in range(len(ordered))]
    rng.shuffle(flips)
    package_id = secrets.token_hex(12)
    cards, key_rows, public = [], {}, []
    identical_playbacks = dict(reuse_audio or {})
    for i, ((model, prompt_id, seed), conditions) in enumerate(ordered):
        pair_id = f"pair-{i+1:03d}"
        order = [conditions["original"], conditions["adapted"]]
        if flips[i]: order.reverse()
        audio = []
        for row in order:
            path = Path(row["path"])
            y, sr = sf.read(path, dtype="float32", always_2d=True)
            if y.shape[1] != 2 or abs(len(y)/sr-row["seconds"]) > 1/sr:
                raise ValueError("Render must be stereo and match requested duration")
            if not np.isfinite(y).all() or float(np.max(np.abs(y))) < 1e-5:
                raise ValueError("Invalid or silent listening render")
            loudness = float(pyln.Meter(sr).integrated_loudness(y))
            if not np.isfinite(loudness): raise ValueError("Nonfinite loudness")
            audio.append((row, y, sr, loudness, float(np.max(np.abs(y)))))
        target = min([-18.] + [lu + 20*np.log10(.95/peak) for _, _, _, lu, peak in audio])
        players, pair_key = [], {}
        for label, (row, y, sr, lu, peak) in zip(("A", "B"), audio):
            name = f"{pair_id}-{label}.wav"
            gain = float(10**((target-lu)/20))
            matched = y*gain
            import shutil
            if shutil.disk_usage(destination).free < matched.nbytes + 4096 + LISTENING_RESERVE_BYTES:
                raise ValueError("Listening package would consume the 5 GiB reserve")
            sf.write(destination/name, matched, sr, subtype="FLOAT")
            playback_hash = digest(destination/name)
            if playback_hash in identical_playbacks:
                # Reused original controls often have identical matched audio.
                # Hard links retain generic filenames without duplicate storage.
                import os
                (destination/name).unlink()
                try: os.link(identical_playbacks[playback_hash], destination/name)
                except OSError:
                    import shutil
                    shutil.copyfile(identical_playbacks[playback_hash], destination/name)
            else: identical_playbacks[playback_hash] = destination/name
            actual = float(pyln.Meter(sr).integrated_loudness(matched))
            if abs(actual-target) > .1 or float(np.max(np.abs(matched))) > .951:
                raise ValueError("Playback normalization failed")
            pair_key[label] = {**row, "source_sha256": digest(Path(row["path"])),
                               "playback_sha256": digest(destination/name), "gain_db": target-lu,
                               "playback_lufs": actual, "filename": name}
            rating = "".join(f'<option value="{n}">{n}</option>' for n in range(1,6))
            players.append(f'''<section class="sample"><h3>Sample {label}</h3>
<audio controls preload="none" aria-label="{pair_id} sample {label}" src="{name}"></audio>
<p><a href="{name}" download="{name}">Export sample {label}</a></p>
<label>Usefulness as a sketch (1 low, 5 high)<select data-pair="{pair_id}" data-sample="{label}" data-field="usefulness"><option value="">Not rated</option>{rating}</select></label>
<label>Fit to the direction (1 low, 5 high)<select data-pair="{pair_id}" data-sample="{label}" data-field="prompt_fit"><option value="">Not rated</option>{rating}</select></label>
<label>Audible defects (leave blank if none)<textarea data-pair="{pair_id}" data-sample="{label}" data-field="defects" placeholder="For example: unstable pulse, distortion, stereo problems, ending"></textarea></label></section>''')
        prompt = order[0]["prompt"]
        cards.append(f'''<article id="{pair_id}"><p class="muted">Pair {i+1} of {len(ordered)} · Session {i//8+1}</p>
<h2>{html.escape(prompt)}</h2><div class="samples">{''.join(players)}</div>
<label>Which would you keep as a musical sketch?<select data-pair="{pair_id}" data-field="keep"><option value="">Not answered</option><option value="A">A</option><option value="B">B</option><option value="equal">Both equally</option><option value="neither">Neither</option></select></label>
<label>Comments<textarea data-pair="{pair_id}" data-field="comments"></textarea></label></article>''')
        key_rows[pair_id] = pair_key
        public.append({"id": pair_id, "prompt": prompt})
    data = {"study_id": study_id, "package_id": package_id, "pairs": public}
    payload = json.dumps(data).replace("<", "\\u003c")
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Musical sketch listening</title>
<style>body{max-width:960px;margin:2rem auto;padding:0 1rem;font:17px/1.5 system-ui,sans-serif;background:#fafaf8;color:#222}h1{font-size:2rem}h2{font-size:1.2rem;font-weight:550}h3{font-size:1rem}article{padding:1.5rem 0;border-top:1px solid #ccc}.samples{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}label{display:block;margin:1rem 0}audio,textarea{width:100%}textarea{min-height:70px;box-sizing:border-box}select,textarea,button{font:inherit}select{display:block;max-width:100%;padding:.3rem}button{padding:.6rem;margin:.3rem 0}a{color:#23576b}.muted{color:#555}header{position:sticky;top:0;background:#fafaf8;padding:.5rem 0;border-bottom:1px solid #ccc;z-index:1}@media(max-width:620px){.samples{grid-template-columns:1fr}}:focus-visible{outline:3px solid #23576b;outline-offset:3px}</style></head><body>
<h1>Musical sketches</h1><p>Listen for something you would keep and develop. Compare A and B using the direction above each pair. “Both equally” and “Neither” are valid answers. Labels change independently between pairs.</p>
<p>Take a break after each eight-pair session. Responses are saved in this browser when available; download them before closing or changing computers. You can export any sample.</p>
<header><span id="progress" role="status"></span><br><button id="download">Download responses</button> <label>Restore saved responses<input id="restore" type="file" accept="application/json,.json"></label><span id="storage" role="status"></span></header>'''+"".join(cards)+f'<script type="application/json" id="study">{payload}</script>'+'''
<script>
const study=JSON.parse(document.getElementById('study').textContent), key='music-listening-'+study.package_id;
let answers={}; const fields=[...document.querySelectorAll('[data-pair]')];
function paint(){for(const el of fields){const a=answers[el.dataset.pair]||{};el.value=(el.dataset.sample?(a[el.dataset.sample]||{})[el.dataset.field]:a[el.dataset.field])??'';}progress();}
function progress(){const n=study.pairs.filter(p=>['A','B','equal','neither'].includes(answers[p.id]?.keep)).length;document.getElementById('progress').textContent=n+' of '+study.pairs.length+' preferences answered';}
function save(){try{localStorage.setItem(key,JSON.stringify(answers));document.getElementById('storage').textContent='Saved in this browser';}catch{document.getElementById('storage').textContent='Browser storage unavailable. Download responses to keep them.';}progress();}
try{answers=JSON.parse(localStorage.getItem(key)||'{}');}catch{answers={};}paint();
for(const el of fields)el.addEventListener('input',()=>{const a=answers[el.dataset.pair]??={};const target=el.dataset.sample?(a[el.dataset.sample]??={}):a;target[el.dataset.field]=el.value;save();});
document.getElementById('download').onclick=()=>{const body={schema:1,study_id:study.study_id,package_id:study.package_id,date:new Date().toISOString(),answers};const url=URL.createObjectURL(new Blob([JSON.stringify(body,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='musical-sketch-responses-'+study.package_id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
document.getElementById('restore').onchange=async e=>{try{const d=JSON.parse(await e.target.files[0].text());if(d.package_id!==study.package_id||d.study_id!==study.study_id||!d.answers||typeof d.answers!=='object')throw Error('Responses belong to a different listening package.');answers=d.answers;paint();save();}catch(err){document.getElementById('storage').textContent=err.message;}};
</script></body></html>'''
    (destination / "index.html").write_text(page)
    atomic_json(destination / "study.json", data)
    atomic_json(private_key, {"schema": 1, "study_id": study_id, "package_id": package_id,
                              "shuffle_seed": random_seed, "pairs": key_rows})
    return {"pairs": len(groups), "clips": len(rows), "package_id": package_id}


def score_responses(response, key):
    if response.get("package_id") != key["package_id"] or response.get("study_id") != key["study_id"]:
        raise ValueError("Responses do not belong to this package")
    if not isinstance(response.get("answers", {}), dict): raise ValueError("Answers must be an object")
    if set(response.get("answers", {})) - set(key["pairs"]): raise ValueError("Unknown pair in responses")
    families, counts = {}, {}
    for pair_id in key["pairs"]:
        answer = response.get("answers", {}).get(pair_id, {})
        if not isinstance(answer, dict): raise ValueError("Each answer must be an object")
        pair = key["pairs"][pair_id]
        keep = answer.get("keep")
        if keep not in (None, "", "A", "B", "equal", "neither"): raise ValueError("Invalid preference")
        model, family = pair["A"]["model"], pair["A"]["family"]
        by_model = counts.setdefault(model, {"adapted": 0, "original": 0, "equal": 0, "neither": 0, "unanswered": 0})
        winner = pair[keep]["condition"] if keep in ("A", "B") else keep or "unanswered"
        by_model[winner] += 1
        row = families.setdefault((model, family), {"preferences": [], "usefulness_deltas": [], "prompt_fit_deltas": []})
        if winner != "unanswered": row["preferences"].append({"adapted": 1, "original": -1, "equal": 0, "neither": 0}[winner])
        for field in ("usefulness", "prompt_fit"):
            values = {}
            for label in ("A", "B"):
                if not isinstance(answer.get(label, {}), dict): raise ValueError("Sample ratings must be objects")
                value = answer.get(label, {}).get(field)
                if value not in (None, ""):
                    if str(value) not in {str(n) for n in range(1,6)}: raise ValueError("Ratings must be integers from 1 to 5")
                    values[pair[label]["condition"]] = int(value)
            if set(values) == {"adapted", "original"}:
                row[field+"_deltas"].append(values["adapted"]-values["original"])
    units = [{"model": model, "family": family, **{name: float(np.mean(v)) if v else None for name,v in values.items()}}
             for (model, family), values in sorted(families.items())]
    return {"study_id": key["study_id"], "package_id": key["package_id"], "counts": counts,
            "family_results": units, "expected_pairs": len(key["pairs"]),
            "missing_pair_ids": sorted(set(key["pairs"])-set(response.get("answers", {}))),
            "interpretation": "Descriptive single-listener results; repeated seeds are averaged within family. No population inference."}
