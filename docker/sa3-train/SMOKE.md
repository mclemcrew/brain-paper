# SA3 LoRA smoke test on the EC2 GPU box (Phase 2, step 2)

The goal is to show, on a g6e.xlarge (1x L40S 48 GB, 4 vCPU), that the image builds, that
flash-attn really runs, that 300 LoRA steps train without errors with a loss that does not
blow up, that demos render, and that the adapter loads in `stable_audio_3` inference
(including inpainting). Run every command from the repo root unless it says otherwise.

## 0. Box and access

```bash
# on the Mac
INSTANCE_PROFILE=<role with ECR/S3/SSM read> infra/launch_gpu_box.sh   # Deep Learning Base OSS Nvidia AMI, Docker + NVIDIA toolkit
IP=$(cat infra/.gpu_box_ip)
```

You need HF access to `stabilityai/stable-audio-3-medium-base`, `stabilityai/stable-audio-3-medium`
and `google/t5gemma-b-b-ul2` with the account behind SSM `/uaudio/hf_token` (Phase 0, item 1).

`launch_gpu_box.sh` sets `HttpTokens=required` and keeps the default IMDS hop limit of 1. A
container on the default bridge network then cannot reach the instance role. Run the
container with `--network host` whenever it needs AWS credentials (`s3_out`,
`hf_token_ssm_param`), or pass `HF_TOKEN` in from the host as shown below.

## 1. Smoke data (arm B captions, 32 clips, cropped to the 47 s window)

Until `ravi/captions/make_arms.py` exists, build a small arm-B-style directory on the Mac
from the Phase 1 outputs. Every WAV gets a sibling `.txt`, and every clip is cropped to the
trainer's window of exactly 2,072,576 samples (46.997 s), so upstream never random-crops
(`long_clip_policy: error` in `smoke.yaml` checks this).

Caption files hold fields separated by `␞` (U+241E, `caption_aug.field_sep`), the trigger
`rvkr` first: `rvkr␞{human caption}␞{genre tag}`. Augmentation shuffles and drops whole
fields only, so commas inside the human caption are kept. The model always sees the fields
joined with `", "` (`join_sep`), including in the unaugmented demos.

```bash
.venv/bin/python - <<'EOF'
import json
from pathlib import Path

import pandas as pd
import soundfile as sf

FS = "\u241e"                                       # caption_aug.field_sep
WINDOW = (int(47 * 44100) // 4096) * 4096          # train_lora.py:105 -> 2072576
m = pd.read_parquet("manifests/tracks.parquet").set_index("track_id")
train = json.load(open("manifests/splits.json"))["train"]
out = Path("prepared/smoke_B"); out.mkdir(parents=True, exist_ok=True)
n = 0
for tid in train:
    r = m.loc[tid]
    src = Path("prepared/44100") / f"{tid}.wav"
    if (r.caption_is_junk or not isinstance(r.human_caption, str)
            or not isinstance(r.human_genre_tag, str) or not src.exists()):
        continue
    audio, sr = sf.read(src, frames=WINDOW, dtype="float32", always_2d=True)
    assert sr == 44100
    sf.write(out / src.name, audio, sr, subtype="FLOAT")
    fields = ["rvkr", " ".join(r.human_caption.split()), r.human_genre_tag.strip()]
    (out / src.name).with_suffix(".txt").write_text(FS.join(fields), encoding="utf-8")
    n += 1
    if n == 32:
        break
print(n, "clips in", out)
EOF
rsync -a --exclude prepared --exclude .venv --exclude node_modules ./ ubuntu@$IP:~/brain-paper/
rsync -a prepared/smoke_B/ ubuntu@$IP:~/ravi/data/B_smoke/
ssh -i ~/.ssh/fxjepa-oct2026.pem ubuntu@$IP
```

`smoke.yaml` protects field 1 (the human caption) from being dropped
(`non_droppable_fields: [1]`), so `p_drop_field` can only drop the genre tag.

## 2. Build (on the box)

```bash
cd ~/brain-paper
PUSH=0 PROFILE= docker/sa3-train/build_and_push.sh | tee ~/build.log
IMG=$(tail -1 ~/build.log)           # 297416720456.dkr.ecr.us-east-1.amazonaws.com/ravi-sa3-train:<sha>-sa3-77e0398c
```

The build log should end its sanity step with
`python 3.10.x | torch 2.7.1+cu126 cuda 12.6 cxx11abi ... | flash-attn 2.6.3 | lightning 2.5.5`.

## 3. GPU + flash-attn kernel check

```bash
docker run --rm -i --gpus all --entrypoint python "$IMG" - <<'EOF'
import torch, flash_attn
from flash_attn import flash_attn_func, flash_attn_varlen_func
q = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
o = flash_attn_func(q, q, q)
ref = torch.nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, q, q))).transpose(1, 2)
print(torch.cuda.get_device_name(0), "flash-attn", flash_attn.__version__, "max|diff|", (o - ref).abs().max().item())
EOF
```

Expected: `NVIDIA L40S flash-attn 2.6.3 max|diff| <about 1e-2>`. An `undefined symbol` error
means the wheel does not match torch's ABI. In that case rebuild with
`FLASH_ATTN_WHEEL= MAX_JOBS=4 PUSH=0 PROFILE= docker/sa3-train/build_and_push.sh`.

## 4. Dry run (no GPU work; validates data and prints the exact train_lora.py argv)

```bash
docker run --rm \
  -v ~/ravi/data/B_smoke:/data/train:ro \
  -v ~/brain-paper/docker/sa3-train/smoke.yaml:/config/smoke.yaml:ro \
  "$IMG" --config /config/smoke.yaml --dry-run
```

Expected: `[ravi] data: {"sample_size": 2072576, ..., "n_audio": 32, "n_missing_txt": 0,
"n_bad_trigger": 0, "n_longer_than_window": 0, ...}`, then `"identity": {"prefix":
"B_smoke_s42_h<hash6>", ...}`, `"resume": "none"` and an argv containing
`--model medium-base ... --rank 16 --adapter_type dora-rows ... --steps 300 ... --duration 47.0
... --checkpoint_every 100 ... --exclude seconds_total`. Every checkpoint of this run is named
after that prefix; the hash covers model, rank, alpha, adapter type, lr, steps, duration,
include/exclude, data dir name and the caption_aug block, so changing any of them starts a
new identity instead of resuming the old one.

## 5. 300-step run

```bash
export HF_TOKEN=$(aws ssm get-parameter --region us-east-1 --name /uaudio/hf_token \
  --with-decryption --query Parameter.Value --output text)
mkdir -p ~/ravi/hf_home ~/ravi/smoke/{checkpoints,model,output,work}
docker run --rm --gpus all --shm-size 16g --network host \
  -e HF_TOKEN \
  -v ~/ravi/data/B_smoke:/data/train:ro \
  -v ~/ravi/hf_home:/opt/hf_home \
  -v ~/ravi/smoke/checkpoints:/opt/ml/checkpoints \
  -v ~/ravi/smoke/model:/opt/ml/model \
  -v ~/ravi/smoke/output:/opt/ml/output \
  -v ~/ravi/smoke/work:/opt/ml/ravi_work \
  -v ~/brain-paper/docker/sa3-train/smoke.yaml:/config/smoke.yaml:ro \
  "$IMG" --config /config/smoke.yaml 2>&1 | tee ~/ravi/smoke/console.log
```

Stop a run with `docker stop -t 60 <container>`, not the default 10 s: the wrapper sends the
trainer SIGTERM and waits up to 30 s before SIGKILL, then writes `run_meta.json` with
`status: interrupted`.

`--shm-size` is needed because the 3 DataLoader workers pass 47 s stereo clips through
shared memory, and Docker's 64 MB default is too small for that. The first run also
downloads medium-base and T5Gemma into `~/ravi/hf_home`.

### Expected console lines

| Line | Source |
|---|---|
| `[ravi] env: {... "gpu": "NVIDIA L40S", "flash_attn_import": "ok", ...}` | wrapper preflight |
| `[ravi] caption augmentation installed: {..., "field_sep": "\u241e", ...}` | `ravi/train/_launch_train_lora.py` |
| `Found 32 files` | `stable_audio_3/data/dataset.py:230` |
| `LoRA config: rank=16, alpha=16, adapter_type=dora-rows` and `  exclude: ['seconds_total']` | `training/diffusion.py:93-97` |
| `lora layers: <N>` | `training/diffusion.py:117` |
| `Demo sample 0..3: prompt=rvkr, ... seconds_total=47` (clean captions, fields joined with `, `) | `train_lora.py:240-244` |
| `[ravi] checkpoint step 100/200/300: /opt/ml/checkpoints/B_smoke_s42_h<hash6>_step000{100,200,300}.safetensors` | wrapper |
| `[ravi] trainer exited with code 0` | wrapper |

These must not appear: `flash_attn not installed` (`models/transformer.py:26`),
`Couldn't load file` (`data/dataset.py:314`, a clip silently replaced by another) and the
field separator `␞` in any prompt (it must always be rendered as `, `):

```bash
grep -cE "flash_attn not installed|Couldn't load file" ~/ravi/smoke/console.log   # expect 0
grep -c "prompt=.*$(printf '\xe2\x90\x9e')" ~/ravi/smoke/console.log            # expect 0
```

### Expected files

```
~/ravi/smoke/checkpoints/  B_smoke_s42_h<hash6>_step000{100,200,300}.safetensors   (fp16, for inference)
                           B_smoke_s42_h<hash6>_step000{100,200,300}.ckpt          (fp32, for resume)
                           B_smoke_s42_h<hash6>_run_meta.json
~/ravi/smoke/model/        adapter.safetensors (= step 300)  run_meta.json
~/ravi/smoke/output/data/  train.log  metrics_from_000000.csv  run_meta.json
~/ravi/smoke/output/data/demos/  demo_step000001_cfg{2,4,7}.wav  demo_step000101_cfg{2,4,7}.wav
                                 demo_step000201_cfg{2,4,7}.wav
```

Demos are rendered at global steps 1, 101 and 201 (`diffusion.py:899-900`), not at 300.
Each WAV holds the 4 demo clips back to back. These are inpaint-callback demos with
randomly drawn mask types (mostly full generation). The step-1 demo is effectively the
base model.

### Pass checks

```bash
python3 - <<'EOF'
import json
m = json.load(open("/home/ubuntu/ravi/smoke/output/data/run_meta.json"))
c = [r["train/loss"] for r in m["loss_curve"]]
k = max(1, len(c) // 3)
print(m["status"], m["sa3_commit"], m["env"]["gpu"], m["env"]["flash_attn_import"])
print("points", len(c), "first third", sum(c[:k]) / k, "last third", sum(c[-k:]) / k)
print("argv", " ".join(m["train_lora_argv"]))
EOF
docker run --rm -v ~/ravi/smoke/model:/m --entrypoint python "$IMG" -c "
import json; from safetensors import safe_open
f = safe_open('/m/adapter.safetensors', 'pt'); keys = list(f.keys())
print(len(keys), 'tensors;', json.loads(f.metadata()['lora_config']))
print('seconds_total keys:', [k for k in keys if 'seconds_total' in k])"
```

A run passes when:

- `status` is `completed` and `sa3_commit` is `77e0398c…`.
- There are 30 loss points (every 10 steps), all finite, and the last-third mean is not above
  the first-third mean. Flow-matching loss is noisy, and the adapter starts from the base
  model's own behaviour, so expect a small decrease, not a large one.
- `lora_config` shows `rank 16`, `adapter_type dora-rows`, `exclude ['seconds_total']`, and
  `seconds_total keys: []`. The metadata also carries `ravi_arm`, `ravi_seed`, `ravi_step`
  and `ravi_cfg_hash`.
- You have listened to the demos: step 201 should not be noise or silence.

## 6. Adapter loads in inference (post-trained `medium`, which is the serving target, and `medium-base`)

```bash
PROMPT="$(cat "$(ls ~/ravi/data/B_smoke/*.txt | head -1)")"
SRC="$(ls ~/ravi/data/B_smoke/*.wav | head -1)"
RUN=(docker run --rm --gpus all --network host -e HF_TOKEN -v ~/ravi/hf_home:/opt/hf_home
     -v ~/ravi/smoke:/smoke -v ~/ravi/data/B_smoke:/data:ro --entrypoint stable-audio "$IMG")
"${RUN[@]}" --model medium --lora-ckpt-path /smoke/model/adapter.safetensors -p "$PROMPT" \
    --duration 30 --seed 1 -o /smoke/gen_medium_lora.wav
"${RUN[@]}" --model medium --lora-ckpt-path /smoke/model/adapter.safetensors --lora-strength 0 \
    -p "$PROMPT" --duration 30 --seed 1 -o /smoke/gen_medium_lora0.wav
"${RUN[@]}" --model medium-base --lora-ckpt-path /smoke/model/adapter.safetensors -p "$PROMPT" \
    --duration 30 --steps 50 --cfg-scale 7 --seed 1 -o /smoke/gen_base_lora.wav
# inpainting with the adapter: regenerate 15-25 s of a training clip
"${RUN[@]}" --model medium --lora-ckpt-path /smoke/model/adapter.safetensors -p "$PROMPT" \
    --inpaint-audio "/data/$(basename "$SRC")" --inpaint-start 15 --inpaint-end 25 \
    --duration 46.9 --seed 1 -o /smoke/inpaint_medium_lora.wav
```

Expected: each command prints `Loading LoRA 0 from /smoke/model/adapter.safetensors` and
`Saved: /smoke/...wav`. The strength-0 file should differ from the strength-1 file, and
outside 15–25 s the inpaint output should match the source apart from VAE round-trip error.
This is only a load-and-run check. The inpainting go/no-go is Tier 0 (Phase 2.3).

## 7. Optional: resume path

Resume is off by default outside SageMaker (`resume: none`). To exercise it, start the
step-5 command again with fresh dirs, stop it after the step-200 checkpoint line, then rerun
it with `--set resume=auto`:

```bash
docker stop -t 60 <container>      # after "[ravi] checkpoint step 200: ..."
# same docker run as in step 5, plus:  --set resume=auto
```

Expected: the first run's `run_meta.json` has `status: interrupted`; the second has
`resume: {"completed_steps": 200, "action": "train", ...}`, a child argv with
`--steps 100 --seed 242 --lora_checkpoint /opt/ml/checkpoints/B_smoke_s42_h<hash6>_step000200.ckpt`
(the fp32 `.ckpt`, not the fp16 `.safetensors`), and a new `..._step000300.safetensors`. The
resume is weights-only: AdamW state is not restored, because upstream does not save it.

Two guards to check while you are at it:

- Rerunning with `--set resume=auto` once step 300 exists fails with "already reached
  steps=300. Set resume=publish ...". `--set resume=publish` copies it to
  `model/adapter.safetensors` without training.
- `--set resume=auto --set seed=43` does not pick up the seed-42 checkpoints: it is a new
  identity (`B_smoke_s43_h<hash6>`) and trains from step 0.

## 8. Push

```bash
PROFILE= docker/sa3-train/build_and_push.sh   # needs ecr:* on the instance role; or run on the Mac with PROFILE=dev-sso
```
