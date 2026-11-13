"""Controlled ACE input-parity render; never replaces a study artifact."""
from pathlib import Path
import argparse
import gc
import json
import os
import sys
import tempfile
import time
import fcntl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravi.local import ace_backend
from ravi.local.store import atomic_json, digest
from ravi.local.worker import offline, write_render

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--spec', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--conditioning', choices=['reference', 'padding-only'], default='reference')
args = parser.parse_args()
if args.output.exists(): raise ValueError('Refusing to replace a diagnostic render')
args.output.mkdir(parents=True)
lock = open(Path(tempfile.gettempdir()) / f'ravi-studio-metal-{os.getuid()}.lock', 'a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
offline()
spec = json.loads(args.spec.read_text())
started = time.time()
report = {'status':'running', 'source_spec':str(args.spec.resolve()), 'source_spec_sha256':digest(args.spec),
          'purpose':'Compare reference-handler conditioning with the existing study render at unchanged weights, prompt, seed and sampler',
          'started':started, 'changes':['official lyric language/header formatting','official variable-length tokenization and boolean masks','official no-reference silence latents instead of one zero frame']}
if args.conditioning == 'padding-only':
    report['changes'] = ['remove masked encoder positions before decoder; preserve original lyrics and zero reference']
atomic_json(args.output/'diagnostic.json', report)
try:
    torch, model_dir = ace_backend.setup(spec)
    from acestep.training_v2.model_loader import load_text_encoder, load_silence_latent, load_vae
    from acestep.core.generation.handler.prompt_utils import PromptMixin
    from acestep.core.generation.handler.metadata_utils import MetadataMixin
    from acestep.core.generation.handler.conditioning_text import ConditioningTextMixin
    from acestep.core.generation.handler.conditioning_embed import ConditioningEmbedMixin
    from acestep.constants import DEFAULT_DIT_INSTRUCTION
    from peft import PeftModel

    class ReferenceInputs(PromptMixin, MetadataMixin, ConditioningTextMixin, ConditioningEmbedMixin):
        pass

    h = ReferenceInputs()
    h.text_tokenizer, h.text_encoder = load_text_encoder(model_dir, 'mps', 'fp32')
    h.device, h.dtype = 'mps', torch.float32
    prompt = ace_backend.effective_prompt(spec)
    values = h._prepare_text_conditioning_inputs(1, [DEFAULT_DIT_INSTRUCTION], [prompt],
        ['[Instrumental]'], h._parse_metas([{'duration':spec['seconds']}]), ['en'], 1.)
    text_inputs, text_ids, mask, lyric_ids, lyric_mask, _, _ = values
    with torch.inference_mode():
        text = h.infer_text_embeddings(text_ids.to('mps')).to(torch.float32)
        lyrics = h.infer_lyric_embeddings(lyric_ids.to('mps')).to(torch.float32)
        if args.conditioning == 'padding-only':
            from acestep.training_v2.preprocess_prompt import build_simple_prompt
            from acestep.training.dataset_builder_modules.preprocess_text import encode_text
            from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics
            text, mask = encode_text(h.text_encoder, h.text_tokenizer, build_simple_prompt({'caption':prompt, 'duration':spec['seconds']}), 'mps', torch.float32)
            lyrics, lyric_mask = encode_lyrics(h.text_encoder, h.text_tokenizer, '[Instrumental]', 'mps', torch.float32)
    report.update(text_inputs=text_inputs, text_shape=list(text.shape), lyric_shape=list(lyrics.shape),
        prompt=prompt, seed=spec['seed'], seconds=spec['seconds'], steps=50, cfg=7., shift=1.,
        adapter_path=spec.get('adapter_path'), dtype='fp32')
    atomic_json(args.output/'diagnostic.json', report)
    del h, values, text_ids, lyric_ids
    gc.collect(); torch.mps.empty_cache()
    mask, lyric_mask = mask.to('mps'), lyric_mask.to('mps')
    model = ace_backend.load_model(model_dir)
    # load_model installs the shared mask-compaction guard before any PEFT wrap.
    if spec.get('adapter_path'):
        model.decoder = PeftModel.from_pretrained(model.decoder, str(Path(spec['adapter_path']).parent)).to('mps')
    model.eval()
    silence = load_silence_latent(model_dir, 'mps', 'fp32', variant='xl_base')
    if silence.ndim == 2: silence = silence.unsqueeze(0)
    frames = round(spec['seconds']*25)
    with torch.inference_mode():
        output = model.generate_audio(text, mask, lyrics, lyric_mask,
            silence[:, :750, :] if args.conditioning == 'reference' else torch.zeros(1,1,64,device='mps'), torch.zeros(1,device='mps',dtype=torch.long),
            silence[:,:frames,:], torch.ones(1,frames,64,device='mps'), torch.zeros(1,device='mps',dtype=torch.long),
            silence_latent=silence, seed=spec['seed'], infer_steps=50, diffusion_guidance_scale=7., shift=1.)
        latent = output['target_latents'].cpu()
    torch.save(latent, args.output/'latent.pt')
    del model, output, text, lyrics, mask, lyric_mask, silence
    gc.collect(); torch.mps.empty_cache()
    vae = load_vae(model_dir, 'mps', 'fp32')
    with torch.inference_mode(): audio = vae.decode(latent.transpose(1,2).to('mps')).sample[0].cpu().numpy()
    write_render(args.output/'render.wav', audio[:, :round(spec['seconds']*48000)],48000)
    report.update(status='completed', audio_sha256=digest(args.output/'render.wav'), elapsed_seconds=time.time()-started)
except BaseException as exc:
    report.update(status='failed', error=str(exc))
    raise
finally:
    atomic_json(args.output/'diagnostic.json', report)
