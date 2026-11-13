"""Offline engineering checks, separate from Studio's validated MLX backend.

Run with .local-runtime/torch-env/bin/python. Outputs are local test artifacts,
not evidence of musical quality or of compatibility with an 8 GB machine.
"""
from pathlib import Path
import argparse
import gc
import json
import os
import sys
import time
import logging
import threading

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.local-studio/multimodel-test'
sys.path.insert(0, str(ROOT))
os.environ['HF_MODULES_CACHE'] = str(ROOT / '.local-runtime/hf-modules')
from ravi.local.worker import offline, write_render
from ravi.local.store import atomic_json


def ace(stage):
    sys.path.insert(0, str(ROOT / '.local-runtime/ACE-Step-1.5'))
    checkpoint = str(ROOT / '.local-runtime/models/ace-step')
    if stage == 'prepare':
        # Our inputs are already decoded FLOAT WAVs. Avoid TorchCodec/FFmpeg
        # dependency and retain their exact samples on macOS.
        import soundfile as sf
        import torch
        import torchaudio
        def load_wav(path, *args, **kwargs):
            if args or kwargs or Path(path).suffix != '.wav':
                raise ValueError('This benchmark loader accepts whole prepared WAVs only')
            y, sr = sf.read(path, dtype='float32', always_2d=True)
            return torch.from_numpy(y.T.copy()), sr
        torchaudio.load = load_wav
        expected = json.loads((OUT/'ace-dataset.json').read_text())['samples']
        existing = list((OUT/'ace-tensors-v2').glob('*.pt'))
        if existing:
            by_name = {s['filename']:s for s in expected}
            if len(existing) != len(expected):
                raise RuntimeError('Partial tensor cache: use a fresh output directory before retrying')
            for path in existing:
                data = torch.load(path, weights_only=True)
                meta = data['metadata']
                source = by_name[meta['filename']]
                if any(meta[k] != source[k] for k in ('caption','duration','lyrics','bpm')):
                    raise RuntimeError('Metadata changed: use a fresh tensor directory')
                if not all(torch.isfinite(v).all() for v in data.values() if isinstance(v, torch.Tensor)):
                    raise RuntimeError(f'Nonfinite cached tensors: {path}')
            print(f'Validated {len(existing)} existing caption-aligned tensor files', flush=True)
            return
        from acestep.training_v2.preprocess import preprocess_audio_files
        result = preprocess_audio_files(None, str(OUT / 'ace-tensors-v2'), checkpoint,
            variant='base', max_duration=15, dataset_json=str(OUT / 'ace-dataset.json'),
            device='mps', precision='fp32')
        atomic_json(OUT / 'ace-preparation.json', result)
        if result['failed'] or result['processed'] != 12:
            raise RuntimeError(f'Incomplete preprocessing: {result}')
    elif stage == 'train':
        from acestep.training_v2.cli.train_fixed import main
        sys.argv = ['train_fixed', '--plain', '--yes', '--checkpoint-dir', checkpoint,
            '--model-variant', 'base', '--device', 'mps', '--precision', 'fp32',
            '--dataset-dir', str(OUT / 'ace-tensors-v2'), '--output-dir', str(OUT / 'ace-adapter'),
            '--epochs', '1', '--batch-size', '1', '--gradient-accumulation', '1',
            '--rank', '8', '--alpha', '16', '--num-workers', '0', '--no-pin-memory',
            '--no-persistent-workers', '--prefetch-factor', '0', '--warmup-steps', '0',
            '--save-every', '1', '--log-every', '1', '--shift', '1']
        result = main()
        if result not in (None, 0):
            raise RuntimeError(f'ACE trainer exited {result}')
        if not list((OUT / 'ace-adapter').rglob('adapter_model.safetensors')):
            raise RuntimeError('No saved ACE adapter')
    else:
        import torch
        from peft import PeftModel
        from acestep.training_v2.model_loader import load_text_encoder, load_decoder_for_training, load_silence_latent, load_vae
        from acestep.training_v2.preprocess_prompt import build_simple_prompt
        from acestep.training.dataset_builder_modules.preprocess_text import encode_text
        from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics
        tokenizer, encoder = load_text_encoder(checkpoint, 'mps', 'fp32')
        meta = {'caption': json.loads((OUT/'heldout.json').read_text())[0]['caption'], 'duration':15}
        with torch.no_grad():
            text, mask = encode_text(encoder, tokenizer, build_simple_prompt(meta), 'mps', torch.float32)
            lyrics, lyrics_mask = encode_lyrics(encoder, tokenizer, '[Instrumental]', 'mps', torch.float32)
        del encoder, tokenizer
        gc.collect(); torch.mps.empty_cache()
        model = load_decoder_for_training(checkpoint, 'base', 'mps', 'fp32')
        silence = load_silence_latent(checkpoint, 'mps', 'fp32', variant='base')
        if silence.ndim == 2: silence = silence.unsqueeze(0)
        src = silence[:, :375, :]
        generated = []
        for name in ('ace-base', 'ace-trained'):
            if name == 'ace-trained':
                adapter = sorted((OUT/'ace-adapter').rglob('adapter_model.safetensors'))[-1].parent
                model.decoder = PeftModel.from_pretrained(model.decoder, str(adapter)).to('mps')
            model.eval()
            with torch.no_grad():
                result = model.generate_audio(text, mask, lyrics, lyrics_mask,
                    torch.zeros(1,1,64,device='mps'), torch.zeros(1,device='mps',dtype=torch.long),
                    src, torch.ones(1,375,64,device='mps'), torch.zeros(1,device='mps',dtype=torch.long),
                    silence_latent=silence, seed=42, infer_steps=50, diffusion_guidance_sale=7.)
            generated.append((name,result['target_latents'].cpu()))
        del model, text, lyrics, silence, src
        gc.collect(); torch.mps.empty_cache()
        vae = load_vae(checkpoint, 'mps', 'fp32')
        for name, latent in generated:
            with torch.no_grad(): audio = vae.decode(latent.transpose(1,2).to('mps')).sample[0]
            write_render(OUT/(name+'.wav'), audio.cpu().numpy(), 48000)


def sao(steps):
    import torch
    import numpy as np
    import soundfile as sf
    from diffusers import StableAudioPipeline, StableAudioDiTModel
    from diffusers.models.embeddings import get_1d_rotary_pos_embed
    from diffusers.schedulers import scheduling_cosine_dpmsolver_multistep as cosine
    from diffusers.schedulers.scheduling_dpmsolver_sde import BrownianTreeNoiseSampler
    class CpuBrownianNoise(BrownianTreeNoiseSampler):
        """Keep Brownian interval arithmetic off MPS and inside its bounds.

        The scheduler queries a final sigma of zero and float32 exponentiation
        can overshoot sigma_max. Noise is transferred back by the scheduler.
        """
        def __init__(self, x, sigma_min, sigma_max, seed=None):
            super().__init__(x.cpu(), 0., float(sigma_max)+.001, seed=seed)
        def __call__(self, a, b):
            return super().__call__(float(a), float(b))
    cosine.BrownianTreeNoiseSampler = CpuBrownianNoise
    torch.manual_seed(42)
    pipe = StableAudioPipeline.from_pretrained(
        str(ROOT / '.local-runtime/models/stable-audio-open'), local_files_only=True,
        torch_dtype=torch.float32).to('mps')
    prompt = json.loads((OUT / 'heldout.json').read_text())[0]['caption']
    def render(name):
        pipe.transformer.eval()
        audio = pipe(prompt, audio_end_in_s=15, num_inference_steps=50,
            generator=torch.Generator('cpu').manual_seed(42)).audios[0]
        write_render(OUT / (name + '.wav'), audio.cpu().numpy(), 44100)
    render('sao-base')
    for component in (pipe.vae, pipe.text_encoder, pipe.projection_model):
        component.requires_grad_(False)
    cached = []
    with torch.no_grad():
        for wav in sorted((OUT / 'audio').glob('*.wav')):
            meta = json.loads(wav.with_suffix('.json').read_text())
            y, sr = sf.read(wav, dtype='float32', always_2d=True)
            assert sr == 44100
            duration = len(y) / sr
            # Match the codec's downsampling factor; preserve the true duration condition.
            y = np.pad(y, ((0, (-len(y)) % 2048), (0, 0)))
            z = pipe.vae.encode(torch.from_numpy(y.T.copy())[None].to('mps')).latent_dist.sample()
            text = pipe.encode_prompt(meta['text'], 'mps', False)
            start, end = pipe.encode_duration(0, duration, 'mps', False, 1)
            cached.append((z.cpu(), torch.cat([text,start,end],1).cpu(), torch.cat([start,end],2).cpu()))
    for component in (pipe.vae, pipe.text_encoder, pipe.projection_model):
        component.to('cpu')
    gc.collect(); torch.mps.empty_cache()
    model = pipe.transformer
    model.train().requires_grad_(True)
    model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, foreach=False)
    losses = []
    for step in range(steps):
        z, text, duration = (x.to('mps') for x in cached[step % len(cached)])
        t = torch.rand(1, device='mps')
        alpha = torch.cos(t * torch.pi / 2)[:,None,None]
        sigma = torch.sin(t * torch.pi / 2)[:,None,None]
        noise = torch.randn_like(z)
        rotary = get_1d_rotary_pos_embed(pipe.rotary_embed_dim, z.shape[2]+1,
            use_real=True, repeat_interleave_real=False)
        prediction = model(alpha*z + sigma*noise, t, encoder_hidden_states=text,
            global_hidden_states=duration, rotary_embedding=rotary).sample
        loss = (prediction - (alpha*noise-sigma*z)).square().mean()
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite SAO loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        torch.mps.synchronize()
        losses.append({'step':step+1,'loss':loss.item(),'gradient_norm':norm.item()})
        print(json.dumps(losses[-1]), flush=True)
        atomic_json(OUT / 'sao-losses.json', losses)
    del optimizer, cached
    model.save_pretrained(OUT / 'sao-transformer')
    # Audition the checkpoint read back from disk, not only in-memory weights.
    pipe.transformer = None
    del model
    gc.collect(); torch.mps.empty_cache()
    pipe.transformer = StableAudioDiTModel.from_pretrained(OUT / 'sao-transformer', local_files_only=True)
    pipe.to('mps')
    render('sao-trained')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['ace-prepare', 'ace-train', 'ace-render', 'sao'])
    parser.add_argument('--steps', type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100:
        parser.error('Use 1–100 steps for this bounded engineering check')
    logging.basicConfig(level=logging.INFO)
    offline()
    import torch
    import psutil
    if not torch.backends.mps.is_available():
        raise RuntimeError('This benchmark requires Apple MPS')
    torch.manual_seed(42)
    started = time.monotonic()
    report = {'model':args.model, 'status':'running', 'steps_requested':args.steps,
              'device':'mps', 'precision':'float32', 'torch':torch.__version__,
              'purpose':'Engineering smoke test; musical quality not evaluated',
              'peak_mps_driver_gb':0, 'peak_mps_allocated_gb':0}
    atomic_json(OUT / (args.model+'-report.json'), report)
    stop = threading.Event()
    swap_start = psutil.swap_memory().used
    def sample_memory():
        while not stop.wait(.25):
            report['peak_mps_driver_gb'] = max(report['peak_mps_driver_gb'], torch.mps.driver_allocated_memory()/2**30)
            report['peak_mps_allocated_gb'] = max(report['peak_mps_allocated_gb'], torch.mps.current_allocated_memory()/2**30)
    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    try:
        if args.model.startswith('ace-'): ace(args.model.split('-')[1])
        else: sao(args.steps)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        stop.set(); monitor.join()
        import resource
        report.update(elapsed_seconds=time.monotonic()-started,
                      system_swap_growth_gb=max(0,psutil.swap_memory().used-swap_start)/2**30,
                      peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30)
        atomic_json(OUT / (args.model+'-report.json'), report)


if __name__ == '__main__': main()
