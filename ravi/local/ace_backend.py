"""ACE-Step XL with shared production conditioning and the pinned MPS trainer."""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys

from .store import atomic_json, digest
from .backends import recipe, effective_prompt
from .vocal_conditioning import lyrics_for_caption


ACE_LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


def setup(spec):
    from .compute_control import require_compute_unpaused
    require_compute_unpaused(spec["root"])
    config = spec["backend"]
    from .backends import verify_runtime
    verify_runtime(config)
    sys.path.insert(0, config["source_dir"])
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError("ACE-Step XL requires working Apple Metal; CPU fallback is not a validated training path")
    torch.manual_seed(spec["seed"])
    from acestep.training.path_safety import set_safe_root
    # Studio keeps datasets and jobs in sibling directories of this store.
    # Retain upstream path validation, scoped to this store rather than cwd.
    set_safe_root(str(Path(spec["root"]).resolve()))
    return torch, config["model_dir"]


def load_model(model_dir, variant="xl_base", device="mps", precision="fp32", *, encoder_only=False, decoder_only=False):
    """Stream only phase-required weights, avoiding a full CPU model copy."""
    import torch
    from transformers import AutoModel, AutoConfig
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from acestep.training_v2.model_loader import _resolve_model_dir
    if device != "mps" or precision != "fp32": raise ValueError("Only FP32 MPS is validated by this wrapper")
    gc.collect()
    torch.mps.empty_cache()
    path = _resolve_model_dir(model_dir, variant)
    config = AutoConfig.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModel.from_config(config, trust_remote_code=True, attn_implementation="sdpa")
    discard = ("decoder", "tokenizer", "detokenizer") if encoder_only else ("encoder", "tokenizer", "detokenizer") if decoder_only else ()
    for name in discard: delattr(model, name)
    expected = set(model.state_dict())
    state = {}
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as weights:
            for name in weights.keys():
                if name in expected:
                    state[name] = weights.get_tensor(name).to(device="mps", dtype=torch.float32)
    if set(state) != expected: raise ValueError("ACE checkpoint does not contain all required phase weights")
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.to("mps")  # Nonpersistent rotary buffers began on CPU, not meta.
    if hasattr(model, "decoder"):
        from .ace_conditioning import install_decoder_padding_guard
        install_decoder_padding_guard(model.decoder)
    model.requires_grad_(False).eval()
    return model


def validate_training_cache(spec):
    """Reject pre-fix or incomplete conditioning before allocating the decoder."""
    from .ace_conditioning import CONDITIONING_CONTRACT
    out = Path(spec["latents_dir"])
    ready_path = out / "ready.json"
    if not ready_path.is_file():
        raise ValueError("ACE conditioning cache is incomplete; encode a fresh cache")
    ready = json.loads(ready_path.read_text())
    if ready.get("conditioning_contract") != CONDITIONING_CONTRACT:
        raise ValueError("ACE conditioning cache predates the padding fix; encode a fresh cache")
    if ready.get("cache_key") != spec["cache_key"] or ready.get("recipe") != spec["recipe"]:
        raise ValueError("ACE conditioning cache does not match this training recipe")
    entries = ready.get("tensors", [])
    expected = {item["filename"] for item in entries}
    actual = {p.name for p in (out / "tensors").glob("*.pt")}
    if not entries or len(expected) != len(entries) or actual != expected or ready.get("examples") != len(entries):
        raise ValueError("ACE conditioning cache has missing, duplicate, or unexpected tensors")
    for item in entries:
        if Path(item["filename"]).name != item["filename"] or digest(out / "tensors" / item["filename"]) != item["sha256"]:
            raise ValueError("ACE conditioning tensor failed its provenance check")
    return len(entries)


def validate_adapter_conditioning(path):
    """Validate both PEFT inputs; legacy configs remain unverified diagnostics."""
    from .ace_conditioning import CONDITIONING_CONTRACT
    path = Path(path)
    if path.name != "adapter_model.safetensors":
        raise ValueError("ACE inference requires the canonical adapter_model.safetensors file")
    record = path.parent / "checkpoint.json"
    if not record.is_file():
        raise ValueError("ACE adapter lacks conditioning provenance; use a fresh corrected run")
    checkpoint = json.loads(record.read_text())
    if checkpoint.get("recipe", {}).get("conditioning_contract") != CONDITIONING_CONTRACT:
        raise ValueError("ACE adapter was trained before the conditioning fix; diagnostic use only")
    if checkpoint.get("weights_sha256") != digest(path):
        raise ValueError("ACE adapter failed its checkpoint hash check")
    config_path = path.parent / "adapter_config.json"
    if (not checkpoint.get("adapter_config_sha256")
            or checkpoint.get("adapter_config_provenance") != "recorded-at-checkpoint-save"):
        raise ValueError("ACE adapter has legacy unverified config provenance; diagnostic use only")
    if not config_path.is_file() or checkpoint["adapter_config_sha256"] != digest(config_path):
        raise ValueError("ACE adapter config failed its checkpoint hash check")
    _validate_adapter_config(json.loads(config_path.read_text()), checkpoint["recipe"])


def _validate_adapter_config(config, training_recipe):
    """Check the saved PEFT interpretation against the training recipe."""
    if not isinstance(config, dict) or config.get("peft_type") != "LORA":
        raise ValueError("ACE adapter config must describe a LoRA adapter")
    for config_key, recipe_key in (("r", "rank"), ("lora_alpha", "alpha"), ("lora_dropout", "dropout")):
        value, expected = config.get(config_key), training_recipe.get(recipe_key)
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or isinstance(expected, bool) or not isinstance(expected, (int, float))
                or not math.isfinite(expected) or value != expected):
            raise ValueError(f"ACE adapter config {config_key} does not match its saved recipe")
    if config["r"] <= 0 or int(config["r"]) != config["r"] or config["lora_alpha"] <= 0 or not 0 <= config["lora_dropout"] < 1:
        raise ValueError("ACE adapter config has invalid LoRA parameters")
    targets = config.get("target_modules")
    expected_targets = training_recipe.get("target_modules", list(ACE_LORA_TARGET_MODULES))
    if (not isinstance(targets, list) or not all(isinstance(name, str) for name in targets)
            or not isinstance(expected_targets, list) or not all(isinstance(name, str) for name in expected_targets)
            or len(targets) != len(set(targets)) or set(targets) != set(expected_targets)):
        raise ValueError("ACE adapter config target_modules do not match its saved recipe")
    if config.get("rank_pattern") or config.get("alpha_pattern") or config.get("use_rslora") or config.get("use_dora"):
        raise ValueError("ACE adapter config uses LoRA overrides absent from its saved recipe")


def adapter_config_record(directory, training_recipe):
    """Record config provenance only when creating a new checkpoint, never retrofit."""
    path = Path(directory) / "adapter_config.json"
    if not path.is_file():
        raise ValueError("ACE checkpoint is missing adapter_config.json")
    _validate_adapter_config(json.loads(path.read_text()), training_recipe)
    return {"adapter_config_sha256": digest(path),
            "adapter_config_provenance": "recorded-at-checkpoint-save"}


def _encode_conditioning_cache(samples, out, model_dir, torch, announce):
    """Two passes keep VAE/text weights separate from the heavy condition encoder."""
    from .ace_conditioning import CONDITIONING_CONTRACT, encode_conditioning, reference_conditioning
    from acestep.training_v2.model_loader import load_vae, load_text_encoder, load_silence_latent
    from acestep.training_v2.preprocess_vae import tiled_vae_encode
    from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
    from acestep.training.dataset_builder_modules.preprocess_context import build_context_latents
    import soundfile as sf

    tensors = out / "tensors"
    intermediates = out / "conditioning-pass1"
    tensors.mkdir(exist_ok=True)
    intermediates.mkdir(exist_ok=True)
    if any(tensors.glob("*.pt")) or any(intermediates.glob("*.pt")):
        raise ValueError("ACE encoding requires a fresh cache; existing tensors are preserved")

    def save_tensor(path, data):
        for value in data.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                raise ValueError("Nonfinite ACE preprocessing tensor")
        temporary = path.with_suffix(".partial")
        torch.save(data, temporary)
        temporary.replace(path)

    vae = load_vae(model_dir, "mps", "fp32")
    tokenizer, text_encoder = load_text_encoder(model_dir, "mps", "fp32")
    for i, sample in enumerate(samples):
        audio, sr = sf.read(sample["audio_path"], dtype="float32", always_2d=True)
        if sr != 48000 or audio.shape[1] != 2:
            raise ValueError("ACE preprocessing expects prepared stereo 48 kHz audio")
        audio = torch.from_numpy(audio.T.copy()).unsqueeze(0).to("mps")
        with torch.no_grad():
            latent = tiled_vae_encode(vae, audio, torch.float32)
            text, mask, lyrics, lyrics_mask = encode_conditioning(
                text_encoder, tokenizer, sample["caption"], sample["duration"],
                "mps", torch.float32, lyrics=sample["lyrics"], metadata=sample)
        save_tensor(intermediates / (Path(sample["filename"]).stem + ".pt"), {
            "target_latents": latent.squeeze(0).cpu(),
            "text_hidden_states": text.cpu(), "text_attention_mask": mask.cpu(),
            "lyric_hidden_states": lyrics.cpu(), "lyric_attention_mask": lyrics_mask.cpu(),
            "metadata": sample, "conditioning_contract": CONDITIONING_CONTRACT,
        })
        del audio, latent, text, mask, lyrics, lyrics_mask
        announce(f"ACE conditioning pass 1: {i+1}/{len(samples)}", progress=(i+1)/(2*len(samples)))
    del vae, tokenizer, text_encoder
    gc.collect(); torch.mps.empty_cache()

    model = load_model(model_dir, encoder_only=True)
    silence = load_silence_latent(model_dir, "mps", "fp32", variant="xl_base")
    reference, reference_mask = reference_conditioning(silence)
    entries = []
    for i, sample in enumerate(samples):
        filename = Path(sample["filename"]).stem + ".pt"
        data = torch.load(intermediates / filename, map_location="cpu", weights_only=True)
        frames = data["target_latents"].shape[0]
        states, mask = run_encoder(model,
            data["text_hidden_states"].to("mps"), data["text_attention_mask"].to("mps"),
            data["lyric_hidden_states"].to("mps"), data["lyric_attention_mask"].to("mps"),
            "mps", torch.float32, refer_audio_hidden_states_packed=reference,
            refer_audio_order_mask=reference_mask)
        # Batch-one caches contain valid positions only. The decoder hook also
        # enforces this contract on inference and catches future padded callers.
        states = states[:, mask[0].bool(), :]
        mask = torch.ones(states.shape[:2], dtype=torch.bool, device=states.device)
        context = build_context_latents(silence, frames, "mps", torch.float32)
        save_tensor(tensors / filename, {
            "target_latents": data["target_latents"],
            "attention_mask": torch.ones(frames, dtype=torch.float32),
            "encoder_hidden_states": states.squeeze(0).cpu(),
            "encoder_attention_mask": mask.squeeze(0).cpu(),
            "context_latents": context.squeeze(0).cpu(), "metadata": sample,
            "conditioning_contract": CONDITIONING_CONTRACT,
        })
        entries.append({"filename": filename, "sha256": digest(tensors / filename),
                        "latent_frames": frames, "conditioning_tokens": states.shape[1]})
        (intermediates / filename).unlink()
        del data, states, mask, context
        announce(f"ACE conditioning pass 2: {i+1}/{len(samples)}", progress=.5+(i+1)/(2*len(samples)))
    del model, silence, reference, reference_mask
    gc.collect(); torch.mps.empty_cache()
    intermediates.rmdir()
    return entries


def encode(spec):
    from .worker import announce, resample
    import soundfile as sf
    torch, model_dir = setup(spec)
    from .ace_conditioning import CONDITIONING_CONTRACT
    out = Path(spec["latents_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ready.json").exists() or any((out / "tensors").glob("*.pt")) or any((out / "conditioning-pass1").glob("*.pt")):
        raise ValueError("ACE encoding requires a fresh cache; existing artifacts are preserved")
    audio_dir = out / "audio"
    audio_dir.mkdir(exist_ok=True)
    samples = []
    for wav in sorted(Path(spec["prepared_dir"]).glob("*.wav")):
        meta = json.loads(wav.with_suffix(".json").read_text())
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
        audio = resample(audio, sr, 48000)
        width = 30 * 48000
        for i, start in enumerate(range(0, len(audio), width)):
            part = audio[start:start+width]
            if len(part) < 48000: continue
            path = audio_dir / f"{wav.stem}-{i:03d}.wav"
            sf.write(path, part, 48000, subtype="FLOAT")
            lyrics = lyrics_for_caption(meta["text"])
            samples.append({"audio_path": str(path), "filename": path.name,
                "caption": "rvkr, " + meta["text"], "lyrics": lyrics,
                "duration": len(part)/48000, "is_instrumental": lyrics == "[Instrumental]",
                "vocal_metadata_basis": "caption heuristic; not audio-verified; no transcript invented",
                "bpm": meta.get("bpm", ""),
                "source": {**meta, "chunk_offset_seconds": start/48000}, "sha256": digest(path)})
    dataset = out / "dataset.json"
    atomic_json(dataset, {"samples": samples})
    if not samples: raise ValueError("No ACE training examples")
    entries = _encode_conditioning_cache(samples, out, model_dir, torch, announce)
    result = {"processed": len(entries), "failed": 0, "total": len(samples), "output_dir": str(out / "tensors")}
    atomic_json(out / "ready.json", {"cache_key": spec["cache_key"], "recipe": spec["recipe"],
        "examples": len(samples), "seconds": sum(s["duration"] for s in samples), "result": result,
        "conditioning_contract": CONDITIONING_CONTRACT, "tensors": entries})
    # These are our resampling scratch files, never imported originals. The
    # prepared audio, chunk offsets, hashes and training tensors are retained.
    for sample in samples: Path(sample["audio_path"]).unlink()


def train(spec):
    from .worker import announce
    torch, model_dir = setup(spec)
    from acestep.training_v2.configs import LoRAConfigV2, TrainingConfigV2
    from acestep.training_v2.trainer_fixed import FixedLoRATrainer
    from safetensors import safe_open
    if spec.get("adapter_path"):
        raise ValueError("ACE-Step continuation is not enabled; start a fresh run")
    if spec["recipe"] != recipe("ace-step-xl"):
        raise ValueError("Training recipe changed")
    dataset = Path(spec["latents_dir"]) / "tensors"
    count = validate_training_cache(spec)
    target = spec["steps"]
    cfg = TrainingConfigV2(dataset_dir=str(dataset), output_dir=str(Path(spec["job_dir"]) / "trainer"),
        checkpoint_dir=model_dir, model_variant="xl_base", device="mps", precision="fp32",
        max_epochs=math.ceil(target/count)+1, batch_size=1, gradient_accumulation_steps=1,
        learning_rate=1e-4, warmup_steps=0, scheduler_type="constant", optimizer_type="adamw",
        gradient_checkpointing=True, num_workers=0, pin_memory=False, persistent_workers=False,
        prefetch_factor=0, save_every_n_epochs=target+1, log_every=1, log_heavy_every=target+1,
        shift=1, seed=spec["seed"])
    adapter = LoRAConfigV2(r=8, alpha=16, dropout=.1, target_modules=list(ACE_LORA_TARGET_MODULES))
    model = load_model(model_dir, decoder_only=True)
    trainer = FixedLoRATrainer(model, adapter, cfg)
    state = {"should_stop": False}
    saved, losses = set(), []
    for update in trainer.train(state):
        if update.kind == "fail": raise RuntimeError(update.msg)
        if update.kind != "step": continue
        step, loss = int(update.step), float(update.loss)
        if not math.isfinite(loss): raise RuntimeError("Nonfinite training loss")
        losses.append({"step": step, "loss": loss})
        print(f"Step {step} loss={loss:.6f}", flush=True)
        announce(f"Training update {step} of {target}", progress=step/target)
        scheduled = step in spec["checkpoint_steps"] if "checkpoint_steps" in spec else step % 250 == 0
        if (scheduled or step == target) and step not in saved:
            dest = Path(spec["checkpoint_root"]) / f"step={step}"
            trainer._save_adapter_flat(str(dest))
            weights = dest / "adapter_model.safetensors"
            changed = False
            with safe_open(weights, framework="pt", device="cpu") as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    if not torch.isfinite(tensor).all(): raise RuntimeError("Nonfinite adapter tensor")
                    if "lora_B" in key and torch.count_nonzero(tensor): changed = True
            if not changed: raise RuntimeError("Adapter has no nonzero LoRA updates")
            atomic_json(dest / "checkpoint.json", {"step": step, "model_id": spec["model_id"],
                "weights_sha256": digest(weights), "recipe": spec["recipe"], "cache_key": spec["cache_key"],
                **adapter_config_record(dest, spec["recipe"])})
            saved.add(step)
        atomic_json(Path(spec["job_dir"]) / "losses.json", losses)
        if step >= target: state["should_stop"] = True
    if target not in saved: raise RuntimeError("Training ended before the requested checkpoint")


def infer(spec):
    from .worker import publish_audio, write_render
    if spec.get("adapter_path") and spec.get("strength", 1) > 0:
        validate_adapter_conditioning(spec["adapter_path"])
    torch, model_dir = setup(spec)
    from peft import PeftModel
    from acestep.training_v2.model_loader import load_text_encoder, load_silence_latent, load_vae
    from .ace_conditioning import CONDITIONING_CONTRACT, encode_conditioning, reference_conditioning
    if spec["kind"] != "generate": raise ValueError("ACE-Step passage editing is not validated in this backend")
    prompt, seconds = effective_prompt(spec), spec["seconds"]
    lyric_text = lyrics_for_caption(prompt)
    tokenizer, encoder = load_text_encoder(model_dir, "mps", "fp32")
    with torch.no_grad():
        text, mask, lyrics, lyrics_mask = encode_conditioning(
            encoder, tokenizer, prompt, seconds, "mps", torch.float32, lyrics=lyric_text)
    del encoder, tokenizer
    gc.collect(); torch.mps.empty_cache()
    model = load_model(model_dir)
    if spec.get("adapter_path") and spec.get("strength", 1) > 0:
        if float(spec.get("strength", 1)) != 1:
            raise ValueError("ACE-Step adapter strength is currently fixed at 1")
        model.decoder = PeftModel.from_pretrained(model.decoder, str(Path(spec["adapter_path"]).parent)).to("mps")
    model.eval()
    silence = load_silence_latent(model_dir, "mps", "fp32", variant="xl_base")
    if silence.ndim == 2: silence = silence.unsqueeze(0)
    reference, reference_mask = reference_conditioning(silence)
    frames = math.ceil(seconds*25)
    if silence.shape[1] < frames: raise ValueError("Requested duration exceeds silence conditioning")
    with torch.no_grad():
        output = model.generate_audio(text, mask, lyrics, lyrics_mask,
            reference, reference_mask,
            silence[:,:frames,:], torch.ones(1,frames,64,device="mps"), torch.zeros(1,device="mps",dtype=torch.long),
            silence_latent=silence, seed=spec["seed"], infer_steps=50, diffusion_guidance_scale=7.)
        latent = output["target_latents"].cpu()
    del model, text, mask, lyrics, lyrics_mask, silence, reference, reference_mask, output
    gc.collect(); torch.mps.empty_cache()
    vae = load_vae(model_dir, "mps", "fp32")
    with torch.no_grad(): audio = vae.decode(latent.transpose(1,2).to("mps")).sample[0]
    out = Path(spec["job_dir"]) / "render.wav"
    write_render(out, audio.cpu().numpy()[:, :round(seconds*48000)], 48000)
    atomic_json(Path(spec["job_dir"]) / "effective-inference.json", {"prompt_sent": prompt,
        "seconds": seconds, "seed": spec["seed"], "model_variant": "xl_base",
        "inference_steps": 50, "cfg": 7., "precision": "fp32", "lyrics": lyric_text,
        "lyrics_policy": "caption-vocal-presence-v1",
        "conditioning_contract": CONDITIONING_CONTRACT,
        "weight_loading": recipe("ace-step-xl")["weight_loading"],
        "adapter_path": spec.get("adapter_path"), "backend": spec["backend"]})
    publish_audio(spec, out)
