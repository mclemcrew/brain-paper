"""Mac-only YuE2 acoustic LoRA. The AR semantic branch remains frozen.

Official inference modules and community gradient-enabled NAR forward are pinned
separately. No ComfyUI server, semantic encoder, or cloud process is required.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from numbers import Integral
import random
import sys
from pathlib import Path

from .backends import effective_prompt, recipe
from .store import atomic_json, digest


YUE_CACHE_CONTRACT = "yue-acoustic-cache-v2"


def validate_training_cache(spec):
    """Return manifest items only after verifying the complete frozen cache.

    This function reads files and hashes only; it imports neither Torch nor the
    optional model runtime. Legacy caches need fresh encoding under this
    contract rather than having their historical receipts rewritten.
    """
    out = Path(spec["latents_dir"]).resolve()
    ready_path, dataset_path = out / "ready.json", out / "dataset.json"
    if not ready_path.is_file() or not dataset_path.is_file():
        raise ValueError("YuE2 training cache is incomplete; encode a fresh cache")
    if ready_path.is_symlink() or dataset_path.is_symlink():
        raise ValueError("YuE2 cache metadata must be local regular files")
    ready = json.loads(ready_path.read_text())
    if not isinstance(ready, dict) or ready.get("cache_contract") != YUE_CACHE_CONTRACT:
        raise ValueError("YuE2 training cache predates integrity validation; encode a fresh cache")
    if ready.get("recipe") != spec["recipe"] or ready.get("cache_key") != spec["cache_key"]:
        raise ValueError("YuE2 training cache does not match this recipe or source snapshot")
    if ready.get("dataset_sha256") != digest(dataset_path):
        raise ValueError("YuE2 training manifest failed its provenance check")
    items = json.loads(dataset_path.read_text())
    if not isinstance(items, list) or not items or type(ready.get("examples")) is not int or ready["examples"] != len(items):
        raise ValueError("YuE2 training cache has an empty or inconsistent example count")
    names = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Invalid YuE2 training manifest item")
        name = item.get("path")
        if (not isinstance(name, str) or Path(name).name != name or "\\" in name
                or Path(name).suffix != ".npy"):
            raise ValueError("YuE2 latent paths must be local .npy filenames")
        path = out / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != out:
            raise ValueError("YuE2 training cache has a missing or unsafe latent path")
        if (type(item.get("frames")) is not int or item["frames"] < 1
                or not isinstance(item.get("caption"), str)):
            raise ValueError("Invalid YuE2 training frame count or caption")
        names.append(name)
    actual = {path.name for path in out.glob("*.npy")}
    if len(set(names)) != len(names) or set(names) != actual:
        raise ValueError("YuE2 training cache has duplicate or unexpected latent files")
    # Finish all provenance checks before returning anything to the trainer.
    for item in items:
        if item.get("sha256") != digest(out / item["path"]):
            raise ValueError("YuE2 latent tensor failed its provenance check")
    return items


def inference_frames(seconds):
    # Pinned YuE2VAE.decode returns 1920*T - 64 samples, not 1920*T.
    return math.ceil((round(seconds*48000)+64)/1920)


def merge_acoustic_adapter(model, adapter_path):
    """Validate a complete NAR adapter before merging one projection at a time."""
    import torch
    from trainer_core import lora

    loaded = lora.load_lora(adapter_path)
    metadata = loaded.metadata
    if (metadata.get("format") != lora.FORMAT_VERSION
            or metadata.get("model_id") != "yue2"
            or metadata.get("target_preset") != "nar_attn_mlp"):
        raise ValueError("Unexpected YuE2 adapter format, model, or target preset")
    try:
        rank_value = float(metadata["rank"])
        alpha = float(metadata["alpha"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("YuE2 adapter requires numeric rank and alpha") from exc
    if not math.isfinite(rank_value) or not rank_value.is_integer() or rank_value <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("YuE2 adapter rank and alpha must be finite and positive")
    rank = int(rank_value)
    names = lora.resolve_target_names(model, "nar_attn_mlp")
    expected = {name + suffix for name in names for suffix in (".lora_down.weight", ".lora_up.weight")}
    if set(loaded.tensors) != expected:
        raise ValueError("YuE2 adapter has missing or unexpected projections")
    # Check every pair first: a malformed later tensor must not partially alter
    # the model before failure. The full base state is never copied.
    for name in names:
        down, up = loaded.tensors[name + ".lora_down.weight"], loaded.tensors[name + ".lora_up.weight"]
        weight = model.get_submodule(name).weight
        if (down.ndim != 2 or up.ndim != 2 or down.shape[0] != rank or up.shape[1] != rank
                or (up.shape[0], down.shape[1]) != tuple(weight.shape)
                or not down.is_floating_point() or not up.is_floating_point()
                or not torch.isfinite(down).all() or not torch.isfinite(up).all()):
            raise ValueError("Invalid YuE2 adapter shape, rank, or values")
        bound = float(down.abs().max()) * float(up.abs().max()) * alpha
        if not math.isfinite(bound) or bound > torch.finfo(weight.dtype).max:
            raise ValueError("YuE2 adapter update exceeds the model's numeric range")
    with torch.no_grad():
        for name in names:
            weight = model.get_submodule(name).weight
            down = loaded.tensors[name + ".lora_down.weight"].to(device=weight.device, dtype=weight.dtype)
            up = loaded.tensors[name + ".lora_up.weight"].to(device=weight.device, dtype=weight.dtype)
            weight.add_((up @ down) * (alpha / rank))
    return dict(metadata)


def synthesize_text_only(model, conditioning_ids, frames, seed, *, steps=32, on_progress=None):
    """Run native acoustic synthesis with the training helper's text-only IDs.

    The caller supplies the complete prefix including MUSIC_END, with no
    semantic codec tokens. One seeded CPU FP32 noise draw matches the native
    solver and our controlled conditioning diagnostics.
    """
    import torch
    from yue2.nar import Chunk, CachedNAR

    if model.training:
        raise ValueError("YuE2 text-only synthesis requires model.eval()")
    if isinstance(frames, bool) or not isinstance(frames, Integral) or frames < 1:
        raise ValueError("YuE2 synthesis frames must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("YuE2 synthesis seed must be an integer")
    ids = list(conditioning_ids)
    if not ids or any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
        raise ValueError("YuE2 conditioning must contain integer token IDs")
    if len(ids) + frames + 2 > model.config.max_position_embeddings:
        raise ValueError("YuE2 text-only synthesis exceeds model context")
    noise = torch.randn((int(frames), 64), dtype=torch.float32, device="cpu",
        generator=torch.Generator(device="cpu").manual_seed(int(seed)))
    engine = CachedNAR(model, Chunk(ids, noise))
    try:
        return engine.solve(steps=steps, on_progress=on_progress)
    finally:
        engine.close()


def setup(spec):
    from .compute_control import require_compute_unpaused
    require_compute_unpaused(spec["root"])
    config = spec["backend"]
    from .backends import verify_runtime
    verify_runtime(config)
    sys.path.insert(0, str(Path(config["source_dir"]) / "src"))
    sys.path.insert(0, config["trainer_dir"])
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError("YuE2 requires Apple Metal; CPU training fallback is disabled")
    torch.manual_seed(spec["seed"])
    from yue2 import modeling_yue2, modeling_vae, protocol
    from trainer_core import native_ckpt
    checkpoint = Path(config["model_dir"]) / "checkpoints/yue2_3b_bf16.safetensors"
    return torch, checkpoint, modeling_yue2, modeling_vae, protocol, native_ckpt


def encode(spec):
    import numpy as np
    import soundfile as sf
    from .worker import announce, resample
    torch, checkpoint, _, modeling_vae, _, native = setup(spec)
    from trainer_core.data import encode_file_latents
    vae = native.build_vae_from_native(checkpoint, modeling_vae, device="mps")
    out = Path(spec["latents_dir"])
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(spec["prepared_dir"]).glob("*.wav"))
    items = []
    for i, path in enumerate(files):
        meta = json.loads(path.with_suffix(".json").read_text())
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = torch.from_numpy(resample(audio, sr, 48000).T.copy())
        z = encode_file_latents(vae, audio, torch.device("mps"), chunk_seconds=10)
        if not np.isfinite(z).all(): raise ValueError("Nonfinite encoded latents")
        for offset in range(0, len(z), 250):
            part = z[offset:offset+250]
            if len(part) < 25: continue
            name = f"{path.stem}-{offset:06d}.npy"
            np.save(out/name, part.astype(np.float32))
            items.append({"path": name, "caption": meta["text"], "frames": len(part),
                          "source": meta, "offset_seconds": offset/25, "sha256": digest(out/name)})
        announce(f"Encoded recording {i+1} of {len(files)}", progress=(i+1)/len(files))
    if not items: raise ValueError("No YuE2 training examples")
    atomic_json(out / "dataset.json", items)
    atomic_json(out / "ready.json", {"cache_key": spec["cache_key"], "recipe": spec["recipe"],
        "examples": len(items), "seconds": sum(i["frames"] for i in items)/25,
        "cache_contract": YUE_CACHE_CONTRACT, "dataset_sha256": digest(out / "dataset.json")})


def checkpoint_layers(model):
    """Recompute layer activations; leave the pinned source tree untouched."""
    from torch.utils.checkpoint import checkpoint
    for layer in model.model.layers:
        original = layer.forward
        def forward(*args, _original=original, **kwargs):
            return checkpoint(_original, *args, use_reentrant=False, **kwargs)
        layer.forward = forward


def train(spec):
    import numpy as np
    from .worker import announce
    torch, checkpoint, modeling, _, protocol, native = setup(spec)
    from trainer_core import lora
    from trainer_core.train import training_velocity, build_conditioning_ids, MaskCache, sample_t
    if spec.get("adapter_path"): raise ValueError("YuE2 continuation is not validated")
    if spec["recipe"] != recipe("yue2"): raise ValueError("YuE2 recipe changed")
    items = validate_training_cache(spec)
    model = native.build_lm_from_native(checkpoint, modeling, torch_dtype=torch.float32).to("mps")
    lora.inject_lora(model, "nar_attn_mlp", 8, 16, .1)
    checkpoint_layers(model)
    model.train()
    tokenizer = native.YuE2JsonTokenizer(native.load_native_tokenizer_json(checkpoint))
    for item in items:
        caption = item["caption"]
        if not caption.startswith("rvkr, "): caption = "rvkr, " + caption
        item["ids"] = build_conditioning_ids(tokenizer, protocol, caption)
    params = lora.trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01)
    rng = random.Random(spec["seed"])
    generator = torch.Generator(device="cpu").manual_seed(spec["seed"])
    cache, losses = MaskCache(), []
    target = spec["steps"]
    for step in range(1, target+1):
        item = rng.choice(items)
        z = torch.from_numpy(np.load(Path(spec["latents_dir"])/item["path"])).to("mps")
        t, raw = sample_t(rng, generator, "mps", "logit_normal")
        noise = torch.randn(z.shape, generator=generator, device="cpu").to("mps")
        optimizer.zero_grad(set_to_none=True)
        prediction = training_velocity(model, item["ids"], (1-t)*z+t*noise, raw, cache, protocol)
        loss = torch.nn.functional.mse_loss(prediction.float(), noise-z)
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite YuE2 loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        value = float(loss.detach().cpu())
        losses.append({"step": step, "loss": value, "gradient_norm": float(norm.cpu())})
        print(f"Step {step} loss={value:.6f}", flush=True)
        announce(f"Training update {step} of {target}", progress=step/target)
        if step in spec.get("checkpoint_steps", (100, 250, 500, 1000)) or step == target:
            path = Path(spec["checkpoint_root"])/f"step={step}.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            state = lora.lora_state_dict(model)
            if not all(torch.isfinite(v).all() for v in state.values()): raise ValueError("Nonfinite adapter")
            if not any(torch.count_nonzero(v) for k,v in state.items() if ".lora_up." in k):
                raise ValueError("Adapter has no learned update")
            lora.save_lora(model, path, metadata={"alpha": 16, "rank": 8,
                "target_preset": "nar_attn_mlp", "model_id": "yue2", "step": step})
            atomic_json(path.with_suffix(".json"), {"step": step, "model_id": "yue2",
                "weights_sha256": digest(path), "recipe": spec["recipe"], "cache_key": spec["cache_key"]})
            atomic_json(Path(spec["job_dir"])/"losses.json", losses)
        # Masks depend on text length; do not retain a corpus-sized device cache.
        cache._cache.clear()


def infer(spec):
    from dataclasses import asdict
    from .worker import announce, publish_audio, write_render
    torch, checkpoint, modeling, modeling_vae, protocol, native = setup(spec)
    from yue2.sampling import generate_tokens
    from yue2.nar import synthesize
    if spec["kind"] != "generate": raise ValueError("YuE2 passage editing is not validated")
    strength = float(spec.get("strength", 1))
    if spec.get("adapter_path") and strength not in (0., 1.):
        raise ValueError("YuE2 strength must be 0 or 1")
    model = native.build_lm_from_native(checkpoint, modeling, torch_dtype=torch.float32)
    if spec.get("adapter_path") and strength == 1:
        merge_acoustic_adapter(model, spec["adapter_path"])
    model.to("mps").eval()
    tokenizer = native.YuE2JsonTokenizer(native.load_native_tokenizer_json(checkpoint))
    prompt, frames = effective_prompt(spec), inference_frames(spec["seconds"])
    # Retain the originally specified generation route. The text-only ablation
    # passed numerical checks but its adapted audio failed the listening check.
    # These adapters fine-tune the acoustic branch; the semantic composer stays
    # frozen. Training without semantic tokens is a disclosed transfer setting.
    request = protocol.SongRequest(style=prompt, lyrics="", cot="off", seed=spec["seed"], cfg_scale=1.)
    prefix = protocol.token_prefixes(request, tokenizer)
    sampling = protocol.Sampling(min_tokens=frames, max_tokens=frames)
    semantic_ids, timing, truncated = generate_tokens(model, prefix, sampling, spec["seed"], "semantic",
        legacy_off=True, use_cuda_graph=False,
        on_token=lambda phase, token: announce("Generating semantic music tokens"))
    ids = prefix + semantic_ids + [protocol.MUSIC_END]
    z = synthesize(model, prefix, [i-protocol.CODEC_OFFSET for i in semantic_ids], spec["seed"], steps=32,
        on_progress=lambda n,total: announce("Synthesizing audio", progress=n/total))
    del model
    gc.collect(); torch.mps.empty_cache()
    vae = native.build_vae_from_native(checkpoint, modeling_vae, device="mps")
    with torch.inference_mode():
        audio = vae.decode_tiled(z.T[None], core_frames=250, halo_frames=16, output_device="cpu")[0]
    out = Path(spec["job_dir"])/"render.wav"
    if audio.shape[-1] < round(spec["seconds"]*48000): raise ValueError("YuE2 decoder returned insufficient audio")
    write_render(out, audio.numpy()[:, :round(spec["seconds"]*48000)], 48000)
    atomic_json(Path(spec["job_dir"])/"effective-inference.json", {"prompt_sent": prompt,
        "seconds": spec["seconds"], "seed": spec["seed"], "frames": frames,
        "cot": "off", "cfg": 1., "inference_steps": 32, "precision": "fp32",
        "conditioning_mode": "semantic", "semantic_composer_used": True,
        "training_conditioning": "text-only acoustic adaptation; semantic composer frozen",
        "sampling": asdict(sampling), "semantic_timing": timing,
        "fixed_duration_truncation": truncated, "semantic_ids": semantic_ids,
        "prefix_ids": prefix, "conditioning_ids": ids,
        "prefix_ids_sha256": hashlib.sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest(),
        "conditioning_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        "token_hash_encoding": "UTF-8 JSON integer list with comma/colon separators",
        "adapter_applied": bool(spec.get("adapter_path") and strength == 1),
        "decoder_output_samples": audio.shape[-1], "decoder_boundary_offset_samples": 64,
        "adapter_path": spec.get("adapter_path"), "backend": spec["backend"]})
    publish_audio(spec, out)
