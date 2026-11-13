"""Render an isolated YuE2 conditioning comparison without publishing study assets."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from ravi.local import yue_backend
    from ravi.local.store import atomic_json, digest
    from ravi.local.worker import offline, write_render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditioning", choices=("text-only", "semantic"), required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if spec.get("model_id") != "yue2" or spec.get("kind") != "generate":
        raise ValueError("Expected an existing YuE2 generation spec")
    if args.output.exists():
        raise ValueError("Refusing to replace a diagnostic directory")
    with open(Path(tempfile.gettempdir()) / f"ravi-studio-metal-{os.getuid()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        args.output.mkdir(parents=True)
        started = time.time()
        report = {
            "status": "running", "conditioning": args.conditioning,
            "source_spec": str(args.spec.resolve()), "source_spec_sha256": digest(args.spec),
            "started": started, "backend": spec["backend"],
            "script_sha256": digest(Path(__file__)),
            "purpose": "Matched text-only acoustic adaptation versus released semantic-conditioned synthesis",
            "steps": 32, "precision": "fp32", "device": "mps", "cfg": 1., "cot": "off",
        }
        atomic_json(args.output / "diagnostic.json", report)
        try:
            torch, checkpoint, modeling, modeling_vae, protocol, native = yue_backend.setup(spec)
            from trainer_core import lora
            from yue2.nar import Chunk, CachedNAR, synthesize
            from yue2.sampling import generate_tokens

            report.update(torch_version=torch.__version__, python_version=sys.version,
                checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                implementation_sha256={str(p): digest(p) for p in (
                    ROOT / "ravi/local/yue_backend.py",
                    Path(spec["backend"]["source_dir"]) / "src/yue2/nar.py",
                    Path(spec["backend"]["trainer_dir"]) / "trainer_core/train.py",
                )})
            model = native.build_lm_from_native(checkpoint, modeling, torch_dtype=torch.float32)
            adapter_path = spec.get("adapter_path")
            report.update(adapter_path=adapter_path, adapter_applied=False)
            if adapter_path:
                report["adapter_sha256"] = digest(Path(adapter_path))
            if adapter_path and spec.get("strength", 1) > 0:
                if float(spec.get("strength", 1)) != 1:
                    raise ValueError("YuE2 adapter strength must be zero or one")
                loaded = lora.load_lora(adapter_path)
                if loaded.metadata.get("target_preset") != "nar_attn_mlp":
                    raise ValueError("Unexpected YuE2 adapter target preset")
                names = lora.resolve_target_names(model, "nar_attn_mlp")
                expected = {name + suffix for name in names for suffix in (".lora_down.weight", ".lora_up.weight")}
                if set(loaded.tensors) != expected:
                    raise ValueError("YuE2 adapter contains missing or unexpected projections")
                with torch.no_grad():
                    for name in names:
                        down = loaded.tensors[name + ".lora_down.weight"]
                        up = loaded.tensors[name + ".lora_up.weight"]
                        weight = model.get_submodule(name).weight
                        if (down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1]
                                or (up.shape[0], down.shape[1]) != tuple(weight.shape)
                                or int(loaded.metadata["rank"]) != down.shape[0]
                                or not torch.isfinite(down).all() or not torch.isfinite(up).all()):
                            raise ValueError("Invalid YuE2 adapter shape or values")
                        weight.add_((up @ down) * (float(loaded.metadata["alpha"]) / down.shape[0]))
                report.update(adapter_applied=True, adapter_metadata=loaded.metadata)
                del loaded, down, up, weight
            model.to("mps").eval()
            tokenizer = native.YuE2JsonTokenizer(native.load_native_tokenizer_json(checkpoint))
            prompt = yue_backend.effective_prompt(spec)
            frames = yue_backend.inference_frames(spec["seconds"])
            request = protocol.SongRequest(style=prompt, lyrics="", cot="off", seed=spec["seed"], cfg_scale=1.)
            prefix = protocol.token_prefixes(request, tokenizer)
            report.update(prompt=prompt, seed=spec["seed"], seconds=spec["seconds"], frames=frames)
            atomic_json(args.output / "prefix-ids.json", prefix)
            atomic_json(args.output / "diagnostic.json", report)
            if args.conditioning == "text-only":
                semantic_ids = []
                conditioning_ids = prefix + [protocol.MUSIC_END]
                noise = torch.randn((frames, 64), dtype=torch.float32, device="cpu",
                    generator=torch.Generator(device="cpu").manual_seed(spec["seed"]))
                engine = CachedNAR(model, Chunk(conditioning_ids, noise))
                try:
                    z = engine.solve(steps=32, on_progress=lambda n, total: print(f"NAR {n}/{total}", flush=True))
                finally:
                    engine.close()
                del engine, noise
                report.update(semantic_timing=None, fixed_duration_truncation=False,
                              training_conditioning_match=True)
            else:
                sampling = protocol.Sampling(min_tokens=frames, max_tokens=frames)
                semantic_ids, timing, truncated = generate_tokens(model, prefix, sampling, spec["seed"], "semantic",
                    legacy_off=True, use_cuda_graph=False,
                    on_token=lambda phase, token: print("Semantic token", flush=True))
                conditioning_ids = prefix + semantic_ids + [protocol.MUSIC_END]
                # Keep actual generated IDs even if acoustic synthesis fails.
                atomic_json(args.output / "semantic-ids.json", semantic_ids)
                z = synthesize(model, prefix, [i-protocol.CODEC_OFFSET for i in semantic_ids], spec["seed"], steps=32,
                    on_progress=lambda n, total: print(f"NAR {n}/{total}", flush=True))
                report.update(sampling=asdict(sampling), semantic_timing=timing,
                              fixed_duration_truncation=truncated, training_conditioning_match=False)
            atomic_json(args.output / "semantic-ids.json", semantic_ids)
            atomic_json(args.output / "conditioning-ids.json", conditioning_ids)
            torch.save(z, args.output / "latent.pt")
            report["latent_sha256"] = digest(args.output / "latent.pt")
            del model, tokenizer
            gc.collect(); torch.mps.empty_cache()
            vae = native.build_vae_from_native(checkpoint, modeling_vae, device="mps")
            with torch.inference_mode():
                audio = vae.decode_tiled(z.T[None], core_frames=250, halo_frames=16, output_device="cpu")[0]
            samples = round(spec["seconds"] * 48000)
            if audio.shape[-1] < samples:
                raise ValueError("YuE2 decoder returned insufficient audio")
            write_render(args.output / "render.wav", audio.numpy()[:, :samples], 48000)
            report.update(status="completed", audio_sha256=digest(args.output / "render.wav"),
                          decoder_output_samples=audio.shape[-1], elapsed_seconds=time.time()-started)
        except BaseException as exc:
            report.update(status="failed", error=str(exc), elapsed_seconds=time.time()-started)
            raise
        finally:
            atomic_json(args.output / "diagnostic.json", report)


if __name__ == "__main__":
    main()
