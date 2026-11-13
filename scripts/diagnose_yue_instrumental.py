"""Isolated base-only YuE2 instrumental diagnostic; never publishes study assets.

Uses the official model-planned ABC -> Vocal-to-Ins conversion workflow through
the existing native FP32 MPS loader. The fixed 30-second preview and FP32 MPS
execution are explicit diagnostic overrides, not the release's CUDA/BF16 recipe.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="Existing base-only YuE2 30-second generation spec")
    parser.add_argument("--output", type=Path, required=True, help="Fresh diagnostic directory")
    parser.add_argument("--planner-max-tokens", type=int, default=2048, help="ABC token ceiling (32..4096; default 2048)")
    parser.add_argument("--planner-seconds", type=float, default=600., help="Cooperative ABC planning timeout (default 600 seconds)")
    args = parser.parse_args()
    if not 32 <= args.planner_max_tokens <= 4096:
        parser.error("--planner-max-tokens must be in 32..4096")
    if not math.isfinite(args.planner_seconds) or args.planner_seconds <= 0:
        parser.error("--planner-seconds must be finite and positive")
    spec = json.loads(args.spec.read_text())
    if spec.get("model_id") != "yue2" or spec.get("kind") != "generate" or spec.get("adapter_path"):
        raise ValueError("This diagnostic requires a base-only YuE2 generation spec without an adapter")
    if spec.get("seconds") != 30:
        raise ValueError("Use an existing 30-second spec for this fixed-duration diagnostic")
    if args.output.exists():
        raise ValueError("Refusing to replace a diagnostic directory")

    from ravi.local import yue_backend
    from ravi.local.store import atomic_json, digest
    from ravi.local.worker import offline, write_render

    with open(Path(tempfile.gettempdir()) / f"ravi-studio-metal-{os.getuid()}.lock", "a") as lock:
        # Fail immediately if another render/training process owns Metal.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        args.output.mkdir(parents=True)
        started = time.time()
        report = {
            "status": "running", "stage": "load", "started": started,
            "source_spec": str(args.spec.resolve()), "source_spec_sha256": digest(args.spec),
            "script_sha256": digest(Path(__file__)), "backend": spec["backend"],
            "purpose": "Base-only model-planned instrumental diagnostic, not a matched paper baseline",
            "same_paper_baseline": False, "adapter_applied": False, "composer": "YuE2",
            "precision": "fp32", "device": "mps", "seconds": 30, "seed": spec["seed"],
            "ode_steps": 32, "ode_method": "midpoint", "cfg": 1.,
            "overrides": ["explicit instrumental style", "converted model-planned ABC",
                          "fixed 30-second semantic budget", "FP32 MPS instead of CUDA BF16",
                          "bounded ABC planner; no automatic retry"],
            "planner_max_tokens": args.planner_max_tokens,
            "planner_timeout_seconds": args.planner_seconds,
            "absence_of_vocals_checked": False, "audio_quality_checked": False,
        }
        atomic_json(args.output / "diagnostic.json", report)
        try:
            torch, checkpoint, modeling, modeling_vae, protocol, native = yue_backend.setup(spec)
            from yue2.nar import synthesize
            from yue2.sampling import generate_tokens

            helpers = Path(spec["backend"]["source_dir"]) / "skills/yue2-music/instrumental/scripts"
            sys.path.insert(0, str(helpers))
            from instrumentalize import convert_score
            from instrumental import validate_score

            report.update(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                          torch_version=torch.__version__, python_version=sys.version,
                          implementation_sha256={str(path): digest(path) for path in (
                              ROOT / "ravi/local/yue_backend.py", helpers / "instrumentalize.py",
                              helpers / "instrumental.py", helpers / "abc_tools.py", helpers / "compile_score.py",
                              Path(spec["backend"]["source_dir"]) / "src/yue2/protocol.py",
                              Path(spec["backend"]["source_dir"]) / "src/yue2/sampling.py",
                              Path(spec["backend"]["source_dir"]) / "src/yue2/nar.py",
                          )})
            model = native.build_lm_from_native(checkpoint, modeling, torch_dtype=torch.float32).to("mps").eval()
            tokenizer = native.YuE2JsonTokenizer(native.load_native_tokenizer_json(checkpoint))
            source_prompt = yue_backend.effective_prompt(spec)
            style = "Instrumental, " + source_prompt.rstrip("., ") + ", no vocals, no singing, no choir, no spoken words."
            planning = protocol.SongRequest(style=style, lyrics="[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n",
                                            cot="full", seed=spec["seed"], cfg_scale=1.)
            planner_sampling = replace(protocol.GenerationConfig().abc, max_tokens=args.planner_max_tokens)
            planning_prefix = protocol.token_prefixes(planning, tokenizer)
            atomic_json(args.output / "planning-request.json", planning.to_dict())
            atomic_json(args.output / "planning-prefix-ids.json", planning_prefix)
            report.update(stage="plan", source_prompt=source_prompt, actual_style=style,
                          planner_sampling=asdict(planner_sampling))
            atomic_json(args.output / "diagnostic.json", report)
            planned_ids = []
            deadline = time.monotonic() + args.planner_seconds

            def save_plan():
                atomic_json(args.output / "planning-ids.json", planned_ids)
                (args.output / "raw-model-plan.abc").write_text(tokenizer.decode(planned_ids), encoding="utf-8")

            def planner_progress(phase, token):
                if token != protocol.ABC_END:
                    planned_ids.append(token)
                if len(planned_ids) % 64 == 0:
                    save_plan()
                    print(f"ABC tokens: {len(planned_ids)}", flush=True)

            try:
                ids, timing, truncated = generate_tokens(
                    model, planning_prefix, planner_sampling, spec["seed"], "abc", use_cuda_graph=False,
                    cancelled=lambda: time.monotonic() >= deadline, on_token=planner_progress,
                )
                planned_ids = ids
            finally:
                # Keep incomplete model output on timeout or any other failure.
                save_plan()
            report.update(planner_timing=timing, planner_truncated=truncated, stage="convert")
            atomic_json(args.output / "diagnostic.json", report)
            if truncated or not planned_ids:
                raise ValueError("ABC planning incomplete; retained raw plan, no retry or composer substitution")
            raw_abc = tokenizer.decode(planned_ids)
            converted, transfer = convert_score(raw_abc, overlap="vocal", keep_chords=True)
            (args.output / "converted-instrumental.abc").write_text(converted, encoding="utf-8")
            atomic_json(args.output / "voice-transfer.json", transfer)
            score = validate_score(converted)
            cot = "full" if score.voices["Vocal"].chords else "melody"
            request = protocol.SongRequest(style=style, lyrics="", cot=cot, seed=spec["seed"],
                                           abc=converted, cfg_scale=1.)
            # Converted ABC gets a new prefix; never continue the original plan.
            prefix = protocol.token_prefixes(request, tokenizer)
            atomic_json(args.output / "request.json", request.to_dict())
            atomic_json(args.output / "prefix-ids.json", prefix)
            (args.output / "prompt.txt").write_text(request.text(), encoding="utf-8")
            frames = yue_backend.inference_frames(30)
            sampling = protocol.Sampling(min_tokens=frames, max_tokens=frames)
            report.update(stage="semantic", cot=cot, frames=frames, semantic_sampling=asdict(sampling),
                          vocal_score_notes=len(score.voices["Vocal"].notes),
                          instrumental_score_notes=len(score.voices["Ins"].notes),
                          nominal_score_seconds=float(score.voices["Vocal"].time * 60 / score.bpm))
            atomic_json(args.output / "diagnostic.json", report)
            semantic_ids = []

            def semantic_progress(phase, token):
                if token != protocol.MUSIC_END:
                    semantic_ids.append(token)
                if len(semantic_ids) % 100 == 0:
                    print(f"Semantic tokens: {len(semantic_ids)}/{frames}", flush=True)

            try:
                ids, timing, truncated = generate_tokens(
                    model, prefix, sampling, spec["seed"], "semantic", cfg_scale=1., legacy_off=False,
                    use_cuda_graph=False, on_token=semantic_progress,
                )
                semantic_ids = ids
            finally:
                atomic_json(args.output / "semantic-ids.json", semantic_ids)
            atomic_json(args.output / "conditioning-ids.json", prefix + semantic_ids + [protocol.MUSIC_END])
            report.update(stage="acoustic", semantic_timing=timing, fixed_duration_truncation=truncated)
            atomic_json(args.output / "diagnostic.json", report)
            z = synthesize(model, prefix, [i - protocol.CODEC_OFFSET for i in semantic_ids], spec["seed"], steps=32,
                           on_progress=lambda n, total: print(f"NAR {n}/{total}", flush=True))
            torch.save(z, args.output / "latent.pt")
            del model, tokenizer
            gc.collect()
            torch.mps.empty_cache()
            report.update(stage="decode", latent_sha256=digest(args.output / "latent.pt"))
            atomic_json(args.output / "diagnostic.json", report)
            vae = native.build_vae_from_native(checkpoint, modeling_vae, device="mps")
            with torch.inference_mode():
                audio = vae.decode_tiled(z.T[None], core_frames=250, halo_frames=16, output_device="cpu")[0]
            samples = 30 * 48000
            if audio.shape[-1] < samples:
                raise ValueError("YuE2 decoder returned insufficient audio")
            write_render(args.output / "render.wav", audio.numpy()[:, :samples], 48000)
            artifacts = [path for path in args.output.iterdir() if path.is_file() and path.name != "diagnostic.json"]
            report.update(status="completed", stage="completed", audio_sha256=digest(args.output / "render.wav"),
                          decoder_output_samples=audio.shape[-1], elapsed_seconds=time.time() - started,
                          artifact_sha256={path.name: digest(path) for path in artifacts})
        except BaseException as exc:
            report.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                          elapsed_seconds=time.time() - started)
            raise
        finally:
            atomic_json(args.output / "diagnostic.json", report)


if __name__ == "__main__":
    main()
