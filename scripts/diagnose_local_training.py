#!/usr/bin/env python3
"""Step-0 diagnostic: which local conditioning regime does the pretrained BASE DiT expect
for plain text-to-music?

Forward-only, no training, no rendering. For each cached training latent and each fixed
timestep, the rectified-flow loss is computed three times with IDENTICAL latents, noise,
timestep, prompt, and seconds token; only ``local_add_cond`` changes:

  ones_silent : mask = 1, context = 0       (what lora_train_mlx.py feeds during training)
  zeros       : mask = 0, context = 0       (what sa3_mlx feeds during generation: None -> zeros)
  ones_real   : mask = 1, context = clean   (sanity: if 1 means "keep", the model is handed
                                              the answer and its loss should be lowest)

The lower-loss regime among ones_silent / zeros is the one the pretrained model treats as
in-distribution generation. Results go to <out>/mask-regime-<dit>.json.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".local-runtime/stable-audio-3/optimized/mlx"


def setup_runtime(model_dir: Path) -> None:
    """Same offline weight resolution as ravi.local.worker.runtime(): never download."""
    sys.path[:0] = [str(RUNTIME / "scripts"), str(RUNTIME)]
    weights = importlib.import_module("weights")

    def local_only(relative, verbose=True):
        path = model_dir / Path(relative).name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        return path

    weights.ensure_local = local_only
    weights.is_present = lambda relative: (model_dir / Path(relative).name).is_file()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--dit", default="sm-music", choices=["sm-music", "medium"])
    ap.add_argument("--crop", type=int, required=True, help="latent frames per item (trainer --latent-crop-length)")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--timesteps", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--prompt-config", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"mask-regime-{args.dit}.json"
    if out_file.exists():
        raise SystemExit(f"{out_file} exists; choose a new --out")

    setup_runtime(args.model_dir)
    import mlx.core as mx
    from sa3_mlx import DIT_CHOICES
    from models.defs.sa3_pipeline import apply_prompt_padding, load_conditioner_from_npz
    from models.defs.t5gemma_mlx import T5Gemma
    from models.defs.training import rectified_flow_loss
    from models.defs.latent_dataset import PreEncodedLatentDataset

    base_path = args.model_dir / f"dit_{args.dit}-base_f16.npz"
    t0 = time.time()
    dit = importlib.import_module(DIT_CHOICES[args.dit]["loader"]).load_dit(
        str(base_path), T_lat=args.crop, dtype=mx.float16, compile_=False)
    t5 = T5Gemma.from_npz(str(args.model_dir / "t5gemma_f16.npz"))
    padding_emb, secs_embedder = load_conditioner_from_npz(str(base_path), prefix="cond.")
    load_s = time.time() - t0

    prompt_config = json.loads(args.prompt_config.read_text()) if args.prompt_config else {
        "use_tags": True, "tag_keys": ["prompt"], "hide_tag_names": True,
        "shuffle": False, "use_paths": False, "trigger": ""}
    ds = PreEncodedLatentDataset(str(args.latents_dir), args.crop, random_crop=False,
                                 prompt_config=prompt_config, seed=0)
    rng = np.random.default_rng(args.seed)
    picks = sorted(rng.choice(len(ds), size=min(args.n, len(ds)), replace=False).tolist())
    ts = [float(x) for x in args.timesteps.split(",")]

    D = 256
    lac_zeros = mx.zeros((1, args.crop, D + 1), dtype=mx.float16)
    lac_ones_silent = mx.concatenate(
        [mx.ones((1, args.crop, 1)), mx.zeros((1, args.crop, D))], axis=2).astype(mx.float16)

    rows = []
    for idx in picks:
        item = ds[idx]
        if item is None:
            continue
        lat = mx.array(item["latents"][None]).astype(mx.float16)            # [1, D, T]
        assert lat.shape == (1, D, args.crop), lat.shape
        mask = mx.array(np.asarray(item["padding_mask"], dtype=bool)[None])  # [1, T]
        embeds, emask = t5.encode([item["prompt"]], max_len=256)
        prompt_cond = apply_prompt_padding(embeds.astype(mx.float32), emask, padding_emb.astype(mx.float32))
        sec_tok = secs_embedder([float(item["seconds_total"])])              # [1, 1, 768]
        cross = mx.concatenate([prompt_cond, sec_tok.astype(mx.float32)], axis=1).astype(mx.float16)
        glob = sec_tok[:, 0, :].astype(mx.float16)
        lac_ones_real = mx.concatenate(
            [mx.ones((1, args.crop, 1), dtype=mx.float16), lat.transpose(0, 2, 1)], axis=2)
        regimes = {"ones_silent": lac_ones_silent, "zeros": lac_zeros, "ones_real": lac_ones_real}
        for t in ts:
            noise = mx.array(rng.standard_normal(lat.shape).astype(np.float32)).astype(mx.float16)
            tt = mx.array([t], dtype=mx.float32)
            row = {"index": idx, "relpath": item["relpath"], "t": t,
                   "valid_frames": int(np.sum(item["padding_mask"])),
                   "seconds_total": float(item["seconds_total"])}
            for name, lac in regimes.items():
                fn = lambda x, tm, lac=lac: dit(x, tm.astype(x.dtype), cross, glob, local_add_cond=lac)
                loss = rectified_flow_loss(fn, lat, tt, noise=noise, loss_mask=mask)
                mx.eval(loss)
                row[name] = float(loss.item())
            rows.append(row)
        print(f"{idx:4d} " + " ".join(f"t={r['t']:.1f} ones={r['ones_silent']:.3f} zeros={r['zeros']:.3f} real={r['ones_real']:.3f}"
                                      for r in rows[-len(ts):][:1]), flush=True)

    def summary(sel):
        if not sel:
            return None
        a = np.array([r["ones_silent"] for r in sel]); z = np.array([r["zeros"] for r in sel])
        k = np.array([r["ones_real"] for r in sel])
        return {"n": len(sel), "mean_ones_silent": float(a.mean()), "mean_zeros": float(z.mean()),
                "mean_ones_real": float(k.mean()), "median_ratio_ones_over_zeros": float(np.median(a / z)),
                "fraction_zeros_lower": float(np.mean(z < a))}

    result = {
        "purpose": "forward-only mask-regime check; no training or generation",
        "dit": args.dit, "weights": base_path.name, "crop": args.crop, "latents_dir": str(args.latents_dir),
        "seed": args.seed, "timesteps": ts, "items": len(picks), "load_seconds": round(load_s, 2),
        "overall": summary(rows),
        "full_length_only": summary([r for r in rows if r["valid_frames"] == args.crop]),
        "by_timestep": {str(t): summary([r for r in rows if r["t"] == t]) for t in ts},
        "rows": rows,
    }
    out_file.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("overall", "full_length_only", "by_timestep")}, indent=2))


if __name__ == "__main__":
    main()
