"""CPU checks for production text-only synthesis and strict adapter loading."""
import copy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from ravi.local.yue_backend import merge_acoustic_adapter, synthesize_text_only


@pytest.fixture
def runtime(monkeypatch):
    root = Path(__file__).resolve().parents[2] / ".local-runtime"
    source, trainer = root / "YuE2/src", root / "YuE2-Trainer"
    if not (source / "yue2/modeling_yue2.py").is_file() or not (trainer / "trainer_core/lora.py").is_file():
        pytest.skip("Pinned YuE2 runtimes are optional")
    monkeypatch.syspath_prepend(str(source.resolve()))
    monkeypatch.syspath_prepend(str(trainer.resolve()))
    return SimpleNamespace(modeling=import_module("yue2.modeling_yue2"), nar=import_module("yue2.nar"),
                           lora=import_module("trainer_core.lora"))


@pytest.fixture
def model(runtime):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(173)
        config = runtime.modeling.YuE2Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=4, vocab_size=32,
            max_position_embeddings=128, latent_dim=64, vae_latent_dim=64, max_latent_frames=128)
        value = runtime.modeling.YuE2ForCausalLM(config).eval()
    try:
        yield value
    finally:
        torch.set_num_threads(threads)


def test_production_solver_preserves_native_solution_seed_and_progress(runtime, model):
    ids, seed, frames = [2, 3, 4, 5], 719, 7
    noise = torch.randn((frames, 64), generator=torch.Generator(device="cpu").manual_seed(seed))
    engine = runtime.nar.CachedNAR(model, runtime.nar.Chunk(ids, noise))
    try:
        expected = engine.solve(steps=3)
    finally:
        engine.close()
    rng_before = torch.random.get_rng_state().clone()
    progress = []
    actual = synthesize_text_only(model, ids, frames, seed, steps=3,
                                 on_progress=lambda n, total: progress.append((n, total)))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.dtype == torch.float32 and actual.device.type == "cpu"
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    changed_seed = synthesize_text_only(model, ids, frames, seed + 1, steps=3)
    assert not torch.equal(actual, changed_seed)


def test_callback_failure_releases_native_cache(runtime, model, monkeypatch):
    closed = []
    original = runtime.nar.CachedNAR.close

    def close(engine):
        original(engine)
        closed.append(engine)

    def fail(*args):
        raise RuntimeError("cancel diagnostic")

    monkeypatch.setattr(runtime.nar.CachedNAR, "close", close)
    with pytest.raises(RuntimeError, match="cancel diagnostic"):
        synthesize_text_only(model, [2, 3], 3, 42, steps=2, on_progress=fail)
    assert len(closed) == 1 and closed[0].cache == []
    assert closed[0].work_k is None and closed[0].work_v is None


@pytest.mark.parametrize("failure", ["training", "zero_frames", "boolean_frames", "noninteger_seed", "empty_ids", "boolean_ids", "context_overflow"])
def test_invalid_synthesis_contract_fails_before_native_allocation(runtime, model, monkeypatch, failure):
    args = dict(conditioning_ids=[2, 3], frames=5, seed=42)
    if failure == "training": model.train()
    elif failure == "zero_frames": args["frames"] = 0
    elif failure == "boolean_frames": args["frames"] = True
    elif failure == "noninteger_seed": args["seed"] = .5
    elif failure == "empty_ids": args["conditioning_ids"] = []
    elif failure == "boolean_ids": args["conditioning_ids"] = [True]
    else: args["frames"] = 129

    def unexpected(*args, **kwargs):
        raise AssertionError("Invalid input reached native cache allocation")

    monkeypatch.setattr(runtime.nar, "CachedNAR", unexpected)
    with pytest.raises(ValueError):
        synthesize_text_only(model, **args)


@pytest.fixture
def adapter(runtime, model):
    adapted = copy.deepcopy(model)
    with torch.random.fork_rng():
        torch.manual_seed(719)
        runtime.lora.inject_lora(adapted, "nar_attn_mlp", 2, 4, 0.)
        with torch.no_grad():
            for name, parameter in adapted.named_parameters():
                if ".lora_up.weight" in name:
                    parameter.normal_(0., .01)
    adapted.eval()
    loaded = runtime.lora.LoadedLoRA(runtime.lora.lora_state_dict(adapted), {
        "format": runtime.lora.FORMAT_VERSION, "model_id": "yue2",
        "target_preset": "nar_attn_mlp", "rank": "2", "alpha": "4",
    })
    return adapted, loaded


def test_valid_merge_matches_live_lora_and_keeps_ar_projections_unchanged(runtime, model, adapter, tmp_path):
    adapted, _ = adapter
    path = tmp_path / "adapter.safetensors"
    runtime.lora.save_lora(adapted, path, metadata={"model_id": "yue2", "target_preset": "nar_attn_mlp", "rank": 2, "alpha": 4})
    frozen_ar = {name: p.detach().clone() for name, p in model.named_parameters() if ".self_attn." in name}
    merge_acoustic_adapter(model, path)
    expected = synthesize_text_only(adapted, [2, 3, 4, 5], 5, 42, steps=3)
    actual = synthesize_text_only(model, [2, 3, 4, 5], 5, 42, steps=3)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=2e-5)
    for name, parameter in model.named_parameters():
        if name in frozen_ar:
            assert torch.equal(parameter, frozen_ar[name])


@pytest.mark.parametrize("failure", ["missing_pair", "extra_target", "wrong_shape", "nonfinite", "integer_tensor", "wrong_model", "wrong_preset", "wrong_format", "rank_mismatch", "fractional_rank", "nan_alpha", "zero_alpha", "overflow"])
def test_malformed_adapter_is_rejected_before_any_weight_changes(runtime, model, adapter, monkeypatch, failure):
    _, loaded = adapter
    keys = sorted(loaded.tensors)
    last = keys[-1]
    if failure == "missing_pair": loaded.tensors.pop(last)
    elif failure == "extra_target": loaded.tensors["model.layers.0.self_attn.q_proj.lora_up.weight"] = torch.ones(16, 2)
    elif failure == "wrong_shape": loaded.tensors[last] = loaded.tensors[last][:1]
    elif failure == "nonfinite": loaded.tensors[last][0, 0] = float("nan")
    elif failure == "integer_tensor": loaded.tensors[last] = loaded.tensors[last].long()
    elif failure == "wrong_model": loaded.metadata["model_id"] = "another-model"
    elif failure == "wrong_preset": loaded.metadata["target_preset"] = "nar_attn"
    elif failure == "wrong_format": loaded.metadata["format"] = "unknown"
    elif failure == "rank_mismatch": loaded.metadata["rank"] = "8"
    elif failure == "fractional_rank": loaded.metadata["rank"] = "2.5"
    elif failure == "nan_alpha": loaded.metadata["alpha"] = "nan"
    elif failure == "zero_alpha": loaded.metadata["alpha"] = "0"
    else:
        for key in keys[-2:]: loaded.tensors[key].fill_(1e30)
    monkeypatch.setattr(runtime.lora, "load_lora", lambda path: loaded)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(ValueError):
        merge_acoustic_adapter(model, "unused.safetensors")
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
