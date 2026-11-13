"""CPU parity between acoustic training and native YuE2 text-only inference."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")


@pytest.fixture
def runtime(monkeypatch):
    root = Path(__file__).resolve().parents[2] / ".local-runtime"
    source, trainer = root / "YuE2/src", root / "YuE2-Trainer"
    if not (source / "yue2/modeling_yue2.py").is_file() or not (trainer / "trainer_core/train.py").is_file():
        pytest.skip("Pinned YuE2 inference and training runtimes are optional")
    monkeypatch.syspath_prepend(str(source.resolve()))
    monkeypatch.syspath_prepend(str(trainer.resolve()))
    return SimpleNamespace(modeling=import_module("yue2.modeling_yue2"), nar=import_module("yue2.nar"),
                           training=import_module("trainer_core.train"), lora=import_module("trainer_core.lora"))


@pytest.fixture
def tiny_model(runtime):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(173)
        config = runtime.modeling.YuE2Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=4, vocab_size=32,
            max_position_embeddings=128, latent_dim=64, vae_latent_dim=64, max_latent_frames=128)
        model = runtime.modeling.YuE2ForCausalLM(config).eval()
    try:
        yield model
    finally:
        torch.set_num_threads(threads)


def install_nonzero_adapter(runtime, model):
    # Zero-initialized LoRA would only test the base model twice.
    with torch.random.fork_rng():
        torch.manual_seed(719)
        runtime.lora.inject_lora(model, "nar_attn_mlp", 2, 4, 0.)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if ".lora_up.weight" in name:
                    parameter.normal_(0., .01)
    model.eval()


@pytest.mark.parametrize("adapted", [False, True], ids=["base", "nonzero-lora"])
@pytest.mark.parametrize("raw_t", [20., 0., -2.3], ids=["noise-end", "midpoint", "data-end"])
def test_training_velocity_matches_native_cached_text_only_inference(runtime, tiny_model, adapted, raw_t):
    if adapted:
        install_nonzero_adapter(runtime, tiny_model)
    # IDs stand for a complete text prefix plus MUSIC_END. Both forwards see
    # exactly the same tokens, including the same NAR boundary positions.
    conditioning = [2, 3, 4, 5]
    latent = torch.randn((5, 64), generator=torch.Generator().manual_seed(42))
    protocol = SimpleNamespace(LATENT_START=0, LATENT_END=1)
    predicted = runtime.training.training_velocity(tiny_model, conditioning, latent, raw_t,
                                                   runtime.training.MaskCache(), protocol)
    engine = runtime.nar.CachedNAR(tiny_model, runtime.nar.Chunk(conditioning, latent))
    try:
        native = engine.velocity(latent, raw_t)
    finally:
        engine.close()
    torch.testing.assert_close(predicted, native, atol=1e-6, rtol=2e-5)


def test_matched_text_only_training_reaches_lora_and_keeps_base_frozen(runtime, tiny_model):
    install_nonzero_adapter(runtime, tiny_model)
    latent = torch.randn((5, 64), generator=torch.Generator().manual_seed(91))
    predicted = runtime.training.training_velocity(tiny_model, [2, 3, 4, 5], latent, 0.,
        runtime.training.MaskCache(), SimpleNamespace(LATENT_START=0, LATENT_END=1))
    predicted.square().mean().backward()
    gradients = [p.grad for name, p in tiny_model.named_parameters() if ".lora_up.weight" in name]
    assert len(gradients) == 14
    assert all(g is not None and torch.isfinite(g).all() and torch.count_nonzero(g) > 0 for g in gradients)
    assert all(p.grad is None for p in tiny_model.parameters() if not p.requires_grad)
