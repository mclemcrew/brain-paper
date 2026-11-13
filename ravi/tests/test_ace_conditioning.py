"""CPU regressions for ACE conditioning; no model weights or GPU required."""
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from ravi.local.ace_conditioning import (
    encode_conditioning, install_decoder_padding_guard, reference_conditioning,
)


class MaskIgnoringDecoder(torch.nn.Module):
    """Model the upstream failure: all supplied encoder positions are consumed."""

    def forward(self, hidden_states, attention_mask, encoder_hidden_states, encoder_attention_mask):
        self.received = encoder_hidden_states, encoder_attention_mask
        return encoder_hidden_states.sum(dim=1)


def inputs(batch=1):
    return dict(hidden_states=torch.zeros(batch, 3, 2), attention_mask=torch.ones(batch, 3),
                encoder_hidden_states=torch.arange(batch * 8, dtype=torch.float32).reshape(batch, 4, 2),
                encoder_attention_mask=torch.tensor([[1, 0, 1, 0]]).expand(batch, -1).clone())


@pytest.mark.parametrize("batch", [1, 2])
def test_masked_conditioning_changes_cannot_change_decoder_output(batch):
    decoder = MaskIgnoringDecoder()
    install_decoder_padding_guard(decoder)
    data = inputs(batch)
    before = decoder(**data)
    data["encoder_hidden_states"][:, [1, 3], :] = 1e8
    assert torch.equal(decoder(**data), before)
    assert decoder.received[0].shape == (batch, 2, 2)
    assert bool(decoder.received[1].all())


def test_compaction_preserves_gradients_and_positional_calls():
    decoder = MaskIgnoringDecoder()
    install_decoder_padding_guard(decoder)
    data = inputs()
    states = data["encoder_hidden_states"].requires_grad_()
    decoder(*data.values()).sum().backward()
    assert torch.equal(states.grad, torch.tensor([[[1., 1.], [0., 0.], [1., 1.], [0., 0.]]]))


def test_all_valid_inputs_are_unchanged_and_hook_is_removable():
    decoder = MaskIgnoringDecoder()
    handle = install_decoder_padding_guard(decoder)
    data = inputs()
    data["encoder_attention_mask"].fill_(1)
    decoder(**data)
    assert decoder.received[0] is data["encoder_hidden_states"]
    assert decoder.received[1] is data["encoder_attention_mask"]
    handle.remove()
    data["encoder_attention_mask"].zero_()
    decoder(**data)
    assert decoder.received[0].shape[1] == 4


@pytest.mark.parametrize("failure", ["different_masks", "latent_padding", "batch_mismatch", "bad_mask", "no_tokens", "mask_shape", "large_batch"])
def test_unsupported_masks_fail_closed(failure):
    decoder = MaskIgnoringDecoder()
    install_decoder_padding_guard(decoder)
    data = inputs(2 if failure == "different_masks" else 3 if failure == "large_batch" else 1)
    if failure == "different_masks": data["encoder_attention_mask"][1, 0] = 0
    if failure == "latent_padding": data["attention_mask"][0, -1] = 0
    if failure == "batch_mismatch": data["hidden_states"] = torch.zeros(2, 3, 2)
    if failure == "bad_mask": data["encoder_attention_mask"][0, 0] = 2
    if failure == "no_tokens": data["encoder_attention_mask"].zero_()
    if failure == "mask_shape": data["encoder_attention_mask"] = torch.ones(1, 3)
    with pytest.raises(ValueError): decoder(**data)


@pytest.fixture
def official_runtime(monkeypatch):
    runtime = Path(__file__).resolve().parents[2] / ".local-runtime" / "ACE-Step-1.5"
    if not runtime.exists():
        pytest.skip("Pinned ACE runtime is optional")
    monkeypatch.syspath_prepend(str(runtime.resolve()))


def test_official_handler_contract_has_wrapped_lyrics_and_no_padding(official_runtime):
    class Tokenizer:
        pad_token_id = 0

        def __init__(self): self.calls = []

        def __call__(self, text, **kwargs):
            self.calls.append((text, kwargs))
            ids = torch.tensor([[ord(c) % 256 for c in text[:kwargs["max_length"]]]])
            return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(256, 2)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.embed_tokens(input_ids))

    tokenizer = Tokenizer()
    text, mask, lyrics, lyric_mask = encode_conditioning(
        Encoder(), tokenizer, "Quiet piano", 30, "cpu", torch.float32,
        metadata={"bpm": "", "source": {"private_path": "not-for-the-prompt"}},
    )
    assert tokenizer.calls[1][0] == "# Languages\nen\n\n# Lyric\n[Instrumental]<|endoftext|>"
    assert all(call[1]["padding"] == "longest" for call in tokenizer.calls)
    assert "- bpm: N/A" in tokenizer.calls[0][0]
    assert "not-for-the-prompt" not in tokenizer.calls[0][0]
    assert mask.dtype == lyric_mask.dtype == torch.bool
    assert bool(mask.all()) and bool(lyric_mask.all())
    assert text.shape[1] == mask.shape[1] and lyrics.shape[1] == lyric_mask.shape[1]
    assert not text.is_inference() and not lyrics.is_inference()
    # Frozen features must be legal inputs to a trainable projection.
    projection = torch.nn.Linear(2, 1)
    (projection(text).sum() + projection(lyrics).sum()).backward()
    assert projection.weight.grad is not None


def test_official_no_reference_uses_learned_silence(official_runtime):
    silence = torch.arange(800 * 64, dtype=torch.float32).reshape(1, 800, 64)
    reference, order = reference_conditioning(silence)
    assert torch.equal(reference, silence[:, :750])
    assert order.dtype == torch.long and order.tolist() == [0]
    with pytest.raises(ValueError, match="learned silence"):
        reference_conditioning(torch.zeros(1, 1, 64))
