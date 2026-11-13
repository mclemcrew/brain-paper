"""Shared ACE handler conditioning and protection against XL's lost masks.

The pinned XL decoder discards its incoming attention masks. Keep single-item
training and inference on the official handler's tokenization contract, and
remove masked encoder positions before they can reach that decoder.
"""
from __future__ import annotations

import inspect


CONDITIONING_CONTRACT = "ace-handler-conditioning-v1"


def _handler():
    # Imports stay lazy: the optional, pinned ACE runtime is installed by setup.
    from acestep.core.generation.handler.prompt_utils import PromptMixin
    from acestep.core.generation.handler.metadata_utils import MetadataMixin
    from acestep.core.generation.handler.conditioning_text import ConditioningTextMixin
    from acestep.core.generation.handler.conditioning_embed import ConditioningEmbedMixin

    class Handler(PromptMixin, MetadataMixin, ConditioningTextMixin, ConditioningEmbedMixin):
        pass

    return Handler()


def encode_conditioning(text_encoder, text_tokenizer, caption, duration, device, dtype,
                        *, lyrics="[Instrumental]", language="en", metadata=None):
    """Return text, text mask, lyric embeddings, lyric mask for one example.

    Uses the official inference handler's prompt formatting, wrapped lyrics,
    variable-length tokenization and boolean masks. Caller owns encoder loading
    and residency. Returned tensors are ordinary detached tensors, suitable for
    frozen preprocessing followed by gradient-enabled decoder training.
    """
    import torch
    from acestep.constants import DEFAULT_DIT_INSTRUCTION

    host = _handler()
    host.text_encoder, host.text_tokenizer = text_encoder, text_tokenizer
    host.device, host.dtype = device, dtype
    source = metadata or {}
    # Match the handler's prepare_metadata defaults. Dataset records also carry
    # paths/captions/provenance; only musical metadata belongs in this prompt.
    metas = {
        "bpm": source.get("bpm") or source.get("tempo") or "N/A",
        "timesignature": source.get("timesignature") or source.get("time_signature") or "N/A",
        "keyscale": source.get("keyscale") or source.get("key") or source.get("scale") or "N/A",
        "duration": duration,
    }
    values = host._prepare_text_conditioning_inputs(
        1, [DEFAULT_DIT_INSTRUCTION], [caption], [lyrics], host._parse_metas([metas]),
        [language], 1.,
    )
    _, text_ids, text_mask, lyric_ids, lyric_mask, _, _ = values
    with torch.no_grad():
        # Upstream embedding helpers use inference_mode internally. Clone after
        # they return so these outputs can safely feed trainable modules later.
        text = host.infer_text_embeddings(text_ids.to(device)).to(dtype).clone()
        lyric = host.infer_lyric_embeddings(lyric_ids.to(device)).to(dtype).clone()
    return text, text_mask.to(device=device, dtype=torch.bool), lyric, lyric_mask.to(device=device, dtype=torch.bool)


def reference_conditioning(silence_latent):
    """Return the official no-reference conditioning (learned silence750, order).

    Accepts [T,64] or [1,T,64] silence latents already on the desired device.
    A short or incorrectly oriented silence tensor is an error, not a zero-fill
    fallback: zero latents do not represent the model's learned silence.
    """
    import torch

    if silence_latent.ndim == 2:
        silence_latent = silence_latent.unsqueeze(0)
    if (silence_latent.ndim != 3 or silence_latent.shape[0] != 1
            or silence_latent.shape[1] < 750 or silence_latent.shape[2] != 64):
        raise ValueError("ACE reference requires learned silence shaped [1,T>=750,64]")
    host = _handler()
    host.silence_latent = silence_latent
    host.device, host.dtype = silence_latent.device, silence_latent.dtype
    host._ensure_silence_latent_on_device = lambda: None
    return host.infer_refer_latent([[torch.zeros(1, device=host.device)]])


def install_decoder_padding_guard(decoder):
    """Install and return a removable hook on the unwrapped ACE decoder.

    Compacts encoder states using their mask without detaching gradients. One
    example or a two-row CFG batch with identical masks is supported. Unequal
    masks, invalid masks, and masked latent frames fail closed. Install before
    wrapping the decoder with PEFT; that preserves this hook on the base module.
    All-valid conditioning is passed through without changing tensor identity.
    """
    import torch

    signature = inspect.signature(decoder.forward)
    required = {"hidden_states", "attention_mask", "encoder_hidden_states", "encoder_attention_mask"}
    if not required.issubset(signature.parameters):
        raise ValueError("Install the ACE padding guard on the unwrapped decoder")

    def binary_mask(mask, shape, name):
        if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != tuple(shape):
            raise ValueError(f"ACE {name} shape does not match its states")
        if not bool(torch.all((mask == 0) | (mask == 1))):
            raise ValueError(f"ACE {name} must contain only zero or one")
        return mask.bool()

    def guard(module, args, kwargs):
        bound = signature.bind(*args, **kwargs)
        states = bound.arguments.get("encoder_hidden_states")
        if not isinstance(states, torch.Tensor) or states.ndim != 3 or states.shape[0] not in (1, 2):
            raise ValueError("ACE padding guard supports batch one or paired CFG only")
        mask = binary_mask(bound.arguments.get("encoder_attention_mask"), states.shape[:2], "encoder mask")
        if mask.device != states.device:
            raise ValueError("ACE encoder mask and states must share a device")
        if not bool(torch.all(mask == mask[:1])):
            raise ValueError("ACE padding guard requires identical encoder masks across a CFG batch")
        if not bool(mask[0].any()):
            raise ValueError("ACE conditioning must have at least one valid token")
        hidden = bound.arguments.get("hidden_states")
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[0] != states.shape[0]:
            raise ValueError("ACE latent and encoder batches must match")
        latent_mask = bound.arguments.get("attention_mask")
        if latent_mask is not None:
            valid_latents = binary_mask(latent_mask, hidden.shape[:2], "latent mask")
            if not bool(valid_latents.all()):
                raise ValueError("ACE upstream decoder cannot safely handle latent padding")
        if bool(mask.all()):
            return None
        bound.arguments["encoder_hidden_states"] = states[:, mask[0], :]
        original_mask = bound.arguments["encoder_attention_mask"]
        bound.arguments["encoder_attention_mask"] = original_mask[:, mask[0]]
        return bound.args, bound.kwargs

    return decoder.register_forward_pre_hook(guard, with_kwargs=True)
