"""CPU-only checks of pinned optional APIs, NAR gradients and adapter reload.

This is a tiny random-model regression check, not a full-weight Mac benchmark.
"""
import copy
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/".local-runtime/YuE2/src"))
sys.path.insert(0, str(ROOT/".local-runtime/YuE2-Trainer"))

import torch
from yue2 import modeling_yue2 as m, protocol as p
from trainer_core import lora
from trainer_core.train import training_velocity, MaskCache
from ravi.local.yue_backend import checkpoint_layers


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg = m.YuE2Config(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, intermediate_size=32, max_latent_frames=64)
    model = m.YuE2ForCausalLM(cfg).float().eval()
    original = copy.deepcopy(model)
    ids, z = [1, 2, p.MUSIC_END], torch.randn(4,64)
    tokens = torch.tensor([ids + [p.LATENT_START]*5 + [p.LATENT_END]])
    ar = torch.arange(tokens.shape[1])[None] < len(ids)
    content = ~ar.clone(); content[:,len(ids)] = False; content[:,-1] = False
    expected = model.nar_velocity(tokens, ar, ~ar, content, z, .3)
    actual = training_velocity(model, ids, z, .3, MaskCache(), p)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    lora.inject_lora(model, "nar_attn_mlp", 2, 4, 0.)
    checkpoint_layers(model)
    model.train()
    optimizer = torch.optim.AdamW(lora.trainable_parameters(model), lr=.01)
    before = training_velocity(model, ids, z, .3, MaskCache(), p).detach()
    for _ in range(3):
        optimizer.zero_grad()
        output = training_velocity(model, ids, z, .3, MaskCache(), p)
        loss = (output-z).square().mean(); loss.backward(); optimizer.step()
    after = training_velocity(model, ids, z, .3, MaskCache(), p).detach()
    assert not torch.equal(before,after)
    assert all(param.grad is None for name,param in model.named_parameters() if "lora_" not in name)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"adapter.safetensors"
        lora.save_lora(model,path,metadata={"rank":2,"alpha":4})
        loaded = lora.load_lora(path)
        original.load_state_dict(lora.merge_lora_into_state_dict(original.state_dict(),loaded),strict=True)
        reloaded = training_velocity(original,ids,z,.3,MaskCache(),p)
        torch.testing.assert_close(reloaded,after,atol=1e-5,rtol=1e-4)
    print(json.dumps({"cpu_tiny_model": "passed", "gradient_forward_matches_reference": True,
        "frozen_base_gradients": True, "checkpoint_recomputation": True, "adapter_save_reload": True,
        "full_weight_mps_feasibility": "pending"}))


if __name__ == "__main__": main()
