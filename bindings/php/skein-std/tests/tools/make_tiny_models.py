# SPDX-License-Identifier: MIT OR Apache-2.0
"""Writes tiny random models (Qwen3.5 text, Llama) with transformers and the logits transformers gives for a fixed token sequence: the regression data of the model tests.
Run with a Python that has torch and transformers (>= 5): python make_tiny_models.py <output dir>"""
import json, sys, os, torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

out = sys.argv[1]
torch.manual_seed(7)
tokens = [5, 17, 3, 42, 8, 99, 1, 23, 64, 7, 12]

def dump(name, model, cfg_extra):
    d = os.path.join(out, name)
    model = model.float().eval()
    model.save_pretrained(d, safe_serialization=True)
    with torch.no_grad():
        logits = model(torch.tensor([tokens])).logits[0]
    json.dump({'tokens': tokens, 'last_logits': logits[-1].tolist(), 'argmax': logits.argmax(-1).tolist(), 'first_logits': logits[0].tolist()}, open(os.path.join(d, 'expected.json'), 'w'))
    print(name, 'ok', [f for f in os.listdir(d)])

q = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                      layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'], linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
                      linear_num_key_heads=2, linear_num_value_heads=4, rms_norm_eps=1e-6, tie_word_embeddings=False,
                      rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.25, 'mrope_section': [1, 1, 2], 'mrope_interleaved': True}, max_position_embeddings=256)
m = Qwen3_5ForCausalLM(q)
for n, p in m.named_parameters():
    if n.endswith('A_log'):
        torch.nn.init.uniform_(p, -1.0, 1.0)      # random gates, so that the recurrence matters
    elif n.endswith('dt_bias'):
        torch.nn.init.uniform_(p, -1.0, 1.0)
    elif 'norm.weight' in n and 'linear_attn' not in n:
        torch.nn.init.normal_(p, 0.0, 0.2)
dump('qwen3_5-tiny', m, {})

l = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, tie_word_embeddings=True, rope_theta=10000.0, max_position_embeddings=256)
dump('llama-tiny', LlamaForCausalLM(l), {})
