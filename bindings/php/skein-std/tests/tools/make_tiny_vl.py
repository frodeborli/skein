# (widen round 1) tests/data/qwen3_5-vl-tiny: a random Qwen3_5ForConditionalGeneration (a tiny text model and vision tower) and transformers'
# values on one image: the processor's patches, the tower's embeddings, the M-RoPE positions, the last token's logits and 6 greedy tokens.
# run: ~/vllm-env/bin/python tests/tools/make_tiny_vl.py   (transformers 5.14, torch 2.11, torchvision); then mmproj.gguf:
#   python ~/llama.cpp/convert_hf_to_gguf.py tests/data/qwen3_5-vl-tiny --outtype f32 --mmproj --outfile tests/data/qwen3_5-vl-tiny/mmproj.gguf
import os, json, torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from safetensors.torch import save_file

torch.manual_seed(5)
d = os.path.join(os.path.dirname(__file__), '..', 'data', 'qwen3_5-vl-tiny')
os.makedirs(d, exist_ok=True)
text = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
            layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'], max_position_embeddings=256,
            rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.25, 'mrope_section': [1, 1, 2], 'mrope_interleaved': True})
vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, patch_size=4, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=64,
              num_position_embeddings=16, in_channels=3, hidden_act='gelu_pytorch_tanh', deepstack_visual_indexes=[])
cfg = Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123)
m = Qwen3_5ForConditionalGeneration(cfg).eval()
with torch.no_grad():   # (the default initialisation leaves the norms at 1 and the biases at 0: random ones, so that both are tested)
    for n, p in m.named_parameters():
        if 'visual' in n and (n.endswith('bias') or 'norm' in n): p.add_(torch.randn_like(p) * 0.1)
m.save_pretrained(d, safe_serialization=True)
pp = dict(size={'shortest_edge': 64, 'longest_edge': 24 * 24}, patch_size=4, temporal_patch_size=2, merge_size=2, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
json.dump(pp | {'image_processor_type': 'Qwen2VLImageProcessorFast'}, open(os.path.join(d, 'preprocessor_config.json'), 'w'), indent=1)
proc = Qwen2VLImageProcessor(**pp)
img = torch.randint(0, 256, (3, 30, 45), dtype=torch.uint8)   # (resized to 16 x 32: 4 x 8 patches, 2 x 4 tokens; downscaled: the antialiased filter)
px = proc(images=[img], return_tensors='pt')
grid = px['image_grid_thw']
n = int(grid.prod() // 4)
ids = [5, 9, 122] + [120] * n + [123, 17, 33, 64]
inp = torch.tensor([ids])
mm = (inp == 120).int()
with torch.no_grad():
    vis = m.model.visual(px['pixel_values'], grid_thw=grid)
    pos = m.model.compute_3d_position_ids(input_ids=inp, inputs_embeds=None, image_grid_thw=grid, mm_token_type_ids=mm)
    m.model.rope_deltas = None
    logits = m(input_ids=inp, pixel_values=px['pixel_values'], image_grid_thw=grid, mm_token_type_ids=mm).logits
    m.model.rope_deltas = None
    gen = m.generate(input_ids=inp, pixel_values=px['pixel_values'], image_grid_thw=grid, mm_token_type_ids=mm, max_new_tokens=6, do_sample=False,
                     attention_mask=torch.ones_like(inp))
save_file({'image': img.permute(1, 2, 0).contiguous(), 'pixel_values': px['pixel_values'].float().contiguous(), 'grid_thw': grid.contiguous(),
           'input_ids': inp[0].contiguous(), 'positions': pos[:, 0, :].contiguous(), 'vision_embeds': vis.pooler_output.float().contiguous(),
           'logits_last': logits[0, -1].float().contiguous(), 'tokens': gen[0, len(ids):].contiguous()}, os.path.join(d, 'expected.safetensors'))
print('grid', grid.tolist(), 'tokens', gen[0, len(ids):].tolist())
