# SPDX-License-Identifier: MIT OR Apache-2.0
# unet_ref.py <model dir> <out.safetensors> [size=512] [dtype=fp32|fp16]: diffusers' UNet noise prediction (a batch of two) and VAE decode of fixed
# random inputs, written with the inputs: what unet_check.php compares Skein's against. Float32 on the GPU by default (TF32 off: the reference).
import sys, torch
from safetensors.torch import save_file
from diffusers import UNet2DConditionModel, AutoencoderKL

d, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 512
half = len(sys.argv) > 4 and sys.argv[4] == 'fp16'
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
import os
var = 'fp16' if os.path.exists(d + '/unet/diffusion_pytorch_model.fp16.safetensors') else None
unet = UNet2DConditionModel.from_pretrained(d, subfolder='unet', variant=var, torch_dtype=torch.float16 if half else torch.float32).cuda()
vae = AutoencoderKL.from_pretrained(d, subfolder='vae', variant=var, torch_dtype=torch.float16 if half else torch.float32).cuda()
c = unet.config
g = torch.Generator().manual_seed(11)
t = {'x': torch.randn(2, c.in_channels, size // 8, size // 8, generator=g), 't': torch.tensor([961.0, 441.0]), 'hidden': torch.randn(2, 77, c.cross_attention_dim, generator=g)}
added = None
if c.addition_embed_type == 'text_time':
    t['text_embeds'] = torch.randn(2, c.projection_class_embeddings_input_dim - 6 * c.addition_time_embed_dim, generator=g)
    t['time_ids'] = torch.tensor([[size, size, 0, 0, size, size], [size, size, 8, 16, size, size]], dtype=torch.float32)
    added = {'text_embeds': t['text_embeds'].cuda().to(unet.dtype), 'time_ids': t['time_ids'].cuda().to(unet.dtype)}
with torch.inference_mode():
    t['noise'] = unet(t['x'].cuda().to(unet.dtype), t['t'].cuda(), encoder_hidden_states=t['hidden'].cuda().to(unet.dtype), added_cond_kwargs=added).sample.float().cpu()
    t['z'] = torch.randn(1, vae.config.latent_channels, size // 8, size // 8, generator=g)
    t['image'] = vae.decode(t['z'].cuda().to(vae.dtype) / vae.config.scaling_factor).sample.float().cpu()
save_file({k: v.contiguous() for k, v in t.items()}, out)
print('wrote', out, {k: tuple(v.shape) for k, v in t.items()})
