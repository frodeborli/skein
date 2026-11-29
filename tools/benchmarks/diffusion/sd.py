# SPDX-License-Identifier: MIT OR Apache-2.0
# sd.py <model dir> [size=512] [runs=3] [dtype=fp16|fp32] [mode=eager|compile] [channels_last=0|1]: PyTorch/diffusers' times of the parts sd.php
# times (the text encoder of two prompts, the UNet's noise prediction of a batch of two, one denoising step with classifier-free guidance: that pass
# and an update, the VAE's
# decoder), each run once before it is timed, torch.cuda.synchronize() around each; attention is torch's scaled_dot_product_attention
# (diffusers' default processor). Prints the median in ms and torch's peak memory.
import sys, time, statistics, torch
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

d, size, runs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 512, int(sys.argv[3]) if len(sys.argv) > 3 else 3
dt = torch.float16 if (sys.argv[4] if len(sys.argv) > 4 else 'fp16') == 'fp16' else torch.float32
mode = sys.argv[5] if len(sys.argv) > 5 else 'eager'
cl = len(sys.argv) > 6 and sys.argv[6] == '1'
xl = 'text_encoder_2' in open(d + '/model_index.json').read()
pipe = StableDiffusionXLPipeline.from_pretrained(d, torch_dtype=dt, variant='fp16') if xl else StableDiffusionPipeline.from_pretrained(d, torch_dtype=dt, safety_checker=None, feature_extractor=None)
pipe = pipe.to('cuda')
unet, vae, te = pipe.unet, pipe.vae, pipe.text_encoder
if cl:
    unet.to(memory_format=torch.channels_last); vae.to(memory_format=torch.channels_last)
if mode == 'compile':
    unet = torch.compile(unet); vae.decoder = torch.compile(vae.decoder)

def timed(what, f):
    torch.cuda.synchronize(); t0 = time.perf_counter(); f(); torch.cuda.synchronize(); first = time.perf_counter() - t0
    if mode == 'compile': f(); torch.cuda.synchronize()
    ts = []
    for _ in range(runs):
        torch.cuda.synchronize(); t0 = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    print('%-10s first %8.1f ms, median %8.1f ms (min %.1f, max %.1f)' % (what, first * 1e3, statistics.median(ts) * 1e3, min(ts) * 1e3, max(ts) * 1e3), flush=True)

with torch.inference_mode():
    ids = pipe.tokenizer(['', 'a red apple on a wooden table, studio photo'], padding='max_length', max_length=77, return_tensors='pt').input_ids.cuda()
    timed('text', lambda: te(ids)[0])
    g = torch.Generator('cuda').manual_seed(1)
    x = torch.randn(1, 4, size // 8, size // 8, generator=g, device='cuda', dtype=dt)
    if xl:
        hidden = torch.randn(2, 77, 2048, generator=g, device='cuda', dtype=dt)
        added = {'text_embeds': torch.randn(2, 1280, generator=g, device='cuda', dtype=dt), 'time_ids': torch.tensor([[size, size, 0, 0, size, size]] * 2, device='cuda', dtype=dt)}
    else:
        hidden = te(ids)[0]; added = None
    t = torch.tensor(961, device='cuda')
    x2 = torch.cat([x, x])
    timed('unet b2', lambda: unet(x2, t, encoder_hidden_states=hidden, added_cond_kwargs=added).sample)
    def step():
        e = unet(torch.cat([x, x]), t, encoder_hidden_states=hidden, added_cond_kwargs=added).sample
        eu, ec = e.chunk(2)
        e = eu + 7.5 * (ec - eu)
        return x - 0.1 * e
    timed('unet step', step)
    z = x / vae.config.scaling_factor
    timed('vae', lambda: vae.decode(z).sample)
print('torch %s, peak memory %.0f MiB' % (torch.__version__, torch.cuda.max_memory_allocated() / 2**20))
