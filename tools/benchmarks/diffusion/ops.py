# SPDX-License-Identifier: MIT OR Apache-2.0
# ops.py [filter] [dtype=fp16|fp32] [channels_last=0|1]: PyTorch's times of the operations ops.php times (same names and shapes), each run 3 times
# before 20 timed runs with torch.cuda.synchronize() (the median, ms). fp32: TF32 allowed for convolutions (torch's default) and matmul
# precision 'high'. Attention: torch's scaled_dot_product_attention.
import re, sys, time, statistics, math, torch
import torch.nn.functional as F

flt = sys.argv[1] if len(sys.argv) > 1 else ''
dt = torch.float32 if (len(sys.argv) > 2 and sys.argv[2] == 'fp32') else torch.float16
cl = len(sys.argv) > 3 and sys.argv[3] == '1'
torch.set_float32_matmul_precision('high')
dev = 'cuda'
def rnd(*s): return torch.rand(*s, device=dev, dtype=torch.float32).sub_(0.5).mul_(2).to(dt)
cases = {}
def conv(name, n, c, o, hw, k, stride=1):
    w, b = rnd(o, c, k, k) / math.sqrt(c * k * k), rnd(o)
    if cl: w = w.contiguous(memory_format=torch.channels_last)
    cases['conv%dx%d%s %s [%d, %d->%d, %d, %d]' % (k, k, 's%d' % stride if stride > 1 else '', name, n, c, o, hw, hw)] = ((n, c, hw, hw), lambda x: F.conv2d(x, w, b, stride, k // 2))
def gn(name, n, c, hw):
    w, b = rnd(c), rnd(c)
    cases['group_norm+silu %s [%d, %d, %d, %d]' % (name, n, c, hw, hw)] = ((n, c, hw, hw), lambda x: F.silu(F.group_norm(x, 32, w, b, 1e-5)))
def attn(name, n, heads, t, s, d):
    k = None if s == t else rnd(n, heads, s, d)
    cases['attention %s [%d, %d heads, %d x %d, %d]' % (name, n, heads, t, s, d)] = ((n, heads, t, d), lambda q: F.scaled_dot_product_attention(q, q if k is None else k, q if k is None else k))
for m, n, c, hw in [('sd15', 2, 320, 64), ('sd15', 2, 640, 32), ('sd15', 2, 1280, 16), ('sd15', 2, 1280, 8), ('sdxl', 2, 320, 128), ('sdxl', 2, 640, 64), ('sdxl', 2, 1280, 32),
                    ('vae', 1, 512, 64), ('vae', 1, 512, 128), ('vae', 1, 512, 256), ('vae', 1, 256, 512), ('vae', 1, 128, 512), ('vae', 1, 128, 1024), ('vae', 1, 256, 1024)]:
    conv(m, n, c, c, hw, 3); gn(m, n, c, hw)
conv('sd15 up', 2, 960, 320, 64, 3); conv('sd15 shortcut', 2, 960, 320, 64, 1); conv('sdxl up', 2, 960, 320, 128, 3); conv('sdxl down', 2, 320, 320, 128, 3, 2); conv('sdxl 1x1', 2, 1920, 640, 64, 1)
conv('sd15 in', 2, 4, 320, 64, 3); conv('vae out', 1, 128, 3, 1024, 3)
attn('sd15 self', 2, 8, 4096, 4096, 40); attn('sd15 self', 2, 8, 1024, 1024, 80); attn('sd15 self', 2, 8, 256, 256, 160); attn('sd15 cross', 2, 8, 4096, 77, 40)
attn('sdxl self', 2, 10, 4096, 4096, 64); attn('sdxl self', 2, 20, 1024, 1024, 64); attn('sdxl cross', 2, 10, 4096, 77, 64); attn('sdxl cross', 2, 20, 1024, 77, 64)
attn('vae self', 1, 1, 4096, 4096, 512); attn('vae self', 1, 1, 16384, 16384, 512)
for m, n, c, hw in [('sd15', 2, 320, 64), ('sdxl', 2, 640, 64), ('vae', 1, 512, 256), ('vae', 1, 256, 512)]:
    cases['upsample x2 %s [%d, %d, %d, %d]' % (m, n, c, hw, hw)] = ((n, c, hw, hw), lambda x: F.interpolate(x, scale_factor=2.0, mode='nearest'))
def lin(n, t, c):
    w, b, w8, b8, lw, lb = rnd(c, c) / math.sqrt(c), rnd(c), rnd(8 * c, c) / math.sqrt(c), rnd(8 * c), rnd(c), rnd(c)
    def geglu(x):
        a, g = F.linear(x, w8, b8).chunk(2, dim=-1)
        return a * F.gelu(g)
    return (lambda x: F.layer_norm(x, (c,), lw, lb, 1e-5)), (lambda x: F.linear(x, w, b)), geglu
for m, n, t, c in [('sd15', 2, 4096, 320), ('sdxl', 2, 4096, 640), ('sdxl', 2, 1024, 1280)]:
    a, b, g = lin(n, t, c)
    cases['layer_norm %s [%d, %d, %d]' % (m, n, t, c)] = ((n, t, c), a)
    cases['linear %s [%d, %d, %d->%d]' % (m, n, t, c, c)] = ((n, t, c), b)
    cases['geglu %s [%d, %d, %d->%d]' % (m, n, t, c, 4 * c)] = ((n, t, c), g)
print('%-52s %10s' % ('operation (torch %s, %s%s)' % (torch.__version__, 'fp16' if dt == torch.float16 else 'fp32', ', channels_last' if cl else ''), 'median ms'))
with torch.inference_mode():
    for name, (shape, f) in cases.items():
        if flt and not re.search(flt, name): continue
        x = rnd(*shape)
        if cl and len(shape) == 4 and not name.startswith('attention'): x = x.contiguous(memory_format=torch.channels_last)
        try:
            for _ in range(3): f(x)
            ts = []
            for _ in range(20):
                torch.cuda.synchronize(); t0 = time.perf_counter(); y = f(x); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
            print('%-52s %10.3f' % (name, statistics.median(ts)), flush=True)
        except Exception as e:
            print('%-52s %s' % (name, str(e)[:120]), flush=True)
        del x; torch.cuda.empty_cache()
