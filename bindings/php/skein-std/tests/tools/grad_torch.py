# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compares the gradients grad_dump.php wrote (Skein\\grad()) with PyTorch's autograd: every named operation (Float64: both exact up to rounding),
the cross-entropy of the tiny Llama and Qwen3.5 for every parameter (against transformers in Float64; transformers in Float32 alongside, for the scale
of Float32 rounding), and with --train the loss over 50 AdamW steps against torch.optim.AdamW from the same weights on the same data (Float32, CPU).
Run with a Python that has torch, transformers (>= 5) and safetensors:  python grad_torch.py <dump dir> [backend ...]"""
import json, math, os, sys
import torch, torch.nn.functional as F
from safetensors import safe_open

out = sys.argv[1]
backends = sys.argv[2:] or ['reference']
here = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(True)

def load(path):
    with safe_open(path, 'pt') as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata() or {}

def rel(a, b):   # max |a - b| / max |b|
    return ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30)).item()

# ---- the operations ----
def rope_ref(x, pos, theta, rd, il):
    d = x.shape[-1]; rd = rd or d
    inv = torch.tensor([1.0 / theta ** (i / rd) for i in range(0, rd, 2)], dtype=torch.float32)
    ang = torch.tensor(pos, dtype=torch.float32)[:, None] * inv[None, :]          # Float32 angles: rope()'s definition
    if il:
        ang = ang.repeat_interleave(2, -1)
    else:
        ang = torch.cat([ang, ang], -1)
    c, s = ang.cos().double(), ang.sin().double()
    xr, rest = x[..., :rd], x[..., rd:]
    if il:
        p = xr.reshape(*xr.shape[:-1], rd // 2, 2)
        rot = torch.stack([-p[..., 1], p[..., 0]], -1).reshape(xr.shape)
    else:
        rot = torch.cat([-xr[..., rd // 2:], xr[..., :rd // 2]], -1)
    return torch.cat([xr * c + rot * s, rest], -1)

def attn_ref(q, k, v, mask=None):
    g = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(g, 1); v = v.repeat_interleave(g, 1)
    sc = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if mask is not None:
        sc = sc.masked_fill(~mask, float('-inf'))
    return torch.softmax(sc, -1) @ v

def attn_kv_ref(q, k, v, kc, vc, a):
    p, h, hk, w = a['pos'], a['heads'], a['kv_heads'], a['window']
    B, T, _ = q.shape; d = q.shape[-1] // h
    k4 = k.reshape(B, T, hk, d); v4 = v.reshape(B, T, hk, d)
    if a['layout'] == 'positions':
        kc2 = torch.cat([kc[:, :p], k4, kc[:, p + T:]], 1); vc2 = torch.cat([vc[:, :p], v4, vc[:, p + T:]], 1)
        kh, vh = kc2.permute(0, 2, 1, 3), vc2.permute(0, 2, 1, 3)
    else:
        kh = kc2 = torch.cat([kc[:, :, :p], k4.permute(0, 2, 1, 3), kc[:, :, p + T:]], 2)
        vh = vc2 = torch.cat([vc[:, :, :p], v4.permute(0, 2, 1, 3), vc[:, :, p + T:]], 2)
    mx = kh.shape[2]
    qp = p + torch.arange(T)[:, None]; km = torch.arange(mx)[None, :]
    mask = km <= qp
    if w:
        mask = mask & (km > qp - w)
    y = attn_ref(q.reshape(B, T, h, d).permute(0, 2, 1, 3), kh, vh, mask)
    return [y.permute(0, 2, 1, 3).reshape(B, T, h * d), kc2, vc2]

def l2n(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

def gdr_ref(q, k, v, g, beta, state, l2=True):
    """the recurrence of transformers' torch_recurrent_gated_delta_rule, in the dtype given (it rounds to Float32 itself)"""
    r = v.shape[2] // q.shape[2]
    q = q.repeat_interleave(r, 2); k = k.repeat_interleave(r, 2)
    if l2:
        q, k = l2n(q), l2n(k)
    q = q * (1 / math.sqrt(q.shape[-1]))
    S = state; outs = []
    for t in range(q.shape[1]):
        S = S * g[:, t].exp()[..., None, None]
        mem = (S * k[:, t][..., None]).sum(-2)
        delta = (v[:, t] - mem) * beta[:, t][..., None]
        S = S + k[:, t][..., None] * delta[..., None, :]
        outs.append((S * q[:, t][..., None]).sum(-2))
    return [torch.stack(outs, 1), S]

def conv_ref(x, s, w, act):
    xs = torch.cat([s, x.transpose(1, 2)], -1)
    y = F.conv1d(xs, w[:, None, :], groups=w.shape[0])
    if act:
        y = F.silu(y)
    return [y.transpose(1, 2), xs[..., -(w.shape[1] - 1):]]

def op_ref(name, i, a):
    if name == 'rms_norm': return [i['x'] * torch.rsqrt(i['x'].pow(2).mean(-1, keepdim=True) + 1e-6) * i['w']]
    if name == 'rms_norm_offset': return [i['x'] * torch.rsqrt(i['x'].pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + i['w'])]
    if name == 'layer_norm': return [F.layer_norm(i['x'], (i['x'].shape[-1],), i['w'], i['b'], 1e-5)]
    if name == 'softmax': return [torch.softmax(i['x'], -1)]
    if name == 'silu': return [F.silu(i['x'])]
    if name == 'gelu': return [F.gelu(i['x'])]
    if name == 'gelu_tanh': return [F.gelu(i['x'], approximate='tanh')]
    if name == 'softplus': return [F.softplus(i['x'], threshold=1000)]
    if name.startswith('rope'): return [rope_ref(i['x'], [int(p) for p in a['positions'].split(',')], a['theta'], a['rd'], a['interleaved'])]
    if name == 'attention': return [attn_ref(i['q'], i['k'], i['v'])]
    if name == 'attention_masked':
        return [attn_ref(i['q'], i['k'], i['v'], torch.arange(5)[None, :] < torch.arange(3)[:, None] + 3)]
    if name.startswith('attention_kv'): return attn_kv_ref(i['q'], i['k'], i['v'], i['kc'], i['vc'], a)
    if name.startswith('gated_delta_rule'): return gdr_ref(i['q'], i['k'], i['v'], -i['a'].exp(), torch.sigmoid(i['b']), i['s'])
    if name == 'causal_conv1d': return conv_ref(i['x'], i['s'], i['w'], True)
    if name == 'matmul': return [i['a'] @ i['b']]
    if name == 'cross_entropy': return [F.cross_entropy(i['x'], torch.tensor([int(t) for t in a['targets'].split(',')]))]
    raise KeyError(name)

st, meta = load(os.path.join(out, 'ops.safetensors'))
print('operation                         max relative difference of the gradients from PyTorch (Float64)')
worst = 0.0
for name, attrs in meta.items():
    a = json.loads(attrs)
    ins = {k.split('/')[2]: v.clone().requires_grad_(True) for k, v in st.items() if k.startswith(name + '/in/')}
    outs = op_ref(name, ins, a)
    loss = sum((o * st[f'{name}/R/{j}']).sum() for j, o in enumerate(outs))
    gs = torch.autograd.grad(loss, list(ins.values()), allow_unused=True)
    d = {k: rel(st[f'{name}/grad/{k}'], g if g is not None else torch.zeros_like(ins[k])) for k, g in zip(ins, gs)}
    m = max(d.values()); worst = max(worst, m)
    print(f'{name:33s} {m:.2e}   ' + ' '.join(f'{k} {v:.1e}' for k, v in d.items()))
print(f'worst {worst:.2e}')

def op_check(st, name, a):
    ins = {k.split('/')[2]: v.double().clone().requires_grad_(True) for k, v in st.items() if k.startswith(name + '/in/')}
    if not ins: return None
    outs = op_ref(name, {k: (v if v.is_floating_point() else v) for k, v in ins.items()}, a)
    loss = sum((o * st[f'{name}/R/{j}'].double()).sum() for j, o in enumerate(outs))
    gs = torch.autograd.grad(loss, list(ins.values()), allow_unused=True)
    return max(rel(st[f'{name}/grad/{k}'], g if g is not None else torch.zeros_like(ins[k])) for k, g in zip(ins, gs))

gpu = [b for b in backends if b != 'reference' and os.path.exists(os.path.join(out, f'ops.{b}.safetensors'))]
if gpu:
    print('\noperation                         Float32 on the backends: max relative difference of the gradients from PyTorch (Float64, the same rounded inputs)')
    print(' ' * 34 + ''.join(f'{b:>16s}' for b in gpu))
    files = {b: load(os.path.join(out, f'ops.{b}.safetensors'))[0] for b in gpu}
    for name, attrs in meta.items():
        a = json.loads(attrs)
        print(f'{name:33s} ' + ''.join(f'{op_check(files[b], name, a) or float("nan"):16.2e}' for b in gpu))

# ---- the tiny models ----
from transformers import AutoModelForCausalLM
import transformers.models.qwen3_5.modeling_qwen3_5 as q35

def model(name, dtype):
    m = AutoModelForCausalLM.from_pretrained(os.path.join(here, '..', 'data', name), dtype=dtype, attn_implementation='eager')
    for mod in m.modules():   # the torch paths of transformers, on the CPU, in the model's dtype
        if isinstance(mod, q35.Qwen3_5GatedDeltaNet):
            mod.causal_conv1d_fn = None
            mod.chunk_gated_delta_rule = lambda q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw: (
                gdr_ref(q, k, v, g, beta, torch.zeros(q.shape[0], v.shape[2], q.shape[3], v.shape[3], dtype=q.dtype) if initial_state is None else initial_state, use_qk_l2norm_in_kernel)[0], None)
    return m

def ce(m, tokens):
    logits = m(torch.tensor([tokens]), use_cache=False).logits[0]
    return F.cross_entropy(logits[:-1].float() if logits.dtype != torch.float64 else logits[:-1], torch.tensor(tokens[1:]))

for name in ['llama-tiny', 'qwen3_5-tiny']:
    ref = {}
    for dt in [torch.float64, torch.float32]:
        m = model(name, dt)
        tokens = None
        for b in backends:
            p = os.path.join(out, f'{name}.{b}.safetensors')
            if os.path.exists(p):
                tokens = json.loads(load(p)[1]['tokens']); break
        loss = ce(m, tokens)
        loss.backward()
        ref[dt] = (loss.item(), {n: p.grad.clone() for n, p in m.named_parameters()})
    l64, g64 = ref[torch.float64]
    l32, g32 = ref[torch.float32]
    tied = lambda n: 'model.embed_tokens.weight' if n == 'lm_head.weight' else n
    print(f'\n{name}: loss transformers Float64 {l64:.7f}, Float32 {l32:.7f} (gradient of every parameter, max relative difference from Float64; transformers Float32 {max(rel(g32[n], g64[n]) for n in g64):.1e})')
    for b in backends:
        p = os.path.join(out, f'{name}.{b}.safetensors')
        if not os.path.exists(p): continue
        sk, md = load(p)
        diffs = {n: rel(sk[n], g64[n]) for n in g64 if n in sk}
        missing = [n for n in g64 if n not in sk]
        w = max(diffs, key=diffs.get)
        print(f'  {b:16s} loss {sk["loss"].item():.7f} (|diff| {abs(sk["loss"].item() - l64):.1e}), gradients: worst {diffs[w]:.2e} ({w}), median {sorted(diffs.values())[len(diffs) // 2]:.1e}, {len(diffs)} parameters'
              + (f', missing {missing}' if missing else '') + f', {md.get("ms")} ms')
        if 'curve' in md:
            curve = json.loads(md['curve'])
            m = model(name, torch.float32)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            tc = []
            for s in range(50):
                opt.zero_grad(); l = ce(m, tokens); l.backward(); opt.step(); tc.append(l.item())
            m2 = model(name, torch.float32)   # (PyTorch's own mixed precision: the same steps under bfloat16 autocast, the deviation the matmul precisions are measured against)
            opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            ta = []
            for s in range(50):
                opt2.zero_grad()
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    l = ce(m2, tokens)
                l.backward(); opt2.step(); ta.append(l.item())
            da = [abs(x - y) for x, y in zip(ta, tc)]
            print(f'  PyTorch bfloat16 autocast vs Float32: max |difference| {max(da):.2e}, max relative {max(x / y for x, y in zip(da, tc)):.2e}')
            d = [abs(x - y) for x, y in zip(curve, tc)]
            print(f'  {b:16s} 50 AdamW steps: loss {curve[0]:.5f} -> {curve[-1]:.5f}, PyTorch {tc[0]:.5f} -> {tc[-1]:.5f}; max |difference| {max(d):.2e} (step {d.index(max(d)) + 1}), '
                  f'max relative {max(x / y for x, y in zip(d, tc)):.2e}')
            print('    steps 1,10,20,30,40,50  skein ' + ' '.join(f'{curve[i]:.5f}' for i in [0, 9, 19, 29, 39, 49]) + '   torch ' + ' '.join(f'{tc[i]:.5f}' for i in [0, 9, 19, 29, 39, 49]))
