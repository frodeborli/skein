# SPDX-License-Identifier: MIT OR Apache-2.0
"""The reference values of skein-std's training toolkit from PyTorch: optimizer and schedule trajectories on a toy problem (the same initial values and
data), clipping, and conv1d/conv2d values and gradients. Writes tests/data/toolkit-torch.json, which ToolkitTest.php compares Skein against.
Run with a Python that has torch: python -I toolkit_torch.py <out.json>"""
import json, math, sys
import torch, torch.nn.functional as F

torch.manual_seed(0)
dt = torch.float64   # (Float64: the comparison is of the definitions; Skein runs it in Float64 too)
X = torch.randn(16, 6, dtype=dt); Y = torch.randn(16, 3, dtype=dt)
init = {'w1': torch.randn(8, 6, dtype=dt) * 0.5, 'b1': torch.randn(8, dtype=dt) * 0.1, 'w2': torch.randn(3, 8, dtype=dt) * 0.5, 'b2': torch.randn(3, dtype=dt) * 0.1}

def loss_of(p, x=X, y=Y):
    h = torch.tanh(x @ p['w1'].T + p['b1'])
    return ((h @ p['w2'].T + p['b2'] - y) ** 2).mean()

class Lion(torch.optim.Optimizer):   # lion-pytorch's update
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                st = self.state[p]
                if 'm' not in st: st['m'] = torch.zeros_like(p)
                m = st['m']; b1, b2 = g['betas']
                p.mul_(1 - g['lr'] * g['weight_decay'])
                p.add_((m * b1 + p.grad * (1 - b1)).sign(), alpha=-g['lr'])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)

def run(name, make_opt, steps=15, sched=None, clip=None):
    p = {k: v.clone().requires_grad_(True) for k, v in init.items()}
    opt = make_opt(list(p.values()))
    s = sched(opt) if sched else None
    losses, lrs = [], []
    for _ in range(steps):
        lrs.append(opt.param_groups[0]['lr'])
        opt.zero_grad()
        l = loss_of(p); l.backward()
        if clip is not None: torch.nn.utils.clip_grad_norm_(list(p.values()), clip)
        opt.step()
        if s: s.step()
        losses.append(l.item())
    return {'losses': losses, 'lrs': lrs, 'final': {k: v.detach().reshape(-1).tolist() for k, v in p.items()}}

out = {'init': {k: v.reshape(-1).tolist() for k, v in init.items()}, 'shapes': {k: list(v.shape) for k, v in init.items()}, 'x': X.reshape(-1).tolist(), 'y': Y.reshape(-1).tolist(), 'runs': {}}
R = out['runs']
R['sgd'] = run('sgd', lambda ps: torch.optim.SGD(ps, lr=0.1))
R['sgd_momentum'] = run('m', lambda ps: torch.optim.SGD(ps, lr=0.05, momentum=0.9, dampening=0.1, weight_decay=1e-2))
R['sgd_nesterov'] = run('n', lambda ps: torch.optim.SGD(ps, lr=0.05, momentum=0.9, nesterov=True))
R['adam'] = run('adam', lambda ps: torch.optim.Adam(ps, lr=1e-2, weight_decay=1e-2))
R['adamw'] = run('adamw', lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=1e-2))
R['lion'] = run('lion', lambda ps: Lion(ps, lr=1e-3, weight_decay=0.1))
R['adafactor'] = run('adafactor', lambda ps: torch.optim.Adafactor(ps, lr=1e-2, weight_decay=1e-2))
R['adamw_clip'] = run('clip', lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=1e-2), clip=0.05)
R['sgd_linear'] = run('lin', lambda ps: torch.optim.SGD(ps, lr=0.1), sched=lambda o: torch.optim.lr_scheduler.LinearLR(o, start_factor=0.1, end_factor=1.0, total_iters=5))
R['sgd_cosine'] = run('cos', lambda ps: torch.optim.SGD(ps, lr=0.1), sched=lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=15, eta_min=0.01))
def wc(k, w=3, t=15, mn=0.1):
    if k < w: return k / max(1, w)
    return max(mn, 0.5 * (1 + math.cos(math.pi * min(1.0, (k - w) / max(1, t - w)))))
R['sgd_warmup_cosine'] = run('wc', lambda ps: torch.optim.SGD(ps, lr=0.1), sched=lambda o: torch.optim.lr_scheduler.LambdaLR(o, wc))
R['rmsprop'] = run('rmsprop', lambda ps: torch.optim.RMSprop(ps, lr=1e-2))
R['rmsprop_centered'] = run('rmsc', lambda ps: torch.optim.RMSprop(ps, lr=5e-3, alpha=0.9, weight_decay=1e-2, momentum=0.8, centered=True))
R['adagrad'] = run('adagrad', lambda ps: torch.optim.Adagrad(ps, lr=5e-2, lr_decay=0.01, weight_decay=1e-2, initial_accumulator_value=0.1))

# conv1d / conv2d: values and the gradients of sum(y * r) with respect to x, w, b
c = {}
x1 = torch.randn(2, 3, 11, dtype=dt, requires_grad=True); w1 = torch.randn(4, 3, 3, dtype=dt, requires_grad=True); bb1 = torch.randn(4, dtype=dt, requires_grad=True)
y1 = F.conv1d(x1, w1, bb1, stride=2, padding=1, dilation=2); r1 = torch.randn_like(y1); (y1 * r1).sum().backward()
c['conv1d'] = {'x': x1.detach().reshape(-1).tolist(), 'w': w1.detach().reshape(-1).tolist(), 'b': bb1.detach().reshape(-1).tolist(), 'r': r1.reshape(-1).tolist(), 'y': y1.detach().reshape(-1).tolist(), 'yshape': list(y1.shape),
               'gx': x1.grad.reshape(-1).tolist(), 'gw': w1.grad.reshape(-1).tolist(), 'gb': bb1.grad.reshape(-1).tolist()}
x2 = torch.randn(2, 3, 9, 8, dtype=dt, requires_grad=True); w2 = torch.randn(5, 3, 3, 2, dtype=dt, requires_grad=True); bb2 = torch.randn(5, dtype=dt, requires_grad=True)
y2 = F.conv2d(x2, w2, bb2, stride=(2, 1), padding=(1, 2), dilation=(1, 2)); r2 = torch.randn_like(y2); (y2 * r2).sum().backward()
c['conv2d'] = {'x': x2.detach().reshape(-1).tolist(), 'w': w2.detach().reshape(-1).tolist(), 'b': bb2.detach().reshape(-1).tolist(), 'r': r2.reshape(-1).tolist(), 'y': y2.detach().reshape(-1).tolist(), 'yshape': list(y2.shape),
               'gx': x2.grad.reshape(-1).tolist(), 'gw': w2.grad.reshape(-1).tolist(), 'gb': bb2.grad.reshape(-1).tolist()}
out['conv'] = c

# a GPT-2 block (pre-norm, causal, gelu tanh) without dropout: the output and the gradient of sum(y * r) with respect to x and every parameter
B, T, D, H = 2, 5, 8, 2
bp = {'ln1.weight': 1 + 0.1 * torch.randn(D, dtype=dt), 'ln1.bias': 0.1 * torch.randn(D, dtype=dt), 'attn.weight': 0.3 * torch.randn(3 * D, D, dtype=dt), 'attn.bias': 0.1 * torch.randn(3 * D, dtype=dt),
      'proj.weight': 0.3 * torch.randn(D, D, dtype=dt), 'proj.bias': 0.1 * torch.randn(D, dtype=dt), 'ln2.weight': 1 + 0.1 * torch.randn(D, dtype=dt), 'ln2.bias': 0.1 * torch.randn(D, dtype=dt),
      'fc1.weight': 0.3 * torch.randn(4 * D, D, dtype=dt), 'fc1.bias': 0.1 * torch.randn(4 * D, dtype=dt), 'fc2.weight': 0.3 * torch.randn(D, 4 * D, dtype=dt), 'fc2.bias': 0.1 * torch.randn(D, dtype=dt)}
for v in bp.values(): v.requires_grad_(True)
bx = torch.randn(B, T, D, dtype=dt, requires_grad=True)
q, k, v = F.linear(F.layer_norm(bx, (D,), bp['ln1.weight'], bp['ln1.bias']), bp['attn.weight'], bp['attn.bias']).split(D, -1)
hs = lambda z: z.reshape(B, T, H, D // H).transpose(1, 2)
a = F.scaled_dot_product_attention(hs(q), hs(k), hs(v), is_causal=True).transpose(1, 2).reshape(B, T, D)
h1 = bx + F.linear(a, bp['proj.weight'], bp['proj.bias'])
by = h1 + F.linear(F.gelu(F.linear(F.layer_norm(h1, (D,), bp['ln2.weight'], bp['ln2.bias']), bp['fc1.weight'], bp['fc1.bias']), approximate='tanh'), bp['fc2.weight'], bp['fc2.bias'])
br = torch.randn_like(by); (by * br).sum().backward()
out['block'] = {'shape': [B, T, D], 'heads': H, 'x': bx.detach().reshape(-1).tolist(), 'r': br.reshape(-1).tolist(), 'y': by.detach().reshape(-1).tolist(), 'gx': bx.grad.reshape(-1).tolist(),
                'p': {n: v.detach().reshape(-1).tolist() for n, v in bp.items()}, 'pshape': {n: list(v.shape) for n, v in bp.items()}, 'g': {n: v.grad.reshape(-1).tolist() for n, v in bp.items()}}
out['torch'] = torch.__version__
json.dump(out, open(sys.argv[1], 'w'))
print('written', sys.argv[1], 'torch', torch.__version__)
