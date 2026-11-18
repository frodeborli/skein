# SPDX-License-Identifier: MIT OR Apache-2.0
"""The matmul-precision toys (precision_toy.php runs them on Skein): (1) linear regression on features with a large offset (X = 100 + N(0, 1): BFloat16
keeps 8 bits of 100, the signal is in the deviations), (2) a tanh MLP 64-64-1 on well-scaled data. Adam (the regression lr 0.1 for 3000 steps, the MLP lr 1e-2 for 500), the same init and data. PyTorch on CUDA in
Float32, TF32 and bfloat16 autocast: the final losses, and the data for Skein. Run: python -I precision_toy.py <out.json>"""
import json, sys
import torch

torch.manual_seed(0)
N, F = 512, 32
X = 100 + torch.randn(N, F); wt = torch.randn(F, 1); y = X @ wt - 100 * wt.sum() + 0.01 * torch.randn(N, 1)
X2 = torch.randn(N, 64); y2 = torch.sin(X2[:, :1] * 2) + 0.1 * X2[:, 1:2]
init = {'w': torch.zeros(F, 1), 'b': torch.zeros(1), 'w1': torch.randn(64, 64) * 0.125, 'b1': torch.zeros(64), 'w2': torch.randn(64, 1) * 0.125, 'b2': torch.zeros(1)}
CASES = {'regression': (['w', 'b'], 0.1, 3000), 'mlp': (['w1', 'b1', 'w2', 'b2'], 1e-2, 500)}   # parameters, Adam's lr, steps

def run(mode):
    torch.backends.cuda.matmul.allow_tf32 = mode == 'tf32'
    xa, ya, xb, yb = X.cuda(), y.cuda(), X2.cuda(), y2.cuda()
    out = {}
    for case, (names, lr, steps) in CASES.items():
        p = {k: init[k].clone().cuda().requires_grad_(True) for k in names}
        opt = torch.optim.Adam(p.values(), lr=lr)
        ls = []
        for s in range(steps):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mode == 'bf16'):
                if case == 'regression': l = ((xa @ p['w'] + p['b']).float() - ya).pow(2).mean()
                else: l = ((torch.tanh(xb @ p['w1'] + p['b1']) @ p['w2'] + p['b2']).float() - yb).pow(2).mean()
            opt.zero_grad(); l.backward(); opt.step()
            ls.append(l.item())
        out[case] = ls
    return out

out = {'X': X.flatten().tolist(), 'y': y.flatten().tolist(), 'X2': X2.flatten().tolist(), 'y2': y2.flatten().tolist(), 'init': {k: v.flatten().tolist() for k, v in init.items()},
       'shapes': {k: list(v.shape) for k, v in init.items()}, 'N': N, 'F': F, 'cases': {c: [n, lr, st] for c, (n, lr, st) in CASES.items()}, 'torch': {m: run(m) for m in ['fp32', 'tf32', 'bf16']}}
json.dump(out, open(sys.argv[1], 'w'))
for m, r in out['torch'].items(): print(f"torch {m}: regression {r['regression'][-1]:.3e}, mlp {r['mlp'][-1]:.4e}")
