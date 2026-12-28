# SPDX-License-Identifier: MIT OR Apache-2.0
"""(compiler 4, autocast) The losses of skein-std's model families (families_torch.py: the same initial values and batches, read from
data/families-torch.json) over STEPS AdamW steps on a CUDA device, in Float32 and under torch.autocast(BFloat16): the reference of
AutocastTest's loss curves. A family's noise is how far torch's own BFloat16 curve lies from its Float32 one.
Run with a Python that has torch and a CUDA device: python -I autocast_torch.py <families-torch.json> <out.json>"""
import json, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import families_torch as ft

FAMS, STEPS, LR = ('mlp', 'vit', 'bert'), 20, 1e-2
ref = json.load(open(sys.argv[1]))
fwd = {'mlp': ft.mlp_fwd, 'vit': ft.vit_fwd, 'bert': ft.bert_fwd}
def tensor(t):
    if t['dtype'] == 'int64': return torch.tensor(t['data'], dtype=torch.int64).reshape(t['shape'])
    if t['dtype'] == 'bool': return torch.tensor(t['data'], dtype=torch.bool).reshape(t['shape'])
    return torch.tensor(t['data'], dtype=torch.float32).reshape(t['shape'])
out = {'steps': STEPS, 'lr': LR}
for name in FAMS:
    r = ref[name]
    curves = {}
    for mode in ('float32', 'bfloat16'):
        p = {k: tensor(v).cuda().requires_grad_(True) for k, v in r['params'].items()}
        b = {k: tensor(v).cuda() for k, v in r['batch'].items()}
        opt = torch.optim.AdamW(list(p.values()), lr=LR)
        losses = []
        for _ in range(STEPS):
            opt.zero_grad()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mode == 'bfloat16'):
                _, loss = fwd[name](p, {}, b, True)
            loss.float().backward()
            opt.step()
            losses.append(loss.item())
        curves[mode] = losses
    out[name] = curves
json.dump(out, open(sys.argv[2], 'w'))
