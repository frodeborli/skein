# SPDX-License-Identifier: MIT OR Apache-2.0
"""Full fine-tuning with PyTorch in BF16 mixed precision (torch.autocast, Float32 master weights, AdamW on them): the reference for full_train.php.
Writes into <out>: tokens.bin (Int32), torch.json (the loss of every step, tokens/s, peak memory).
Run: python full_torch.py <model dir> <text file> <out dir> [--steps 200] [--seq 512] [--lr 1e-4]"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('text'); ap.add_argument('out')
ap.add_argument('--steps', type=int, default=200); ap.add_argument('--seq', type=int, default=512); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--tag', default='')
ap.add_argument('--compile', default='', help="torch.compile the model: 'default', 'max-autotune' (TORCHINDUCTOR_CACHE_DIR: its caches)")
ap.add_argument('--fp32', action='store_true', help='no autocast: Float32 throughout (the baseline of the mixed-precision deviation)')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
tok = AutoTokenizer.from_pretrained(a.model)
ids = tok(open(a.text).read())['input_ids']
np.asarray(ids, dtype=np.int32).tofile(os.path.join(a.out, 'tokens.bin'))
need = a.steps * a.seq + 1
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).cuda()   # the Float32 master weights
fwd = torch.compile(model, mode=a.compile) if a.compile else model   # (the forward and, through AOTAutograd, its backward)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
data = torch.tensor(ids[:need], dtype=torch.long, device='cuda')
losses, t0 = [], None
torch.cuda.reset_peak_memory_stats()
t_start = time.perf_counter(); first = None
for s in range(a.steps):
    if s == 1:
        torch.cuda.synchronize(); first = time.perf_counter() - t_start   # (the first step: compiling, when torch.compile'd)
    if s == 10:
        torch.cuda.synchronize(); t0 = time.perf_counter()
    x = data[s * a.seq: s * a.seq + a.seq + 1]
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=not a.fp32):
        logits = fwd(input_ids=x[None, :-1], use_cache=False).logits[0]
    loss = F.cross_entropy(logits.float(), x[1:])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    losses.append(loss.item())
torch.cuda.synchronize()
dt = time.perf_counter() - t0
res = {'loss': losses, 'tokens_per_s': (a.steps - 10) * a.seq / dt, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
       'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20, 'first_step_s': first, 'compile': a.compile, 'steps': a.steps, 'seq': a.seq, 'lr': a.lr}
json.dump(res, open(os.path.join(a.out, f'torch{a.tag}.json'), 'w'))
print(f"torch{(' compile=' + a.compile) if a.compile else ''}: loss {losses[0]:.4f} -> {losses[-1]:.4f}, {res['tokens_per_s']:.0f} tokens/s, first step {first:.1f} s, peak {res['peak_allocated_mib']:.0f} MiB allocated ({res['peak_reserved_mib']:.0f} reserved)")
