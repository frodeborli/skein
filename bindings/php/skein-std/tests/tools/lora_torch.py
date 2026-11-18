# SPDX-License-Identifier: MIT OR Apache-2.0
"""LoRA fine-tuning with PyTorch + PEFT, the reference for lora_train.php (Skein on XLA): the same model, data, initialisation and optimizer.
Writes into <out>: tokens.bin (the text tokenized, Int32), init/ (the adapter before training, PEFT's format: lora_train.php starts from it),
torch.json (the loss of every step, tokens/s, peak memory), final/ (the trained adapter).
Run with a Python that has torch, transformers and peft:
  python lora_torch.py <model dir> <text file> <out dir> [--steps 300] [--seq 512] [--lr 2e-4] [--rank 8] [--alpha 16] [--targets q_proj,v_proj]"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('text'); ap.add_argument('out')
ap.add_argument('--steps', type=int, default=300); ap.add_argument('--seq', type=int, default=512); ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--rank', type=int, default=8); ap.add_argument('--alpha', type=float, default=16); ap.add_argument('--targets', default='q_proj,v_proj')
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--tf32', action='store_true'); ap.add_argument('--dtype', default='float32'); ap.add_argument('--tag', default='')
ap.add_argument('--compile', default='', help="torch.compile the model: 'default', 'max-autotune' (TORCHINDUCTOR_CACHE_DIR: its caches)")
ap.add_argument('--autocast', action='store_true', help='the forward under torch.autocast(bfloat16): mixed precision, the deviation the matmul precisions are measured against')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = a.tf32   # off: Float32 products in Float32 (Skein's 'highest'); --tf32: TF32 (XLA's 'default')
torch.backends.cudnn.allow_tf32 = a.tf32

tok = AutoTokenizer.from_pretrained(a.model)
ids = tok(open(a.text).read())['input_ids']
np.asarray(ids, dtype=np.int32).tofile(os.path.join(a.out, 'tokens.bin'))
need = a.steps * a.seq + 1
assert len(ids) >= need, f'{len(ids)} tokens, {need} needed'

torch.manual_seed(a.seed)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).cuda()   # bfloat16: PEFT's standard path, a bf16 base with Float32 adapters (autocast_adapter_dtype)
cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, target_modules=a.targets.split(','), lora_dropout=0.0, bias='none', task_type='CAUSAL_LM')
model = get_peft_model(model, cfg)
model.save_pretrained(os.path.join(a.out, 'init'))
fwd = torch.compile(model, mode=a.compile) if a.compile else model   # (the forward and, through AOTAutograd, its backward)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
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
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.autocast):
        logits = fwd(input_ids=x[None, :-1], use_cache=False).logits[0]
    loss = F.cross_entropy(logits.float(), x[1:])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    losses.append(loss.item())
torch.cuda.synchronize()
dt = time.perf_counter() - t0
res = {'loss': losses, 'tokens_per_s': (a.steps - 10) * a.seq / dt, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
       'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20, 'first_step_s': first, 'compile': a.compile, 'steps': a.steps, 'seq': a.seq, 'lr': a.lr, 'rank': a.rank, 'alpha': a.alpha, 'targets': a.targets}
res['tf32'] = a.tf32; res['dtype'] = a.dtype; res['autocast'] = a.autocast
json.dump(res, open(os.path.join(a.out, f'torch{a.tag}.json'), 'w'))
model.save_pretrained(os.path.join(a.out, 'final' + a.tag))
print(f"torch{(' compile=' + a.compile) if a.compile else ''}: loss {losses[0]:.4f} -> {losses[-1]:.4f}, {res['tokens_per_s']:.0f} tokens/s, first step {first:.1f} s, peak {res['peak_allocated_mib']:.0f} MiB allocated ({res['peak_reserved_mib']:.0f} reserved)")
