# SPDX-License-Identifier: MIT OR Apache-2.0
# lm.py <model dir> <B> <T> <bf16|fp16|fp32> <ckpt on|off> <steps> <full|lora> <eager|compile>
# PyTorch twin of lm.php: Float32 master weights, autocast to the given dtype (fp16 with GradScaler), AdamW (fused), loss.item() every step
# (the Skein step returns its loss too). TF32=0: Float32 products without TF32 (Skein's 'high'). LoRA: rank 8, alpha 16 on q_proj and v_proj, written out (no peft), base weights in the given dtype.
import sys, time, json, torch, torch.nn as nn
from transformers import AutoModelForCausalLM
d, B, T, prec, ckpt, steps, kind, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7], sys.argv[8]
dt = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[prec]
vocab = json.load(open(f'{d}/config.json'))['vocab_size']
rows = torch.tensor([[(b * 7919 + i * 31 + 3) % vocab for i in range(T + 1)] for b in range(B)], device='cuda')
x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
import os; tf32 = os.environ.get('TF32', '1') != '0'
torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
if kind == 'full':
    m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32, attn_implementation='sdpa').cuda()
    params = list(m.parameters())
else:
    m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=dt, attn_implementation='sdpa').cuda()
    for p in m.parameters(): p.requires_grad_(False)
    class LoRA(nn.Module):
        def __init__(s, base, r=8, alpha=16.0):
            super().__init__(); s.base = base; s.s = alpha / r
            s.a = nn.Parameter(torch.randn(r, base.in_features, device='cuda') * 0.01); s.b = nn.Parameter(torch.zeros(base.out_features, r, device='cuda'))
        def forward(s, h): return s.base(h) + (h.to(s.a.dtype) @ s.a.t() @ s.b.t()).to(h.dtype) * s.s
    params = []
    for layer in m.model.layers:
        for n in ('q_proj', 'v_proj'):
            l = LoRA(getattr(layer.self_attn, n)); setattr(layer.self_attn, n, l); params += [l.a, l.b]
if ckpt == 'on':
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if kind == 'lora': m.enable_input_require_grads()
m.config.use_cache = False
m.train()
opt = torch.optim.AdamW(params, lr=1e-5 if kind == 'full' else 1e-4, weight_decay=0.0 if kind == 'lora' else 0.01, fused=True)
scaler = torch.amp.GradScaler(enabled=(prec == 'fp16'))
fwd = torch.compile(m) if mode == 'compile' else m
def step():
    with torch.autocast('cuda', dtype=dt, enabled=(prec != 'fp32' and kind == 'full')):
        loss = fwd(input_ids=x, labels=None).logits.float()
        loss = nn.functional.cross_entropy(loss.view(-1, loss.shape[-1]), y.view(-1))
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    return loss.item()
torch.cuda.synchronize(); t0 = time.time(); l0 = step(); first = time.time() - t0
for _ in range(2): step()
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
ls = []
for _ in range(steps): ls.append(step()); l = ls[-1]
print('losses ' + ' '.join(f'{v:.4f}' for v in ls))
el = time.time() - t0
print(f"torch-{mode} {d.rstrip('/').split('/')[-1]} {kind} B={B} T={T} {prec}{'' if tf32 else ' notf32'} ckpt={ckpt}: first step {first:.2f} s (loss {l0:.4f}), {steps} steps {el/steps:.3f} s/step, {B*T*steps/el:.0f} tokens/s (loss {l:.4f}), torch peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
