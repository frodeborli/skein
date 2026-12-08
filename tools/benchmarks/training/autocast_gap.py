# SPDX-License-Identifier: MIT OR Apache-2.0
# autocast_gap.py <model dir> <out.json>: the fixture of FamiliesTest's 'BF16 autocast, the default, on a small LLM' (widen round 14). torch's own
# bf16-autocast gap in that exact setup: SmolLM2's 2 x 256 tokens of lm.py's formula, AdamW lr 1e-4 (betas 0.9/0.999, eps 1e-8, weight decay 1e-2:
# Skein's AdamW defaults), 12 steps, Float32 master weights; once with bf16 autocast, once in fp32 (TF32 products: Skein's 'high').
import sys, json, torch, torch.nn as nn
from transformers import AutoModelForCausalLM
d, out = sys.argv[1], sys.argv[2]
vocab = json.load(open(f'{d}/config.json'))['vocab_size']
rows = torch.tensor([[(b * 7919 + i * 31 + 3) % vocab for i in range(257)] for b in range(2)], device='cuda')
x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
losses = {}
for prec in ('bf16', 'fp32'):
    m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32, attn_implementation='sdpa').cuda().train()
    m.config.use_cache = False
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    ls = []
    for _ in range(12):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=prec == 'bf16'):
            lg = m(input_ids=x).logits.float()
        loss = nn.functional.cross_entropy(lg.view(-1, lg.shape[-1]), y.view(-1))
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        ls.append(loss.item())
    losses[prec] = ls
    del m, opt; torch.cuda.empty_cache()
a, f = losses['bf16'], losses['fp32']
gap = max(abs(u - v) for u, v in zip(a, f)) / f[0]
json.dump({'setup': 'SmolLM2-135M, 2 x 256 tokens, AdamW lr 1e-4 wd 1e-2, 12 steps, Float32 master weights', 'torch': torch.__version__,
           'bf16_autocast': a, 'fp32_tf32': f, 'gap': gap}, open(out, 'w'), indent=1)
print(f'gap {gap:.4f} of the first loss; bf16 {a[0]:.5f} .. {a[-1]:.5f}, fp32 {f[0]:.5f} .. {f[-1]:.5f}')
