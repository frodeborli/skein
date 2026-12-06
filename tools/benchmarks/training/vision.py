# SPDX-License-Identifier: MIT OR Apache-2.0
# vision.py <resnet50|vitb16> <batch> <steps> <fp32|tf32|bf16> <eager|compile>: torchvision's model, AdamW, cross entropy, random data;
# fp32 = no TF32 anywhere, tf32 = TF32 products and convolutions, bf16 = autocast bfloat16 (TF32 elsewhere). loss.item() every step.
import sys, time, torch, torchvision
which, n, steps, prec, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
tf = prec != 'fp32'
torch.backends.cuda.matmul.allow_tf32 = tf; torch.backends.cudnn.allow_tf32 = tf; torch.backends.cudnn.benchmark = True
torch.manual_seed(1)
m = (torchvision.models.resnet50() if which == 'resnet50' else torchvision.models.vit_b_16()).cuda().train()
x = torch.rand(n, 3, 224, 224, device='cuda') - 0.5; y = torch.randint(0, 1000, (n,), device='cuda')
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
f = torch.compile(m) if mode == 'compile' else m
def step():
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=prec == 'bf16'):
        loss = torch.nn.functional.cross_entropy(f(x).float(), y)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return loss.item()
t0 = time.time(); l0 = step(); first = time.time() - t0
for _ in range(2): step()
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
for _ in range(steps): l = step()
el = time.time() - t0
print(f"torch-{mode} {which} N={n} {prec}: first step {first:.2f} s (loss {l0:.4f}), {steps} steps {el/steps:.3f} s/step, {n*steps/el:.1f} images/s (loss {l:.4f}), torch peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
