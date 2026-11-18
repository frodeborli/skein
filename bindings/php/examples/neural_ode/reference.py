# SPDX-License-Identifier: MIT OR Apache-2.0
# The torchdiffeq side of compare.php: the spiral of torchdiffeq's examples/ode_demo.py (dy/dt = y^3 A), an MLP f(y) = tanh(y^3 W1 + b1) W2 + b2
# trained on it with dopri5 (backpropagation through the solver, odeint; and the adjoint, odeint_adjoint, for comparison), AdamW without weight
# decay. Writes the data, the initial weights, the batches and torch's results to an .npz that compare.php reads.
#   python3 -m venv v && v/bin/pip install torch torchdiffeq numpy && v/bin/python reference.py out.npz [iterations] [float64|float32]
import sys, time
import numpy as np
import torch
from torchdiffeq import odeint, odeint_adjoint

out = sys.argv[1]
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 100
dtype = {"float64": torch.float64, "float32": torch.float32}[sys.argv[3] if len(sys.argv) > 3 else "float64"]
torch.set_num_threads(1)
rng = np.random.default_rng(0)
data_size, batch_time, batch_size, hidden = 1000, 10, 20, 50
rtol, atol = 1e-7, 1e-9

t = torch.linspace(0.0, 25.0, data_size, dtype=dtype)
true_y0 = torch.tensor([[2.0, 0.0]], dtype=dtype)
true_A = torch.tensor([[-0.1, 2.0], [-2.0, -0.1]], dtype=dtype)
with torch.no_grad():
    t0 = time.perf_counter()
    true_y = odeint(lambda t, y: torch.mm(y ** 3, true_A), true_y0, t, method="dopri5", rtol=rtol, atol=atol)[:, 0, :]   # [1000, 2]
    t_true = time.perf_counter() - t0

idx = np.stack([rng.choice(data_size - batch_time, batch_size, replace=False) for _ in range(iters)])   # [iters, B]
batch_t = t[:batch_time]
W1 = torch.tensor(rng.normal(0, 0.1, (2, hidden)), dtype=dtype); b1 = torch.zeros(hidden, dtype=dtype)
W2 = torch.tensor(rng.normal(0, 0.1, (hidden, 2)), dtype=dtype); b2 = torch.zeros(2, dtype=dtype)
init = {"W1": W1.clone(), "b1": b1.clone(), "W2": W2.clone(), "b2": b2.clone()}


class Func(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.W1, self.b1, self.W2, self.b2 = (torch.nn.Parameter(p[k].clone()) for k in ("W1", "b1", "W2", "b2"))
        self.nfe = 0

    def forward(self, t, y):
        self.nfe += 1
        return torch.tanh(y ** 3 @ self.W1 + self.b1) @ self.W2 + self.b2


def batch(i):
    s = torch.from_numpy(idx[i])
    return true_y[s], torch.stack([true_y[s + k] for k in range(batch_time)], dim=0)   # [B, 2], [T, B, 2]


res = {}
# 1. one batch, the initial weights: the trajectory and the gradients (backpropagation through the solver, then the adjoint)
for name, solve in (("bp", odeint), ("adj", odeint_adjoint)):
    f = Func(init)
    y0, yb = batch(0)
    pred = solve(f, y0, batch_t, method="dopri5", rtol=rtol, atol=atol)
    loss = torch.mean(torch.abs(pred - yb))
    nfe_fwd = f.nfe
    loss.backward()
    res[f"{name}_pred"] = pred.detach().numpy(); res[f"{name}_loss"] = np.array(loss.item())
    for k in ("W1", "b1", "W2", "b2"): res[f"{name}_g{k}"] = getattr(f, k).grad.numpy()
    res[f"{name}_nfe"] = np.array([nfe_fwd, f.nfe])
# 2. training: AdamW (no weight decay), lr 1e-3, the batches of idx
f = Func(init)
opt = torch.optim.AdamW(f.parameters(), lr=1e-3, weight_decay=0.0)
losses = []
t0 = time.perf_counter()
for i in range(iters):
    opt.zero_grad()
    y0, yb = batch(i)
    loss = torch.mean(torch.abs(odeint(f, y0, batch_t, method="dopri5", rtol=rtol, atol=atol) - yb))
    loss.backward()
    opt.step()
    losses.append(loss.item())
t_train = time.perf_counter() - t0
res["train_loss"] = np.array(losses)
for k in ("W1", "b1", "W2", "b2"): res[f"train_{k}"] = getattr(f, k).detach().numpy()
np.savez(out, t=t.numpy(), true_y=true_y.numpy(), idx=idx, batch_t=batch_t.numpy(), rtol=np.array(rtol), atol=np.array(atol),
         **{f"init_{k}": v.numpy() for k, v in init.items()}, time_true=np.array(t_true), time_train=np.array(t_train), **res)
print(f"torchdiffeq {dtype}: true trajectory {t_true * 1e3:.1f} ms; {iters} training iterations {t_train:.2f} s ({t_train / iters * 1e3:.1f} ms each); loss {losses[0]:.6f} -> {losses[-1]:.6f}")
