# SPDX-License-Identifier: MIT OR Apache-2.0
"""The reference values of skein-std's model families from PyTorch (FamiliesTest.php): for each family (an MLP, a CNN with batch norm, a small ViT,
a BERT-style encoder with masked tokens, an LSTM and a GRU, a tiny UNet predicting a diffusion step's noise, a VAE) its initial values, a batch,
the losses of three SGD steps, the outputs not training after them, and the buffers (batch norm's running statistics). Random numbers that torch
and Skein draw differently (the VAE's and the diffusion step's noise) are data here. Float64, so the comparison is of the definitions.
Run with a Python that has torch: python -I families_torch.py <out.json>"""
import json, math, sys
import torch, torch.nn.functional as F

torch.manual_seed(0)
dt = torch.float64
LR, STEPS = 0.1, 3

def rnd(*shape, s=0.5): return torch.randn(*shape, dtype=dt) * s

def block(x, p, pre, heads, mask=None):   # skein's nn\transformer_block (GPT-2's pre-norm block), not causal
    b, t, d = x.shape
    hd = d // heads
    h = F.layer_norm(x, (d,), p[pre + 'ln1.weight'], p[pre + 'ln1.bias'])
    qkv = F.linear(h, p[pre + 'attn.weight'], p[pre + 'attn.bias'])
    q, k, v = (qkv[..., i * d:(i + 1) * d].reshape(b, t, heads, hd).transpose(1, 2) for i in range(3))
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, t, d)
    x = x + F.linear(a, p[pre + 'proj.weight'], p[pre + 'proj.bias'])
    h = F.layer_norm(x, (d,), p[pre + 'ln2.weight'], p[pre + 'ln2.bias'])
    return x + F.linear(F.gelu(F.linear(h, p[pre + 'fc1.weight'], p[pre + 'fc1.bias']), approximate='tanh'), p[pre + 'fc2.weight'], p[pre + 'fc2.bias'])

def block_params(pre, d, f):
    return {pre + 'ln1.weight': 1 + rnd(d, s=0.1), pre + 'ln1.bias': rnd(d, s=0.1), pre + 'attn.weight': rnd(3 * d, d, s=0.3), pre + 'attn.bias': rnd(3 * d, s=0.1),
            pre + 'proj.weight': rnd(d, d, s=0.3), pre + 'proj.bias': rnd(d, s=0.1), pre + 'ln2.weight': 1 + rnd(d, s=0.1), pre + 'ln2.bias': rnd(d, s=0.1),
            pre + 'fc1.weight': rnd(f, d, s=0.3), pre + 'fc1.bias': rnd(f, s=0.1), pre + 'fc2.weight': rnd(d, f, s=0.3), pre + 'fc2.bias': rnd(d, s=0.1)}

def bn(x, p, buf, name, training):
    m, v = buf[name + '.running_mean'], buf[name + '.running_var']
    y = F.batch_norm(x, m, v, p[name + '.weight'], p[name + '.bias'], training=training, momentum=0.1, eps=1e-5)   # (updates m and v in place when training)
    return y

# ---- the families: forward(p, buffers, batch, training) -> (outputs, loss) ----

def mlp_fwd(p, buf, b, training):
    out = F.linear(F.relu(F.linear(b['x'], p['fc1.weight'], p['fc1.bias'])), p['fc2.weight'], p['fc2.bias'])
    return {'y': out}, F.mse_loss(out, b['y'])

def cnn_fwd(p, buf, b, training):
    h = F.conv2d(b['x'], p['conv1.weight'], p['conv1.bias'], padding=1)
    h = F.max_pool2d(F.relu(bn(h, p, buf, 'bn1', training)), 2)
    h = F.avg_pool2d(F.relu(F.conv2d(h, p['conv2.weight'], p['conv2.bias'], padding=1)), 4).reshape(h.shape[0], -1)
    s = F.linear(h, p['fc.weight'], p['fc.bias'])
    return {'scores': s}, F.cross_entropy(s, b['labels'])

def vit_fwd(p, buf, b, training):
    x = b['x']; n = x.shape[0]
    patches = x.reshape(n, 3, 2, 4, 2, 4).permute(0, 2, 4, 1, 3, 5).reshape(n, 4, 48)   # 4 patches of 4x4, (C, py, px) each
    h = F.linear(patches, p['embed.weight'], p['embed.bias'])
    h = torch.cat([p['cls'].expand(n, 1, 16), h], 1) + p['pos']
    for i in range(2): h = block(h, p, f'blocks.{i}.', 2)
    s = F.linear(F.layer_norm(h[:, 0], (16,), p['ln.weight'], p['ln.bias']), p['head.weight'], p['head.bias'])
    return {'scores': s}, F.cross_entropy(s, b['labels'])

def bert_fwd(p, buf, b, training):
    tok = b['tokens']; n, t = tok.shape
    pad = b['padding']                                 # [N, T]: torch.nn.MultiheadAttention's key_padding_mask (true: padding, not looked at)
    mask = ~pad[:, None, None, :].expand(n, 1, t, t)  # (scaled_dot_product_attention's bool mask is the other way: true takes part)
    h = F.layer_norm(p['tok_emb'][tok] + p['pos_emb'], (16,), p['emb_ln.weight'], p['emb_ln.bias'])
    for i in range(2): h = block(h, p, f'blocks.{i}.', 2, mask)
    logits = F.linear(F.layer_norm(h, (16,), p['ln.weight'], p['ln.bias']), p['head.weight'], p['head.bias'])
    lp = F.log_softmax(logits, -1)
    nll = -lp.gather(-1, b['targets'][..., None])[..., 0]
    w = b['predict']                                   # 1 at the masked positions
    return {'logits': logits}, (nll * w).sum() / w.sum()

def lstm_seq(x, p, pre):   # torch.nn.LSTM's equations (checked against torch.nn.LSTM below), so the gradients reach p
    h = c = torch.zeros(x.shape[1], p[pre + 'weight_hh'].shape[1], dtype=dt); ys = []
    for xt in x:
        i, f, g, o = (F.linear(xt, p[pre + 'weight_ih'], p[pre + 'bias_ih']) + F.linear(h, p[pre + 'weight_hh'], p[pre + 'bias_hh'])).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c); ys.append(h)
    return torch.stack(ys), h

def gru_seq(x, p, pre):   # torch.nn.GRU's equations (checked below)
    h = torch.zeros(x.shape[1], p[pre + 'weight_hh'].shape[1], dtype=dt)
    for xt in x:
        ar, az, an = F.linear(xt, p[pre + 'weight_ih'], p[pre + 'bias_ih']).chunk(3, 1)
        br, bz, bn = F.linear(h, p[pre + 'weight_hh'], p[pre + 'bias_hh']).chunk(3, 1)
        r, z = torch.sigmoid(ar + br), torch.sigmoid(az + bz)
        h = (1 - z) * torch.tanh(an + r * bn) + z * h
    return h

def rnn_fwd(p, buf, b, training):
    ys, _ = lstm_seq(b['x'], p, 'lstm.')
    out = F.linear(gru_seq(ys, p, 'gru.'), p['fc.weight'], p['fc.bias'])
    return {'y': out}, F.mse_loss(out, b['y'])

def rnn_check(p, b):   # the equations above are torch.nn.LSTM's and torch.nn.GRU's
    lstm = torch.nn.LSTM(4, 6, dtype=dt); gru = torch.nn.GRU(6, 6, dtype=dt)
    with torch.no_grad():
        for m, pre in ((lstm, 'lstm.'), (gru, 'gru.')):
            for k in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'): getattr(m, k + '_l0').copy_(p[pre + k])
        ys, _ = lstm(b['x']); _, h = gru(ys)
        ys2, _ = lstm_seq(b['x'], p, 'lstm.')
        assert torch.allclose(ys, ys2) and torch.allclose(h[0], gru_seq(ys2, p, 'gru.'))

ALPHA_BAR = [math.cos((i / 10 + 0.008) / 1.008 * math.pi / 2) ** 2 for i in range(1, 11)]

def unet_fwd(p, buf, b, training):
    t = b['t']; ab = torch.tensor(ALPHA_BAR, dtype=dt)[t].reshape(-1, 1, 1, 1)
    xt = ab.sqrt() * b['x0'] + (1 - ab).sqrt() * b['noise']
    freqs = torch.exp(-math.log(100.0) * torch.arange(4, dtype=dt) / 4)
    ang = t.to(dt)[:, None] * freqs[None]
    temb = F.silu(F.linear(torch.cat([ang.sin(), ang.cos()], 1), p['time.weight'], p['time.bias']))
    h1 = F.silu(F.group_norm(F.conv2d(xt, p['conv1.weight'], p['conv1.bias'], padding=1), 2, p['gn1.weight'], p['gn1.bias'])) + temb[:, :, None, None]
    m = F.silu(F.conv2d(F.avg_pool2d(h1, 2), p['conv2.weight'], p['conv2.bias'], padding=1))
    u = F.interpolate(m, scale_factor=2, mode='nearest')
    out = F.conv2d(torch.cat([u, h1], 1), p['conv3.weight'], p['conv3.bias'], padding=1)
    return {'noise': out}, F.mse_loss(out, b['noise'])

def vae_fwd(p, buf, b, training):
    h = torch.tanh(F.linear(b['x'], p['enc.weight'], p['enc.bias']))
    mu, logvar = F.linear(h, p['mu.weight'], p['mu.bias']), F.linear(h, p['logvar.weight'], p['logvar.bias'])
    z = mu + torch.exp(0.5 * logvar) * b['eps'] if training else mu
    out = F.linear(torch.tanh(F.linear(z, p['dec.weight'], p['dec.bias'])), p['out.weight'], p['out.bias'])
    kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean()
    return {'x': out, 'mu': mu}, F.mse_loss(out, b['x']) + 0.1 * kl

def fams():
    f = {}
    f['mlp'] = (mlp_fwd, {'fc1.weight': rnd(16, 8), 'fc1.bias': rnd(16, s=0.1), 'fc2.weight': rnd(4, 16), 'fc2.bias': rnd(4, s=0.1)}, {},
                {'x': rnd(16, 8, s=1), 'y': rnd(16, 4, s=1)})
    f['cnn'] = (cnn_fwd, {'conv1.weight': rnd(8, 3, 3, 3, s=0.3), 'conv1.bias': rnd(8, s=0.1), 'bn1.weight': 1 + rnd(8, s=0.1), 'bn1.bias': rnd(8, s=0.1),
                          'conv2.weight': rnd(8, 8, 3, 3, s=0.2), 'conv2.bias': rnd(8, s=0.1), 'fc.weight': rnd(5, 8), 'fc.bias': rnd(5, s=0.1)},
                {'bn1.running_mean': torch.zeros(8, dtype=dt), 'bn1.running_var': torch.ones(8, dtype=dt)},
                {'x': rnd(4, 3, 8, 8, s=1), 'labels': torch.tensor([0, 3, 1, 4])})
    pv = {'embed.weight': rnd(16, 48, s=0.2), 'embed.bias': rnd(16, s=0.1), 'cls': rnd(1, 1, 16), 'pos': rnd(1, 5, 16, s=0.1),
          'ln.weight': 1 + rnd(16, s=0.1), 'ln.bias': rnd(16, s=0.1), 'head.weight': rnd(3, 16), 'head.bias': rnd(3, s=0.1)}
    for i in range(2): pv.update(block_params(f'blocks.{i}.', 16, 32))
    f['vit'] = (vit_fwd, pv, {}, {'x': rnd(2, 3, 8, 8, s=1), 'labels': torch.tensor([2, 0])})
    pb = {'tok_emb': rnd(12, 16), 'pos_emb': rnd(8, 16, s=0.1), 'emb_ln.weight': 1 + rnd(16, s=0.1), 'emb_ln.bias': rnd(16, s=0.1),
          'ln.weight': 1 + rnd(16, s=0.1), 'ln.bias': rnd(16, s=0.1), 'head.weight': rnd(12, 16), 'head.bias': rnd(12, s=0.1)}
    for i in range(2): pb.update(block_params(f'blocks.{i}.', 16, 32))
    targets = torch.tensor([[5, 7, 2, 9, 4, 3, 8, 6], [4, 10, 3, 11, 5, 2, 0, 0]])
    predict = torch.tensor([[0, 1, 0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 1, 0, 0]], dtype=dt)
    tokens = torch.where(predict.bool(), torch.tensor(1), targets)   # (1: the mask token)
    padding = torch.tensor([[False] * 8, [False] * 6 + [True] * 2])
    f['bert'] = (bert_fwd, pb, {}, {'tokens': tokens, 'targets': targets, 'predict': predict, 'padding': padding})
    pr = {}
    for pre, i in (('lstm.', 4), ('gru.', 6)):
        g = 4 if pre == 'lstm.' else 3
        pr.update({pre + 'weight_ih': rnd(g * 6, i, s=0.4), pre + 'weight_hh': rnd(g * 6, 6, s=0.4), pre + 'bias_ih': rnd(g * 6, s=0.1), pre + 'bias_hh': rnd(g * 6, s=0.1)})
    pr.update({'fc.weight': rnd(2, 6), 'fc.bias': rnd(2, s=0.1)})
    f['rnn'] = (rnn_fwd, pr, {}, {'x': rnd(5, 3, 4, s=1), 'y': rnd(3, 2, s=1)})
    rnn_check(pr, f['rnn'][3])
    f['unet'] = (unet_fwd, {'time.weight': rnd(8, 8, s=0.3), 'time.bias': rnd(8, s=0.1), 'conv1.weight': rnd(8, 1, 3, 3, s=0.3), 'conv1.bias': rnd(8, s=0.1),
                            'gn1.weight': 1 + rnd(8, s=0.1), 'gn1.bias': rnd(8, s=0.1), 'conv2.weight': rnd(8, 8, 3, 3, s=0.15), 'conv2.bias': rnd(8, s=0.1),
                            'conv3.weight': rnd(1, 16, 3, 3, s=0.15), 'conv3.bias': rnd(1, s=0.1)}, {},
                 {'x0': rnd(2, 1, 8, 8, s=1), 'noise': rnd(2, 1, 8, 8, s=1), 't': torch.tensor([2, 7])})
    f['vae'] = (vae_fwd, {'enc.weight': rnd(16, 12, s=0.3), 'enc.bias': rnd(16, s=0.1), 'mu.weight': rnd(4, 16, s=0.3), 'mu.bias': rnd(4, s=0.1),
                          'logvar.weight': rnd(4, 16, s=0.3), 'logvar.bias': rnd(4, s=0.1), 'dec.weight': rnd(16, 4, s=0.3), 'dec.bias': rnd(16, s=0.1),
                          'out.weight': rnd(12, 16, s=0.3), 'out.bias': rnd(12, s=0.1)}, {},
                {'x': rnd(8, 12, s=1), 'eps': rnd(8, 4, s=1)})
    return f

def flat(t): return {'shape': list(t.shape), 'dtype': 'bool' if t.dtype == torch.bool else 'int64' if not t.is_floating_point() else 'float', 'data': t.flatten().tolist()}

if __name__ == '__main__':   # (autocast_torch.py imports the families)
    out = {'lr': LR, 'steps': STEPS, 'alpha_bar': ALPHA_BAR}
    for name, (fwd, p0, buf0, batch) in fams().items():
        p = {k: v.clone().requires_grad_(True) for k, v in p0.items()}
        buf = {k: v.clone() for k, v in buf0.items()}
        opt = torch.optim.SGD(list(p.values()), lr=LR)
        losses = []
        for _ in range(STEPS):
            opt.zero_grad()
            _, loss = fwd(p, buf, batch, True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        with torch.no_grad():
            outs, _ = fwd(p, buf, batch, False)
        out[name] = {'params': {k: flat(v) for k, v in p0.items()}, 'buffers': {k: flat(v) for k, v in buf0.items()}, 'batch': {k: flat(v) for k, v in batch.items()},
                     'losses': losses, 'outputs': {k: flat(v.detach()) for k, v in outs.items()}, 'final_buffers': {k: flat(v) for k, v in buf.items()}}
    json.dump(out, open(sys.argv[1], 'w'))
