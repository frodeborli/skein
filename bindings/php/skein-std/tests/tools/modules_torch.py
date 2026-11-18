# SPDX-License-Identifier: MIT OR Apache-2.0
"""PyTorch models whose state_dicts skein-std's layer objects load (ModulesTest.php): an nn.Sequential CNN (its batch norm trained a few steps,
so its running statistics and step count are its own) and a sequence model (Embedding, LSTM, GRU, LayerNorm, MultiheadAttention, GroupNorm,
Linear; its attention also with PyTorch's boolean attn_mask and key_padding_mask). Writes the two state_dicts as safetensors (by hand: no safetensors package needed) and, in a JSON file, the inputs and the outputs of
each model not training. Run with a Python that has torch: python -I modules_torch.py <dir>"""
import json, struct, sys
import torch, torch.nn as nn

torch.manual_seed(0)
out = sys.argv[1]

def save(path, sd):
    names = {torch.float32: 'F32', torch.int64: 'I64'}
    header, blobs, at = {}, [], 0
    for k, v in sd.items():
        b = v.detach().contiguous().cpu().numpy().tobytes()
        header[k] = {'dtype': names[v.dtype], 'shape': list(v.shape), 'data_offsets': [at, at + len(b)]}
        blobs.append(b); at += len(b)
    h = json.dumps(header).encode()
    h += b' ' * (-len(h) % 8)
    with open(path, 'wb') as f: f.write(struct.pack('<Q', len(h)) + h + b''.join(blobs))

cnn = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(4, 6, 3, padding=1), nn.GELU(),
                    nn.AvgPool2d(2), nn.Flatten(), nn.Linear(6 * 2 * 2, 5))
cnn.train()
with torch.no_grad():
    for _ in range(3): cnn(torch.randn(4, 3, 8, 8))   # (the running statistics move)
cnn.eval()

class SeqNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 8); self.lstm = nn.LSTM(8, 8); self.gru = nn.GRU(8, 8); self.ln = nn.LayerNorm(8)
        self.attn = nn.MultiheadAttention(8, 2, batch_first=True); self.gn = nn.GroupNorm(2, 8); self.head = nn.Linear(8, 3)
    def forward(self, tokens):
        y, _ = self.lstm(self.emb(tokens).transpose(0, 1))
        y, _ = self.gru(y)
        y = self.ln(y.transpose(0, 1))
        y = y + self.attn(y, y, y, need_weights=False)[0]
        y = self.gn(y.transpose(1, 2)).transpose(1, 2)
        return self.head(y)

seq = SeqNet().eval()
x = torch.randn(2, 3, 8, 8)
tokens = torch.tensor([[1, 4, 2, 9, 0], [3, 3, 7, 5, 8]])
with torch.no_grad():
    ref = {'cnn': {'x': x.flatten().tolist(), 'y': cnn(x).flatten().tolist()}, 'seq': {'tokens': tokens.flatten().tolist(), 'y': seq(tokens).flatten().tolist()}}
# SeqNet's MultiheadAttention with boolean masks (true: not looked at): an attn_mask [T, S], a key_padding_mask [B, S], both
y = torch.randn(2, 5, 8)
attn_mask = torch.tensor([[0, 1, 0, 1, 1], [0, 0, 1, 0, 1], [1, 0, 0, 0, 1], [0, 1, 1, 0, 0], [0, 0, 0, 1, 0]], dtype=torch.bool)
padding = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 1, 1]], dtype=torch.bool)
with torch.no_grad():
    ref['mha'] = {'y': y.flatten().tolist(), 'attn_mask': attn_mask.flatten().int().tolist(), 'key_padding_mask': padding.flatten().int().tolist(),
                  'attn': seq.attn(y, y, y, attn_mask=attn_mask, need_weights=False)[0].flatten().tolist(),
                  'padding': seq.attn(y, y, y, key_padding_mask=padding, need_weights=False)[0].flatten().tolist(),
                  'both': seq.attn(y, y, y, attn_mask=attn_mask, key_padding_mask=padding, need_weights=False)[0].flatten().tolist()}
save(f'{out}/torch-cnn.safetensors', cnn.state_dict())
save(f'{out}/torch-seq.safetensors', seq.state_dict())
json.dump(ref, open(f'{out}/torch-modules.json', 'w'))
print(list(cnn.state_dict().keys())); print(list(seq.state_dict().keys()))
