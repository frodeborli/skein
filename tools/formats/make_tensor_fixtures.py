# SPDX-License-Identifier: MIT OR Apache-2.0
"""Small .npy, .npz and safetensors files written by NumPy and the safetensors library, and what they hold, for bindings/php/tests/formats_*.phpt.

<out>/expected.json: per file, per tensor: dtype (NumPy's name), shape and the values as Float64 (complex: [re, im] pairs).
usage: python make_tensor_fixtures.py <out dir>   (numpy, torch, safetensors)"""
import json, os, sys
import numpy as np
import torch
from safetensors.torch import save_file

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(3)
expected = {}


def note(file, name, a, dtype=None):
    a = np.asarray(a)
    vals = a.flatten(order="C")
    data = [[float(v.real), float(v.imag)] for v in vals] if a.dtype.kind == "c" else [float(v) for v in vals.astype(np.float64)]
    expected.setdefault(file, {})[name] = {"dtype": dtype or str(a.dtype), "shape": list(a.shape), "data": data}


arrays = {
    "f4": rng.standard_normal((2, 3)).astype(np.float32),
    "f2": rng.standard_normal((5,)).astype(np.float16),
    "i8": rng.integers(-1000, 1000, (2, 2, 2)).astype(np.int64),
    "u1_scalar": np.array(200, np.uint8),
    "bool": rng.random((3, 2)) > 0.5,
    "c8": (rng.standard_normal(3) + 1j * rng.standard_normal(3)).astype(np.complex64),
}
for k, a in arrays.items():
    np.save(os.path.join(out, k + ".npy"), a)
    note(k + ".npy", k, a)
f8 = np.asfortranarray(rng.standard_normal((3, 4)))   # stored column by column
np.save(os.path.join(out, "f8_fortran.npy"), f8)
note("f8_fortran.npy", "f8_fortran", f8)
be = rng.integers(-(2 ** 30), 2 ** 30, (2, 3)).astype(">i4")   # big-endian
np.save(os.path.join(out, "i4_big_endian.npy"), be)
note("i4_big_endian.npy", "i4_big_endian", be)
pair = {"weight": rng.standard_normal((4, 3)).astype(np.float32), "ids": np.arange(7, dtype=np.int32)}
np.savez(os.path.join(out, "stored.npz"), **pair)
np.savez_compressed(os.path.join(out, "deflated.npz"), **pair, zeros=np.zeros((64, 64), np.float32))
for k, a in pair.items():
    note("stored.npz", k, a)
    note("deflated.npz", k, a)
note("deflated.npz", "zeros", np.zeros((64, 64), np.float32))

t = {
    "bf16": torch.randn(3, 4, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16),
    "f16": torch.randn(5, generator=torch.Generator().manual_seed(2)).to(torch.float16),
    "i64": torch.arange(-3, 3, dtype=torch.int64).reshape(2, 3),
    "bool": torch.tensor([True, False, True]),
    "f8": torch.tensor([0.5, -1.75, 448.0, 0.001953125]).to(torch.float8_e4m3fn),
}
save_file(t, os.path.join(out, "mixed.safetensors"), metadata={"format": "pt", "note": "fixture"})
for k, v in t.items():
    note("mixed.safetensors", k, v.to(torch.float64).numpy() if v.dtype != torch.bool else v.numpy(), str(v.dtype).removeprefix("torch."))
# a sharded checkpoint as transformers writes one: two files and model.safetensors.index.json
sh = os.path.join(out, "sharded")
os.makedirs(sh, exist_ok=True)
a = {"model.embed.weight": torch.randn(6, 4, generator=torch.Generator().manual_seed(3))}
b = {"model.norm.weight": torch.ones(4), "lm_head.weight": torch.randn(6, 4, generator=torch.Generator().manual_seed(4))}
save_file(a, os.path.join(sh, "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
save_file(b, os.path.join(sh, "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
wm = {k: "model-00001-of-00002.safetensors" for k in a} | {k: "model-00002-of-00002.safetensors" for k in b}
json.dump({"metadata": {"total_size": 4 * (24 + 4 + 24)}, "weight_map": wm}, open(os.path.join(sh, "model.safetensors.index.json"), "w"), indent=1)
for k, v in (a | b).items():
    note("sharded", k, v.numpy())
json.dump(expected, open(os.path.join(out, "expected.json"), "w"))
print(len(expected), "files")
