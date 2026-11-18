# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compares two GGUF files with llama.cpp's gguf-py: every metadata key (type and value; keys of only one file are listed, general.* cosmetics
ignored) and every tensor (type, shape, bytes). Run: PYTHONPATH=<llama.cpp>/gguf-py python gguf_compare.py <a.gguf> <b.gguf> [--tensors-only]"""
import sys
import numpy as np
from gguf import GGUFReader

a, b = GGUFReader(sys.argv[1]), GGUFReader(sys.argv[2])
only_tensors = '--tensors-only' in sys.argv
COSMETIC = {'general.name', 'general.basename', 'general.size_label', 'general.sampling.top_p', 'general.sampling.temp', 'general.sampling.top_k', 'general.finetune', 'general.quantized_by'}
bad = 0
if not only_tensors:
    ka, kb = set(a.fields), set(b.fields)
    for k in sorted((ka ^ kb) - COSMETIC):
        if k.startswith('GGUF.'): continue
        print('only in', 'first' if k in ka else 'second', k); bad += 1
    for k in sorted((ka & kb) - COSMETIC):
        if k in ('GGUF.kv_count',): continue
        fa, fb = a.fields[k], b.fields[k]
        if [t.name for t in fa.types] != [t.name for t in fb.types]: print('type', k, [t.name for t in fa.types], [t.name for t in fb.types]); bad += 1
        elif fa.contents() != fb.contents(): print('value', k, str(fa.contents())[:100], str(fb.contents())[:100]); bad += 1
ta, tb = {t.name: t for t in a.tensors}, {t.name: t for t in b.tensors}
for n in sorted(set(ta) ^ set(tb)): print('tensor only in', 'first' if n in ta else 'second', n); bad += 1
same = 0
for n in sorted(set(ta) & set(tb)):
    x, y = ta[n], tb[n]
    if x.tensor_type != y.tensor_type or list(x.shape) != list(y.shape): print('tensor', n, x.tensor_type.name, list(x.shape), y.tensor_type.name, list(y.shape)); bad += 1; continue
    if np.asarray(x.data).tobytes() != np.asarray(y.data).tobytes():
        xb, yb = np.frombuffer(np.asarray(x.data).tobytes(), np.uint8), np.frombuffer(np.asarray(y.data).tobytes(), np.uint8)
        print('bytes', n, x.tensor_type.name, int((xb != yb).sum()), 'of', xb.size, 'differ'); bad += 1
    else: same += 1
print(f'{same} tensors identical, {bad} differences')
sys.exit(1 if bad else 0)
