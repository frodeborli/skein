# SPDX-License-Identifier: MIT OR Apache-2.0
"""prof.py <short.sqlite> <long.sqlite> <units> [wall seconds a unit]: the GPU time and the kernels of the work two nsys traces differ by (the same
command with more decode tokens, or one more prefill run: load, compilation and warm-up cancel), divided by <units> (tokens, or 1 for a prefill),
by operation class, the products by the weight's dtype; the CUDA runtime calls a unit. With the wall time a unit (from the benchmark): the GPU idle
time (launch and synchronisation gaps and the host's time between kernels). Traces: nsys profile -t cuda --cuda-graph-trace=node --export sqlite."""
import sqlite3, sys, re, collections, json

TN = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 30: 'BF16'}
def dtype(n, d):
    m = re.search(r'\(ggml_type\)(\d+)', d)
    if m: return TN.get(int(m.group(1)), 'type' + m.group(1))
    for k, v in (('nv_bfloat16', 'BF16'), ('bf16', 'BF16'), ('__half', 'F16'), ('f16', 'F16'), ('half', 'F16')):
        if k in d or k in n: return v
    if 'awq' in n or 'marlin' in n.lower() or 'q4k' in n or 'qmv' in n: return 'int4 (own/marlin)'
    if 'float' in d or 'f32' in n: return 'F32'
    return '?'
def cls(n, d):
    l = n.lower()
    if 'quantize' in l or 'stage_x' in l: return 'activation quantize'
    if any(w in l for w in ('mul_mat', 'gemm', 'gemv', 'marlin', 'mma', 'qmv', 'awq_m', 'cutlass', 'xmma', 'sm80_', 'sm86_', 'ampere_', 'splitk', 'cublas', 'dot_kernel')): return 'matmul ' + dtype(n, d)
    if any(w in l for w in ('flash', 'attn', 'attention', 'paged', 'fmha', 'soft_max')): return 'attention'
    if any(w in l for w in ('norm',)): return 'norms'
    if any(w in l for w in ('cpy', 'copy', 'convert', 'cast', 'get_rows', 'set_rows', 'concat', 'memcpy', 'reshape_and_cache', 'cont')): return 'copies, casts'
    if any(w in l for w in ('argmax', 'argsort', 'topk', 'top_k', 'sampl', 'sum_rows', 'reduce', 'gumbel')): return 'sampling, reductions'
    if any(w in l for w in ('triton', 'unary', 'bin_bcast', 'glu', 'silu', 'rope', 'rotary', 'scale', 'act_and_mul', 'elementwise', 'vectorized', 'add', 'mul', 'clamp', 'fill', 'arange', 'scatter', 'index')): return 'elementwise, rope'
    return 'other'
def load(f):
    c = sqlite3.connect(f)
    k = c.execute("select k.end-k.start, s.value, d.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName join StringIds d on d.id=k.demangledName").fetchall()
    t = collections.defaultdict(lambda: [0, 0])
    for dur, n, d in k:
        x = t[cls(n, d)]; x[0] += 1; x[1] += dur
    try: api = c.execute("select s.value, count(*), sum(r.end-r.start) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId group by s.value").fetchall()
    except sqlite3.OperationalError: api = []
    names = collections.Counter()
    for dur, n, d in k: names[n] += dur
    return t, {a: (n, s) for a, n, s in api}, names
(a, aa, an), (b, ba, bn), u = load(sys.argv[1]), load(sys.argv[2]), float(sys.argv[3])
wall = float(sys.argv[4]) if len(sys.argv) > 4 else None
rows = {}
for key in set(a) | set(b):
    n = (b[key][0] - a[key][0]) / u; us = (b[key][1] - a[key][1]) / u / 1e3
    if abs(us) > 0.05 or abs(n) > 0.05: rows[key] = (n, us)
busy = sum(v[1] for v in rows.values()); kern = sum(v[0] for v in rows.values())
out = {'kernels_a_unit': round(kern, 1), 'gpu_busy_us_a_unit': round(busy, 1)}
if wall: out |= {'wall_us_a_unit': round(wall * 1e6, 1), 'gpu_idle_us_a_unit': round(wall * 1e6 - busy, 1), 'gpu_busy_share': round(busy / (wall * 1e6), 3)}
out['classes'] = {k: {'kernels': round(v[0], 1), 'us': round(v[1], 1), 'share_of_busy': round(v[1] / busy, 3) if busy else None} for k, v in sorted(rows.items(), key=lambda x: -x[1][1])}
api = {}
for key in set(aa) | set(ba):
    n = (ba.get(key, (0, 0))[0] - aa.get(key, (0, 0))[0]) / u; us = (ba.get(key, (0, 0))[1] - aa.get(key, (0, 0))[1]) / u / 1e3
    if abs(n) >= 0.05: api[key] = {'calls': round(n, 2), 'us': round(us, 1)}
out['cuda_api_a_unit'] = dict(sorted(api.items(), key=lambda x: -x[1]['us']))
top = collections.Counter({k: (bn[k] - an.get(k, 0)) / u / 1e3 for k in bn})
out['top_kernels_us'] = {k[:70]: round(v, 1) for k, v in top.most_common(15)}
print(json.dumps(out, indent=1))
