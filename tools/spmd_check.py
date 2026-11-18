# SPDX-License-Identifier: MIT OR Apache-2.0
"""spmd_check.py [--mesh 4|2x2] <module.mlir>...: runs each partitioned StableHLO module that the pjrt backend wrote (SKEIN_PJRT_DUMP_DIR) on XLA's CPU
client with as many host devices as its mesh has (JAX's: XLA_FLAGS=--xla_force_host_platform_device_count) and the same module with a mesh of one device,
on the same arguments, and prints the largest difference of the results. The arguments: those of the module's first run when the backend wrote them
(module-*.argK.bin: a run with the mesh "1", whose module --mesh gives the sizes), else random ones. It checks the meaning of Skein's shardings (Shardy) without the C plugin of XLA's CPU
client. Run with the pjrt venv's python (jax): XLA_FLAGS=--xla_force_host_platform_device_count=8 JAX_PLATFORMS=cpu python -I tools/spmd_check.py ..."""
import re, sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)   # (Int64 and Float64 arguments as they are)
from jax._src import compiler, xla_bridge
from jax._src.lib import xla_client as xc
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

ET = {'f32': np.float32, 'f64': np.float64, 'f16': np.float16, 'i64': np.int64, 'i32': np.int32, 'i8': np.int8, 'ui8': np.uint8, 'i1': np.bool_}
try:
    import ml_dtypes; ET['bf16'] = ml_dtypes.bfloat16
except ImportError:
    pass
backend = xla_bridge.get_backend('cpu')

def ttype(t):
    m = re.fullmatch(r'tensor<((?:\d+x)*)(\w+)>', t)
    return tuple(int(d) for d in m.group(1).split('x') if d), ET[m.group(2)]

def spec(s):
    return P(*[(d[1:-1].strip('"') or None) for d in re.findall(r'\{[^}]*\}', s)])

def run(text, axes, sizes, args):
    n = int(np.prod(sizes))
    devs = backend.devices()[:n]
    mesh = Mesh(np.array(devs).reshape(sizes), tuple(axes))
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=n, device_assignment=np.arange(n).reshape(1, n))
    opts.executable_build_options.use_spmd_partitioning = True
    opts.executable_build_options.use_shardy_partitioner = True
    exe = backend.compile_and_load(text, xc.DeviceList(tuple(devs)), opts)
    sig = text[text.index('@main('):]
    head = sig[:sig.index(') {\n')]
    ins = re.findall(r'%arg\d+: (tensor<[^>]*>) \{sdy\.sharding = #sdy\.sharding<@mesh, (\[[^\]]*\])>\}', head)
    outs = re.findall(r'(tensor<[^>]*>) \{sdy\.sharding = #sdy\.sharding<@mesh, (\[[^\]]*\])>\}', head.split(') -> (')[1])
    arrs = [jax.device_put(a, NamedSharding(mesh, spec(s))) for a, (_, s) in zip(args, ins)]
    if n > 1:   # what the partitioner made of it: the collectives in the compiled module
        try:
            hlo = exe.hlo_modules()[0].to_string()
            run.collectives = {c: hlo.count(' %s(' % c) for c in ('all-reduce', 'all-gather', 'reduce-scatter', 'all-to-all', 'collective-permute') if hlo.count(' %s(' % c)}
        except Exception as e:
            run.collectives = {'?': str(e)[:60]}
    res = exe.execute_sharded(arrs).disassemble_into_single_device_arrays()
    r = []
    for (t, s), parts in zip(outs, res):
        shape, _ = ttype(t)
        r.append(np.asarray(jax.make_array_from_single_device_arrays(shape, NamedSharding(mesh, spec(s)), parts)))
    return r

import os
worst = 0.0
files = sys.argv[1:]
want = None
if files and files[0] == '--mesh':
    want = [int(x) for x in files[1].split('x')]; files = files[2:]
for path in files:
    text = open(path).read()
    mm = re.search(r'sdy\.mesh @mesh = <\[([^\]]*)\]>', text)
    if not mm:
        continue
    axes = re.findall(r'"(\w+)"=\d+', mm.group(1)); sizes = [int(x) for x in re.findall(r'=(\d+)', mm.group(1))]
    if want and len(want) == len(axes) and all(x == 1 for x in sizes):   # a module of the mesh "1": partitioned with --mesh's sizes
        sizes = want
        new = 'sdy.mesh @mesh = <[%s]>' % ', '.join('"%s"=%d' % (a, n) for a, n in zip(axes, sizes))
        text = re.sub(r'mhlo\.num_partitions = \d+', 'mhlo.num_partitions = %d' % int(np.prod(sizes)), text.replace(mm.group(0), new))
        mm = re.search(r'sdy\.mesh @mesh = <\[([^\]]*)\]>', text)
    if int(np.prod(sizes)) == 1:
        continue
    head = text[text.index('@main('):]; head = head[:head.index(') {\n')]
    rng = np.random.default_rng(7)
    args = []
    for k, t in enumerate(re.findall(r'%arg\d+: (tensor<[^>]*>)', head)):
        shape, dt = ttype(t)
        bin_ = path[:-len('.mlir')] + '.arg%d.bin' % k
        if os.path.exists(bin_): args.append(np.fromfile(bin_, dtype=dt).reshape(shape)); continue
        if np.issubdtype(dt, np.integer): args.append(rng.integers(0, 64, size=shape).astype(dt))
        elif dt == np.bool_: args.append(rng.integers(0, 2, size=shape).astype(dt))
        elif not shape: args.append(np.array(rng.uniform(1, 3), dtype=dt))   # (a scalar of the run: an exponent, a step number)
        else: args.append(rng.uniform(0.0, 0.5, size=shape).astype(dt))   # (positive: second moments, norms' weights)
    one = re.sub(r'mhlo\.num_partitions = \d+', 'mhlo.num_partitions = 1', text.replace(mm.group(0), 'sdy.mesh @mesh = <[%s]>' % ', '.join('"%s"=1' % a for a in axes)))
    a = run(text, axes, sizes, args); b = run(one, axes, [1] * len(sizes), args)
    def diff(x, y):
        x = x.astype(np.float64); y = y.astype(np.float64)
        same = (x == y) | (np.isnan(x) & np.isnan(y))   # (NaN where one device has NaN too: the same)
        return float(np.max(np.where(same, 0.0, np.abs(x - y) / (1 + np.abs(y))))) if x.size else 0.0
    d = max(diff(x, y) for x, y in zip(a, b))
    nan = sum(int(np.isnan(y.astype(np.float64)).sum()) for y in b)
    worst = max(worst, d)
    print('%s%s: mesh %s, %d results, largest relative difference to one device %.3g%s' % (path.split('/')[-1], ' (its arguments)' if os.path.exists(path[:-len('.mlir')] + '.arg0.bin') else ' (random arguments)', 'x'.join(map(str, sizes)), len(a), d, ' (%d NaN in both)' % nan if nan else '') + '; collectives %s' % getattr(run, 'collectives', {}))
print('worst %.3g' % worst)
