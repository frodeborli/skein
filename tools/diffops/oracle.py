# SPDX-License-Identifier: MIT OR Apache-2.0
"""tools/diffops/oracle.py <run dir>[=<machine>]... --doc <coverage.md> [--json <results.json>]

Checks what tools/diffops/run.php wrote (one directory per process: the same seeded cases, each run on some targets) against torch in Float64:
each operation's results rounded once to the result's dtype, and the gradients of the same loss. Status per case and target:
  ok        within the tolerance of the operation's contract
  mismatch  out of it (a bug: the values, the dtype or the shape differ)
  fallback  a plan ran on another backend than the target's (a silent fallback)
  error     the target refused the case with an error (unsupported: the message says why)
  crash     the process died (an abort in a backend)
Prints the mismatches and fallbacks, writes the coverage matrix (operation x target x {forward, gradient}), exits 1 when any case is a
mismatch or fallback, or an error that is not in KNOWN_ERRORS (deliberate, documented refusals)."""
import json, math, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore', message='index_reduce')   # (torch: "index_reduce() is in beta"; the oracle of scatter_max/min)

torch.set_default_dtype(torch.float64)
TD = {'Float64': torch.float64, 'Float32': torch.float32, 'Float16': torch.float16, 'BFloat16': torch.bfloat16, 'Int64': torch.int64, 'Int32': torch.int32,
      'Int16': torch.int16, 'Int8': torch.int8, 'UInt8': torch.uint8, 'Bool': torch.bool, 'UInt32': torch.int64, 'UInt64': torch.int64, 'UInt16': torch.int64}
EPS = {'Float64': 2.0 ** -52, 'Float32': 2.0 ** -23, 'Float16': 2.0 ** -10, 'BFloat16': 2.0 ** -7}
FLOATS = set(EPS)
# (widen round 15) complex values: compared as their real view [..., 2] in the component dtype
COMPONENT = {'Complex64': 'Float32', 'Complex128': 'Float64'}
TD.update({'Complex64': torch.complex64, 'Complex128': torch.complex128})


def comp(dt):
    return COMPONENT.get(dt, dt)

# what the contract allows: exact (bit for bit after rounding once), elem (a few ulp per element), comp (a composite: relative to the largest
# magnitude), mm (a composite with Float32 products at matmul precision 'high')
EXACT = {'neg', 'abs', 'maximum', 'minimum', 'less', 'equal', 'where', 'cast', 'bitcast', 'max', 'min', 'argmax', 'reshape', 'permute', 'broadcast_to', 'slice', 'pad',
         'flip', 'update_slice', 'concat', 'contiguous', 'take', 'topk', 'set_rows', 'embedding', 'full', 'arange', 'repeat_interleave',
         'bitwise_and', 'bitwise_or', 'bitwise_xor', 'bitwise_left_shift', 'bitwise_right_shift',
         'greater', 'less_equal', 'greater_equal', 'not_equal', 'logical_and', 'logical_or', 'logical_not', 'isnan', 'isinf', 'isfinite', 'floor', 'ceil',
         'trunc', 'round', 'sign', 'clamp', 'relu', 'hardtanh', 'stack', 'roll', 'tile', 'any', 'all', 'argmin', 'cummax', 'cummin', 'sort', 'argsort', 'take_along_axis', 'triu', 'tril', 'one_hot', 'max_pool2d',
         'nonzero', 'masked_select', 'masked_scatter', 'unique', 'complex', 'real', 'imag', 'conj', 'view_as_real', 'view_as_complex'}
ELEM = {'exp', 'log', 'sqrt', 'sin', 'cos', 'tanh', 'erf', 'sigmoid', 'reciprocal', 'rsqrt', 'log1p', 'silu', 'softplus', 'gelu', 'add', 'sub', 'mul', 'div', 'pow',
        'floor_divide', 'remainder', 'fmod', 'elu', 'leaky_relu', 'tan', 'atan', 'asin', 'acos', 'atan2', 'sinh', 'cosh', 'expm1', 'log2', 'log10',
        'hardsigmoid', 'hardswish', 'mish', 'selu', 'logsigmoid', 'softsign', 'glu'}
MM = {'matmul', 'attention', 'conv1d', 'conv2d', 'einsum', 'conv_transpose2d'}

# deliberate refusals: (operation, target pattern, message pattern) -> the reason, listed in the coverage document
KNOWN_ERRORS = [
    ('pad', '', 'widths must be non-negative', 'negative widths (cropping) are refused, as numpy.pad does: slice() crops'),
    ('bitwise_.*', 'ggml', 'bitwise operations on integers|bitwise_.* is not translated', 'ggml has no integer bit operations (it holds integers as Int32 and computes in Float32)'),
    ('bitcast', 'ggml', 'bitcast is not translated|bitcast of dtype (15|float64)|a Float64 input that is not only cast', 'ggml has no view that reads a tensor as another type (its views keep the type): on a ggml device, placement runs a bitcast on reference:cpu'),
    ('div', 'ggml', 'div of dtype (15|float64)', 'true division of integers is Float64 (numpy\'s promotion), which ggml does not hold'),
    ('add|mul', 'ggml', 'past 2\\^[0-9]+: its arithmetic runs in Float32', 'an integer input is taken within the largest bound (2^22, 2^20 .. 2^10) that proves ggml\'s Float32 arithmetic of it exact, and checked when uploaded: past it, an error instead of a rounded result (round 73)'),
    ('mul|sum|prod|matmul|cumsum|cumprod', 'ggml', 'of integers not proven within 2\\^24', 'ggml computes integers in Float32 (exact within 2^24): arithmetic that no bound of its inputs (down to 2^10, checked when uploaded) proves exact runs on another device (round 73)'),
    # (widen round 15) a case with a complex input: matched by complex_refusal() (whatever step the target refuses first), listed here for the document
    ('(any case of a complex input or result)', 'ggml', '(never matched by name)', 'ggml has no complex numbers: a graph on ggml alone is refused at its first complex (or Float64 component) step; placement over a ggml device and reference:cpu runs those steps there (widen round 15)'),
    ('(any case of a complex input or result)', 'pjrt', '(never matched by name)', 'the StableHLO translation has no complex types yet (widen round 15; placement over pjrt and reference:cpu is not checked for them)'),
]


def load(d, spec):
    n = int(np.prod(spec['shape'])) if spec['shape'] else 1
    c = spec['dtype'] in COMPONENT   # (complex: pairs, as [..., 2])
    a = np.fromfile(os.path.join(d, spec['file']), dtype='<f8') if n else np.zeros(0)
    return a.reshape(list(spec['shape']) + ([2] if c else []))


def tens(a, dt):
    t = torch.from_numpy(np.array(a, dtype=np.float64))
    if dt in COMPONENT:
        return torch.view_as_complex(t.contiguous())   # (complex128: the input's values exactly)
    if dt in FLOATS:
        return t   # (exact: the input's values, computed in Float64)
    if dt == 'Bool':
        return t != 0
    return t.to(TD[dt])


def sl(r):
    r = list(r) + [None] * (3 - len(r))
    return slice(r[0], r[1], r[2])


def neg_idx(i, n):
    return torch.where(i < 0, i + n, i)


def build(op, I, a, dts):
    """the results in Float64 (or the integer/Bool dtype the op computes in)"""
    x = I.get('x')
    if op in ('neg', 'exp', 'log', 'sqrt', 'sin', 'cos', 'tanh', 'erf', 'sigmoid', 'reciprocal', 'abs', 'rsqrt', 'log1p'):
        return [getattr(torch, op)(x)]
    if op == 'silu': return [F.silu(x)]
    if op == 'softplus': return [torch.log1p(torch.exp(-x.abs())) + torch.clamp(x, min=0)]
    if op in ('tan', 'atan', 'asin', 'acos', 'sinh', 'cosh', 'expm1', 'log2', 'log10'): return [getattr(torch, op)(x)]
    if op in ('hardsigmoid', 'hardswish', 'mish', 'selu', 'logsigmoid', 'softsign'): return [getattr(F, op)(x)]
    if op == 'hardtanh': return [F.hardtanh(x, a['min'], a['max'])]
    if op == 'glu': return [F.glu(x, a['axis'])]
    if op == 'relu': return [F.relu(x)]
    if op == 'elu': return [F.elu(x)]
    if op == 'leaky_relu': return [F.leaky_relu(x, 0.01)]
    if op == 'gelu': return [F.gelu(x, approximate='tanh' if a['approximate'] else 'none')]
    A, B = I.get('a'), I.get('b')
    if op == 'floor_divide' and A.is_floating_point() and B.is_floating_point(): return [torch.floor(A / B)]
    if op in ('add', 'sub', 'mul', 'maximum', 'minimum', 'less', 'equal', 'remainder', 'fmod', 'bitwise_and', 'bitwise_or', 'bitwise_xor', 'bitwise_left_shift', 'bitwise_right_shift', 'floor_divide'):
        A2, B2 = (A, B)
        if A.dtype != B.dtype and not (A.is_floating_point() and B.is_floating_point()):
            ct = torch.promote_types(A.dtype, B.dtype); A2, B2 = A.to(ct), B.to(ct)
        f = {'add': torch.add, 'sub': torch.sub, 'mul': torch.mul, 'maximum': torch.maximum, 'minimum': torch.minimum, 'less': torch.lt, 'equal': torch.eq,
             'remainder': torch.remainder, 'fmod': torch.fmod, 'bitwise_and': torch.bitwise_and, 'bitwise_or': torch.bitwise_or, 'bitwise_xor': torch.bitwise_xor,
             'bitwise_left_shift': torch.bitwise_left_shift, 'bitwise_right_shift': torch.bitwise_right_shift, 'floor_divide': torch.floor_divide}[op]
        return [f(A2, B2)]
    if op == 'div': return [A / B if A.is_complex() or B.is_complex() else A.double() / B.double()]
    if op == 'floor_divide' and A.is_floating_point() and B.is_floating_point(): return [torch.floor(A / B)]
    if op == 'pow': return [torch.pow(A, B)]
    if op == 'where': return [torch.where(I['c'], I['a'], I['b'])]
    if op == 'bitcast': return [x.detach().to(TD[dts['x']]).view(TD[a['to']])]   # (x is held in Float64 here: its own dtype first; no gradient)
    if op == 'cast':
        to = a['to']
        if to in FLOATS: return [x.double() if x.dtype != torch.bool else x.double()]
        if to == 'Bool': return [x != 0]
        if x.is_floating_point(): x = torch.trunc(x)
        return [x.to(torch.int64).to(TD[to])]
    if op in ('sum', 'max', 'prod', 'min', 'mean'):
        ax = a['axis']; kd = a['keepdims']
        dims = None if ax is None else ([ax] if isinstance(ax, int) else ax)
        if op == 'sum':
            if not x.is_floating_point() and not x.is_complex(): x = x.to(torch.int64)
            return [x.sum() if dims is None and not kd else x.sum(dim=dims if dims is not None else tuple(range(x.dim())), keepdim=kd)]
        if op == 'mean': return [x.mean() if dims is None and not kd else x.mean(dim=dims if dims is not None else tuple(range(x.dim())), keepdim=kd)]
        if op == 'prod':
            if not x.is_floating_point(): x = x.to(torch.int64)
            y = x
            for d in sorted([d % max(1, x.dim()) for d in (dims if dims is not None else range(x.dim()))], reverse=True):
                y = y.prod(dim=d, keepdim=kd)
            return [y]
        f = torch.amax if op == 'max' else torch.amin
        return [f(x) if dims is None and not kd else f(x, dim=dims if dims is not None else tuple(range(x.dim())), keepdim=kd)]
    if op == 'argmax': return [torch.argmax(x, dim=a['axis'])]
    if op == 'matmul': return [torch.matmul(A, B) if A.is_floating_point() or A.is_complex() else torch.matmul(A.to(torch.int64), B.to(torch.int64))]
    if op == 'reshape': return [x.reshape(a['shape'])]
    if op == 'permute': return [x.permute(*a['axes'])]
    if op == 'broadcast_to': return [torch.broadcast_to(x, a['shape'])]
    if op == 'slice':
        if any(len(r) > 2 and r[2] is not None and r[2] < 0 for r in a['ranges']): return [neg_slice(x, a['ranges'])]
        return [x[tuple(sl(r) for r in a['ranges'])]]
    if op == 'pad':
        w = a['widths']
        shape = [s + lo + hi for s, (lo, hi) in zip(x.shape, w)]
        y = torch.full(shape, a['value'], dtype=x.dtype)
        y = y.clone()
        y[tuple(slice(lo, lo + s) for s, (lo, hi) in zip(x.shape, w))] = x
        return [y]
    if op == 'flip':
        ax = a['axes']; ax = list(range(x.dim())) if ax is None else ([ax] if isinstance(ax, int) else ax)
        return [torch.flip(x, ax)]
    if op == 'update_slice':
        y = x.clone(); u = I['u']
        y[tuple(slice(s, s + n) for s, n in zip(a['start'], u.shape))] = u.to(y.dtype)
        return [y]
    if op == 'concat':
        xs = [I[k] for k in sorted(I, key=lambda k: int(k[1:]))]
        return [torch.cat(xs, dim=a['axis'])]
    if op == 'contiguous': return [x.clone()]
    if op == 'take':
        ax = a['axis'] % x.dim(); i = neg_idx(I['i'].to(torch.int64), x.shape[ax])
        y = torch.index_select(x, ax, i.reshape(-1))
        return [y.reshape(list(x.shape[:ax]) + list(i.shape) + list(x.shape[ax + 1:]))]
    if op == 'scatter_add':
        ax = a['axis'] % x.dim(); i = neg_idx(I['i'].to(torch.int64), x.shape[ax])
        u = I['u'].reshape(list(x.shape[:ax]) + [i.numel()] + list(x.shape[ax + 1:]))
        return [torch.index_add(x, ax, i.reshape(-1), u)]
    if op in ('scatter_max', 'scatter_min'):
        ax = a['axis'] % x.dim(); i = neg_idx(I['i'].to(torch.int64), x.shape[ax])
        u = I['u'].reshape(list(x.shape[:ax]) + [i.numel()] + list(x.shape[ax + 1:]))
        return [torch.index_reduce(x, ax, i.reshape(-1), u, 'amax' if op == 'scatter_max' else 'amin', include_self=False)]
    if op == 'topk':
        xx = x if x.is_floating_point() else x.to(torch.int64)
        v, i = torch.sort(xx, dim=a['axis'], descending=a['largest'], stable=True)
        k = a['k']; ax = a['axis']
        return [v.narrow(ax, 0, k).to(x.dtype) if not x.is_floating_point() else torch.gather(x, ax, i.narrow(ax, 0, k)), i.narrow(ax, 0, k)]
    if op == 'set_rows':
        y = x.clone(); y[I['i']] = I['u']
        return [y]
    if op == 'embedding': return [x[I['i']]]
    if op == 'full':
        dt = a['dtype']
        return [torch.full(a['shape'], a['value'], dtype=torch.float64 if dt in FLOATS else TD[dt])]
    if op == 'arange':
        dt = a['dtype']
        n = max(0, math.ceil((a['stop'] - a['start']) / a['step']))
        r = a['start'] + torch.arange(n, dtype=torch.float64) * a['step']
        return [r if dt in FLOATS else r.to(TD[dt])]
    if op == 'softmax': return [torch.softmax(x, dim=a['axis'])]
    if op == 'log_softmax': return [torch.log_softmax(x, dim=a['axis'])]
    if op == 'l2_normalize': return [x * torch.rsqrt((x * x).sum(dim=a['axis'], keepdim=True) + 1e-6)]
    if op == 'rms_norm':
        y = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)
        return [y * I['w'] if 'w' in I else y]
    if op == 'layer_norm': return [F.layer_norm(x, x.shape[-1:], I.get('w'), I.get('b'), 1e-5)]
    if op == 'cross_entropy':
        V = x.shape[-1]; t = I['t'].reshape(-1)
        ig = a['ignore'] if a['ignore'] is not None else -100
        y = F.cross_entropy(x.reshape(-1, V), t, reduction=a['reduction'], ignore_index=ig)
        return [y.reshape(I['t'].shape) if a['reduction'] == 'none' else y]
    if op == 'attention':
        q, k, v = I['q'], I['k'], I['v']
        g = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(g, dim=1); v = v.repeat_interleave(g, dim=1)
        s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        if a['causal']:
            T, S = q.shape[-2], k.shape[-2]
            m = torch.arange(S)[None, :] <= torch.arange(T)[:, None] + S - T
            s = s.masked_fill(~m, -math.inf)
        return [torch.softmax(s, dim=-1) @ v]
    if op == 'rope':
        p = I['p'].double(); D = x.shape[-1]; rd = a['rd'] or D
        inv = torch.tensor([1.0 / a['theta'] ** (2 * i / rd) for i in range(rd // 2)]).float().double()
        ang = p[:, None] * inv[None, :]
        c, s = torch.cos(ang), torch.sin(ang)
        xr, xp = x[..., :rd], x[..., rd:]
        if a['il']:
            x1, x2 = xr[..., 0::2], xr[..., 1::2]
            o = torch.stack([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).reshape(xr.shape)
        else:
            x1, x2 = xr[..., :rd // 2], xr[..., rd // 2:]
            o = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
        return [torch.cat([o, xp], dim=-1)]
    if op == 'conv1d': return [F.conv1d(x, I['w'], I.get('b'), a['stride'], a['padding'], a['dilation'])]
    if op == 'conv2d': return [F.conv2d(x, I['w'], I.get('b'), a['stride'], a['padding'], a['dilation'], a.get('groups', 1))]
    if op == 'group_norm': return [F.group_norm(x, a['groups'], I.get('w'), I.get('b'), a['eps'])]
    if op == 'repeat_interleave': return [torch.repeat_interleave(x, a['times'], dim=a['axis'])]
    # the compositions of skein-std
    if op in ('greater', 'less_equal', 'greater_equal', 'not_equal'):
        return [{'greater': torch.gt, 'less_equal': torch.le, 'greater_equal': torch.ge, 'not_equal': torch.ne}[op](A, B)]
    if op in ('logical_and', 'logical_or'): return [(torch.logical_and if op == 'logical_and' else torch.logical_or)(A, B)]
    if op == 'logical_not': return [torch.logical_not(x)]
    if op in ('isnan', 'isinf', 'isfinite'): return [getattr(torch, op)(A / B)]
    if op in ('floor', 'ceil', 'trunc', 'round', 'sign'): return [getattr(torch, op)(x) if x.is_floating_point() else (torch.sign(x) if op == 'sign' else x.clone())]
    if op == 'clamp': return [torch.clamp(x, a['min'], a['max'])]
    if op in ('any', 'all'):
        ax = a['axis']; dims = tuple(range(x.dim())) if ax is None else (ax,) if isinstance(ax, int) else tuple(ax)
        y = x != 0
        for d in sorted([d % max(1, x.dim()) for d in dims], reverse=True): y = getattr(y, op)(dim=d, keepdim=a['keepdims'])
        return [y]
    if op == 'argmin': return [torch.argmin(x, dim=a['axis'])]
    if op in ('variance', 'std'):
        ax = a['axis']; dims = tuple(range(x.dim())) if ax is None else ax
        return [(torch.var if op == 'variance' else torch.std)(x, dim=dims, correction=a['correction'], keepdim=a['keepdims'])]
    if op == 'logsumexp':
        ax = a['axis']; dims = tuple(range(x.dim())) if ax is None else ax
        return [torch.logsumexp(x, dim=dims, keepdim=a['keepdims'])]
    if op == 'norm':
        o = {'inf': math.inf, '-inf': -math.inf}.get(a['ord'], a['ord'])
        return [torch.linalg.vector_norm(x, ord=o, dim=a['axis'], keepdim=a['keepdims'])]
    if op in ('cumsum', 'cumprod'):
        y = getattr(torch, op)(x, dim=a['axis'])
        return [y if x.is_floating_point() else y.to(x.dtype)]
    if op in ('cummax', 'cummin'): return [getattr(torch, op)(x, dim=a['axis']).values]
    if op == 'complex': return [torch.complex(I['a'], I['b'])]   # (widen round 15: complex dtypes)
    if op in ('real', 'imag', 'angle'): return [getattr(torch, op)(x)]
    if op == 'conj': return [torch.conj(x).resolve_conj()]
    if op == 'view_as_real': return [torch.view_as_real(x)]
    if op == 'view_as_complex': return [torch.view_as_complex(x.contiguous())]
    if op in ('nonzero', 'masked_select', 'unique'):   # (widen round 15: the bounded form: size rows, those after the count the fill)
        n, f = a['size'], a['fill']
        def bounded(t):
            if t.shape[0] >= n: return t[:n]
            return torch.cat([t, torch.full((n - t.shape[0],) + tuple(t.shape[1:]), f, dtype=t.dtype)])
        if op == 'nonzero':
            i = torch.nonzero(x)
            return [bounded(i), torch.tensor(i.shape[0])]
        if op == 'masked_select':
            v = torch.masked_select(x, I['m'])
            return [bounded(v), torch.tensor(v.shape[0])]
        v, inv, cnt = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
        c = torch.cat([cnt, torch.zeros(max(0, n - cnt.shape[0]), dtype=cnt.dtype)])[:n]
        return [bounded(v), inv, c, torch.tensor(v.shape[0])]
    if op == 'masked_scatter':
        m = torch.broadcast_to(I['m'], x.shape)
        return [x.masked_scatter(m, I['u'])]
    if op in ('sort', 'argsort'):
        v, i = torch.sort(x, dim=a['axis'], descending=a['descending'], stable=True)
        return [v, i] if op == 'sort' else [i]
    if op in ('mse_loss', 'l1_loss'): return [getattr(F, op)(I['x'], I['y'], reduction=a['reduction'])]
    if op == 'binary_cross_entropy': return [F.binary_cross_entropy(I['x'], I['y'], reduction=a['reduction'])]
    if op == 'smooth_l1_loss': return [F.smooth_l1_loss(I['x'], I['y'], reduction=a['reduction'], beta=a['beta'])]
    if op == 'cosine_similarity': return [F.cosine_similarity(I['a'], I['b'], dim=a['axis'])]
    if op == 'atan2': return [torch.atan2(I['a'], I['b'])]
    if op == 'stack': return [torch.stack([I[k] for k in sorted(I) if k[0] == 'x'], a['axis'])]
    if op == 'roll': return [torch.roll(x, a['shifts'], a['axis'])]
    if op == 'tile': return [torch.tile(x, a['reps'])]
    if op == 'conv_transpose2d': return [F.conv_transpose2d(x, I['w'], I.get('b'), a['stride'], a['padding'], a['output_padding'], 1, a['dilation'])]
    if op == 'huber_loss': return [F.huber_loss(I['x'], I['y'], reduction=a['reduction'], delta=a['delta'])]
    if op == 'binary_cross_entropy_with_logits': return [F.binary_cross_entropy_with_logits(I['x'], I['y'], reduction=a['reduction'])]
    if op == 'nll_loss': return [F.nll_loss(F.log_softmax(I['x'], 1), I['i'], reduction=a['reduction'])]
    if op == 'kl_div': return [F.kl_div(F.log_softmax(I['x'], 1), I['y'] / I['y'].sum(1, keepdim=True), reduction=a['reduction'])]
    if op == 'take_along_axis':
        ax = a['axis'] % x.dim(); i = neg_idx(I['i'].to(torch.int64), x.shape[ax])
        shape = list(x.shape); shape[ax] = i.shape[ax]
        return [torch.gather(x, ax, torch.broadcast_to(i, shape))]
    if op == 'triu': return [torch.triu(x, a['diagonal'])]
    if op == 'tril': return [torch.tril(x, a['diagonal'])]
    if op == 'one_hot':
        y = F.one_hot(I['i'].to(torch.int64), a['n'])
        return [y.double() if a['dtype'] in FLOATS else y.to(TD[a['dtype']])]
    if op == 'einsum': return [torch.einsum(a['spec'], *[I[k] for k in sorted(I, key=lambda k: int(k[1:]))])]
    if op == 'max_pool2d': return [F.max_pool2d(x, a['kernel'], a['stride'], a['padding'])]
    # linear algebra (skein-std's Skein\linalg)
    LA = torch.linalg
    if op == 'cholesky':
        n = x.shape[-1]
        y = LA.cholesky(x @ x.mT + n * torch.eye(n, dtype=x.dtype))
        return [y.mT if a['upper'] else y]
    if op == 'triangular_solve':
        n = I['a'].shape[-1]
        A = I['a'] + n * torch.eye(n, dtype=I['a'].dtype)
        lower = a['lower']
        A = A.tril() if lower else A.triu()
        if a['unit']: A = A - torch.diag_embed(A.diagonal(dim1=-2, dim2=-1)) + torch.eye(n, dtype=A.dtype)
        if a['transpose']: A, lower = A.mT, not lower
        return [LA.solve_triangular(A, I['b'], upper=not lower, left=a['left'])]
    if op == 'lu': return list(LA.lu(I['a']))
    if op == 'det': return [leibniz_det(I['a'])]
    if op == 'slogdet': return list(LA.slogdet(I['a']))
    if op == 'inv': return [LA.inv(I['a'])]
    if op == 'solve': return [LA.solve(I['a'], I['b'])]
    if op == 'qr':
        r = LA.qr(I['a'], mode='reduced' if a['mode'] == 'r' else a['mode'])   # (mode 'r': the same R, from 'reduced': torch differentiates only that)
        return [r.R] if a['mode'] == 'r' else [r.Q, r.R]
    if op in ('eigh', 'eigvalsh'):
        A = (I['a'] + I['a'].mT) / 2
        if op == 'eigvalsh': return [LA.eigvalsh(A)]
        w, v = LA.eigh(A)
        return [w, v * colsign(v)]
    if op in ('svd', 'svdvals'):
        if op == 'svdvals': return [LA.svdvals(I['a'])]
        u, sv, vh = LA.svd(I['a'], full_matrices=False)
        sg = colsign(u)
        return [u * sg, sv, vh * sg.mT]
    if op == 'pinv': return [LA.pinv(I['a'])]
    if op == 'lstsq':
        b = I['b']
        vec = b.dim() == I['a'].dim() - 1
        x_ = LA.pinv(I['a']) @ (b.unsqueeze(-1) if vec else b)
        return [x_.squeeze(-1) if vec else x_]
    # Fourier transforms (skein-std's Skein\fft): complex values as [re, im]
    if op in ('fft', 'ifft', 'rfft', 'irfft', 'fftn', 'ifftn', 'rfftn', 'irfftn'):
        z = torch.complex(x, I['y']) if 'y' in I else x
        f = getattr(torch.fft, op)
        r = f(z, n=a['n'], dim=a['axis'], norm=a['norm']) if 'n' in a else f(z, s=a['s'], dim=a['axes'], norm=a['norm'])
        return [r] if not r.is_complex() else [r.real, r.imag]
    if op == 'avg_pool2d': return [F.avg_pool2d(x, a['kernel'], a['stride'], a['padding'])]
    raise KeyError(op)


def leibniz_det(a):
    """the determinant as the sum over permutations (n <= 5): its autograd gradient is the cofactors exactly, also of a singular matrix (torch's
    det backward returns zeros for some singular matrices)"""
    import itertools
    n = a.shape[-1]
    if n > 5: return torch.linalg.det(a)
    tot = torch.zeros(a.shape[:-2], dtype=a.dtype)
    for perm in itertools.permutations(range(n)):
        sgn = 1
        for i in range(n):
            for j in range(i + 1, n):
                if perm[i] > perm[j]: sgn = -sgn
        term = torch.ones(a.shape[:-2], dtype=a.dtype)
        for i in range(n): term = term * a[..., i, perm[i]]
        tot = tot + sgn * term
    return tot


def colsign(v):
    """the signs (+-1, [..., 1, n], no gradient) that make each column's largest |component| (the first of equal ones) positive: skein-std's
    convention for eigenvectors and singular vectors"""
    v = v.detach()
    if v.numel() == 0: return torch.ones(v.shape[:-2] + (1, v.shape[-1]), dtype=v.dtype)
    i = torch.argmax(v.abs(), dim=-2, keepdim=True)
    return torch.where(torch.gather(v, -2, i) < 0, -1.0, 1.0).to(v.dtype)


def neg_slice(x, ranges):
    """numpy slicing with negative steps (torch has none): flip, then slice"""
    idx = []
    for d, r in enumerate(ranges):
        s = sl(r)
        idx.append(torch.tensor(list(range(x.shape[d]))[s], dtype=torch.int64))
    y = x
    for d, i in enumerate(idx):
        y = torch.index_select(y, d, i)
    return y


def rounded(t, dt):
    """the exact value rounded once to dtype dt, back in Float64 (NaN kept); complex: its real view [..., 2]"""
    if dt in COMPONENT:
        return rounded(torch.view_as_real(t.to(torch.complex128).resolve_conj()), COMPONENT[dt])
    if dt in FLOATS:
        return t.double().to(TD[dt]).double() if dt != 'Float64' else t.double()
    return t.double()


def magnitude(op, I, a, k, dts):
    """S: the result of the operation on |inputs| (sum, mean, matmul, conv: the bound of the summation error), else |result|"""
    if op == 'det' and k == 0:   # (Hadamard's bound: the product of the rows' norms)
        return I['a'].double().norm(dim=-1).prod(dim=-1).abs()
    if op in ('sum', 'mean', 'matmul', 'conv1d', 'conv2d', 'conv_transpose2d', 'scatter_add', 'einsum', 'cumsum', 'avg_pool2d', 'logsumexp'):
        J = {n: (v.abs() if v.is_floating_point() or v.is_complex() else v) for n, v in I.items()}
        with torch.no_grad():
            return build(op, J, a, dts)[k].double().abs()
    return None


def compare(op, got, want, dt, S, cls, scale=1.0):
    """None if within tolerance, else the description"""
    if tuple(got.shape) != tuple(want.shape):
        return 'shape %s, want %s' % (list(got.shape), list(want.shape))
    if got.numel() == 0:
        return None
    gn, wn = torch.isnan(got), torch.isnan(want)
    if not torch.equal(gn, wn):
        return 'NaN at %d places, want %d' % (int(gn.sum()), int(wn.sum()))
    g, w = got[~wn], want[~wn]
    gi, wi = torch.isinf(g), torch.isinf(w)
    if not torch.equal(gi, wi) or not torch.equal(g[wi], w[wi]):
        return 'infinities differ'
    g, w = g[~wi], w[~wi]
    if g.numel() == 0:
        return None
    d = (g - w).abs()
    if cls == 'exact' or dt not in FLOATS:
        if torch.equal(g, w): return None
        j = int(torch.argmax(d))
        return 'not exact: %d of %d differ, the most by %.4g (got %.8g, want %.8g)' % (int((d > 0).sum()), d.numel(), float(d[j]), float(g[j]), float(w[j]))
    e = EPS[dt]; m = float(w.abs().max())
    if cls == 'elem':
        # (sin and cos near a zero: a GPU's Float32 sin/cos err by a few ulp of the argument's scale, not of the result)
        tol = 8 * e * w.abs() + 4 * e * (max(m, 1.0) if op in ('sin', 'cos') else m)
    elif cls == 'mm':
        s = S[~wn][~wi] if S is not None else torch.full_like(w, m)
        # (TF32 keeps 10 bits of each Float32 input and may truncate them, as XLA's GPU dot does: a product is off by up to 2^-9 of its magnitude,
        # round 72, an einsum on pjrt at 2^-9.9)
        tol = (2.0 ** -9 + 64 * e) * (s if S is not None else torch.full_like(w, m) * 8) + 8 * e * w.abs()
    else:
        s = S[~wn][~wi] if S is not None else None
        tol = (64 * e * s + 8 * e * w.abs()) if s is not None else (64 * e * m + 8 * e * w.abs())
    tol = tol * scale   # (a case's 'tol': the conditioning of a linear-algebra case)
    bad = d > tol
    if not bad.any(): return None
    j = int(torch.argmax(d - tol))
    return '%d of %d out of tolerance, the most by %.4g (got %.8g, want %.8g, tolerance %.3g)' % (int(bad.sum()), d.numel(), float(d[j]), float(g[j]), float(w[j]), float(tol[j]))


def check_case(d, case):
    """per target: {'fwd': status, 'grad': status, 'why': ...}"""
    op, a = case['op'], case['attrs'] if isinstance(case['attrs'], dict) else {}
    dts = {n: s['dtype'] for n, s in case['inputs'].items()}
    I = {n: tens(load(d, s), s['dtype']) for n, s in case['inputs'].items()}
    for n, t in I.items():
        if t.is_floating_point() or t.is_complex(): t.requires_grad_(True)
    out = {}
    try:
        want = build(op, I, a, dts)
    except Exception as ex:
        return {t: {'fwd': ('oracle', repr(ex)), 'grad': None} for t in case['targets']}
    if op == 'abs' and dts.get('x') in COMPONENT: op_cls = 'elem'   # (a complex magnitude: a hypot, a few ulp)
    else: op_cls = None
    cls = op_cls or 'exact' if op in EXACT else 'elem' if op in ELEM else 'mm' if op in MM else 'comp'
    # the gradient: of sum_k sum(rounded(o_k) * cot_k), the float results
    gw = None
    if case.get('cotangents'):
        loss = 0
        for k, c in (case['cotangents'].items() if isinstance(case['cotangents'], dict) else enumerate(case['cotangents'])):
            w = want[int(k)]
            if w.is_complex():   # (re(o) re(c) + im(o) im(c), as run.php's loss)
                loss = loss + (torch.view_as_real(w.to(torch.complex128).resolve_conj()) * tens(load(d, c), 'Float64')).sum()
            else:
                loss = loss + (w.double() * tens(load(d, c), 'Float64')).sum()
        fl = [n for n, t in I.items() if t.is_floating_point() or t.is_complex()]
        try:
            gs = torch.autograd.grad(loss, [I[n] for n in fl], allow_unused=True) if loss.requires_grad else [None] * len(fl)   # (none: bitcast)
        except Exception as ex:
            return {t: {'fwd': ('oracle', repr(ex)), 'grad': None} for t in case['targets']}
        gw = {n: (g if g is not None else torch.zeros_like(I[n])).detach() for n, g in zip(fl, gs)}
    for t, r in case['targets'].items():
        res = {'fwd': None, 'grad': None}
        for what in ('fwd', 'grad'):
            rr = r.get(what)
            if rr is None: continue
            if rr['status'] in ('error', 'crash'):
                res[what] = (rr['status'], rr['error']); continue
            if any(not (b == 'reference' if t == 'reference' else b.startswith('pjrt') if t == 'pjrt' else b.startswith('ggml')) for b in rr['ran_on']) or not rr['ran_on']:
                res[what] = ('fallback', 'ran on %s' % rr['ran_on']); continue
            why = []
            if what == 'fwd':
                ref = case['targets'].get('reference', {}).get('fwd')
                for k, o in enumerate(rr['outputs'] if isinstance(rr['outputs'], list) else rr['outputs'].values()):
                    if ref and ref['status'] == 'ok':
                        ro = (ref['outputs'] if isinstance(ref['outputs'], list) else list(ref['outputs'].values()))[k]
                        if ro['dtype'] != o['dtype']: why.append('result %d: dtype %s, the reference %s' % (k, o['dtype'], ro['dtype']))
                    w = rounded(want[k].detach(), o['dtype'])
                    S = magnitude(op, {n: v.detach() for n, v in I.items()}, a, k, dts)
                    if S is not None and o['dtype'] in COMPONENT: S = S.unsqueeze(-1).expand(tuple(S.shape) + (2,))
                    got = tens(load(d, o), 'Float64')
                    if op == 'topk' and k == 1 and tuple(got.shape) == tuple(w.shape):
                        # (which of equal values comes first is the backend's (op_schema('topk')): the indices must hold the k values, each once)
                        gi = got.to(torch.int64)
                        ok = bool(((gi >= 0) & (gi < I['x'].shape[a['axis']])).all())
                        if ok:
                            ok = torch.equal(torch.gather(I['x'].detach().double(), a['axis'], gi), want[0].detach().double()) and \
                                bool((torch.sort(gi, dim=a['axis'])[0].diff(dim=a['axis']) > 0).all())
                        if not ok: why.append('result 1: indices that do not hold the k values once each')
                        continue
                    m = compare(op, got, w, comp(o['dtype']), S, cls, a.get('tol', 1.0))
                    if m: why.append('result %d: %s' % (k, m))
            else:
                # (a gradient through a lower precision is rounded there, in torch too: the case's lowest precision sets the tolerance)
                fo = (case['targets'].get(t, {}).get('fwd') or {}).get('outputs') or []
                fo = fo.values() if isinstance(fo, dict) else fo
                low = max([EPS.get(comp(x), 0) for x in dts.values()] + [EPS.get(comp(x['dtype']), 0) for x in fo])
                lowdt = {v: k for k, v in EPS.items()}.get(low, 'Float64')
                for n, o in rr['outputs'].items():
                    gdt = comp(o['dtype']) if EPS.get(comp(o['dtype']), 0) >= low else lowdt
                    m = compare(op, tens(load(d, o), 'Float64'), rounded(gw[n], o['dtype'] if o['dtype'] in FLOATS or o['dtype'] in COMPONENT else 'Float64'), gdt, None, 'mm' if cls == 'mm' else 'comp', a.get('tol', 1.0))
                    if m: why.append('d/d%s: %s' % (n, m))
            res[what] = ('mismatch', '; '.join(why)) if why else ('ok', None)
        out[t] = res
    return out


def complex_refusal(op, dts, t, msg):
    """(widen round 15) a target that has no complex numbers refusing a case of a complex input or result (KNOWN_ERRORS' complex entries)"""
    if not any(dt in COMPONENT for dt in dts.values()) and op not in ('complex', 'view_as_complex'): return None
    if 'ggml' in t and 'cannot run this graph' in (msg or ''): return 'ggml has no complex numbers'
    if 'pjrt' in t: return 'the StableHLO translation has no complex types yet'
    return None


def known(op, t, msg):
    for kop, kt, kmsg, reason in KNOWN_ERRORS:
        if re.fullmatch(kop, op) and re.search(kt, t) and re.search(kmsg, msg or ''):
            return reason
    return None


def main():
    args = sys.argv[1:]
    doc = args[args.index('--doc') + 1] if '--doc' in args else None
    jout = args[args.index('--json') + 1] if '--json' in args else None
    dirs = [x for i, x in enumerate(args) if not x.startswith('--') and (i == 0 or args[i - 1] not in ('--doc', '--json'))]
    cases = {}   # id -> (label, op, {target: result})
    targets = []
    for arg in dirs:
        root, _, machine = arg.partition('=')   # (a run on another machine: its targets are named '<machine>:<target>', its own columns)
        name = (lambda t: machine + ':' + t) if machine else (lambda t: t)
        idx = json.load(open(os.path.join(root, 'index.json')))
        targets += [name(t) for t in idx['targets'] if name(t) not in targets]
        for cid in idx['cases']:
            d = os.path.join(root, cid)
            case = json.load(open(os.path.join(d, 'case.json')))
            for key in ('targets', 'inputs', 'attrs'):   # (PHP writes an empty array as [])
                if not isinstance(case.get(key), dict): case[key] = {}
            e = cases.setdefault(cid, {'label': case['label'], 'op': case['op'], 'res': {}, 'build': case.get('build_error'), 'gbuild': case.get('grad_build_error'),
                                       'dts': {n: sp['dtype'] for n, sp in case['inputs'].items()}})
            if case.get('build_error'): continue
            e['res'].update({name(t): r for t, r in check_case(d, case).items()})
    bad = 0
    matrix = {}   # op -> target -> what -> counter
    lines = []
    for cid in sorted(cases):
        c = cases[cid]
        if c['build']:
            r = known(c['op'], '', c['build'])
            lines.append(('error' if r else 'BUILD', c['label'], '', c['build'] + (' [deliberate: %s]' % r if r else '')))
            if not r: bad += 1
            for t in targets:
                matrix.setdefault(c['op'], {}).setdefault(t, {}).setdefault('fwd', {}).setdefault('error' if r else 'build', 0)
                matrix[c['op']][t]['fwd']['error' if r else 'build'] += 1
            continue
        for t in targets:
            r = c['res'].get(t, {})
            for what in ('fwd', 'grad'):
                st = r.get(what)
                if st is None:
                    if what == 'grad' and c['gbuild']:
                        st = ('error', c['gbuild'])
                    else:
                        continue
                kind, why = st
                if kind == 'error':
                    reason = known(c['op'], t, why) or complex_refusal(c['op'], c['dts'], t, why)
                    if not reason:
                        kind = 'unlisted error'
                cnt = matrix.setdefault(c['op'], {}).setdefault(t, {}).setdefault(what, {})
                cnt[kind] = cnt.get(kind, 0) + 1
                if kind != 'ok' and kind != 'error':
                    bad += 1
                    lines.append((kind, c['label'], '%s %s' % (t, what), why))
    for kind, label, where, why in lines:
        print('%-15s %-70s %-22s %s' % (kind, label[:70], where, (why or '')[:300]))
    print('%d cases, %d targets, %d problems' % (len(cases), len(targets), bad))
    if jout:
        json.dump({'targets': targets, 'matrix': matrix, 'problems': lines}, open(jout, 'w'), indent=1)
    if doc:
        write_doc(doc, targets, matrix, cases)
    sys.exit(1 if bad else 0)


def cell(cnt):
    if not cnt: return '·'
    ok = cnt.get('ok', 0); n = sum(cnt.values())
    if ok == n: return 'ok %d' % n
    parts = ['%d/%d ok' % (ok, n)] + ['%d %s' % (v, k) for k, v in sorted(cnt.items()) if k != 'ok']
    return ', '.join(parts)


def write_doc(path, targets, matrix, cases):
    out = ['# Operation coverage', '',
           'Generated by `tools/diffops/run.sh` (tools/diffops/run.php runs the cases, tools/diffops/oracle.py checks them against torch in Float64);',
           'do not edit by hand. Per operation and target: the cases forward and of the gradient, and how many are within the operation\'s',
           'contract (`ok`); `error` is a deliberate refusal with a clear error (listed below), anything else is a defect. The cases cover',
           'Float32/Float16/BFloat16 and integer dtypes, ranks 0 to 6, size-0 and size-1 axes, broadcasting and strided (non-contiguous) inputs.', '']
    out.append('| operation | ' + ' | '.join('%s fwd | %s grad' % (t, t) for t in targets) + ' |')
    out.append('|---|' + '---|---|' * len(targets))
    for op in sorted(matrix):
        row = [op]
        for t in targets:
            row += [cell(matrix[op].get(t, {}).get('fwd')), cell(matrix[op].get(t, {}).get('grad'))]
        out.append('| ' + ' | '.join(row) + ' |')
    out += ['', '## Deliberate refusals', '']
    out += ['- `%s` on %s: %s' % (op, t or 'every target', reason) for op, t, msg, reason in KNOWN_ERRORS] or ['(none)']
    out += ['', '## Stated properties', '',
            '- topk and sort: which of equal values comes first is the backend\'s on the ggml GPUs (ggml sorts with a bitonic sort, which does not keep',
            '  the order of equal keys); the reference backend, ggml-cpu and pjrt put the lower index first. The values are the same everywhere; the',
            '  cases with ties check that the indices point at the right values, and their gradients are not compared. A deterministic order would',
            '  need a sort kernel that compares (value, index) pairs.',
            '- eigh and svd: each eigenvector, and each pair of singular vectors, is signed so that its largest |component| is positive; the oracle',
            '  signs torch\'s alike. Their gradients are those of distinct values; a zero singular value has no derivative, and at a repeated eigenvalue the gradient',
            '  depends on which eigenvectors are picked within its space (any are right): neither is compared.',
            '- det: the gradient at a singular matrix is the cofactors; the oracle is the determinant as a sum over permutations, because torch\'s',
            '  gradient is zero for some singular matrices.',
            '- attention on the ggml GPUs (ggml\'s flash attention, the default under prefer \'speed\'): keys and values are stored as',
            '  Float16, so a key or value above 65504 in magnitude becomes infinite (and one below 6e-8 becomes 0). prefer \'accuracy\' (no fused',
            '  kernels) or matmul precision \'highest\' computes attention from Float32 products instead.',
            '- scatter_max and scatter_min (torch\'s scatter_reduce amax/amin with include_self=False): x does not take part at a position an index',
            '  reaches, so its gradient there is 0; the updates equal to the position\'s result share its whole gradient evenly. torch counts x among',
            '  the equal values when x happens to equal the result (x 3 reached by the updates 3 and 2: torch gives the update 3 half the gradient,',
            '  the other half goes nowhere; Skein gives it all of it). The cases have no such ties; with them the gradients differ by design.',
            '- ggml computes integers in Float32, exact within 2^24: it runs an integer operation only where libskein\'s static ranges prove its',
            '  values within (shapes, captured tensors, dtype bounds; an Int32 or Int64 input or scalar is taken within the largest of 2^22, 2^20 .. 2^10 that proves the step, checked when uploaded, an error',
            '  past it); the rest runs on another device, or is refused when ggml is the only one (round 73).',
            '- nonzero, masked_select, unique (widen round 15): the cases are their bounded form (size: n rows, ->count, the rest the fill), compared',
            '  with torch\'s exact result cut or padded to n; the exact form (no size) is the same operation with n the count, computed when it is built.',
            '  unique: torch has no gradient; Skein passes the values\' gradient to the first element of each value (not compared).',
            '- complex dtypes (widen round 15): compared as their real and imaginary parts; the gradients are torch\'s convention (for a real loss L of',
            '  z = x + iy: dL/dx + i dL/dy). The reference backend computes them; ggml has none and pjrt\'s translation none yet (errors above).',
            '- Not provided: eig (non-symmetric), matrix functions (expm, sqrtm).']
    open(path, 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
