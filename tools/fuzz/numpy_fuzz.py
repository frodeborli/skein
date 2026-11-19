# SPDX-License-Identifier: MIT OR Apache-2.0
"""Differential fuzz of the reference backend against NumPy (+ ml_dtypes).

Random expression trees (every primitive; shapes incl. 0-d, empty and broadcasting; strided and offset input tensors; every
integer, float, low-precision and complex dtype NumPy can represent) are built twice: by this script with NumPy, and by
numpy_fuzz.php with the extension. The results must have the same dtype and shape and the same values: exact for bool and
integers, within the documented tolerance for floats. The expected dtype comes from the type promotion table written out here
independently of the C code, and a case that this script judges invalid (TypeError/ValueError in the C code) must throw there too.

  python3 numpy_fuzz.py [cases=2000] [seed=1] [buffers.so] [skein.so]      (run from a clean directory; see run-fuzz.sh)

Float semantics (documented in the README): every operation computes in double precision and rounds once to the result dtype, so this
script does the same (float16/bfloat16/float32/float8 operands are widened to float64, the NumPy function applied, the result rounded
to the result dtype). Remaining differences are libm vs NumPy's own kernels for exp/log/sin/pow (<= a few ulp of double, which can flip
the final rounding) and the summation order of sum/prod/matmul; tolerances below. Out-of-range float -> int casts are implementation
defined and skipped.
"""
import json, math, os, random, struct, subprocess, sys, tempfile, warnings
import numpy as np, ml_dtypes as m

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
here = os.path.dirname(os.path.abspath(__file__))
so_b = sys.argv[3] if len(sys.argv) > 3 else None
so_g = sys.argv[4] if len(sys.argv) > 4 else None
php = os.environ.get("PHP", "php")
rnd = random.Random(seed)

NP = {
    "Bool": np.bool_, "Int8": np.int8, "Int16": np.int16, "Int32": np.int32, "Int64": np.int64,
    "UInt8": np.uint8, "UInt16": np.uint16, "UInt32": np.uint32, "UInt64": np.uint64,
    "Float16": np.float16, "BFloat16": m.bfloat16, "Float32": np.float32, "Float64": np.float64,
    "Float8E4M3FN": m.float8_e4m3fn, "Float8E5M2": m.float8_e5m2, "Float8E4M3": m.float8_e4m3, "Float8E3M4": m.float8_e3m4,
    "Float8E4M3FNUZ": m.float8_e4m3fnuz, "Float8E5M2FNUZ": m.float8_e5m2fnuz, "Float8E4M3B11FNUZ": m.float8_e4m3b11fnuz,
    "Complex64": np.complex64, "Complex128": np.complex128,
}
BITS = {"Bool": 8, "Int8": 8, "Int16": 16, "Int32": 32, "Int64": 64, "UInt8": 8, "UInt16": 16, "UInt32": 32, "UInt64": 64,
        "Float16": 16, "BFloat16": 16, "Float32": 32, "Float64": 64, "Complex64": 64, "Complex128": 128}
INTS = [n for n in NP if n.startswith(("Int", "UInt"))]
SIGNED = [n for n in INTS if n.startswith("Int")]
FLOATS = [n for n in NP if n.startswith(("Float", "BFloat"))]
LOW = [n for n in FLOATS if n not in ("Float32", "Float64")]
COMPLEX = ["Complex64", "Complex128"]
ALL = list(NP)
COMMON = ["Bool", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Float16", "BFloat16", "Float32", "Float64", "Complex64", "Complex128"]
# FUZZ_DENSE=1: no empty tensors, declared dtypes, no complex or Float8: the cases a backend with fewer dtypes can run
DENSE = bool(os.environ.get("FUZZ_DENSE"))
if DENSE:
    COMMON = COMMON[:-2]
    ALL = COMMON


class Invalid(Exception):
    pass


class Skip(Exception):
    pass


class Retry(Exception):
    pass


ERR = object()   # the value of a tree that must be rejected (some operation in it is invalid)


def kind(n):
    return "b" if n == "Bool" else "i" if n in SIGNED else "u" if n in INTS else "f" if n in FLOATS else "c"


def comp(n):   # float format of a float or complex dtype
    return {"Complex64": "Float32", "Complex128": "Float64"}.get(n, n if kind(n) == "f" else None)


def pf(a, b):
    if a == b: return a
    la, lb = a in LOW, b in LOW
    if la and lb: raise Invalid("two low precision types")
    if la: return b
    if lb: return a
    return "Float64"


def promote(a, b):
    if a == b: return a
    ka, kb = kind(a), kind(b)
    if ka == "b": return b
    if kb == "b": return a
    if "c" in (ka, kb):
        fa, fb = comp(a), comp(b)
        f = fb if fa is None else fa if fb is None else pf(fa, fb)
        if f == "Float32": return "Complex64"
        if f == "Float64": return "Complex128"
        raise Invalid("no complex type")
    if "f" in (ka, kb):
        if ka != "f": return b
        if kb != "f": return a
        return pf(a, b)
    if ka == kb: return a if BITS[a] >= BITS[b] else b
    s, u = (a, b) if ka == "i" else (b, a)
    need = max(BITS[s], BITS[u] + 1)
    if need > 64: raise Invalid("uint64 with signed")
    return {8: "Int8", 16: "Int16", 32: "Int32", 64: "Int64"}[8 if need <= 8 else 16 if need <= 16 else 32 if need <= 32 else 64]


def resolve(items):
    """items: ('t', dtype) or ('s', 'bool'|'int'|'float'); the dtype the elementwise operation works in"""
    p = None
    for k, v in items:
        if k == "t": p = v if p is None else promote(p, v)
    sk = [v for k, v in items if k == "s"]
    if p is None:
        return "Float64" if "float" in sk else "Int64" if "int" in sk else "Bool"
    if "int" in sk and kind(p) == "b": p = promote(p, "Int64")
    if "float" in sk and kind(p) not in "fc": p = promote(p, "Float64")
    return p


# ---- values ---------------------------------------------------------------------------------------------

class V:
    def __init__(self, a, dt):
        self.a, self.dt = a, dt


def cast_np(a, src, dst):
    """astype with the semantics of the extension: ints wrap, float -> int truncates (out of range is skipped), int -> float through double"""
    if src == dst: return a
    ks, kd = kind(src), kind(dst)
    if kd == "b":
        return (a != 0) if ks != "c" else (a != 0)
    if kd in "iu":
        if ks in "fc":
            x = a.real if ks == "c" else a
            x = x.astype(np.float64)
            if x.size and (not np.all(np.isfinite(x)) or np.any(np.abs(x) > 2.0**62)): raise Skip("float->int out of range")
            # a backend that computes in float32 differs from the double results in the low bits of large values: wrapping them magnifies that
            if os.environ.get("BG_BACKEND") and x.size and np.any(np.abs(x) >= 2.0**24): raise Skip("float rounding (float32 arithmetic, summation order) amplified by the cast")
            return np.trunc(x).astype(np.int64).astype(NP[dst])
        return a.astype(np.int64 if ks != "u" or src != "UInt64" else np.uint64).astype(NP[dst]) if ks in "biu" else a.astype(NP[dst])
    if kd == "f":
        x = a.real if ks == "c" else a
        return x.astype(np.float64).astype(NP[dst])
    return (a.astype(np.complex128) if ks != "c" else a.astype(np.complex128)).astype(NP[dst])


def to_f64(v):   # the working representation of float ops
    return v.a.astype(np.float64) if kind(v.dt) != "c" else v.a.astype(np.complex128)


def conv(v, dt):
    return V(cast_np(v.a, v.dt, dt), dt)


def work(v, dt):
    """operand v brought to dtype dt, in a type NumPy computes in with the extension's semantics"""
    x = cast_np(v.a, v.dt, dt)
    k = kind(dt)
    if k in "fc": return x.astype(np.float64 if k == "f" else np.complex128)
    if k == "b": return x
    return x.astype(np.int64 if k == "i" else np.uint64)


def finish(a, dt):
    k = kind(dt)
    if k in "fc": return V(a.astype(NP[dt]), dt)
    if k == "b": return V(a.astype(np.bool_), dt)
    return V(a.astype(NP[dt]), dt)


# ---- ops ---------------------------------------------------------------------------------------------------

BIN = ["add", "sub", "mul", "div", "pow", "maximum", "less", "equal", "floor_divide", "remainder", "bitwise_and", "bitwise_or", "bitwise_xor",
       "bitwise_left_shift", "bitwise_right_shift"]
UN = ["neg", "exp", "log", "sqrt", "sin", "reciprocal", "cos", "tanh", "erf", "sigmoid"]
REAL_ONLY = ("cos", "tanh", "erf", "sigmoid")


def sval(x):
    return ("s", "bool" if isinstance(x, (bool, np.bool_)) else "int" if isinstance(x, (int, np.integer)) else "float")


def op_unary(op, v):
    k = kind(v.dt)
    if op == "neg":
        if k == "b": raise Invalid("neg bool")
        if k in "iu": return finish(-work(v, v.dt), v.dt)
        return finish(-to_f64(v), v.dt)
    if k not in "fc" or (k == "c" and op in REAL_ONLY): raise Invalid("float op on %s" % v.dt)
    x = to_f64(v)
    f = {"exp": np.exp, "log": np.log, "sqrt": np.sqrt, "sin": np.sin, "reciprocal": lambda z: 1.0 / z, "cos": np.cos, "tanh": np.tanh,
         "erf": lambda z: np.vectorize(math.erf, otypes=[np.float64])(z), "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-z))}[op]
    return finish(f(x), v.dt)


def op_binary(op, a, b):
    """a, b: V or python scalar"""
    items = [("t", x.dt) if isinstance(x, V) else sval(x) for x in (a, b)]
    c = resolve(items)
    k = kind(c)
    check_scalars([x for x in (a, b) if not isinstance(x, V)], c if op != "div" or k in "fc" else "Float64")
    if op in ("add", "sub", "mul", "pow", "floor_divide", "remainder") and k == "b": raise Invalid("bool arith")
    if op in ("floor_divide", "remainder") and k == "c": raise Invalid("complex divmod")
    if op in ("maximum", "less") and (k == "c" or (k == "b" and op == "maximum")): raise Invalid("ordering")
    if op in ("bitwise_and", "bitwise_or", "bitwise_xor") and k not in "biu": raise Invalid("bitwise")
    if op in ("bitwise_left_shift", "bitwise_right_shift") and k not in "iu": raise Invalid("shift")
    rdt = "Float64" if op == "div" and k not in "fc" else c
    if op in ("less", "equal"): rdt = "Bool"
    cd = "Float64" if op == "div" and k not in "fc" else c
    x = work(a if isinstance(a, V) else conv_scalar(a, c), cd); y = work(b if isinstance(b, V) else conv_scalar(b, c), cd)
    kk = kind(cd)
    if kk in "iu" or kk == "b":
        bits = BITS[cd]
        if op == "pow":
            if kk == "i" and np.any(y < 0) and int(np.prod(np.broadcast_shapes(x.shape, y.shape))) > 0: raise Invalid("negative integer power")   # ValueError at compute time
            r = np.power(x, y)
        elif op == "bitwise_left_shift":
            r = np.where((y < 0) | (y >= bits) if kk == "i" else (y >= bits), 0, np.left_shift(x, np.where((y < 0) | (y >= bits) if kk == "i" else (y >= bits), 0, y)))
        elif op == "bitwise_right_shift":
            big = (y < 0) | (y >= bits) if kk == "i" else (y >= bits)
            sh = np.right_shift(x, np.where(big, 0, y))
            r = np.where(big, (np.where(x < 0, -1, 0) if kk == "i" else 0), sh)
        else:
            f = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "maximum": np.maximum, "less": np.less, "equal": np.equal,
                 "floor_divide": np.floor_divide, "remainder": np.remainder, "bitwise_and": np.bitwise_and, "bitwise_or": np.bitwise_or,
                 "bitwise_xor": np.bitwise_xor}[op]
            if kk == "b":
                f = {"add": np.logical_or, "bitwise_and": np.logical_and, "bitwise_or": np.logical_or, "bitwise_xor": np.logical_xor}.get(op, f)
            r = f(x, y)
        return finish(np.asarray(r), rdt)
    if op == "pow":   # NumPy computes x ** 0.5 with a scalar or stride-0 exponent as sqrt(x): nan for -inf and -0 for -0, where pow gives +inf and +0
        s = np.broadcast_shapes(x.shape, y.shape)
        return finish(np.power(np.broadcast_to(x, s).reshape(-1).copy(), np.broadcast_to(y, s).reshape(-1).copy()).reshape(s), rdt)
    f = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.true_divide, "maximum": np.maximum,
         "less": np.less, "equal": np.equal, "floor_divide": np.floor_divide, "remainder": np.remainder}[op]
    return finish(np.asarray(f(x, y)), rdt)


def check_scalars(vals, dt):
    """an int scalar outside the range of the integer dtype it adopts is an error"""
    if kind(dt) not in "iu": return
    bits = BITS[dt]
    lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if kind(dt) == "i" else (0, (1 << bits) - 1)
    for v in vals:
        if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) and not lo <= int(v) <= hi: raise Invalid("scalar out of range")


def conv_scalar(s, dt):
    return V(np.asarray(s).astype(np.float64 if isinstance(s, float) else np.int64 if not isinstance(s, (bool, np.bool_)) else np.bool_), "Float64" if isinstance(s, float) else "Int64" if not isinstance(s, (bool, np.bool_)) else "Bool")


def bshape(*shapes):
    try: return np.broadcast_shapes(*shapes)
    except ValueError: raise Invalid("broadcast")


def op_where(c, a, b):
    if c.dt != "Bool": raise Invalid("where cond")
    dt = resolve([("t", x.dt) if isinstance(x, V) else sval(x) for x in (a, b)])
    check_scalars([x for x in (a, b) if not isinstance(x, V)], dt)
    bshape(c.a.shape, *[x.a.shape for x in (a, b) if isinstance(x, V)])
    x = work(a if isinstance(a, V) else conv_scalar(a, dt), dt); y = work(b if isinstance(b, V) else conv_scalar(b, dt), dt)
    if os.environ.get("BG_BACKEND") and kind(dt) == "f" and (np.any((x == 0) & np.signbit(x)) or np.any((y == 0) & np.signbit(y))):
        raise Skip("a backend's Where may not keep a negative zero (onnxruntime's did not)")
    return finish(np.where(c.a, x, y), dt)


def red_dtype(op, dt):
    k = kind(dt)
    if op == "max":
        if k == "c": raise Invalid("max complex")
        return dt
    return "Int64" if k in "bi" else "UInt64" if k == "u" else dt


def op_reduce(op, v, axis, keep):
    dt = red_dtype(op, v.dt)
    k = kind(v.dt)
    if axis is not None:
        axes = [axis] if isinstance(axis, int) else list(axis)
        for a in axes:
            if a < -v.a.ndim or a >= v.a.ndim: raise Invalid("axis")
        if len({a % max(v.a.ndim, 1) for a in axes}) != len(axes): raise Invalid("dup axis")
        ax = tuple(axes)
    else: ax = None
    if op == "max":
        if v.a.size == 0:
            reduced = v.a.size == 0
            red_axes = range(v.a.ndim) if ax is None else [a % v.a.ndim for a in ax]
            out_size = int(np.prod([d for i, d in enumerate(v.a.shape) if i not in red_axes] or [1]))
            if any(v.a.shape[i] == 0 for i in red_axes) and out_size > 0: raise Invalid("empty max")
        x = to_f64(v) if k in "f" else v.a
        if k in "iu" or k == "b":
            r = np.max(v.a.astype(np.int64 if k != "u" else np.uint64), axis=ax, keepdims=keep, initial=(np.iinfo(np.int64).min if k != "u" else 0))
        else:
            r = np.max(x, axis=ax, keepdims=keep, initial=-np.inf)
            # numpy propagates NaN
        return finish(np.asarray(r), dt)
    f = np.sum if op == "sum" else np.prod
    kd = kind(dt)
    x = work(v, dt) if kd in "iu" else (to_f64(v))
    if os.environ.get("BG_BACKEND") and kd == "f" and op == "sum" and x.size and np.any(np.abs(x[np.isfinite(x)]) >= 2.0**24): raise Skip("float sum of huge values: the backend adds in float32")
    r = f(x, axis=ax, keepdims=keep)
    return finish(np.asarray(r), dt)


def op_matmul(a, b):
    dt = promote(a.dt, b.dt)
    if kind(dt) == "b": raise Invalid("bool matmul")
    if a.a.ndim == 0 or b.a.ndim == 0: raise Invalid("0-d matmul")
    try: r = np.matmul(work(a, dt), work(b, dt))
    except ValueError: raise Invalid("matmul shapes")
    return finish(np.asarray(r), dt)


def op_take(x, idx, axis):
    if kind(idx.dt) not in "iu": raise Invalid("take idx")
    if x.a.ndim == 0: raise Invalid("take 0-d")
    if axis < -x.a.ndim or axis >= x.a.ndim: raise Invalid("take axis")
    try:
        i = idx.a.astype(np.int64)
        r = np.take(x.a, i, axis=axis, mode="raise")
    except IndexError: raise Invalid("take oob")
    return V(r, x.dt)


def op_topk(x, k, axis, largest, which):
    """the k largest (smallest) along axis and their positions; ties by the lower index (a stable sort), NaN greater than every number"""
    if kind(x.dt) not in "iuf": raise Invalid("topk dtype")
    a = x.a
    if a.ndim == 0: raise Invalid("topk 0-d")
    if axis < -a.ndim or axis >= a.ndim: raise Invalid("topk axis")
    if k < 0 or k > a.shape[axis]: raise Invalid("topk k")
    moved = np.moveaxis(a, axis, -1)
    lead = moved.shape[:-1]
    rows = int(np.prod(lead, dtype=np.int64)) if len(lead) else 1
    flat = moved.reshape(rows, moved.shape[-1])
    out_v = np.empty((rows, k), dtype=a.dtype)
    out_i = np.empty((rows, k), dtype=np.int64)
    for r in range(rows):
        row = flat[r]
        if kind(x.dt) == "f":
            f = row.astype(np.float64)
            nan = np.isnan(f)
            if largest: order = sorted(range(len(f)), key=lambda i: (0 if nan[i] else 1, 0.0 if nan[i] else -f[i], i))
            else: order = sorted(range(len(f)), key=lambda i: (1 if nan[i] else 0, 0.0 if nan[i] else f[i], i))
        else:
            vals = row.tolist()
            order = sorted(range(len(vals)), key=lambda i: ((-vals[i]) if largest else vals[i], i))
        sel = order[:k]
        out_i[r] = sel
        out_v[r] = row[sel] if k else row[:0]
    shape = lead + (k,)
    idx = np.moveaxis(out_i.reshape(shape), -1, axis if axis >= 0 else axis)
    val = np.moveaxis(out_v.reshape(shape), -1, axis if axis >= 0 else axis)
    if os.environ.get("BG_BACKEND") and kind(x.dt) == "f" and np.any(np.isnan(a.astype(np.float64))) and np.any(np.isposinf(a.astype(np.float64))):
        raise Skip("topk: a NaN and an infinity together (the backend orders them by position)")
    return V(idx, "Int64") if which == "indices" else V(val, x.dt)


# ---- generation ----------------------------------------------------------------------------------------------

def rand_values(dt, n):
    k = kind(dt)
    out = []
    for _ in range(n):
        r = rnd.random()
        if k == "b": out.append(rnd.random() < 0.5)
        elif k in "iu":
            bits = BITS[dt]; lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if k == "i" else (0, (1 << bits) - 1)
            if r < 0.2: out.append(rnd.choice([lo, hi, 0, 1, lo + 1, hi - 1] if k == "i" else [hi, 0, 1, hi - 1]))
            elif r < 0.8: out.append(rnd.randint(max(lo, -9), min(hi, 9)))
            else: out.append(rnd.randint(lo, hi))
        else:
            base = comp(dt)
            def f():
                q = rnd.random()
                if q < 0.03 and k == "f": return rnd.choice([float("nan"), float("inf"), float("-inf")])
                if q < 0.12: return rnd.choice([0.0, -0.0, 1.0, -1.0, 0.5, 2.0])
                if q < 0.4: return float(rnd.randint(-8, 8))
                return rnd.uniform(-3, 3)
            out.append(f() if k == "f" else complex(f(), f()))
    return out


def make_input(dt, shape):
    """an input tensor: random bytes layout with strides/offset; returns (spec, numpy array)"""
    nd = len(shape)
    isz = np.dtype(NP[dt]).itemsize
    # element strides: a random permutation of axes with random gaps, positive only
    order = list(range(nd)); rnd.shuffle(order)
    strides = [0] * nd
    acc = 1
    for ax in reversed(order) if rnd.random() < 0.7 else order:
        strides[ax] = acc * (1 if rnd.random() < 0.7 else rnd.randint(1, 3))
        acc = strides[ax] * max(shape[ax], 1)
    if rnd.random() < 0.15 and nd: strides = [s for s in [1] * nd]; strides = [1] * nd  # overlapping views
    offset = rnd.randint(0, 3) if rnd.random() < 0.4 else 0
    extent = offset + (sum((d - 1) * s for d, s in zip(shape, strides)) + 1 if all(d > 0 for d in shape) else 0) + rnd.randint(0, 2)
    n = max(extent, 1)
    vals = rand_values(dt, n)
    base = np.asarray(vals, dtype=np.float64 if kind(dt) in "f" else np.complex128 if kind(dt) == "c" else None)
    if kind(dt) in "fc": base = base.astype(NP[dt])
    elif kind(dt) == "b": base = np.asarray(vals, dtype=np.bool_)
    else: base = np.asarray(vals, dtype=object).astype(NP[dt]) if False else np.array(vals, dtype=np.int64 if kind(dt) == "i" else np.uint64).astype(NP[dt])
    raw = base.tobytes()
    if kind(dt) == "b": raw = bytes(1 if x else 0 for x in vals)
    if not all(d > 0 for d in shape):
        arr = np.zeros(shape, dtype=NP[dt])
    else:
        uview = base.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64, 16: np.dtype((np.void, 16))}[isz])
        arr = np.lib.stride_tricks.as_strided(uview[offset:], shape=shape, strides=[s * isz for s in strides]).copy().view(NP[dt])
    return {"dtype": dt, "shape": list(shape), "strides": strides, "offset": offset * isz, "hex": raw.hex()}, arr


def rand_shape(maxnd=3):
    nd = rnd.choice([0, 1, 1, 2, 2, 3, 3, 4][:4 + maxnd])
    if DENSE: return tuple(rnd.choice([1, 1, 2, 2, 3, 4]) for _ in range(nd)) if nd else ()
    return tuple(rnd.choice([0, 1, 1, 2, 2, 3, 4]) if rnd.random() < 0.9 else rnd.randint(0, 5) for _ in range(nd)) if nd else ()


def f64hex(x):
    return {"f": "nan" if x != x else struct.pack(">d", x).hex()}


class Gen:
    def __init__(self):
        self.inputs = []

    def mk(self, node, vals, fn):
        if any(v is ERR for v in vals if not isinstance(v, (int, float, bool))): return node, ERR
        try:
            return node, fn()
        except (Invalid, ValueError):
            return node, ERR

    def leaf(self, shape, dts):
        dt = rnd.choice(dts)
        spec, arr = make_input(dt, shape)
        self.inputs.append(spec)
        node = {"t": "in", "i": len(self.inputs) - 1, "typed": DENSE or rnd.random() < 0.7}
        node["declare"] = [d if rnd.random() < 0.6 else None for d in shape]
        return node, V(arr, dt)

    def dyn_shape(self, shp):
        """some entries of a shape become the dimension of a 1-D leaf of that length (symbolic when the leaf is an Input)"""
        out = []
        for d in shp:
            if d >= 0 and rnd.random() < 0.3: out.append({"dimof": self.leaf((d,), ["Int8"])[0]})
            else: out.append(d)
        return out

    def operand_shape_compat(self, shape):
        s = list(shape)
        for i in range(len(s)):
            if rnd.random() < 0.25: s[i] = 1
        k = rnd.randint(0, len(s)) if rnd.random() < 0.3 else 0
        return tuple(s[k:])

    def scalar(self):
        t = rnd.choice(["int", "int", "float", "bool"])
        if t == "int": v = rnd.randint(-5, 5)
        elif t == "float": v = rnd.choice([0.5, -1.5, 2.0, 3.25, 0.0])
        else: v = rnd.random() < 0.5
        return ({"t": "scalar", "v": f64hex(v) if t == "float" else v}, v)

    def gen(self, depth, shape=None, dts=None):
        dts = dts or COMMON
        if shape is None: shape = rand_shape()
        if depth == 0 or rnd.random() < 0.15:
            return self.leaf(shape, dts)
        op = rnd.choice(["unary", "binary", "binary", "binary", "where", "cast", "bitcast", "reduce", "matmul", "take", "movement", "pad", "update_slice", "slice",
                         "full_arange", "binary_op", "scatter_add", "scatter_max", "scatter_min", "index", "shape_of", "concat", "topk"])
        g = getattr
        return getattr(self, "g_" + op)(depth, shape, dts)

    def node(self, op, args, attrs=None, **kw):
        n = {"t": "op", "op": op, "args": args}
        if attrs is not None: n["attrs"] = attrs
        n.update(kw)
        return n

    def g_unary(self, depth, shape, dts):
        op = rnd.choice(UN)
        n, v = self.gen(depth - 1, shape, dts if op == "neg" else (FLOATS[:4] + ["Float32", "Float64"] + COMPLEX if rnd.random() < 0.85 else dts))
        return self.mk(self.node(op, [n]), [v], lambda: op_unary(op, v))

    def g_binary(self, depth, shape, dts, operator=False):
        op = rnd.choice(BIN if not operator else ["add", "sub", "mul", "div", "remainder", "pow"])
        if rnd.random() < 0.5:
            ops = {"bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift"}
            ad = ["Bool"] + INTS if op in ops else dts
        else: ad = dts
        an, av = self.gen(depth - 1, shape, ad)
        if rnd.random() < 0.3:
            sn, sv = self.scalar()
            args = [an, sn] if rnd.random() < 0.6 else [sn, an]
            vals = [av, sv] if args[0] is an else [sv, av]
        else:
            bn, bv = self.gen(depth - 1, self.operand_shape_compat(shape), ad)
            args, vals = ([an, bn], [av, bv]) if rnd.random() < 0.7 else ([bn, an], [bv, av])
        if all(not isinstance(x, V) for x in vals): raise Retry()
        # PHP truncates the left operand of % to an int before an object operand is asked: a float scalar there is not supported
        ok_op = not (op == "remainder" and isinstance(vals[0], float))
        kw = {"operator": True} if operator and ok_op and op in ("add", "sub", "mul", "div", "remainder", "pow") else {}
        def ev():   # PHP compiles -$x as $x * -1: the extension builds neg for it (also for unsigned types)
            if kw and op == "mul" and isinstance(vals[0], V) and isinstance(vals[1], int) and not isinstance(vals[1], bool) and vals[1] == -1 and (vals[0].dt != "Bool" or (args[0].get("t") == "in" and not args[0]["typed"])):
                return op_unary("neg", vals[0])   # an input without a declared dtype: the handler cannot know that it is Bool, and builds neg (a TypeError then)
            return op_binary(op, vals[0], vals[1])
        return self.mk(self.node(op, args, **kw), vals, ev)

    def g_binary_op(self, depth, shape, dts):
        return self.g_binary(depth, shape, dts, operator=True)

    def g_shape_of(self, depth, shape, dts):
        n, v = self.gen(depth - 1, shape, dts)
        if v is ERR: return n, ERR
        return self.node("shape_of", [n]), V(np.array(v.a.shape, dtype=np.int64), "Int64")

    def g_index(self, depth, shape, dts):
        if not shape: shape = (rnd.randint(1, 4),)
        n, v = self.gen(depth - 1, shape, dts)
        if v is ERR: return n, ERR
        if v.a.ndim == 0: return n, v
        i = rnd.randint(-1, v.a.shape[0] + 1) if rnd.random() < 0.15 else rnd.randint(0, max(v.a.shape[0] - 1, 0))
        def f():
            if i < 0 or i >= v.a.shape[0]: raise Invalid("index out of range")
            return V(np.array(v.a[i]), v.dt)
        return self.mk(self.node("index", [n], {"i": i}), [v], f)

    def g_scatter_max(self, depth, shape, dts): return self.g_scatter_add(depth, shape, dts, "scatter_max")
    def g_scatter_min(self, depth, shape, dts): return self.g_scatter_add(depth, shape, dts, "scatter_min")

    def g_scatter_add(self, depth, shape, dts, op="scatter_add"):
        xs = shape if len(shape) else (rnd.randint(1, 4),)
        n, v = self.gen(depth - 1, xs, [d for d in dts if d != "Bool"] or ["Float32"])
        if v is ERR: return n, ERR
        if v.a.ndim == 0: return n, v
        axis = rnd.randint(-v.a.ndim, v.a.ndim - 1)
        ax = axis % v.a.ndim
        dim = v.a.shape[ax]
        ish = rand_shape(2)
        idt = rnd.choice(["Int8", "Int16", "Int32", "Int64"])
        cnt = int(np.prod(ish)) if len(ish) else 1
        vals = np.array([rnd.randint(-dim, dim - 1) if dim and rnd.random() < 0.95 else rnd.randint(-dim - 2, dim + 2) for _ in range(cnt)], dtype=np.int64).reshape(ish)
        vals = np.clip(vals, np.iinfo(NP[idt]).min, np.iinfo(NP[idt]).max).astype(NP[idt])
        self.inputs.append({"dtype": idt, "shape": list(ish), "strides": None, "offset": 0, "hex": vals.tobytes().hex()})
        inn = {"t": "in", "i": len(self.inputs) - 1, "typed": True, "declare": list(ish)}
        ush = tuple(v.a.shape[:ax]) + tuple(ish) + tuple(v.a.shape[ax + 1:])
        if len(ush) > 8: raise Retry()
        un, uv = self.gen(depth - 1, ush, [v.dt] if rnd.random() < 0.9 else dts)
        if uv is not ERR and uv.a.shape != ush: raise Retry()
        def f():
            if kind(v.dt) == "b": raise Invalid("bool")
            if promote(v.dt, uv.dt) != v.dt: raise Invalid("updates dtype")   # narrower updates are converted
            k = kind(v.dt)
            out = work(v, v.dt).copy()
            upd = work(uv, v.dt)
            at = (slice(None),) * ax + (vals.astype(np.int64),)
            if op != "scatter_add" and k == "c": raise Invalid("complex")
            try:
                if op == "scatter_add": np.add.at(out, at, upd)
                else:   # (the reached positions first one of their updates: x's value does not take part; then the largest/smallest, NaN winning)
                    out[at] = upd
                    (np.maximum if op == "scatter_max" else np.minimum).at(out, at, upd)
            except IndexError: raise Invalid("scatter oob")
            return finish(out, v.dt)
        return self.mk(self.node(op, [n, inn, un], {"axis": axis}), [v, uv], f)

    def g_concat(self, depth, shape, dts):
        if len(shape) == 0: shape = (rnd.randint(1, 3),)
        axis = rnd.randint(-len(shape), len(shape) - 1)
        k = rnd.choice([1, 2, 2, 3])
        ns, vs = [], []
        for _ in range(k):
            sh = list(shape)
            sh[axis] = rnd.choice([0, 1, 2, 3]) if not DENSE else rnd.choice([1, 2, 3])
            n, v = self.gen(depth - 1, tuple(sh), dts)
            ns.append(n); vs.append(v)
        def ev():
            c = resolve([("t", v.dt) for v in vs])
            return V(np.concatenate([conv(v, c).a for v in vs], axis=axis), c)
        return self.mk(self.node("concat", ns, {"axis": axis}), vs, ev)

    def g_where(self, depth, shape, dts):
        cn, cv = self.gen(depth - 1, shape, ["Bool", "Bool", "Bool", "Int8"])
        an, av = self.gen(depth - 1, self.operand_shape_compat(shape), dts)
        if rnd.random() < 0.25:
            bn, bv = self.scalar()
        else:
            bn, bv = self.gen(depth - 1, self.operand_shape_compat(shape), dts)
        return self.mk(self.node("where", [cn, an, bn]), [cv, av, bv], lambda: op_where(cv, av, bv))

    def g_cast(self, depth, shape, dts):
        n, v = self.gen(depth - 1, shape, dts)
        tgt = rnd.choice(ALL)
        return self.mk(self.node("cast", [n], {"dtype": tgt}), [v], lambda: conv(v, tgt))

    def g_bitcast(self, depth, shape, dts):   # (the bytes read as another dtype of the same size: not Bool or complex)
        n, v = self.gen(depth - 1, shape, dts)
        if v is ERR or v.dt == "Bool" or v.dt in COMPLEX: return self.mk(self.node("bitcast", [n], {"dtype": "Int32"}), [ERR], lambda: None)
        tgt = rnd.choice([d for d in ALL if d != "Bool" and d not in COMPLEX and NP[d]().itemsize == NP[v.dt]().itemsize])
        return self.mk(self.node("bitcast", [n], {"dtype": tgt}), [v], lambda: V(np.ascontiguousarray(np.asarray(v.a).astype(NP[v.dt])).view(NP[tgt]), tgt))

    def g_reduce(self, depth, shape, dts):
        op = rnd.choice(["sum", "max", "prod"])
        sh = tuple(list(shape) + [rnd.choice([0, 1, 2, 3])]) if rnd.random() < 0.7 and len(shape) < 4 else shape
        n, v = self.gen(depth - 1, sh, dts)
        if v is ERR: return n, ERR
        nd = v.a.ndim
        r = rnd.random()
        if r < 0.25 or nd == 0: axis = None
        elif r < 0.6: axis = rnd.randint(-nd, nd - 1)
        else: axis = rnd.sample(range(-nd, nd), rnd.randint(1, nd)) if rnd.random() < 0.7 else [rnd.randint(-nd, nd), rnd.randint(-nd, nd)]
        keep = rnd.random() < 0.4
        return self.mk(self.node(op, [n], {"axis": axis, "keepdims": keep}), [v], lambda: op_reduce(op, v, axis, keep))

    def g_matmul(self, depth, shape, dts):
        nd = rnd.choice([1, 2, 2, 3])
        a_shape = tuple(rnd.choice([0, 1, 2, 3]) for _ in range(nd))
        k = a_shape[-1]
        bnd = rnd.choice([1, 2, 2, 3])
        b_shape = tuple(rnd.choice([1, 2, 3]) for _ in range(bnd))
        if bnd >= 2: b_shape = b_shape[:-2] + (k, b_shape[-1])
        else: b_shape = (k,)
        if rnd.random() < 0.1: b_shape = tuple(rnd.choice([0, 1, 2, 3]) for _ in range(bnd))
        dd = [d for d in dts if d != "Bool"] or ["Float32"]
        an, av = self.gen(depth - 1, a_shape, dd); bn, bv = self.gen(depth - 1, b_shape, dd)
        return self.mk(self.node("matmul", [an, bn]), [av, bv], lambda: op_matmul(av, bv))

    def g_take(self, depth, shape, dts):
        xs = shape if len(shape) else (rnd.randint(0, 4),)
        n, v = self.gen(depth - 1, xs, dts)
        if v is ERR: return n, ERR
        axis = rnd.randint(-v.a.ndim, v.a.ndim - 1) if v.a.ndim else 0
        dim = v.a.shape[axis] if v.a.ndim else 0
        ish = rand_shape(2)
        spec, arr = make_input(rnd.choice(["Int8", "Int16", "Int32", "Int64", "UInt8", "UInt32"]), ish)
        # indices mostly in range
        if arr.size:
            vals = np.array([rnd.randint(-dim, dim - 1) if dim and rnd.random() < 0.95 else rnd.randint(-dim - 2, dim + 2) for _ in range(arr.size)]).reshape(arr.shape)
            dt = spec["dtype"]
            if dt.startswith("UInt"): vals = np.abs(vals)
            lo, hi = (np.iinfo(NP[dt]).min, np.iinfo(NP[dt]).max)
            vals = np.clip(vals, lo, hi).astype(NP[dt])
            arr = vals
            # rewrite the tensor bytes contiguous
            spec = {"dtype": dt, "shape": list(ish), "strides": None, "offset": 0, "hex": vals.astype(NP[dt]).tobytes().hex()}
        self.inputs.append(spec)
        inn = {"t": "in", "i": len(self.inputs) - 1, "typed": True, "declare": list(ish)}
        iv = V(arr, spec["dtype"])
        return self.mk(self.node("take", [n, inn], {"axis": axis}), [v], lambda: op_take(v, iv, axis))

    def g_topk(self, depth, shape, dts):
        dd = [d for d in dts if kind(d) in "iuf"] or ["Float32"]
        xs = shape if len(shape) else (rnd.randint(1, 4),)
        n, v = self.gen(depth - 1, xs, dd)
        if v is ERR: return n, ERR
        nd = v.a.ndim
        axis = rnd.randint(-nd, nd - 1) if nd else 0
        dim = v.a.shape[axis] if nd else 0
        k = rnd.randint(0, dim) if rnd.random() < 0.95 else dim + rnd.randint(1, 2)
        largest = rnd.random() < 0.5
        which = rnd.choice(["values", "indices"])
        return self.mk(self.node("topk_" + which, [n], {"k": k, "axis": axis, "largest": largest}), [v], lambda: op_topk(v, k, axis, largest, which))

    def g_movement(self, depth, shape, dts):
        which = rnd.choice(["reshape", "permute", "broadcast_to", "flip", "contiguous"])
        n, v = self.gen(depth - 1, shape, dts)
        if v is ERR: return n, ERR
        a = v.a
        if which == "reshape":
            tot = a.size
            cand = [t for t in [(tot,), (1, tot), (tot, 1), (a.size // max(a.shape[0], 1), a.shape[0]) if a.ndim and a.shape[0] else None, ()] if t is not None]
            tgt = list(rnd.choice(cand))
            if tot == 1 and rnd.random() < 0.3: tgt = [1] * rnd.randint(0, 3)
            if rnd.random() < 0.3 and tgt and 0 not in tgt: tgt[rnd.randrange(len(tgt))] = -1
            if rnd.random() < 0.05: tgt = [tot + 1]
            def f():
                try: return V(a.reshape(tgt), v.dt)
                except ValueError: raise Invalid("reshape")
            return self.mk(self.node("reshape", [n], {"shape": self.dyn_shape(tgt)}), [v], f)
        if which == "permute":
            axes = list(range(a.ndim)); rnd.shuffle(axes)
            ax2 = [x - a.ndim if rnd.random() < 0.3 else x for x in axes]
            return self.mk(self.node("permute", [n], {"axes": ax2}), [v], lambda: V(np.transpose(a, axes) if a.ndim else a, v.dt))
        if which == "broadcast_to":
            k = rnd.randint(0, 2)
            tgt = [rnd.choice([1, 2, 3]) for _ in range(k)] + [d if d != 1 else rnd.choice([1, 2, 3]) for d in a.shape]
            if rnd.random() < 0.05 and tgt: tgt[-1] += 7
            if len(tgt) > 8: raise Retry()
            def f():
                try: return V(np.broadcast_to(a, tgt), v.dt)
                except ValueError: raise Invalid("broadcast_to")
            return self.mk(self.node("broadcast_to", [n], {"shape": self.dyn_shape(tgt)}), [v], f)
        if which == "flip":
            if rnd.random() < 0.3 or a.ndim == 0: axes, ax = None, None
            else:
                ax = [rnd.randint(-a.ndim, a.ndim - 1)] if rnd.random() < 0.5 else rnd.sample(range(-a.ndim, a.ndim), rnd.randint(1, a.ndim))
                axes = ax if rnd.random() < 0.5 or len(ax) > 1 else ax[0]
            def f():
                if ax is not None and len({x % a.ndim for x in ax}) != len(ax): raise Invalid("dup")
                return V(np.flip(a, axis=None if ax is None else tuple(ax)) if a.ndim else a, v.dt)
            return self.mk(self.node("flip", [n], {"axes": axes}), [v], f)
        return self.node("contiguous", [n]), V(a.copy(), v.dt)

    def g_pad(self, depth, shape, dts):
        n, v = self.gen(depth - 1, shape, dts)
        if v is ERR: return n, ERR
        a = v.a
        widths = [[rnd.choice([0, 0, 1, 2]), rnd.choice([0, 1, 3])] for _ in range(a.ndim)]
        k = kind(v.dt)
        val = rnd.choice([0, 1, 2, -1]) if k != "f" or rnd.random() < 0.5 else rnd.choice([0.5, -2.25])
        if k == "b": val = rnd.random() < 0.5
        if k == "u" and val == -1: val = 3
        if k in "fc" and rnd.random() < 0.3: val = rnd.choice([0.5, -2.25])
        def f():
            if isinstance(val, float) and k not in "fc": raise Invalid("float pad into int")
            fill = np.asarray(val).astype(NP[v.dt]) if k != "b" else np.asarray(val)
            return V(np.pad(a, widths, constant_values=fill) if a.ndim else a, v.dt)
        return self.mk(self.node("pad", [n], {"widths": widths, "value": f64hex(val) if isinstance(val, float) else val}), [v], f)

    def g_slice(self, depth, shape, dts):
        if not shape: shape = (rnd.randint(1, 4),)
        n, v = self.gen(depth - 1, shape, dts)
        if v is ERR: return n, ERR
        a = v.a
        if a.ndim == 0: return n, v
        nr = rnd.randint(1, a.ndim)
        ranges, sl = [], []
        extra_args = []
        for i in range(nr):
            def bound():
                r = rnd.random()
                return None if r < 0.25 else rnd.randint(-a.shape[i] - 1, a.shape[i] + 1)
            start, stop = bound(), bound()
            step = rnd.choice([None, 1, 1, 2, 3, -1, -2])
            if rnd.random() < 0.15 and step in (None, 1, 2) and start is not None:
                dn, dv = self.leaf((), ["Int32", "Int64"])
                dn["typed"] = True
                st_val = int(dv.a)
                extra_args.append(dn)
                ranges.append([{"arg": len(extra_args)}, stop, step])
                sl.append(slice(st_val, stop, step))
                continue
            ranges.append([start, stop, step] if rnd.random() < 0.8 else [start, stop])
            sl.append(slice(start, stop, step if len(ranges[-1]) == 3 else None))
        return self.node("slice", [n] + extra_args, {"ranges": ranges}), V(np.ascontiguousarray(a[tuple(sl)]), v.dt)

    def g_update_slice(self, depth, shape, dts):
        if not shape: shape = (rnd.randint(1, 4),)
        n, v = self.gen(depth - 1, shape, dts)
        if v is ERR: return n, ERR
        a = v.a
        if a.ndim == 0: return n, v
        vshape = tuple(rnd.randint(0, d) for d in a.shape)
        starts = [rnd.randint(0, a.shape[i] - vshape[i]) for i in range(a.ndim)]
        bad = rnd.random() < 0.05
        if bad: starts[0] = a.shape[0] + 1
        un, uv = self.gen(depth - 1, vshape, [v.dt] if rnd.random() < 0.9 else dts)
        if uv is not ERR and uv.a.shape != vshape: raise Retry()
        node = self.node("update_slice", [n, un], {"start": starts})
        def f():
            if uv.dt != v.dt: raise Invalid("update_slice dtype")
            if bad: raise Invalid("update_slice oob")
            r = a.copy()
            r[tuple(slice(s, s + d) for s, d in zip(starts, vshape))] = uv.a
            return V(r, v.dt)
        return self.mk(node, [v, uv], f)

    def g_full_arange(self, depth, shape, dts):
        if rnd.random() < 0.5:
            dt = rnd.choice([None] + COMMON[:-2])
            val = rnd.choice([0, 1, 3, -2, 2.5, True]) if dt is None else (rnd.choice([0, 1, 3]) if kind(dt) != "b" else rnd.random() < 0.5)
            if dt is not None and kind(dt) == "u": val = abs(int(val))
            vd = dt or ("Float64" if isinstance(val, float) else "Bool" if isinstance(val, bool) else "Int64")
            shp = self.dyn_shape(list(shape))
            fn = {"t": "op", "op": "full", "args": [], "attrs": {"shape": shp, "value": f64hex(val) if isinstance(val, float) else val, **({"dtype": dt} if dt else {})}}
            if kind(vd) in "iu" and isinstance(val, float): return fn, ERR
            return fn, V(np.full(shape, val).astype(NP[vd]), vd)
        isf = rnd.random() < 0.4
        start = rnd.choice([0, 1, -3, 2]) if not isf else rnd.choice([0.0, 0.5, -1.25])
        stop = rnd.choice([5, 7, 10, 1]) if not isf else rnd.choice([3.0, 4.5])
        step = rnd.choice([1, 2, 3, -1]) if not isf else rnd.choice([0.5, 0.25, -0.5])
        dt = None if rnd.random() < 0.6 else rnd.choice(["Int32", "Int8", "UInt16", "Float32", "Float64", "Float16"])
        vd = dt or ("Float64" if isf else "Int64")
        attrs = {"start": f64hex(start) if isf else start, "stop": f64hex(stop) if isf else stop, "step": f64hex(step) if isf else step}
        if not isf and rnd.random() < 0.4:   # a bound that is the dimension of another tensor
            which = rnd.choice(["start", "stop"])
            val = attrs[which]
            if val >= 0:
                attrs[which] = {"dimof": self.leaf((val,), ["Int8"])[0]}
        if dt: attrs["dtype"] = dt
        n = {"t": "op", "op": "arange", "args": [], "attrs": attrs}
        if dt and kind(dt) in "iu" and isf: return n, ERR
        npa = np.arange(start, stop, step, dtype=np.float64 if kind(vd) in "f" else np.int64)
        if len(npa) > 40: raise Retry()
        return n, V(npa.astype(NP[vd]), vd)


def compare(exp, got, loose=False):
    """exp: V; got: dict from PHP. Returns an error string or None"""
    if got["dtype"] != exp.dt: return "dtype %s, expected %s" % (got["dtype"], exp.dt)
    if tuple(got["shape"]) != tuple(exp.a.shape): return "shape %s, expected %s" % (got["shape"], exp.a.shape)
    raw = bytes.fromhex(got["hex"])
    a = np.frombuffer(raw, dtype=NP[exp.dt]).reshape(exp.a.shape)
    b = exp.a
    k = kind(exp.dt)
    if k in "biu":
        return None if np.array_equal(a, b) else "values differ (%s):\n%s\nexpected\n%s" % (exp.dt, a, b)
    if k == "c":
        tol = 1e-3 if exp.dt == "Complex64" else 1e-9
        fin = np.isfinite(a) & np.isfinite(b)   # special values of complex arithmetic (inf, nan) are not compared
        a, b = a[fin], b[fin]
        return None if close(a.real.astype(np.float64), b.real.astype(np.float64), tol) and close(a.imag.astype(np.float64), b.imag.astype(np.float64), tol, ref=np.abs(b)) else "complex differ:\n%s\nexpected\n%s" % (a, b)
    if loose:   # sums and products of values with infinities depend on the order of the additions: inf, -inf and nan are not compared
        fin = np.isfinite(a.astype(np.float64)) & np.isfinite(b.astype(np.float64))
        a, b = a[fin], b[fin]
    tol = {"Float64": 1e-6 if os.environ.get("BG_BACKEND") else 1e-9, "Float32": 1e-3, "Float16": 2**-5, "BFloat16": 2**-3}.get(exp.dt, 0.5)   # a backend computes narrower floats with its own libm, and a cast to Float64 keeps the difference
    return None if close(a.astype(np.float64), b.astype(np.float64), tol) else "values differ (%s):\n%s\nexpected\n%s" % (exp.dt, a, b)


def close(a, b, tol, ref=None):
    if a.size == 0: return True
    nan = np.isnan(b)
    if not np.array_equal(np.isnan(a), nan): return False
    a2, b2 = a[~nan], b[~nan]
    inf = np.isinf(b2)
    if not np.array_equal(a2[inf], b2[inf]): return False
    a3, b3 = a2[~inf], b2[~inf]
    if a3.size == 0: return True
    scale = np.max(np.abs(b3)) if ref is None else np.max(np.abs(ref[~nan][~inf])) if ref[~nan][~inf].size else 1
    return bool(np.all(np.abs(a3 - b3) <= tol * np.maximum(np.abs(b3), scale * 1e-2 + 1e-30) + 1e-300) or np.all(np.abs(a3 - b3) <= tol * max(scale, 1e-30)))


def main():
    cases, expect = [], []
    reasons = {}
    tries = 0
    while len(cases) < N:
        tries += 1
        g = Gen()
        depth = rnd.choice([1, 2, 2, 3, 3, 4])
        try:
            node, v = g.gen(depth)
        except (Retry, Skip):
            continue
        if node["t"] != "op": continue
        cases.append({"inputs": g.inputs, "tree": node, "use_inputs": rnd.random() < 0.5, "graph": rnd.random() < 0.3})
        expect.append(v)
    # the PHP side needs strides as a list: take the C-contiguous default when None
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.json")
        json.dump(cases, open(path, "w"))
        if os.environ.get("KEEP"): json.dump(cases, open(os.environ["KEEP"], "w"))
        cmd = [php, "-n"]
        if so_b: cmd += ["-d", "extension=" + so_b]
        if so_g: cmd += ["-d", "extension=" + so_g]
        for extra in filter(None, os.environ.get("BG_EXT", "").split("|")): cmd += ["-d", extra]
        cmd += [os.path.join(here, "numpy_fuzz.php"), path]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0 or not out.stdout.startswith("["):
            print(out.stdout[-2000:], out.stderr[-2000:]); sys.exit(1)
        res = json.loads(out.stdout)
    bad = 0
    for line in out.stderr.splitlines():
        if line.startswith("bo-unsupported: "): reasons[line[16:]] = reasons.get(line[16:], 0) + 1
    nerr = sum(1 for e in expect if e is ERR)
    seen = {}
    def walk(t):
        if t["t"] == "op":
            seen[t["op"]] = seen.get(t["op"], 0) + 1
            for a in t["args"]: walk(a)
    for c, e in zip(cases, expect):
        if e is not ERR: walk(c["tree"])
    unsupported = 0
    for i, (c, e, r) in enumerate(zip(cases, expect, res)):
        if "unsupported" in r:
            unsupported += 1
            if os.environ.get("FUZZ_SHOW_UNSUPPORTED"): print("UNSUPPORTED %d: %s" % (i, r["unsupported"][:300].replace("\n", " ")))
            continue
        if e is ERR:
            if "error" not in r:
                bad += 1
                print("CASE %d: expected an error, got %s %s\n%s" % (i, r["dtype"], r["shape"], json.dumps(c["tree"])[:1500]))
            continue
        if "error" in r:
            bad += 1
            print("CASE %d: PHP error: %s\n%s" % (i, r["error"], json.dumps(c["tree"])[:1500]))
            continue
        names = set(); 
        def collect(t):
            if t['t'] == 'op':
                names.add(t['op']); [collect(x) for x in t['args']]
        collect(c['tree'])
        msg = compare(e, r, bool(names & {'sum', 'prod', 'matmul'}) or any(i['dtype'].startswith('Complex') for i in c['inputs']) or 'Complex' in json.dumps(c['tree']))
        if msg:
            bad += 1
            print("CASE %d: %s\n%s" % (i, msg, json.dumps(c["tree"])[:1500]))
    if reasons: print("not supported by the backend: " + "; ".join("%s x%d" % (k, v) for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:12]))
    print("operations in the valid cases: " + " ".join("%s=%d" % kv for kv in sorted(seen.items())))
    print("%d cases (%d expected errors, %d not supported by the backend: skipped), %d failures (seed %d)" % (len(cases), nerr, unsupported, bad, seed))
    sys.exit(1 if bad else 0)


main()
