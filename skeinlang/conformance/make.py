# SPDX-License-Identifier: MIT OR Apache-2.0
"""The expected values of SkeinLang's conformance suite, from NumPy (never from the interpreter).

Each case's directives
    //! input <name> = <NumPy expression>
    //! expect [<output>] = <NumPy expression>
are evaluated in order with numpy as np, a generator rng = np.random.default_rng(0) made anew for each case, the helper functions below,
and the inputs defined so far; the numbers go to <case>.expect, which the interpreter's runner (tools/skl: skl test) reads.

    python3 skeinlang/conformance/make.py           write every .expect
    python3 skeinlang/conformance/make.py --check   exit 1 if a committed .expect is not what the directives give (a gate)
"""
import glob
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DTYPES = {np.dtype(np.float64): "f64", np.dtype(np.float32): "f32", np.dtype(np.float16): "f16", np.dtype(np.int64): "i64",
          np.dtype(np.int32): "i32", np.dtype(np.int16): "i16", np.dtype(np.int8): "i8", np.dtype(np.uint8): "u8",
          np.dtype(np.uint16): "u16", np.dtype(np.uint32): "u32", np.dtype(np.uint64): "u64", np.dtype(np.bool_): "bool"}


# ---- plain-math references the cases use ----

def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def attention(q, k, v):
    """softmax(q k^T / sqrt(d)) v in float64, then rounded to q's dtype"""
    s = q.astype(np.float64) @ k.astype(np.float64).T / math.sqrt(q.shape[-1])
    return (softmax(s) @ v.astype(np.float64)).astype(q.dtype)


def causal_attention(q, k, v):
    s = q.astype(np.float64) @ k.astype(np.float64).T / math.sqrt(q.shape[-1])
    n, m = s.shape
    s = np.where(np.arange(m)[None, :] <= np.arange(n)[:, None], s, -np.inf)
    return (softmax(s) @ v.astype(np.float64)).astype(q.dtype)


def rms_norm(x, w, eps=1e-6):
    x64 = x.astype(np.float64)
    return (x64 / np.sqrt((x64 * x64).mean(axis=-1, keepdims=True) + eps) * w.astype(np.float64)).astype(x.dtype)


def silu(x):
    return (x.astype(np.float64) / (1 + np.exp(-x.astype(np.float64)))).astype(x.dtype)


def rope(x, pos, theta):
    """rotate_half: the frequencies 1 / theta^(2i / d) and the angles in float64"""
    d = x.shape[-1]; h = d // 2
    inv = 1.0 / theta ** (np.arange(h, dtype=np.float64) * 2 / d)
    a = pos.astype(np.float64)[:, None] * np.concatenate([inv, inv])
    x64 = x.astype(np.float64)
    rot = np.concatenate([-x64[..., h:], x64[..., :h]], axis=-1)
    return (x64 * np.cos(a) + rot * np.sin(a)).astype(x.dtype)


def gqa_attention(q, k, v, causal):
    """q [hq, t, d], k [hk, s, d], v [hk, s, dv]; scores / sqrt(d); causal: query i sees the keys j <= i + s - t"""
    hq, t, d = q.shape; hk, s_, _ = k.shape
    out = []
    for i in range(hq):
        j = i // (hq // hk)
        sc = q[i].astype(np.float64) @ k[j].astype(np.float64).T / math.sqrt(d)
        if causal:
            sc = np.where(np.arange(s_)[None, :] <= np.arange(t)[:, None] + (s_ - t), sc, -np.inf)
        out.append(softmax(sc) @ v[j].astype(np.float64))
    return np.stack(out).astype(q.dtype)


def attention_kv(q, k, v, kc, vc, pos):
    """q [hq, t, d], k, v [hk, t, d]; the caches [cap, hk, d] with rows pos .. pos + t - 1 set to k, v; query i sees positions m <= pos + i"""
    hq, t, d = q.shape; hk = k.shape[0]; cap = kc.shape[0]
    kc = kc.copy(); vc = vc.copy()
    kc[pos:pos + t] = k.transpose(1, 0, 2); vc[pos:pos + t] = v.transpose(1, 0, 2)
    out = []
    for i in range(hq):
        j = i // (hq // hk)
        sc = q[i].astype(np.float64) @ kc[:, j].astype(np.float64).T / math.sqrt(d)
        sc = np.where(np.arange(cap)[None, :] <= pos + np.arange(t)[:, None], sc, -np.inf)
        out.append(softmax(sc) @ vc[:, j].astype(np.float64))
    return {"out": np.stack(out).astype(q.dtype), "k": kc, "v": vc}


def welford(xs):
    xs = np.asarray(xs, dtype=np.float64)
    return {"n": np.int64(len(xs)), "mean": xs.mean(), "variance": xs.var()}


def kahan(xs):
    """compensated summation in xs's dtype, element after element (what `foreach sequential` must give bit for bit)"""
    t = xs.dtype.type
    s, c = t(0), t(0)
    for x in xs:
        y = t(x - c)
        u = t(s + y)
        c = t(t(u - s) - y)
        s = u
    return s


def naive_sum(xs):
    t = xs.dtype.type
    s = t(0)
    for x in xs:
        s = t(s + x)
    return s


def recur(xs, a, b):
    h = np.zeros(xs.shape[1])
    out = []
    for x in xs:
        h = a * h + b * x
        out.append(h)
    return np.array(out)


def layer_stack(x, ws):
    h = x
    for w in ws:
        h = h + np.tanh(h @ w)
    return h


def moe_expert_major(tokens, experts, weights, x, n):
    out = np.zeros((n, x.shape[1]))
    for t, e, w in zip(tokens, experts, weights):
        out[t] += w * (x[t] * (e + 1))
    return out


# ---- the .expect files ----

def put_rows(x, i, v):
    r = x.copy(); r[i] = v
    return r


def scatter_add_rows(x, i, v):
    r = x.copy(); np.add.at(r, i, v)
    return r


def keyed_sum(keys, vals, n):
    r = np.zeros(n, dtype=vals.dtype); np.add.at(r, keys, vals)
    return r


def scan_half(xs):
    r, s = [], 0.0
    for x in xs:
        s = s * 0.5 + x; r.append(s)
    return np.array(r)


def keyed_max(keys, vals, n):
    r = np.full(n, -np.inf, dtype=vals.dtype); np.maximum.at(r, keys, vals)
    return r


def fmt(a):
    a = np.asarray(a)
    if a.dtype not in DTYPES:
        raise ValueError(f"no SkeinLang dtype for {a.dtype}")
    vals = []
    for x in a.reshape(-1).tolist():
        if isinstance(x, bool):
            vals.append("1" if x else "0")
        elif isinstance(x, int):
            vals.append(str(x))
        elif math.isnan(x):
            vals.append("nan")
        elif math.isinf(x):
            vals.append("inf" if x > 0 else "-inf")
        else:
            vals.append(repr(float(x)))
    return f"{DTYPES[a.dtype]} {a.ndim} {' '.join(str(d) for d in a.shape)} : {' '.join(vals)}".replace("  ", " ")


def outputs(name, v, out):
    if isinstance(v, dict):
        for k, x in v.items():
            outputs(k if name == "-" else f"{name}.{k}", x, out)
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            outputs(str(i) if name == "-" else f"{name}.{i}", x, out)
    else:
        if isinstance(v, bool):
            v = np.bool_(v)
        elif isinstance(v, int):
            v = np.int64(v)
        elif isinstance(v, float):
            v = np.float64(v)
        out.append(f"output {name} {fmt(v)}")


def expect_of(path):
    ns = {"np": np, "rng": np.random.default_rng(0), "math": math}
    ns.update({k: v for k, v in globals().items() if callable(v) and not k.startswith("_")})
    lines = []
    for line in open(path):
        if not line.startswith("//! "):
            continue
        words = line[4:].strip()
        if words.startswith("input "):
            name, expr = words[6:].split("=", 1)
            name = name.strip()
            ns[name] = eval(expr, ns)
            lines.append(f"input {name} {fmt(ns[name])}")
        elif words.startswith("expect"):
            head, expr = words[6:].split("=", 1)
            head = head.strip() or "-"
            outputs(head, eval(expr, ns), lines)
    return "\n".join(lines) + "\n" if lines else None


def main():
    check = "--check" in sys.argv
    bad = 0
    for path in sorted(glob.glob(os.path.join(HERE, "*.skein"))):
        want = expect_of(path)
        target = path[:-6] + ".expect"
        have = open(target).read() if os.path.exists(target) else None
        if check:
            if want != have:
                print(f"stale: {os.path.basename(target)}")
                bad += 1
        elif want is not None and want != have:
            open(target, "w").write(want)
            print(f"wrote {os.path.basename(target)}")
        elif want is None and have is not None:
            os.remove(target)
            print(f"removed {os.path.basename(target)}")
    if check:
        print("every .expect is what its case's directives give" if not bad else f"{bad} stale")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
