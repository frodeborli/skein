# SPDX-License-Identifier: MIT OR Apache-2.0
# Makes the small models of tests/models/ops/ and the results that Python ONNX Runtime computes for them (the oracle of tests/import_ops.phpt).
#   python3 -m venv venv && venv/bin/pip install onnx onnxruntime numpy && (cd /some/clean/dir && /path/to/venv/bin/python /path/to/tests/models/make.py /path/to/tests/models/ops)
# Each case is one model (usually one operator) with inputs from a fixed seed. Run it from a directory that holds no stray .py files.
import json, os, sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper as nh

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)
DT = {np.dtype(k): v for k, v in {np.float32: T.FLOAT, np.float64: T.DOUBLE, np.int64: T.INT64, np.int32: T.INT32, np.bool_: T.BOOL, np.int8: T.INT8, np.uint8: T.UINT8, np.float16: T.FLOAT16}.items()}
cases = []


def f32(*shape, lo=-2.0, hi=2.0):
    return rng.uniform(lo, hi, size=shape).astype(np.float32)


def i64(*shape, lo=-5, hi=6):
    return rng.integers(lo, hi, size=shape).astype(np.int64)


def N(op, ins, outs, domain="", **attrs):
    return h.make_node(op, ins, outs, domain=domain, **attrs)


def case(name, nodes, feeds, outputs, inits=None, opset=21, dims=None, extra_opsets=None, value_info=None, opaque=False, external=False):
    """feeds: name => array (the model input has that array's dtype; dims: name => shape with None/str for symbolic dims)"""
    inputs = []
    for k, v in feeds.items():
        shape = (dims or {}).get(k, list(v.shape))
        inputs.append(h.make_tensor_value_info(k, DT[v.dtype], shape))
    outs = [h.make_empty_tensor_value_info(o) for o in outputs]
    g = h.make_graph(nodes, name, inputs, outs, initializer=[v if isinstance(v, T.__class__) or hasattr(v, 'SerializeToString') else nh.from_array(v, k) for k, v in (inits or {}).items()])
    imports = [h.make_opsetid("", opset)] + [h.make_opsetid(d, v) for d, v in (extra_opsets or {}).items()]
    m = h.make_model(g, opset_imports=imports)
    m.ir_version = 10
    # the output types: from shape inference (for the operators of other domains it knows nothing: float32, the type of everything these cases return there)
    inf = onnx.shape_inference.infer_shapes(m)
    inferred = {vi.name: vi.type for vi in list(inf.graph.value_info) + list(inf.graph.output)}
    del g.output[:]
    for o in outputs:
        if o in inferred and inferred[o].tensor_type.elem_type:
            g.output.append(h.make_tensor_value_info(o, inferred[o].tensor_type.elem_type, None))
        else:
            g.output.append(h.make_tensor_value_info(o, T.FLOAT, None))
    s = ort.InferenceSession(m.SerializeToString())
    res = s.run(None, feeds)
    del g.output[:]
    for o, r in zip(outputs, res):
        g.output.append(h.make_tensor_value_info(o, DT[r.dtype], list(r.shape)))
    if opaque:   # the opaque path needs the type of the results: shape inference puts them into value_info
        m = onnx.shape_inference.infer_shapes(m)
    if external:   # the weights in a file of their own, next to the model (onnx appends to an existing one)
        if os.path.exists(os.path.join(out, name + ".data")):
            os.remove(os.path.join(out, name + ".data"))
        onnx.save_model(m, os.path.join(out, name + ".onnx"), save_as_external_data=True, all_tensors_to_one_file=True, location=name + ".data", size_threshold=0)
        s = ort.InferenceSession(os.path.join(out, name + ".onnx"))
    else:
        onnx.save(m, os.path.join(out, name + ".onnx"))
        s = ort.InferenceSession(m.SerializeToString())
    res = s.run(None, feeds)
    doc = {"inputs": {}, "outputs": {}, "opaque": opaque}
    for k, v in feeds.items():
        doc["inputs"][k] = {"dtype": str(v.dtype), "shape": list(v.shape), "data": v.astype(np.float64 if v.dtype.kind == "f" else np.int64).flatten().tolist()}
    for o, r in zip(outputs, res):
        doc["outputs"][o] = {"dtype": str(r.dtype), "shape": list(r.shape), "data": r.astype(np.float64 if r.dtype.kind == "f" else np.int64).flatten().tolist()}
    json.dump(doc, open(os.path.join(out, name + ".json"), "w"))
    cases.append(name)


x = f32(2, 3)
y = f32(2, 3)
pos = f32(2, 3, lo=0.5, hi=3.0)
# elementwise
for op in ["Add", "Sub", "Mul", "Div", "Max", "Min"]:
    case("bin_" + op.lower(), [N(op, ["a", "b"], ["c"])], {"a": x, "b": y if op != "Div" else pos}, ["c"])
case("broadcast_add", [N("Add", ["a", "b"], ["c"])], {"a": f32(2, 3, 4), "b": f32(4)}, ["c"])
case("pow", [N("Pow", ["a", "b"], ["c"])], {"a": pos, "b": f32(2, 3, lo=0.5, hi=2.0)}, ["c"])
case("div_int", [N("Div", ["a", "b"], ["c"])], {"a": np.array([7, -7, 7, -7, 0, 9], np.int64), "b": np.array([2, 2, -2, -2, 3, 4], np.int64)}, ["c"])
for op, arr in [("Neg", x), ("Exp", x), ("Sin", x), ("Cos", x), ("Tanh", x), ("Sigmoid", x), ("Erf", x), ("Abs", x), ("Relu", x), ("Sign", x), ("Log", pos), ("Sqrt", pos), ("Reciprocal", pos), ("IsNaN", x)]:
    case("un_" + op.lower(), [N(op, ["a"], ["c"])], {"a": arr}, ["c"])
case("leakyrelu", [N("LeakyRelu", ["a"], ["c"], alpha=0.2)], {"a": x}, ["c"])
case("gelu", [N("Gelu", ["a"], ["c"])], {"a": x}, ["c"], opset=20)
case("gelu_tanh", [N("Gelu", ["a"], ["c"], approximate="tanh")], {"a": x}, ["c"], opset=20)
case("clip", [N("Clip", ["a", "lo", "hi"], ["c"])], {"a": f32(3, 4, lo=-3, hi=3)}, ["c"], inits={"lo": np.float32(-1.0), "hi": np.float32(1.5)})
b1 = rng.random((2, 3)) > 0.5
b2 = rng.random((2, 3)) > 0.5
for op in ["And", "Or", "Xor"]:
    case("logic_" + op.lower(), [N(op, ["a", "b"], ["c"])], {"a": b1, "b": b2}, ["c"])
case("logic_not", [N("Not", ["a"], ["c"])], {"a": b1}, ["c"])
for op in ["Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual"]:
    case("cmp_" + op.lower(), [N(op, ["a", "b"], ["c"])], {"a": np.round(x), "b": np.round(y)}, ["c"])
case("where", [N("Where", ["c", "a", "b"], ["o"])], {"c": b1, "a": x, "b": y}, ["o"])
case("variadic", [N("Sum", ["a", "b", "c"], ["s"]), N("Mean", ["a", "b", "c"], ["m"]), N("Max", ["a", "b", "c"], ["x"]), N("Min", ["a", "b", "c"], ["n"])], {"a": x, "b": y, "c": f32(2, 3)}, ["s", "m", "x", "n"])
case("mod_int", [N("Mod", ["a", "b"], ["c"])], {"a": np.array([7, -7, 7, -7, 5], np.int64), "b": np.array([3, 3, -3, -3, 5], np.int64)}, ["c"])
case("mod_fmod", [N("Mod", ["a", "b"], ["c"], fmod=1)], {"a": np.array([7.5, -7.5, 7.5, -7.5], np.float32), "b": np.array([2, 2, -2, -2], np.float32)}, ["c"])
case("mod_fmod_int", [N("Mod", ["a", "b"], ["c"], fmod=1)], {"a": np.array([7, -7, 7, -7, 5], np.int64), "b": np.array([3, 3, -3, -3, 5], np.int64)}, ["c"])
# matrix products
case("matmul", [N("MatMul", ["a", "b"], ["c"])], {"a": f32(2, 3), "b": f32(3, 4)}, ["c"])
case("matmul_batch", [N("MatMul", ["a", "b"], ["c"])], {"a": f32(2, 1, 2, 3), "b": f32(3, 3, 4)}, ["c"])
case("gemm", [N("Gemm", ["a", "b", "c"], ["y"], alpha=0.5, beta=2.0, transB=1)], {"a": f32(2, 3), "b": f32(4, 3), "c": f32(4)}, ["y"])
# shapes
case("reshape", [N("Reshape", ["a", "s"], ["c"])], {"a": f32(2, 3, 4)}, ["c"], inits={"s": np.array([0, -1], np.int64)})
case("reshape_allowzero", [N("Reshape", ["a", "s"], ["c"], allowzero=1)], {"a": f32(2, 3, 4)}, ["c"], inits={"s": np.array([6, 4], np.int64)})
case("transpose", [N("Transpose", ["a"], ["c"], perm=[2, 0, 1])], {"a": f32(2, 3, 4)}, ["c"])
case("transpose_default", [N("Transpose", ["a"], ["c"])], {"a": f32(2, 3, 4)}, ["c"])
case("unsqueeze", [N("Unsqueeze", ["a", "ax"], ["c"])], {"a": f32(2, 3)}, ["c"], inits={"ax": np.array([0, 3], np.int64)})
case("squeeze", [N("Squeeze", ["a", "ax"], ["c"]), N("Squeeze", ["a"], ["d"])], {"a": f32(1, 3, 1)}, ["c", "d"], inits={"ax": np.array([0], np.int64)})
case("flatten", [N("Flatten", ["a"], ["c"], axis=2)], {"a": f32(2, 3, 4, 5)}, ["c"])
case("expand", [N("Expand", ["a", "s"], ["c"])], {"a": f32(3, 1)}, ["c"], inits={"s": np.array([2, 1, 4], np.int64)})
case("concat", [N("Concat", ["a", "b"], ["c"], axis=1)], {"a": f32(2, 3), "b": f32(2, 2)}, ["c"])
case("split", [N("Split", ["a", "sz"], ["p", "q"], axis=1)], {"a": f32(2, 5)}, ["p", "q"], inits={"sz": np.array([2, 3], np.int64)})
case("split_equal", [N("Split", ["a"], ["p", "q", "r"], axis=0, num_outputs=3)], {"a": f32(6, 2)}, ["p", "q", "r"], opset=18)
case("slice", [N("Slice", ["a", "st", "en", "ax", "sp"], ["c"])], {"a": f32(4, 6)}, ["c"],
     inits={"st": np.array([1, 0], np.int64), "en": np.array([3, 6], np.int64), "ax": np.array([0, 1], np.int64), "sp": np.array([1, 2], np.int64)})
case("slice_negative", [N("Slice", ["a", "st", "en", "ax", "sp"], ["c"])], {"a": f32(5, 6)}, ["c"],
     inits={"st": np.array([-1, 4], np.int64), "en": np.array([-100, 0], np.int64), "ax": np.array([0, 1], np.int64), "sp": np.array([-1, -2], np.int64)})
case("slice_to_end", [N("Slice", ["a", "st", "en"], ["c"])], {"a": f32(4, 6)}, ["c"], inits={"st": np.array([2], np.int64), "en": np.array([2 ** 62], np.int64)})
case("gather", [N("Gather", ["a", "i"], ["c"], axis=1), N("Gather", ["a", "j"], ["d"], axis=0)], {"a": f32(3, 4), "i": np.array([[0, 3], [-1, 1]], np.int64), "j": np.array(2, np.int64)}, ["c", "d"])
case("tile", [N("Tile", ["a", "r"], ["c"])], {"a": f32(2, 3)}, ["c"], inits={"r": np.array([2, 2], np.int64)})
case("pad", [N("Pad", ["a", "p", "v"], ["c"])], {"a": f32(2, 3)}, ["c"], inits={"p": np.array([1, 0, 0, 2], np.int64), "v": np.float32(9.0)})
for to, nm in [(T.INT32, "int32"), (T.FLOAT16, "f16"), (T.DOUBLE, "f64"), (T.BOOL, "bool"), (T.UINT8, "u8")]:
    case("cast_" + nm, [N("Cast", ["a"], ["c"], to=to)], {"a": f32(2, 3, lo=0.0, hi=100.0)}, ["c"])
case("shape_ops", [N("Shape", ["a"], ["s"]), N("Size", ["a"], ["z"]), N("Shape", ["a"], ["t"], start=1)], {"a": f32(2, 3, 4)}, ["s", "z", "t"], opset=15)
case("constant_of_shape", [N("ConstantOfShape", ["s"], ["c"], value=nh.from_array(np.array([7], np.int32)))], {}, ["c"], inits={"s": np.array([2, 3], np.int64)})
case("range", [N("Range", ["s", "l", "d"], ["c"])], {}, ["c"], inits={"s": np.int64(2), "l": np.int64(11), "d": np.int64(3)})
case("constant_node", [N("Constant", [], ["k"], value=nh.from_array(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32))), N("Add", ["a", "k"], ["c"])], {"a": f32(2, 2)}, ["c"])
# reductions
rx = f32(2, 3, 4)
case("reduce_sum", [N("ReduceSum", ["a", "ax"], ["c"], keepdims=0), N("ReduceSum", ["a"], ["d"])], {"a": rx}, ["c", "d"], inits={"ax": np.array([0, 2], np.int64)})
for op in ["ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1", "ReduceL2", "ReduceSumSquare", "ReduceLogSumExp"]:
    case("red_" + op.lower(), [N(op, ["a", "ax"], ["c"], keepdims=1)], {"a": rx if op != "ReduceProd" else f32(2, 3, 4, lo=0.5, hi=1.5)}, ["c"], inits={"ax": np.array([1], np.int64)}, opset=18)
case("argmax", [N("ArgMax", ["a"], ["c"], axis=1, keepdims=0), N("ArgMin", ["a"], ["d"], axis=-1, keepdims=1)], {"a": f32(3, 5)}, ["c", "d"])
case("softmax", [N("Softmax", ["a"], ["c"], axis=-1), N("LogSoftmax", ["a"], ["d"], axis=1)], {"a": f32(2, 5)}, ["c", "d"])
# dynamic shapes: the batch dimension is symbolic, the reshape comes from the shape of the input
case("dynamic_reshape", [N("Shape", ["a"], ["s"]), N("Gather", ["s", "i0"], ["b"], axis=0), N("Unsqueeze", ["b", "z"], ["b1"]), N("Concat", ["b1", "m1"], ["ns"], axis=0), N("Reshape", ["a", "ns"], ["c"])],
     {"a": f32(3, 2, 4)}, ["c"], dims={"a": ["batch", 2, 4]}, inits={"i0": np.array(0, np.int64), "z": np.array([0], np.int64), "m1": np.array([-1], np.int64)})
case("dynamic_expand", [N("Shape", ["a"], ["s"]), N("Expand", ["b", "s"], ["c"])], {"a": f32(3, 4), "b": f32(1, 4)}, ["c"], dims={"a": ["n", 4]})
case("dynamic_slice_range", [N("Shape", ["a"], ["s"]), N("Gather", ["s", "i0"], ["n"], axis=0), N("Range", ["z", "n", "o"], ["r"]), N("Cast", ["r"], ["rf"], to=T.FLOAT), N("Reshape", ["rf", "shp"], ["rc"]), N("Add", ["a", "rc"], ["c"])],
     {"a": f32(5, 2)}, ["c"], dims={"a": ["n", 2]}, inits={"i0": np.array(0, np.int64), "z": np.int64(0), "o": np.int64(1), "shp": np.array([-1, 1], np.int64)})
# composites
lx = f32(2, 3, 8)
case("layernorm", [N("LayerNormalization", ["x", "g", "b"], ["y"], axis=-1, epsilon=1e-5)], {"x": lx}, ["y"], inits={"g": f32(8), "b": f32(8)}, opset=17)
case("layernorm_axis1", [N("LayerNormalization", ["x", "g"], ["y", "m", "r"], axis=1)], {"x": lx}, ["y", "m", "r"], inits={"g": f32(3, 8)}, opset=17)
case("simplified_layernorm", [N("SimplifiedLayerNormalization", ["x", "g"], ["y"], axis=-1, epsilon=1e-6)], {"x": lx}, ["y"], inits={"g": f32(8)})
case("skip_simplified_layernorm", [N("SkipSimplifiedLayerNormalization", ["x", "s", "g"], ["y", "", "", "t"], domain="com.microsoft", epsilon=1e-6)], {"x": lx, "s": f32(2, 3, 8)}, ["y", "t"], inits={"g": f32(8)}, extra_opsets={"com.microsoft": 1})
case("skip_layernorm", [N("SkipLayerNormalization", ["x", "s", "g", "b"], ["y"], domain="com.microsoft", epsilon=1e-5)], {"x": lx, "s": f32(2, 3, 8)}, ["y"], inits={"g": f32(8), "b": f32(8)}, extra_opsets={"com.microsoft": 1})
cos_c = np.cos(np.arange(16)[:, None] * 0.1 * np.arange(1, 5)[None, :]).astype(np.float32)
sin_c = np.sin(np.arange(16)[:, None] * 0.1 * np.arange(1, 5)[None, :]).astype(np.float32)
pid = np.array([[0, 1, 2], [3, 4, 5]], np.int64)
case("rotary_3d", [N("RotaryEmbedding", ["x", "p", "c", "s"], ["y"], domain="com.microsoft", interleaved=0, num_heads=0, rotary_embedding_dim=0)], {"x": f32(2, 3, 16), "p": pid}, ["y"], inits={"c": cos_c, "s": sin_c}, extra_opsets={"com.microsoft": 1})
case("rotary_interleaved", [N("RotaryEmbedding", ["x", "p", "c", "s"], ["y"], domain="com.microsoft", interleaved=1, num_heads=2, rotary_embedding_dim=0)], {"x": f32(2, 3, 16), "p": pid}, ["y"], inits={"c": cos_c, "s": sin_c}, extra_opsets={"com.microsoft": 1})
case("rotary_4d", [N("RotaryEmbedding", ["x", "p", "c", "s"], ["y"], domain="com.microsoft", interleaved=0)], {"x": f32(2, 2, 3, 8), "p": pid}, ["y"], inits={"c": cos_c, "s": sin_c}, extra_opsets={"com.microsoft": 1})
case("rotary_partial", [N("RotaryEmbedding", ["x", "p", "c", "s"], ["y"], domain="com.microsoft", interleaved=0, num_heads=2, rotary_embedding_dim=4)], {"x": f32(2, 3, 16), "p": pid}, ["y"], inits={"c": cos_c[:, :2].copy(), "s": sin_c[:, :2].copy()}, extra_opsets={"com.microsoft": 1})
# grouped query attention: 4 query heads, 2 key/value heads, head size 8; a prompt of 3 tokens, then one token with the cache
gq = dict(num_heads=4, kv_num_heads=2, scale=0.0, local_window_size=-1, softcap=0.0, do_rotary=0, rotary_interleaved=0)
q = f32(1, 3, 32); k = f32(1, 3, 16); v = f32(1, 3, 16)
case("gqa_prompt", [N("GroupQueryAttention", ["q", "k", "v", "pk", "pv", "sl", "tl"], ["o", "ok", "ov"], domain="com.microsoft", **gq)],
     {"q": q, "k": k, "v": v, "pk": np.zeros((1, 2, 0, 8), np.float32), "pv": np.zeros((1, 2, 0, 8), np.float32), "sl": np.array([2], np.int32), "tl": np.array(3, np.int32)}, ["o", "ok", "ov"],
     dims={"pk": [1, 2, "past", 8], "pv": [1, 2, "past", 8]}, extra_opsets={"com.microsoft": 1})
case("gqa_decode", [N("GroupQueryAttention", ["q", "k", "v", "pk", "pv", "sl", "tl"], ["o", "ok", "ov"], domain="com.microsoft", **gq)],
     {"q": f32(1, 1, 32), "k": f32(1, 1, 16), "v": f32(1, 1, 16), "pk": f32(1, 2, 5, 8), "pv": f32(1, 2, 5, 8), "sl": np.array([5], np.int32), "tl": np.array(6, np.int32)}, ["o", "ok", "ov"],
     dims={"pk": [1, 2, "past", 8], "pv": [1, 2, "past", 8]}, extra_opsets={"com.microsoft": 1})
case("gqa_batch2", [N("GroupQueryAttention", ["q", "k", "v", "pk", "pv", "sl", "tl"], ["o", "ok", "ov"], domain="com.microsoft", **{**gq, "softcap": 5.0})],
     {"q": f32(2, 1, 32), "k": f32(2, 1, 16), "v": f32(2, 1, 16), "pk": f32(2, 2, 3, 8), "pv": f32(2, 2, 3, 8), "sl": np.array([3, 3], np.int32), "tl": np.array(4, np.int32)}, ["o", "ok", "ov"],
     dims={"pk": ["b", 2, "past", 8], "pv": ["b", 2, "past", 8], "q": ["b", "s", 32], "k": ["b", "s", 16], "v": ["b", "s", 16]}, extra_opsets={"com.microsoft": 1})
# opaque: no primitive for these; onnxruntime runs them as they are (floor and gather_elements were opaque before they were mapped)
case("floor", [N("Floor", ["a"], ["c"])], {"a": f32(2, 3, lo=-3, hi=3)}, ["c"])
case("conv", [N("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])], {"x": f32(1, 2, 5, 5)}, ["y"], inits={"w": f32(3, 2, 3, 3)})
case("gather_elements", [N("GatherElements", ["a", "i"], ["c"], axis=1)], {"a": f32(2, 4), "i": np.array([[0, 3, 1], [2, 2, 0]], np.int64)}, ["c"])
# a small network: embedding, attention-ish block, residual, softmax
case("net", [N("Gather", ["emb", "ids"], ["e"], axis=0), N("MatMul", ["e", "w1"], ["h"]), N("Relu", ["h"], ["r"]), N("MatMul", ["r", "w2"], ["l"]), N("Softmax", ["l"], ["p"], axis=-1),
             N("ReduceSum", ["p", "ax"], ["t"], keepdims=0)],
     {"ids": np.array([[1, 3, 5], [0, 2, 4]], np.int64)}, ["p", "t"], inits={"emb": f32(8, 6), "w1": f32(6, 10), "w2": f32(10, 5), "ax": np.array([1], np.int64)})
# weights stored in other ways: a large raw tensor (mapped from the file where aligned), a file of external data, and the typed fields of TensorProto
case("big_weights", [N("MatMul", ["a", "w"], ["c"])], {"a": f32(3, 64)}, ["c"], inits={"w": f32(64, 64)})
case("external_data", [N("MatMul", ["a", "w"], ["h"]), N("Add", ["h", "b"], ["c"])], {"a": f32(2, 8)}, ["c"], inits={"w": f32(8, 32), "b": f32(32)}, external=True)
typed = {
    "wf": h.make_tensor("wf", T.FLOAT, [2, 2], [1.5, -2.0, 3.0, 0.25]),
    "wd": h.make_tensor("wd", T.DOUBLE, [2], [0.1, 0.2]),
    "wi": h.make_tensor("wi", T.INT64, [3], [10, -20, 30]),
    "w8": h.make_tensor("w8", T.INT8, [3], [-1, 2, -3]),
    "wb": h.make_tensor("wb", T.BOOL, [2, 2], [True, False, False, True]),
    "wh": h.make_tensor("wh", T.FLOAT16, [2], [1.5, -2.0]),
}
case("typed_data", [N("Mul", ["a", "wf"], ["c1"]), N("Cast", ["wd"], ["c2"], to=T.FLOAT), N("Cast", ["wi"], ["c3"], to=T.FLOAT), N("Cast", ["w8"], ["c4"], to=T.INT32),
                    N("Where", ["wb", "a", "wf"], ["c5"]), N("Cast", ["wh"], ["c6"], to=T.FLOAT)], {"a": f32(2, 2)}, ["c1", "c2", "c3", "c4", "c5", "c6"], inits=typed)
# mapped to primitives or named operations (added after the cases above so that their inputs stay the same)
case("atan", [N("Atan", ["a"], ["c"])], {"a": f32(2, 3)}, ["c"])
case("einsum", [N("Einsum", ["a", "b"], ["c"], equation="ij,jk->ik")], {"a": f32(2, 3), "b": f32(3, 4)}, ["c"])
ux = f32(2, 3, lo=-3, hi=3)
for op, arr, attrs in [("Ceil", ux, {}), ("Round", np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 0.4, -0.6], np.float32), {}), ("Softplus", ux, {}), ("Softsign", ux, {}),
                       ("Elu", ux, {"alpha": 0.7}), ("Selu", ux, {}), ("Celu", ux, {"alpha": 1.3}), ("HardSigmoid", ux, {"alpha": 0.3, "beta": 0.4}), ("HardSwish", ux, {}),
                       ("Mish", ux, {}), ("ThresholdedRelu", ux, {"alpha": 0.5}), ("Tan", f32(2, 3, lo=-1.2, hi=1.2), {}), ("Sinh", ux, {}), ("Cosh", ux, {}),
                       ("Asinh", ux, {}), ("Acosh", f32(2, 3, lo=1.0, hi=4.0), {}), ("Atanh", f32(2, 3, lo=-0.9, hi=0.9), {})]:
    case("un_" + op.lower(), [N(op, ["a"], ["c"], **attrs)], {"a": arr}, ["c"], opset=22 if op == "Mish" else 21)
case("isinf", [N("Div", ["a", "b"], ["d"]), N("IsInf", ["d"], ["c"]), N("IsInf", ["d"], ["p"], detect_negative=0)], {"a": np.array([1, -1, 0, 2], np.float32), "b": np.array([0, 0, 1, 1], np.float32)}, ["c", "p"])
case("swish", [N("Swish", ["a"], ["c"], alpha=1.5)], {"a": ux}, ["c"], opset=24)
case("prelu", [N("PRelu", ["a", "s"], ["c"])], {"a": f32(2, 3, 4)}, ["c"], inits={"s": f32(4)})
case("trilu", [N("Trilu", ["a", "k"], ["u"], upper=1), N("Trilu", ["a"], ["l"], upper=0)], {"a": f32(2, 4, 5)}, ["u", "l"], inits={"k": np.int64(1)})
case("cumsum", [N("CumSum", ["a", "ax"], ["c"]), N("CumSum", ["a", "ax"], ["d"], exclusive=1, reverse=1)], {"a": f32(2, 5)}, ["c", "d"], inits={"ax": np.int64(1)})
case("hardmax", [N("Hardmax", ["a"], ["c"], axis=-1)], {"a": f32(3, 5)}, ["c"])
case("topk", [N("TopK", ["a", "k"], ["v", "i"], axis=-1, largest=1), N("TopK", ["a", "k"], ["w", "j"], axis=0, largest=0)], {"a": f32(4, 6)}, ["v", "i", "w", "j"], inits={"k": np.array([3], np.int64)})
case("scatter_nd", [N("ScatterND", ["a", "i", "u"], ["c"])], {"a": f32(5, 3), "i": np.array([[4], [1]], np.int64), "u": f32(2, 3)}, ["c"])
case("dequantize_linear", [N("DequantizeLinear", ["q", "s", "z"], ["a"]), N("DequantizeLinear", ["q", "sc", "zc"], ["b"], axis=1)], {"q": rng.integers(0, 256, size=(2, 4)).astype(np.uint8)}, ["a", "b"],
     inits={"s": np.float32(0.05), "z": np.uint8(128), "sc": f32(4, lo=0.01, hi=0.1), "zc": np.array([0, 10, 128, 255], np.uint8)})
case("dequantize_blocked", [N("DequantizeLinear", ["q", "s"], ["a"], axis=1, block_size=4)], {"q": rng.integers(-128, 128, size=(2, 8)).astype(np.int8)}, ["a"], inits={"s": f32(2, 2, lo=0.01, hi=0.1)})
case("quantize_linear", [N("QuantizeLinear", ["a", "s", "z"], ["q"])], {"a": f32(3, 4)}, ["q"], inits={"s": np.float32(0.02), "z": np.uint8(100)})
case("rms_normalization", [N("RMSNormalization", ["x", "g"], ["y"], axis=-1, epsilon=1e-5)], {"x": lx}, ["y"], inits={"g": f32(8)}, opset=23)
case("fast_gelu", [N("FastGelu", ["a", "b"], ["c"], domain="com.microsoft")], {"a": f32(2, 3, 8)}, ["c"], inits={"b": f32(8)}, extra_opsets={"com.microsoft": 1})
case("bias_gelu", [N("BiasGelu", ["a", "b"], ["c"], domain="com.microsoft")], {"a": f32(2, 3, 8)}, ["c"], inits={"b": f32(8)}, extra_opsets={"com.microsoft": 1})
case("ms_gelu", [N("Gelu", ["a"], ["c"], domain="com.microsoft")], {"a": f32(2, 3, 8)}, ["c"], extra_opsets={"com.microsoft": 1})
# MatMulNBits: K 32, N 6, blocks of 16; packed zero points (the named operation), none (8 implied), and 8 bits (the dequantised weight)
def nbits(bits, zp):
    K, Nn, bs = 32, 6, 16
    nb = K // bs
    per = 8 // bits
    codes = rng.integers(0, 2 ** bits, size=(Nn, nb, bs)).astype(np.uint8)
    packed = np.zeros((Nn, nb, bs // per), np.uint8)
    for j in range(per):
        packed |= codes[:, :, j::per] << (bits * j)
    inits = {"w": packed, "s": f32(Nn * nb, lo=0.01, hi=0.1), "bias": f32(Nn)}
    ins = ["a", "w", "s"]
    if zp:
        z = rng.integers(0, 2 ** bits, size=(Nn, nb)).astype(np.uint8)
        zpk = np.zeros((Nn, (nb * bits + 7) // 8), np.uint8)
        for c in range(nb):
            zpk[:, c * bits // 8] |= z[:, c] << ((c * bits) % 8)
        inits["z"] = zpk
        ins.append("z")
    else:
        ins.append("")
    ins += ["", "bias"]
    return N("MatMulNBits", ins, ["c"], domain="com.microsoft", K=K, N=Nn, bits=bits, block_size=bs), inits
for bits, zp in [(4, True), (4, False), (8, True)]:
    node, ini = nbits(bits, zp)
    case(f"matmul_nbits_{bits}{'_zp' if zp else ''}", [node], {"a": f32(3, 32)}, ["c"], inits=ini, extra_opsets={"com.microsoft": 1})
# regression: a dimension unsqueezed by Reshape (as exporters, and libskein's writer, write it) stayed a computed tensor, so the -1 of the shape it was concatenated with became a dimension
case("dynamic_reshape_by_reshape", [N("Shape", ["a"], ["s"]), N("Gather", ["s", "i0"], ["b"], axis=0), N("Reshape", ["b", "one"], ["b1"]), N("Concat", ["b1", "m1"], ["ns"], axis=0), N("Reshape", ["a", "ns"], ["c"])],
     {"a": f32(3, 2, 4)}, ["c"], dims={"a": ["batch", 2, 4]}, inits={"i0": np.array(0, np.int64), "one": np.array([1], np.int64), "m1": np.array([-1], np.int64)})
# control flow: If as cond, Loop as while_loop (libskein drives them where the backend does not compile them); a Loop with scan outputs (a constant trip count) as scan
vi = h.make_tensor_value_info
then_g = h.make_graph([N("Mul", ["a", "two"], ["t"])], "then", [], [vi("t", T.FLOAT, [3])], initializer=[nh.from_array(np.array(2.0, np.float32), "two")])
else_g = h.make_graph([N("Sin", ["a"], ["e"])], "else", [], [vi("e", T.FLOAT, [3])])
for nm_, arr in (("if_then", f32(3, lo=0.1, hi=1.0)), ("if_else", f32(3, lo=-1.0, hi=-0.1))):
    case(nm_, [N("ReduceSum", ["a"], ["s"], keepdims=0), N("Greater", ["s", "zero"], ["p"]), N("If", ["p"], ["c"], then_branch=then_g, else_branch=else_g)], {"a": arr}, ["c"],
         inits={"zero": np.array(0.0, np.float32)})
newton = h.make_graph([N("Div", ["a", "x"], ["q"]), N("Add", ["x", "q"], ["s"]), N("Mul", ["s", "half"], ["x2"]), N("Mul", ["x2", "x2"], ["sq"]), N("Sub", ["sq", "a"], ["d"]),
                       N("Abs", ["d"], ["ad"]), N("ReduceMax", ["ad"], ["m"], keepdims=0), N("Greater", ["m", "eps"], ["c2"])], "body",
                      [vi("i", T.INT64, []), vi("c", T.BOOL, []), vi("x", T.FLOAT, [4])], [vi("c2", T.BOOL, []), vi("x2", T.FLOAT, [4])],
                      initializer=[nh.from_array(np.array(0.5, np.float32), "half"), nh.from_array(np.array(1e-5, np.float32), "eps")])
case("loop_newton", [N("Loop", ["M", "cond", "a"], ["r"], body=newton)], {"a": f32(4, lo=1.0, hi=9.0)}, ["r"], inits={"M": np.array(50, np.int64), "cond": np.array(True)})
count = h.make_graph([N("Mul", ["s", "k"], ["s1"]), N("Cast", ["i"], ["fi"], to=T.FLOAT), N("Add", ["s1", "fi"], ["s2"]), N("Identity", ["c"], ["c2"])], "body",
                     [vi("i", T.INT64, []), vi("c", T.BOOL, []), vi("s", T.FLOAT, [2])], [vi("c2", T.BOOL, []), vi("s2", T.FLOAT, [2])], initializer=[nh.from_array(np.array(1.5, np.float32), "k")])
case("loop_count", [N("Loop", ["n", "", "s0"], ["r"], body=count)], {"n": np.array(5, np.int64), "s0": f32(2)}, ["r"])
scan = h.make_graph([N("Add", ["s", "one"], ["s2"]), N("Identity", ["c"], ["c2"]), N("Identity", ["s2"], ["y"])], "body",
                    [vi("i", T.INT64, []), vi("c", T.BOOL, []), vi("s", T.FLOAT, [2])], [vi("c2", T.BOOL, []), vi("s2", T.FLOAT, [2]), vi("y", T.FLOAT, [2])],
                    initializer=[nh.from_array(np.array(1.0, np.float32), "one")])
case("loop_scan_outputs", [N("Loop", ["M", "", "s0"], ["r", "ys"], body=scan)], {"s0": f32(2)}, ["r", "ys"], inits={"M": np.array(3, np.int64)})
# round 38: convolutions and pools (im2col), Einsum (products), Asin/Acos; Det has no mapping: an opaque node
case("conv_group", [N("Conv", ["x", "w", "b"], ["y"], group=2, strides=[2, 1], auto_pad="SAME_UPPER")], {"x": f32(2, 4, 7, 6)}, ["y"], inits={"w": f32(6, 2, 3, 2), "b": f32(6)})
case("conv1d", [N("Conv", ["x", "w"], ["y"], strides=[2], dilations=[2], pads=[2, 1])], {"x": f32(1, 3, 9)}, ["y"], inits={"w": f32(4, 3, 3)})
case("maxpool", [N("MaxPool", ["x"], ["y"], kernel_shape=[3, 2], strides=[2, 2], pads=[1, 0, 1, 1])], {"x": f32(1, 2, 6, 5)}, ["y"])
case("averagepool", [N("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]), N("AveragePool", ["x"], ["z"], kernel_shape=[2, 3], strides=[2, 1], pads=[0, 1, 0, 1], count_include_pad=1)],
     {"x": f32(1, 3, 5, 6)}, ["y", "z"])
case("global_pools", [N("GlobalAveragePool", ["x"], ["y"]), N("GlobalMaxPool", ["x"], ["z"])], {"x": f32(2, 3, 4, 5)}, ["y", "z"])
case("einsum_more", [N("Einsum", ["a", "b"], ["c"], equation="bij,bjk->bik"), N("Einsum", ["a", "a"], ["d"], equation="bij,bkj"), N("Einsum", ["a"], ["e"], equation="bij->jb"),
                     N("Einsum", ["a", "b"], ["f"], equation="...ij,...jk->...ik")], {"a": f32(2, 3, 4), "b": f32(2, 4, 5)}, ["c", "d", "e", "f"], opset=21)
case("maxpool_indices", [N("MaxPool", ["x"], ["y", "i"], kernel_shape=[3, 2], strides=[2, 2], pads=[1, 0, 1, 1]),
                         N("MaxPool", ["x"], ["z", "j"], kernel_shape=[2, 2], storage_order=1)], {"x": f32(2, 2, 6, 5)}, ["y", "i", "z", "j"])
case("pool_ceil", [N("MaxPool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1),
                   N("AveragePool", ["x"], ["z"], kernel_shape=[3, 2], strides=[2, 2], pads=[1, 0, 1, 0], ceil_mode=1),
                   N("AveragePool", ["x"], ["w"], kernel_shape=[3, 2], strides=[2, 2], pads=[1, 0, 1, 0], ceil_mode=1, count_include_pad=1)],
     {"x": f32(1, 2, 6, 7)}, ["y", "z", "w"])
case("einsum_diagonal", [N("Einsum", ["a"], ["c"], equation="ii->i"), N("Einsum", ["a"], ["d"], equation="ii"), N("Einsum", ["b", "a"], ["e"], equation="bjj,jk->bk")],
     {"a": f32(4, 4), "b": f32(2, 4, 4)}, ["c", "d", "e"])
case("asin_acos", [N("Asin", ["a"], ["c"]), N("Acos", ["a"], ["d"])], {"a": f32(2, 5, lo=-0.99, hi=0.99)}, ["c", "d"])
case("opaque_det", [N("Det", ["a"], ["c"])], {"a": f32(2, 3, 3)}, ["c"], opaque=True)
# (2026-11-30, the compatibility survey: tools/compat) operators that exported models need
case("gather_nd", [N("GatherND", ["a", "i"], ["c"]), N("GatherND", ["a", "j"], ["d"]), N("GatherND", ["a", "k"], ["e"], batch_dims=1)],
     {"a": f32(3, 4, 2), "i": np.array([[0, 1], [2, -1]], np.int64), "j": np.array([[[1]], [[2]]], np.int64), "k": np.array([[1], [3], [0]], np.int64)}, ["c", "d", "e"])
case("onehot", [N("OneHot", ["i", "n", "v"], ["c"]), N("OneHot", ["i", "n", "v"], ["d"], axis=0)], {"i": np.array([[0, 3], [-1, 2]], np.int64)}, ["c", "d"],
     inits={"n": np.array(4, np.int64), "v": np.array([0.5, 2.0], np.float32)})
case("pad_negative", [N("Pad", ["a", "p"], ["c"])], {"a": f32(2, 5, 3)}, ["c"], inits={"p": np.array([0, 1, 0, 0, -1, 0], np.int64)})
for mode in ["reflect", "edge", "wrap"]:
    case("pad_" + mode, [N("Pad", ["a", "p"], ["c"], mode=mode)], {"a": f32(2, 4, 3)}, ["c"], inits={"p": np.array([0, 2, 1, 0, 3, 2], np.int64)})
case("scatter_elements", [N("ScatterElements", ["a", "i", "u"], ["c"], axis=1), N("ScatterElements", ["a", "j", "w"], ["d"], axis=0, reduction="add"),
                          N("ScatterElements", ["a", "j", "w"], ["e"], axis=0, reduction="max"), N("ScatterElements", ["a", "j", "w"], ["f"], axis=0, reduction="min")],
     {"a": f32(3, 4), "i": np.array([[3, 0], [1, -2], [0, 2]], np.int64), "u": f32(3, 2), "j": np.array([[2, 0, 1, 2], [2, 1, 1, 0]], np.int64), "w": f32(2, 4)},
     ["c", "d", "e", "f"], opset=18)
case("group_norm", [N("GroupNormalization", ["x", "s", "b"], ["y"], num_groups=2, epsilon=1e-3)], {"x": f32(2, 4, 3, 2)}, ["y"], inits={"s": f32(4), "b": f32(4)}, opset=21)
case("group_norm_18", [N("GroupNormalization", ["x", "s", "b"], ["y"], num_groups=2)], {"x": f32(2, 4, 5)}, ["y"], inits={"s": f32(2), "b": f32(2)}, opset=18)
case("conv_groups", [N("Conv", ["x", "w"], ["y"], group=2, pads=[1, 1]), N("Conv", ["x", "d"], ["z"], group=4, pads=[2, 0], strides=[2], dilations=[2])],
     {"x": f32(2, 4, 7)}, ["y", "z"], inits={"w": f32(6, 2, 3), "d": f32(4, 1, 3)})
case("conv_depthwise_many", [N("Conv", ["x", "w", "b"], ["y"], group=80, pads=[3, 0])], {"x": f32(1, 80, 6)}, ["y"], inits={"w": f32(80, 1, 4), "b": f32(80)})
case("conv_dynamic_length", [N("Conv", ["x", "w"], ["y"], group=3, pads=[2, 0]), N("Conv", ["x", "v"], ["z"], strides=[2], pads=[1, 1])], {"x": f32(1, 3, 9)}, ["y", "z"],
     inits={"w": f32(3, 1, 3), "v": f32(2, 3, 3)}, dims={"x": [1, 3, "t"]})
case("conv_transpose", [N("ConvTranspose", ["x", "w", "b"], ["y"], strides=[2], pads=[1, 0], output_padding=[1]),
                        N("ConvTranspose", ["z", "v"], ["u"], strides=[2, 1], dilations=[1, 2], group=2, pads=[0, 1, 1, 0])],
     {"x": f32(2, 3, 5), "z": f32(1, 4, 3, 4)}, ["y", "u"], inits={"w": f32(3, 2, 4), "b": f32(2), "v": f32(4, 3, 2, 3)})
case("pad_dynamic", [N("Shape", ["x"], ["s"], start=1, end=2), N("Mod", ["s", "four"], ["r"]), N("Sub", ["four", "r"], ["q"]), N("Mod", ["q", "four"], ["w"]),
                     N("Concat", ["z2", "w", "z1"], ["p"], axis=0), N("Pad", ["x", "p"], ["y"])],
     {"x": f32(2, 5)}, ["y"], inits={"four": np.array([4], np.int64), "z2": np.array([0, 0], np.int64), "z1": np.array([0], np.int64)}, dims={"x": [2, "t"]})
case("concat_many", [N("Concat", ["x"] * 70, ["y"], axis=1)], {"x": f32(2, 3)}, ["y"])
case("scatter_nd_empty", [N("ScatterND", ["a", "i", "u"], ["c"])], {"a": f32(4, 3), "i": np.zeros((0, 1), np.int64), "u": np.zeros((0, 3), np.float32)}, ["c"],
     dims={"i": ["n", 1], "u": ["n", 3]})   # (no rows, a count of unknown size: set_rows' decomposition reduced over an empty axis)
case("instance_norm", [N("InstanceNormalization", ["x", "s", "b"], ["y"], epsilon=1e-4)], {"x": f32(2, 3, 5)}, ["y"], inits={"s": f32(3), "b": f32(3)})
case("einsum_dynamic", [N("Einsum", ["a", "b"], ["c"], equation="bhld,bhsd->bhls"), N("Einsum", ["a", "w"], ["e"], equation="bhld,de->blhe")],
     {"a": f32(1, 2, 5, 3), "b": f32(1, 2, 4, 3)}, ["c", "e"], inits={"w": f32(3, 2)}, dims={"a": [1, 2, "t", 3], "b": [1, 2, "s", 3]})
case("resize", [N("Resize", ["x", "", "s"], ["a"], mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
                N("Resize", ["x", "", "", "z"], ["b"], mode="linear"),
                N("Resize", ["x", "", "", "z"], ["c"], mode="linear", coordinate_transformation_mode="align_corners"),
                N("Resize", ["x", "", "", "y"], ["d"], mode="linear", coordinate_transformation_mode="pytorch_half_pixel"),
                N("Resize", ["x", "", "", "z"], ["e"], mode="nearest")],
     {"x": f32(1, 2, 3, 4)}, ["a", "b", "c", "d", "e"],
     inits={"s": np.array([1, 1, 2, 2], np.float32), "z": np.array([1, 2, 5, 7], np.int64), "y": np.array([1, 2, 2, 1], np.int64)}, opset=19)
case("norm_dynamic_length", [N("InstanceNormalization", ["x", "s", "b"], ["y"]), N("GroupNormalization", ["x", "s", "b"], ["z"], num_groups=1)],
     {"x": f32(2, 3, 5)}, ["y", "z"], inits={"s": f32(3), "b": f32(3)}, dims={"x": [2, 3, "t"]}, opset=21)
case("pad_dynamic_negative", [N("Shape", ["x"], ["s"], start=1, end=2), N("Mod", ["s", "three"], ["r"]), N("Neg", ["r"], ["w"]),
                              N("Concat", ["head", "w"], ["p"], axis=0), N("Pad", ["x", "p"], ["y"])],
     {"x": f32(2, 5)}, ["y"], inits={"three": np.array([3], np.int64), "head": np.array([0, 1, 0], np.int64)}, dims={"x": [2, "t"]})
json.dump(cases, open(os.path.join(out, "index.json"), "w"))
print(len(cases), "cases")
