# SPDX-License-Identifier: MIT OR Apache-2.0
"""Small synthetic quantised safetensors checkpoints and their reference dequantisations, for bindings/php/tests/formats.

Made with the reference libraries where they exist (CPU only): vLLM's AWQ/GPTQ packers (quant_utils.awq_pack, gptq_pack, pack_cols) and
quantize_weights, compressed-tensors' compressors (pack-quantized, int-quantized, float-quantized, nvfp4- and mxfp4-pack-quantized) and their
decompress(), transformers' gpt-oss MXFP4 conversion (convert_moe_packed_tensors). FP8 with block scales, ModelOpt NVFP4 and MLX are written by hand
from their documented formulas (no reference library installed: DeepSeek's weight_scale_inv, ModelOpt's weight * weight_scale * weight_scale_2,
MLX's codes * scales + biases, little-endian codes in uint32).

Each case: <out>/<case>/model.safetensors, config.json (the quantization_config), ref.npy (the dequantised weight as Float64, by the library or the
formula, from the stored codes and scales: the exact values) and, where the library computes in a narrower dtype, lib.npy (its own result).
usage: CUDA_VISIBLE_DEVICES= python make_fixtures.py <out dir>   (the vLLM / transformers / compressed-tensors venv)"""
import json, os, sys
import numpy as np
import torch
from safetensors.torch import save_file

torch.manual_seed(0)
out = sys.argv[1]


def case(name, tensors, config, ref, lib=None, extra=None):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    if extra:
        tensors.update(extra)
    save_file(tensors, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    np.save(os.path.join(d, "ref.npy"), np.asarray(ref, dtype=np.float64))
    if lib is not None:
        np.save(os.path.join(d, "lib.npy"), lib.to(torch.float32).numpy())


N, K = 64, 128   # out, in
bias = {"model.layers.0.mlp.bias": torch.randn(N, dtype=torch.float16)}   # a dense tensor next to the layout's parts

# ---- AWQ (vLLM's awq_pack: AutoAWQ's interleaved order) and GPTQ (gptq_pack along the rows, zeros pack_cols, stored minus one) ----
from vllm.model_executor.layers.quantization.utils.quant_utils import awq_pack, gptq_pack, pack_cols, quantize_weights
from vllm.scalar_type import scalar_types

for g in (32, 128, 16):
    w = torch.randn(K, N, dtype=torch.float16)
    w_ref, q, s, zp, *_ = quantize_weights(w, scalar_types.uint4, g, zero_points=True)
    ref = (q.double() - zp.double().repeat_interleave(g, 0)) * s.double().repeat_interleave(g, 0)   # [K, N]
    p = "model.layers.0.mlp.down_proj"
    case(f"awq_g{g}", {p + ".qweight": awq_pack(q, 4, K, N), p + ".qzeros": awq_pack(zp, 4, K // g, N), p + ".scales": s},
         {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": g, "zero_point": True, "version": "gemm"}}, ref.T.numpy(), w_ref.T, bias)

def gptq(name, bits, g, sym, act_order=False):
    w = torch.randn(K, N, dtype=torch.float16)
    qt = (scalar_types.uint4b8 if bits == 4 else scalar_types.uint8b128) if sym else (scalar_types.uint4 if bits == 4 else scalar_types.uint8)
    perm = torch.randperm(K) if act_order else torch.arange(K)
    w_ref, q, s, zp, *_ = quantize_weights(w[perm], qt, g, zero_points=not sym)   # quantised in the permuted (activation) order
    inv = torch.argsort(perm)
    q, w_ref = q[inv], w_ref[inv]   # back to the column order of the weight; the group of row i is g_idx[i]
    g_idx = (torch.arange(K) // g)[inv].to(torch.int32)
    if sym:
        zp = torch.full((K // g, N), 1 << (bits - 1), dtype=torch.int32)
    ref = (q.double() - zp.double()[g_idx.long()]) * s.double()[g_idx.long()]
    p = "model.layers.0.self_attn.q_proj"
    t = {p + ".qweight": gptq_pack(q, bits, K, N), p + ".qzeros": pack_cols(zp - 1, bits, K // g, N), p + ".scales": s}
    if act_order or name.endswith("gidx"):
        t[p + ".g_idx"] = g_idx
    case(name, t, {"quantization_config": {"quant_method": "gptq", "bits": bits, "group_size": g, "sym": sym, "desc_act": act_order}}, ref.T.numpy(), w_ref.T, bias)

gptq("gptq_sym", 4, 32, True)
gptq("gptq_asym", 4, 64, False)
gptq("gptq_gidx", 4, 32, True)
gptq("gptq_actorder", 4, 32, False, act_order=True)
gptq("gptq_8bit", 8, 32, True)

# ---- compressed-tensors ----
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from compressed_tensors.compressors.naive_quantized.base import NaiveQuantizationCompressor
from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
from compressed_tensors.compressors.nvfp4.helpers import unpack_fp4_from_uint8
from compressed_tensors.compressors.mxfp4.base import MXFP4PackedCompressor

def ct_config(fmt, args):
    return {"quantization_config": {"quant_method": "compressed-tensors", "format": fmt,
            "config_groups": {"group_0": {"targets": ["Linear"], "weights": args}}}}

def ct_int(name, bits, gs, sym, fmt="pack-quantized"):
    w = torch.randn(N, K, dtype=torch.bfloat16)
    G = K // gs if gs else 1
    wg = w.float().reshape(N, G, -1)
    qmax, qmin = (1 << (bits - 1)) - 1, -(1 << (bits - 1))
    if sym:
        s = (wg.abs().amax(-1) / qmax).to(torch.bfloat16)
        zp = None
    else:
        lo, hi = wg.amin(-1), wg.amax(-1)
        s = ((hi - lo) / (qmax - qmin)).to(torch.bfloat16)
        zp = (qmin - torch.round(lo / s.float())).clamp(qmin, qmax).to(torch.int8)
    args = QuantizationArgs(num_bits=bits, type="int", symmetric=sym, strategy="group" if gs else "channel", group_size=gs)
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    sd = {"weight": w, "weight_scale": s}
    if zp is not None:
        sd["weight_zero_point"] = zp
    comp = PackedQuantizationCompressor if fmt == "pack-quantized" else NaiveQuantizationCompressor
    c = comp.compress(sd, scheme)
    lib = comp.decompress(c, scheme)["weight"]
    if fmt == "pack-quantized":
        codes = unpack_from_int32(c["weight_packed"], bits, torch.Size([N, K])).double()
    else:
        codes = c["weight"].double()
    z = zp.double() if zp is not None else torch.zeros(N, G, dtype=torch.float64)
    ref = (codes - z.repeat_interleave(K // G, 1)) * s.double().repeat_interleave(K // G, 1)
    p = "model.layers.0.mlp.gate_proj"
    case(name, {p + "." + k: v for k, v in c.items()}, ct_config(fmt, args.model_dump(mode="json")), ref.numpy(), lib, bias)

ct_int("ct_int4_sym", 4, 32, True)
ct_int("ct_int4_asym", 4, 64, False)
ct_int("ct_int8_channel", 8, None, True, fmt="int-quantized")

def ct_fp4(name, mx):
    w = torch.randn(N, K, dtype=torch.bfloat16)
    gs = 32 if mx else 16
    amax = w.float().reshape(N, K // gs, gs).abs().amax(-1)
    if mx:
        s = 2.0 ** torch.ceil(torch.log2(amax / 6.0))   # powers of two
        gsc = None
        args = QuantizationArgs(num_bits=4, type="float", symmetric=True, strategy="group", group_size=32, scale_dtype=torch.uint8)
        comp = MXFP4PackedCompressor
    else:
        gsc = torch.tensor([448.0 * 6.0 / w.float().abs().max()], dtype=torch.float32)
        s = (amax / 6.0 * gsc).to(torch.float8_e4m3fn).float()   # the e4m3 scales, in the global scale's units
        args = QuantizationArgs(num_bits=4, type="float", symmetric=True, strategy="tensor_group", group_size=16)
        comp = NVFP4PackedCompressor
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    sd = {"weight": w, "weight_scale": s.to(torch.bfloat16) if mx else s}
    if gsc is not None:
        sd["weight_global_scale"] = gsc
    c = comp.compress(sd, scheme)
    lib = comp.decompress(dict(c), scheme)["weight"]
    codes = unpack_fp4_from_uint8(c["weight_packed"], N, K, dtype=torch.float32).double()
    sc = c["weight_scale"]
    sc = (2.0 ** (sc.double() - 127)) if mx else sc.double()
    if gsc is not None:
        sc = sc / gsc.double()
    ref = codes * sc.repeat_interleave(gs, 1)
    p = "model.layers.0.mlp.up_proj"
    case(name, {p + "." + k: v for k, v in c.items()}, ct_config("mxfp4-pack-quantized" if mx else "nvfp4-pack-quantized", args.model_dump(mode="json")), ref.numpy(), lib, bias)

ct_fp4("ct_nvfp4", False)
ct_fp4("ct_mxfp4", True)

def ct_fp8(name, strategy):
    w = torch.randn(N, K, dtype=torch.bfloat16)
    if strategy == "channel":
        s = (w.float().abs().amax(1, keepdim=True) / 448.0)
    elif strategy == "block":
        s = (w.float().reshape(N // 32, 32, K // 64, 64).abs().amax((1, 3)) / 448.0)
    else:
        s = (w.float().abs().amax() / 448.0).reshape(1)
    s = s.to(torch.bfloat16)
    args = QuantizationArgs(num_bits=8, type="float", symmetric=True, strategy=strategy, block_structure=[32, 64] if strategy == "block" else None)
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    c = NaiveQuantizationCompressor.compress({"weight": w, "weight_scale": s}, scheme)
    lib = NaiveQuantizationCompressor.decompress(dict(c), scheme)["weight"]
    sf = s.double()
    if strategy == "block":
        sf = sf.repeat_interleave(32, 0).repeat_interleave(64, 1)
    ref = c["weight"].double() * sf
    p = "model.layers.0.mlp.gate_proj"
    case(name, {p + "." + k: v for k, v in c.items()}, ct_config("float-quantized", args.model_dump(mode="json")), ref.numpy(), lib, bias)

ct_fp8("ct_fp8_channel", "channel")
ct_fp8("ct_fp8_tensor", "tensor")
ct_fp8("ct_fp8_block", "block")

# ---- FP8 with block scales (DeepSeek-V3 / Qwen3-FP8: weight_scale_inv per 128x128 block; dimensions not multiples of the block) ----
R, C = 200, 300
w8 = (torch.randn(R, C) * 100).to(torch.float8_e4m3fn)
sinv = torch.rand((R + 127) // 128, (C + 127) // 128) * 0.01 + 0.001
ref = w8.double() * sinv.double().repeat_interleave(128, 0)[:R].repeat_interleave(128, 1)[:, :C]
case("fp8_block", {"model.layers.0.mlp.down_proj.weight": w8, "model.layers.0.mlp.down_proj.weight_scale_inv": sinv},
     {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}}, ref.numpy(), None, bias)

# ---- MXFP4 as gpt-oss stores it (experts: blocks [E, R, G, 16], scales [E, R, G]); transformers' conversion is the reference ----
from transformers.integrations.mxfp4 import convert_moe_packed_tensors
E, R, G = 2, 48, 4
blocks = torch.randint(0, 256, (E, R, G, 16), dtype=torch.uint8)
scales = torch.randint(118, 132, (E, R, G), dtype=torch.uint8)
lib = convert_moe_packed_tensors(blocks, scales, dtype=torch.float32).transpose(1, 2)   # it gives [E, G*32, R] (the model's layout): back to [E, R, G*32]
case("mxfp4_gptoss", {"model.layers.0.mlp.experts.gate_up_proj_blocks": blocks, "model.layers.0.mlp.experts.gate_up_proj_scales": scales},
     {"quantization_config": {"quant_method": "mxfp4"}}, lib.double().numpy(), None, bias)

# ---- NVFP4 as ModelOpt stores it (weight uint8 [out, in/2], weight_scale e4m3 [out, in/16], weight_scale_2 float32) ----
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import break_fp4_bytes
packed = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
ws = (torch.rand(N, K // 16) * 2 + 0.05).to(torch.float8_e4m3fn)
ws2 = torch.tensor(0.0123, dtype=torch.float32)
ref = break_fp4_bytes(packed, torch.float32).double().reshape(N, K) * (ws.double() * ws2.double()).repeat_interleave(16, 1)
p = "model.layers.0.self_attn.o_proj"
case("nvfp4_modelopt", {p + ".weight": packed, p + ".weight_scale": ws, p + ".weight_scale_2": ws2, p + ".input_scale": torch.tensor(1.0)},
     {"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}}, ref.numpy(), None, bias)

# ---- MLX: uint32 words of codes, lowest bits first; value = code * scale + bias per group ----
def mlx(name, bits, gs, dt=torch.float16):
    codes = torch.randint(0, 1 << bits, (N, K), dtype=torch.int64)
    s = (torch.rand(N, K // gs) * 0.02 + 0.001).to(dt)
    b = (torch.randn(N, K // gs) * 0.1).to(dt)
    pf = 32 // bits
    words = torch.zeros(N, K // pf, dtype=torch.int64)
    for i in range(pf):
        words |= codes[:, i::pf] << (bits * i)
    words = words.to(torch.uint32)
    ref = codes.double() * s.double().repeat_interleave(gs, 1) + b.double().repeat_interleave(gs, 1)
    p = "model.layers.0.mlp.up_proj"
    case(name, {p + ".weight": words, p + ".scales": s, p + ".biases": b}, {"quantization": {"group_size": gs, "bits": bits}}, ref.numpy(), None, bias)

mlx("mlx_4bit", 4, 64)
mlx("mlx_4bit_bf16", 4, 32, torch.bfloat16)
mlx("mlx_8bit", 8, 64)
mlx("mlx_2bit", 2, 64)
print("written", out)
