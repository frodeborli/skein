// SPDX-License-Identifier: MIT OR Apache-2.0
/* The dtype table, element conversion and the DLPack mapping. Conversion is the one of ext-buffers (buffers_convert): every element
 * is decoded into a wide value (int64, uint64, double or a pair of doubles), converted to the class of the destination and encoded.
 * A loop with a switch per element: simple and exact, not fast. */
#include "dtype.h"
#include "codec.h"
#include "iq3s_grid.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

namespace sk {

const DTypeDesc dtypes[SK_DTYPE_COUNT] = {
	{ "Bool", "bool", K_BOOL, 8, 1, kDLBool },
	{ "Int2", "int2", K_INT, 2, 0, kDLInt },
	{ "Int4", "int4", K_INT, 4, 0, kDLInt },
	{ "Int8", "int8", K_INT, 8, 1, kDLInt },
	{ "Int16", "int16", K_INT, 16, 2, kDLInt },
	{ "Int32", "int32", K_INT, 32, 4, kDLInt },
	{ "Int64", "int64", K_INT, 64, 8, kDLInt },
	{ "UInt2", "uint2", K_UINT, 2, 0, kDLUInt },
	{ "UInt4", "uint4", K_UINT, 4, 0, kDLUInt },
	{ "UInt8", "uint8", K_UINT, 8, 1, kDLUInt },
	{ "UInt16", "uint16", K_UINT, 16, 2, kDLUInt },
	{ "UInt32", "uint32", K_UINT, 32, 4, kDLUInt },
	{ "UInt64", "uint64", K_UINT, 64, 8, kDLUInt },
	{ "Float16", "float16", K_FLOAT, 16, 2, kDLFloat },
	{ "Float32", "float32", K_FLOAT, 32, 4, kDLFloat },
	{ "Float64", "float64", K_FLOAT, 64, 8, kDLFloat },
	{ "BFloat16", "bfloat16", K_FLOAT, 16, 2, kDLBfloat },
	{ "Float8E3M4", "float8_e3m4", K_FLOAT, 8, 1, kDLFloat8_e3m4 },
	{ "Float8E4M3", "float8_e4m3", K_FLOAT, 8, 1, kDLFloat8_e4m3 },
	{ "Float8E4M3B11FNUZ", "float8_e4m3b11fnuz", K_FLOAT, 8, 1, kDLFloat8_e4m3b11fnuz },
	{ "Float8E4M3FN", "float8_e4m3fn", K_FLOAT, 8, 1, kDLFloat8_e4m3fn },
	{ "Float8E4M3FNUZ", "float8_e4m3fnuz", K_FLOAT, 8, 1, kDLFloat8_e4m3fnuz },
	{ "Float8E5M2", "float8_e5m2", K_FLOAT, 8, 1, kDLFloat8_e5m2 },
	{ "Float8E5M2FNUZ", "float8_e5m2fnuz", K_FLOAT, 8, 1, kDLFloat8_e5m2fnuz },
	{ "Float8E8M0FNU", "float8_e8m0fnu", K_FLOAT, 8, 1, kDLFloat8_e8m0fnu },
	{ "Float6E2M3FN", "float6_e2m3fn", K_FLOAT, 6, 0, kDLFloat6_e2m3fn },
	{ "Float6E3M2FN", "float6_e3m2fn", K_FLOAT, 6, 0, kDLFloat6_e3m2fn },
	{ "Float4E2M1FN", "float4_e2m1fn", K_FLOAT, 4, 0, kDLFloat4_e2m1fn },
	{ "Complex32", "complex32", K_COMPLEX, 32, 4, kDLComplex },
	{ "Complex64", "complex64", K_COMPLEX, 64, 8, kDLComplex },
	{ "Complex128", "complex128", K_COMPLEX, 128, 16, kDLComplex },
	{ "BComplex32", "bcomplex32", K_COMPLEX, 32, 4, kDLBcomplex },
	{ "Q4_0", "q4_0", K_FLOAT, 4, 0, SK_DLPACK_QUANT + 0, 32, 18 },
	{ "Q4_1", "q4_1", K_FLOAT, 4, 0, SK_DLPACK_QUANT + 1, 32, 20 },
	{ "Q5_0", "q5_0", K_FLOAT, 5, 0, SK_DLPACK_QUANT + 2, 32, 22 },
	{ "Q8_0", "q8_0", K_FLOAT, 8, 0, SK_DLPACK_QUANT + 3, 32, 34 },
	{ "Q4_K", "q4_k", K_FLOAT, 4, 0, SK_DLPACK_QUANT + 4, 256, 144 },
	{ "Q5_K", "q5_k", K_FLOAT, 5, 0, SK_DLPACK_QUANT + 5, 256, 176 },
	{ "Q6_K", "q6_k", K_FLOAT, 6, 0, SK_DLPACK_QUANT + 6, 256, 210 },
	{ "Q8_1", "q8_1", K_FLOAT, 8, 0, SK_DLPACK_QUANT + 7, 32, 36 },
	{ "MXFP4", "mxfp4", K_FLOAT, 4, 0, SK_DLPACK_QUANT + 8, 32, 17 },
	{ "NVFP4", "nvfp4", K_FLOAT, 4, 0, SK_DLPACK_QUANT + 9, 64, 36 },
	{ "Q2_0", "q2_0", K_FLOAT, 2, 0, SK_DLPACK_QUANT + 10, 64, 18 },
	{ "Q1_0", "q1_0", K_FLOAT, 1, 0, SK_DLPACK_QUANT + 11, 128, 18 },
	{ "IQ4_NL", "iq4_nl", K_FLOAT, 4, 0, SK_DLPACK_QUANT + 12, 32, 18 },
	{ "IQ4_XS", "iq4_xs", K_FLOAT, 4, 0, SK_DLPACK_QUANT + 13, 256, 136 },
	{ "IQ3_S", "iq3_s", K_FLOAT, 3, 0, SK_DLPACK_QUANT + 14, 256, 110 },
};

static const double E2M1[16] = { 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

/* the value of element i of a block-quantised row (base: the row's first block) as llama.cpp's to_float() gives it (dequantize_row_*):
 * the products of a nibble or byte with the Float16 scales are exact in Float32, so the one rounding is that of the sum, done here in
 * double and rounded to Float32 (as llama.cpp's fused or unfused arithmetic rounds it) */
static double quant_get(int dt, const uint8_t *base, int64_t i)
{
	const DTypeDesc &d = dtypes[dt];
	const uint8_t *b = base + (i / d.block) * d.block_bytes;
	int64_t j = i % d.block;
	auto h = [&](int o) { return buf_dec_FLOAT16((uint16_t)(b[o] | b[o + 1] << 8)); };

	switch (dt) {
	case SK_Q4_0: {   /* d, 16 bytes: element j < 16 the low nibble of byte j, j >= 16 the high nibble of byte j - 16; (q - 8) * d */
		int q = j < 16 ? (b[2 + j] & 15) : (b[2 + j - 16] >> 4);
		return (float)((q - 8) * h(0));
	}
	case SK_Q4_1: {   /* d, m, 16 bytes as Q4_0: q * d + m */
		int q = j < 16 ? (b[4 + j] & 15) : (b[4 + j - 16] >> 4);
		return (float)(q * h(0) + h(2));
	}
	case SK_Q5_0: {   /* d, the fifth bits (32 in a little-endian uint32), 16 bytes as Q4_0: (q - 16) * d */
		uint32_t qh = (uint32_t)b[2] | (uint32_t)b[3] << 8 | (uint32_t)b[4] << 16 | (uint32_t)b[5] << 24;
		int q = j < 16 ? ((b[6 + j] & 15) | (int)(((qh >> j) << 4) & 0x10)) : ((b[6 + j - 16] >> 4) | (int)((qh >> (j - 16 + 12)) & 0x10));
		return (float)((q - 16) * h(0));
	}
	case SK_Q8_0: return (float)((int8_t)b[2 + j] * h(0));   /* d, 32 int8: q * d */
	case SK_Q8_1: return (float)((int8_t)b[4 + j] * h(0));   /* d, s, 32 int8: q * d */
	case SK_MXFP4: {   /* e (E8M0), 16 bytes as Q4_0: e2m1(q) * 2^(e - 127) (ggml's dequantize_row_mxfp4) */
		int q = j < 16 ? (b[1 + j] & 15) : (b[1 + j - 16] >> 4);
		return (float)ldexp(E2M1[q], (int)b[0] - 127);
	}
	case SK_NVFP4: {   /* 4 unsigned E4M3 scales, 4 sub-blocks of 8 bytes (element w < 8 the low nibble of byte w): e2m1(q) * scale (ggml's dequantize_row_nvfp4) */
		int s = (int)(j / 16), w = (int)(j % 16), x = b[s];
		int q = w < 8 ? (b[4 + s * 8 + w] & 15) : (b[4 + s * 8 + w - 8] >> 4);
		int e = (x >> 3) & 15, m = x & 7;
		double sc = x == 0 || x == 0x7F ? 0 : e == 0 ? ldexp(m, -9) : ldexp(1 + m / 8.0, e - 7);
		return (float)(E2M1[q] * sc);
	}
	case SK_Q2_0: return (float)((((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1) * h(0));   /* d, 16 bytes of 2-bit q: (q - 1) * d */
	case SK_Q1_0: return (float)(((b[2 + j / 8] >> (j % 8)) & 1 ? 1 : -1) * h(0));      /* d, 16 bytes of bits: +d or -d */
	case SK_IQ4_NL: {   /* d, 16 bytes as Q4_0: kvalues_iq4nl[q] * d */
		static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
		int q = j < 16 ? (b[2 + j] & 15) : (b[2 + j - 16] >> 4);
		return (float)(kv[q] * h(0));
	}
	case SK_IQ4_XS: {   /* d, scales_h (16 bits), scales_l (4 bytes), 128 bytes: sub-block ib of 32 (low nibbles the first 16): (ls - 32) d kvalues[q], ls 6 bits */
		static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
		int ib = (int)(j / 32), r = (int)(j % 32);
		int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | ((((b[2] | b[3] << 8) >> (2 * ib)) & 3) << 4);
		int q = r < 16 ? (b[8 + ib * 16 + r] & 15) : (b[8 + ib * 16 + r - 16] >> 4);
		return (float)(h(0) * (ls - 32) * kv[q]);
	}
	case SK_IQ3_S: {   /* d, qs (64), qh (8), signs (32), scales (4): pairs of sub-blocks of 32 share a scale byte (low nibble the first): d (1 + 2 s), grid(qs | qh bit) * sign */
		int ib = (int)(j / 32), p = ib / 2, hf = ib % 2, r = (int)(j % 32), l = r / 8, e = r % 8, k = e / 4, jj = e % 4;
		const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74, *sc = b + 106;
		int hi = k == 0 ? ((qh[ib] << (8 - 2 * l)) & 256) : ((qh[ib] << (7 - 2 * l)) & 256);
		uint32_t g = iq3s_grid[qs[p * 16 + hf * 8 + 2 * l + k] | hi];
		float db = h(0) * (1 + 2 * (hf ? sc[p] >> 4 : sc[p] & 0xf));
		return (float)(db * (float)((g >> (8 * jj)) & 255) * ((sg[ib * 4 + l] >> e) & 1 ? -1.f : 1.f));
	}
	case SK_Q4_K: {   /* d, dmin, 12 bytes of 6-bit scales and mins for 8 sub-blocks of 32, 128 bytes: chunks of 64 elements, the low nibbles the first 32 */
		const uint8_t *sc = b + 4, *qs = b + 16;
		int chunk = (int)(j / 64), within = (int)(j % 64), sub = chunk * 2 + (within >= 32), qbyte = chunk * 32 + within % 32;
		int s, m;
		if (sub < 4) { s = sc[sub] & 63; m = sc[sub + 4] & 63; }
		else { s = (sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4); m = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
		int q = within < 32 ? (qs[qbyte] & 15) : (qs[qbyte] >> 4);
		float d1 = (float)(h(0) * s), m1 = (float)(h(2) * m);
		return (float)((double)d1 * q - m1);
	}
	case SK_Q5_K: {   /* d, dmin, the 6-bit scales and mins as Q4_K, 32 bytes of fifth bits (bit 2c and 2c + 1 of byte l for chunk c), 128 bytes as Q4_K */
		const uint8_t *sc = b + 4, *qh = b + 16, *qs = b + 48;
		int chunk = (int)(j / 64), within = (int)(j % 64), hi = within >= 32, sub = chunk * 2 + hi, l = within % 32;
		int s, m;
		if (sub < 4) { s = sc[sub] & 63; m = sc[sub + 4] & 63; }
		else { s = (sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4); m = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
		int q = (hi ? (qs[chunk * 32 + l] >> 4) : (qs[chunk * 32 + l] & 15)) + (((qh[l] >> sub) & 1) << 4);
		float d1 = (float)(h(0) * s), m1 = (float)(h(2) * m);
		return (float)((double)d1 * q - m1);
	}
	case SK_Q6_K: {   /* 128 bytes of low nibbles, 64 of high 2-bit pairs, 16 int8 scales, d last; two halves of 128: (q - 32) * scale * d */
		const uint8_t *ql = b + (j / 128) * 64, *qh = b + 128 + (j / 128) * 32;
		const int8_t *sc = (const int8_t *)(b + 192) + (j / 128) * 8;
		int r = (int)(j % 128), k = r / 32, l = r % 32, is = l / 16;
		int lo = k == 0 ? (ql[l] & 15) : k == 1 ? (ql[l + 32] & 15) : k == 2 ? (ql[l] >> 4) : (ql[l + 32] >> 4);
		int q = (lo | (((qh[l] >> (2 * k)) & 3) << 4)) - 32;
		return (float)((float)(h(208) * sc[is + 2 * k]) * q);
	}
	}
	return 0;
}

/* decode tables of the formats of at most 8 bits, indexed by dtype - SK_FLOAT8_E3M4 */
static double tab[SK_FLOAT4_E2M1FN - SK_FLOAT8_E3M4 + 1][256];
static std::once_flag tab_once;

static void tab_init()
{
	for (int c = 0; c < 256; c++) {
		tab[SK_FLOAT8_E3M4 - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 3, 4, 3, BUF_K_IEEE);
		tab[SK_FLOAT8_E4M3 - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 4, 3, 7, BUF_K_IEEE);
		tab[SK_FLOAT8_E4M3B11FNUZ - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 4, 3, 11, BUF_K_FNUZ);
		tab[SK_FLOAT8_E4M3FN - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 4, 3, 7, BUF_K_FN);
		tab[SK_FLOAT8_E4M3FNUZ - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 4, 3, 8, BUF_K_FNUZ);
		tab[SK_FLOAT8_E5M2 - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 5, 2, 15, BUF_K_IEEE);
		tab[SK_FLOAT8_E5M2FNUZ - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 5, 2, 16, BUF_K_FNUZ);
		tab[SK_FLOAT8_E8M0FNU - SK_FLOAT8_E3M4][c] = buf_dec_e8m0(c);
		tab[SK_FLOAT6_E2M3FN - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 2, 3, 1, BUF_K_SAT);
		tab[SK_FLOAT6_E3M2FN - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 3, 2, 3, BUF_K_SAT);
		tab[SK_FLOAT4_E2M1FN - SK_FLOAT8_E3M4][c] = buf_dec_generic(c, 2, 1, 1, BUF_K_SAT);
	}
}

static inline unsigned pk_get(const uint8_t *row, uint64_t i, unsigned bits)
{
	uint64_t bit = i * bits;
	const uint8_t *p = row + (bit >> 3);
	unsigned sh = bit & 7, w = p[0];

	if (sh + bits > 8) w |= (unsigned)p[1] << 8;
	return (w >> sh) & ((1u << bits) - 1);
}

static inline void pk_put(uint8_t *row, uint64_t i, unsigned bits, unsigned code)
{
	uint64_t bit = i * bits;
	uint8_t *p = row + (bit >> 3);
	unsigned sh = bit & 7, mask = ((1u << bits) - 1) << sh, w = p[0];

	if (sh + bits > 8) {
		w |= (unsigned)p[1] << 8;
		w = (w & ~mask) | (code << sh);
		p[0] = (uint8_t)w;
		p[1] = (uint8_t)(w >> 8);
	} else {
		p[0] = (uint8_t)((w & ~mask) | (code << sh));
	}
}

namespace {

struct wide { int cls; int64_t i; double re, im; };   /* cls: K_INT (also bool), K_UINT, K_FLOAT, K_COMPLEX; uint64 kept in i */

template <typename T> T ld(const uint8_t *p) { T v; memcpy(&v, p, sizeof v); return v; }
template <typename T> void st(uint8_t *p, T v) { memcpy(p, &v, sizeof v); }

void load(int dt, const uint8_t *p, int64_t i, wide *w)
{
	int bits = dtypes[dt].bits;

	w->re = w->im = 0; w->i = 0; w->cls = K_INT;
	switch (dt) {
	case SK_BOOL: w->i = p[i] != 0; return;
	case SK_INT2: case SK_INT4: {
		int64_t c = pk_get(p, (uint64_t)i, bits);
		w->i = c >= (1 << (bits - 1)) ? c - (1 << bits) : c; return;
	}
	case SK_UINT2: case SK_UINT4: w->cls = K_UINT; w->i = pk_get(p, (uint64_t)i, bits); return;
	case SK_INT8: w->i = ld<int8_t>(p + i); return;
	case SK_INT16: w->i = ld<int16_t>(p + i * 2); return;
	case SK_INT32: w->i = ld<int32_t>(p + i * 4); return;
	case SK_INT64: w->i = ld<int64_t>(p + i * 8); return;
	case SK_UINT8: w->cls = K_UINT; w->i = ld<uint8_t>(p + i); return;
	case SK_UINT16: w->cls = K_UINT; w->i = ld<uint16_t>(p + i * 2); return;
	case SK_UINT32: w->cls = K_UINT; w->i = ld<uint32_t>(p + i * 4); return;
	case SK_UINT64: w->cls = K_UINT; w->i = (int64_t)ld<uint64_t>(p + i * 8); return;
	case SK_FLOAT16: w->cls = K_FLOAT; w->re = buf_dec_FLOAT16(ld<uint16_t>(p + i * 2)); return;
	case SK_BFLOAT16: w->cls = K_FLOAT; w->re = buf_dec_BFLOAT16(ld<uint16_t>(p + i * 2)); return;
	case SK_FLOAT32: w->cls = K_FLOAT; w->re = ld<float>(p + i * 4); return;
	case SK_FLOAT64: w->cls = K_FLOAT; w->re = ld<double>(p + i * 8); return;
	case SK_FLOAT8_E3M4: case SK_FLOAT8_E4M3: case SK_FLOAT8_E4M3B11FNUZ: case SK_FLOAT8_E4M3FN: case SK_FLOAT8_E4M3FNUZ:
	case SK_FLOAT8_E5M2: case SK_FLOAT8_E5M2FNUZ: case SK_FLOAT8_E8M0FNU:
		w->cls = K_FLOAT; w->re = tab[dt - SK_FLOAT8_E3M4][p[i]]; return;
	case SK_FLOAT6_E2M3FN: case SK_FLOAT6_E3M2FN: case SK_FLOAT4_E2M1FN:
		w->cls = K_FLOAT; w->re = tab[dt - SK_FLOAT8_E3M4][pk_get(p, (uint64_t)i, bits)]; return;
	case SK_COMPLEX32: w->cls = K_COMPLEX; w->re = buf_dec_FLOAT16(ld<uint16_t>(p + i * 4)); w->im = buf_dec_FLOAT16(ld<uint16_t>(p + i * 4 + 2)); return;
	case SK_BCOMPLEX32: w->cls = K_COMPLEX; w->re = buf_dec_BFLOAT16(ld<uint16_t>(p + i * 4)); w->im = buf_dec_BFLOAT16(ld<uint16_t>(p + i * 4 + 2)); return;
	case SK_COMPLEX64: w->cls = K_COMPLEX; w->re = ld<float>(p + i * 8); w->im = ld<float>(p + i * 8 + 4); return;
	case SK_COMPLEX128: w->cls = K_COMPLEX; w->re = ld<double>(p + i * 16); w->im = ld<double>(p + i * 16 + 8); return;
	case SK_Q4_0: case SK_Q4_1: case SK_Q5_0: case SK_Q8_0: case SK_Q4_K: case SK_Q5_K: case SK_Q6_K: case SK_Q8_1: case SK_MXFP4: case SK_NVFP4: case SK_Q2_0: case SK_Q1_0: case SK_IQ4_NL: case SK_IQ4_XS: case SK_IQ3_S: w->cls = K_FLOAT; w->re = quant_get(dt, p, i); return;
	}
}

/* double -> int64 and uint64: out-of-range values and NaN are unspecified */
/* double -> integer bits as PHP's (int) does (ext-buffers' rule): truncated toward zero, NaN and infinities give 0, values outside the 64-bit range
 * wrap modulo 2^64 */
int64_t d2i(double d)
{
	if (!std::isfinite(d)) return 0;
	d = std::trunc(d);
	if (d >= -9223372036854775808.0 && d < 9223372036854775808.0) return (int64_t)d;
	double m = std::fmod(d, 18446744073709551616.0);
	if (m < 0) m += 18446744073709551616.0;
	return m >= 9223372036854775808.0 ? (int64_t)(m - 18446744073709551616.0) : (int64_t)m;
}

uint64_t as_bits(const wide *w)
{
	switch (w->cls) {
	case K_INT: case K_UINT: return (uint64_t)w->i;
	default: return (uint64_t)d2i(w->re);
	}
}

double as_double(const wide *w)
{
	switch (w->cls) {
	case K_INT: return (double)w->i;
	case K_UINT: return (double)(uint64_t)w->i;
	default: return w->re;
	}
}

/* an integer as a double rounded to odd at prec bits (the dropped bits ORed into the last kept one): rounding that once more to a format of at most
 * prec - 2 bits gives the integer rounded once (Int64 -> BFloat16 rounds (1 << 62) + (1 << 54) + 1 up, as the exact value does, not down to 2^62).
 * prec 53 for the encoders that round from the double; 24 for those that go through a Float32 first (BFloat16, the 8, 6 and 4-bit formats) */
static double int_to_odd(const wide *w, int prec)
{
	bool neg = w->cls == K_INT && w->i < 0;
	uint64_t m = neg ? 0 - (uint64_t)w->i : (uint64_t)w->i;
	int s = 0;

	while ((m >> s) >= (1ull << prec)) s++;
	if (s) m = (m >> s) | (uint64_t)((m & ((1ull << s) - 1)) != 0);
	double d = ldexp((double)m, s);
	return neg ? -d : d;
}

void store(int dt, uint8_t *p, int64_t i, const wide *w)
{
	int bits = dtypes[dt].bits;
	int kind = dtypes[dt].kind;
	uint64_t u = 0;
	double d = 0;

	if (kind == K_BOOL) {
		p[i] = w->cls == K_COMPLEX ? (w->re != 0 || w->im != 0) : w->cls == K_FLOAT ? w->re != 0 : w->i != 0;
		return;
	}
	if (kind == K_INT || kind == K_UINT) u = as_bits(w);
	else if ((w->cls == K_INT || w->cls == K_UINT) && dt != SK_FLOAT64 && dt != SK_COMPLEX128)
		d = int_to_odd(w, dt == SK_FLOAT32 || dt == SK_FLOAT16 || dt == SK_COMPLEX32 || dt == SK_COMPLEX64 ? 53 : 24);
	else d = as_double(w);
	switch (dt) {
	case SK_INT2: case SK_INT4: case SK_UINT2: case SK_UINT4:
		pk_put(p, (uint64_t)i, bits, (unsigned)u & ((1u << bits) - 1)); return;
	case SK_INT8: case SK_UINT8: p[i] = (uint8_t)u; return;
	case SK_INT16: case SK_UINT16: st<uint16_t>(p + i * 2, (uint16_t)u); return;
	case SK_INT32: case SK_UINT32: st<uint32_t>(p + i * 4, (uint32_t)u); return;
	case SK_INT64: case SK_UINT64: st<uint64_t>(p + i * 8, u); return;
	case SK_FLOAT16: st<uint16_t>(p + i * 2, buf_enc_FLOAT16(d)); return;
	case SK_BFLOAT16: st<uint16_t>(p + i * 2, buf_enc_BFLOAT16(d)); return;
	case SK_FLOAT32: st<float>(p + i * 4, (float)d); return;
	case SK_FLOAT64: st<double>(p + i * 8, d); return;
	case SK_FLOAT8_E3M4: p[i] = buf_enc_F8E3M4(d); return;
	case SK_FLOAT8_E4M3: p[i] = buf_enc_F8E4M3(d); return;
	case SK_FLOAT8_E4M3B11FNUZ: p[i] = buf_enc_F8E4M3B11FNUZ(d); return;
	case SK_FLOAT8_E4M3FN: p[i] = buf_enc_F8E4M3FN(d); return;
	case SK_FLOAT8_E4M3FNUZ: p[i] = buf_enc_F8E4M3FNUZ(d); return;
	case SK_FLOAT8_E5M2: p[i] = buf_enc_F8E5M2(d); return;
	case SK_FLOAT8_E5M2FNUZ: p[i] = buf_enc_F8E5M2FNUZ(d); return;
	case SK_FLOAT8_E8M0FNU: p[i] = buf_enc_F8E8M0FNU(d); return;
	case SK_FLOAT6_E2M3FN: pk_put(p, (uint64_t)i, 6, buf_enc_F6E2M3FN(d)); return;
	case SK_FLOAT6_E3M2FN: pk_put(p, (uint64_t)i, 6, buf_enc_F6E3M2FN(d)); return;
	case SK_FLOAT4_E2M1FN: pk_put(p, (uint64_t)i, 4, buf_enc_F4E2M1FN(d)); return;
	case SK_COMPLEX32: st<uint16_t>(p + i * 4, buf_enc_FLOAT16(w->cls == K_COMPLEX ? w->re : d)); st<uint16_t>(p + i * 4 + 2, buf_enc_FLOAT16(w->im)); return;
	case SK_BCOMPLEX32: st<uint16_t>(p + i * 4, buf_enc_BFLOAT16(w->cls == K_COMPLEX ? w->re : d)); st<uint16_t>(p + i * 4 + 2, buf_enc_BFLOAT16(w->im)); return;
	case SK_COMPLEX64: st<float>(p + i * 8, (float)(w->cls == K_COMPLEX ? w->re : d)); st<float>(p + i * 8 + 4, (float)w->im); return;
	case SK_COMPLEX128: st<double>(p + i * 16, w->cls == K_COMPLEX ? w->re : d); st<double>(p + i * 16 + 8, w->im); return;
	default: return;   /* the block-quantised formats are read only (cast() into them is a type error), but Q8_0, Q5_0, Q4_K and Q8_1: by blocks, in convert() */
	}
}

/* llama.cpp's reference quantisers (ggml-quants.c), operation for operation in Float32 so the bytes are its bytes (no contraction into FMAs:
 * ggml-base is built without them) */
#if defined(__clang__)
#define SK_NO_CONTRACT
#elif defined(__GNUC__)
#define SK_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define SK_NO_CONTRACT
#endif

static inline int nearest_int(float fval)   /* round half to even, |fval| <= 4194303 */
{
	float val = fval + 12582912.f;
	int i;
	memcpy(&i, &val, sizeof(int));
	return (i & 0x007fffff) - 0x00400000;
}

static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

/* quantize_row_q8_0_ref, one block of 32: d = max|x| / 127, q = roundf(x * (1 / d)) */
SK_NO_CONTRACT static void quant_q8_0(const float *x, uint8_t *b)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
	float amax = 0.0f;
	for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(x[j]));
	const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
	put16(b, buf_enc_FLOAT16(d));
	for (int j = 0; j < 32; j++) b[2 + j] = (uint8_t)(int8_t)roundf(x[j] * id);
}

/* quantize_row_q5_0_ref, one block of 32: d = max / -16 (max: the value of the largest magnitude), q = min(31, (int8_t)(x / d + 16.5)), the fifth
 * bits in qh (little-endian uint32) */
SK_NO_CONTRACT static void quant_q5_0(const float *x, uint8_t *b)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
	float amax = 0.0f, max = 0.0f;
	for (int j = 0; j < 32; j++) if (amax < std::fabs(x[j])) { amax = std::fabs(x[j]); max = x[j]; }
	const float d = max / -16, id = d ? 1.0f / d : 0.0f;
	put16(b, buf_enc_FLOAT16(d));
	uint32_t qh = 0;
	for (int j = 0; j < 16; ++j) {
		const float x0 = x[j] * id, x1 = x[16 + j] * id;
		const uint8_t xi0 = (uint8_t)std::min(31, (int)(int8_t)(x0 + 16.5f)), xi1 = (uint8_t)std::min(31, (int)(int8_t)(x1 + 16.5f));
		b[6 + j] = (uint8_t)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
		qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
		qh |= ((xi1 & 0x10u) >> 4) << (j + 16);
	}
	b[2] = (uint8_t)qh; b[3] = (uint8_t)(qh >> 8); b[4] = (uint8_t)(qh >> 16); b[5] = (uint8_t)(qh >> 24);
}

/* make_qkx2_quants: the scale and (negated) min of 4-bit levels L for n values with weights, by a search over nstep + 1 inverse scales */
SK_NO_CONTRACT static float make_qkx2_quants(int n, int nmax, const float *x, const float *weights, uint8_t *L, float *the_min, uint8_t *Laux,
	float rmin, float rdelta, int nstep)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
	float min = x[0], max = x[0], sum_w = weights[0], sum_x = sum_w * x[0];
	for (int i = 1; i < n; ++i) {
		if (x[i] < min) min = x[i];
		if (x[i] > max) max = x[i];
		float w = weights[i];
		sum_w += w;
		sum_x += w * x[i];
	}
	if (min > 0) min = 0;
	if (max == min) {
		for (int i = 0; i < n; ++i) L[i] = 0;
		*the_min = -min;
		return 0.f;
	}
	float iscale = nmax / (max - min), scale = 1 / iscale, best_error = 0;
	for (int i = 0; i < n; ++i) {
		int l = nearest_int(iscale * (x[i] - min));
		L[i] = (uint8_t)std::max(0, std::min(nmax, l));
		float diff = scale * L[i] + min - x[i];
		diff = diff * diff;
		best_error += weights[i] * diff;
	}
	if (nstep < 1) {
		*the_min = -min;
		return scale;
	}
	for (int is = 0; is <= nstep; ++is) {
		iscale = (rmin + rdelta * is + nmax) / (max - min);
		float sum_l = 0, sum_l2 = 0, sum_xl = 0;
		for (int i = 0; i < n; ++i) {
			int l = nearest_int(iscale * (x[i] - min));
			l = std::max(0, std::min(nmax, l));
			Laux[i] = (uint8_t)l;
			float w = weights[i];
			sum_l += w * l;
			sum_l2 += w * l * l;
			sum_xl += w * l * x[i];
		}
		float D = sum_w * sum_l2 - sum_l * sum_l;
		if (D > 0) {
			float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
			float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
			if (this_min > 0) {
				this_min = 0;
				this_scale = sum_xl / sum_l2;
			}
			float cur_error = 0;
			for (int i = 0; i < n; ++i) {
				float diff = this_scale * Laux[i] + this_min - x[i];
				diff = diff * diff;
				cur_error += weights[i] * diff;
			}
			if (cur_error < best_error) {
				for (int i = 0; i < n; ++i) L[i] = Laux[i];
				best_error = cur_error;
				scale = this_scale;
				min = this_min;
			}
		}
	}
	*the_min = -min;
	return scale;
}

/* quantize_row_q4_K_ref, one block of 256: d, dmin (Float16), 12 bytes of 6-bit scales and mins of 8 sub-blocks, 128 bytes of nibbles */
SK_NO_CONTRACT static void quant_q4_k(const float *x, uint8_t *b)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
	uint8_t L[256], Laux[32], *sc = b + 4, *q = b + 16;
	float weights[32], mins[8], scales[8], max_scale = 0, max_min = 0;

	for (int j = 0; j < 8; ++j) {
		float sum_x2 = 0;
		for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
		float av_x = sqrtf(sum_x2 / 32);
		for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
		scales[j] = make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -1.f, 0.1f, 20);
		if (scales[j] > max_scale) max_scale = scales[j];
		if (mins[j] > max_min) max_min = mins[j];
	}
	float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f, inv_min = max_min > 0 ? 63.f / max_min : 0.f;
	memset(sc, 0, 12);
	for (int j = 0; j < 8; ++j) {
		uint8_t ls = (uint8_t)nearest_int(inv_scale * scales[j]), lm = (uint8_t)nearest_int(inv_min * mins[j]);
		ls = std::min<uint8_t>(63, ls);
		lm = std::min<uint8_t>(63, lm);
		if (j < 4) {
			sc[j] = ls;
			sc[j + 4] = lm;
		} else {
			sc[j + 4] = (uint8_t)((ls & 0xF) | ((lm & 0xF) << 4));
			sc[j - 4] |= (uint8_t)((ls >> 4) << 6);
			sc[j - 0] |= (uint8_t)((lm >> 4) << 6);
		}
	}
	uint16_t dh = buf_enc_FLOAT16(max_scale / 63.f), mh = buf_enc_FLOAT16(max_min / 63.f);
	put16(b, dh);
	put16(b + 2, mh);
	const float dd = (float)buf_dec_FLOAT16(dh), dm0 = (float)buf_dec_FLOAT16(mh);
	for (int j = 0; j < 8; ++j) {
		uint8_t s, m;
		if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
		else { s = (uint8_t)((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)); m = (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)); }
		const float d = dd * s;
		if (!d) continue;
		const float dm = dm0 * m;
		for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = (uint8_t)std::max(0, std::min(15, nearest_int((x[32 * j + ii] + dm) / d)));
	}
	for (int j = 0; j < 256; j += 64, q += 32)
		for (int l = 0; l < 32; ++l) q[l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
}

} // namespace

void convert(int src_dtype, const uint8_t *src, int64_t src_stride, int dst_dtype, uint8_t *dst, int64_t dst_stride, int64_t n)
{
	bool sp = dtypes[src_dtype].size == 0, dp = dtypes[dst_dtype].size == 0;

	std::call_once(tab_once, tab_init);
	if (dst_dtype == SK_Q8_0 || dst_dtype == SK_Q4_K || dst_dtype == SK_Q5_0) {   /* whole blocks (n a multiple of 32 or 256, dst the first block): llama.cpp's reference quantisers of the values as Float32 */
		const int be = dtypes[dst_dtype].block, bb = dtypes[dst_dtype].block_bytes;
		float v[256];
		for (int64_t k0 = 0; k0 + be <= n; k0 += be) {
			for (int j = 0; j < be; j++) {
				wide w;
				load(src_dtype, src, sp ? k0 + j : (k0 + j) * src_stride, &w);
				v[j] = (float)w.re;
			}
			if (dst_dtype == SK_Q8_0) quant_q8_0(v, dst + (k0 / be) * bb);
			else if (dst_dtype == SK_Q5_0) quant_q5_0(v, dst + (k0 / be) * bb);
			else quant_q4_k(v, dst + (k0 / be) * bb);
		}
		return;
	}
	if (dst_dtype == SK_Q8_1) {   /* whole blocks of 32 (n a multiple of 32, dst the first block): quantize_row_q8_1_ref of the values as Float32, bit for bit */
		for (int64_t k0 = 0; k0 + 32 <= n; k0 += 32) {
			float v[32], amax = 0.0f;
			for (int j = 0; j < 32; j++) {
				wide w;
				load(src_dtype, src, sp ? k0 + j : (k0 + j) * src_stride, &w);
				v[j] = (float)w.re;
				amax = std::max(amax, std::fabs(v[j]));
			}
			const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
			uint8_t *b = dst + (k0 / 32) * 36;
			int sum = 0;
			for (int j = 0; j < 32; j++) {
				int q = (int)roundf(v[j] * id);
				b[4 + j] = (uint8_t)(int8_t)q;
				sum += q;
			}
			uint16_t dh = buf_enc_FLOAT16(d), sh = buf_enc_FLOAT16((float)sum * d);
			b[0] = (uint8_t)dh; b[1] = (uint8_t)(dh >> 8); b[2] = (uint8_t)sh; b[3] = (uint8_t)(sh >> 8);
		}
		return;
	}
	if (sp && dtypes[src_dtype].block && dst_dtype == SK_FLOAT32) {   /* (round 101) a block-quantised row into Float32, the values quant_get()'s: without the
		                                                                * dispatch of load() and store() per element (a host lookup of a prompt's rows) */
		for (int64_t k = 0; k < n; k++) { const float v = (float)quant_get(src_dtype, src, k); memcpy(dst + k * dst_stride * 4, &v, 4); }
		return;
	}
	for (int64_t k = 0; k < n; k++) {
		wide w;

		load(src_dtype, src, sp ? k : k * src_stride, &w);
		store(dst_dtype, dst, dp ? k : k * dst_stride, &w);
	}
}

int dtype_from_dlpack(uint8_t code, uint8_t bits, uint16_t lanes)
{
	if (lanes != 1) return -1;
	for (int i = 0; i < SK_DTYPE_COUNT; i++) if (dtypes[i].dlpack_code == code && dtypes[i].bits == bits) return i;
	return -1;
}

} // namespace sk

/* ---- the C API ---- */

extern "C" {

SK_API const char *sk_dtype_name(sk_dtype t) { return t >= 0 && t < SK_DTYPE_COUNT ? sk::dtypes[t].value : "unknown"; }

SK_API sk_status sk_dtype_from_dlpack(DLDataType d, sk_dtype *out)
{
	int dt = sk::dtype_from_dlpack(d.code, d.bits, d.lanes);

	if (dt < 0) { *out = SK_DTYPE_UNKNOWN; return SK_E_TYPE; }
	*out = (sk_dtype)dt;
	return SK_OK;
}

SK_API sk_status sk_dtype_to_dlpack(sk_dtype t, DLDataType *out)
{
	if (t < 0 || t >= SK_DTYPE_COUNT) return SK_E_INVALID_ARGUMENT;
	out->code = sk::dtypes[t].dlpack_code;
	out->bits = sk::dtypes[t].bits;
	out->lanes = 1;
	return SK_OK;
}

}
