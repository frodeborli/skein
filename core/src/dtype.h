// SPDX-License-Identifier: MIT OR Apache-2.0
/* Element types: the table, the codecs of every format and element conversion between any two dtypes. */
#pragma once

#include "skein.h"
#include <cstdint>

namespace sk {

enum Kind : uint8_t { K_BOOL, K_INT, K_UINT, K_FLOAT, K_COMPLEX };

struct DTypeDesc {
	const char *name;    /* case name, "Float8E4M3FN" (the name messages use) */
	const char *value;   /* "float8_e4m3fn" (sk_dtype_name) */
	uint8_t kind;
	uint8_t bits;
	uint8_t size;        /* bytes; 0 for the packed sub-byte formats (and the block formats) */
	uint8_t dlpack_code;
	uint16_t block, block_bytes;   /* the block-quantised formats: elements and bytes of a block; else 0 */
};

extern const DTypeDesc dtypes[SK_DTYPE_COUNT];

inline const DTypeDesc &desc(int dt) { return dtypes[dt]; }
inline int kind_of(int dt) { return dtypes[dt].kind; }
inline bool is_int(int dt) { int k = kind_of(dt); return k == K_INT || k == K_UINT; }
inline bool is_float(int dt) { return kind_of(dt) == K_FLOAT; }
inline bool is_complex(int dt) { return kind_of(dt) == K_COMPLEX; }
inline bool is_packed(int dt) { return dtypes[dt].size == 0; }
inline const char *dtname(int dt) { return dt < 0 ? "unknown" : dtypes[dt].name; }
inline bool is_quant(int dt) { return dt >= 0 && dtypes[dt].block != 0; }
/* bytes of n consecutive elements (a row) */
inline uint64_t bytes_of(int dt, int64_t n)
{
	const DTypeDesc &d = dtypes[dt];
	if (d.block) return (uint64_t)n / d.block * d.block_bytes;
	return d.size ? (uint64_t)n * d.size : ((uint64_t)n * d.bits + 7) / 8;
}

/* Converts n elements (element k at src + k * src_stride, dst + k * dst_stride; strides in elements, ignored by packed dtypes whose
 * elements are consecutive from bit 0 of the pointer). Every pair of dtypes; see skein.h for the rules (wrap, truncate toward zero,
 * ml_dtypes rounding). */
void convert(int src_dtype, const uint8_t *src, int64_t src_stride, int dst_dtype, uint8_t *dst, int64_t dst_stride, int64_t n);

/* the dtype for a DLPack type, or -1 */
int dtype_from_dlpack(uint8_t code, uint8_t bits, uint16_t lanes);

} // namespace sk
