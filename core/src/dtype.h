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
	uint8_t size;        /* bytes; 0 for the packed sub-byte formats */
	uint8_t dlpack_code;
};

extern const DTypeDesc dtypes[SK_DTYPE_COUNT];

inline const DTypeDesc &desc(int dt) { return dtypes[dt]; }
inline int kind_of(int dt) { return dtypes[dt].kind; }
inline bool is_int(int dt) { int k = kind_of(dt); return k == K_INT || k == K_UINT; }
inline bool is_float(int dt) { return kind_of(dt) == K_FLOAT; }
inline bool is_complex(int dt) { return kind_of(dt) == K_COMPLEX; }
inline bool is_packed(int dt) { return dtypes[dt].size == 0; }
inline const char *dtname(int dt) { return dt < 0 ? "unknown" : dtypes[dt].name; }

/* Converts n elements (element k at src + k * src_stride, dst + k * dst_stride; strides in elements, ignored by packed dtypes whose
 * elements are consecutive from bit 0 of the pointer). Every pair of dtypes; see skein.h for the rules (wrap, truncate toward zero,
 * ml_dtypes rounding). */
void convert(int src_dtype, const uint8_t *src, int64_t src_stride, int dst_dtype, uint8_t *dst, int64_t dst_stride, int64_t n);

/* the dtype for a DLPack type, or -1 */
int dtype_from_dlpack(uint8_t code, uint8_t bits, uint16_t lanes);

} // namespace sk
