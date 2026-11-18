// SPDX-License-Identifier: MIT OR Apache-2.0
/* A minimal protobuf reader: enough for the ONNX ModelProto. Input is trusted only as far as its framing: every length is checked. */
#ifndef SK_PBR_H
#define SK_PBR_H
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

typedef struct { const uint8_t *p, *e; bool bad; } pbr;

static inline bool pbr_varint(pbr *r, uint64_t *v)
{
	uint64_t x = 0;
	int shift = 0;

	while (r->p < r->e && shift < 70) {
		uint8_t b = *r->p++;

		x |= (uint64_t)(b & 0x7f) << shift;
		if (!(b & 0x80)) { *v = x; return true; }
		shift += 7;
	}
	r->bad = true;
	return false;
}

/* the next field: false at the end (or after damage) */
static inline bool pbr_field(pbr *r, uint32_t *field, uint32_t *wire)
{
	uint64_t t;

	if (r->bad || r->p >= r->e) return false;
	if (!pbr_varint(r, &t)) return false;
	*field = (uint32_t)(t >> 3);
	*wire = (uint32_t)(t & 7);
	return true;
}

/* the payload of a length-delimited field */
static inline bool pbr_len(pbr *r, pbr *sub)
{
	uint64_t n;

	if (!pbr_varint(r, &n)) return false;
	if (n > (uint64_t)(r->e - r->p)) { r->bad = true; return false; }
	sub->p = r->p; sub->e = r->p + n; sub->bad = false;
	r->p += n;
	return true;
}

static inline bool pbr_skip(pbr *r, uint32_t wire)
{
	uint64_t n;
	pbr sub;

	switch (wire) {
	case 0: return pbr_varint(r, &n);
	case 1: if (r->e - r->p < 8) { r->bad = true; return false; } r->p += 8; return true;
	case 2: return pbr_len(r, &sub);
	case 5: if (r->e - r->p < 4) { r->bad = true; return false; } r->p += 4; return true;
	}
	r->bad = true;
	return false;
}

static inline bool pbr_fixed32(pbr *r, uint32_t *v)
{
	if (r->e - r->p < 4) { r->bad = true; return false; }
	memcpy(v, r->p, 4); r->p += 4;
	return true;
}
#endif
