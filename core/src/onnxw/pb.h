// SPDX-License-Identifier: MIT OR Apache-2.0
/* A minimal protobuf writer: enough for the ONNX ModelProto. */
#ifndef OW_PB_H
#define OW_PB_H
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

typedef struct { uint8_t *p; size_t n, cap; } pb;

static inline void pb_init(pb *b) { b->p = NULL; b->n = b->cap = 0; }
static inline void pb_free(pb *b) { if (b->p) free(b->p); b->p = NULL; b->n = b->cap = 0; }
static inline void pb_reserve(pb *b, size_t more)
{
	if (b->n + more > b->cap) {
		b->cap = b->cap ? b->cap * 2 : 256;
		while (b->cap < b->n + more) b->cap *= 2;
		b->p = (uint8_t *)realloc(b->p, b->cap);
	}
}
static inline void pb_raw(pb *b, const void *d, size_t n) { pb_reserve(b, n); if (n) memcpy(b->p + b->n, d, n); b->n += n; }
static inline void pb_varint(pb *b, uint64_t v)
{
	pb_reserve(b, 10);
	while (v >= 0x80) { b->p[b->n++] = (uint8_t)(v | 0x80); v >>= 7; }
	b->p[b->n++] = (uint8_t)v;
}
static inline void pb_tag(pb *b, int field, int wire) { pb_varint(b, ((uint64_t)field << 3) | (uint64_t)wire); }
static inline void pb_int(pb *b, int field, int64_t v) { pb_tag(b, field, 0); pb_varint(b, (uint64_t)v); }
static inline void pb_bytes(pb *b, int field, const void *d, size_t n) { pb_tag(b, field, 2); pb_varint(b, n); pb_raw(b, d, n); }
static inline void pb_str(pb *b, int field, const char *s) { pb_bytes(b, field, s, strlen(s)); }
static inline void pb_msg(pb *b, int field, const pb *sub) { pb_bytes(b, field, sub->p, sub->n); }
static inline void pb_float(pb *b, int field, float f) { pb_tag(b, field, 5); pb_raw(b, &f, 4); }
#endif
