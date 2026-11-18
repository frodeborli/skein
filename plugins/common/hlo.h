// SPDX-License-Identifier: MIT OR Apache-2.0
/* The translation of a libskein program with static shapes to StableHLO (MLIR text), for the pjrt backend (XLA): hlo.c. What the backend
 * chooses (precision, excess precision, attention as cuDNN's fused kernels, donation, SPMD partitioning) is in hlo_opts. */
#ifndef SKEIN_HLO_H
#define SKEIN_HLO_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include "skein_plugin.h"

/* the allocator of the code this was ported from: plain malloc here */
#define emalloc(n) malloc(n)
#define ecalloc(n, s) calloc((n), (s))
#define erealloc(p, n) realloc((p), (n))
#define safe_emalloc(n, s, o) malloc((size_t)(n) * (s) + (o))
#define efree(p) free(p)
#define estrdup(s) strdup(s)
#define estrndup(s, n) strndup((s), (n))

/* ---- a growing string (the subset of PHP's smart_str the ported code uses) ---- */
typedef struct { size_t len; char val[]; } hlo_zstr;
typedef struct { hlo_zstr *s; size_t a; } smart_str;
#define ZSTR_VAL(z) ((z)->val)
#define ZSTR_LEN(z) ((z)->len)
static inline void smart_str_grow_(smart_str *s, size_t add)
{
	size_t need = (s->s ? s->s->len : 0) + add + 1;

	if (!s->s || need > s->a) {
		size_t a = s->a ? s->a : 256;
		while (a < need) a *= 2;
		hlo_zstr *n = (hlo_zstr *)realloc(s->s, sizeof(hlo_zstr) + a);
		if (!s->s) n->len = 0;
		s->s = n; s->a = a;
	}
}
static inline void smart_str_appendl(smart_str *s, const char *p, size_t n) { smart_str_grow_(s, n); memcpy(s->s->val + s->s->len, p, n); s->s->len += n; s->s->val[s->s->len] = 0; }
static inline void smart_str_appends(smart_str *s, const char *p) { smart_str_appendl(s, p, strlen(p)); }
static inline void smart_str_appendc(smart_str *s, char c) { smart_str_appendl(s, &c, 1); }
static inline void smart_str_0(smart_str *s) { smart_str_grow_(s, 0); s->s->val[s->s->len] = 0; }
static inline void smart_str_free(smart_str *s) { free(s->s); s->s = NULL; s->a = 0; }
static inline void smart_str_append_smart_str(smart_str *d, const smart_str *s) { if (s->s) smart_str_appendl(d, s->s->val, s->s->len); }
void smart_str_append_printf(smart_str *s, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

static inline uint32_t hlo_dt_size(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.size : 0; }
static inline uint32_t hlo_dt_bits(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.bits : 0; }
static inline const char *hlo_dt_name(int dt) { sk_dtype_info i; return dt >= 0 && sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.name : "unknown"; }
static inline int hlo_promote(int a, int b) { sk_dtype r; return sk_dtype_promote((sk_dtype)a, (sk_dtype)b, &r) == SK_OK ? (int)r : -1; }
static inline void hlo_convert(int sdt, const void *s, int64_t ss, int ddt, void *d, int64_t ds, int64_t n) { sk_convert((sk_dtype)sdt, s, ss, (sk_dtype)ddt, d, ds, n); }


typedef struct {
	bool exact_half;       /* round Float16/BFloat16 results after every operation (the reference semantics) instead of carrying the unrounded value into the next operation */
	bool unpack4;          /* 4-bit arguments passed as their bytes (UInt8 [..., n/2]) and unpacked in the module (XLA's host layout of 4-bit buffers is a byte per value) */
	bool cudnn_attention;  /* attention and attention_grad steps (claimed by the backend) become XLA's cuDNN fused attention custom calls */
	const int32_t *alias_output;  /* per slot of the program (NULL: none): result k + 1 of the module may reuse that argument's buffer (tf.aliasing_output; the
	                               * caller donates the argument), 0 = none */
	const char *dot_precision;   /* the precision_config of every dot_general: "DEFAULT", "HIGH", "HIGHEST" (TF32 or Float16-staged inputs below HIGHEST on GPUs); NULL: none */
	bool dot_algorithms;   /* each Float32 x Float32 dot_general at its precision (sk_step_precision: a precision config or a dot algorithm); else XLA's default */
	int32_t matmul_precision;   /* the program's resolved precision (sk_program.matmul_precision, kept by the plan: a scan's body and later translations use it) */
	int nmesh;                    /* SPMD partitioning over a device mesh of nmesh axes (sizes mesh[]): shard steps become Shardy shardings (sdy.sharding of the
	                               * arguments and results, else sdy.sharding_constraint); 0: none (shard is x) */
	const int64_t *mesh;
} hlo_opts;

typedef struct {
	smart_str text;        /* the module: `module @m { func.func @main(args) -> (outputs, [checks]) }` */
	uint32_t narg;
	int32_t *arg_slot;     /* the slot of each argument: a captured tensor, input, scalar (CONSTANT step) or a value produced outside the translated steps */
	uint32_t nout;
	int32_t *out_slot;
	uint32_t nchk;         /* the run-time checks: the last result is a Bool vector of nchk entries (absent when 0); entry i false = the run failed: chk_msg[i] */
	char **chk_msg;
} hlo_module;

/* the module of the steps (in order) with the results out_slots; false: err says why (a step it does not translate, a dimension of unknown size) */
bool hlo_translate(const sk_program *p, const int32_t *steps, uint32_t n, const int32_t *out_slots, uint32_t nout, const hlo_opts *o, hlo_module *m, char *err, size_t errlen);
/* the mesh axes (one per dimension, -1 whole) an argument slot is split along: the axes of the first shard step of it; NULL: whole on every device */
const int64_t *hlo_arg_axes(const sk_program *p, int32_t slot);
/* the axes of a shard step (NULL: not one) */
const int64_t *hlo_shard_axes(const sk_step *s);
/* whether step i of p translates (every dimension known, no bounds that are values of the run); else why */
bool hlo_step_supported(const sk_program *p, uint32_t i, char *why, size_t whylen);
void hlo_module_free(hlo_module *m);
const char *hlo_element_type(int dtype);      /* "f32", "ui8", "i1"; NULL if the dtype has no StableHLO type here */

#endif
