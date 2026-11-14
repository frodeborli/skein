/* The ONNX writer of libskein (moved from the onnxruntime plugin, removed in round 37, where it was build.c and node.c): internal declarations. C, so that the
 * code is shared unchanged with what the plugin ran; the types are the plugin ABI's sk_onnx_* (skein_plugin.h). */
#ifndef SK_ONNXW_H
#define SK_ONNXW_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "skein_plugin.h"
#include "pb.h"

#ifdef __cplusplus
extern "C" {
#endif

#define emalloc(n) malloc(n)
#define ecalloc(n, s) calloc((n), (s))
#define erealloc(p, n) realloc((p), (n))
#define safe_emalloc(n, s, o) malloc((size_t)(n) * (s) + (o))
#define safe_erealloc(p, n, s, o) realloc((p), (size_t)(n) * (s) + (o))
#define efree(p) free(p)
#define estrdup(s) strdup(s)
#define estrndup(s, n) strndup((s), (n))

static inline uint32_t ow_dt_size(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.size : 0; }
static inline uint32_t ow_dt_bits(int dt) { sk_dtype_info i; return sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.bits : 0; }
static inline const char *ow_dt_name(int dt) { sk_dtype_info i; return dt >= 0 && sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.name : "unknown"; }
static inline int ow_promote(int a, int b) { sk_dtype r; return sk_dtype_promote((sk_dtype)a, (sk_dtype)b, &r) == SK_OK ? (int)r : -1; }
static inline void ow_convert(int sdt, const void *s, int ddt, void *d) { sk_convert((sk_dtype)sdt, s, 1, (sk_dtype)ddt, d, 1, 1); }

typedef sk_onnx_model ow_model;
typedef sk_onnx_ext ow_ext;
typedef sk_onnx_consts ow_consts;
typedef sk_onnx_job ow_job;

bool ow_translate(const sk_program *p, const ow_job *job, ow_model *out, char *err, size_t errlen);
void ow_model_free(ow_model *m);
bool ow_step_supported(const sk_program *p, uint32_t i, char *why, size_t whylen);
/* the named operations (and external nodes) the onnxruntime translation runs whole (sk_backend.claims of that plugin) */
bool ow_claims(const sk_program *p, uint32_t i, bool cuda_kernels, char *why, size_t whylen);
int ow_onnx_type(int dtype);
int ow_dtype_from_onnx(int onnx_type);

/* ONNX operators carried by external nodes */
typedef struct {
	const uint8_t *raw; size_t rawlen;
	const char *op, *domain;
	int64_t opset;
	uint32_t nin;
	const int64_t *present;
	uint32_t nout;
} ow_node;
bool ow_node_of(const sk_step *s, ow_node *out);
void ow_node_emit(const ow_node *n, const char *const *ins, const char *const *outs, const char *name, pb *out);
const sk_attr *ow_attr(const sk_step *s, const char *name);
int64_t ow_attr_int(const sk_step *s, const char *name, int64_t def);
double ow_attr_dbl(const sk_step *s, const char *name, double def);

#ifdef __cplusplus
}
#endif
#endif
