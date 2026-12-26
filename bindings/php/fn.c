// SPDX-License-Identifier: MIT OR Apache-2.0
/* The functions of the Skein namespace: PHP argument parsing (with PHP's argument errors) and sk_apply(). */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "ext/json/php_json.h"
#include "ext/spl/spl_exceptions.h"
#include "zend_closures.h"
#include "zend_smart_str.h"
#include "skein_arginfo.h"

#define MAX_OPERANDS 64
#define MAXD SK_MAX_NDIM

sk_expr *ps_apply1(int op, const ps_operand *ops, uint32_t n, const sk_attr *attrs, size_t nattrs)
{
	sk_operand v[MAX_OPERANDS];
	sk_expr *out = NULL;
	sk_context *ctx = ps_ctx();   /* first: it also fills PSG(ops) */

	for (uint32_t i = 0; i < n; i++) v[i] = ps_operand_value(&ops[i]);
	if (sk_apply(ctx, PSG(ops)[op], v, n, attrs, nattrs, &out, 1) != SK_OK) { ps_throw(); return NULL; }
	return out;
}

static void release_ops(ps_operand *ops, uint32_t n) { for (uint32_t i = 0; i < n; i++) ps_operand_release(&ops[i]); }

/* the PHP object of a new expression (takes the reference) */
#define RETURN_EXPR(r) do { sk_expr *_r = (r); if (!_r) RETURN_THROWS(); RETVAL_OBJ(ps_expr_object_as(_r, PS_OP_Add)); sk_expr_release(_r); return; } while (0)   /* any op but Input */

static sk_attr a_int(const char *name, int64_t v) { sk_attr a; memset(&a, 0, sizeof a); a.name = name; a.kind = SK_ATTR_INT; a.u.i = v; return a; }
static sk_attr a_bool(const char *name, bool v) { sk_attr a; memset(&a, 0, sizeof a); a.name = name; a.kind = SK_ATTR_BOOL; a.u.b = v; return a; }
static sk_attr a_ints(const char *name, const int64_t *v, size_t n) { sk_attr a; memset(&a, 0, sizeof a); a.name = name; a.kind = SK_ATTR_INTS; a.u.ints.data = v; a.u.ints.count = n; return a; }
static sk_attr a_dims(const char *name, const sk_dim *v, size_t n) { sk_attr a; memset(&a, 0, sizeof a); a.name = name; a.kind = SK_ATTR_DIMS; a.u.dims.data = v; a.u.dims.count = n; return a; }
static sk_attr a_dtype(const char *name, int dt) { sk_attr a; memset(&a, 0, sizeof a); a.name = name; a.kind = SK_ATTR_DTYPE; a.u.dtype = (sk_dtype)dt; return a; }
static sk_attr a_scalar(const char *name, zval *v)
{
	sk_attr a;
	memset(&a, 0, sizeof a);
	a.name = name;
	ZVAL_DEREF(v);
	switch (Z_TYPE_P(v)) {
	case IS_TRUE: a.kind = SK_ATTR_BOOL; a.u.b = true; break;
	case IS_FALSE: a.kind = SK_ATTR_BOOL; a.u.b = false; break;
	case IS_LONG: a.kind = SK_ATTR_INT; a.u.i = Z_LVAL_P(v); break;
	default: a.kind = SK_ATTR_FLOAT; a.u.f = zval_get_double(v); break;
	}
	return a;
}

static int ndim_of(zval *operand)
{
	int dt, nd = 0;
	return ps_type_of(operand, &dt, &nd, NULL) ? nd : 0;
}

static int dtype_of(zval *operand)
{
	int dt = -1, nd;
	return ps_type_of(operand, &dt, &nd, NULL) ? dt : -1;
}

static bool is_tensorish(zval *v) { return Z_TYPE_P(v) == IS_OBJECT && instanceof_function(Z_OBJCE_P(v), buffers_get_class(BUFFERS_CE_TENSOR_AGGREGATE)); }

/* the expression of a Tensor or Expression zval (new reference) */
static sk_expr *expr_of(zval *v)
{
	ps_operand o;
	if (!ps_operand_from_zval(v, 0, &o)) return NULL;
	return o.e;
}

/* ---- argument helpers ---- */

static bool parse_ints(HashTable *ht, int64_t *out, uint32_t *n, int argno, const char *name, int64_t min)
{
	zval *v;

	*n = 0;
	ZEND_HASH_FOREACH_VAL(ht, v) {
		ZVAL_DEREF(v);
		if (Z_TYPE_P(v) != IS_LONG) {
			zend_argument_type_error(argno, "must be a list of ints, %s given in $%s", zend_zval_type_name(v), name);
			return false;
		}
		if (*n == MAXD) { zend_argument_value_error(argno, "must have at most %d entries", MAXD); return false; }
		if (Z_LVAL_P(v) < min) { zend_argument_value_error(argno, "must not contain " ZEND_LONG_FMT, Z_LVAL_P(v)); return false; }
		out[(*n)++] = Z_LVAL_P(v);
	} ZEND_HASH_FOREACH_END();
	return true;
}

/* A shape: ints >= min and 0-d integer Tensors/Expressions (dynamic dimensions: an expression reference in dims[i].symbol, released by
 * release_dims) */
static void release_dims(sk_dim *d, uint32_t n) { for (uint32_t i = 0; i < n; i++) if (d[i].symbol) { sk_expr_release(d[i].symbol); d[i].symbol = NULL; } }

static bool parse_shape(HashTable *ht, sk_dim *out, uint32_t *n, int argno, int64_t min)
{
	zval *v;
	uint32_t ndyn = 0;

	*n = 0;
	ZEND_HASH_FOREACH_VAL(ht, v) {
		ZVAL_DEREF(v);
		if (*n == MAXD) { zend_argument_value_error(argno, "must have at most %d entries", MAXD); goto fail; }
		memset(&out[*n], 0, sizeof out[*n]);
		if (Z_TYPE_P(v) == IS_LONG) {
			if (Z_LVAL_P(v) < min) { zend_argument_value_error(argno, "must not contain " ZEND_LONG_FMT, Z_LVAL_P(v)); goto fail; }
			out[(*n)++].value = Z_LVAL_P(v);
		} else if (is_tensorish(v)) {
			int dt = -1, nd = -1;

			ps_type_of(v, &dt, &nd, NULL);
			if (nd != 0) { zend_argument_value_error(argno, "a dynamic dimension must be a 0-d tensor"); goto fail; }
			if (dt >= 0 && !(buffers_dtype_describe(dt)->kind == BUFFERS_KIND_INT || buffers_dtype_describe(dt)->kind == BUFFERS_KIND_UINT)) {
				zend_argument_type_error(argno, "a dynamic dimension must be an integer tensor, %s given", buffers_dtype_describe(dt)->name);
				goto fail;
			}
			if (ndyn >= 20) { zend_argument_value_error(argno, "has too many dynamic dimensions"); goto fail; }
			if (!(out[*n].symbol = expr_of(v))) goto fail;
			out[(*n)++].value = -1;
			ndyn++;
		} else {
			zend_argument_type_error(argno, "must be a list of ints and 0-d integer tensors, %s given", zend_zval_type_name(v));
			goto fail;
		}
	} ZEND_HASH_FOREACH_END();
	return true;
fail:
	release_dims(out, *n);
	return false;
}

/* axis: null (all), an int or a list of ints. Normalised, sorted and checked when the rank is known. */
static bool parse_axes(zval *axis, int ndim, int64_t *out, uint32_t *n, bool *all, int argno)
{
	*all = false;
	*n = 0;
	if (!axis || Z_TYPE_P(axis) == IS_NULL) { *all = true; return true; }
	if (Z_TYPE_P(axis) == IS_LONG) out[(*n)++] = Z_LVAL_P(axis);
	else if (Z_TYPE_P(axis) == IS_ARRAY) { if (!parse_ints(Z_ARRVAL_P(axis), out, n, argno, "axis", ZEND_LONG_MIN)) return false; }
	else { zend_argument_type_error(argno, "must be of type int|array|null, %s given", zend_zval_type_name(axis)); return false; }
	if (ndim >= 0) {
		bool seen[MAXD] = {0};

		for (uint32_t i = 0; i < *n; i++) {
			if (out[i] < -ndim || out[i] >= ndim) { zend_argument_value_error(argno, "axis %" PRId64 " is out of bounds for a tensor of %d dimensions", out[i], ndim); return false; }
			if (out[i] < 0) out[i] += ndim;
			if (seen[out[i]]) { zend_argument_value_error(argno, "contains axis %" PRId64 " twice", out[i]); return false; }
			seen[out[i]] = true;
		}
		for (uint32_t i = 1; i < *n; i++) {
			int64_t k = out[i];
			uint32_t j = i;
			while (j > 0 && out[j - 1] > k) { out[j] = out[j - 1]; j--; }
			out[j] = k;
		}
	}
	return true;
}

/* a scalar that is stored in a tensor of dtype `dt` (-1: not known yet) */
static bool scalar_for_dtype(zval *v, int dt, int argno)
{
	ZVAL_DEREF(v);
	switch (Z_TYPE_P(v)) {
	case IS_TRUE: case IS_FALSE: case IS_LONG: break;
	case IS_DOUBLE:
		if (dt >= 0 && buffers_dtype_describe(dt)->kind != BUFFERS_KIND_FLOAT && buffers_dtype_describe(dt)->kind != BUFFERS_KIND_COMPLEX) {
			zend_argument_type_error(argno, "the float value does not fit a %s tensor; use a Skein\\Cast", buffers_dtype_describe(dt)->name);
			return false;
		}
		break;
	default:
		zend_argument_type_error(argno, "must be of type int|float|bool, %s given", zend_zval_type_name(v));
		return false;
	}
	if (Z_TYPE_P(v) == IS_LONG && dt >= 0) {
		const buffers_dtype_desc *d = buffers_dtype_describe(dt);
		int64_t i = Z_LVAL_P(v);
		bool fits = true;

		if (d->kind == BUFFERS_KIND_INT) fits = d->bits >= 64 || (i >= -((int64_t)1 << (d->bits - 1)) && i < ((int64_t)1 << (d->bits - 1)));
		else if (d->kind == BUFFERS_KIND_UINT) fits = i >= 0 && (d->bits >= 64 || i < ((int64_t)1 << d->bits));
		if (!fits) { zend_argument_value_error(argno, "%" PRId64 " is out of range for %s; cast the tensor first (Skein\\Cast)", i, d->name); return false; }
	}
	if (dt == BUFFERS_DT_BOOL && Z_TYPE_P(v) != IS_TRUE && Z_TYPE_P(v) != IS_FALSE) {
		zend_argument_type_error(argno, "a bool tensor can only hold bool values");
		return false;
	}
	return true;
}

/* ---- unary and binary ---- */

#define FN_UNARY(fname, OP) \
	ZEND_FUNCTION(Skein_##fname) \
	{ \
		zval *a; \
		ps_operand o; \
		sk_expr *r; \
		ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ZVAL(a) ZEND_PARSE_PARAMETERS_END(); \
		if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS(); \
		r = ps_apply1(OP, &o, 1, NULL, 0); \
		ps_operand_release(&o); \
		RETURN_EXPR(r); \
	}

#define FN_BINARY(fname, OP) \
	ZEND_FUNCTION(Skein_##fname) \
	{ \
		zval *a, *b; \
		ps_operand o[2]; \
		sk_expr *r; \
		ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ZVAL(a) Z_PARAM_ZVAL(b) ZEND_PARSE_PARAMETERS_END(); \
		if (!ps_operand_from_zval(a, 1, &o[0])) RETURN_THROWS(); \
		if (!ps_operand_from_zval(b, 2, &o[1])) { ps_operand_release(&o[0]); RETURN_THROWS(); } \
		r = ps_apply1(OP, o, 2, NULL, 0); \
		release_ops(o, 2); \
		RETURN_EXPR(r); \
	}

FN_UNARY(neg, PS_OP_Neg) FN_UNARY(exp, PS_OP_Exp) FN_UNARY(log, PS_OP_Log) FN_UNARY(sqrt, PS_OP_Sqrt)
FN_UNARY(cos, PS_OP_Cos) FN_UNARY(tanh, PS_OP_Tanh) FN_UNARY(erf, PS_OP_Erf) FN_UNARY(sigmoid, PS_OP_Sigmoid)
FN_UNARY(sin, PS_OP_Sin) FN_UNARY(reciprocal, PS_OP_Reciprocal) FN_UNARY(contiguous, PS_OP_Contiguous) FN_UNARY(shape_of, PS_OP_ShapeOf)
FN_BINARY(add, PS_OP_Add) FN_BINARY(sub, PS_OP_Sub) FN_BINARY(mul, PS_OP_Mul) FN_BINARY(div, PS_OP_Div)
FN_BINARY(pow, PS_OP_Pow) FN_BINARY(maximum, PS_OP_Maximum) FN_BINARY(less, PS_OP_Less) FN_BINARY(equal, PS_OP_Equal)
FN_UNARY(real, PS_OP_Real) FN_UNARY(imag, PS_OP_Imag) FN_BINARY(complex, PS_OP_Complex)   /* (widen round 15) */
ZEND_FUNCTION(Skein_matmul)
{
	zval *a, *b;
	zend_string *prec = NULL;
	ps_operand o[2];
	sk_expr *r;
	sk_attr at;
	sk_precision pr;

	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_ZVAL(a) Z_PARAM_ZVAL(b) Z_PARAM_OPTIONAL Z_PARAM_STR_OR_NULL(prec) ZEND_PARSE_PARAMETERS_END();
	if (prec && sk_precision_parse(ZSTR_VAL(prec), &pr) != SK_OK) { zend_argument_value_error(3, "must be 'medium', 'high', 'highest', 'default' or null"); RETURN_THROWS(); }
	if (!ps_operand_from_zval(a, 1, &o[0])) RETURN_THROWS();
	if (!ps_operand_from_zval(b, 2, &o[1])) { ps_operand_release(&o[0]); RETURN_THROWS(); }
	memset(&at, 0, sizeof at);
	at.name = "precision"; at.kind = SK_ATTR_INT; at.u.i = prec ? pr : 0;
	r = ps_apply1(PS_OP_Matmul, o, 2, prec ? &at : NULL, prec ? 1 : 0);
	release_ops(o, 2);
	RETURN_EXPR(r);
}

FN_BINARY(floor_divide, PS_OP_FloorDivide) FN_BINARY(remainder, PS_OP_Remainder) FN_BINARY(fmod, PS_OP_Fmod)
FN_BINARY(bitwise_and, PS_OP_BitwiseAnd) FN_BINARY(bitwise_or, PS_OP_BitwiseOr) FN_BINARY(bitwise_xor, PS_OP_BitwiseXor)
FN_BINARY(bitwise_left_shift, PS_OP_BitwiseLeftShift) FN_BINARY(bitwise_right_shift, PS_OP_BitwiseRightShift)

ZEND_FUNCTION(Skein_where)
{
	zval *a, *b, *c;
	ps_operand o[3];
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(3, 3) Z_PARAM_ZVAL(c) Z_PARAM_ZVAL(a) Z_PARAM_ZVAL(b) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(c, 1, &o[0])) RETURN_THROWS();
	if (!ps_operand_from_zval(a, 2, &o[1])) { release_ops(o, 1); RETURN_THROWS(); }
	if (!ps_operand_from_zval(b, 3, &o[2])) { release_ops(o, 2); RETURN_THROWS(); }
	r = ps_apply1(PS_OP_Where, o, 3, NULL, 0);
	release_ops(o, 3);
	RETURN_EXPR(r);
}

/* Cast: $dtype a DType, or 'q8_1' (llama.cpp's quantisation of an activation, read by a Cast only) */
ZEND_FUNCTION(Skein_cast)
{
	zval *a;
	zend_object *dt = NULL;
	zend_string *fmt = NULL;
	ps_operand o;
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_ZVAL(a)
		Z_PARAM_OBJ_OF_CLASS_OR_STR(dt, buffers_get_class(BUFFERS_CE_DTYPE), fmt)
	ZEND_PARSE_PARAMETERS_END();
	if (fmt && !zend_string_equals_literal(fmt, "q8_1")) { zend_argument_value_error(2, "must be a Buffers\\DType or 'q8_1' (the one block format Skein quantises into)"); RETURN_THROWS(); }
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	at = a_dtype("dtype", fmt ? SK_Q8_1 : buffers_dtype_from_object(dt));
	r = ps_apply1(PS_OP_Cast, &o, 1, &at, 1);
	ps_operand_release(&o);
	RETURN_EXPR(r);
}

ZEND_FUNCTION(Skein_bitcast)
{
	zval *a;
	zend_object *dt;
	ps_operand o;
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_ZVAL(a)
		Z_PARAM_OBJ_OF_CLASS(dt, buffers_get_class(BUFFERS_CE_DTYPE))
	ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	at = a_dtype("dtype", buffers_dtype_from_object(dt));
	r = ps_apply1(PS_OP_Bitcast, &o, 1, &at, 1);
	ps_operand_release(&o);
	RETURN_EXPR(r);
}

/* ---- movement ---- */

ZEND_FUNCTION(Skein_concat)
{
	HashTable *list;
	zend_long axis = 0;
	ps_operand ops[MAX_OPERANDS];
	zval *v;
	uint32_t n = 0;
	int nd = 0;
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(1, 2)
		Z_PARAM_ARRAY_HT(list)
		Z_PARAM_OPTIONAL
		Z_PARAM_LONG(axis)
	ZEND_PARSE_PARAMETERS_END();
	if (!zend_hash_num_elements(list)) { zend_argument_value_error(1, "must contain at least one tensor"); RETURN_THROWS(); }
	if (zend_hash_num_elements(list) > MAX_OPERANDS) { zend_argument_value_error(1, "can contain at most %d tensors", MAX_OPERANDS); RETURN_THROWS(); }
	ZEND_HASH_FOREACH_VAL(list, v) {
		ZVAL_DEREF(v);
		if (!is_tensorish(v)) { zend_argument_type_error(1, "must be a list of Tensors or Expressions, %s given", zend_zval_type_name(v)); goto fail; }
		if (!ps_operand_from_zval(v, 0, &ops[n])) goto fail;
		if (n == 0) nd = ndim_of(v);
		n++;
	} ZEND_HASH_FOREACH_END();
	if (nd == 0) { zend_argument_value_error(1, "must not contain a 0-d tensor: reshape it first (Skein\\Reshape)"); goto fail; }
	if (axis < 0 && nd >= 0) axis += nd;
	if (axis < 0 || (nd >= 0 && axis >= nd)) { zend_argument_value_error(2, "is out of bounds for tensors of %d dimensions", nd); goto fail; }
	at = a_int("axis", axis);
	r = ps_apply1(PS_OP_Concat, ops, n, &at, 1);
	release_ops(ops, n);
	RETURN_EXPR(r);
fail:
	release_ops(ops, n);
	RETURN_THROWS();
}

static void shape_fn(INTERNAL_FUNCTION_PARAMETERS, int op)
{
	zval *a;
	HashTable *shape;
	sk_dim dims[MAXD];
	uint32_t n, minus = 0;
	ps_operand o;
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ZVAL(a) Z_PARAM_ARRAY_HT(shape) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	if (!parse_shape(shape, dims, &n, 2, op == PS_OP_Reshape ? -1 : 0)) { ps_operand_release(&o); RETURN_THROWS(); }
	for (uint32_t i = 0; i < n; i++) if (!dims[i].symbol && dims[i].value == -1) minus++;
	if (minus > 1) { zend_argument_value_error(2, "can contain at most one -1"); release_dims(dims, n); ps_operand_release(&o); RETURN_THROWS(); }
	at = a_dims("shape", dims, n);
	r = ps_apply1(op, &o, 1, &at, 1);
	release_dims(dims, n);
	ps_operand_release(&o);
	RETURN_EXPR(r);
}

ZEND_FUNCTION(Skein_reshape) { shape_fn(INTERNAL_FUNCTION_PARAM_PASSTHRU, PS_OP_Reshape); }
ZEND_FUNCTION(Skein_broadcast_to) { shape_fn(INTERNAL_FUNCTION_PARAM_PASSTHRU, PS_OP_BroadcastTo); }

ZEND_FUNCTION(Skein_permute)
{
	zval *a;
	HashTable *axes;
	int64_t iv[MAXD];
	uint32_t n;
	int nd;
	ps_operand o;
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ZVAL(a) Z_PARAM_ARRAY_HT(axes) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	if (!parse_ints(axes, iv, &n, 2, "axes", ZEND_LONG_MIN)) { ps_operand_release(&o); RETURN_THROWS(); }
	nd = ndim_of(a);
	for (uint32_t i = 0; i < n; i++) if (nd >= 0 && iv[i] < 0 && iv[i] >= -nd) iv[i] += nd;
	at = a_ints("axes", iv, n);
	r = ps_apply1(PS_OP_Permute, &o, 1, &at, 1);
	ps_operand_release(&o);
	RETURN_EXPR(r);
}

ZEND_FUNCTION(Skein_flip)
{
	zval *a, *axis = NULL;
	int64_t iv[MAXD];
	uint32_t n;
	bool all;
	ps_operand o;
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_ZVAL(a) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(axis) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	if (!parse_axes(axis, ndim_of(a), iv, &n, &all, 2)) { ps_operand_release(&o); RETURN_THROWS(); }
	if (all) {
		int nd = ndim_of(a);
		if (nd < 0) { ps_operand_release(&o); zend_argument_value_error(1, "needs a known rank to flip all axes"); RETURN_THROWS(); }
		for (int i = 0; i < nd; i++) iv[i] = i;
		n = (uint32_t)nd;
	}
	at = a_ints("axes", iv, n);
	r = ps_apply1(PS_OP_Flip, &o, 1, &at, 1);
	ps_operand_release(&o);
	RETURN_EXPR(r);
}

/* start/stop of a slice: an int, null, or a 0-d integer tensor */
static bool slice_bound(zval *v, int k, sk_dim *out, int64_t *flags)
{
	ZVAL_DEREF(v);
	memset(out, 0, sizeof *out);
	switch (Z_TYPE_P(v)) {
	case IS_NULL: *flags |= 1 << k; return true;
	case IS_LONG: out->value = Z_LVAL_P(v); return true;
	case IS_OBJECT:
		if (is_tensorish(v)) {
			int dt = -1, nd = -1;

			ps_type_of(v, &dt, &nd, NULL);
			if (nd != 0) { zend_argument_value_error(2, "a dynamic start or stop must be a 0-d tensor"); return false; }
			if (dt >= 0 && !(buffers_dtype_describe(dt)->kind == BUFFERS_KIND_INT || buffers_dtype_describe(dt)->kind == BUFFERS_KIND_UINT)) {
				zend_argument_type_error(2, "a dynamic start or stop must be an integer tensor, %s given", buffers_dtype_describe(dt)->name);
				return false;
			}
			out->symbol = expr_of(v);
			out->value = -1;
			return out->symbol != NULL;
		}
	}
	zend_argument_type_error(2, "start and stop must be int, null or a 0-d integer tensor, %s given", zend_zval_type_name(v));
	return false;
}

ZEND_FUNCTION(Skein_slice)
{
	zval *a, *rng;
	HashTable *ranges;
	sk_dim st[MAXD], sp[MAXD];
	int64_t steps[MAXD], omit[MAXD];
	uint32_t na = 0;
	ps_operand o;
	sk_attr at[4];
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ZVAL(a) Z_PARAM_ARRAY_HT(ranges) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	memset(st, 0, sizeof st);
	memset(sp, 0, sizeof sp);
	ZEND_HASH_FOREACH_VAL(ranges, rng) {
		zval *e[3] = {NULL, NULL, NULL}, *v;
		int64_t flags = 0, step = 1;
		uint32_t k = 0;

		ZVAL_DEREF(rng);
		if (na == MAXD) { zend_argument_value_error(2, "has more than %d ranges", MAXD); goto fail; }
		if (Z_TYPE_P(rng) != IS_ARRAY || zend_hash_num_elements(Z_ARRVAL_P(rng)) > 3) {
			zend_argument_type_error(2, "must be a list of [start, stop, step] arrays (up to three entries each)");
			goto fail;
		}
		ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(rng), v) { e[k++] = v; } ZEND_HASH_FOREACH_END();
		if (e[0]) { if (!slice_bound(e[0], 0, &st[na], &flags)) goto fail; } else flags |= 1;
		if (e[1]) { if (!slice_bound(e[1], 1, &sp[na], &flags)) goto fail; } else flags |= 2;
		if (e[2]) {
			ZVAL_DEREF(e[2]);
			if (Z_TYPE_P(e[2]) == IS_LONG) step = Z_LVAL_P(e[2]);
			else if (Z_TYPE_P(e[2]) != IS_NULL) { zend_argument_type_error(2, "the step must be an int or null"); goto fail; }
		}
		if (step == 0) { zend_argument_value_error(2, "the step cannot be zero"); goto fail; }
		steps[na] = step;
		omit[na] = flags;
		na++;
	} ZEND_HASH_FOREACH_END();
	at[0] = a_dims("start", st, na);
	at[1] = a_dims("stop", sp, na);
	at[2] = a_ints("step", steps, na);
	at[3] = a_ints("omit", omit, na);
	r = ps_apply1(PS_OP_Slice, &o, 1, at, 4);
	release_dims(st, na + (na < MAXD)); release_dims(sp, na + (na < MAXD));
	ps_operand_release(&o);
	RETURN_EXPR(r);
fail:
	release_dims(st, na + (na < MAXD)); release_dims(sp, na + (na < MAXD));
	ps_operand_release(&o);
	RETURN_THROWS();
}

ZEND_FUNCTION(Skein_pad)
{
	zval *a, *value = NULL, *w;
	HashTable *widths;
	int64_t iv[2 * MAXD];
	uint32_t n = 0;
	ps_operand o;
	sk_attr at[2];
	size_t nat = 1;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_ZVAL(a) Z_PARAM_ARRAY_HT(widths) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(value) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	ZEND_HASH_FOREACH_VAL(widths, w) {
		zval *x;
		int k = 0;

		ZVAL_DEREF(w);
		if (n == 2 * MAXD) { zend_argument_value_error(2, "has more than %d pairs", MAXD); goto fail; }
		if (Z_TYPE_P(w) != IS_ARRAY || zend_hash_num_elements(Z_ARRVAL_P(w)) != 2) { zend_argument_type_error(2, "must be a list of [before, after] pairs"); goto fail; }
		ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(w), x) {
			ZVAL_DEREF(x);
			if (Z_TYPE_P(x) != IS_LONG || Z_LVAL_P(x) < 0) { zend_argument_value_error(2, "widths must be non-negative ints"); goto fail; }
			iv[n + k++] = Z_LVAL_P(x);
		} ZEND_HASH_FOREACH_END();
		n += 2;
	} ZEND_HASH_FOREACH_END();
	if (value && !scalar_for_dtype(value, dtype_of(a), 3)) goto fail;
	at[0] = a_ints("widths", iv, n);
	if (value) at[nat++] = a_scalar("value", value);
	r = ps_apply1(PS_OP_Pad, &o, 1, at, nat);
	ps_operand_release(&o);
	RETURN_EXPR(r);
fail:
	ps_operand_release(&o);
	RETURN_THROWS();
}

ZEND_FUNCTION(Skein_update_slice)
{
	zval *a, *b, *s;
	HashTable *start;
	sk_dim st[MAXD];
	uint32_t n = 0;
	ps_operand o[2];
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(3, 3) Z_PARAM_ZVAL(a) Z_PARAM_ZVAL(b) Z_PARAM_ARRAY_HT(start) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o[0])) RETURN_THROWS();
	if (!ps_operand_from_zval(b, 2, &o[1])) { release_ops(o, 1); RETURN_THROWS(); }
	if (o[1].kind) {   /* a scalar is weak: it takes the dtype of the tensor and writes one element */
		if (o[0].kind == 0 && ndim_of(a) < 0) { zend_argument_value_error(2, "a scalar needs a tensor of known rank"); goto fail; }
		if (!scalar_for_dtype(b, o[0].kind ? -1 : dtype_of(a), 2)) goto fail;
	}
	memset(st, 0, sizeof st);
	ZEND_HASH_FOREACH_VAL(start, s) {
		ZVAL_DEREF(s);
		if (n == MAXD) { zend_argument_value_error(3, "has more than %d positions", MAXD); goto fail; }
		if (Z_TYPE_P(s) == IS_LONG) {
			if (Z_LVAL_P(s) < 0) { zend_argument_value_error(3, "positions must not be negative"); goto fail; }
			st[n++].value = Z_LVAL_P(s);
		} else if (is_tensorish(s)) {
			int dt = -1, nd = -1;

			ps_type_of(s, &dt, &nd, NULL);
			if (nd != 0) { zend_argument_value_error(3, "a dynamic position must be a 0-d tensor"); goto fail; }
			if (dt >= 0 && !(buffers_dtype_describe(dt)->kind == BUFFERS_KIND_INT || buffers_dtype_describe(dt)->kind == BUFFERS_KIND_UINT)) { zend_argument_type_error(3, "a dynamic position must be an integer tensor"); goto fail; }
			if (!(st[n].symbol = expr_of(s))) goto fail;
			st[n++].value = -1;
		} else {
			zend_argument_type_error(3, "must be a list of ints and 0-d integer tensors, %s given", zend_zval_type_name(s));
			goto fail;
		}
	} ZEND_HASH_FOREACH_END();
	at = a_dims("start", st, n);
	r = ps_apply1(PS_OP_UpdateSlice, o, 2, &at, 1);
	release_dims(st, n);
	release_ops(o, 2);
	RETURN_EXPR(r);
fail:
	release_dims(st, n);
	release_ops(o, 2);
	RETURN_THROWS();
}

/* ---- reductions, take, creation ---- */

static void reduce_fn(INTERNAL_FUNCTION_PARAMETERS, int op)
{
	zval *a, *axis = NULL;
	bool keep = false, all;
	int64_t iv[MAXD];
	uint32_t n;
	ps_operand o;
	sk_attr at[2];
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_ZVAL(a) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(axis) Z_PARAM_BOOL(keep) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	if (!parse_axes(axis, ndim_of(a), iv, &n, &all, 2)) { ps_operand_release(&o); RETURN_THROWS(); }
	at[0] = a_bool("keepdims", keep);
	at[1] = a_ints("axes", iv, n);
	r = ps_apply1(op, &o, 1, at, all ? 1 : 2);
	ps_operand_release(&o);
	RETURN_EXPR(r);
}

ZEND_FUNCTION(Skein_sum) { reduce_fn(INTERNAL_FUNCTION_PARAM_PASSTHRU, PS_OP_Sum); }
ZEND_FUNCTION(Skein_max) { reduce_fn(INTERNAL_FUNCTION_PARAM_PASSTHRU, PS_OP_Max); }
ZEND_FUNCTION(Skein_prod) { reduce_fn(INTERNAL_FUNCTION_PARAM_PASSTHRU, PS_OP_Prod); }

/* an axis argument checked against a known rank (argno for the message) */
static bool norm_axis(zval *x, zend_long *axis, int argno)
{
	int nd = ndim_of(x);

	if (nd > 0) {
		if (*axis < -nd || *axis >= nd) { zend_argument_value_error(argno, "axis " ZEND_LONG_FMT " is out of bounds for a tensor of %d dimensions", *axis, nd); return false; }
		if (*axis < 0) *axis += nd;
	}
	return true;
}

ZEND_FUNCTION(Skein_take)
{
	zval *a, *b;
	zend_long axis = 0;
	ps_operand o[2];
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_ZVAL(a) Z_PARAM_ZVAL(b) Z_PARAM_OPTIONAL Z_PARAM_LONG(axis) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o[0])) RETURN_THROWS();
	if (!ps_operand_from_zval(b, 2, &o[1])) { release_ops(o, 1); RETURN_THROWS(); }
	if (!norm_axis(a, &axis, 3)) { release_ops(o, 2); RETURN_THROWS(); }
	at = a_int("axis", axis);
	r = ps_apply1(PS_OP_Take, o, 2, &at, 1);
	release_ops(o, 2);
	RETURN_EXPR(r);
}

static void named(zval *return_value, int op, zval **zs, uint32_t nz, const sk_attr *at, size_t nat, uint32_t nout);

/* Topk: the values and the indices, one node of two results */
ZEND_FUNCTION(Skein_topk)
{
	zval *a;
	zend_long k, axis = -1;
	bool largest = true;

	ZEND_PARSE_PARAMETERS_START(2, 4) Z_PARAM_ZVAL(a) Z_PARAM_LONG(k) Z_PARAM_OPTIONAL Z_PARAM_LONG(axis) Z_PARAM_BOOL(largest) ZEND_PARSE_PARAMETERS_END();
	if (!norm_axis(a, &axis, 3)) RETURN_THROWS();
	zval *zs[1] = { a };
	sk_attr at[3] = { a_int("k", k), a_int("axis", axis), a_bool("largest", largest) };
	named(return_value, PS_OP_Topk, zs, 1, at, 3, 2);
}

/* Dim: dimension $axis of $x (negative: from the end) */
ZEND_FUNCTION(Skein_dim)
{
	zval *a;
	zend_long axis;
	ps_operand o;
	sk_expr *r = NULL;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ZVAL(a) Z_PARAM_LONG(axis) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	if (!o.e) { ps_operand_release(&o); zend_argument_type_error(1, "must be a Buffers\\Tensor or a Skein\\Expression"); RETURN_THROWS(); }
	if (!norm_axis(a, &axis, 2)) { ps_operand_release(&o); RETURN_THROWS(); }
	if (sk_expr_dim(o.e, (int32_t)axis, &r) != SK_OK) { ps_operand_release(&o); ps_throw(); RETURN_THROWS(); }
	ps_operand_release(&o);
	RETURN_EXPR(r);
}

/* Constant: a scalar node */
ZEND_FUNCTION(Skein_constant)
{
	zval *a;
	ps_operand o;
	sk_expr *r = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ZVAL(a) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	if (o.e) { ps_operand_release(&o); zend_argument_type_error(1, "must be an int, a float or a bool"); RETURN_THROWS(); }
	sk_operand v = ps_operand_value(&o);
	if (sk_expr_scalar(ps_ctx(), &v, &r) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	RETURN_EXPR(r);
}

ZEND_FUNCTION(Skein_full)
{
	HashTable *shape;
	zval *value;
	zend_object *dt = NULL;
	sk_dim dims[MAXD];
	uint32_t n;
	int dtype;
	sk_attr at[3];
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(2, 3)
		Z_PARAM_ARRAY_HT(shape)
		Z_PARAM_ZVAL(value)
		Z_PARAM_OPTIONAL
		Z_PARAM_OBJ_OF_CLASS_OR_NULL(dt, buffers_get_class(BUFFERS_CE_DTYPE))
	ZEND_PARSE_PARAMETERS_END();
	if (!parse_shape(shape, dims, &n, 1, 0)) RETURN_THROWS();
	ZVAL_DEREF(value);
	dtype = dt ? buffers_dtype_from_object(dt) : Z_TYPE_P(value) == IS_DOUBLE ? BUFFERS_DT_FLOAT64 : Z_TYPE_P(value) == IS_LONG ? BUFFERS_DT_INT64 : BUFFERS_DT_BOOL;
	if (!scalar_for_dtype(value, dtype, 2)) { release_dims(dims, n); RETURN_THROWS(); }
	at[0] = a_dims("shape", dims, n);
	at[1] = a_scalar("value", value);
	at[2] = a_dtype("dtype", dtype);
	r = ps_apply1(PS_OP_Full, NULL, 0, at, 3);
	release_dims(dims, n);
	RETURN_EXPR(r);
}

ZEND_FUNCTION(Skein_arange)
{
	zval *zs, *ze = NULL, *zp = NULL, *v[3];
	zend_object *dt = NULL;
	ps_operand ops[3];
	uint32_t n = 0;
	bool is_float = false;
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(1, 4)
		Z_PARAM_ZVAL(zs)
		Z_PARAM_OPTIONAL
		Z_PARAM_ZVAL(ze)
		Z_PARAM_ZVAL(zp)
		Z_PARAM_OBJ_OF_CLASS_OR_NULL(dt, buffers_get_class(BUFFERS_CE_DTYPE))
	ZEND_PARSE_PARAMETERS_END();
	if (ze && Z_TYPE_P(ze) == IS_NULL) ze = NULL;
	if (ze) { v[0] = zs; v[1] = ze; } else { v[0] = NULL; v[1] = zs; }
	v[2] = zp;
	for (int k = 0; k < 3; k++) {
		zval *x = v[k];

		if (!x) {   /* defaults: start 0, step 1 */
			memset(&ops[n], 0, sizeof ops[n]);
			ops[n].kind = 2;
			ops[n].i = k == 0 ? 0 : 1;
			ops[n].d = (double)ops[n].i;
			n++;
			continue;
		}
		ZVAL_DEREF(x);
		if (Z_TYPE_P(x) == IS_DOUBLE) is_float = true;
		if (Z_TYPE_P(x) == IS_LONG || Z_TYPE_P(x) == IS_DOUBLE) { if (!ps_operand_from_zval(x, 0, &ops[n])) goto fail; n++; continue; }
		if (is_tensorish(x)) {
			int d = -1, nd = -1;

			ps_type_of(x, &d, &nd, NULL);
			if (nd != 0 || (d >= 0 && !(buffers_dtype_describe(d)->kind == BUFFERS_KIND_INT || buffers_dtype_describe(d)->kind == BUFFERS_KIND_UINT))) {
				zend_argument_type_error(k + 1 - (k < 2 && !ze ? 1 : 0), "a dynamic bound must be a 0-d integer tensor");
				goto fail;
			}
			if (!ps_operand_from_zval(x, 0, &ops[n])) goto fail;
			n++;
			continue;
		}
		zend_argument_type_error(k == 2 ? 3 : k + 1 - (ze ? 0 : 1), "must be of type int|float|Tensor|Expression, %s given", zend_zval_type_name(x));
		goto fail;
	}
	if (dt) {
		const buffers_dtype_desc *d = buffers_dtype_describe(buffers_dtype_from_object(dt));
		bool di = d->kind == BUFFERS_KIND_INT || d->kind == BUFFERS_KIND_UINT;

		if (!di && d->kind != BUFFERS_KIND_FLOAT) { zend_argument_type_error(4, "must be an integer or floating point type"); goto fail; }
		if (di && is_float) { zend_argument_type_error(4, "cannot be an integer type when an argument is a float"); goto fail; }
	}
	if (ops[2].kind && (ops[2].kind == 3 ? ops[2].d == 0 : ops[2].i == 0)) { zend_argument_value_error(3, "must not be zero"); goto fail; }
	at = a_dtype("dtype", dt ? buffers_dtype_from_object(dt) : -1);
	r = ps_apply1(PS_OP_Arange, ops, 3, &at, dt ? 1 : 0);
	release_ops(ops, n);
	RETURN_EXPR(r);
fail:
	release_ops(ops, n);
	RETURN_THROWS();
}

static void scatter(INTERNAL_FUNCTION_PARAMETERS, int op)
{
	zval *a, *b, *c;
	zend_long axis = 0;
	ps_operand o[3];
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(3, 4) Z_PARAM_ZVAL(a) Z_PARAM_ZVAL(b) Z_PARAM_ZVAL(c) Z_PARAM_OPTIONAL Z_PARAM_LONG(axis) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o[0])) RETURN_THROWS();
	if (!ps_operand_from_zval(b, 2, &o[1])) { release_ops(o, 1); RETURN_THROWS(); }
	if (!ps_operand_from_zval(c, 3, &o[2])) { release_ops(o, 2); RETURN_THROWS(); }
	if (!norm_axis(a, &axis, 4)) { release_ops(o, 3); RETURN_THROWS(); }
	at = a_int("axis", axis);
	r = ps_apply1(op, o, 3, &at, 1);
	release_ops(o, 3);
	RETURN_EXPR(r);
}
ZEND_FUNCTION(Skein_scatter_add) { scatter(INTERNAL_FUNCTION_PARAM_PASSTHRU, PS_OP_ScatterAdd); }
ZEND_FUNCTION(Skein_scatter_max) { scatter(INTERNAL_FUNCTION_PARAM_PASSTHRU, PS_OP_ScatterMax); }
ZEND_FUNCTION(Skein_scatter_min) { scatter(INTERNAL_FUNCTION_PARAM_PASSTHRU, PS_OP_ScatterMin); }

/* ---- indexing and operators ---- */

zend_object *ps_index(zend_object *self, zend_long i)
{
	sk_expr *e = ps_expr_from(self)->e, *r;
	sk_expr_info info;
	ps_operand o[2];
	sk_attr at;

	sk_expr_get_info(e, &info);
	if (info.ndim < 0) { zend_throw_error(NULL, "Cannot index an Expression of unknown rank"); return NULL; }
	if (info.ndim == 0) { zend_throw_error(NULL, "Cannot index a 0-d Expression"); return NULL; }
	if (i < 0 || (info.dims[0].value >= 0 && i >= info.dims[0].value)) {
		if (info.dims[0].value >= 0) zend_value_error("Index " ZEND_LONG_FMT " is out of range for an axis of length %" PRId64, i, info.dims[0].value);
		else zend_value_error("Index " ZEND_LONG_FMT " is out of range", i);
		return NULL;
	}
	memset(o, 0, sizeof o);
	o[0].e = e;
	o[1].kind = 2; o[1].i = i; o[1].d = (double)i;
	at = a_int("axis", 0);
	r = ps_apply1(PS_OP_Take, o, 2, &at, 1);
	if (!r) return NULL;
	zend_object *obj = ps_expr_object(r);
	sk_expr_release(r);
	return obj;
}

/* ---- PHP's operators (docs/design/semantics.md; the rules of ext-buffers' docs/arithmetic.md, built lazily) ---- */

enum { CLS_NONE, CLS_BOOL, CLS_INT, CLS_FLOAT };
static int operand_class(int dt)
{
	switch (dt) {
	case BUFFERS_SCALAR_BOOL: case BUFFERS_DT_BOOL: return CLS_BOOL;
	case BUFFERS_SCALAR_INT: case BUFFERS_DT_INT8: case BUFFERS_DT_INT16: case BUFFERS_DT_INT32: case BUFFERS_DT_INT64:
	case BUFFERS_DT_UINT8: case BUFFERS_DT_UINT16: case BUFFERS_DT_UINT32: case BUFFERS_DT_UINT64: return CLS_INT;
	case BUFFERS_SCALAR_FLOAT: case BUFFERS_DT_FLOAT16: case BUFFERS_DT_BFLOAT16: case BUFFERS_DT_FLOAT32: case BUFFERS_DT_FLOAT64: return CLS_FLOAT;
	}
	return CLS_NONE;
}
static const char *op_symbol(uint8_t op)
{
	switch (op) {
	case ZEND_ADD: return "+"; case ZEND_SUB: return "-"; case ZEND_MUL: return "*"; case ZEND_DIV: return "/"; case ZEND_MOD: return "%";
	case ZEND_POW: return "**"; case ZEND_SL: return "<<"; case ZEND_SR: return ">>"; case ZEND_BW_AND: return "&"; case ZEND_BW_OR: return "|";
	case ZEND_BW_XOR: return "^"; case ZEND_BW_NOT: return "~";
	}
	return "?";
}
static const char *operand_name(int dt)
{
	switch (dt) {
	case BUFFERS_SCALAR_INT: return "int";
	case BUFFERS_SCALAR_FLOAT: return "float";
	case BUFFERS_SCALAR_BOOL: return "bool";
	}
	return buffers_dtype_describe(dt) ? buffers_dtype_describe(dt)->name : sk_dtype_name((sk_dtype)dt);
}
/* why buffers_dtype_promote() said no: ext-buffers' TypeError, word for word */
static void promote_error(uint8_t op, int a, int b)
{
	int ca = operand_class(a), cb = op == ZEND_BW_NOT ? ca : operand_class(b);
	const char *sym = op_symbol(op);
	int bad = ca == CLS_NONE && a >= 0 ? a : cb == CLS_NONE && b >= 0 ? b : -1;

	if (bad >= 0) zend_type_error("Unsupported operand dtype for %s: %s has no arithmetic; convert() it to a numeric dtype first", sym, operand_name(bad));
	else if (op == ZEND_BW_NOT) zend_type_error("Unsupported operand dtype for ~: %s (integer and Bool tensors only)", operand_name(a));
	else if ((ca == CLS_BOOL) != (cb == CLS_BOOL)) zend_type_error("Unsupported operand dtypes for %s: %s and %s (Bool combines only with Bool; convert() to an integer dtype)", sym, operand_name(a), operand_name(b));
	else if (ca == CLS_BOOL) zend_type_error("Unsupported operand dtypes for %s: %s and %s (Bool supports only & | ^ ~; convert() to an integer dtype for arithmetic)", sym, operand_name(a), operand_name(b));
	else if ((op == ZEND_BW_AND || op == ZEND_BW_OR || op == ZEND_BW_XOR || op == ZEND_SL || op == ZEND_SR) && (ca == CLS_FLOAT || cb == CLS_FLOAT)) zend_type_error("Unsupported operand dtypes for %s: %s and %s (bitwise operators and shifts need integer operands)", sym, operand_name(a), operand_name(b));
	else zend_type_error("Unsupported operand dtypes for %s: %s and %s have no common dtype; convert() one of them", sym, operand_name(a), operand_name(b));
}
static bool int_fits(zend_long v, int dt)
{
	switch (dt) {
	case BUFFERS_DT_INT8: return v >= INT8_MIN && v <= INT8_MAX;
	case BUFFERS_DT_INT16: return v >= INT16_MIN && v <= INT16_MAX;
	case BUFFERS_DT_INT32: return v >= INT32_MIN && v <= INT32_MAX;
	case BUFFERS_DT_UINT8: return v >= 0 && v <= UINT8_MAX;
	case BUFFERS_DT_UINT16: return v >= 0 && v <= UINT16_MAX;
	case BUFFERS_DT_UINT32: return v >= 0 && v <= (zend_long)UINT32_MAX;
	case BUFFERS_DT_UINT64: return v >= 0;
	}
	return true;
}
static int signed_of(int dt)
{
	switch (dt) {
	case BUFFERS_DT_UINT8: return BUFFERS_DT_INT8;
	case BUFFERS_DT_UINT16: return BUFFERS_DT_INT16;
	case BUFFERS_DT_UINT32: return BUFFERS_DT_INT32;
	case BUFFERS_DT_UINT64: return BUFFERS_DT_INT64;
	}
	return dt;
}

/* the dtype of an operand for buffers_dtype_promote(): BUFFERS_SCALAR_* of a PHP scalar, the node's dtype, or -1 if not declared */
static int operand_dtype(const ps_operand *o)
{
	sk_expr_info info;

	switch (o->kind) {
	case 1: return BUFFERS_SCALAR_BOOL;
	case 2: return BUFFERS_SCALAR_INT;
	case 3: return BUFFERS_SCALAR_FLOAT;
	}
	sk_expr_get_info(o->e, &info);
	return info.dtype < 0 || SK_DTYPE_IS_QUANT(info.dtype) ? -1 : (int)info.dtype;
}

static sk_expr *cast_to(sk_expr *e, int dt)
{
	ps_operand o;
	sk_attr at = a_dtype("dtype", dt);

	memset(&o, 0, sizeof o);
	o.e = e;
	return ps_apply1(PS_OP_Cast, &o, 1, &at, 1);
}

static bool is_complex_dt(int dt) { return dt == BUFFERS_DT_COMPLEX32 || dt == BUFFERS_DT_COMPLEX64 || dt == BUFFERS_DT_COMPLEX128 || dt == BUFFERS_DT_BCOMPLEX32; }

/* the dtype of + - * / ** with a complex operand (a PHP scalar takes the tensor's dtype; two tensors: libskein's promotion); -1 when neither is
 * complex; -2 after throwing (%, bitwise operators and shifts: complex numbers have no order or bits; Bool with a complex) */
static int complex_operands(uint8_t opcode, const int *dt, int n)
{
	if (!is_complex_dt(dt[0]) && (n == 1 || !is_complex_dt(dt[1]))) return -1;
	if (n == 1 || !(opcode == ZEND_ADD || opcode == ZEND_SUB || opcode == ZEND_MUL || opcode == ZEND_DIV || opcode == ZEND_POW)) {
		zend_type_error("Unsupported operand dtype for %s: complex tensors take + - * / and ** (%% and the bitwise operators need real or integer operands)", op_symbol(opcode));
		return -2;
	}
	for (int i = 0; i < 2; i++) if (dt[i] == BUFFERS_DT_BOOL || dt[i] == BUFFERS_SCALAR_BOOL) {
		zend_type_error("Unsupported operand dtypes for %s: %s and %s (Bool combines only with Bool; convert() to a numeric dtype)", op_symbol(opcode), operand_name(dt[0]), operand_name(dt[1]));
		return -2;
	}
	for (int i = 0; i < 2; i++) if (dt[i] >= 0 && !is_complex_dt(dt[i]) && buffers_dtype_promote(dt[i], dt[i], ZEND_ADD) < 0) {   /* (a storage dtype: packed integers, the 8-, 6- and 4-bit floats) */
		zend_type_error("Unsupported operand dtypes for %s: %s and %s (%s has no arithmetic; convert() it to a numeric dtype first)", op_symbol(opcode), operand_name(dt[0]), operand_name(dt[1]), operand_name(dt[i]));
		return -2;
	}
	if (dt[0] < 0) return dt[1];   /* (a PHP scalar: BUFFERS_SCALAR_*) */
	if (dt[1] < 0) return dt[0];
	sk_dtype r;
	if (sk_dtype_promote((sk_dtype)dt[0], (sk_dtype)dt[1], &r) != SK_OK) { ps_throw(); return -2; }
	return (int)r;
}

/* the operation of `op1 opcode op2` (op2 unused for ~); NULL after throwing, or without throwing when an operand is not one Skein takes (PHP's
 * own TypeError follows). The result has buffers_dtype_promote()'s dtype when the operands' dtypes are declared. */
static sk_expr *operator_expr(uint8_t opcode, zval *op1, zval *op2)
{
	int op, n = opcode == ZEND_BW_NOT ? 1 : 2, dt[2] = { -1, -1 }, rt = -1;
	ps_operand o[2];
	sk_expr *r = NULL;

	switch (opcode) {
	case ZEND_ADD: op = PS_OP_Add; break;
	case ZEND_SUB: op = PS_OP_Sub; break;
	case ZEND_MUL: op = PS_OP_Mul; break;
	case ZEND_DIV: op = PS_OP_Div; break;
	case ZEND_MOD: op = PS_OP_Fmod; break;
	case ZEND_POW: op = PS_OP_Pow; break;
	case ZEND_SL: op = PS_OP_BitwiseLeftShift; break;
	case ZEND_SR: op = PS_OP_BitwiseRightShift; break;
	case ZEND_BW_AND: op = PS_OP_BitwiseAnd; break;
	case ZEND_BW_OR: op = PS_OP_BitwiseOr; break;
	case ZEND_BW_XOR: op = PS_OP_BitwiseXor; break;
	case ZEND_BW_NOT: op = PS_OP_BitwiseXor; break;
	default: return NULL;
	}
	if (!ps_operand_from_zval(op1, 0, &o[0])) return NULL;
	if (n == 2 && !ps_operand_from_zval(op2, 0, &o[1])) { release_ops(o, 1); return NULL; }
	for (int i = 0; i < n; i++) dt[i] = operand_dtype(&o[i]);
	if (dt[0] != -1 && (n == 1 || dt[1] != -1)) {
		rt = complex_operands(opcode, dt, n);   /* (widen round 15) ext-buffers has no complex arithmetic; libskein has */
		if (rt == -1) rt = buffers_dtype_promote(dt[0], n == 2 ? dt[1] : dt[0], opcode);
		if (rt == -2) { release_ops(o, n); return NULL; }
		if (rt < 0) { promote_error(opcode, dt[0], n == 2 ? dt[1] : -1); release_ops(o, n); return NULL; }
		for (int i = 0; i < n; i++) {
			if (o[i].kind == 2 && operand_class(rt) == CLS_INT && !int_fits(o[i].i, rt)) {
				zend_value_error("Operand " ZEND_LONG_FMT " does not fit the dtype %s of the other operand", o[i].i, operand_name(rt));
				release_ops(o, n);
				return NULL;
			}
		}
		for (int i = 0; i < n; i++) {   /* a tensor operand in the dtype of the computation (an integer one of `/`: rounded once to the float) */
			if (!o[i].kind && dt[i] != rt) {
				sk_expr *c = cast_to(o[i].e, rt);
				if (!c) { release_ops(o, n); return NULL; }
				sk_expr_release(o[i].e);
				o[i].e = c;
			}
		}
	}
	if (opcode == ZEND_BW_NOT) {   /* ~x: x ^ -1 (an unsigned x through its signed twin, which casts wrap); ~ of a Bool: x ^ true */
		int st = rt >= 0 ? signed_of(rt) : -1;
		if (st != rt) {
			sk_expr *c = cast_to(o[0].e, st);
			if (!c) { release_ops(o, 1); return NULL; }
			sk_expr_release(o[0].e);
			o[0].e = c;
		}
		memset(&o[1], 0, sizeof o[1]);
		if (rt == BUFFERS_DT_BOOL) { o[1].kind = 1; o[1].i = 1; o[1].d = 1; }
		else { o[1].kind = 2; o[1].i = -1; o[1].d = -1; }
		r = ps_apply1(op, o, 2, NULL, 0);
		if (r && st != rt) { sk_expr *c = cast_to(r, rt); sk_expr_release(r); r = c; }
		release_ops(o, 1);
		return r;
	}
	if (op == PS_OP_Mul && !o[0].kind && o[1].kind == 2 && o[1].i == -1 && dt[0] != BUFFERS_DT_BOOL) {
		r = ps_apply1(PS_OP_Neg, o, 1, NULL, 0);   /* PHP compiles -$x as $x * -1 */
	} else {
		r = ps_apply1(op, o, 2, NULL, 0);
	}
	release_ops(o, 2);
	return r;
}

zend_result ps_operator(uint8_t opcode, zval *result, zval *op1, zval *op2)
{
	sk_expr *r = operator_expr(opcode, op1, op2);

	if (!r) {
		/* ext-buffers' convention: a binary operator that threw returns FAILURE (PHP then adds no TypeError of its own; a failed `$a op= ...`
		 * leaves $a unchanged); the unary ~ returns SUCCESS after throwing (PHP would otherwise add its own error) */
		if (EG(exception) && opcode == ZEND_BW_NOT) { ZVAL_NULL(result); return SUCCESS; }
		return FAILURE;
	}
	ZVAL_OBJ(result, ps_expr_object_as(r, PS_OP_Add));
	sk_expr_release(r);
	return SUCCESS;
}

/* ---- the named operations ---- */

static sk_attr a_float(const char *name, double v) { sk_attr a; memset(&a, 0, sizeof a); a.name = name; a.kind = SK_ATTR_FLOAT; a.u.f = v; return a; }

/* sk_apply() of a named operation on the operands (NULL entries are left out: absent optional operands, which come last); one result as an
 * Expression, several as a list */
static void named(zval *return_value, int op, zval **zs, uint32_t nz, const sk_attr *at, size_t nat, uint32_t nout)
{
	ps_operand o[12];
	sk_operand v[12];
	sk_expr *out[4] = { NULL };
	uint32_t n = 0;
	sk_context *ctx = ps_ctx();

	for (uint32_t i = 0; i < nz; i++) {
		if (!zs[i] || Z_TYPE_P(zs[i]) == IS_NULL) continue;
		if (!ps_operand_from_zval(zs[i], i + 1, &o[n])) { release_ops(o, n); RETURN_THROWS(); }
		v[n] = ps_operand_value(&o[n]);
		n++;
	}
	if (sk_apply(ctx, PSG(ops)[op], v, n, at, nat, out, nout) != SK_OK) { release_ops(o, n); ps_throw(); RETURN_THROWS(); }
	release_ops(o, n);
	if (nout == 1) RETURN_EXPR(out[0]);
	array_init_size(return_value, nout);
	for (uint32_t k = 0; k < nout; k++) { add_next_index_object(return_value, ps_expr_object(out[k])); sk_expr_release(out[k]); }
}

ZEND_FUNCTION(Skein_rms_norm)
{
	zval *x, *w = NULL;
	double eps = 1e-6;
	bool offset = false, before = false;

	ZEND_PARSE_PARAMETERS_START(1, 5) Z_PARAM_ZVAL(x) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(w) Z_PARAM_DOUBLE(eps) Z_PARAM_BOOL(offset) Z_PARAM_BOOL(before) ZEND_PARSE_PARAMETERS_END();
	zval *zs[2] = { x, w };
	sk_attr at[3] = { a_float("eps", eps), a_bool("offset", offset), a_bool("cast_before_scale", before) };
	named(return_value, PS_OP_RmsNorm, zs, 2, at, 3, 1);
}

/* an int, or [int, int] (height, width), as conv2d's stride, padding and dilation */
static bool hw_pair(zval *z, uint32_t arg, zend_long *h, zend_long *w)
{
	if (Z_TYPE_P(z) == IS_LONG) { *h = *w = Z_LVAL_P(z); return true; }
	if (Z_TYPE_P(z) == IS_ARRAY && zend_hash_num_elements(Z_ARRVAL_P(z)) == 2) {
		zval *a = zend_hash_index_find(Z_ARRVAL_P(z), 0), *b = zend_hash_index_find(Z_ARRVAL_P(z), 1);
		if (a && b && Z_TYPE_P(a) == IS_LONG && Z_TYPE_P(b) == IS_LONG) { *h = Z_LVAL_P(a); *w = Z_LVAL_P(b); return true; }
	}
	zend_argument_type_error(arg, "must be of type int or a list of two ints ([height, width])");
	return false;
}

ZEND_FUNCTION(Skein_conv2d)
{
	zval *x, *w, *b = NULL, *stride = NULL, *padding = NULL, *dilation = NULL;
	zend_long groups = 1, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;

	ZEND_PARSE_PARAMETERS_START(2, 7) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(w) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(b) Z_PARAM_ZVAL(stride) Z_PARAM_ZVAL(padding) Z_PARAM_ZVAL(dilation) Z_PARAM_LONG(groups) ZEND_PARSE_PARAMETERS_END();
	if ((stride && !hw_pair(stride, 4, &sh, &sw)) || (padding && !hw_pair(padding, 5, &ph, &pw)) || (dilation && !hw_pair(dilation, 6, &dh, &dw))) RETURN_THROWS();
	zval *zs[3] = { x, w, b };
	sk_attr at[7] = { a_int("stride_h", sh), a_int("stride_w", sw), a_int("pad_h", ph), a_int("pad_w", pw), a_int("dilation_h", dh), a_int("dilation_w", dw), a_int("groups", groups) };
	named(return_value, PS_OP_Conv2d, zs, 3, at, 7, 1);
}

ZEND_FUNCTION(Skein_conv2d_grad)
{
	zval *dy, *x, *w, *stride = NULL, *padding = NULL, *dilation = NULL;
	zend_long groups = 1, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;

	ZEND_PARSE_PARAMETERS_START(3, 7) Z_PARAM_ZVAL(dy) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(w) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(stride) Z_PARAM_ZVAL(padding) Z_PARAM_ZVAL(dilation) Z_PARAM_LONG(groups) ZEND_PARSE_PARAMETERS_END();
	if ((stride && !hw_pair(stride, 4, &sh, &sw)) || (padding && !hw_pair(padding, 5, &ph, &pw)) || (dilation && !hw_pair(dilation, 6, &dh, &dw))) RETURN_THROWS();
	zval *zs[3] = { dy, x, w };
	sk_attr at[7] = { a_int("stride_h", sh), a_int("stride_w", sw), a_int("pad_h", ph), a_int("pad_w", pw), a_int("dilation_h", dh), a_int("dilation_w", dw), a_int("groups", groups) };
	named(return_value, PS_OP_Conv2dGrad, zs, 3, at, 7, 2);
}

ZEND_FUNCTION(Skein_batch_norm)
{
	zval *x, *w = NULL, *b = NULL;
	double eps = 1e-5;

	ZEND_PARSE_PARAMETERS_START(1, 4) Z_PARAM_ZVAL(x) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(w) Z_PARAM_ZVAL_OR_NULL(b) Z_PARAM_DOUBLE(eps) ZEND_PARSE_PARAMETERS_END();
	if ((!w || Z_TYPE_P(w) == IS_NULL) && b && Z_TYPE_P(b) != IS_NULL) { zend_argument_value_error(3, "needs a weight (pass ones for none)"); RETURN_THROWS(); }
	zval *zs[3] = { x, w, b };
	sk_attr at[1] = { a_float("eps", eps) };
	named(return_value, PS_OP_BatchNorm, zs, 3, at, 1, 3);
}

ZEND_FUNCTION(Skein_batch_norm_grad)
{
	zval *dy, *x, *w, *b;
	double eps = 1e-5;

	ZEND_PARSE_PARAMETERS_START(4, 5) Z_PARAM_ZVAL(dy) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(w) Z_PARAM_ZVAL(b) Z_PARAM_OPTIONAL Z_PARAM_DOUBLE(eps) ZEND_PARSE_PARAMETERS_END();
	zval *zs[4] = { dy, x, w, b };
	sk_attr at[1] = { a_float("eps", eps) };
	named(return_value, PS_OP_BatchNormGrad, zs, 4, at, 1, 3);
}

ZEND_FUNCTION(Skein_layer_norm_grad)
{
	zval *dy, *x, *w, *b;
	double eps = 1e-5;

	ZEND_PARSE_PARAMETERS_START(4, 5) Z_PARAM_ZVAL(dy) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(w) Z_PARAM_ZVAL(b) Z_PARAM_OPTIONAL Z_PARAM_DOUBLE(eps) ZEND_PARSE_PARAMETERS_END();
	zval *zs[4] = { dy, x, w, b };
	sk_attr at[1] = { a_float("eps", eps) };
	named(return_value, PS_OP_LayerNormGrad, zs, 4, at, 1, 3);
}

ZEND_FUNCTION(Skein_gelu_grad)
{
	zval *zs[2];
	bool approximate = false;

	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_OPTIONAL Z_PARAM_BOOL(approximate) ZEND_PARSE_PARAMETERS_END();
	sk_attr at[1] = { a_bool("approximate", approximate) };
	named(return_value, PS_OP_GeluGrad, zs, 2, at, 1, 1);
}

ZEND_FUNCTION(Skein_group_norm)
{
	zval *x, *w = NULL, *b = NULL;
	zend_long groups;
	double eps = 1e-5;

	ZEND_PARSE_PARAMETERS_START(2, 5) Z_PARAM_ZVAL(x) Z_PARAM_LONG(groups) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(w) Z_PARAM_ZVAL_OR_NULL(b) Z_PARAM_DOUBLE(eps) ZEND_PARSE_PARAMETERS_END();
	if ((!w || Z_TYPE_P(w) == IS_NULL) && b && Z_TYPE_P(b) != IS_NULL) { zend_argument_value_error(4, "needs a weight (pass ones for none)"); RETURN_THROWS(); }
	zval *zs[3] = { x, w, b };
	sk_attr at[2] = { a_int("groups", groups), a_float("eps", eps) };
	named(return_value, PS_OP_GroupNorm, zs, 3, at, 2, 1);
}

ZEND_FUNCTION(Skein_layer_norm)
{
	zval *x, *w = NULL, *b = NULL;
	double eps = 1e-5;

	ZEND_PARSE_PARAMETERS_START(1, 4) Z_PARAM_ZVAL(x) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(w) Z_PARAM_ZVAL_OR_NULL(b) Z_PARAM_DOUBLE(eps) ZEND_PARSE_PARAMETERS_END();
	if ((!w || Z_TYPE_P(w) == IS_NULL) && b && Z_TYPE_P(b) != IS_NULL) { zend_argument_value_error(3, "needs a weight (pass ones for none)"); RETURN_THROWS(); }
	zval *zs[3] = { x, w, b };
	sk_attr at[1] = { a_float("eps", eps) };
	named(return_value, PS_OP_LayerNorm, zs, 3, at, 1, 1);
}

ZEND_FUNCTION(Skein_softmax)
{
	zval *x;
	zend_long axis = -1;

	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_ZVAL(x) Z_PARAM_OPTIONAL Z_PARAM_LONG(axis) ZEND_PARSE_PARAMETERS_END();
	sk_attr at[1] = { a_int("axis", axis) };
	named(return_value, PS_OP_Softmax, &x, 1, at, 1, 1);
}

/* cross_entropy's $reduction and $ignoreIndex as its attributes; false after throwing */
static bool cross_entropy_attrs(zend_string *red, bool ig_null, zend_long ig, uint32_t argno, sk_attr *at)
{
	int64_t r = !red || zend_string_equals_literal(red, "mean") ? 0 : zend_string_equals_literal(red, "sum") ? 1 : zend_string_equals_literal(red, "none") ? 2 : -1;
	if (r < 0) { zend_argument_value_error(argno, "must be 'mean', 'sum' or 'none'"); return false; }
	at[0] = a_int("reduction", r);
	at[1] = a_int("ignore_index", ig_null ? SK_NO_IGNORE_INDEX : ig);
	return true;
}

ZEND_FUNCTION(Skein_cross_entropy)
{
	zval *zs[2];
	zend_string *red = NULL;
	zend_long ig = 0;
	bool ig_null = true;
	sk_attr at[2];

	ZEND_PARSE_PARAMETERS_START(2, 4) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_OPTIONAL Z_PARAM_STR(red) Z_PARAM_LONG_OR_NULL(ig, ig_null) ZEND_PARSE_PARAMETERS_END();
	if (!cross_entropy_attrs(red, ig_null, ig, 3, at)) RETURN_THROWS();
	named(return_value, PS_OP_CrossEntropy, zs, 2, at, 2, 1);
}

ZEND_FUNCTION(Skein_silu)
{
	zval *x;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ZVAL(x) ZEND_PARSE_PARAMETERS_END();
	named(return_value, PS_OP_Silu, &x, 1, NULL, 0, 1);
}

ZEND_FUNCTION(Skein_gelu)
{
	zval *x;
	bool approx = false;

	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_ZVAL(x) Z_PARAM_OPTIONAL Z_PARAM_BOOL(approx) ZEND_PARSE_PARAMETERS_END();
	sk_attr at[1] = { a_bool("approximate", approx) };
	named(return_value, PS_OP_Gelu, &x, 1, at, 1, 1);
}

ZEND_FUNCTION(Skein_softplus)
{
	zval *x;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ZVAL(x) ZEND_PARSE_PARAMETERS_END();
	named(return_value, PS_OP_Softplus, &x, 1, NULL, 0, 1);
}

ZEND_FUNCTION(Skein_clamp)
{
	zval *x;
	double lo = -INFINITY, hi = INFINITY;
	bool lo_null = true, hi_null = true;

	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_ZVAL(x) Z_PARAM_OPTIONAL Z_PARAM_DOUBLE_OR_NULL(lo, lo_null) Z_PARAM_DOUBLE_OR_NULL(hi, hi_null) ZEND_PARSE_PARAMETERS_END();
	sk_attr at[2] = { a_float("min", lo_null ? -INFINITY : lo), a_float("max", hi_null ? INFINITY : hi) };
	named(return_value, PS_OP_Clamp, &x, 1, at, 2, 1);
}

/* rope's $scaling: its freq_factors operand (or NULL) and attn_factor */
static bool rope_scaling(HashTable *scaling, uint32_t argno, zval **ff, double *af)
{
	zval *z;
	zend_string *k;

	*ff = NULL;
	*af = 1.0;
	if (scaling) ZEND_HASH_FOREACH_STR_KEY_VAL(scaling, k, z) {
		if (k && zend_string_equals_literal(k, "freq_factors")) *ff = z;
		else if (k && zend_string_equals_literal(k, "attn_factor") && (Z_TYPE_P(z) == IS_DOUBLE || Z_TYPE_P(z) == IS_LONG)) *af = zval_get_double(z);
		else { zend_argument_value_error(argno, "takes the keys \"freq_factors\" (Float32 [rotaryDim / 2]) and \"attn_factor\" (a number)"); return false; }
	} ZEND_HASH_FOREACH_END();
	return true;
}

ZEND_FUNCTION(Skein_rope)
{
	zval *x, *pos, *ff;
	double theta, af;
	zend_long rd = 0;
	bool inter = false;
	HashTable *scaling = NULL;

	ZEND_PARSE_PARAMETERS_START(3, 6) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(pos) Z_PARAM_DOUBLE(theta) Z_PARAM_OPTIONAL Z_PARAM_LONG(rd) Z_PARAM_BOOL(inter) Z_PARAM_ARRAY_HT(scaling) ZEND_PARSE_PARAMETERS_END();
	if (!rope_scaling(scaling, 6, &ff, &af)) RETURN_THROWS();
	zval *zs[3] = { x, pos, ff };
	sk_attr at[4] = { a_float("theta", theta), a_int("rotary_dim", rd), a_bool("interleaved", inter), a_float("attn_factor", af) };
	named(return_value, PS_OP_Rope, zs, 3, at, 4, 1);
}

ZEND_FUNCTION(Skein_rope_tables)
{
	zval *x, *c, *s;
	zend_long rd = 0;
	bool inter = false;

	ZEND_PARSE_PARAMETERS_START(3, 5) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(c) Z_PARAM_ZVAL(s) Z_PARAM_OPTIONAL Z_PARAM_LONG(rd) Z_PARAM_BOOL(inter) ZEND_PARSE_PARAMETERS_END();
	zval *zs[3] = { x, c, s };
	sk_attr at[2] = { a_int("rotary_dim", rd), a_bool("interleaved", inter) };
	named(return_value, PS_OP_RopeTables, zs, 3, at, 2, 1);
}

ZEND_FUNCTION(Skein_attention)
{
	zval *q, *k, *v, *m = NULL, *sinks = NULL;
	double scale = 0;
	bool scale_null = true;

	bool causal = false;
	double softcap = 0;

	ZEND_PARSE_PARAMETERS_START(3, 8) Z_PARAM_ZVAL(q) Z_PARAM_ZVAL(k) Z_PARAM_ZVAL(v) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(m) Z_PARAM_DOUBLE_OR_NULL(scale, scale_null) Z_PARAM_BOOL(causal) Z_PARAM_DOUBLE(softcap) Z_PARAM_ZVAL_OR_NULL(sinks) ZEND_PARSE_PARAMETERS_END();
	if (sinks && Z_TYPE_P(sinks) != IS_NULL && (!m || Z_TYPE_P(m) == IS_NULL)) { zend_argument_value_error(8, "(the sinks) needs a mask (the sinks are the operand after it): pass an all-false mask for none"); RETURN_THROWS(); }
	zval *zs[5] = { q, k, v, m, sinks };
	sk_attr at[3] = { a_bool("causal", causal), a_float("softcap", softcap), a_float("scale", scale) };
	named(return_value, PS_OP_Attention, zs, 5, at, scale_null ? 2 : 3, 1);
}

ZEND_FUNCTION(Skein_attention_kv)
{
	zval *q, *k, *v, *kc, *vc, *pos, *slots = NULL, *sinks = NULL, *starts = NULL;
	zend_long h, hk, window = 0;
	double scale = 0, softcap = 0;
	bool scale_null = true;
	zend_string *layout = NULL;

	ZEND_PARSE_PARAMETERS_START(8, 15) Z_PARAM_ZVAL(q) Z_PARAM_ZVAL(k) Z_PARAM_ZVAL(v) Z_PARAM_ZVAL(kc) Z_PARAM_ZVAL(vc) Z_PARAM_ZVAL(pos) Z_PARAM_LONG(h) Z_PARAM_LONG(hk)
		Z_PARAM_OPTIONAL Z_PARAM_DOUBLE_OR_NULL(scale, scale_null) Z_PARAM_LONG(window) Z_PARAM_STR(layout) Z_PARAM_ZVAL_OR_NULL(slots) Z_PARAM_DOUBLE(softcap) Z_PARAM_ZVAL_OR_NULL(sinks) Z_PARAM_ZVAL_OR_NULL(starts) ZEND_PARSE_PARAMETERS_END();
	const bool vl = starts && Z_TYPE_P(starts) != IS_NULL;
	if (vl && (!slots || Z_TYPE_P(slots) == IS_NULL)) { zend_argument_value_error(15, "(the starts of a flat token batch) needs the slots"); RETURN_THROWS(); }
	int cl = 0;
	if (layout && zend_string_equals_literal(layout, "positions")) cl = 1;
	else if (layout && !zend_string_equals_literal(layout, "heads")) { zend_argument_value_error(11, "must be \"heads\" ([B, Hk, MAX, D]) or \"positions\" ([B, MAX, Hk, D])"); RETURN_THROWS(); }
	zval *zs[9] = { q, k, v, kc, vc, pos, slots, vl ? starts : sinks, vl ? sinks : NULL };   /* (varlen: the starts before the sinks) */
	const bool hs = sinks && Z_TYPE_P(sinks) != IS_NULL;
	sk_attr at[8] = { a_int("heads", h), a_int("kv_heads", hk), a_int("window", window), a_int("cache_layout", cl), a_float("softcap", softcap), a_bool("sinks", hs), a_bool("varlen", vl), a_float("scale", scale) };
	named(return_value, PS_OP_AttentionKv, zs, 9, at, scale_null ? 7 : 8, 3);
}

ZEND_FUNCTION(Skein_set_rows)
{
	zval *zs[3];

	ZEND_PARSE_PARAMETERS_START(3, 3) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_ZVAL(zs[2]) ZEND_PARSE_PARAMETERS_END();
	named(return_value, PS_OP_SetRows, zs, 3, NULL, 0, 1);
}

ZEND_FUNCTION(Skein_gated_delta_rule)
{
	zval *q, *k, *v, *g, *b, *st, *starts = NULL;
	double scale = 0;
	bool scale_null = true, l2 = true;

	ZEND_PARSE_PARAMETERS_START(6, 9) Z_PARAM_ZVAL(q) Z_PARAM_ZVAL(k) Z_PARAM_ZVAL(v) Z_PARAM_ZVAL(g) Z_PARAM_ZVAL(b) Z_PARAM_ZVAL(st)
		Z_PARAM_OPTIONAL Z_PARAM_DOUBLE_OR_NULL(scale, scale_null) Z_PARAM_BOOL(l2) Z_PARAM_ZVAL_OR_NULL(starts) ZEND_PARSE_PARAMETERS_END();
	zval *zs[7] = { q, k, v, g, b, st, starts };
	sk_attr at[2] = { a_bool("l2", l2), a_float("scale", scale) };
	named(return_value, PS_OP_GatedDeltaRule, zs, 7, at, scale_null ? 1 : 2, 2);
}

ZEND_FUNCTION(Skein_ssm_scan)
{
	zval *x, *dt, *a, *b, *c, *st, *starts = NULL;

	ZEND_PARSE_PARAMETERS_START(6, 7) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(dt) Z_PARAM_ZVAL(a) Z_PARAM_ZVAL(b) Z_PARAM_ZVAL(c) Z_PARAM_ZVAL(st) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(starts) ZEND_PARSE_PARAMETERS_END();
	zval *zs[7] = { x, dt, a, b, c, st, starts };
	named(return_value, PS_OP_SsmScan, zs, 7, NULL, 0, 2);
}

ZEND_FUNCTION(Skein_causal_conv1d)
{
	zval *x, *st, *w, *starts = NULL;
	bool silu = false;

	ZEND_PARSE_PARAMETERS_START(3, 5) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(st) Z_PARAM_ZVAL(w) Z_PARAM_OPTIONAL Z_PARAM_BOOL(silu) Z_PARAM_ZVAL_OR_NULL(starts) ZEND_PARSE_PARAMETERS_END();
	zval *zs[4] = { x, st, w, starts };
	sk_attr at[1] = { a_bool("silu", silu) };
	named(return_value, PS_OP_CausalConv1d, zs, 4, at, 1, 2);
}

ZEND_FUNCTION(Skein_adamw)
{
	zval *zs[10] = { NULL }, dz[5];
	double hv[5] = { 1e-3, 0.9, 0.999, 1e-8, 1e-2 };
	uint32_t nobj = 0, ngiven;

	ZEND_PARSE_PARAMETERS_START(5, 10) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_ZVAL(zs[2]) Z_PARAM_ZVAL(zs[3]) Z_PARAM_ZVAL(zs[4]) Z_PARAM_OPTIONAL
		Z_PARAM_ZVAL(zs[5]) Z_PARAM_ZVAL(zs[6]) Z_PARAM_ZVAL(zs[7]) Z_PARAM_ZVAL(zs[8]) Z_PARAM_ZVAL(zs[9]) ZEND_PARSE_PARAMETERS_END();
	ngiven = (uint32_t)ZEND_NUM_ARGS() - 5;
	for (uint32_t k = 0; k < ngiven; k++) {   /* a float: an attribute (part of the plan); a Tensor or Expression: a value of the run */
		zval *z = zs[5 + k];
		if (Z_TYPE_P(z) == IS_DOUBLE) hv[k] = Z_DVAL_P(z);
		else if (Z_TYPE_P(z) == IS_LONG) hv[k] = (double)Z_LVAL_P(z);
		else if (Z_TYPE_P(z) == IS_OBJECT) nobj++;
		else { zend_argument_type_error(6 + k, "must be a float, a Buffers\\Tensor or a Skein\\Expression"); RETURN_THROWS(); }
	}
	if (nobj && nobj != 5) { zend_argument_value_error(6, "give all five of lr, beta1, beta2, eps and weightDecay as Tensors or Expressions (values of the run), or none"); RETURN_THROWS(); }
	if (nobj) { named(return_value, PS_OP_Adamw, zs, 10, NULL, 0, 3); return; }
	(void)dz;
	sk_attr at[5] = { a_float("lr", hv[0]), a_float("beta1", hv[1]), a_float("beta2", hv[2]), a_float("eps", hv[3]), a_float("weight_decay", hv[4]) };
	named(return_value, PS_OP_Adamw, zs, 5, at, 5, 3);
}

ZEND_FUNCTION(Skein_shard)
{
	zval *x;
	HashTable *axes;
	zval *z;
	int64_t iv[8];
	size_t n = 0;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ZVAL(x) Z_PARAM_ARRAY_HT(axes) ZEND_PARSE_PARAMETERS_END();
	ZEND_HASH_FOREACH_VAL(axes, z) {
		if (n == 8) { zend_argument_value_error(2, "has more entries than a tensor has dimensions"); RETURN_THROWS(); }
		if (Z_TYPE_P(z) == IS_NULL) iv[n++] = -1;
		else if (Z_TYPE_P(z) == IS_LONG && Z_LVAL_P(z) >= 0) iv[n++] = Z_LVAL_P(z);
		else { zend_argument_value_error(2, "must list, per dimension, a mesh axis (an int from 0) or null"); RETURN_THROWS(); }
	} ZEND_HASH_FOREACH_END();
	sk_attr at[1] = { a_ints("axes", iv, n) };
	named(return_value, PS_OP_Shard, &x, 1, at, 1, 1);
}

ZEND_FUNCTION(Skein_matmul_nbits)
{
	zval *x, *b, *s, *z;
	zend_long n, k, bs = 32;

	ZEND_PARSE_PARAMETERS_START(6, 7) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(b) Z_PARAM_ZVAL(s) Z_PARAM_ZVAL_OR_NULL(z) Z_PARAM_LONG(n) Z_PARAM_LONG(k) Z_PARAM_OPTIONAL Z_PARAM_LONG(bs) ZEND_PARSE_PARAMETERS_END();
	zval *zs[4] = { x, b, s, z };
	sk_attr at[3] = { a_int("N", n), a_int("K", k), a_int("block_size", bs) };
	named(return_value, PS_OP_MatmulNbits, zs, 4, at, 3, 1);
}

/* ---- the gradient operations (what grad() writes; dy first, then the forward operation's arguments) ---- */

ZEND_FUNCTION(Skein_attention_grad)
{
	zval *q, *k, *v, *dy, *m = NULL;
	double scale = 0;
	bool scale_null = true, causal = false;

	ZEND_PARSE_PARAMETERS_START(4, 7) Z_PARAM_ZVAL(q) Z_PARAM_ZVAL(k) Z_PARAM_ZVAL(v) Z_PARAM_ZVAL(dy) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(m) Z_PARAM_DOUBLE_OR_NULL(scale, scale_null) Z_PARAM_BOOL(causal) ZEND_PARSE_PARAMETERS_END();
	zval *zs[5] = { q, k, v, dy, m };
	sk_attr at[2] = { a_bool("causal", causal), a_float("scale", scale) };
	named(return_value, PS_OP_AttentionGrad, zs, 5, at, scale_null ? 1 : 2, 3);
}

ZEND_FUNCTION(Skein_rms_norm_grad)
{
	zval *dy, *x, *w;
	double eps = 1e-6;
	bool offset = false, before = false;

	ZEND_PARSE_PARAMETERS_START(3, 6) Z_PARAM_ZVAL(dy) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(w) Z_PARAM_OPTIONAL Z_PARAM_DOUBLE(eps) Z_PARAM_BOOL(offset) Z_PARAM_BOOL(before) ZEND_PARSE_PARAMETERS_END();
	zval *zs[3] = { dy, x, w };
	sk_attr at[3] = { a_float("eps", eps), a_bool("offset", offset), a_bool("cast_before_scale", before) };
	named(return_value, PS_OP_RmsNormGrad, zs, 3, at, 3, 2);
}

ZEND_FUNCTION(Skein_softmax_grad)
{
	zval *zs[2];
	zend_long axis = -1;

	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_OPTIONAL Z_PARAM_LONG(axis) ZEND_PARSE_PARAMETERS_END();
	sk_attr at[1] = { a_int("axis", axis) };
	named(return_value, PS_OP_SoftmaxGrad, zs, 2, at, 1, 1);
}

ZEND_FUNCTION(Skein_silu_grad)
{
	zval *zs[2];

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) ZEND_PARSE_PARAMETERS_END();
	named(return_value, PS_OP_SiluGrad, zs, 2, NULL, 0, 1);
}

ZEND_FUNCTION(Skein_rope_grad)
{
	zval *dy, *x, *pos, *ff;
	double theta, af;
	zend_long rd = 0;
	bool inter = false;
	HashTable *scaling = NULL;

	ZEND_PARSE_PARAMETERS_START(4, 7) Z_PARAM_ZVAL(dy) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(pos) Z_PARAM_DOUBLE(theta) Z_PARAM_OPTIONAL Z_PARAM_LONG(rd) Z_PARAM_BOOL(inter) Z_PARAM_ARRAY_HT(scaling) ZEND_PARSE_PARAMETERS_END();
	if (!rope_scaling(scaling, 7, &ff, &af)) RETURN_THROWS();
	zval *zs[4] = { dy, x, pos, ff };
	sk_attr at[4] = { a_float("theta", theta), a_int("rotary_dim", rd), a_bool("interleaved", inter), a_float("attn_factor", af) };
	named(return_value, PS_OP_RopeGrad, zs, 4, at, 4, 1);
}

ZEND_FUNCTION(Skein_cross_entropy_grad)
{
	zval *zs[3];
	zend_string *red = NULL;
	zend_long ig = 0;
	bool ig_null = true;
	sk_attr at[2];

	ZEND_PARSE_PARAMETERS_START(3, 5) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_ZVAL(zs[2]) Z_PARAM_OPTIONAL Z_PARAM_STR(red) Z_PARAM_LONG_OR_NULL(ig, ig_null) ZEND_PARSE_PARAMETERS_END();
	if (!cross_entropy_attrs(red, ig_null, ig, 4, at)) RETURN_THROWS();
	named(return_value, PS_OP_CrossEntropyGrad, zs, 3, at, 2, 1);
}

ZEND_FUNCTION(Skein_grad)
{
	zval *y, *seed = NULL, *z;
	HashTable *wrt;
	ps_operand oy, os;
	zend_string *key;
	zend_ulong idx;

	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_ZVAL(y) Z_PARAM_ARRAY_HT(wrt) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(seed) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(y, 1, &oy)) RETURN_THROWS();
	if (!oy.e) { zend_argument_type_error(1, "must be a Skein\\Expression or a Buffers\\Tensor"); RETURN_THROWS(); }
	memset(&os, 0, sizeof os);
	if (seed && !ps_operand_from_zval(seed, 3, &os)) { ps_operand_release(&oy); RETURN_THROWS(); }
	uint32_t n = zend_hash_num_elements(wrt), k = 0;
	sk_expr **w = ecalloc(n ? n : 1, sizeof *w), **out = ecalloc(n ? n : 1, sizeof *out);
	bool ok = true;
	ZEND_HASH_FOREACH_VAL(wrt, z) {
		ps_operand o;
		if (!ps_operand_from_zval(z, 2, &o) || !o.e) { if (!EG(exception)) zend_argument_type_error(2, "must hold Skein\\Expression or Buffers\\Tensor values"); ok = false; break; }
		w[k++] = o.e;
	} ZEND_HASH_FOREACH_END();
	if (ok && sk_grad(ps_ctx(), oy.e, os.e, w, k, out) != SK_OK) { ps_throw(); ok = false; }
	if (ok) {
		array_init_size(return_value, k);
		k = 0;
		ZEND_HASH_FOREACH_KEY(wrt, idx, key) {
			zval e;
			ZVAL_OBJ(&e, ps_expr_object(out[k]));
			sk_expr_release(out[k]);
			if (key) zend_hash_update(Z_ARRVAL_P(return_value), key, &e); else zend_hash_index_update(Z_ARRVAL_P(return_value), idx, &e);
			k++;
		} ZEND_HASH_FOREACH_END();
	}
	for (uint32_t i = 0; i < n; i++) if (w[i]) sk_expr_release(w[i]);
	efree(w); efree(out);
	ps_operand_release(&oy); ps_operand_release(&os);
	if (!ok) RETURN_THROWS();
}

/* ---- control flow: Scan, WhileLoop, Cond, CustomVjp ---- */

/* the values of an array of operands (new references, *n of them); false after an exception */
static bool scan_list(HashTable *h, uint32_t arg, sk_expr ***out, uint32_t *n)
{
	zval *z;
	uint32_t k = 0;
	*n = zend_hash_num_elements(h);
	*out = ecalloc(*n ? *n : 1, sizeof **out);
	ZEND_HASH_FOREACH_VAL(h, z) {
		ps_operand o;
		if (!ps_operand_from_zval(z, arg, &o) || !o.e) { if (!EG(exception)) zend_argument_type_error(arg, "must hold Skein\\Expression or Buffers\\Tensor values"); return false; }
		(*out)[k++] = o.e;
	} ZEND_HASH_FOREACH_END();
	return true;
}

static void expr_list_free(sk_expr **l, uint32_t n)
{
	if (!l) return;
	for (uint32_t k = 0; k < n; k++) if (l[k]) sk_expr_release(l[k]);
	efree(l);
}

/* the stand-ins of control flow: an Input per value of $like (a Tensor or an Expression), of its dtype and shape, named <prefix><id>.<what><n>,
 * keyed as $like; false after throwing */
static bool stand_ins(const char *prefix, uint64_t id, const char *what, HashTable *like, uint32_t argno, zval *out)
{
	zend_string *k;
	zend_ulong i;
	zval *v;
	uint32_t n = 0;

	array_init_size(out, zend_hash_num_elements(like));
	ZEND_HASH_FOREACH_KEY_VAL(like, i, k, v) {
		int dt = -1, nd = -1;
		int64_t dims[MAXD];
		sk_dim sd[MAXD];
		char name[96];
		sk_expr *e;
		zval z;

		ZVAL_DEREF(v);
		if (!ps_type_of(v, &dt, &nd, dims)) { zend_argument_type_error(argno, "must hold Buffers\\Tensor or Skein\\Expression values, %s given", zend_zval_value_name(v)); goto fail; }
		memset(sd, 0, sizeof sd);
		for (int d = 0; d < nd; d++) sd[d].value = dims[d];
		snprintf(name, sizeof name, "%s%" PRIu64 ".%s%u", prefix, id, what, n++);
		if (sk_input(ps_ctx(), name, (sk_dtype)dt, nd, nd > 0 ? sd : NULL, &e) != SK_OK) { ps_throw(); goto fail; }
		ZVAL_OBJ(&z, ps_expr_object_as(e, PS_OP_Input));
		sk_expr_release(e);
		if (k) zend_hash_update(Z_ARRVAL_P(out), k, &z); else zend_hash_index_update(Z_ARRVAL_P(out), i, &z);
	} ZEND_HASH_FOREACH_END();
	return true;
fail:
	zval_ptr_dtor(out);
	ZVAL_UNDEF(out);
	return false;
}

/* whether two arrays have the same keys in the same order (array_keys($a) === array_keys($b)) */
static bool same_keys(HashTable *a, HashTable *b)
{
	HashPosition pa, pb;

	if (zend_hash_num_elements(a) != zend_hash_num_elements(b)) return false;
	zend_hash_internal_pointer_reset_ex(a, &pa);
	zend_hash_internal_pointer_reset_ex(b, &pb);
	for (;;) {
		zend_string *ka, *kb;
		zend_ulong na, nb;
		int ta = zend_hash_get_current_key_ex(a, &ka, &na, &pa), tb = zend_hash_get_current_key_ex(b, &kb, &nb, &pb);

		if (ta != tb) return false;
		if (ta == HASH_KEY_NON_EXISTENT) return true;
		if (ta == HASH_KEY_IS_STRING ? !zend_string_equals(ka, kb) : na != nb) return false;
		zend_hash_move_forward_ex(a, &pa);
		zend_hash_move_forward_ex(b, &pb);
	}
}

/* out[off ..] as objects keyed as the array keys (taking the references) */
static void keyed(zval *rv, HashTable *keys, sk_expr **out, uint32_t off)
{
	zend_string *k;
	zend_ulong i;
	uint32_t j = off;

	array_init_size(rv, zend_hash_num_elements(keys));
	ZEND_HASH_FOREACH_KEY(keys, i, k) {
		zval z;
		ZVAL_OBJ(&z, ps_expr_object(out[j]));
		sk_expr_release(out[j]);
		out[j++] = NULL;
		if (k) zend_hash_update(Z_ARRVAL_P(rv), k, &z); else zend_hash_index_update(Z_ARRVAL_P(rv), i, &z);
	} ZEND_HASH_FOREACH_END();
}

/* calls a callable of the caller's; false after an exception */
static bool call_user(zend_fcall_info *fci, zend_fcall_info_cache *fcc, zval *ret, uint32_t n, zval *args)
{
	fci->retval = ret;
	fci->params = args;
	fci->param_count = n;
	fci->named_params = NULL;
	ZVAL_UNDEF(ret);
	if (zend_call_function(fci, fcc) != SUCCESS || EG(exception)) { zval_ptr_dtor(ret); ZVAL_UNDEF(ret); return false; }
	return true;
}

/* one array of the values of a and then b (copies) */
static HashTable *joined(HashTable *a, HashTable *b)
{
	HashTable *h = zend_new_array(zend_hash_num_elements(a) + (b ? zend_hash_num_elements(b) : 0));
	zval *v;
	ZEND_HASH_FOREACH_VAL(a, v) { Z_TRY_ADDREF_P(v); zend_hash_next_index_insert(h, v); } ZEND_HASH_FOREACH_END();
	if (b) ZEND_HASH_FOREACH_VAL(b, v) { Z_TRY_ADDREF_P(v); zend_hash_next_index_insert(h, v); } ZEND_HASH_FOREACH_END();
	return h;
}

/* a Scan's body being traced: the rows its $row() gave (spl object id of the stacked value => its Input) and the stacked values */
typedef struct scan_rows {
	struct scan_rows *up;
	zend_object *owner;              /* the Scan under construction: the row closure is bound to it */
	zend_long length;
	uint64_t id;
	HashTable rows, xs;
} scan_rows;

static zend_function *scan_row_fn;

/* $row($stacked): the iteration's row of a [$length, ...] value, an Input (the same one for the same value) */
static ZEND_NAMED_FUNCTION(ps_scan_row)
{
	zval *stacked;
	int dt = -1, nd = -1;
	int64_t dims[MAXD];

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ZVAL(stacked) ZEND_PARSE_PARAMETERS_END();
	scan_rows *st = PSG(scan_rows);
	while (st && (Z_TYPE_P(ZEND_THIS) != IS_OBJECT || st->owner != Z_OBJ_P(ZEND_THIS))) st = st->up;
	if (!st) { zend_throw_error(NULL, "A Scan's row function works while its body is traced, not after"); RETURN_THROWS(); }
	if (!ps_type_of(stacked, &dt, &nd, dims)) { zend_argument_type_error(1, "must be a Buffers\\Tensor or a Skein\\Expression, %s given", zend_zval_value_name(stacked)); RETURN_THROWS(); }
	ZVAL_DEREF(stacked);
	zend_ulong key = Z_OBJ_HANDLE_P(stacked);
	zval *have = zend_hash_index_find(&st->rows, key);
	if (have) RETURN_COPY(have);
	if (nd < 1 || dims[0] != st->length) {
		smart_str s = { 0 };
		for (int d = 0; d < nd; d++) {
			if (d) smart_str_appends(&s, ", ");
			if (dims[d] >= 0) smart_str_append_long(&s, dims[d]); else smart_str_appendc(&s, '?');
		}
		smart_str_0(&s);
		zend_value_error("Skein\\Scan: a stacked tensor of [" ZEND_LONG_FMT ", ...] expected, [%s] given", st->length, s.s ? ZSTR_VAL(s.s) : "");
		smart_str_free(&s);
		RETURN_THROWS();
	}
	sk_dim sd[MAXD];
	char name[96];
	sk_expr *e;
	memset(sd, 0, sizeof sd);
	for (int d = 1; d < nd; d++) sd[d - 1].value = dims[d];
	snprintf(name, sizeof name, "scan%" PRIu64 ".x%u", st->id, zend_hash_num_elements(&st->rows));
	if (sk_input(ps_ctx(), name, (sk_dtype)dt, nd - 1, nd > 1 ? sd : NULL, &e) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	zval in, x;
	ZVAL_OBJ(&in, ps_expr_object_as(e, PS_OP_Input));
	sk_expr_release(e);
	zend_hash_index_add_new(&st->rows, key, &in);
	ZVAL_COPY(&x, stacked);
	zend_hash_index_add_new(&st->xs, key, &x);
	RETURN_COPY(&in);
}

ZEND_BEGIN_ARG_INFO_EX(arginfo_ps_scan_row, 0, 0, 1)
	ZEND_ARG_INFO(0, stacked)
ZEND_END_ARG_INFO()

/* the row function's zend_function (a closure of it is bound to the Scan under construction): registered once, in no function table (after
 * ps_expr_minit(): Scan is its scope) */
void ps_fn_minit(void)
{
	zend_function_entry fe[2];
	HashTable tmp;

	memset(fe, 0, sizeof fe);
	fe[0].fname = "row";
	fe[0].handler = ps_scan_row;
	fe[0].arg_info = (const zend_internal_arg_info *)arginfo_ps_scan_row;
	fe[0].num_args = 1;
	fe[0].flags = ZEND_ACC_PUBLIC;
	zend_hash_init(&tmp, 1, NULL, NULL, 1);
	zend_register_functions(zend_hash_str_find_ptr(CG(class_table), "skein\\scan", sizeof "skein\\scan" - 1), fe, &tmp, MODULE_PERSISTENT);   /* (a method of Scan's, outside its
	                                                                                                                       * method table: a closure of it has $this) */
	ZEND_HASH_FOREACH_PTR(&tmp, scan_row_fn) { break; } ZEND_HASH_FOREACH_END();
	zend_hash_destroy(&tmp);
}

/* Scan: $body(array $carry, callable $row) => [array $nextCarry, array $values], traced once; ['carries' => [...], 'values' => [...]] */
ZEND_FUNCTION(Skein_scan)
{
	zend_fcall_info fci;
	zend_fcall_info_cache fcc;
	HashTable *init, *outs = NULL;
	zend_long length;
	bool reverse = false, checkpoint = false, ok = false;
	zval carry, row, args[2], ret;
	scan_rows st;
	sk_expr **o = NULL, **c = NULL, **x = NULL, **in = NULL, **xs = NULL, **out = NULL;
	uint32_t no = 0, nc = 0, nx = 0, ni = 0, ns = 0;

	ZEND_PARSE_PARAMETERS_START(3, 5) Z_PARAM_FUNC(fci, fcc) Z_PARAM_ARRAY_HT(init) Z_PARAM_LONG(length) Z_PARAM_OPTIONAL Z_PARAM_BOOL(reverse) Z_PARAM_BOOL(checkpoint) ZEND_PARSE_PARAMETERS_END();
	uint64_t id = PSG(ctl_serial)++;
	if (!stand_ins("scan", id, "c", init, 2, &carry)) RETURN_THROWS();
	memset(&st, 0, sizeof st);
	st.up = PSG(scan_rows);
	st.owner = Z_TYPE_P(ZEND_THIS) == IS_OBJECT ? Z_OBJ_P(ZEND_THIS) : NULL;
	st.length = length;
	st.id = id;
	zend_hash_init(&st.rows, 4, NULL, ZVAL_PTR_DTOR, 0);
	zend_hash_init(&st.xs, 4, NULL, ZVAL_PTR_DTOR, 0);
	zend_create_closure(&row, scan_row_fn, Z_OBJCE_P(ZEND_THIS), Z_OBJCE_P(ZEND_THIS), ZEND_THIS);   /* (bound to the Scan: Skein\\Scan::row() in messages) */
	ZVAL_COPY_VALUE(&args[0], &carry);
	ZVAL_COPY_VALUE(&args[1], &row);
	PSG(scan_rows) = &st;
	bool called = call_user(&fci, &fcc, &ret, 2, args);
	PSG(scan_rows) = st.up;
	zval_ptr_dtor(&row);
	if (called) {
		zval *next = Z_TYPE(ret) == IS_ARRAY ? zend_hash_index_find_deref(Z_ARRVAL(ret), 0) : NULL, *vals = Z_TYPE(ret) == IS_ARRAY ? zend_hash_index_find_deref(Z_ARRVAL(ret), 1) : NULL;
		if (!next || !vals || Z_TYPE_P(next) != IS_ARRAY || Z_TYPE_P(vals) != IS_ARRAY) zend_value_error("Skein\\Scan: the body must return [array $nextCarry, array $values]");
		else if (!same_keys(Z_ARRVAL_P(next), Z_ARRVAL(carry))) zend_value_error("Skein\\Scan: the body must return the carries under the keys of $init");
		else if (!zend_hash_num_elements(Z_ARRVAL_P(next)) && !zend_hash_num_elements(Z_ARRVAL_P(vals))) zend_value_error("Skein\\Scan: no carries and no values: a loop of no results");
		else {
			outs = joined(Z_ARRVAL_P(next), Z_ARRVAL_P(vals));
			ok = scan_list(outs, 1, &o, &no) && scan_list(Z_ARRVAL(carry), 2, &c, &nc) && scan_list(&st.rows, 1, &x, &nx) && scan_list(init, 2, &in, &ni) && scan_list(&st.xs, 1, &xs, &ns);
			if (ok) {
				out = ecalloc(no, sizeof *out);
				if (sk_scan(ps_ctx(), o, no, c, nc, x, nx, in, xs, length, (reverse ? SK_SCAN_REVERSE : 0) | (checkpoint ? SK_SCAN_CHECKPOINT : 0), out) != SK_OK) { ps_throw(); ok = false; }
			}
			if (ok) {
				zval cz, vz;
				keyed(&cz, Z_ARRVAL(carry), out, 0);
				keyed(&vz, Z_ARRVAL_P(vals), out, nc);
				array_init_size(return_value, 2);
				add_assoc_zval(return_value, "carries", &cz);
				add_assoc_zval(return_value, "values", &vz);
			}
		}
		zval_ptr_dtor(&ret);
	}
	if (outs) zend_array_release(outs);
	expr_list_free(o, no); expr_list_free(c, nc); expr_list_free(x, nx); expr_list_free(in, ni); expr_list_free(xs, ns);
	if (out) efree(out);
	zend_hash_destroy(&st.rows);
	zend_hash_destroy(&st.xs);
	zval_ptr_dtor(&carry);
	if (!ok) RETURN_THROWS();
}

/* WhileLoop: $body(array $carry) => the next carries, $cond(array $carry) => a 0-d Bool; ['carries' => [...]] */
ZEND_FUNCTION(Skein_while_loop)
{
	zend_fcall_info fc, fb;
	zend_fcall_info_cache cc, cb;
	HashTable *init;
	zend_long maxit = -1;
	bool maxit_null = true, ok = false;
	zval carry, next, pred;
	ps_operand op = { 0 };
	sk_expr **n = NULL, **p = NULL, **in = NULL, **out = NULL;
	uint32_t nn = 0, np = 0, ni = 0;

	ZEND_PARSE_PARAMETERS_START(3, 4) Z_PARAM_FUNC(fc, cc) Z_PARAM_FUNC(fb, cb) Z_PARAM_ARRAY_HT(init) Z_PARAM_OPTIONAL Z_PARAM_LONG_OR_NULL(maxit, maxit_null) ZEND_PARSE_PARAMETERS_END();
	if (!zend_hash_num_elements(init)) { zend_argument_value_error(3, "must hold at least one carry"); RETURN_THROWS(); }
	if (!stand_ins("while", PSG(ctl_serial)++, "c", init, 3, &carry)) RETURN_THROWS();
	ZVAL_UNDEF(&pred);
	if (call_user(&fb, &cb, &next, 1, &carry)) {
		if (Z_TYPE(next) != IS_ARRAY || !same_keys(Z_ARRVAL(next), Z_ARRVAL(carry))) zend_value_error("Skein\\WhileLoop: the body must return the carries under the keys of $init");
		else if (call_user(&fc, &cc, &pred, 1, &carry)) {
			if (!ps_operand_from_zval(&pred, 1, &op) || !op.e) { if (!EG(exception)) zend_argument_type_error(1, "must return a 0-d Bool Skein\\Expression"); }
			else ok = scan_list(Z_ARRVAL(next), 2, &n, &nn) && scan_list(Z_ARRVAL(carry), 3, &p, &np) && scan_list(init, 3, &in, &ni);
			if (ok) {
				out = ecalloc(np, sizeof *out);
				if (sk_while_loop(ps_ctx(), op.e, n, p, np, in, maxit_null ? -1 : maxit, out) != SK_OK) { ps_throw(); ok = false; }
			}
			if (ok) {
				zval cz;
				keyed(&cz, Z_ARRVAL(carry), out, 0);
				array_init_size(return_value, 1);
				add_assoc_zval(return_value, "carries", &cz);
			}
		}
		zval_ptr_dtor(&next);
	}
	zval_ptr_dtor(&pred);
	ps_operand_release(&op);
	expr_list_free(n, nn); expr_list_free(p, np); expr_list_free(in, ni);
	if (out) efree(out);
	zval_ptr_dtor(&carry);
	if (!ok) RETURN_THROWS();
}

/* Cond: $true(array $operands) and $false(array $operands) => an Expression or an array of them; ['results' => [...]] */
ZEND_FUNCTION(Skein_cond)
{
	zval *zp, params, tv, fv, tw, fw;
	zend_fcall_info ft, ff;
	zend_fcall_info_cache ct, cf;
	HashTable *operands = NULL;
	bool ok = false, one = false;
	ps_operand op = { 0 };
	sk_expr **t = NULL, **f = NULL, **p = NULL, **o = NULL, **out = NULL;
	uint32_t nt = 0, nf = 0, np = 0, no = 0;

	ZEND_PARSE_PARAMETERS_START(3, 4) Z_PARAM_ZVAL(zp) Z_PARAM_FUNC(ft, ct) Z_PARAM_FUNC(ff, cf) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(operands) ZEND_PARSE_PARAMETERS_END();
	if (!stand_ins("cond", PSG(ctl_serial)++, "p", operands ? operands : (HashTable *)&zend_empty_array, 4, &params)) RETURN_THROWS();
	ZVAL_UNDEF(&tv); ZVAL_UNDEF(&fv); ZVAL_UNDEF(&tw); ZVAL_UNDEF(&fw);
	if (call_user(&ft, &ct, &tv, 1, &params) && call_user(&ff, &cf, &fv, 1, &params)) {
		one = Z_TYPE(tv) != IS_ARRAY;
		if (one) { array_init_size(&tw, 1); Z_TRY_ADDREF(tv); add_next_index_zval(&tw, &tv); array_init_size(&fw, 1); Z_TRY_ADDREF(fv); add_next_index_zval(&fw, &fv); }
		else { ZVAL_COPY(&tw, &tv); if (Z_TYPE(fv) == IS_ARRAY) ZVAL_COPY(&fw, &fv); else { array_init_size(&fw, 1); Z_TRY_ADDREF(fv); add_next_index_zval(&fw, &fv); } }
		if (!same_keys(Z_ARRVAL(tw), Z_ARRVAL(fw))) zend_value_error("Skein\\Cond: both branches must return the same keys");
		else if (!zend_hash_num_elements(Z_ARRVAL(tw))) zend_value_error("Skein\\Cond: the branches return no values");
		else {
			ok = ps_operand_from_zval(zp, 1, &op) && op.e && scan_list(Z_ARRVAL(tw), 2, &t, &nt) && scan_list(Z_ARRVAL(fw), 3, &f, &nf)
				&& scan_list(Z_ARRVAL(params), 4, &p, &np) && scan_list(operands ? operands : (HashTable *)&zend_empty_array, 4, &o, &no);
			if (!ok && !EG(exception)) zend_argument_type_error(1, "must be a 0-d Bool Buffers\\Tensor or Skein\\Expression");
			if (ok) {
				out = ecalloc(nt, sizeof *out);
				if (sk_cond(ps_ctx(), op.e, t, f, nt, p, np, o, out) != SK_OK) { ps_throw(); ok = false; }
			}
			if (ok) {
				zval rz;
				keyed(&rz, Z_ARRVAL(tw), out, 0);
				array_init_size(return_value, 1);
				add_assoc_zval(return_value, "results", &rz);
			}
		}
	}
	zval_ptr_dtor(&tv); zval_ptr_dtor(&fv); zval_ptr_dtor(&tw); zval_ptr_dtor(&fw);
	ps_operand_release(&op);
	expr_list_free(t, nt); expr_list_free(f, nf); expr_list_free(p, np); expr_list_free(o, no);
	if (out) efree(out);
	zval_ptr_dtor(&params);
	if (!ok) RETURN_THROWS();
}

/* CustomVjp: $f(array $args) => an Expression or an array of them, $bwd($args, $outputs, $cotangents) => the gradients by key; ['results' => [...]] */
ZEND_FUNCTION(Skein_custom_vjp)
{
	zend_fcall_info ff, fb;
	zend_fcall_info_cache cf, cb;
	HashTable *args;
	bool ok = false, traced = false, one = false;
	zval params, outv, outs, cot, g, bargs[3];
	sk_expr **o = NULL, **p = NULL, **c = NULL, **gr = NULL, **v = NULL, **out = NULL;
	uint32_t no = 0, np = 0, nc = 0, ng = 0, nv = 0;

	ZEND_PARSE_PARAMETERS_START(3, 3) Z_PARAM_FUNC(ff, cf) Z_PARAM_FUNC(fb, cb) Z_PARAM_ARRAY_HT(args) ZEND_PARSE_PARAMETERS_END();
	/* (the gradient is traced here, at once: a $bwd that makes the operation it is the gradient of recursed until memory ran out; a depth no real
	 * nesting reaches turns that into an error) */
	if (PSG(vjp_depth) >= 32) { zend_throw_exception(spl_ce_LogicException, "Skein\\CustomVjp: nested 32 deep; does the gradient function make the operation it is the gradient of?", 0); RETURN_THROWS(); }
	uint64_t id = PSG(ctl_serial)++;
	if (!stand_ins("vjp", id, "p", args, 3, &params)) RETURN_THROWS();
	ZVAL_UNDEF(&outv); ZVAL_UNDEF(&outs); ZVAL_UNDEF(&cot); ZVAL_UNDEF(&g);
	PSG(vjp_depth)++;
	if (call_user(&ff, &cf, &outv, 1, &params)) {
		one = Z_TYPE(outv) != IS_ARRAY;
		if (one) { array_init_size(&outs, 1); Z_TRY_ADDREF(outv); add_next_index_zval(&outs, &outv); } else ZVAL_COPY(&outs, &outv);
		if (!zend_hash_num_elements(Z_ARRVAL(outs))) zend_value_error("Skein\\CustomVjp: the function returns no values");
		else if (stand_ins("vjp", id, "ct", Z_ARRVAL(outs), 1, &cot)) {
			ZVAL_COPY_VALUE(&bargs[0], &params);
			ZVAL_COPY_VALUE(&bargs[1], &outv);
			if (one) { zval *first = zend_hash_index_find(Z_ARRVAL(cot), 0); ZVAL_COPY_VALUE(&bargs[2], first); } else ZVAL_COPY_VALUE(&bargs[2], &cot);
			traced = call_user(&fb, &cb, &g, 3, bargs);
		}
	}
	PSG(vjp_depth)--;
	if (traced) {
		if (Z_TYPE(g) != IS_ARRAY && Z_TYPE(g) != IS_NULL) zend_type_error("Skein\\CustomVjp: the gradient function must return an array of the gradients by key, %s returned", zend_zval_value_name(&g));
		else {
			zend_string *k;
			zend_ulong i;
			uint32_t j = 0;
			ng = zend_hash_num_elements(Z_ARRVAL(params));
			gr = ecalloc(ng ? ng : 1, sizeof *gr);
			ok = true;
			ZEND_HASH_FOREACH_KEY(Z_ARRVAL(params), i, k) {   /* (per argument its gradient: a key left out, or null, is none) */
				zval *z = Z_TYPE(g) != IS_ARRAY ? NULL : k ? zend_hash_find_deref(Z_ARRVAL(g), k) : zend_hash_index_find_deref(Z_ARRVAL(g), i);
				ps_operand q;
				j++;
				if (!z || Z_TYPE_P(z) == IS_NULL) continue;
				if (!ps_operand_from_zval(z, 2, &q) || !q.e) { if (!EG(exception)) zend_argument_type_error(2, "must return Skein\\Expression gradients or null"); ok = false; break; }
				gr[j - 1] = q.e;
			} ZEND_HASH_FOREACH_END();
			ok = ok && scan_list(Z_ARRVAL(outs), 1, &o, &no) && scan_list(Z_ARRVAL(params), 3, &p, &np) && scan_list(Z_ARRVAL(cot), 1, &c, &nc) && scan_list(args, 3, &v, &nv);
			if (ok) {
				out = ecalloc(no, sizeof *out);
				if (sk_custom_vjp(ps_ctx(), o, no, p, np, c, gr, v, out) != SK_OK) { ps_throw(); ok = false; }
			}
			if (ok) {
				zval rz;
				keyed(&rz, Z_ARRVAL(outs), out, 0);
				array_init_size(return_value, 1);
				add_assoc_zval(return_value, "results", &rz);
			}
		}
	}
	zval_ptr_dtor(&g); zval_ptr_dtor(&cot); zval_ptr_dtor(&outs); zval_ptr_dtor(&outv);
	expr_list_free(o, no); expr_list_free(p, np); expr_list_free(c, nc); expr_list_free(gr, ng); expr_list_free(v, nv);
	if (out) efree(out);
	zval_ptr_dtor(&params);
	if (!ok) RETURN_THROWS();
}

ZEND_FUNCTION(Skein_philox)
{
	zval *zs[2];
	HashTable *shape;
	zval *z;
	int64_t iv[8];
	size_t n = 0;

	ZEND_PARSE_PARAMETERS_START(3, 3) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_ARRAY_HT(shape) ZEND_PARSE_PARAMETERS_END();
	ZEND_HASH_FOREACH_VAL(shape, z) {
		if (n == 8 || Z_TYPE_P(z) != IS_LONG || Z_LVAL_P(z) < 0) { zend_argument_value_error(3, "must list at most 8 dimensions (ints >= 0)"); RETURN_THROWS(); }
		iv[n++] = Z_LVAL_P(z);
	} ZEND_HASH_FOREACH_END();
	zval sv[2];
	for (int k = 0; k < 2; k++) {   /* (an int: a 0-d Int64 tensor) */
		if (Z_TYPE_P(zs[k]) == IS_LONG) {
			ps_operand o;
			if (!ps_operand_from_zval(zs[k], k + 1, &o)) RETURN_THROWS();
			sk_attr ca = a_dtype("dtype", SK_INT64);
			sk_expr *e = ps_apply1(PS_OP_Cast, &o, 1, &ca, 1);
			ps_operand_release(&o);
			if (!e) RETURN_THROWS();
			ZVAL_OBJ(&sv[k], ps_expr_object(e)); sk_expr_release(e);
		} else ZVAL_COPY(&sv[k], zs[k]);
	}
	zval *ps[2] = { &sv[0], &sv[1] };
	sk_attr at[1] = { a_ints("shape", iv, n) };
	named(return_value, PS_OP_Philox, ps, 2, at, 1, 1);
	zval_ptr_dtor(&sv[0]); zval_ptr_dtor(&sv[1]);
}

ZEND_FUNCTION(Skein_tap)
{
	zval *x;
	zend_string *label;
	ps_operand o;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ZVAL(x) Z_PARAM_STR(label) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(x, 1, &o)) RETURN_THROWS();
	if (!o.e) { zend_argument_type_error(1, "must be a Skein\\Expression or a Buffers\\Tensor"); RETURN_THROWS(); }
	sk_expr_set_label(o.e, ZSTR_VAL(label));
	RETVAL_OBJ(ps_expr_object(o.e));
	ps_operand_release(&o);
}

/* Skein\eager(): the eager mode's state */
static void eager_clear(void)
{
	if (PSG(eager_backend)) { zend_string_release(PSG(eager_backend)); PSG(eager_backend) = NULL; }
	ps_free_options(PSG(eager_opts), PSG(neager_opts)); PSG(eager_opts) = NULL; PSG(neager_opts) = 0;
	if (PSG(eager_b)) { efree(PSG(eager_b)); PSG(eager_b) = NULL; }
	if (PSG(eager_dl)) { efree(PSG(eager_dl)); PSG(eager_dl) = NULL; }
	PSG(eager_n) = 0;
	zval_ptr_dtor(&PSG(eager_inputs)); ZVAL_UNDEF(&PSG(eager_inputs));
}

void ps_eager_rshutdown(void) { eager_clear(); }

ZEND_FUNCTION(Skein_eager)
{
	zend_string *backend = NULL;
	HashTable *inputs = NULL, *options = NULL;
	bool off = false;
	zval *zb;

	ZEND_PARSE_PARAMETERS_START(0, 3) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(zb) Z_PARAM_ARRAY_HT(inputs) Z_PARAM_ARRAY_HT(options) ZEND_PARSE_PARAMETERS_END();
	if (ZEND_NUM_ARGS() == 0) backend = NULL;
	else if (Z_TYPE_P(zb) == IS_FALSE || Z_TYPE_P(zb) == IS_NULL) off = true;
	else if (Z_TYPE_P(zb) == IS_TRUE) backend = NULL;
	else if (Z_TYPE_P(zb) == IS_STRING) backend = Z_STR_P(zb);
	else { zend_argument_type_error(1, "must be a backend name, true or false"); RETURN_THROWS(); }
	if (backend && strcmp(ZSTR_VAL(backend), "auto")) {   /* (a backend that is not there: an error now, not at every operation after it) */
		const char *const *names;
		size_t n;
		bool found = false;
		if (sk_backends(ps_ctx(), &names, &n) == SK_OK) for (size_t i = 0; i < n; i++) if (!strcmp(names[i], ZSTR_VAL(backend))) found = true;
		if (!found) { zend_argument_value_error(1, "names no backend there is ('%s')", ZSTR_VAL(backend)); RETURN_THROWS(); }
	}
	if (PSG(eager_backend)) RETVAL_STR_COPY(PSG(eager_backend)); else RETVAL_FALSE;   /* (the previous mode) */
	eager_clear();
	PSG(eager_gen) += 2;   /* (values kept on expressions are of the generation before: computed again) */
	if (off) return;
	char **opts = NULL; size_t nopts = 0;
	if (!ps_encode_options(options, &opts, &nopts)) { ps_free_options(opts, nopts); RETURN_THROWS(); }
	PSG(eager_backend) = backend ? zend_string_copy(backend) : zend_string_init("reference", sizeof("reference") - 1, 0);
	PSG(eager_opts) = opts; PSG(neager_opts) = nopts;
	if (inputs && zend_hash_num_elements(inputs)) {   /* the inputs' values: expressions of them compute as they are made */
		uint32_t n = zend_hash_num_elements(inputs), i = 0;
		zend_string *k; zval *v;
		ZVAL_ARR(&PSG(eager_inputs), zend_array_dup(inputs));
		PSG(eager_b) = ecalloc(n, sizeof(sk_binding));
		ps_dl *dl = ecalloc(n, sizeof(ps_dl));
		PSG(eager_dl) = dl;
		ZEND_HASH_FOREACH_STR_KEY_VAL(Z_ARRVAL(PSG(eager_inputs)), k, v) {
			ZVAL_DEREF(v);
			if (!k || Z_TYPE_P(v) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(v))) { zend_argument_type_error(2, "must map input names to Buffers\\Tensor values"); eager_clear(); RETURN_THROWS(); }
			if (!ps_tensor_dlpack(Z_OBJ_P(v), &dl[i])) { eager_clear(); RETURN_THROWS(); }
			PSG(eager_b)[i].name = ZSTR_VAL(k);
			PSG(eager_b)[i].value.kind = SK_OPERAND_TENSOR;
			PSG(eager_b)[i].value.u.tensor = &dl[i].m;
			i++;
		} ZEND_HASH_FOREACH_END();
		PSG(eager_n) = i;
	}
}

ZEND_FUNCTION(Skein_op_schema)
{
	zend_string *name;
	sk_op_id id;
	const sk_op_schema *sc;
	static const char *const kinds[] = { "int", "float", "bool", "string", "dtype", "ints", "dims", "bytes" };

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_STR(name) ZEND_PARSE_PARAMETERS_END();
	if (sk_op_lookup(ps_ctx(), ZSTR_VAL(name), &id) != SK_OK || sk_op_describe(ps_ctx(), id, &sc) != SK_OK) {
		zend_argument_value_error(1, "is not an operation of libskein (\"%s\")", ZSTR_VAL(name));
		RETURN_THROWS();
	}
	array_init(return_value);
	add_assoc_string(return_value, "name", (char *)sc->name);
	add_assoc_string(return_value, "doc", sc->doc ? (char *)sc->doc : "");
	zval ops, ats, outs;
	array_init(&ops);
	for (size_t k = 0; k < sc->noperands; k++) {
		zval o; array_init(&o);
		add_assoc_string(&o, "name", (char *)sc->operands[k].name);
		add_assoc_string(&o, "dtype", sc->operands[k].dtype_constraint ? (char *)sc->operands[k].dtype_constraint : "any");
		add_assoc_bool(&o, "optional", sc->operands[k].optional);
		add_next_index_zval(&ops, &o);
	}
	add_assoc_zval(return_value, "operands", &ops);
	array_init(&ats);
	for (size_t k = 0; k < sc->nattrs; k++) {
		zval a; array_init(&a);
		add_assoc_string(&a, "name", (char *)sc->attrs[k].name);
		add_assoc_string(&a, "kind", (unsigned)sc->attrs[k].kind < sizeof kinds / sizeof *kinds ? (char *)kinds[sc->attrs[k].kind] : "?");
		add_assoc_string(&a, "doc", sc->attrs[k].doc ? (char *)sc->attrs[k].doc : "");
		add_assoc_bool(&a, "required", !sc->attrs[k].has_default);
		add_next_index_zval(&ats, &a);
	}
	add_assoc_zval(return_value, "attributes", &ats);
	array_init(&outs);
	for (size_t k = 0; k < sc->noutputs; k++) add_next_index_string(&outs, (char *)sc->output_names[k]);
	add_assoc_zval(return_value, "outputs", &outs);
	add_assoc_string(return_value, "contract", sc->numerical_contract ? (char *)sc->numerical_contract : "");
	add_assoc_bool(return_value, "named", sc->kind == SK_OP_NAMED);
	add_assoc_string(return_value, "onnx", sc->onnx ? (char *)sc->onnx : "");
	add_assoc_string(return_value, "stablehlo", sc->stablehlo ? (char *)sc->stablehlo : "");
	add_assoc_string(return_value, "gradient", (char *)sk_op_gradient(ps_ctx(), id));
}

static void ps_free_blocks(void *p) { free(p); }

/* the blocks of a host Float32 tensor in a GGUF format (llama.cpp's reference quantisers, bit for bit): a UInt8 tensor [..., bytes of a row] */
static void quantize_blocks_impl(zend_object *t, zend_string *fmt, zval *return_value)
{
	zend_object *buf;
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	sk_dtype_info di;
	int dt;
	int64_t last, rows = 1, acc = 1, shape[SK_MAX_NDIM];
	uint64_t rb;
	uint8_t *out;

	if (zend_string_equals_literal(fmt, "q8_0")) dt = SK_Q8_0;
	else if (zend_string_equals_literal(fmt, "q4_k")) dt = SK_Q4_K;
	else if (zend_string_equals_literal(fmt, "q5_0")) dt = SK_Q5_0;
	else { zend_argument_value_error(2, "must be \"q8_0\", \"q5_0\" or \"q4_k\""); RETURN_THROWS(); }
	if (buffers_tensor_get_info(t, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) RETURN_THROWS();
	if (ti.dtype != BUFFERS_DT_FLOAT32 || !bi.host_accessible || ti.ndim < 1) { zend_argument_type_error(1, "must be a Float32 Tensor of at least one dimension"); RETURN_THROWS(); }
	if (ti.ndim > SK_MAX_NDIM) { ps_too_many_dims(ti.ndim); RETURN_THROWS(); }
	if ((uintptr_t)ti.data % 4) { zend_argument_value_error(1, "must be aligned to 4 bytes (a view at an odd byte offset: pass $t->convert($t->dtype), an aligned copy)"); RETURN_THROWS(); }
	for (int i = ti.ndim - 1; i >= 0; i--) { if (ti.shape[i] > 1 && ti.strides[i] != acc) { zend_argument_value_error(1, "must be contiguous"); RETURN_THROWS(); } acc *= ti.shape[i]; }
	if (buffers_buffer_ensure_ready(ti.buffer) == FAILURE) RETURN_THROWS();
	sk_dtype_describe((sk_dtype)dt, &di);
	last = ti.shape[ti.ndim - 1];
	if (last % di.block_elems) { zend_argument_value_error(1, "must have a last dimension of whole blocks of %u", di.block_elems); RETURN_THROWS(); }
	for (int i = 0; i < ti.ndim - 1; i++) rows *= ti.shape[i];
	rb = sk_dtype_bytes((sk_dtype)dt, last);
	out = malloc(rows * rb > 0 ? rows * rb : 1);
	if (!out) { zend_throw_error(NULL, "quantize_blocks(): out of memory"); RETURN_THROWS(); }
	for (int64_t r = 0; r < rows; r++) sk_convert(SK_FLOAT32, ti.data + r * last * 4, 1, (sk_dtype)dt, out + r * rb, 1, last);
	buf = buffers_buffer_create_foreign(out, rows * rb, true, NULL, ps_free_blocks, out);
	memcpy(shape, ti.shape, sizeof(int64_t) * ti.ndim);
	shape[ti.ndim - 1] = (int64_t)rb;
	{
		zend_object *v = buffers_tensor_create(buf, BUFFERS_DT_UINT8, ti.ndim, shape, NULL, 0);
		OBJ_RELEASE(buf);
		if (!v) RETURN_THROWS();
		RETURN_OBJ(v);
	}
}

ZEND_FUNCTION(Skein_quantize_blocks)
{
	zend_object *t, *host = NULL;
	zend_string *fmt;
	buffers_tensor_info ti;
	buffers_buffer_info bi;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR)) Z_PARAM_STR(fmt) ZEND_PARSE_PARAMETERS_END();
	/* (0.1.0-beta2) a tensor on a device (a result the default project left there): read through host memory */
	if (buffers_tensor_get_info(t, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) RETURN_THROWS();
	if (!bi.host_accessible && !(t = host = buffers_tensor_to(t, buffers_cpu_device()))) RETURN_THROWS();
	quantize_blocks_impl(t, fmt, return_value);
	if (host) OBJ_RELEASE(host);
}

/* the blocks of a GGUF format back to a host Float32 tensor of $shape (the inverse of quantize_blocks(); what cast(quantized(...), Float32) computes) */
static void dequantize_blocks_impl(zend_object *t, zend_string *fmt, HashTable *shape, zval *return_value)
{
	zend_object *buf;
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	int64_t dims[SK_MAX_NDIM], n = 1, acc = 1;
	int nd = 0, dt;
	zval *z;
	float *out;

	if (zend_string_equals_literal(fmt, "q4_0")) dt = SK_Q4_0;
	else if (zend_string_equals_literal(fmt, "q4_1")) dt = SK_Q4_1;
	else if (zend_string_equals_literal(fmt, "q5_0")) dt = SK_Q5_0;
	else if (zend_string_equals_literal(fmt, "q8_0")) dt = SK_Q8_0;
	else if (zend_string_equals_literal(fmt, "q4_k")) dt = SK_Q4_K;
	else if (zend_string_equals_literal(fmt, "q5_k")) dt = SK_Q5_K;
	else if (zend_string_equals_literal(fmt, "q6_k")) dt = SK_Q6_K;
	else if (zend_string_equals_literal(fmt, "mxfp4")) dt = SK_MXFP4;
	else if (zend_string_equals_literal(fmt, "nvfp4")) dt = SK_NVFP4;
	else if (zend_string_equals_literal(fmt, "q2_0")) dt = SK_Q2_0;
	else if (zend_string_equals_literal(fmt, "q1_0")) dt = SK_Q1_0;
	else if (zend_string_equals_literal(fmt, "iq4_nl")) dt = SK_IQ4_NL;
	else if (zend_string_equals_literal(fmt, "iq4_xs")) dt = SK_IQ4_XS;
	else if (zend_string_equals_literal(fmt, "iq3_s")) dt = SK_IQ3_S;
	else { zend_argument_value_error(2, "must be one of q4_0, q4_1, q5_0, q8_0, q4_k, q5_k, q6_k, mxfp4, nvfp4, q2_0, q1_0, iq4_nl, iq4_xs, iq3_s"); RETURN_THROWS(); }
	ZEND_HASH_FOREACH_VAL(shape, z) {
		if (nd == SK_MAX_NDIM || Z_TYPE_P(z) != IS_LONG || Z_LVAL_P(z) < 0) { zend_argument_value_error(3, "must be a list of at most %d sizes", SK_MAX_NDIM); RETURN_THROWS(); }
		dims[nd++] = Z_LVAL_P(z);
		n *= Z_LVAL_P(z);
	} ZEND_HASH_FOREACH_END();
	if (buffers_tensor_get_info(t, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) RETURN_THROWS();
	if (ti.dtype != BUFFERS_DT_UINT8 || !bi.host_accessible) { zend_argument_type_error(1, "must be a UInt8 Tensor"); RETURN_THROWS(); }
	for (int i = ti.ndim - 1; i >= 0; i--) { if (ti.shape[i] > 1 && ti.strides[i] != acc) { zend_argument_value_error(1, "must be contiguous"); RETURN_THROWS(); } acc *= ti.shape[i]; }
	if ((uint64_t)acc != sk_dtype_bytes((sk_dtype)dt, n)) { zend_argument_value_error(1, "must hold the %" PRIu64 " bytes of %" PRId64 " elements of %s", sk_dtype_bytes((sk_dtype)dt, n), n, ZSTR_VAL(fmt)); RETURN_THROWS(); }
	if (buffers_buffer_ensure_ready(ti.buffer) == FAILURE) RETURN_THROWS();
	out = malloc(n > 0 ? (size_t)n * 4 : 4);
	if (!out) { zend_throw_error(NULL, "dequantize_blocks(): out of memory"); RETURN_THROWS(); }
	sk_convert((sk_dtype)dt, ti.data, 1, SK_FLOAT32, out, 1, n);
	buf = buffers_buffer_create_foreign(out, (size_t)n * 4, true, NULL, ps_free_blocks, out);
	{
		zend_object *v = buffers_tensor_create(buf, BUFFERS_DT_FLOAT32, nd, dims, NULL, 0);
		OBJ_RELEASE(buf);
		if (!v) RETURN_THROWS();
		RETURN_OBJ(v);
	}
}

ZEND_FUNCTION(Skein_dequantize_blocks)
{
	zend_object *t, *host = NULL;
	zend_string *fmt;
	HashTable *shape;
	buffers_tensor_info ti;
	buffers_buffer_info bi;

	ZEND_PARSE_PARAMETERS_START(3, 3) Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR)) Z_PARAM_STR(fmt) Z_PARAM_ARRAY_HT(shape) ZEND_PARSE_PARAMETERS_END();
	/* (0.1.0-beta2) a tensor on a device (a result the default project left there): read through host memory */
	if (buffers_tensor_get_info(t, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) RETURN_THROWS();
	if (!bi.host_accessible && !(t = host = buffers_tensor_to(t, buffers_cpu_device()))) RETURN_THROWS();
	dequantize_blocks_impl(t, fmt, shape, return_value);
	if (host) OBJ_RELEASE(host);
}

ZEND_FUNCTION(Skein_quantized)
{
	zend_object *t;
	zend_string *fmt;
	HashTable *shape;
	int64_t dims[SK_MAX_NDIM];
	int nd = 0, dt;
	zval *z;

	ZEND_PARSE_PARAMETERS_START(3, 3) Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR)) Z_PARAM_STR(fmt) Z_PARAM_ARRAY_HT(shape) ZEND_PARSE_PARAMETERS_END();
	if (zend_string_equals_literal(fmt, "q4_0")) dt = SK_Q4_0;
	else if (zend_string_equals_literal(fmt, "q4_1")) dt = SK_Q4_1;
	else if (zend_string_equals_literal(fmt, "q5_0")) dt = SK_Q5_0;
	else if (zend_string_equals_literal(fmt, "q8_0")) dt = SK_Q8_0;
	else if (zend_string_equals_literal(fmt, "q4_k")) dt = SK_Q4_K;
	else if (zend_string_equals_literal(fmt, "q5_k")) dt = SK_Q5_K;
	else if (zend_string_equals_literal(fmt, "q6_k")) dt = SK_Q6_K;
	else if (zend_string_equals_literal(fmt, "mxfp4")) dt = SK_MXFP4;
	else if (zend_string_equals_literal(fmt, "nvfp4")) dt = SK_NVFP4;
	else if (zend_string_equals_literal(fmt, "q2_0")) dt = SK_Q2_0;
	else if (zend_string_equals_literal(fmt, "q1_0")) dt = SK_Q1_0;
	else if (zend_string_equals_literal(fmt, "iq4_nl")) dt = SK_IQ4_NL;
	else if (zend_string_equals_literal(fmt, "iq4_xs")) dt = SK_IQ4_XS;
	else if (zend_string_equals_literal(fmt, "iq3_s")) dt = SK_IQ3_S;
	else { zend_argument_value_error(2, "must be one of q4_0, q4_1, q5_0, q8_0, q4_k, q5_k, q6_k, mxfp4, nvfp4, q2_0, q1_0, iq4_nl, iq4_xs, iq3_s"); RETURN_THROWS(); }
	ZEND_HASH_FOREACH_VAL(shape, z) {
		if (nd == SK_MAX_NDIM || Z_TYPE_P(z) != IS_LONG || Z_LVAL_P(z) < 0) { zend_argument_value_error(3, "must be a list of at most %d sizes", SK_MAX_NDIM); RETURN_THROWS(); }
		dims[nd++] = Z_LVAL_P(z);
	} ZEND_HASH_FOREACH_END();
	RETURN_EXPR(ps_quantized_leaf(t, dt, dims, nd));
}

/* ---- tensor and model files ---- */

ZEND_FUNCTION(Skein_load)
{
	zend_string *path;
	HashTable *options = NULL;
	char **opts = NULL;
	size_t nopts = 0;
	sk_graph *g = NULL;
	sk_status st;

	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_PATH_STR(path) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(options) ZEND_PARSE_PARAMETERS_END();
	if (!ps_encode_options(options, &opts, &nopts)) { ps_free_options(opts, nopts); RETURN_THROWS(); }
	st = sk_load(ps_ctx(), ZSTR_VAL(path), (const char *const *)opts, nopts, &g);
	ps_free_options(opts, nopts);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	RETURN_OBJ(ps_graph_wrap(g));
}

ZEND_FUNCTION(Skein_save)
{
	zend_object *gobj = NULL;
	HashTable *values = NULL, *options = NULL;
	zend_string *path;
	char **opts = NULL;
	size_t nopts = 0;
	zval made;
	sk_graph *g;
	sk_status st;

	zval *what;

	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_ZVAL(what) Z_PARAM_PATH_STR(path) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(options) ZEND_PARSE_PARAMETERS_END();
	if (Z_TYPE_P(what) == IS_ARRAY) values = Z_ARRVAL_P(what);
	else if (Z_TYPE_P(what) == IS_OBJECT && Z_OBJCE_P(what) == ps_ce_graph) gobj = Z_OBJ_P(what);
	else { zend_argument_type_error(1, "must be of type Skein\\Graph|array, %s given", zend_zval_type_name(what)); RETURN_THROWS(); }
	ZVAL_UNDEF(&made);
	if (values) {   /* [name => Tensor|Expression]: a Graph of them */
		zval arr;
		ZVAL_ARR(&arr, values);
		if (object_init_ex(&made, ps_ce_graph) == FAILURE) RETURN_THROWS();
		zend_call_known_instance_method_with_1_params(ps_ce_graph->constructor, Z_OBJ(made), NULL, &arr);
		if (EG(exception)) { zval_ptr_dtor(&made); RETURN_THROWS(); }
		gobj = Z_OBJ(made);
	}
	if (!(g = ps_graph_handle(gobj))) { zval_ptr_dtor(&made); zend_throw_error(NULL, "This Graph was not constructed"); RETURN_THROWS(); }
	if (!ps_encode_options(options, &opts, &nopts)) { ps_free_options(opts, nopts); zval_ptr_dtor(&made); RETURN_THROWS(); }
	st = sk_save(g, ZSTR_VAL(path), (const char *const *)opts, nopts);
	ps_free_options(opts, nopts);
	zval_ptr_dtor(&made);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

ZEND_FUNCTION(Skein_copy_into)
{
	zval *zd, *zs;
	ps_dl d, s;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_OBJECT(zd)
		Z_PARAM_OBJECT(zs)
	ZEND_PARSE_PARAMETERS_END();
	if (!buffers_is_tensor(Z_OBJ_P(zd))) { zend_argument_type_error(1, "must be a Tensor"); RETURN_THROWS(); }
	if (!buffers_is_tensor(Z_OBJ_P(zs))) { zend_argument_type_error(2, "must be a Tensor"); RETURN_THROWS(); }
	if (!ps_tensor_dlpack(Z_OBJ_P(zd), &d) || !ps_tensor_dlpack(Z_OBJ_P(zs), &s)) RETURN_THROWS();
	sk_status st = sk_copy(ps_ctx(), &d.m, &s.m);
	ps_tensor_written(Z_OBJ_P(zd));   /* (a host copy of the destination PHP read before is stale) */
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

ZEND_FUNCTION(Skein_tensors_info)
{
	zend_string *path;
	char *json = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_PATH_STR(path) ZEND_PARSE_PARAMETERS_END();
	if (sk_tensors_info(ps_ctx(), ZSTR_VAL(path), &json) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 512);
	sk_free_string(json);
}
