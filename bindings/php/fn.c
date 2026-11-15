/* The functions of the Skein namespace: PHP argument parsing (with PHP's argument errors) and sk_apply(). */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "ext/json/php_json.h"
#include "skein_arginfo.h"

#define MAX_OPERANDS 64
#define MAXD BUFFERS_MAX_NDIM

sk_expr *ps_apply1(int op, const ps_operand *ops, uint32_t n, const sk_attr *attrs, size_t nattrs)
{
	sk_value v[MAX_OPERANDS];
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

static bool is_tensorish(zval *v) { return Z_TYPE_P(v) == IS_OBJECT && (ps_is_expr(Z_OBJ_P(v)) || buffers_is_tensor(Z_OBJ_P(v))); }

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
			zend_argument_type_error(argno, "the float value does not fit a %s tensor; use cast()", buffers_dtype_describe(dt)->name);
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
		if (!fits) { zend_argument_value_error(argno, "%" PRId64 " is out of range for %s; cast() the tensor first", i, d->name); return false; }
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

ZEND_FUNCTION(Skein_set_matmul_precision)
{
	zend_string *prec = NULL;
	sk_precision pr = SK_PRECISION_DEFAULT;
	zval v;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_STR_OR_NULL(prec) ZEND_PARSE_PARAMETERS_END();
	if (prec && sk_precision_parse(ZSTR_VAL(prec), &pr) != SK_OK) { zend_argument_value_error(1, "must be 'medium', 'high', 'highest', 'default' or null"); RETURN_THROWS(); }
	if (pr) ZVAL_STRING(&v, sk_precision_name(pr)); else ZVAL_NULL(&v);   /* (the default Context with this matmul precision) */
	bool ok = ps_context_default_set("matmul_precision", &v);
	zval_ptr_dtor(&v);
	if (!ok) RETURN_THROWS();
}

FN_BINARY(floor_divide, PS_OP_FloorDivide) FN_BINARY(remainder, PS_OP_Remainder)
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

ZEND_FUNCTION(Skein_cast)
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
	r = ps_apply1(PS_OP_Cast, &o, 1, &at, 1);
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
	if (nd == 0) { zend_argument_value_error(1, "must not contain a 0-d tensor: reshape() it first"); goto fail; }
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

ZEND_FUNCTION(Skein_permute_dims)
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
	r = ps_apply1(PS_OP_PermuteDims, &o, 1, &at, 1);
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

ZEND_FUNCTION(Skein_topk)
{
	zval *a;
	zend_long k, axis = -1;
	bool largest = true;
	ps_operand o;
	sk_attr at[3];
	sk_value v;
	sk_expr *out[2];

	ZEND_PARSE_PARAMETERS_START(2, 4) Z_PARAM_ZVAL(a) Z_PARAM_LONG(k) Z_PARAM_OPTIONAL Z_PARAM_LONG(axis) Z_PARAM_BOOL(largest) ZEND_PARSE_PARAMETERS_END();
	if (!ps_operand_from_zval(a, 1, &o)) RETURN_THROWS();
	if (!norm_axis(a, &axis, 3)) { ps_operand_release(&o); RETURN_THROWS(); }
	at[0] = a_int("k", k);
	at[1] = a_int("axis", axis);
	at[2] = a_bool("largest", largest);
	v = ps_operand_value(&o);
	ps_ctx();
	if (sk_apply(ps_ctx(), PSG(ops)[PS_OP_TOPK], &v, 1, at, 3, out, 2) != SK_OK) { ps_operand_release(&o); ps_throw(); RETURN_THROWS(); }
	ps_operand_release(&o);
	array_init_size(return_value, 2);
	add_next_index_object(return_value, ps_expr_object(out[0]));
	add_next_index_object(return_value, ps_expr_object(out[1]));
	sk_expr_release(out[0]);
	sk_expr_release(out[1]);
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

ZEND_FUNCTION(Skein_scatter_add)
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
	r = ps_apply1(PS_OP_ScatterAdd, o, 3, &at, 1);
	release_ops(o, 3);
	RETURN_EXPR(r);
}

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

zend_result ps_operator_handler(uint8_t opcode, zval *result, zval *op1, zval *op2)
{
	int op;
	ps_operand o[2];
	sk_expr *r;

	switch (opcode) {
	case ZEND_ADD: op = PS_OP_Add; break;
	case ZEND_SUB: op = PS_OP_Sub; break;
	case ZEND_MUL: op = PS_OP_Mul; break;
	case ZEND_DIV: op = PS_OP_Div; break;
	case ZEND_MOD: op = PS_OP_Remainder; break;
	case ZEND_POW: op = PS_OP_Pow; break;
	default: return FAILURE;
	}
	if (!ps_operand_from_zval(op1, 0, &o[0])) return FAILURE;
	if (!ps_operand_from_zval(op2, 0, &o[1])) { release_ops(o, 1); return FAILURE; }
	if (op == PS_OP_Mul && !o[0].kind && o[1].kind == 2 && o[1].i == -1 && dtype_of(op1) != BUFFERS_DT_BOOL) {
		r = ps_apply1(PS_OP_Neg, o, 1, NULL, 0);   /* PHP compiles -$x as $x * -1 */
	} else {
		r = ps_apply1(op, o, 2, NULL, 0);
	}
	release_ops(o, 2);
	if (!r) return FAILURE;   /* the exception is pending */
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
	sk_value v[12];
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

ZEND_FUNCTION(Skein_cross_entropy)
{
	zval *zs[2];
	zend_string *red = NULL;
	zend_long ig = 0;
	bool ig_null = true;

	ZEND_PARSE_PARAMETERS_START(2, 4) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_OPTIONAL Z_PARAM_STR(red) Z_PARAM_LONG_OR_NULL(ig, ig_null) ZEND_PARSE_PARAMETERS_END();
	int64_t r = !red || zend_string_equals_literal(red, "mean") ? 0 : zend_string_equals_literal(red, "sum") ? 1 : zend_string_equals_literal(red, "none") ? 2 : -1;
	if (r < 0) { zend_argument_value_error(3, "must be 'mean', 'sum' or 'none'"); RETURN_THROWS(); }
	sk_attr at[2] = { a_int("reduction", r), a_int("ignore_index", ig_null ? SK_NO_IGNORE_INDEX : ig) };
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

ZEND_FUNCTION(Skein_rope)
{
	zval *x, *pos, *ff = NULL, *z;
	double theta, af = 1.0;
	zend_long rd = 0;
	bool inter = false;
	HashTable *scaling = NULL;
	zend_string *k;

	ZEND_PARSE_PARAMETERS_START(3, 6) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(pos) Z_PARAM_DOUBLE(theta) Z_PARAM_OPTIONAL Z_PARAM_LONG(rd) Z_PARAM_BOOL(inter) Z_PARAM_ARRAY_HT(scaling) ZEND_PARSE_PARAMETERS_END();
	if (scaling) ZEND_HASH_FOREACH_STR_KEY_VAL(scaling, k, z) {
		if (k && zend_string_equals_literal(k, "freq_factors")) ff = z;
		else if (k && zend_string_equals_literal(k, "attn_factor") && (Z_TYPE_P(z) == IS_DOUBLE || Z_TYPE_P(z) == IS_LONG)) af = zval_get_double(z);
		else { zend_argument_value_error(6, "takes the keys \"freq_factors\" (Float32 [rotaryDim / 2]) and \"attn_factor\" (a number)"); RETURN_THROWS(); }
	} ZEND_HASH_FOREACH_END();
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
	zval *q, *k, *v, *m = NULL;
	double scale = 0;
	bool scale_null = true;

	bool causal = false;

	ZEND_PARSE_PARAMETERS_START(3, 6) Z_PARAM_ZVAL(q) Z_PARAM_ZVAL(k) Z_PARAM_ZVAL(v) Z_PARAM_OPTIONAL Z_PARAM_ZVAL_OR_NULL(m) Z_PARAM_DOUBLE_OR_NULL(scale, scale_null) Z_PARAM_BOOL(causal) ZEND_PARSE_PARAMETERS_END();
	zval *zs[4] = { q, k, v, m };
	sk_attr at[2] = { a_bool("causal", causal), a_float("scale", scale) };
	named(return_value, PS_OP_Attention, zs, 4, at, scale_null ? 1 : 2, 1);
}

ZEND_FUNCTION(Skein_attention_kv)
{
	zval *q, *k, *v, *kc, *vc, *pos, *slots = NULL;
	zend_long h, hk, window = 0;
	double scale = 0;
	bool scale_null = true;
	zend_string *layout = NULL;

	ZEND_PARSE_PARAMETERS_START(8, 12) Z_PARAM_ZVAL(q) Z_PARAM_ZVAL(k) Z_PARAM_ZVAL(v) Z_PARAM_ZVAL(kc) Z_PARAM_ZVAL(vc) Z_PARAM_ZVAL(pos) Z_PARAM_LONG(h) Z_PARAM_LONG(hk)
		Z_PARAM_OPTIONAL Z_PARAM_DOUBLE_OR_NULL(scale, scale_null) Z_PARAM_LONG(window) Z_PARAM_STR(layout) Z_PARAM_ZVAL_OR_NULL(slots) ZEND_PARSE_PARAMETERS_END();
	int cl = 0;
	if (layout && zend_string_equals_literal(layout, "positions")) cl = 1;
	else if (layout && !zend_string_equals_literal(layout, "heads")) { zend_argument_value_error(11, "must be \"heads\" ([B, Hk, MAX, D]) or \"positions\" ([B, MAX, Hk, D])"); RETURN_THROWS(); }
	zval *zs[7] = { q, k, v, kc, vc, pos, slots };
	sk_attr at[5] = { a_int("heads", h), a_int("kv_heads", hk), a_int("window", window), a_int("cache_layout", cl), a_float("scale", scale) };
	named(return_value, PS_OP_AttentionKv, zs, slots ? 7 : 6, at, scale_null ? 4 : 5, 3);
}

ZEND_FUNCTION(Skein_set_rows)
{
	zval *zs[3];

	ZEND_PARSE_PARAMETERS_START(3, 3) Z_PARAM_ZVAL(zs[0]) Z_PARAM_ZVAL(zs[1]) Z_PARAM_ZVAL(zs[2]) ZEND_PARSE_PARAMETERS_END();
	named(return_value, PS_OP_SetRows, zs, 3, NULL, 0, 1);
}

ZEND_FUNCTION(Skein_gated_delta_rule)
{
	zval *q, *k, *v, *g, *b, *st;
	double scale = 0;
	bool scale_null = true, l2 = true;

	ZEND_PARSE_PARAMETERS_START(6, 8) Z_PARAM_ZVAL(q) Z_PARAM_ZVAL(k) Z_PARAM_ZVAL(v) Z_PARAM_ZVAL(g) Z_PARAM_ZVAL(b) Z_PARAM_ZVAL(st)
		Z_PARAM_OPTIONAL Z_PARAM_DOUBLE_OR_NULL(scale, scale_null) Z_PARAM_BOOL(l2) ZEND_PARSE_PARAMETERS_END();
	zval *zs[6] = { q, k, v, g, b, st };
	sk_attr at[2] = { a_bool("l2", l2), a_float("scale", scale) };
	named(return_value, PS_OP_GatedDeltaRule, zs, 6, at, scale_null ? 1 : 2, 2);
}

ZEND_FUNCTION(Skein_causal_conv1d)
{
	zval *x, *st, *w;
	bool silu = false;

	ZEND_PARSE_PARAMETERS_START(3, 4) Z_PARAM_ZVAL(x) Z_PARAM_ZVAL(st) Z_PARAM_ZVAL(w) Z_PARAM_OPTIONAL Z_PARAM_BOOL(silu) ZEND_PARSE_PARAMETERS_END();
	zval *zs[3] = { x, st, w };
	sk_attr at[1] = { a_bool("silu", silu) };
	named(return_value, PS_OP_CausalConv1d, zs, 3, at, 1, 2);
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

ZEND_FUNCTION(Skein_scan_loop)
{
	HashTable *ho, *hc, *hx, *hi, *hs;
	zend_long length;
	bool reverse = false, checkpoint = false;
	sk_expr **o = NULL, **c = NULL, **x = NULL, **in = NULL, **xs = NULL, **out = NULL;
	uint32_t no = 0, nc = 0, nx = 0, ni = 0, ns = 0;

	ZEND_PARSE_PARAMETERS_START(6, 8) Z_PARAM_ARRAY_HT(ho) Z_PARAM_ARRAY_HT(hc) Z_PARAM_ARRAY_HT(hx) Z_PARAM_ARRAY_HT(hi) Z_PARAM_ARRAY_HT(hs) Z_PARAM_LONG(length)
		Z_PARAM_OPTIONAL Z_PARAM_BOOL(reverse) Z_PARAM_BOOL(checkpoint) ZEND_PARSE_PARAMETERS_END();
	bool ok = scan_list(ho, 1, &o, &no) && scan_list(hc, 2, &c, &nc) && scan_list(hx, 3, &x, &nx) && scan_list(hi, 4, &in, &ni) && scan_list(hs, 5, &xs, &ns);
	if (ok && (ni != nc || ns != nx)) { zend_value_error("Skein\\scan_loop(): %u carries and %u initial values, %u row parameters and %u stacked tensors", nc, ni, nx, ns); ok = false; }
	if (ok) {
		out = ecalloc(no ? no : 1, sizeof *out);
		if (sk_scan(ps_ctx(), o, no, c, nc, x, nx, in, xs, length, (reverse ? SK_SCAN_REVERSE : 0) | (checkpoint ? SK_SCAN_CHECKPOINT : 0), out) != SK_OK) { ps_throw(); ok = false; }
	}
	if (ok) {
		array_init_size(return_value, no);
		for (uint32_t k = 0; k < no; k++) { zval e; ZVAL_OBJ(&e, ps_expr_object(out[k])); sk_expr_release(out[k]); zend_hash_next_index_insert(Z_ARRVAL_P(return_value), &e); }
	}
	sk_expr **lists[5] = { o, c, x, in, xs };
	uint32_t ns_[5] = { no, nc, nx, ni, ns };
	for (int l = 0; l < 5; l++) { if (!lists[l]) continue; for (uint32_t k = 0; k < ns_[l]; k++) if (lists[l][k]) sk_expr_release(lists[l][k]); efree(lists[l]); }
	if (out) efree(out);
	if (!ok) RETURN_THROWS();
}

/* a list of expressions as an array of Skein\Expression objects (taking the references) */
static void expr_list_return(zval *return_value, sk_expr **out, uint32_t n)
{
	array_init_size(return_value, n);
	for (uint32_t k = 0; k < n; k++) { zval e; ZVAL_OBJ(&e, ps_expr_object(out[k])); sk_expr_release(out[k]); zend_hash_next_index_insert(Z_ARRVAL_P(return_value), &e); }
}

static void expr_list_free(sk_expr **l, uint32_t n)
{
	if (!l) return;
	for (uint32_t k = 0; k < n; k++) if (l[k]) sk_expr_release(l[k]);
	efree(l);
}

ZEND_FUNCTION(Skein_while_loop_op)
{
	zval *zc;
	HashTable *hn, *hp, *hi;
	zend_long max_trips = -1;
	sk_expr **n = NULL, **p = NULL, **in = NULL, **out = NULL;
	uint32_t nn = 0, np = 0, ni = 0;
	ps_operand oc = { 0 };

	ZEND_PARSE_PARAMETERS_START(4, 5) Z_PARAM_ZVAL(zc) Z_PARAM_ARRAY_HT(hn) Z_PARAM_ARRAY_HT(hp) Z_PARAM_ARRAY_HT(hi) Z_PARAM_OPTIONAL Z_PARAM_LONG(max_trips) ZEND_PARSE_PARAMETERS_END();
	bool ok = ps_operand_from_zval(zc, 1, &oc) && scan_list(hn, 2, &n, &nn) && scan_list(hp, 3, &p, &np) && scan_list(hi, 4, &in, &ni);
	if (ok && (nn != np || ni != np)) { zend_value_error("Skein\\while_loop_op(): %u carries, %u next values and %u initial values", np, nn, ni); ok = false; }
	if (ok) {
		out = ecalloc(np ? np : 1, sizeof *out);
		if (sk_while_loop(ps_ctx(), oc.e, n, p, np, in, max_trips, out) != SK_OK) { ps_throw(); ok = false; }
	}
	if (ok) expr_list_return(return_value, out, np);
	expr_list_free(n, nn); expr_list_free(p, np); expr_list_free(in, ni);
	if (out) efree(out);
	ps_operand_release(&oc);
	if (!ok) RETURN_THROWS();
}

ZEND_FUNCTION(Skein_cond_op)
{
	zval *zp;
	HashTable *ht, *hf, *hp = NULL, *ho = NULL;
	sk_expr **t = NULL, **f = NULL, **p = NULL, **o = NULL, **out = NULL;
	uint32_t nt = 0, nf = 0, np = 0, no = 0;
	ps_operand op = { 0 };

	ZEND_PARSE_PARAMETERS_START(3, 5) Z_PARAM_ZVAL(zp) Z_PARAM_ARRAY_HT(ht) Z_PARAM_ARRAY_HT(hf) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(hp) Z_PARAM_ARRAY_HT(ho) ZEND_PARSE_PARAMETERS_END();
	bool ok = ps_operand_from_zval(zp, 1, &op) && scan_list(ht, 2, &t, &nt) && scan_list(hf, 3, &f, &nf);
	if (ok && hp) ok = scan_list(hp, 4, &p, &np);
	if (ok && ho) ok = scan_list(ho, 5, &o, &no);
	if (ok && (nt != nf || np != no)) { zend_value_error("Skein\\cond_op(): %u and %u results, %u parameters and %u operands", nt, nf, np, no); ok = false; }
	if (ok) {
		out = ecalloc(nt ? nt : 1, sizeof *out);
		if (sk_cond(ps_ctx(), op.e, t, f, nt, p, np, o, out) != SK_OK) { ps_throw(); ok = false; }
	}
	if (ok) expr_list_return(return_value, out, nt);
	expr_list_free(t, nt); expr_list_free(f, nf); expr_list_free(p, np); expr_list_free(o, no);
	if (out) efree(out);
	ps_operand_release(&op);
	if (!ok) RETURN_THROWS();
}

ZEND_FUNCTION(Skein_custom_vjp_op)
{
	HashTable *ho, *hp, *hc, *hg, *hv;
	sk_expr **o = NULL, **p = NULL, **c = NULL, **g = NULL, **v = NULL, **out = NULL;
	uint32_t no = 0, np = 0, nc = 0, ng = 0, nv = 0;

	ZEND_PARSE_PARAMETERS_START(5, 5) Z_PARAM_ARRAY_HT(ho) Z_PARAM_ARRAY_HT(hp) Z_PARAM_ARRAY_HT(hc) Z_PARAM_ARRAY_HT(hg) Z_PARAM_ARRAY_HT(hv) ZEND_PARSE_PARAMETERS_END();
	bool ok = scan_list(ho, 1, &o, &no) && scan_list(hp, 2, &p, &np) && scan_list(hc, 3, &c, &nc) && scan_list(hv, 5, &v, &nv);
	if (ok) {   /* the gradients: expressions or null */
		zval *z;
		uint32_t k = 0;
		ng = zend_hash_num_elements(hg);
		g = ecalloc(ng ? ng : 1, sizeof *g);
		ZEND_HASH_FOREACH_VAL(hg, z) {
			ps_operand q;
			if (Z_TYPE_P(z) == IS_NULL) { k++; continue; }
			if (!ps_operand_from_zval(z, 4, &q) || !q.e) { if (!EG(exception)) zend_argument_type_error(4, "must hold Skein\\Expression values or null"); ok = false; break; }
			g[k++] = q.e;
		} ZEND_HASH_FOREACH_END();
	}
	if (ok && (nc != no || ng != np || nv != np)) { zend_value_error("Skein\\custom_vjp_op(): %u outputs and %u cotangents, %u parameters, %u gradients and %u operands", no, nc, np, ng, nv); ok = false; }
	if (ok) {
		out = ecalloc(no ? no : 1, sizeof *out);
		if (sk_custom_vjp(ps_ctx(), o, no, p, np, c, g, v, out) != SK_OK) { ps_throw(); ok = false; }
	}
	if (ok) expr_list_return(return_value, out, no);
	expr_list_free(o, no); expr_list_free(p, np); expr_list_free(c, nc); expr_list_free(g, ng); expr_list_free(v, nv);
	if (out) efree(out);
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
			PSG(eager_b)[i].value.kind = SK_VALUE_TENSOR;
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

ZEND_FUNCTION(Skein_quantize)
{
	zval *x;
	zend_string *fmt = NULL;
	ps_operand o;
	sk_attr at;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_ZVAL(x) Z_PARAM_OPTIONAL Z_PARAM_STR(fmt) ZEND_PARSE_PARAMETERS_END();
	if (fmt && !zend_string_equals_literal(fmt, "q8_1")) { zend_argument_value_error(2, "must be \"q8_1\" (the one format skein quantises into)"); RETURN_THROWS(); }
	if (!ps_operand_from_zval(x, 1, &o)) RETURN_THROWS();
	at = a_dtype("dtype", SK_Q8_1);
	r = ps_apply1(PS_OP_Cast, &o, 1, &at, 1);
	ps_operand_release(&o);
	RETURN_EXPR(r);
}

static void ps_free_blocks(void *p) { free(p); }

/* the blocks of a host Float32 tensor in a GGUF format (llama.cpp's reference quantisers, bit for bit): a UInt8 tensor [..., bytes of a row] */
ZEND_FUNCTION(Skein_quantize_blocks)
{
	zend_object *t, *buf;
	zend_string *fmt;
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	sk_dtype_info di;
	int dt;
	int64_t last, rows = 1, acc = 1, shape[BUFFERS_MAX_NDIM];
	uint64_t rb;
	uint8_t *out;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR)) Z_PARAM_STR(fmt) ZEND_PARSE_PARAMETERS_END();
	if (zend_string_equals_literal(fmt, "q8_0")) dt = SK_Q8_0;
	else if (zend_string_equals_literal(fmt, "q4_k")) dt = SK_Q4_K;
	else if (zend_string_equals_literal(fmt, "q5_0")) dt = SK_Q5_0;
	else { zend_argument_value_error(2, "must be \"q8_0\", \"q5_0\" or \"q4_k\""); RETURN_THROWS(); }
	if (buffers_tensor_get_info(t, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) RETURN_THROWS();
	if (ti.dtype != BUFFERS_DT_FLOAT32 || !bi.host_accessible || ti.ndim < 1) { zend_argument_type_error(1, "must be a host Float32 Tensor of at least one dimension"); RETURN_THROWS(); }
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

/* the blocks of a GGUF format back to a host Float32 tensor of $shape (the inverse of quantize_blocks(); what cast(quantized(...), Float32) computes) */
ZEND_FUNCTION(Skein_dequantize_blocks)
{
	zend_object *t, *buf;
	zend_string *fmt;
	HashTable *shape;
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	int64_t dims[BUFFERS_MAX_NDIM], n = 1, acc = 1;
	int nd = 0, dt;
	zval *z;
	float *out;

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
	else { zend_argument_value_error(2, "must be one of q4_0, q4_1, q5_0, q8_0, q4_k, q5_k, q6_k, mxfp4, nvfp4"); RETURN_THROWS(); }
	ZEND_HASH_FOREACH_VAL(shape, z) {
		if (nd == BUFFERS_MAX_NDIM || Z_TYPE_P(z) != IS_LONG || Z_LVAL_P(z) < 0) { zend_argument_value_error(3, "must be a list of at most %d sizes", BUFFERS_MAX_NDIM); RETURN_THROWS(); }
		dims[nd++] = Z_LVAL_P(z);
		n *= Z_LVAL_P(z);
	} ZEND_HASH_FOREACH_END();
	if (buffers_tensor_get_info(t, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) RETURN_THROWS();
	if (ti.dtype != BUFFERS_DT_UINT8 || !bi.host_accessible) { zend_argument_type_error(1, "must be a host UInt8 Tensor"); RETURN_THROWS(); }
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

ZEND_FUNCTION(Skein_quantized)
{
	zend_object *t;
	zend_string *fmt;
	HashTable *shape;
	int64_t dims[BUFFERS_MAX_NDIM];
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
	else { zend_argument_value_error(2, "must be one of q4_0, q4_1, q5_0, q8_0, q4_k, q5_k, q6_k, mxfp4, nvfp4"); RETURN_THROWS(); }
	ZEND_HASH_FOREACH_VAL(shape, z) {
		if (nd == BUFFERS_MAX_NDIM || Z_TYPE_P(z) != IS_LONG || Z_LVAL_P(z) < 0) { zend_argument_value_error(3, "must be a list of at most %d sizes", BUFFERS_MAX_NDIM); RETURN_THROWS(); }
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
	if (sk_copy(ps_ctx(), &d.m, &s.m) != SK_OK) { ps_throw(); RETURN_THROWS(); }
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
