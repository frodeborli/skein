/* Skein\composite(): a named composite defined in PHP, as a libskein external node whose decomposition calls the PHP callable. A backend
 * listed in $backends may run it as one kernel (onnxruntime: MatMulNBits, GroupQueryAttention); every other backend runs the decomposition. */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "skein_arginfo.h"

typedef struct {
	char *name;
	zval attrs;                     /* array of scalars and lists, as given */
	zval fn;                        /* fn(array $operands, array $attrs): list<Expression|Tensor> */
	uint32_t noutputs;
} ps_composite;

static void composite_free(void *p)
{
	ps_composite *c = p;

	free(c->name);
	zval_ptr_dtor(&c->attrs);
	zval_ptr_dtor(&c->fn);
	free(c);
}

static sk_status composite_decompose(void *user_data, sk_context *ctx, const sk_expr *const *operands, size_t n, const sk_attr *attrs, size_t nattrs,
	sk_expr **outputs, size_t noutputs)
{
	ps_composite *c = user_data;
	zval ops, args[2], ret, *z;
	uint32_t i = 0;

	(void)ctx; (void)attrs; (void)nattrs;
	array_init_size(&ops, (uint32_t)n);
	for (size_t k = 0; k < n; k++) {
		zval v;
		ps_expr_to_zval((sk_expr *)operands[k], &v);
		add_next_index_zval(&ops, &v);
	}
	ZVAL_COPY_VALUE(&args[0], &ops);
	ZVAL_COPY(&args[1], &c->attrs);
	ZVAL_UNDEF(&ret);
	if (call_user_function(NULL, NULL, &c->fn, &ret, 2, args) == FAILURE || EG(exception)) {
		zval_ptr_dtor(&ops); zval_ptr_dtor(&args[1]); zval_ptr_dtor(&ret);
		return SK_E_VALUE;
	}
	zval_ptr_dtor(&ops); zval_ptr_dtor(&args[1]);
	if (Z_TYPE(ret) != IS_ARRAY || zend_hash_num_elements(Z_ARRVAL(ret)) != c->noutputs || noutputs != c->noutputs) {
		zend_throw_error(NULL, "The decomposition of '%s' must return a list of %u outputs", c->name, c->noutputs);
		zval_ptr_dtor(&ret);
		return SK_E_VALUE;
	}
	ZEND_HASH_FOREACH_VAL(Z_ARRVAL(ret), z) {
		ps_operand o;

		ZVAL_DEREF(z);
		if (Z_TYPE_P(z) != IS_OBJECT || !(ps_is_expr(Z_OBJ_P(z)) || buffers_is_tensor(Z_OBJ_P(z))) || !ps_operand_from_zval(z, 0, &o)) {
			if (!EG(exception)) zend_throw_error(NULL, "The decomposition of '%s' must return Tensors or Expressions", c->name);
			while (i) sk_expr_release(outputs[--i]);
			zval_ptr_dtor(&ret);
			return SK_E_VALUE;
		}
		outputs[i++] = o.e;
	} ZEND_HASH_FOREACH_END();
	zval_ptr_dtor(&ret);
	return SK_OK;
}

/* PHP attributes as sk_attr (strings point into the array, which outlives the call) */
static bool convert_attrs(HashTable *ht, sk_attr *out, int64_t (*ints)[16], uint32_t *n)
{
	zend_string *k;
	zend_ulong h;
	zval *v;

	*n = 0;
	ZEND_HASH_FOREACH_KEY_VAL(ht, h, k, v) {
		sk_attr *a = &out[*n];

		(void)h;
		if (*n == 32) { zend_argument_value_error(3, "has too many attributes"); return false; }
		if (!k) { zend_argument_value_error(3, "must be keyed by attribute names"); return false; }
		memset(a, 0, sizeof *a);
		a->name = ZSTR_VAL(k);
		ZVAL_DEREF(v);
		switch (Z_TYPE_P(v)) {
		case IS_LONG: a->kind = SK_ATTR_INT; a->u.i = Z_LVAL_P(v); break;
		case IS_DOUBLE: a->kind = SK_ATTR_FLOAT; a->u.f = Z_DVAL_P(v); break;
		case IS_TRUE: case IS_FALSE: a->kind = SK_ATTR_BOOL; a->u.b = Z_TYPE_P(v) == IS_TRUE; break;
		case IS_STRING: a->kind = SK_ATTR_STRING; a->u.s = Z_STRVAL_P(v); break;
		case IS_ARRAY: {
			zval *e;
			uint32_t c = 0;

			ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(v), e) {
				if (Z_TYPE_P(e) != IS_LONG || c == 16) { zend_argument_type_error(3, "attribute '%s' must be a scalar or a list of at most 16 ints", ZSTR_VAL(k)); return false; }
				ints[*n][c++] = Z_LVAL_P(e);
			} ZEND_HASH_FOREACH_END();
			a->kind = SK_ATTR_INTS;
			a->u.ints.data = ints[*n];
			a->u.ints.count = c;
			break;
		}
		case IS_NULL: continue;
		default: zend_argument_type_error(3, "attribute '%s' must be an int, float, bool, string or a list of ints, %s given", ZSTR_VAL(k), zend_zval_type_name(v)); return false;
		}
		(*n)++;
	} ZEND_HASH_FOREACH_END();
	return true;
}

/* composite(string $name, array $operands, array $attributes, array $outputs, callable $decompose, array $backends = []): array */
PHP_FUNCTION(Skein_composite)
{
	zend_string *name;
	HashTable *operands, *attrs, *outputs, *backends = NULL;
	zval *fn, *z;
	uint32_t n, no, k = 0, nattrs = 0, nb = 0;
	ps_composite *c;
	sk_dtype *dts = NULL;
	int32_t *nds = NULL;
	int64_t (*dims)[BUFFERS_MAX_NDIM] = NULL;
	const int64_t **dimp = NULL;
	sk_attr at[32];
	int64_t ints[32][16];
	const char **bnames = NULL;
	ps_operand *ops = NULL;
	sk_value *vals = NULL;
	sk_expr **outs = NULL;
	sk_external_def def;
	uint32_t nops = 0;

	ZEND_PARSE_PARAMETERS_START(5, 6)
		Z_PARAM_STR(name)
		Z_PARAM_ARRAY_HT(operands)
		Z_PARAM_ARRAY_HT(attrs)
		Z_PARAM_ARRAY_HT(outputs)
		Z_PARAM_ZVAL(fn)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT(backends)
	ZEND_PARSE_PARAMETERS_END();
	if (!zend_is_callable(fn, 0, NULL)) { zend_argument_type_error(5, "must be a valid callback"); RETURN_THROWS(); }
	n = zend_hash_num_elements(operands);
	no = zend_hash_num_elements(outputs);
	if (!no) { zend_argument_value_error(4, "must describe at least one output"); RETURN_THROWS(); }
	dts = ecalloc(no, sizeof *dts);
	nds = ecalloc(no, sizeof *nds);
	dims = ecalloc(no, sizeof *dims);
	dimp = ecalloc(no, sizeof *dimp);
	ZEND_HASH_FOREACH_VAL(outputs, z) {
		zval *dt, *shape, *d;
		int32_t nd = 0;

		ZVAL_DEREF(z);
		if (Z_TYPE_P(z) != IS_ARRAY || !(dt = zend_hash_index_find(Z_ARRVAL_P(z), 0)) || Z_TYPE_P(dt) != IS_OBJECT || !(shape = zend_hash_index_find(Z_ARRVAL_P(z), 1)) || Z_TYPE_P(shape) != IS_ARRAY) {
			zend_argument_type_error(4, "must be a list of [DType, shape] pairs");
			goto out;
		}
		dts[k] = (sk_dtype)buffers_dtype_from_object(Z_OBJ_P(dt));
		ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(shape), d) {
			if (nd >= BUFFERS_MAX_NDIM) break;
			dims[k][nd++] = Z_TYPE_P(d) == IS_NULL ? -1 : zval_get_long(d);
		} ZEND_HASH_FOREACH_END();
		nds[k] = nd;
		dimp[k] = dims[k];
		k++;
	} ZEND_HASH_FOREACH_END();
	if (!convert_attrs(attrs, at, ints, &nattrs)) goto out;
	if (backends) {
		bnames = ecalloc(zend_hash_num_elements(backends) + 1, sizeof(char *));
		ZEND_HASH_FOREACH_VAL(backends, z) {
			if (Z_TYPE_P(z) != IS_STRING) { zend_argument_type_error(6, "must be a list of backend names"); goto out; }
			bnames[nb++] = Z_STRVAL_P(z);
		} ZEND_HASH_FOREACH_END();
	}
	ops = ecalloc(n ? n : 1, sizeof *ops);
	vals = ecalloc(n ? n : 1, sizeof *vals);
	ZEND_HASH_FOREACH_VAL(operands, z) {
		ZVAL_DEREF(z);
		if (Z_TYPE_P(z) != IS_OBJECT || !ps_operand_from_zval(z, 0, &ops[nops])) {
			if (!EG(exception)) zend_type_error("An operand of '%s' must be a Tensor or an Expression", ZSTR_VAL(name));
			goto out;
		}
		vals[nops] = ps_operand_value(&ops[nops]);
		nops++;
	} ZEND_HASH_FOREACH_END();
	c = calloc(1, sizeof *c);
	c->name = strdup(ZSTR_VAL(name));
	ZVAL_ARR(&c->attrs, zend_array_dup(attrs));
	ZVAL_COPY(&c->fn, fn);
	c->noutputs = no;
	memset(&def, 0, sizeof def);
	def.struct_size = sizeof def;
	def.name = ZSTR_VAL(name);
	def.attrs = at;
	def.nattrs = nattrs;
	def.backends = bnames;
	def.nbackends = nb;
	def.noutputs = no;
	def.output_dtypes = dts;
	def.output_ndims = nds;
	def.output_dims = dimp;
	def.decompose = composite_decompose;
	def.user_data = c;
	def.free_user_data = composite_free;
	outs = ecalloc(no, sizeof *outs);
	if (sk_external(ps_ctx(), &def, vals, nops, outs, no) != SK_OK) { composite_free(c); ps_throw(); goto out; }
	array_init_size(return_value, no);
	for (uint32_t q = 0; q < no; q++) {
		add_next_index_object(return_value, ps_expr_object(outs[q]));
		sk_expr_release(outs[q]);
	}
out:
	for (uint32_t q = 0; q < nops; q++) ps_operand_release(&ops[q]);
	if (ops) efree(ops);
	if (vals) efree(vals);
	if (outs) efree(outs);
	if (bnames) efree(bnames);
	efree(dts); efree(nds); efree(dims); efree(dimp);
}

void ps_composite_minit(void) {}
