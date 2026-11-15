/* Skein\Expression, Skein\Input and Skein\Op: PHP objects over libskein expressions. One PHP object per node while it lives (a map
 * from node to object), so identity (===) means the same node. */
#include "php_skein.h"
#include "zend_smart_str.h"
#include "ext/json/php_json.h"
#include "zend_enum.h"
#include "zend_exceptions.h"
#include "zend_interfaces.h"
#include "skein_arginfo.h"

zend_class_entry *ps_ce_expression, *ps_ce_input, *ps_ce_parameter, *ps_ce_op;
static uint32_t param_value_slot, param_serial;
static zend_object_handlers expr_handlers;

static const char *const op_cases[PS_OP_COUNT] = {
#define X(c, n) #c,
	PS_OPS(X)
#undef X
};

#define PKEY(p) ((zend_ulong)(uintptr_t)(p))

/* ---- objects ---- */

static zend_object *expr_create(zend_class_entry *ce)
{
	ps_expr *x = zend_object_alloc(sizeof(ps_expr), ce);

	zend_object_std_init(&x->std, ce);
	object_properties_init(&x->std, ce);   /* (Parameter's properties, and a layer's: a user class's) */
	x->std.handlers = &expr_handlers;
	return &x->std;
}

static void expr_free(zend_object *o)
{
	ps_expr *x = ps_expr_from(o);

	if (x->keep) { zend_hash_destroy(x->keep); FREE_HASHTABLE(x->keep); x->keep = NULL; }
	if (x->pname) { zend_string_release(x->pname); x->pname = NULL; }

	if (x->e) {
		if (sk_expr_binding_data(x->e) == o) sk_expr_set_binding_data(x->e, NULL);
		sk_expr_release(x->e);
	}
	if (x->g) sk_graph_release(x->g);
	zend_object_std_dtor(o);
}

/* an object that an expression built on it keeps: a Parameter, an object of a user class (a Layer), or one that keeps such */
static bool keeper(zend_object *o)
{
	if (!ps_is_expr(o)) return false;
	if (ps_is_parameter(o) || o->ce->type == ZEND_USER_CLASS) return true;
	return ps_expr_from(o)->keep && zend_hash_num_elements(ps_expr_from(o)->keep);
}

static void keep_add(ps_expr *x, zend_object *o)
{
	zval z;

	if (!x->keep) { ALLOC_HASHTABLE(x->keep); zend_hash_init(x->keep, 2, NULL, ZVAL_PTR_DTOR, 0); }
	ZVAL_OBJ_COPY(&z, o);
	zend_hash_next_index_insert(x->keep, &z);
}

/* x keeps the keepers among the objects of e's operands; an operand without an object (made inside libskein: withInputs(), a decomposition)
 * is looked through, down to the nodes that have one */
static void keep_operands(ps_expr *x, sk_expr *e)
{
	HashTable seen;
	sk_expr **stack;
	size_t n = 0, cap = 16;
	zend_object *self = &x->std;

	zend_hash_init(&seen, 8, NULL, NULL, 0);
	stack = emalloc(cap * sizeof *stack);
	stack[n++] = e;
	while (n) {
		sk_expr *c = stack[--n];
		sk_expr_info info;

		sk_expr_get_info(c, &info);
		for (size_t i = 0; i < info.noperands; i++) {
			sk_value v;
			zend_object *o;

			sk_expr_operand(c, i, &v);
			if (!zend_hash_index_add_empty_element(&seen, PKEY(v.u.expr))) continue;
			o = sk_expr_binding_data(v.u.expr);
			if (o && o != self) { if (keeper(o)) keep_add(x, o); continue; }
			if (n == cap) stack = erealloc(stack, (cap *= 2) * sizeof *stack);
			stack[n++] = v.u.expr;
		}
	}
	efree(stack);
	zend_hash_destroy(&seen);
}

static HashTable *expr_get_gc(zend_object *o, zval **table, int *n)
{
	ps_expr *x = ps_expr_from(o);
	zend_get_gc_buffer *buf;
	zval *z;

	if (!x->keep) return zend_std_get_gc(o, table, n);
	buf = zend_get_gc_buffer_create();
	ZEND_HASH_FOREACH_VAL(x->keep, z) zend_get_gc_buffer_add_zval(buf, z); ZEND_HASH_FOREACH_END();
	if (!o->properties) for (int i = 0; i < o->ce->default_properties_count; i++) zend_get_gc_buffer_add_zval(buf, &o->properties_table[i]);
	zend_get_gc_buffer_use(buf, table, n);
	return o->properties;
}

zval *ps_parameter_value(zend_object *p) { return OBJ_PROP_NUM(p, param_value_slot); }

/* Buffers\TensorInterface admits internal classes only (its properties are internal hooks); a user class that extends Expression (a layer)
 * inherits Expression's hooks, so it is admitted here: the interface's check wrapped, not changed */
static zend_result (*tensor_if_check)(zend_class_entry *iface, zend_class_entry *ce);
static zend_result tensor_if_check_layers(zend_class_entry *iface, zend_class_entry *ce)
{
	if (ce->type == ZEND_USER_CLASS && ce->parent && instanceof_function(ce->parent, ps_ce_expression)) return SUCCESS;
	return tensor_if_check ? tensor_if_check(iface, ce) : SUCCESS;
}

static int op_index(const sk_expr *e)
{
	sk_expr_info info;

	sk_expr_get_info(e, &info);
	for (int i = 0; i < PS_OP_COUNT; i++) if (PSG(ops)[i] == info.op) return i;
	return -1;
}

zend_object *ps_expr_object_as(sk_expr *e, int op)
{
	zend_object *o = sk_expr_binding_data(e);
	ps_expr *x;

	if (o) {
		GC_ADDREF(o);
		return o;
	}
	int k = op >= 0 ? op : op_index(e);
	o = expr_create(k == PS_OP_Input ? ps_ce_input : ps_ce_expression);
	x = ps_expr_from(o);
	x->e = e;
	sk_expr_retain(e);
	sk_expr_set_binding_data(e, o);
	keep_operands(x, e);
	if (PSG(eager_backend) && !PSG(eager_busy) && k != PS_OP_Input && k != PS_OP_Constant) {   /* eager mode: the operation runs now (if its inputs have values) */
		sk_expr_info info;
		sk_expr_get_info(e, &info);
		if (strcmp(info.op_name, "tensor") && info.ndim >= 0 && info.dtype != SK_DTYPE_UNKNOWN) {
			PSG(eager_busy) = true;
			ps_eager_value(e, true);
			PSG(eager_busy) = false;
		}
	}
	return o;
}

zend_object *ps_expr_object(sk_expr *e) { return ps_expr_object_as(e, -1); }

void ps_expr_to_zval(sk_expr *e, zval *rv)
{
	sk_expr_info info;

	sk_expr_get_info(e, &info);
	if (!strcmp(info.op_name, "tensor") && !SK_DTYPE_IS_QUANT(info.dtype)) ZVAL_OBJ(rv, ps_leaf_tensor(e));   /* a block-quantised one stays an Expression */
	else ZVAL_OBJ(rv, ps_expr_object(e));
}

static sk_expr *self_expr(zval *this_ptr)
{
	ps_expr *x = ps_expr_from(Z_OBJ_P(this_ptr));

	if (!x->e) zend_throw_error(NULL, "This %s was not constructed", ZSTR_VAL(Z_OBJCE_P(this_ptr)->name));
	return x->e;
}

/* var_dump() and print_r() show a summary: the operands are named, never expanded (a graph can have a million nodes). */
static HashTable *expr_get_debug_info(zend_object *o, int *is_temp)
{
	ps_expr *x = ps_expr_from(o);
	sk_expr_info info;
	HashTable *ht;
	zval z, l;

	*is_temp = 1;
	ht = zend_new_array(6);
	if (!x->e) return ht;
	sk_expr_get_info(x->e, &info);
	ZVAL_STRING(&z, info.op_name);
	zend_hash_str_add_new(ht, "op", 2, &z);
	if (x->pname) { ZVAL_STR_COPY(&z, x->pname); zend_hash_str_add_new(ht, "name", 4, &z); }
	else if (op_index(x->e) == PS_OP_Input && info.name) { ZVAL_STRING(&z, info.name); zend_hash_str_add_new(ht, "name", 4, &z); }
	if (info.dtype >= 0 && buffers_dtype_describe(info.dtype)) ZVAL_STRING(&z, buffers_dtype_describe(info.dtype)->value);
	else if (info.dtype >= 0) ZVAL_STRING(&z, sk_dtype_name((sk_dtype)info.dtype));   /* a block format ("q4_1"): no Buffers dtype */
	else ZVAL_NULL(&z);
	zend_hash_str_add_new(ht, "dtype", 5, &z);
	if (info.ndim < 0) {
		ZVAL_STRING(&z, "unknown rank");
	} else {
		array_init_size(&z, (uint32_t)info.ndim);
		for (int i = 0; i < info.ndim; i++) {
			if (info.dims[i].value >= 0) add_next_index_long(&z, info.dims[i].value); else add_next_index_string(&z, "?");
		}
	}
	zend_hash_str_add_new(ht, "shape", 5, &z);
	if (info.noperands) {
		array_init_size(&l, (uint32_t)info.noperands);
		for (size_t i = 0; i < info.noperands; i++) {
			sk_value v;
			sk_expr_info ci;

			sk_expr_operand(x->e, i, &v);
			sk_expr_get_info(v.u.expr, &ci);
			if (!strcmp(ci.op_name, "tensor")) add_next_index_string(&l, "Tensor");
			else if (!strcmp(ci.op_name, "input") && ci.name) {
				zend_object *co = sk_expr_binding_data(v.u.expr);
				if (ps_is_parameter(co) && ps_expr_from(co)->pname) add_next_index_str(&l, zend_string_copy(ps_expr_from(co)->pname));
				else add_next_index_string(&l, ci.name);
			}
			else add_next_index_string(&l, ci.op_name);
		}
		zend_hash_str_add_new(ht, "operands", 8, &l);
	}
	return ht;
}

static zend_function *expr_get_constructor(zend_object *o)
{
	if (o->ce == ps_ce_expression) {
		zend_throw_error(NULL, "Skein\\Expression cannot be instantiated: use the functions of the Skein namespace, new Skein\\Input(), or a class that extends it (a layer)");
		return NULL;
	}
	return zend_std_get_constructor(o);
}

static int expr_compare(zval *a, zval *b)
{
	if (Z_TYPE_P(a) != IS_OBJECT || Z_TYPE_P(b) != IS_OBJECT) {
		zval *other = Z_TYPE_P(a) == IS_OBJECT ? b : a;

		zend_throw_error(NULL, "An Expression cannot be compared with %s; comparisons of Expressions are object identity, use Skein\\less() or Skein\\equal() to compare values",
			zend_zval_type_name(other));
		return ZEND_UNCOMPARABLE;
	}
	ZEND_COMPARE_OBJECTS_FALLBACK(a, b);
	return Z_OBJ_P(a) == Z_OBJ_P(b) ? 0 : ZEND_UNCOMPARABLE;
}

/* A cast to bool throws, and then reports SUCCESS with a dummy value: returning FAILURE would make the engine add an error of its own.
 * The engine may ask again while an exception of ours is pending (after a failed operator), then nothing is thrown. */
static zend_result expr_cast(zend_object *o, zval *ret, int type)
{
	if (type == _IS_BOOL) {
		if (!EG(exception)) zend_throw_error(NULL, "an Expression has no truth value; use Skein\\where()");
		ZVAL_FALSE(ret);
		return SUCCESS;
	}
	return zend_std_cast_object_tostring(o, ret, type);
}

static zend_result expr_do_operation(uint8_t opcode, zval *result, zval *op1, zval *op2)
{
	zval copy;
	zend_result r;
	bool alias = result == op1;

	if (alias) { /* `$a += 1`: the result is written over op1, which the caller releases afterwards */
		ZVAL_COPY_VALUE(&copy, op1);
		op1 = &copy;
	}
	r = ps_operator_handler(opcode, result, op1, op2);
	if (alias && r == SUCCESS) zval_ptr_dtor(&copy);
	return r;
}

/* ---- properties ---- */

#define SELF_E() sk_expr *e = self_expr(ZEND_THIS); if (!e) RETURN_THROWS()

static ZEND_NAMED_FUNCTION(hook_op)
{
	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	int i = op_index(e);
	if (i < 0) { zend_throw_error(NULL, "This expression has an operation that Skein\\Op does not know"); RETURN_THROWS(); }
	RETURN_OBJ_COPY(zend_enum_get_case_cstr(ps_ce_op, op_cases[i]));
}

static ZEND_NAMED_FUNCTION(hook_operands)
{
	sk_expr_info info;

	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	sk_expr_get_info(e, &info);
	array_init_size(return_value, (uint32_t)info.noperands);
	for (size_t i = 0; i < info.noperands; i++) {
		sk_value v;
		zval z;

		sk_expr_operand(e, i, &v);
		ps_expr_to_zval(v.u.expr, &z);
		add_next_index_zval(return_value, &z);
	}
}

static const sk_attr *attr(sk_expr *e, const char *name)
{
	sk_expr_info info;
	static sk_attr a;

	sk_expr_get_info(e, &info);
	for (size_t i = 0; i < info.nattrs; i++) {
		sk_expr_attr(e, i, &a);
		if (!strcmp(a.name, name)) return &a;
	}
	return NULL;
}

static void put_attr_value(zval *rv, const sk_attr *a)
{
	switch (a->kind) {
	case SK_ATTR_INT: ZVAL_LONG(rv, a->u.i); break;
	case SK_ATTR_FLOAT: ZVAL_DOUBLE(rv, a->u.f); break;
	case SK_ATTR_BOOL: ZVAL_BOOL(rv, a->u.b); break;
	case SK_ATTR_STRING: ZVAL_STRING(rv, a->u.s); break;
	case SK_ATTR_DTYPE: if (SK_DTYPE_IS_QUANT(a->u.dtype)) ZVAL_STRING(rv, sk_dtype_name(a->u.dtype)); else buffers_dtype_to_zval(a->u.dtype, rv); break;
	case SK_ATTR_INTS:
		array_init_size(rv, (uint32_t)a->u.ints.count);
		for (size_t i = 0; i < a->u.ints.count; i++) add_next_index_long(rv, a->u.ints.data[i]);
		break;
	case SK_ATTR_DIMS:
		array_init_size(rv, (uint32_t)a->u.dims.count);
		for (size_t i = 0; i < a->u.dims.count; i++) {
			zval z;
			if (a->u.dims.data[i].symbol) ps_expr_to_zval(a->u.dims.data[i].symbol, &z);
			else ZVAL_LONG(&z, a->u.dims.data[i].value);
			add_next_index_zval(rv, &z);
		}
		break;
	default: ZVAL_NULL(rv); break;
	}
}

static void add_attr(zval *arr, const char *key, sk_expr *e, const char *name)
{
	const sk_attr *a = attr(e, name);
	zval z;

	if (!a) return;
	put_attr_value(&z, a);
	add_assoc_zval(arr, key, &z);
}

/* the external attribute renderer of the onnx part (set by onnx.c when it is compiled in) */
void (*ps_describe_bytes)(const sk_attr *a, zval *attrs) = NULL;

static ZEND_NAMED_FUNCTION(hook_attributes)
{
	sk_expr_info info;
	zval z, w;
	int op;

	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	sk_expr_get_info(e, &info);
	op = op_index(e);
	array_init(return_value);
	switch (op) {
	case PS_OP_Reshape: case PS_OP_BroadcastTo: add_attr(return_value, "shape", e, "shape"); break;
	case PS_OP_PermuteDims: case PS_OP_Flip: add_attr(return_value, "axes", e, "axes"); break;
	case PS_OP_Slice: {
		const sk_attr *st = attr(e, "start");
		sk_attr sta = st ? *st : (sk_attr){0};
		const sk_attr *sp = attr(e, "stop");
		sk_attr spa = sp ? *sp : (sk_attr){0};
		const sk_attr *step = attr(e, "step");
		sk_attr stepa = step ? *step : (sk_attr){0};
		const sk_attr *om = attr(e, "omit");

		array_init(&z);
		for (size_t i = 0; i < stepa.u.ints.count; i++) {
			zval r, v;
			int64_t f = om ? om->u.ints.data[i] : 0;
			const sk_dim *b[2] = { &sta.u.dims.data[i], &spa.u.dims.data[i] };

			array_init_size(&r, 3);
			for (int k = 0; k < 2; k++) {
				if (b[k]->symbol) ps_expr_to_zval(b[k]->symbol, &v);
				else if (f & (1 << k)) ZVAL_NULL(&v);
				else ZVAL_LONG(&v, b[k]->value);
				add_next_index_zval(&r, &v);
			}
			add_next_index_long(&r, stepa.u.ints.data[i]);
			add_next_index_zval(&z, &r);
		}
		add_assoc_zval(return_value, "ranges", &z);
		break;
	}
	case PS_OP_Pad: {
		const sk_attr *wd = attr(e, "widths");
		sk_attr wa = *wd;

		array_init(&z);
		for (size_t i = 0; i + 1 < wa.u.ints.count; i += 2) {
			array_init_size(&w, 2);
			add_next_index_long(&w, wa.u.ints.data[i]);
			add_next_index_long(&w, wa.u.ints.data[i + 1]);
			add_next_index_zval(&z, &w);
		}
		add_assoc_zval(return_value, "widths", &z);
		add_attr(return_value, "value", e, "value");
		break;
	}
	case PS_OP_UpdateSlice: add_attr(return_value, "start", e, "start"); break;
	case PS_OP_Sum: case PS_OP_Max: case PS_OP_Prod:
		if (attr(e, "axes")) add_attr(return_value, "axis", e, "axes"); else add_assoc_null(return_value, "axis");
		add_attr(return_value, "keepdims", e, "keepdims");
		break;
	case PS_OP_Take: case PS_OP_Dim: case PS_OP_ScatterAdd: add_attr(return_value, "axis", e, "axis"); break;
	case PS_OP_TopkValues: case PS_OP_TopkIndices:
		add_attr(return_value, "k", e, "k"); add_attr(return_value, "axis", e, "axis"); add_attr(return_value, "largest", e, "largest");
		break;
	case PS_OP_Cast: add_attr(return_value, "dtype", e, "dtype"); break;
	case PS_OP_Full: add_attr(return_value, "shape", e, "shape"); add_attr(return_value, "value", e, "value"); break;
	case PS_OP_Arange: {
		const char *names[3] = { "start", "stop", "step" };
		for (int k = 0; k < 3; k++) {
			const sk_attr *a = attr(e, names[k]);
			if (!a) continue;
			if (a->kind == SK_ATTR_DIMS) ps_expr_to_zval(a->u.dims.data[0].symbol, &z); else put_attr_value(&z, a);
			add_assoc_zval(return_value, names[k], &z);
		}
		break;
	}
	case PS_OP_External: {
		zval others;
		bool any = false;

		add_assoc_string(return_value, "name", info.name);
		array_init(&others);
		for (size_t i = 0; i < info.nattrs; i++) {
			sk_attr a;

			sk_expr_attr(e, i, &a);
			if (a.kind == SK_ATTR_BYTES) { if (ps_describe_bytes) ps_describe_bytes(&a, return_value); continue; }
			put_attr_value(&z, &a);
			if (!strncmp(a.name, "onnx_", 5)) add_assoc_zval(return_value, a.name, &z);
			else { add_assoc_zval(&others, a.name, &z); any = true; }
		}
		if (any) add_assoc_zval(return_value, "attributes", &others); else zval_ptr_dtor(&others);
		add_assoc_bool(return_value, "decomposable", info.decomposable);
		break;
	}
	case PS_OP_Result: add_attr(return_value, "index", e, "index"); break;
	case PS_OP_Input: {
		bool named = false;
		for (int i = 0; i < info.ndim; i++) if (info.dims[i].name) named = true;
		if (named) {   /* the names of the symbolic dimensions: a list like the one the Input was made with */
			array_init(&z);
			for (int i = 0; i < info.ndim; i++) {
				if (info.dims[i].name) add_next_index_string(&z, info.dims[i].name);
				else if (info.dims[i].value >= 0) add_next_index_long(&z, info.dims[i].value);
				else add_next_index_null(&z);
			}
			add_assoc_zval(return_value, "dims", &z);
		}
		break;
	}
	case PS_OP_Constant: add_attr(return_value, "value", e, "value"); break;
	default:   /* the named operations: their attributes by name */
		if (op >= PS_OP_RmsNorm && op <= PS_OP_CustomVjp) {
			for (size_t i = 0; i < info.nattrs; i++) {
				sk_attr a;
				sk_expr_attr(e, i, &a);
				put_attr_value(&z, &a);
				add_assoc_zval(return_value, a.name, &z);
			}
		}
		break;
	}
}

static ZEND_NAMED_FUNCTION(hook_dtype)
{
	sk_expr_info info;

	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	sk_expr_get_info(e, &info);
	if (info.dtype < 0 || SK_DTYPE_IS_QUANT(info.dtype)) RETURN_NULL();   /* a block-quantised tensor's dtype is not one of Buffers\DType */
	buffers_dtype_to_zval(info.dtype, return_value);
}

static void rank_unknown(void) { zend_throw_error(NULL, "The rank of this Expression is unknown"); }

static ZEND_NAMED_FUNCTION(hook_shape)
{
	sk_expr_info info;
	zval dims[BUFFERS_MAX_NDIM];
	zend_object *s;

	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	sk_expr_get_info(e, &info);
	if (info.ndim < 0) { rank_unknown(); RETURN_THROWS(); }
	for (int i = 0; i < info.ndim; i++) {
		if (info.dims[i].value >= 0) ZVAL_LONG(&dims[i], info.dims[i].value);
		else {
			sk_expr *d;

			if (sk_expr_dim(e, i, &d) != SK_OK) { for (int k = 0; k < i; k++) zval_ptr_dtor(&dims[k]); ps_throw(); RETURN_THROWS(); }
			ZVAL_OBJ(&dims[i], ps_expr_object(d));
			sk_expr_release(d);
		}
	}
	s = buffers_shape_create((uint32_t)info.ndim, dims);
	for (int i = 0; i < info.ndim; i++) zval_ptr_dtor(&dims[i]);
	if (!s) RETURN_THROWS();
	RETURN_OBJ(s);
}

static ZEND_NAMED_FUNCTION(hook_ndim)
{
	sk_expr_info info;

	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	sk_expr_get_info(e, &info);
	if (info.ndim < 0) { rank_unknown(); RETURN_THROWS(); }
	RETURN_LONG(info.ndim);
}

static ZEND_NAMED_FUNCTION(hook_name)
{
	sk_expr_info info;

	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	if (ps_expr_from(Z_OBJ_P(ZEND_THIS))->pname) RETURN_STR_COPY(ps_expr_from(Z_OBJ_P(ZEND_THIS))->pname);
	sk_expr_get_info(e, &info);
	if (op_index(e) != PS_OP_Input || !info.name) RETURN_NULL();
	RETURN_STRING(info.name);
}

/* ---- methods ---- */

PHP_METHOD(Skein_Expression, compute)
{
	HashTable *ht = NULL;

	ZEND_PARSE_PARAMETERS_START(0, 1)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT(ht)
	ZEND_PARSE_PARAMETERS_END();
	if (!self_expr(ZEND_THIS)) RETURN_THROWS();
	ps_compute_expr(Z_OBJ_P(ZEND_THIS), ht, NULL, return_value);
}

/* the value now (eager mode's backend, else the reference): a host Tensor, null while an input has no value (Skein\eager()'s inputs) */
PHP_METHOD(Skein_Expression, value)
{
	ZEND_PARSE_PARAMETERS_NONE();
	sk_expr *e = self_expr(ZEND_THIS);
	if (!e) RETURN_THROWS();
	const DLManagedTensorVersioned *v = ps_eager_value(e, true);
	if (!v) { if (EG(exception)) RETURN_THROWS(); RETURN_NULL(); }
	DLManagedTensorVersioned *h = ps_host_copy(v);
	zend_object *t = h ? ps_tensor_from_dlpack(h, "cpu") : NULL;
	if (!t) RETURN_THROWS();
	RETURN_OBJ(t);
}

/* printing: the values (as the Tensor prints them) where they can be computed, else what the expression is */
PHP_METHOD(Skein_Expression, __toString)
{
	ZEND_PARSE_PARAMETERS_NONE();
	sk_expr *e = self_expr(ZEND_THIS);
	if (!e) RETURN_THROWS();
	sk_expr_info info;
	sk_expr_get_info(e, &info);
	const char *label = sk_expr_label(e);
	const DLManagedTensorVersioned *v = info.ndim >= 0 && info.dtype != SK_DTYPE_UNKNOWN ? ps_eager_value(e, true) : NULL;
	if (EG(exception)) RETURN_THROWS();
	smart_str s = {0};
	smart_str_appends(&s, "Skein\\Expression(");
	smart_str_appends(&s, info.op_name);
	if (label) { smart_str_appends(&s, " '"); smart_str_appends(&s, label); smart_str_appends(&s, "'"); }
	smart_str_appends(&s, ")");
	if (v) {
		DLManagedTensorVersioned *h = ps_host_copy(v);
		zend_object *t = h ? ps_tensor_from_dlpack(h, "cpu") : NULL;
		if (!t) { smart_str_free(&s); RETURN_THROWS(); }
		zval tz, js;
		ZVAL_OBJ(&tz, t);
		ZVAL_UNDEF(&js);
		zend_call_method_with_0_params(t, t->ce, NULL, "toarray", &js);
		smart_str_appends(&s, " ");
		php_json_encode(&s, &js, PHP_JSON_PRESERVE_ZERO_FRACTION);
		zval_ptr_dtor(&js);
		zval_ptr_dtor(&tz);
	} else smart_str_appends(&s, " (an input without a value: Skein\\eager() binds them)");
	smart_str_0(&s);
	RETURN_STR(s.s);
}

PHP_METHOD(Skein_Expression, computeInto)
{
	zend_object *dst;
	HashTable *ht = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 2)
		Z_PARAM_OBJ(dst)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT(ht)
	ZEND_PARSE_PARAMETERS_END();
	if (!self_expr(ZEND_THIS)) RETURN_THROWS();
	if (!buffers_is_tensor(dst)) { zend_argument_type_error(1, "must be a Buffers\\Tensor"); RETURN_THROWS(); }
	ps_compute_expr(Z_OBJ_P(ZEND_THIS), ht, dst, NULL);
}

PHP_METHOD(Skein_Expression, withInputs)
{
	HashTable *ht;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_ARRAY_HT(ht)
	ZEND_PARSE_PARAMETERS_END();
	SELF_E();
	r = ps_expr_with_inputs(e, ht);
	if (!r) RETURN_THROWS();
	RETVAL_OBJ(ps_expr_object(r));
	sk_expr_release(r);
}

PHP_METHOD(Skein_Expression, offsetExists)
{
	zval *off;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_ZVAL(off)
	ZEND_PARSE_PARAMETERS_END();
	RETURN_BOOL(Z_TYPE_P(off) == IS_LONG);
}

PHP_METHOD(Skein_Expression, offsetGet)
{
	zval *off;
	zend_object *r;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_ZVAL(off)
	ZEND_PARSE_PARAMETERS_END();
	if (Z_TYPE_P(off) != IS_LONG) {
		zend_type_error("An Expression is indexed by an int along its first axis, %s given", zend_zval_type_name(off));
		RETURN_THROWS();
	}
	if (!self_expr(ZEND_THIS)) RETURN_THROWS();
	r = ps_index(Z_OBJ_P(ZEND_THIS), Z_LVAL_P(off));
	if (!r) RETURN_THROWS();
	RETURN_OBJ(r);
}

PHP_METHOD(Skein_Expression, offsetSet)
{
	zval *a, *b;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_ZVAL(a)
		Z_PARAM_ZVAL(b)
	ZEND_PARSE_PARAMETERS_END();
	zend_throw_error(NULL, "An Expression is immutable; use Skein\\update_slice() to build a modified copy");
}

PHP_METHOD(Skein_Expression, offsetUnset)
{
	zval *a;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_ZVAL(a)
	ZEND_PARSE_PARAMETERS_END();
	zend_throw_error(NULL, "An Expression is immutable; elements cannot be removed");
}

/* a class that extends Expression (a layer) becomes the expression it built: the same node, this object its object from now on (an Expression
 * of the node made before stays usable; walking the graph, operands, finds this one) */
/* this object becomes src, the Expression its constructor built */
static void adopt(zval *this_, zend_object *src)
{
	ps_expr *x = ps_expr_from(Z_OBJ_P(this_)), *s = ps_expr_from(src);
	if (x->e) { zend_throw_error(NULL, "This %s is already built", ZSTR_VAL(Z_OBJCE_P(this_)->name)); return; }
	if (!s->e) { zend_throw_error(NULL, "The %s given was not built (its constructor did not call parent::__construct())", ZSTR_VAL(src->ce->name)); return; }
	if (instanceof_function(src->ce, ps_ce_input) || op_index(s->e) == PS_OP_Input) {
		zend_throw_error(NULL, "%s: an Input cannot be a layer's expression itself (a layer computes something of its input)", ZSTR_VAL(Z_OBJCE_P(this_)->name));
		return;
	}
	zend_object *cur = sk_expr_binding_data(s->e);
	x->e = s->e;
	sk_expr_retain(x->e);
	if (cur && keeper(cur)) keep_add(x, cur);   /* (what it keeps: the expression it was) */
	else keep_operands(x, x->e);
	sk_expr_set_binding_data(x->e, Z_OBJ_P(this_));
}

/* parent::__construct($expression): this object becomes it; parent::__construct('matmul', ['a' => $a, 'b' => $b], [...]): the operation, built by
 * the function of that name in Skein\ with the operands and attributes as its arguments (by position or by parameter name) */
PHP_METHOD(Skein_Expression, __construct)
{
	zend_object *src = NULL;
	zend_string *op = NULL;
	HashTable *operands = NULL, *attributes = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 3)
		Z_PARAM_OBJ_OF_CLASS_OR_STR(src, ps_ce_expression, op)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT(operands)
		Z_PARAM_ARRAY_HT(attributes)
	ZEND_PARSE_PARAMETERS_END();
	if (src) {
		if ((operands && zend_hash_num_elements(operands)) || (attributes && zend_hash_num_elements(attributes))) {
			zend_argument_value_error(2, "must be empty when an Expression is given (it is already built)");
			RETURN_THROWS();
		}
		adopt(ZEND_THIS, src);
		return;
	}
	zend_string *fname = zend_string_concat2("skein\\", sizeof "skein\\" - 1, ZSTR_VAL(op), ZSTR_LEN(op));
	zend_string *lc = zend_string_tolower(fname);
	zend_function *fn = zend_hash_find_ptr(EG(function_table), lc);
	zend_string_release(lc);
	zend_string_release(fname);
	if (!fn || !ZSTR_LEN(op) || memchr(ZSTR_VAL(op), '\\', ZSTR_LEN(op))) { zend_argument_value_error(1, "is not an operation of Skein: no function Skein\\%s()", ZSTR_VAL(op)); RETURN_THROWS(); }
	uint32_t n = 0;
	zval *pos = NULL, *v, ret;
	zend_string *k;
	HashTable *named = NULL;
	HashTable *parts[2] = { operands, attributes };
	for (int t = 0; t < 2; t++) if (parts[t]) n += zend_hash_num_elements(parts[t]);
	if (n) pos = safe_emalloc(n, sizeof(zval), 0);
	n = 0;
	for (int t = 0; t < 2; t++) {
		if (!parts[t]) continue;
		ZEND_HASH_FOREACH_STR_KEY_VAL(parts[t], k, v) {
			if (k) { if (!named) named = zend_new_array(4); Z_TRY_ADDREF_P(v); zend_hash_update(named, k, v); }
			else if (named) { zend_argument_value_error(t + 2, "has a positional value after a named one"); goto out; }
			else ZVAL_COPY(&pos[n++], v);
		} ZEND_HASH_FOREACH_END();
	}
	ZVAL_UNDEF(&ret);
	zend_call_known_function(fn, NULL, NULL, &ret, n, pos, named);
	if (!EG(exception)) {
		if (Z_TYPE(ret) == IS_OBJECT && instanceof_function(Z_OBJCE(ret), ps_ce_expression)) adopt(ZEND_THIS, Z_OBJ(ret));
		else zend_type_error("Skein\\%s() gives %s, not one Expression: a class of it cannot be built on it", ZSTR_VAL(op), zend_zval_value_name(&ret));
	}
	zval_ptr_dtor(&ret);
out:
	for (uint32_t i = 0; i < n; i++) zval_ptr_dtor(&pos[i]);
	if (pos) efree(pos);
	if (named) zend_array_release(named);
}

/* its numbers: compute() with nothing given; an Expression with open holes (Inputs that are not Parameters) says which */
PHP_METHOD(Skein_Expression, getTensor)
{
	ZEND_PARSE_PARAMETERS_NONE();
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
	if (!self_expr(ZEND_THIS)) RETURN_THROWS();
	if (!x->g) {
		sk_named_expr out = { "result", x->e };
		if (sk_graph_create(ps_ctx(), &out, 1, NULL, 0, &x->g) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	}
	const sk_named_expr *ins;
	size_t n;
	smart_str open = {0};
	sk_graph_inputs(x->g, &ins, &n);
	for (size_t i = 0; i < n; i++) {
		if (ps_is_parameter(sk_expr_binding_data(ins[i].expr))) continue;
		smart_str_appends(&open, open.s ? "', '" : "'");
		smart_str_appends(&open, ins[i].name);
	}
	if (open.s) {
		smart_str_0(&open);
		zend_value_error("getTensor(): the Expression has open holes (%s'): fill them with compute([...]) or withInputs([...])", ZSTR_VAL(open.s));
		smart_str_free(&open);
		RETURN_THROWS();
	}
	ps_compute_expr(Z_OBJ_P(ZEND_THIS), NULL, NULL, return_value);
}

PHP_METHOD(Skein_Parameter, __construct)
{
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
	zend_string *name;
	zend_object *value;
	bool trainable = true;
	buffers_tensor_info ti;
	sk_dim dims[BUFFERS_MAX_NDIM];
	sk_expr *e;
	char *unique;

	ZEND_PARSE_PARAMETERS_START(2, 3)
		Z_PARAM_STR(name)
		Z_PARAM_OBJ(value)
		Z_PARAM_OPTIONAL
		Z_PARAM_BOOL(trainable)
	ZEND_PARSE_PARAMETERS_END();
	if (x->e) { zend_throw_error(NULL, "Parameter is already constructed"); RETURN_THROWS(); }
	if (ZSTR_LEN(name) == 0) { zend_argument_value_error(1, "must not be empty"); RETURN_THROWS(); }
	if (!buffers_is_tensor(value)) { zend_argument_type_error(2, "must be a Buffers\\Tensor, %s given", ZSTR_VAL(value->ce->name)); RETURN_THROWS(); }
	if (buffers_tensor_get_info(value, &ti) != SUCCESS) RETURN_THROWS();
	memset(dims, 0, sizeof dims);
	for (int i = 0; i < ti.ndim; i++) dims[i].value = ti.shape[i];
	unique = emalloc(ZSTR_LEN(name) + 24);
	snprintf(unique, ZSTR_LEN(name) + 24, "%s#%u", ZSTR_VAL(name), ++param_serial);
	sk_status st = sk_input(ps_ctx(), unique, (sk_dtype)ti.dtype, ti.ndim, dims, &e);
	efree(unique);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	x->e = e;
	x->pname = zend_string_copy(name);
	sk_expr_set_binding_data(e, Z_OBJ_P(ZEND_THIS));
	zval z;
	ZVAL_OBJ_COPY(&z, value);
	zend_update_property_ex(ps_ce_parameter, Z_OBJ_P(ZEND_THIS), ZSTR_KNOWN(ZEND_STR_VALUE), &z);
	zval_ptr_dtor(&z);
	ZVAL_BOOL(&z, trainable);
	zend_update_property(ps_ce_parameter, Z_OBJ_P(ZEND_THIS), "trainable", 9, &z);
}

PHP_METHOD(Skein_Input, __construct)
{
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
	zend_string *name;
	zend_object *dt = NULL;
	HashTable *shape = NULL;
	zval *v;
	int ndim = -1;
	sk_dim dims[BUFFERS_MAX_NDIM];
	sk_expr *e;

	ZEND_PARSE_PARAMETERS_START(1, 3)
		Z_PARAM_STR(name)
		Z_PARAM_OPTIONAL
		Z_PARAM_OBJ_OF_CLASS_OR_NULL(dt, buffers_get_class(BUFFERS_CE_DTYPE))
		Z_PARAM_ARRAY_HT_OR_NULL(shape)
	ZEND_PARSE_PARAMETERS_END();

	if (x->e) { zend_throw_error(NULL, "Input is already constructed"); RETURN_THROWS(); }
	if (ZSTR_LEN(name) == 0) { zend_argument_value_error(1, "must not be empty"); RETURN_THROWS(); }
	memset(dims, 0, sizeof dims);
	if (shape) {
		ndim = 0;
		ZEND_HASH_FOREACH_VAL(shape, v) {
			ZVAL_DEREF(v);
			if (ndim == BUFFERS_MAX_NDIM) { zend_argument_value_error(3, "must have at most %d dimensions", BUFFERS_MAX_NDIM); RETURN_THROWS(); }
			if (Z_TYPE_P(v) == IS_NULL) dims[ndim++].value = -1;
			else if (Z_TYPE_P(v) == IS_LONG && Z_LVAL_P(v) >= 0) dims[ndim++].value = Z_LVAL_P(v);
			else if (Z_TYPE_P(v) == IS_STRING && Z_STRLEN_P(v)) { dims[ndim].name = Z_STRVAL_P(v); dims[ndim++].value = -1; }
			else {
				zend_argument_value_error(3, "must contain non-negative ints, nulls and names (strings) of symbolic dimensions");
				RETURN_THROWS();
			}
		} ZEND_HASH_FOREACH_END();
	}
	if (sk_input(ps_ctx(), ZSTR_VAL(name), dt ? (sk_dtype)buffers_dtype_from_object(dt) : SK_DTYPE_UNKNOWN, ndim, dims, &e) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	x->e = e;
	sk_expr_set_binding_data(e, Z_OBJ_P(ZEND_THIS));
}

/* ---- registration ---- */

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(ai_hook_op, 0, 0, Skein\\Op, 0)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(ai_hook_array, 0, 0, IS_ARRAY, 0)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(ai_hook_name, 0, 0, IS_STRING, 1)
ZEND_END_ARG_INFO()

static zend_type class_type(const char *name, bool nullable)
{
	return (zend_type) ZEND_TYPE_INIT_CLASS(zend_string_init(name, strlen(name), 1), nullable, 0);
}

void ps_expr_minit(void)
{
	zend_class_entry ce;
	zval v;
	const buffers_virtual_prop props[] = {
		{ "op", class_type("Skein\\Op", false), hook_op, ai_hook_op },
		{ "operands", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY), hook_operands, ai_hook_array },
		{ "attributes", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY), hook_attributes, ai_hook_array },
		{ "name", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_STRING | MAY_BE_NULL), hook_name, ai_hook_name },
	};

	ps_ce_op = zend_register_internal_enum("Skein\\Op", IS_STRING, NULL);
	for (int i = 0; i < PS_OP_COUNT; i++) {
		ZVAL_STR(&v, zend_string_init_interned(ps_op_names[i], strlen(ps_op_names[i]), 1));
		zend_enum_add_case_cstr(ps_ce_op, op_cases[i], &v);
	}

	memcpy(&expr_handlers, &std_object_handlers, sizeof expr_handlers);
	expr_handlers.offset = XtOffsetOf(ps_expr, std);
	expr_handlers.free_obj = expr_free;
	expr_handlers.clone_obj = NULL;
	expr_handlers.compare = expr_compare;
	expr_handlers.cast_object = expr_cast;
	expr_handlers.do_operation = expr_do_operation;
	expr_handlers.get_constructor = expr_get_constructor;
	expr_handlers.get_debug_info = expr_get_debug_info;
	expr_handlers.get_gc = expr_get_gc;

	INIT_CLASS_ENTRY(ce, "Skein\\Expression", class_Skein_Expression_methods);
	ps_ce_expression = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_expression->ce_flags |= ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_expression->create_object = expr_create;
	buffers_declare_virtual_props(ps_ce_expression, props, 4);
	buffers_implement_tensor_interface(ps_ce_expression, hook_dtype, hook_shape, hook_ndim);
	zend_class_implements(ps_ce_expression, 1, zend_ce_arrayaccess);
	{
		zend_class_entry *tif = buffers_get_class(BUFFERS_CE_TENSOR_INTERFACE);
		if (tif && tif->interface_gets_implemented != tensor_if_check_layers) { tensor_if_check = tif->interface_gets_implemented; tif->interface_gets_implemented = tensor_if_check_layers; }
	}

	INIT_CLASS_ENTRY(ce, "Skein\\Input", class_Skein_Input_methods);
	ps_ce_input = zend_register_internal_class_ex(&ce, ps_ce_expression);
	ps_ce_input->ce_flags |= ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;   /* (not final: Parameter extends it) */
	ps_ce_input->create_object = expr_create;

	INIT_CLASS_ENTRY(ce, "Skein\\Parameter", class_Skein_Parameter_methods);
	ps_ce_parameter = zend_register_internal_class_ex(&ce, ps_ce_input);
	ps_ce_parameter->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_parameter->create_object = expr_create;
	{
		zval undef, f, n;
		zend_string *pn;
		ZVAL_UNDEF(&undef); ZVAL_TRUE(&f); ZVAL_NULL(&n);
		pn = zend_string_init_interned("value", 5, 1);
		zend_property_info *vi = zend_declare_typed_property(ps_ce_parameter, pn, &undef, ZEND_ACC_PUBLIC, NULL, class_type("Buffers\\Tensor", false));
		param_value_slot = OBJ_PROP_TO_NUM(vi->offset);
		pn = zend_string_init_interned("trainable", 9, 1);
		zend_declare_typed_property(ps_ce_parameter, pn, &f, ZEND_ACC_PUBLIC, NULL, (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_BOOL));
		pn = zend_string_init_interned("update", 6, 1);
		zend_declare_typed_property(ps_ce_parameter, pn, &n, ZEND_ACC_PUBLIC, NULL, class_type("Skein\\Expression", true));
	}
}
