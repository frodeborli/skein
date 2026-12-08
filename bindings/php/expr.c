// SPDX-License-Identifier: MIT OR Apache-2.0
/* Skein\Expression, Skein\Input and Skein\Op: PHP objects over libskein expressions. One PHP object per node while it lives (a map
 * from node to object), so identity (===) means the same node. */
#include "php_skein.h"
#include "zend_smart_str.h"
#include <ctype.h>
#include "ext/json/php_json.h"
#include "zend_enum.h"
#include "zend_exceptions.h"
#include "zend_interfaces.h"
#include "zend_closures.h"
#include "ext/spl/spl_observer.h"
#include "skein_arginfo.h"

static sk_expr *hole_node(const char *name, int dtype, int ndim, const sk_dim *dims);

zend_class_entry *ps_ce_expression, *ps_ce_input, *ps_ce_parameter, *ps_ce_op, *ps_ce_operation, *ps_ce_callback, *ps_ce_quantized, *ps_ce_tensor;
static zend_class_entry *op_ce[PS_OP_COUNT];   /* the class of each operation's nodes (ops_gen.h); NULL: Operation */
static const ps_op_class *op_row[PS_OP_COUNT];   /* its row of ps_op_classes */
static uint32_t param_value_slot, param_serial, hole_serial;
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
	ZVAL_UNDEF(&x->dflt);
	x->std.handlers = &expr_handlers;
	return &x->std;
}

static void expr_free(zend_object *o)
{
	ps_expr *x = ps_expr_from(o);

	if (x->keep) { zend_hash_destroy(x->keep); FREE_HASHTABLE(x->keep); x->keep = NULL; }
	if (x->pname) { zend_string_release(x->pname); x->pname = NULL; }
	if (x->rkey) { zend_string_release(x->rkey); x->rkey = NULL; }
	if (x->res) { for (uint32_t i = 0; i < x->nres; i++) sk_expr_release(x->res[i]); efree(x->res); x->res = NULL; x->nres = 0; }
	if (x->layout) { zend_array_release(x->layout); x->layout = NULL; }
	zval_ptr_dtor(&x->dflt);
	ZVAL_UNDEF(&x->dflt);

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
	if (ps_is_parameter(o) || o->ce->type == ZEND_USER_CLASS || ps_defaulted_input(o)) return true;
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
			sk_operand v;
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

static int op_index(const sk_expr *e)
{
	sk_expr_info info;

	sk_expr_get_info(e, &info);
	for (int i = 0; i < PS_OP_COUNT; i++) if (PSG(ops)[i] == info.op) return i;
	return -1;
}

/* the node an object stands for as an operation: for a result of a node of several (an AttentionKv's, a Scan's, a Callback's ...), that node */
static sk_expr *op_node(sk_expr *e)
{
	sk_operand v;

	if (op_index(e) != PS_OP_Result) return e;
	sk_expr_operand(e, 0, &v);
	return v.u.expr;
}

zend_object *ps_expr_object_as(sk_expr *e, int op)
{
	zend_object *o = sk_expr_binding_data(e);
	ps_expr *x;

	if (o) {
		GC_ADDREF(o);
		return o;
	}
	int k = op == PS_OP_Input ? op : op_index(e);   /* (the class follows the node's operation: instanceof MatMul is the node's op, wherever it was made) */
	int m = k == PS_OP_Result ? op_index(op_node(e)) : k;   /* (a result of a node of several: that node's class, AttentionKv, Scan, Callback ...) */
	zend_class_entry *ce = k == PS_OP_Input ? ps_ce_input : m >= 0 && op_ce[m] ? op_ce[m] : ps_ce_operation;
	if (k == PS_OP_Tensor) {   /* (a captured tensor: fixed numbers, a Skein\Tensor; a block-quantised one, a Quantized) */
		sk_expr_info ti;
		sk_expr_get_info(e, &ti);
		ce = SK_DTYPE_IS_QUANT(ti.dtype) ? ps_ce_quantized : ps_ce_tensor;
	}
	o = expr_create(ce);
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

void ps_expr_to_zval(sk_expr *e, zval *rv) { ZVAL_OBJ(rv, ps_expr_object(e)); }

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
	{
		sk_expr_info oi;
		sk_expr_get_info(op_node(x->e), &oi);   /* (a result of a node of several: that node's operation) */
		ZVAL_STRING(&z, oi.op_name);
	}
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
	sk_expr *on = op_node(x->e);
	sk_expr_get_info(on, &info);
	if (info.noperands) {
		array_init_size(&l, (uint32_t)info.noperands);
		for (size_t i = 0; i < info.noperands; i++) {
			sk_operand v;
			sk_expr_info ci;

			sk_expr_operand(on, i, &v);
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

/* like an enum case (and ext-buffers' Tensor): equal only to itself; anything else is uncomparable without a conversion or a notice, so == is
 * false, <, <=, >, >= are false both ways and <=> gives 1. Never throws: in_array(), switch and `== null` guards work. (== true and == false
 * compare truthiness, decided by the engine before this: an Expression is truthy like every object.) */
static int expr_compare(zval *a, zval *b) { return zend_objects_not_comparable(a, b); }

static zend_result expr_do_operation(uint8_t opcode, zval *result, zval *op1, zval *op2)
{
	zval copy;
	zend_result r;
	bool alias = result == op1;

	if (alias) { /* `$a += 1`: the result is written over op1, which the caller releases afterwards */
		ZVAL_COPY_VALUE(&copy, op1);
		op1 = &copy;
	}
	r = ps_operator(opcode, result, op1, op2);
	if (alias && r == SUCCESS) zval_ptr_dtor(&copy);
	return r;
}

/* ---- properties ---- */

#define SELF_E() sk_expr *e = self_expr(ZEND_THIS); if (!e) RETURN_THROWS()

static ZEND_NAMED_FUNCTION(hook_op)
{
	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	int i = op_index(op_node(e));   /* (a result of a node of several is that node's operation: a Callback, an AttentionKv ...) */
	if (i < 0) { zend_throw_error(NULL, "This expression has an operation that Skein\\Op does not know"); RETURN_THROWS(); }
	RETURN_OBJ_COPY(zend_enum_get_case_cstr(ps_ce_op, op_cases[i]));
}

static ZEND_NAMED_FUNCTION(hook_operands)
{
	sk_expr_info info;

	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	e = op_node(e);   /* (a result of a node of several: that node's operands) */
	sk_expr_get_info(e, &info);
	array_init_size(return_value, (uint32_t)info.noperands);
	for (size_t i = 0; i < info.noperands; i++) {
		sk_operand v;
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
	e = op_node(e);   /* (a result of a node of several: that node's attributes) */
	sk_expr_get_info(e, &info);
	op = op_index(e);
	array_init(return_value);
	switch (op) {
	case PS_OP_Reshape: case PS_OP_BroadcastTo: add_attr(return_value, "shape", e, "shape"); break;
	case PS_OP_Permute: case PS_OP_Flip: add_attr(return_value, "axes", e, "axes"); break;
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
	case PS_OP_Topk: case PS_OP_TopkValues: case PS_OP_TopkIndices:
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
		if (op >= PS_OP_RmsNorm && op <= PS_OP_Clamp) {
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
	zval dims[SK_MAX_NDIM];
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
	if (ps_is_parameter(Z_OBJ_P(ZEND_THIS))) RETURN_NULL();
	sk_expr_get_info(e, &info);
	if (op_index(e) != PS_OP_Input || !info.name || ps_unnamed_input(info.name)) RETURN_NULL();
	RETURN_STRING(info.name);
}

/* ---- methods ---- */

PHP_METHOD(Skein_Expression, getDType) { hook_dtype(INTERNAL_FUNCTION_PARAM_PASSTHRU); }
PHP_METHOD(Skein_Expression, getShape) { hook_shape(INTERNAL_FUNCTION_PARAM_PASSTHRU); }

PHP_METHOD(Skein_Expression, jsonSerialize)
{
	ZEND_PARSE_PARAMETERS_NONE();
	zend_throw_error(NULL, "an Expression is a recipe; use json_encode($e->getTensor()->toArray()) for its numbers, or Skein\\save() for the recipe");
}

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
	{
		sk_expr_info oi;
		sk_expr_get_info(op_node(e), &oi);   /* (a result of a node of several: that node's operation) */
		smart_str_appends(&s, oi.op_name);
	}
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

/* the bindings of withInputs(): by name (an array), or by the hole itself (an SplObjectStorage of Input => value); a name as the value
 * renames the hole (a new Input of that name). A new array (NULL after throwing) */
static HashTable *with_bindings(zval *arg)
{
	HashTable *out = zend_new_array(8);
	zval *v, c;
	zend_string *k;
	zend_ulong h;
	if (Z_TYPE_P(arg) == IS_ARRAY) {
		ZEND_HASH_FOREACH_KEY_VAL(Z_ARRVAL_P(arg), h, k, v) {
			ZVAL_DEREF(v);
			if (Z_TYPE_P(v) == IS_STRING) {
				if (!ps_hole_name_ok(Z_STRVAL_P(v), Z_STRLEN_P(v), 0)) { zend_array_release(out); return NULL; }
				sk_expr *hn = hole_node(Z_STRVAL_P(v), SK_DTYPE_UNKNOWN, -1, NULL);
				if (!hn) { zend_array_release(out); return NULL; }
				ZVAL_OBJ(&c, ps_expr_object(hn));
				sk_expr_release(hn);
			} else ZVAL_COPY(&c, v);
			if (k) zend_hash_update(out, k, &c); else zend_hash_index_update(out, h, &c);
		} ZEND_HASH_FOREACH_END();
		return out;
	}
	zend_object_iterator *it = Z_OBJCE_P(arg)->get_iterator(Z_OBJCE_P(arg), arg, 0);
	if (!it) { zend_array_release(out); return NULL; }
	if (it->funcs->rewind) it->funcs->rewind(it);
	while (!EG(exception) && it->funcs->valid(it) == SUCCESS) {
		zval *obj = it->funcs->get_current_data(it), info;
		if (!obj || EG(exception)) break;
		ZVAL_DEREF(obj);
		if (Z_TYPE_P(obj) != IS_OBJECT || !ps_is_expr(Z_OBJ_P(obj)) || op_index(ps_expr_from(Z_OBJ_P(obj))->e) != PS_OP_Input || ps_is_parameter(Z_OBJ_P(obj))) {
			zend_argument_type_error(1, "must map Skein\\Input objects (the holes) to their values");
			break;
		}
		ZVAL_UNDEF(&info);
		zend_call_method_with_0_params(Z_OBJ_P(arg), Z_OBJCE_P(arg), NULL, "getinfo", &info);
		if (EG(exception)) { zval_ptr_dtor(&info); break; }
		sk_expr_info in;
		sk_expr_get_info(ps_expr_from(Z_OBJ_P(obj))->e, &in);
		if (Z_TYPE(info) == IS_STRING) {
			sk_expr *hn = ps_hole_name_ok(Z_STRVAL(info), Z_STRLEN(info), 0) ? hole_node(Z_STRVAL(info), SK_DTYPE_UNKNOWN, -1, NULL) : NULL;
			zval_ptr_dtor(&info);
			if (!hn) break;
			ZVAL_OBJ(&info, ps_expr_object(hn));
			sk_expr_release(hn);
		}
		zend_hash_str_update(out, in.name, strlen(in.name), &info);
		it->funcs->move_forward(it);
	}
	zend_iterator_dtor(it);
	if (EG(exception)) { zend_array_release(out); return NULL; }
	return out;
}

PHP_METHOD(Skein_Expression, withInputs)
{
	zval *arg;
	sk_expr *r;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_ZVAL(arg)
	ZEND_PARSE_PARAMETERS_END();
	if (Z_TYPE_P(arg) != IS_ARRAY && !(Z_TYPE_P(arg) == IS_OBJECT && instanceof_function(Z_OBJCE_P(arg), spl_ce_SplObjectStorage))) {
		zend_argument_type_error(1, "must be of type array|SplObjectStorage, %s given", zend_zval_value_name(arg));
		RETURN_THROWS();
	}
	SELF_E();
	HashTable *ht = with_bindings(arg);
	if (!ht) RETURN_THROWS();
	r = ps_expr_with_inputs(e, ht);
	zend_array_release(ht);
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
	if (Z_TYPE_P(off) == IS_OBJECT) {   /* (widen round 15) x[mask], a Bool mask: skein-std's Skein\MaskedSelect (exact size when the mask is known now) */
		zend_string *cn = zend_string_init("Skein\\MaskedSelect", sizeof("Skein\\MaskedSelect") - 1, 0);
		zend_class_entry *ce = zend_lookup_class(cn);
		zend_string_release(cn);
		if (!ce) {
			if (!EG(exception)) zend_type_error("An Expression indexed by a Bool mask is Skein\\MaskedSelect, a class of skein-std (composer require skein/std)");
			RETURN_THROWS();
		}
		object_init_ex(return_value, ce);
		zend_call_known_instance_method_with_2_params(ce->constructor, Z_OBJ_P(return_value), NULL, ZEND_THIS, off);
		if (EG(exception)) { zval_ptr_dtor(return_value); ZVAL_UNDEF(return_value); RETURN_THROWS(); }
		return;
	}
	if (Z_TYPE_P(off) != IS_LONG) {
		zend_type_error("An Expression is indexed by an int along its first axis, or by a Bool mask (Skein\\MaskedSelect), %s given", zend_zval_type_name(off));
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
	zend_throw_error(NULL, "An Expression is immutable; use Skein\\UpdateSlice to build a modified copy (x[mask] = v: Skein\\MaskedScatter, or Skein\\Where for a scalar v)");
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
		/* a hole (an Input, a Parameter) keeps its own object, the identity of the hole: this object becomes an identity node over it
		 * (contiguous: the value as it is), its own node, as Nothing($x) of a layer that changes nothing */
		sk_operand v = { .kind = SK_OPERAND_EXPR, .u.expr = s->e };
		sk_expr *id = NULL;
		if (sk_apply(ps_ctx(), PSG(ops)[PS_OP_Contiguous], &v, 1, NULL, 0, &id, 1) != SK_OK) { ps_throw(); return; }
		x->e = id;
		keep_operands(x, x->e);
		sk_expr_set_binding_data(x->e, Z_OBJ_P(this_));
		return;
	}
	zend_object *cur = sk_expr_binding_data(s->e);
	x->e = s->e;
	sk_expr_retain(x->e);
	if (cur && keeper(cur)) keep_add(x, cur);   /* (what it keeps: the expression it was) */
	else keep_operands(x, x->e);
	sk_expr_set_binding_data(x->e, Z_OBJ_P(this_));
}

/* ---- holes ---- */

/* whether s is a hole name: an identifier, [A-Za-z_][A-Za-z0-9_]*, or a dotted path that starts with one (layers.0.weight: the names of weights
 * and their state, as PyTorch's parameter paths); else a ValueError, of argument argno when not 0 */
/* an identifier, or a dotted path that starts with one; a later segment is letters, digits and _, or * (a layer of a stack: layers.*.weight) */
static bool ident(const char *s, size_t len)
{
	size_t i = 0;

	if (!len || !(isalpha((unsigned char)s[0]) || s[0] == '_')) return false;
	while (i < len) {
		size_t j = i;
		if (s[j] == '*') j++;
		else while (j < len && (isalnum((unsigned char)s[j]) || s[j] == '_')) j++;
		if (j == i || (s[i] == '*' && i == 0)) return false;
		if (j == len) return true;
		if (s[j] != '.' || j + 1 == len) return false;
		i = j + 1;
	}
	return false;
}
#define HOLE_NAME_RULE "an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight)"

bool ps_hole_name_ok(const char *s, size_t len, uint32_t argno)
{
	if (ident(s, len)) return true;
	if (argno) zend_argument_value_error(argno, "must be a hole name: " HOLE_NAME_RULE "; \"%s\" is not one", s);
	else zend_value_error("A hole name must be " HOLE_NAME_RULE "; \"%s\" is not one", s);
	return false;
}

/* a new hole: an Input node named name, or an unnamed one (internally "#<n>": filled by a chain or withInputs() by object) */
static sk_expr *hole_node(const char *name, int dtype, int ndim, const sk_dim *dims)
{
	char un[32];
	sk_expr *e;
	if (!name) { snprintf(un, sizeof un, "#%u", ++hole_serial); name = un; }
	if (sk_input(ps_ctx(), name, (sk_dtype)dtype, ndim, dims, &e) != SK_OK) { ps_throw(); return NULL; }
	return e;
}

/* whether an Input node is unnamed */
bool ps_unnamed_input(const char *name) { return name && name[0] == '#'; }

/* whether an Input node is a data source's: a Closure without parameters, called at every compute to fill it */
bool ps_source_input(const char *name) { return name && !strncmp(name, "#src", 4); }

/* whether an object is an Input with a default value (it fills itself when compute() is not given one) */
bool ps_defaulted_input(const zend_object *o) { return o && o->ce == ps_ce_input && !Z_ISUNDEF(ps_expr_from((zend_object *)o)->dflt); }

/* the open holes of e: its Input nodes that are not Parameters, each once (by node: holes are objects) */
static void holes_of(sk_expr *e, sk_expr ***out, size_t *n)
{
	HashTable seen;
	size_t cap = 4, sn = 0, scap = 16;
	sk_expr **st = emalloc(scap * sizeof *st);

	*out = emalloc(cap * sizeof **out);
	*n = 0;
	zend_hash_init(&seen, 16, NULL, NULL, 0);
	st[sn++] = e;
	zend_hash_index_add_empty_element(&seen, PKEY(e));
	while (sn) {
		sk_expr *c = st[--sn];
		sk_expr_info info;
		sk_expr_get_info(c, &info);
		if (op_index(c) == PS_OP_Input) {
			if (!ps_is_parameter(sk_expr_binding_data(c)) && !ps_source_input(info.name) && !ps_defaulted_input(sk_expr_binding_data(c))) { if (*n == cap) *out = erealloc(*out, (cap *= 2) * sizeof **out); (*out)[(*n)++] = c; }
			continue;
		}
		for (size_t i = info.noperands; i-- > 0; ) {   /* (last first: the holes in operand order) */
			sk_operand v;
			sk_expr_operand(c, i, &v);
			if (!zend_hash_index_add_empty_element(&seen, PKEY(v.u.expr))) continue;
			if (sn == scap) st = erealloc(st, (scap *= 2) * sizeof *st);
			st[sn++] = v.u.expr;
		}
	}
	efree(st);
	zend_hash_destroy(&seen);
}

/* the holes as a list for a message: 'x', 'y', an unnamed Input */
static void holes_text(smart_str *s, sk_expr **h, size_t n)
{
	for (size_t i = 0; i < n; i++) {
		sk_expr_info info;
		sk_expr_get_info(h[i], &info);
		if (i) smart_str_appends(s, ", ");
		if (ps_unnamed_input(info.name)) smart_str_appends(s, "an unnamed Input");
		else { smart_str_appendc(s, '\''); smart_str_appends(s, info.name); smart_str_appendc(s, '\''); }
	}
	smart_str_0(s);
}

/* e with its one hole h filled by v (new reference; NULL after throwing) */
static sk_expr *fill_hole(sk_expr *e, sk_expr *h, sk_expr *v)
{
	sk_expr_info info;
	sk_binding b;
	sk_expr *r = NULL;
	sk_expr_get_info(h, &info);
	memset(&b, 0, sizeof b);
	b.name = info.name;
	b.value.kind = SK_OPERAND_EXPR;
	b.value.u.expr = v;
	if (sk_expr_with_inputs(e, &b, 1, &r) != SK_OK) { ps_throw(); return NULL; }
	return r;
}

/* ---- callbacks: PHP code on real numbers between the compiled parts (libskein's sk_callback) ---- */

typedef struct {
	zval fn;                   /* the Closure */
	zend_string *last;         /* the structure of the recipe it returned last, and how many runs in a row */
	uint32_t repeat;
	bool warned;
} ps_callback;
typedef struct { uint64_t id; } ps_callback_ud;   /* (malloc'd: libskein frees it whenever the last node goes, maybe after the request) */

static void callback_dtor(zval *z)
{
	ps_callback *c = Z_PTR_P(z);
	zval_ptr_dtor(&c->fn);
	if (c->last) zend_string_release(c->last);
	efree(c);
}
static void expr_graph_dtor(zval *z) { sk_graph_release(Z_PTR_P(z)); }
void ps_callbacks_rinit(void) { zend_hash_init(&PSG(callbacks), 8, NULL, callback_dtor, 0); zend_hash_init(&PSG(expr_graphs), 8, NULL, expr_graph_dtor, 0); }
void ps_callbacks_rshutdown(void) { zend_hash_destroy(&PSG(expr_graphs)); zend_hash_destroy(&PSG(callbacks)); }

/* a structural key of a recipe: its operations, types and wiring, not its numbers */
static zend_string *structure_key(sk_expr *e, bool identity)
{
	smart_str s = {0};
	HashTable idx;
	size_t sn = 0, scap = 16;
	struct fr { sk_expr *e; size_t i; } *st = emalloc(scap * sizeof *st);
	zend_hash_init(&idx, 16, NULL, NULL, 0);
	st[sn++] = (struct fr){ e, 0 };
	while (sn) {
		struct fr *f = &st[sn - 1];
		sk_expr_info info;
		sk_expr_get_info(f->e, &info);
		if (f->i < info.noperands) {
			sk_operand v;
			sk_expr_operand(f->e, f->i++, &v);
			if (!zend_hash_index_exists(&idx, PKEY(v.u.expr))) {
				if (sn == scap) st = erealloc(st, (scap *= 2) * sizeof *st);
				st[sn++] = (struct fr){ v.u.expr, 0 };
			}
			continue;
		}
		if (!zend_hash_index_exists(&idx, PKEY(f->e))) {
			smart_str_append_printf(&s, "%s:%d:%d", info.op_name, (int)info.dtype, info.ndim);
			for (int a = 0; a < info.ndim; a++) smart_str_append_printf(&s, ",%lld", (long long)info.dims[a].value);
			for (size_t i = 0; i < info.noperands; i++) {
				sk_operand v;
				sk_expr_operand(f->e, i, &v);
				zval *z = zend_hash_index_find(&idx, PKEY(v.u.expr));
				smart_str_append_printf(&s, "/%ld", z ? (long)Z_LVAL_P(z) : -1L);
			}
			for (size_t i = 0; i < info.nattrs; i++) { sk_attr at; sk_expr_attr(f->e, i, &at); smart_str_append_printf(&s, "@%s=%d:%lld:%.17g", at.name, (int)at.kind, (long long)at.u.i, at.u.f); }
			if (identity) {   /* (what the structure does not say: which hole, which numbers, which code) */
				if (info.name) { smart_str_appendc(&s, '\''); smart_str_appends(&s, info.name); }
				if (info.tensor || ps_is_parameter(sk_expr_binding_data(f->e)) || !strcmp(info.op_name, "callback")) smart_str_append_printf(&s, "&%p", info.tensor ? (const void *)info.tensor : (const void *)f->e);
			}
			smart_str_appendc(&s, ';');
			zval n;
			ZVAL_LONG(&n, zend_hash_num_elements(&idx));
			zend_hash_index_add(&idx, PKEY(f->e), &n);
		}
		sn--;
	}
	efree(st);
	zend_hash_destroy(&idx);
	smart_str_0(&s);
	return s.s ? s.s : ZSTR_EMPTY_ALLOC();
}

typedef struct { ps_dl dl; zval keep; } cb_out;
static void cb_out_free(DLManagedTensorVersioned *m)
{
	cb_out *o = m->manager_ctx;
	zval_ptr_dtor(&o->keep);
	efree(o);
}

zend_string *ps_recipe_key(sk_expr *e) { return structure_key(e, true); }

/* whether a recipe reads a Parameter */
static bool reads_parameter(sk_expr *e)
{
	HashTable seen;
	size_t sn = 0, scap = 16;
	sk_expr **st = emalloc(scap * sizeof *st);
	bool r = false;
	zend_hash_init(&seen, 16, NULL, NULL, 0);
	st[sn++] = e;
	while (sn && !r) {
		sk_expr *c = st[--sn];
		sk_expr_info info;
		if (ps_is_parameter(sk_expr_binding_data(c))) { r = true; break; }
		sk_expr_get_info(c, &info);
		for (size_t i = 0; i < info.noperands; i++) {
			sk_operand v;
			sk_expr_operand(c, i, &v);
			if (!zend_hash_index_add_empty_element(&seen, PKEY(v.u.expr))) continue;
			if (sn == scap) st = erealloc(st, (scap *= 2) * sizeof *st);
			st[sn++] = v.u.expr;
		}
	}
	efree(st);
	zend_hash_destroy(&seen);
	return r;
}

static sk_status callback_run(void *user_data, const DLManagedTensorVersioned *const *inputs, size_t ninputs, DLManagedTensorVersioned **outputs, size_t noutputs)
{
	ps_callback_ud *ud = user_data;
	ps_callback *c = zend_hash_index_find_ptr(&PSG(callbacks), ud->id);
	zval *args = NULL, ret;
	sk_status st = SK_E_VALUE;
	zend_object *t;

	if (!c) { zend_throw_error(NULL, "This callback's code is gone: it was made in an earlier request"); return SK_E_VALUE; }
	if (ninputs) args = safe_emalloc(ninputs, sizeof(zval), 0);
	for (size_t i = 0; i < ninputs; i++) {
		DLManagedTensorVersioned *h = ps_host_copy(inputs[i]);
		t = h ? ps_tensor_from_dlpack(h, "cpu") : NULL;
		if (!t) { for (size_t j = 0; j < i; j++) zval_ptr_dtor(&args[j]); efree(args); return SK_E_VALUE; }
		ZVAL_OBJ(&args[i], t);
	}
	ZVAL_UNDEF(&ret);
	call_user_function(NULL, NULL, &c->fn, &ret, (uint32_t)ninputs, args);
	for (size_t i = 0; i < ninputs; i++) zval_ptr_dtor(&args[i]);
	if (args) efree(args);
	if (EG(exception)) goto out;
	if (Z_TYPE(ret) == IS_OBJECT && ps_is_expr(Z_OBJ(ret))) {   /* a recipe: computed now (on the devices; its plan cached by its structure) */
		sk_expr *e = ps_expr_from(Z_OBJ(ret))->e, **h;
		size_t nh;
		holes_of(e, &h, &nh);
		if (nh) {
			smart_str m = {0};
			holes_text(&m, h, nh);
			zend_value_error("The callback returned an Expression with open holes (%s): a callback's result is computed at once, so it can have none (a stage of the chain fills its hole with the result before it)", ZSTR_VAL(m.s));
			smart_str_free(&m);
			efree(h);
			goto out;
		}
		efree(h);
		if (reads_parameter(e)) php_error_docref(NULL, E_WARNING, "The callback returned an Expression that reads Parameters: they are not trained through a callback (gradients stop at it); build it as a stage of the chain instead");
		zend_string *k = structure_key(e, false);
		if (c->last && zend_string_equals(c->last, k)) c->repeat++; else c->repeat = 1;
		if (c->last) zend_string_release(c->last);
		c->last = k;
		if (c->repeat >= 3 && !c->warned) {
			c->warned = true;
			php_error_docref(NULL, E_WARNING, "The callback returned a recipe of the same structure %u runs in a row: it is built and computed on every run; call the method directly with () instead of (...) to build it once into the chain (faster, and trainable)", c->repeat);
		}
		zval tz;
		ZVAL_UNDEF(&tz);
		ps_compute_expr(Z_OBJ(ret), NULL, NULL, &tz);
		if (EG(exception)) { zval_ptr_dtor(&tz); goto out; }
		zval_ptr_dtor(&ret);
		ZVAL_COPY_VALUE(&ret, &tz);
	}
	if (Z_TYPE(ret) != IS_OBJECT || !buffers_is_tensor(Z_OBJ(ret))) {
		zend_type_error("A callback returns a Buffers\\Tensor, or an Expression without holes (computed at once); %s given", zend_zval_value_name(&ret));
		goto out;
	}
	if (noutputs != 1) { zend_throw_error(NULL, "A callback of %zu results", noutputs); goto out; }
	{   /* (0.1.0-beta1) a callback's result is host memory to libskein: one on a device (a recipe the default project computed on a GPU, a
		 * device Tensor) comes to the host (its host copy if PHP read it, else a download) */
		buffers_tensor_info ti;
		buffers_buffer_info bi;
		if (buffers_tensor_get_info(Z_OBJ(ret), &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) goto out;
		if (!bi.host_accessible) {
			zend_object *h = buffers_tensor_to(Z_OBJ(ret), buffers_cpu_device());
			if (!h) goto out;
			zval_ptr_dtor(&ret);
			ZVAL_OBJ(&ret, h);
		}
	}
	cb_out *o = emalloc(sizeof *o);
	if (!ps_tensor_dlpack(Z_OBJ(ret), &o->dl)) { efree(o); goto out; }
	ZVAL_COPY(&o->keep, &ret);
	o->dl.m.manager_ctx = o;
	o->dl.m.deleter = cb_out_free;
	outputs[0] = &o->dl.m;
	st = SK_OK;
out:
	zval_ptr_dtor(&ret);
	if (st != SK_OK && !EG(exception)) zend_throw_error(NULL, "The callback failed");
	return st == SK_OK ? SK_OK : SK_E_VALUE;
}

/* the value of a data source's hole now (out: a Tensor): its Closure called; an Expression it returns is computed at once */
bool ps_source_value(const char *name, zval *out)
{
	ps_callback *c = zend_hash_index_find_ptr(&PSG(callbacks), (zend_ulong)strtoull(name + 4, NULL, 10));
	ZVAL_UNDEF(out);
	if (!c) { zend_throw_error(NULL, "This data source's code is gone: it was made in an earlier request"); return false; }
	call_user_function(NULL, NULL, &c->fn, out, 0, NULL);
	if (EG(exception)) { zval_ptr_dtor(out); ZVAL_UNDEF(out); return false; }
	if (Z_TYPE_P(out) == IS_OBJECT && ps_is_expr(Z_OBJ_P(out))) {
		zval t;
		ZVAL_UNDEF(&t);
		ps_compute_expr(Z_OBJ_P(out), NULL, NULL, &t);
		zval_ptr_dtor(out);
		ZVAL_COPY_VALUE(out, &t);
		if (EG(exception)) { zval_ptr_dtor(out); ZVAL_UNDEF(out); return false; }
	}
	if (Z_TYPE_P(out) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(out))) {
		zend_type_error("A data source (a Closure without parameters) returns a Buffers\\Tensor, or an Expression without holes; %s given", zend_zval_value_name(out));
		zval_ptr_dtor(out); ZVAL_UNDEF(out);
		return false;
	}
	return true;
}

static void callback_ud_free(void *p) { free(p); }

/* a parameter type of a closure that is (or admits only) an Expression: such a function is a builder, not a callback */
static bool takes_expressions(const zend_function *f, uint32_t i)
{
	zend_type t = f->common.arg_info[i].type;
	const zend_type *single;
	if (!ZEND_TYPE_IS_COMPLEX(t)) return false;
	ZEND_TYPE_FOREACH(t, single) {
		if (!ZEND_TYPE_HAS_NAME(*single)) continue;
		zend_class_entry *ce = zend_lookup_class_ex(ZEND_TYPE_NAME(*single), NULL, ZEND_FETCH_CLASS_NO_AUTOLOAD);
		if (ce && instanceof_function(ce, ps_ce_expression)) return true;
	} ZEND_TYPE_FOREACH_END();
	return false;
}

/* the parameters of a closure (a variadic one counts once): their names; false after throwing (Expression-typed ones: a builder) */
static bool closure_params(zval *closure, const char **names, uint32_t *n, uint32_t max)
{
	const zend_function *f = zend_get_closure_method_def(Z_OBJ_P(closure));
	uint32_t k = f->common.num_args + ((f->common.fn_flags & ZEND_ACC_VARIADIC) ? 1 : 0);
	*n = 0;
	for (uint32_t i = 0; i < k && i < max; i++) {
		if (takes_expressions(f, i)) {
			zend_value_error("This Closure takes an Expression (parameter $%s): it builds a recipe, it is not a callback; call it directly instead ($this->f() rather than $this->f(...)), so what it builds becomes a stage of the chain",
				f->type == ZEND_USER_FUNCTION ? ZSTR_VAL(f->common.arg_info[i].name) : ((const zend_internal_arg_info *)f->common.arg_info)[i].name);
			return false;
		}
		names[(*n)++] = f->type == ZEND_USER_FUNCTION ? ZSTR_VAL(f->common.arg_info[i].name) : ((const zend_internal_arg_info *)f->common.arg_info)[i].name;
	}
	return true;
}

/* a callback node over ops (borrowed): its result (new reference); dtype/ndim/dims declared (-1: the first operand's) */
static sk_expr *callback_node(zval *closure, sk_expr **ops, size_t n, int dtype, int ndim, const sk_dim *dims)
{
	ps_callback *c = emalloc(sizeof *c);
	ps_callback_ud *ud = malloc(sizeof *ud);
	sk_operand v[16];
	sk_callback_def def;
	sk_dtype dt = (sk_dtype)dtype;
	int32_t nd = ndim;
	const sk_dim *dp = dims;
	sk_expr *out = NULL;

	if (n > 16) { zend_value_error("A callback of more than 16 operands"); efree(c); free(ud); return NULL; }
	ZVAL_COPY(&c->fn, closure);
	c->last = NULL; c->repeat = 0; c->warned = false;
	ud->id = ++PSG(callback_serial);
	zend_hash_index_update_ptr(&PSG(callbacks), ud->id, c);
	for (size_t i = 0; i < n; i++) { v[i].kind = SK_OPERAND_EXPR; v[i].u.expr = ops[i]; }
	memset(&def, 0, sizeof def);
	def.fn = callback_run;
	def.user_data = ud;
	def.free_user_data = callback_ud_free;
	def.noutputs = 1;
	def.output_dtypes = &dt;
	def.output_ndims = &nd;
	def.output_dims = &dp;
	if (sk_callback(ps_ctx(), &def, v, n, &out, 1) != SK_OK) { free(ud); ps_throw(); return NULL; }
	return out;
}

/* the callback of a closure over new holes named after its parameters (a Closure start, new Callback()) */
static sk_expr *callback_of_closure(zval *closure, int dtype, int ndim, const sk_dim *dims)
{
	const char *names[16];
	sk_expr *ops[16], *r;
	uint32_t n;
	if (!closure_params(closure, names, &n, 16)) return NULL;
	if (!n && (dtype < 0 || ndim < 0)) {   /* a data source of undeclared type: a hole that every compute fills by calling it (round 59: never called
		                                    * while building; its type and shape are learned at the compute, as an undeclared Input's) */
		ps_callback *c = emalloc(sizeof *c);
		char sn[32];
		ZVAL_COPY(&c->fn, closure);
		c->last = NULL; c->repeat = 0; c->warned = false;
		snprintf(sn, sizeof sn, "#src%llu", (unsigned long long)++PSG(callback_serial));
		zend_hash_index_update_ptr(&PSG(callbacks), PSG(callback_serial), c);
		return hole_node(sn, dtype, -1, NULL);
	}
	for (uint32_t i = 0; i < n; i++) if (!(ops[i] = hole_node(names[i], SK_DTYPE_UNKNOWN, -1, NULL))) { while (i--) sk_expr_release(ops[i]); return NULL; }
	r = callback_node(closure, ops, n, dtype, ndim, dims);
	for (uint32_t i = 0; i < n; i++) sk_expr_release(ops[i]);
	return r;
}

/* a userland TensorAggregate (a class without arithmetic of its own: a sensor, a database column): a hole that every compute fills with its
 * getTensor(), typed at build by its getDType() and getShape() (new reference; NULL after throwing) */
sk_expr *ps_aggregate_leaf(zend_object *obj)
{
	zval dt, sh;
	const zval *dims;
	uint32_t nd = 0;
	sk_dim d[SK_MAX_NDIM];
	int dtype = SK_DTYPE_UNKNOWN;
	char sn[32];
	ps_callback *c;
	sk_expr *e;

	zend_call_method_with_0_params(obj, obj->ce, NULL, "getdtype", &dt);
	if (EG(exception)) { zval_ptr_dtor(&dt); return NULL; }
	if (Z_TYPE(dt) == IS_OBJECT) dtype = buffers_dtype_from_object(Z_OBJ(dt));
	zval_ptr_dtor(&dt);
	zend_call_method_with_0_params(obj, obj->ce, NULL, "getshape", &sh);
	if (EG(exception)) { zval_ptr_dtor(&sh); return NULL; }
	dims = buffers_shape_dims(Z_OBJ(sh), &nd);
	if (nd > SK_MAX_NDIM) {
		zval_ptr_dtor(&sh);
		zend_value_error("Skein supports up to %d dimensions; reshape first (%s::getShape() has %u)", SK_MAX_NDIM, ZSTR_VAL(obj->ce->name), nd);
		return NULL;
	}
	memset(d, 0, sizeof d);
	for (uint32_t i = 0; i < nd; i++) d[i].value = Z_TYPE(dims[i]) == IS_LONG ? Z_LVAL(dims[i]) : -1;   /* (a dimension given as a 0-d tensor: known at compute) */
	zval_ptr_dtor(&sh);
	c = emalloc(sizeof *c);
	array_init_size(&c->fn, 2);
	GC_ADDREF(obj);
	add_next_index_object(&c->fn, obj);
	add_next_index_string(&c->fn, "getTensor");
	c->last = NULL; c->repeat = 0; c->warned = false;
	snprintf(sn, sizeof sn, "#src%llu", (unsigned long long)++PSG(callback_serial));
	zend_hash_index_update_ptr(&PSG(callbacks), PSG(callback_serial), c);
	e = hole_node(sn, dtype, (int)nd, d);
	return e;
}

/* ---- the chain: where it starts, then what happens next ---- */

/* the expression a chain starts from (new reference; NULL after throwing) */
static sk_expr *chain_start(zval *start)
{
	ps_operand o;
	if (!start || Z_TYPE_P(start) == IS_NULL) return hole_node(NULL, SK_DTYPE_UNKNOWN, -1, NULL);
	if (Z_TYPE_P(start) == IS_STRING) {
		if (!ps_hole_name_ok(Z_STRVAL_P(start), Z_STRLEN_P(start), 1)) return NULL;
		return hole_node(Z_STRVAL_P(start), SK_DTYPE_UNKNOWN, -1, NULL);
	}
	if (Z_TYPE_P(start) == IS_OBJECT && Z_OBJCE_P(start) == zend_ce_closure) return callback_of_closure(start, -1, -1, NULL);
	if (!ps_operand_from_zval(start, 1, &o)) return NULL;
	if (o.kind != 0) {   /* an int, a float or a bool: a constant */
		sk_operand sv = ps_operand_value(&o);
		sk_expr *c;
		if (sk_expr_scalar(ps_ctx(), &sv, &c) != SK_OK) { ps_throw(); return NULL; }
		return c;
	}
	return o.e;
}

/* cur (taken) followed by the stage item: a Closure (a callback of the result) or an Expression with one hole, filled with it */
static sk_expr *chain_step(sk_expr *cur, zval *item, uint32_t argno)
{
	sk_expr *stage, *r = NULL, **h;
	size_t nh;
	if (Z_TYPE_P(item) == IS_OBJECT && Z_OBJCE_P(item) == zend_ce_closure) {
		if (!(stage = callback_of_closure(item, -1, -1, NULL))) { sk_expr_release(cur); return NULL; }
	} else if (Z_TYPE_P(item) == IS_OBJECT && ps_is_expr(Z_OBJ_P(item)) && ps_expr_from(Z_OBJ_P(item))->e) {
		stage = ps_expr_from(Z_OBJ_P(item))->e;
		sk_expr_retain(stage);
	} else {
		zend_argument_type_error(argno, "must be a Closure or an Expression, %s given", zend_zval_value_name(item));
		sk_expr_release(cur);
		return NULL;
	}
	holes_of(stage, &h, &nh);
	if (nh != 1) {
		smart_str m = {0};
		if (nh) holes_text(&m, h, nh);
		if (nh) zend_value_error("Stage %u of the chain has %zu open holes (%s): a stage needs exactly one, which the result before it fills (fill the others first with withInputs(), or share one Input)", argno - 1, nh, ZSTR_VAL(m.s));
		else zend_value_error("Stage %u of the chain has no open hole: nothing for the result before it to fill (a stage is an Expression of one hole, or a Closure)", argno - 1);
		smart_str_free(&m);
	} else r = fill_hole(stage, h[0], cur);
	efree(h);
	sk_expr_release(stage);
	sk_expr_release(cur);
	return r;
}

static sk_expr *chain(zval *start, zval *then, uint32_t nthen)
{
	sk_expr *cur = chain_start(start);
	for (uint32_t i = 0; cur && i < nthen; i++) cur = chain_step(cur, &then[i], i + 2);
	return cur;
}

/* a class that extends Expression becomes what its chain builds: parent::__construct($start, ...$then) */
PHP_METHOD(Skein_Expression, __construct)
{
	zval *start, *then = NULL;
	uint32_t nthen = 0;

	ZEND_PARSE_PARAMETERS_START(1, -1)
		Z_PARAM_ZVAL(start)
		Z_PARAM_VARIADIC('*', then, nthen)
	ZEND_PARSE_PARAMETERS_END();
	if (ps_expr_from(Z_OBJ_P(ZEND_THIS))->e) { zend_throw_error(NULL, "This %s is already built", ZSTR_VAL(Z_OBJCE_P(ZEND_THIS)->name)); RETURN_THROWS(); }
	if (nthen == 0 && Z_TYPE_P(start) == IS_OBJECT && ps_is_expr(Z_OBJ_P(start))) { adopt(ZEND_THIS, Z_OBJ_P(start)); return; }   /* (the node itself: the same object identity downstream) */
	sk_expr *e = chain(start, then, nthen);
	if (!e) RETURN_THROWS();
	zend_object *o = ps_expr_object(e);
	sk_expr_release(e);
	adopt(ZEND_THIS, o);
	OBJ_RELEASE(o);
}

/* static::operands($a, $b, ...): the caller's parameters, given by reference, as operands in place */
PHP_METHOD(Skein_Expression, operands)
{
	zval *args = NULL;
	uint32_t n = 0;
	zend_execute_data *caller = EX(prev_execute_data);

	ZEND_PARSE_PARAMETERS_START(0, -1) Z_PARAM_VARIADIC('*', args, n) ZEND_PARSE_PARAMETERS_END();
	if (!caller || !caller->func || !ZEND_USER_CODE(caller->func->type)) { zend_throw_error(NULL, "operands() takes the parameters of the method that calls it: call it from a method of yours"); RETURN_THROWS(); }
	zend_op_array *f = &caller->func->op_array;
	const char *cls = f->scope ? ZSTR_VAL(f->scope->name) : "", *sep = f->scope ? "::" : "", *fn = f->function_name ? ZSTR_VAL(f->function_name) : "{main}";
	for (uint32_t k = 0; k < n; k++) {
		zval *a = &args[k], *v;
		uint32_t i, np = f->num_args + ((f->fn_flags & ZEND_ACC_VARIADIC) ? 1 : 0);
		if (Z_TYPE_P(a) != IS_REFERENCE) { zend_throw_error(NULL, "operands(): argument %u is not a variable", k + 1); RETURN_THROWS(); }
		for (i = 0; i < np; i++) {
			zval *cv = ZEND_CALL_VAR_NUM(caller, i);
			if (Z_ISREF_P(cv) && Z_REF_P(cv) == Z_REF_P(a)) break;
		}
		if (i == np) { zend_throw_error(NULL, "operands(): argument %u is not a parameter of %s%s%s(): pass the method's parameters themselves", k + 1, cls, sep, fn); RETURN_THROWS(); }
		const char *pn = ZSTR_VAL(f->vars[i]);
		if (i == f->num_args) { zend_throw_error(NULL, "operands(): $%s of %s%s%s() is variadic: pass parameters one by one", pn, cls, sep, fn); RETURN_THROWS(); }
		v = Z_REFVAL_P(a);
		sk_expr *e = NULL;
		switch (Z_TYPE_P(v)) {
		case IS_NULL: e = hole_node(pn, SK_DTYPE_UNKNOWN, -1, NULL); break;
		case IS_STRING:
			if (!ident(Z_STRVAL_P(v), Z_STRLEN_P(v))) {
				zend_value_error("%s%s%s(): Argument #%u ($%s) must be a hole name: " HOLE_NAME_RULE "; \"%s\" is not one", cls, sep, fn, i + 1, pn, Z_STRVAL_P(v));
				RETURN_THROWS();
			}
			e = hole_node(Z_STRVAL_P(v), SK_DTYPE_UNKNOWN, -1, NULL);
			break;
		case IS_LONG: case IS_DOUBLE: case IS_TRUE: case IS_FALSE: {
			ps_operand o;
			ps_operand_from_zval(v, 0, &o);
			sk_operand sv = ps_operand_value(&o);
			if (sk_expr_scalar(ps_ctx(), &sv, &e) != SK_OK) { ps_throw(); RETURN_THROWS(); }
			break;
		}
		case IS_ARRAY: zend_type_error("%s%s%s(): Argument #%u ($%s): a PHP array is not a tensor; use Tensor::fromArray()", cls, sep, fn, i + 1, pn); RETURN_THROWS();
		case IS_OBJECT: if (instanceof_function(Z_OBJCE_P(v), buffers_get_class(BUFFERS_CE_TENSOR_AGGREGATE))) continue;
			/* fall through */
		default:
			zend_type_error("%s%s%s(): Argument #%u ($%s) must be of type Buffers\\TensorAggregate|int|float|bool|string|null, %s given", cls, sep, fn, i + 1, pn, zend_zval_value_name(v));
			RETURN_THROWS();
		}
		if (!e) RETURN_THROWS();
		zval_ptr_dtor(v);
		ZVAL_OBJ(v, ps_expr_object(e));
		sk_expr_release(e);
	}
}

/* the same chain outside a class: the Expression it builds */
PHP_METHOD(Skein_Expression, of)
{
	zval *start, *then = NULL;
	uint32_t nthen = 0;

	ZEND_PARSE_PARAMETERS_START(1, -1)
		Z_PARAM_ZVAL(start)
		Z_PARAM_VARIADIC('*', then, nthen)
	ZEND_PARSE_PARAMETERS_END();
	sk_expr *e = chain(start, then, nthen);
	if (!e) RETURN_THROWS();
	RETVAL_OBJ(ps_expr_object(e));
	sk_expr_release(e);
}

/* ---- operations ---- */

/* the object takes what its class's builder gave: one Expression (it becomes that node), or the results of an operation of several (it
 * becomes the first and keeps them all: ->kCache, ->carries ... find them; control flow's groups keep the caller's keys; a Scan is its first stacked
 * value when its body gives values, else its first carry) */
static void take_results(zval *this_, const ps_op_class *c, zval *ret)
{
	ps_expr *x = ps_expr_from(Z_OBJ_P(this_));
	HashTable *layout = NULL;
	zend_object *first = NULL;
	bool first_value = false;
	sk_expr **res;
	uint32_t n = 0;
	zend_string *k;
	zend_ulong i;
	zval *v;

	if (Z_TYPE_P(ret) == IS_OBJECT && ps_is_expr(Z_OBJ_P(ret))) { adopt(this_, Z_OBJ_P(ret)); return; }
	if (Z_TYPE_P(ret) != IS_ARRAY || !(c->results || c->groups)) { zend_type_error("%s: its builder gave %s, not an Expression", c->cls, zend_zval_value_name(ret)); return; }
	res = safe_emalloc(zend_hash_num_elements(Z_ARRVAL_P(ret)) + 1, sizeof *res, 0);
	if (c->groups) {   /* control flow: ['carries' => [key => Expression], ...] */
		uint32_t cap = zend_hash_num_elements(Z_ARRVAL_P(ret)) + 1;
		layout = zend_new_array(2);
		for (int g = 0; c->groups[g]; g++) {
			zval *grp = zend_hash_str_find(Z_ARRVAL_P(ret), c->groups[g], strlen(c->groups[g])), keys;
			array_init(&keys);
			if (grp && Z_TYPE_P(grp) == IS_ARRAY) ZEND_HASH_FOREACH_KEY_VAL(Z_ARRVAL_P(grp), i, k, v) {
				if (Z_TYPE_P(v) != IS_OBJECT || !ps_is_expr(Z_OBJ_P(v))) continue;
				if (n == cap) res = safe_erealloc(res, cap *= 2, sizeof *res, 0);
				if (!first || (!first_value && !strcmp(c->groups[g], "values"))) first = Z_OBJ_P(v);   /* (Scan: the first stacked value, else the first carry) */
				if (!strcmp(c->groups[g], "values")) first_value = true;
				res[n] = ps_expr_from(Z_OBJ_P(v))->e;
				sk_expr_retain(res[n]);
				if (k) add_assoc_long_ex(&keys, ZSTR_VAL(k), ZSTR_LEN(k), n); else add_index_long(&keys, i, n);
				n++;
			} ZEND_HASH_FOREACH_END();
			zend_hash_str_update(layout, c->groups[g], strlen(c->groups[g]), &keys);
		}
	} else ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(ret), v) {   /* several results, in the table's order */
		if (Z_TYPE_P(v) != IS_OBJECT || !ps_is_expr(Z_OBJ_P(v))) continue;
		if (!first) first = Z_OBJ_P(v);
		res[n] = ps_expr_from(Z_OBJ_P(v))->e;
		sk_expr_retain(res[n++]);
	} ZEND_HASH_FOREACH_END();
	if (first) adopt(this_, first);
	else zend_value_error("%s: no results", c->cls);
	if (EG(exception)) {
		for (uint32_t j = 0; j < n; j++) sk_expr_release(res[j]);
		efree(res);
		if (layout) zend_array_release(layout);
		return;
	}
	x->res = res;
	x->nres = n;
	x->layout = layout;
}

/* the arguments of an operation class's constructor against its declared types (an internal function's are not checked by the engine) */
static bool op_args_typed(const zend_function *f, zval *args, uint32_t n)
{
	const zend_internal_arg_info *ai = (const zend_internal_arg_info *)f->common.arg_info;
	for (uint32_t i = 0; i < n && i < f->common.num_args; i++) {
		zend_type t = ai[i].type;
		zval *v = &args[i];
		ZVAL_DEREF(v);
		uint32_t mask = ZEND_TYPE_PURE_MASK(t);
		bool ok = false;
		switch (Z_TYPE_P(v)) {
		case IS_NULL: ok = mask & MAY_BE_NULL; break;
		case IS_FALSE: case IS_TRUE: ok = mask & MAY_BE_BOOL; break;
		case IS_LONG: ok = mask & (MAY_BE_LONG | MAY_BE_DOUBLE); break;
		case IS_DOUBLE: ok = mask & MAY_BE_DOUBLE; break;
		case IS_STRING: ok = mask & MAY_BE_STRING; break;
		case IS_ARRAY: ok = mask & MAY_BE_ARRAY; break;
		case IS_OBJECT:
			if (mask & MAY_BE_OBJECT) { ok = true; break; }
			{
				const zend_type *single;
				ZEND_TYPE_FOREACH(t, single) {
					if (ok || !ZEND_TYPE_HAS_NAME(*single)) continue;
					zend_class_entry *ce = zend_lookup_class_ex(ZEND_TYPE_NAME(*single), NULL, ZEND_FETCH_CLASS_NO_AUTOLOAD);
					if (ce && instanceof_function(Z_OBJCE_P(v), ce)) ok = true;
				} ZEND_TYPE_FOREACH_END();
			}
			break;
		default: break;
		}
		if (!ok && (mask & MAY_BE_CALLABLE) && zend_is_callable(v, 0, NULL)) ok = true;
		if (!ok) {
			zend_string *ts = zend_type_to_string(t);
			zend_argument_type_error(i + 1, "must be of type %s, %s given", ZSTR_VAL(ts), zend_zval_value_name(v));
			zend_string_release(ts);
			return false;
		}
	}
	return true;
}

/* the constructor of an operation class (ops_gen.h): its builder (fn.c) runs in the constructor's own call, on its arguments, so that PHP's
 * argument errors name the class ("Skein\MatMul::__construct(): Argument #2 ($b) ..."); before it, a required operand given as null or a
 * name becomes a hole (an Input of that name; null: the parameter's), and a setting's enum (Precision, Reduction) its value */
void ps_op_construct(INTERNAL_FUNCTION_PARAMETERS, size_t cls)
{
	const ps_op_class *c = &ps_op_classes[cls];
	uint32_t n = ZEND_NUM_ARGS();
	zval *args = ZEND_CALL_ARG(execute_data, 1), ret;

	if (ps_expr_from(Z_OBJ_P(ZEND_THIS))->e) { zend_throw_error(NULL, "This %s is already built", ZSTR_VAL(Z_OBJCE_P(ZEND_THIS)->name)); RETURN_THROWS(); }
	if (!op_args_typed(EX(func), args, n)) RETURN_THROWS();
	for (uint32_t i = 0; i < n; i++) {
		zval *v = &args[i];
		ZVAL_DEREF(v);
		if (i < 32 && (c->holes & (1u << i)) && (Z_TYPE_P(v) == IS_NULL || Z_TYPE_P(v) == IS_STRING)) {
			const char *nm = Z_TYPE_P(v) == IS_STRING ? Z_STRVAL_P(v) : ((const zend_internal_arg_info *)EX(func)->common.arg_info)[i].name;
			if (Z_TYPE_P(v) == IS_STRING && !ps_hole_name_ok(Z_STRVAL_P(v), Z_STRLEN_P(v), i + 1)) RETURN_THROWS();
			sk_expr *h = hole_node(nm, SK_DTYPE_UNKNOWN, -1, NULL);
			if (!h) RETURN_THROWS();
			zval_ptr_dtor(&args[i]);
			ZVAL_OBJ(&args[i], ps_expr_object(h));
			sk_expr_release(h);
		} else if (Z_TYPE_P(v) == IS_OBJECT && (Z_OBJCE_P(v)->ce_flags & ZEND_ACC_ENUM) && Z_OBJCE_P(v)->enum_backing_type != IS_UNDEF
			&& !strncmp(ZSTR_VAL(Z_OBJCE_P(v)->name), "Skein\\", 6)) {   /* (the settings' enums, Precision and Reduction: the builders take their values; a DType stays) */
			zval cv;
			ZVAL_COPY(&cv, zend_enum_fetch_case_value(Z_OBJ_P(v)));
			zval_ptr_dtor(&args[i]);
			ZVAL_COPY_VALUE(&args[i], &cv);
		}
	}
	ZVAL_UNDEF(&ret);
	c->build(execute_data, &ret);
	if (!EG(exception)) take_results(ZEND_THIS, c, &ret);
	zval_ptr_dtor(&ret);
}

/* Operation has no public constructor: its classes have theirs */
PHP_METHOD(Skein_Operation, __construct)
{
	ZEND_PARSE_PARAMETERS_NONE();
	zend_throw_error(NULL, "Skein\\Operation has no public constructor: each operation's class has one (new Skein\\MatMul($a, $b))");
}

/* the same operation with the same settings over other operands */
PHP_METHOD(Skein_Expression, withOperands)
{
	HashTable *ops;
	zval *z;
	uint32_t n, k = 0;
	sk_expr **v, *r = NULL;
	bool ok = true;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ARRAY_HT(ops) ZEND_PARSE_PARAMETERS_END();
	SELF_E();
	n = zend_hash_num_elements(ops);
	v = ecalloc(n ? n : 1, sizeof *v);
	ZEND_HASH_FOREACH_VAL(ops, z) {
		ps_operand o;
		if (!ps_operand_from_zval(z, 1, &o)) { ok = false; break; }
		if (o.e) v[k++] = o.e;
		else {
			sk_operand sv = ps_operand_value(&o);
			if (sk_expr_scalar(ps_ctx(), &sv, &v[k]) != SK_OK) { ps_throw(); ok = false; break; }
			k++;
		}
	} ZEND_HASH_FOREACH_END();
	if (ok && sk_expr_with_operands(e, v, k, &r) != SK_OK) { ps_throw(); ok = false; }
	for (uint32_t i = 0; i < k; i++) sk_expr_release(v[i]);
	efree(v);
	if (!ok) RETURN_THROWS();
	RETVAL_OBJ(ps_expr_object(r));
	sk_expr_release(r);
}


/* new Quantized($bytes, $format, $shape): the block-quantised leaf (fn.c's builder, in this call) */
ZEND_FUNCTION(Skein_quantized);
PHP_METHOD(Skein_Quantized, __construct)
{
	zval ret;

	if (ps_expr_from(Z_OBJ_P(ZEND_THIS))->e) { zend_throw_error(NULL, "This Skein\\Quantized is already built"); RETURN_THROWS(); }
	ZVAL_UNDEF(&ret);
	zif_Skein_quantized(execute_data, &ret);
	if (!EG(exception) && Z_TYPE(ret) == IS_OBJECT) adopt(ZEND_THIS, Z_OBJ(ret));
	zval_ptr_dtor(&ret);
}

/* ---- results ---- */

/* result k of the operation this object stands for (new reference; NULL after throwing) */
static sk_expr *result_of(ps_expr *x, uint32_t k)
{
	sk_expr *r;

	if (x->res && k < x->nres) { sk_expr_retain(x->res[k]); return x->res[k]; }
	if (sk_expr_result(x->e, k, &r) != SK_OK) { ps_throw(); return NULL; }
	return r;
}

/* the object of result k (a new reference in rv); one made here shares what self knows: the results and the caller's keys */
static bool result_zval(zend_object *self, uint32_t k, zval *rv)
{
	ps_expr *x = ps_expr_from(self), *y;
	sk_expr *r = result_of(x, k);
	zend_object *o;

	if (!r) return false;
	o = ps_expr_object(r);
	sk_expr_release(r);
	y = ps_expr_from(o);
	if (o != self && x->res && !y->res) {
		y->res = safe_emalloc(x->nres, sizeof *y->res, 0);
		for (uint32_t i = 0; i < x->nres; i++) { y->res[i] = x->res[i]; sk_expr_retain(y->res[i]); }
		y->nres = x->nres;
	}
	if (o != self && x->layout && !y->layout) y->layout = zend_array_dup(x->layout);
	ZVAL_OBJ(rv, o);
	return true;
}

/* results lo .. hi - 1 as a list, or keyed by the operation table's output names (camelCase) */
static bool results_array(zend_object *self, uint32_t lo, uint32_t hi, const char *const *names, zval *rv)
{
	array_init_size(rv, hi - lo);
	for (uint32_t k = lo; k < hi; k++) {
		zval z;
		if (!result_zval(self, k, &z)) { zval_ptr_dtor(rv); ZVAL_UNDEF(rv); return false; }
		if (!names) { add_next_index_zval(rv, &z); continue; }
		char camel[64];
		size_t j = 0;
		for (const char *p = names[k]; *p && j + 1 < sizeof camel; p++) {
			if (*p == '_' && p[1]) { camel[j++] = (char)toupper((unsigned char)*++p); continue; }
			camel[j++] = *p;
		}
		camel[j] = 0;
		add_assoc_zval(rv, camel, &z);
	}
	return true;
}

/* the result properties: $results (every operation's), the named results of an operation of several (->kCache), control flow's groups
 * (->carries, ->values; Cond's and CustomVjp's $results): a get hook named "$<property>::get" */
static ZEND_NAMED_FUNCTION(hook_results)
{
	ZEND_PARSE_PARAMETERS_NONE();
	SELF_E();
	zend_object *self = Z_OBJ_P(ZEND_THIS);
	ps_expr *x = ps_expr_from(self);
	const char *fname = ZSTR_VAL(EX(func)->common.function_name) + 1;
	size_t len = strcspn(fname, ":");
	sk_expr *on = op_node(e);
	int op = op_index(on);
	const ps_op_class *c = op >= 0 ? op_row[op] : NULL;
	size_t n = 1;
	zval *grp;

	sk_expr_results(e, &n);
	if (x->layout && (grp = zend_hash_str_find(x->layout, fname, len))) {   /* (control flow made by its class: the caller's keys) */
		zend_string *k;
		zend_ulong i;
		zval *idx;
		array_init(return_value);
		ZEND_HASH_FOREACH_KEY_VAL(Z_ARRVAL_P(grp), i, k, idx) {
			zval z;
			if (!result_zval(self, (uint32_t)Z_LVAL_P(idx), &z)) RETURN_THROWS();
			if (k) zend_hash_update(Z_ARRVAL_P(return_value), k, &z); else zend_hash_index_update(Z_ARRVAL_P(return_value), i, &z);
		} ZEND_HASH_FOREACH_END();
		return;
	}
	if (c && c->groups) {   /* (a node Skein made: by position; a Scan's carries are its first ncarry results) */
		for (int g = 0; c->groups[g]; g++) {
			if (strlen(c->groups[g]) != len || memcmp(c->groups[g], fname, len)) continue;
			uint32_t lo = 0, hi = (uint32_t)n;
			if (op == PS_OP_Scan) {
				const sk_attr *a = attr(on, "ncarry");
				uint32_t nc = a ? (uint32_t)a->u.i : 0;
				if (g == 0) hi = nc < hi ? nc : hi; else lo = nc < hi ? nc : hi;
			}
			if (!results_array(self, lo, hi, NULL, return_value)) RETURN_THROWS();
			return;
		}
	}
	if (len == 7 && !memcmp(fname, "results", 7)) {
		const sk_op_schema *sc = NULL;
		sk_expr_info info;
		sk_expr_get_info(on, &info);
		if (sk_op_describe(ps_ctx(), info.op, &sc) != SK_OK || !sc || sc->noutputs != n) sc = NULL;
		if (!results_array(self, 0, (uint32_t)n, sc ? sc->output_names : NULL, return_value)) RETURN_THROWS();
		return;
	}
	if (c && c->results) for (uint32_t k = 0; c->results[k]; k++) {
		if (strlen(c->results[k]) == len && !memcmp(c->results[k], fname, len)) {
			if (k >= n) { zend_throw_error(NULL, "This %s has no result %s", ZSTR_VAL(self->ce->name), c->results[k]); RETURN_THROWS(); }
			if (!result_zval(self, k, return_value)) RETURN_THROWS();
			return;
		}
	}
	zend_throw_error(NULL, "This %s has no result %.*s", ZSTR_VAL(self->ce->name), (int)len, fname);
}

/* ---- Transpose, Squeeze, Unsqueeze: movements built of a Permute or a Reshape ---- */

/* the dimensions of x: ints and 0-d Expressions (symbolic), copied into dims; -1 after throwing */
static int operand_dims(zval *x, zval *dims)
{
	zval sh;
	uint32_t n;
	const zval *d;

	zend_call_method_with_0_params(Z_OBJ_P(x), Z_OBJCE_P(x), NULL, "getshape", &sh);
	if (EG(exception)) { zval_ptr_dtor(&sh); return -1; }
	d = buffers_shape_dims(Z_OBJ(sh), &n);
	if (n > SK_MAX_NDIM) { zval_ptr_dtor(&sh); ps_too_many_dims((int)n); return -1; }
	for (uint32_t i = 0; i < n; i++) ZVAL_COPY(&dims[i], &d[i]);
	zval_ptr_dtor(&sh);
	return (int)n;
}

static void dims_free(zval *dims, int n) { for (int i = 0; i < n; i++) zval_ptr_dtor(&dims[i]); }

/* this becomes new <op's class>(x, list) */
static void build_into(zval *this_, int op, zval *x, zval *list)
{
	zval r;

	object_init_ex(&r, op_ce[op]);
	zend_call_known_instance_method_with_2_params(op_ce[op]->constructor, Z_OBJ(r), NULL, x, list);
	if (!EG(exception)) adopt(this_, Z_OBJ(r));
	zval_ptr_dtor(&r);
}

static bool axis_in(zend_long *a, int n, uint32_t argno)
{
	if (*a < -n || *a >= n) { zend_argument_value_error(argno, "axis " ZEND_LONG_FMT " is out of bounds for %d axes", *a, n); return false; }
	if (*a < 0) *a += n;
	return true;
}

PHP_METHOD(Skein_Transpose, __construct)
{
	zval *x, dims[SK_MAX_NDIM], axes;
	zend_long d0 = -2, d1 = -1;
	int n;

	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_OBJECT_OF_CLASS(x, buffers_get_class(BUFFERS_CE_TENSOR_AGGREGATE)) Z_PARAM_OPTIONAL Z_PARAM_LONG(d0) Z_PARAM_LONG(d1) ZEND_PARSE_PARAMETERS_END();
	if ((n = operand_dims(x, dims)) < 0) RETURN_THROWS();
	dims_free(dims, n);
	if (!axis_in(&d0, n, 2) || !axis_in(&d1, n, 3)) RETURN_THROWS();
	array_init_size(&axes, (uint32_t)n);
	for (int i = 0; i < n; i++) add_next_index_long(&axes, i == d0 ? d1 : i == d1 ? d0 : i);
	build_into(ZEND_THIS, PS_OP_Permute, x, &axes);
	zval_ptr_dtor(&axes);
}

PHP_METHOD(Skein_Squeeze, __construct)
{
	zval *x, dims[SK_MAX_NDIM], shape;
	zend_long axis;
	int n;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_OBJECT_OF_CLASS(x, buffers_get_class(BUFFERS_CE_TENSOR_AGGREGATE)) Z_PARAM_LONG(axis) ZEND_PARSE_PARAMETERS_END();
	if ((n = operand_dims(x, dims)) < 0) RETURN_THROWS();
	if (!axis_in(&axis, n, 2)) { dims_free(dims, n); RETURN_THROWS(); }
	if (Z_TYPE(dims[axis]) != IS_LONG || Z_LVAL(dims[axis]) != 1) {
		if (Z_TYPE(dims[axis]) == IS_LONG) zend_argument_value_error(2, "axis " ZEND_LONG_FMT " has length " ZEND_LONG_FMT ", not 1", axis, Z_LVAL(dims[axis]));
		else zend_argument_value_error(2, "axis " ZEND_LONG_FMT " has a length that is not known before computing; squeeze an axis of length 1", axis);
		dims_free(dims, n);
		RETURN_THROWS();
	}
	array_init_size(&shape, (uint32_t)n);
	for (int i = 0; i < n; i++) { if (i != axis) { Z_TRY_ADDREF(dims[i]); add_next_index_zval(&shape, &dims[i]); } }
	dims_free(dims, n);
	build_into(ZEND_THIS, PS_OP_Reshape, x, &shape);
	zval_ptr_dtor(&shape);
}

PHP_METHOD(Skein_Unsqueeze, __construct)
{
	zval *x, dims[SK_MAX_NDIM], shape;
	zend_long axis;
	int n;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_OBJECT_OF_CLASS(x, buffers_get_class(BUFFERS_CE_TENSOR_AGGREGATE)) Z_PARAM_LONG(axis) ZEND_PARSE_PARAMETERS_END();
	if ((n = operand_dims(x, dims)) < 0) RETURN_THROWS();
	if (n == SK_MAX_NDIM) { dims_free(dims, n); ps_too_many_dims(n + 1); RETURN_THROWS(); }
	if (!axis_in(&axis, n + 1, 2)) { dims_free(dims, n); RETURN_THROWS(); }
	array_init_size(&shape, (uint32_t)n + 1);
	for (int i = 0; i <= n; i++) {
		if (i == axis) add_next_index_long(&shape, 1);
		if (i < n) { Z_TRY_ADDREF(dims[i]); add_next_index_zval(&shape, &dims[i]); }
	}
	dims_free(dims, n);
	build_into(ZEND_THIS, PS_OP_Reshape, x, &shape);
	zval_ptr_dtor(&shape);
}

/* ---- Skein\Tensor ---- */

/* new Skein\Tensor($value): fixed numbers, a snapshot of $value (ps_tensor_leaf()) */
PHP_METHOD(Skein_Tensor, __construct)
{
	zend_object *t;
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR)) ZEND_PARSE_PARAMETERS_END();
	if (x->e) { zend_throw_error(NULL, "This Skein\\Tensor is already built"); RETURN_THROWS(); }
	sk_expr *e = ps_tensor_leaf(t);
	if (!e) RETURN_THROWS();
	x->e = e;
	sk_expr_set_binding_data(e, Z_OBJ_P(ZEND_THIS));
}

/* ---- Callback ---- */

PHP_METHOD(Skein_Callback, __construct)
{
	zval *fn, *grad = NULL;
	zend_object *dt = NULL;
	HashTable *shape = NULL;
	sk_dim dims[SK_MAX_NDIM];
	int ndim = -1;

	ZEND_PARSE_PARAMETERS_START(1, 4)
		Z_PARAM_OBJECT_OF_CLASS(fn, zend_ce_closure)
		Z_PARAM_OPTIONAL
		Z_PARAM_OBJECT_OF_CLASS_OR_NULL(grad, zend_ce_closure)
		Z_PARAM_OBJ_OF_CLASS_OR_NULL(dt, buffers_get_class(BUFFERS_CE_DTYPE))
		Z_PARAM_ARRAY_HT_OR_NULL(shape)
	ZEND_PARSE_PARAMETERS_END();
	if (ps_expr_from(Z_OBJ_P(ZEND_THIS))->e) { zend_throw_error(NULL, "This Callback is already built"); RETURN_THROWS(); }
	if (grad) { zend_argument_value_error(2, "is not yet supported: gradients stop at a callback (round 58)"); RETURN_THROWS(); }
	memset(dims, 0, sizeof dims);
	if (shape) {
		zval *v;
		ndim = 0;
		ZEND_HASH_FOREACH_VAL(shape, v) {
			ZVAL_DEREF(v);
			if (ndim == SK_MAX_NDIM) { zend_argument_value_error(4, "must have at most %d dimensions: Skein supports up to %d dimensions; reshape first", SK_MAX_NDIM, SK_MAX_NDIM); RETURN_THROWS(); }
			if (Z_TYPE_P(v) == IS_NULL) dims[ndim++].value = -1;
			else if (Z_TYPE_P(v) == IS_LONG && Z_LVAL_P(v) >= 0) dims[ndim++].value = Z_LVAL_P(v);
			else { zend_argument_value_error(4, "must contain non-negative ints and nulls"); RETURN_THROWS(); }
		} ZEND_HASH_FOREACH_END();
	}
	const zend_function *ff = zend_get_closure_method_def(Z_OBJ_P(fn));
	if (!ff->common.num_args && !(ff->common.fn_flags & ZEND_ACC_VARIADIC) && (!dt || ndim < 0)) {   /* (never called to learn them: nothing runs at build) */
		zend_value_error("A Callback without parameters needs its result's dtype: and shape: declared (or start a chain with the Closure: a data source, whose type is learned at compute)");
		RETURN_THROWS();
	}
	sk_expr *e = callback_of_closure(fn, dt ? buffers_dtype_from_object(dt) : -1, ndim, dims);
	if (!e) RETURN_THROWS();
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
	x->e = e;
	keep_operands(x, e);
	sk_expr_set_binding_data(e, Z_OBJ_P(ZEND_THIS));
}

/* its numbers: compute() with nothing given; an Expression with open holes (Inputs that are not Parameters) says which */
PHP_METHOD(Skein_Expression, getTensor)
{
	ZEND_PARSE_PARAMETERS_NONE();
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
	if (!self_expr(ZEND_THIS)) RETURN_THROWS();
	if (op_index(x->e) == PS_OP_Tensor) {   /* fixed numbers: what it holds, without computing */
		sk_expr_info ti;
		sk_expr_get_info(x->e, &ti);
		if (!SK_DTYPE_IS_QUANT(ti.dtype)) {
			zend_object *t = ps_leaf_tensor_read_only(x->e);
			if (!t) RETURN_THROWS();
			RETURN_OBJ(t);
		}
	}
	if (!x->g) {
		sk_named_expr out = { "result", x->e };
		if (sk_graph_create(ps_ctx(), &out, 1, NULL, 0, &x->g) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	}
	const sk_named_expr *ins;
	size_t n;
	smart_str open = {0};
	sk_graph_inputs(x->g, &ins, &n);
	for (size_t i = 0; i < n; i++) {
		if (ps_is_parameter(sk_expr_binding_data(ins[i].expr)) || ps_source_input(ins[i].name) || ps_defaulted_input(sk_expr_binding_data(ins[i].expr))) continue;
		if (open.s) smart_str_appends(&open, ", ");
		if (ps_unnamed_input(ins[i].name)) smart_str_appends(&open, "an unnamed Input: give the Input a name");
		else { smart_str_appendc(&open, '\''); smart_str_appends(&open, ins[i].name); smart_str_appendc(&open, '\''); }
	}
	if (open.s) {
		smart_str_0(&open);
		zend_value_error("getTensor(): the Expression has open holes (%s): fill them with compute([...]) or withInputs([...])", ZSTR_VAL(open.s));
		smart_str_free(&open);
		RETURN_THROWS();
	}
	ps_compute_expr(Z_OBJ_P(ZEND_THIS), NULL, NULL, return_value);
}

/* the dims of a declared shape (argument argno): ints, nulls (unknown) and names of symbolic dimensions; -1 after throwing */
static int declared_shape(HashTable *shape, sk_dim *dims, uint32_t argno)
{
	zval *v;
	int ndim = 0;
	ZEND_HASH_FOREACH_VAL(shape, v) {
		ZVAL_DEREF(v);
		if (ndim == SK_MAX_NDIM) { zend_argument_value_error(argno, "must have at most %d dimensions: Skein supports up to %d dimensions; reshape first", SK_MAX_NDIM, SK_MAX_NDIM); return -1; }
		if (Z_TYPE_P(v) == IS_NULL) dims[ndim++].value = -1;
		else if (Z_TYPE_P(v) == IS_LONG && Z_LVAL_P(v) >= 0) dims[ndim++].value = Z_LVAL_P(v);
		else if (Z_TYPE_P(v) == IS_STRING && Z_STRLEN_P(v)) { dims[ndim].name = Z_STRVAL_P(v); dims[ndim++].value = -1; }
		else { zend_argument_value_error(argno, "must contain non-negative ints, nulls and names (strings) of symbolic dimensions"); return -1; }
	} ZEND_HASH_FOREACH_END();
	return ndim;
}

/* new Parameter($numbers, name: 'weight', trainable: true): numbers training may change. Its name is optional: the model's property path
 * names it (skein-std's parameters(): conv1.weight), name: overrides that */
PHP_METHOD(Skein_Parameter, __construct)
{
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
	zend_string *name = NULL;
	zend_object *value;
	bool trainable = true;
	buffers_tensor_info ti;
	sk_dim dims[SK_MAX_NDIM];
	sk_expr *e;
	char unique[96];

	ZEND_PARSE_PARAMETERS_START(1, 3)
		Z_PARAM_OBJ_OF_CLASS(value, buffers_get_class(BUFFERS_CE_TENSOR))
		Z_PARAM_OPTIONAL
		Z_PARAM_STR_OR_NULL(name)
		Z_PARAM_BOOL(trainable)
	ZEND_PARSE_PARAMETERS_END();
	if (x->e) { zend_throw_error(NULL, "Parameter is already constructed"); RETURN_THROWS(); }
	if (name && ZSTR_LEN(name) == 0) { zend_argument_value_error(2, "must be a name or null, not empty"); RETURN_THROWS(); }
	if (buffers_tensor_get_info(value, &ti) != SUCCESS) RETURN_THROWS();
	if (ti.ndim > SK_MAX_NDIM) { ps_too_many_dims(ti.ndim); RETURN_THROWS(); }   /* (regression: ext-buffers' tensors of up to 16 axes overran dims) */
	memset(dims, 0, sizeof dims);
	for (int i = 0; i < ti.ndim; i++) dims[i].value = ti.shape[i];
	snprintf(unique, sizeof unique, "%.64s#%u", name ? ZSTR_VAL(name) : "parameter", ++param_serial);   /* (the node's name: unique; the Parameter's is pname) */
	if (sk_input(ps_ctx(), unique, (sk_dtype)ti.dtype, ti.ndim, dims, &e) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	x->e = e;
	x->pname = name ? zend_string_copy(name) : NULL;
	sk_expr_set_binding_data(e, Z_OBJ_P(ZEND_THIS));
	zval z;
	if (!ti.writable) {   /* (round 94) read-only numbers (a mapped checkpoint's tensors): a copy, as training writes them in place */
		zend_call_method_with_0_params(value, value->ce, NULL, "copy", &z);
		if (EG(exception)) { zval_ptr_dtor(&z); RETURN_THROWS(); }
	} else ZVAL_OBJ_COPY(&z, value);
	zend_update_property_ex(ps_ce_parameter, Z_OBJ_P(ZEND_THIS), ZSTR_KNOWN(ZEND_STR_VALUE), &z);
	zval_ptr_dtor(&z);
	ZVAL_BOOL(&z, trainable);
	zend_update_property(ps_ce_parameter, Z_OBJ_P(ZEND_THIS), "trainable", 9, &z);
}

/* $p->assign($numbers): new numbers of the same shape (a loaded file, starting values); the dtype converts to the Parameter's */
PHP_METHOD(Skein_Parameter, assign)
{
	zend_object *t;
	buffers_tensor_info have, want;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR))
	ZEND_PARSE_PARAMETERS_END();
	zval *cur = ps_parameter_value(Z_OBJ_P(ZEND_THIS));
	if (Z_TYPE_P(cur) != IS_OBJECT) { zend_throw_error(NULL, "This Parameter has no numbers"); RETURN_THROWS(); }
	if (buffers_tensor_get_info(t, &have) != SUCCESS || buffers_tensor_get_info(Z_OBJ_P(cur), &want) != SUCCESS) RETURN_THROWS();
	if (have.ndim > SK_MAX_NDIM) { ps_too_many_dims(have.ndim); RETURN_THROWS(); }
	bool same = have.ndim == want.ndim;
	for (int i = 0; same && i < have.ndim; i++) same = have.shape[i] == want.shape[i];
	if (!same) {
		smart_str m = {0};
		for (int k = 0; k < 2; k++) {
			const buffers_tensor_info *q = k ? &have : &want;
			smart_str_appends(&m, k ? "], given [" : "[");
			for (int i = 0; i < q->ndim; i++) smart_str_append_printf(&m, i ? ", %lld" : "%lld", (long long)q->shape[i]);
		}
		smart_str_appendc(&m, ']');
		smart_str_0(&m);
		ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
		zend_argument_value_error(1, "must have the Parameter%s%s%s's shape %s", x->pname ? " '" : "", x->pname ? ZSTR_VAL(x->pname) : "", x->pname ? "'" : "", ZSTR_VAL(m.s));
		smart_str_free(&m);
		RETURN_THROWS();
	}
	zval z;
	if (have.dtype != want.dtype) {
		zval dt;
		ZVAL_UNDEF(&z);
		buffers_dtype_to_zval(want.dtype, &dt);
		zend_call_method_with_1_params(t, t->ce, NULL, "convert", &z, &dt);
		zval_ptr_dtor(&dt);
		if (EG(exception)) { zval_ptr_dtor(&z); RETURN_THROWS(); }
	} else if (!have.writable) {   /* (read-only numbers: a copy, as in the constructor) */
		zend_call_method_with_0_params(t, t->ce, NULL, "copy", &z);
		if (EG(exception)) { zval_ptr_dtor(&z); RETURN_THROWS(); }
	} else ZVAL_OBJ_COPY(&z, t);
	zend_update_property_ex(ps_ce_parameter, Z_OBJ_P(ZEND_THIS), ZSTR_KNOWN(ZEND_STR_VALUE), &z);
	zval_ptr_dtor(&z);
}

/* new Input(): a hole. Named, or unnamed (filled by a chain or withInputs() by object; one still open at compute is an error) */
PHP_METHOD(Skein_Input, __construct)
{
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
	zend_string *name = NULL;
	zend_object *dt = NULL;
	HashTable *shape = NULL;
	zval *dflt = NULL;
	int ndim = -1;
	sk_dim dims[SK_MAX_NDIM];
	sk_expr *e;

	ZEND_PARSE_PARAMETERS_START(0, 4)
		Z_PARAM_OPTIONAL
		Z_PARAM_STR_OR_NULL(name)
		Z_PARAM_OBJ_OF_CLASS_OR_NULL(dt, buffers_get_class(BUFFERS_CE_DTYPE))
		Z_PARAM_ARRAY_HT_OR_NULL(shape)
		Z_PARAM_ZVAL(dflt)
	ZEND_PARSE_PARAMETERS_END();
	if (dflt && Z_TYPE_P(dflt) != IS_NULL && Z_TYPE_P(dflt) != IS_TRUE && Z_TYPE_P(dflt) != IS_FALSE && Z_TYPE_P(dflt) != IS_LONG && Z_TYPE_P(dflt) != IS_DOUBLE
		&& !(Z_TYPE_P(dflt) == IS_OBJECT && buffers_is_tensor(Z_OBJ_P(dflt)))) {
		zend_argument_type_error(4, "must be a Buffers\\Tensor, a bool, an int, a float or null, %s given", zend_zval_value_name(dflt));
		RETURN_THROWS();
	}
	if (x->e) { zend_throw_error(NULL, "Input is already constructed"); RETURN_THROWS(); }
	if (dflt && Z_TYPE_P(dflt) == IS_OBJECT) {   /* (its default is checked now, as an operand is) */
		buffers_tensor_info ti;
		if (buffers_tensor_get_info(Z_OBJ_P(dflt), &ti) != SUCCESS) RETURN_THROWS();
		if (ti.ndim > SK_MAX_NDIM) { ps_too_many_dims(ti.ndim); RETURN_THROWS(); }
	}
	if (name && !ps_hole_name_ok(ZSTR_VAL(name), ZSTR_LEN(name), 1)) RETURN_THROWS();
	memset(dims, 0, sizeof dims);
	if (shape && (ndim = declared_shape(shape, dims, 3)) < 0) RETURN_THROWS();
	if (!(e = hole_node(name ? ZSTR_VAL(name) : NULL, dt ? (sk_dtype)buffers_dtype_from_object(dt) : SK_DTYPE_UNKNOWN, ndim, dims))) RETURN_THROWS();
	x->e = e;
	sk_expr_set_binding_data(e, Z_OBJ_P(ZEND_THIS));
	if (dflt && Z_TYPE_P(dflt) != IS_NULL) ZVAL_COPY(&x->dflt, dflt);
}

/* Operation is sealed: a class of userland that extends it is refused when it is made (its own constructor would bypass Operation's) */
static zend_function *expr_get_constructor(zend_object *o)
{
	if (o->ce->type == ZEND_USER_CLASS && instanceof_function(o->ce, ps_ce_operation)) {
		zend_throw_error(NULL, "Skein\\Operation is sealed: %s cannot extend it (an operation is one node of Skein's; extend Skein\\Expression to build your own)", ZSTR_VAL(o->ce->name));
		return NULL;
	}
	return zend_std_get_constructor(o);
}

#if PHP_VERSION_ID < 80400
/* PHP 8.3 has no property hooks: ext-buffers serves Expression's virtual properties through internal __get, __set, __isset and __unset
 * methods on the class. A user's subclass that defines its own (a layer with magic properties) would replace them, and $layer->shape would
 * reach the user's __get. So these handlers answer Expression's own properties first, through Expression's (ext-buffers') magic methods,
 * and pass every other name to the standard handlers (and so to the user's magic methods). A user's class can extend only Expression
 * (Operation is sealed, the other classes final), so Expression's properties are all a user's object has. */
static const char *const expr_own_props[] = { "op", "operands", "attributes", "name", "dtype", "shape", "ndim" };

static bool expr_own_prop(zend_object *o, zend_string *name)
{
	if (o->ce->type != ZEND_USER_CLASS) return false;   /* (an internal class's magic methods are ext-buffers' own) */
	for (size_t i = 0; i < sizeof expr_own_props / sizeof *expr_own_props; i++)
		if (zend_string_equals_cstr(name, expr_own_props[i], strlen(expr_own_props[i]))) return true;
	return false;
}

static zval *expr_read_property(zend_object *o, zend_string *name, int type, void **cache_slot, zval *rv)
{
	if (!expr_own_prop(o, name)) return zend_std_read_property(o, name, type, cache_slot, rv);
	zval zn;
	ZVAL_STR(&zn, name);
	ZVAL_UNDEF(rv);
	zend_call_known_instance_method_with_1_params(ps_ce_expression->__get, o, rv, &zn);
	if (Z_ISUNDEF_P(rv)) ZVAL_NULL(rv);
	return rv;
}

static zval *expr_write_property(zend_object *o, zend_string *name, zval *value, void **cache_slot)
{
	if (!expr_own_prop(o, name)) return zend_std_write_property(o, name, value, cache_slot);
	zend_throw_error(NULL, "Property %s::$%s is read-only", ZSTR_VAL(o->ce->name), ZSTR_VAL(name));
	return &EG(error_zval);
}

static int expr_has_property(zend_object *o, zend_string *name, int check_empty, void **cache_slot)
{
	if (!expr_own_prop(o, name)) return zend_std_has_property(o, name, check_empty, cache_slot);
	zval zn, rv;
	ZVAL_STR(&zn, name);
	ZVAL_UNDEF(&rv);
	zend_call_known_instance_method_with_1_params(ps_ce_expression->__isset, o, &rv, &zn);
	int r = zend_is_true(&rv);
	zval_ptr_dtor(&rv);
	if (r && check_empty == ZEND_PROPERTY_NOT_EMPTY) {   /* (empty(): the value's truth) */
		ZVAL_UNDEF(&rv);
		zend_call_known_instance_method_with_1_params(ps_ce_expression->__get, o, &rv, &zn);
		r = zend_is_true(&rv);
		zval_ptr_dtor(&rv);
	}
	return r;
}

static void expr_unset_property(zend_object *o, zend_string *name, void **cache_slot)
{
	if (!expr_own_prop(o, name)) { zend_std_unset_property(o, name, cache_slot); return; }
	zend_throw_error(NULL, "Cannot unset property %s::$%s", ZSTR_VAL(o->ce->name), ZSTR_VAL(name));
}

static zval *expr_get_property_ptr_ptr(zend_object *o, zend_string *name, int type, void **cache_slot)
{
	if (expr_own_prop(o, name)) return NULL;   /* (no slot: read and write go through the handlers above) */
	return zend_std_get_property_ptr_ptr(o, name, type, cache_slot);
}
#endif

#include "ops_gen.h"

/* ---- registration ---- */

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(ai_hook_op, 0, 0, Skein\\Op, 0)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(ai_hook_array, 0, 0, IS_ARRAY, 0)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(ai_hook_name, 0, 0, IS_STRING, 1)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(ai_hook_expr, 0, 0, Skein\\Expression, 0)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(ai_hook_dtype, 0, 0, Buffers\\DType, 1)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(ai_hook_shape, 0, 0, Buffers\\Shape, 0)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(ai_hook_ndim, 0, 0, IS_LONG, 0)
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
		{ "dtype", class_type("Buffers\\DType", true), hook_dtype, ai_hook_dtype },
		{ "shape", class_type("Buffers\\Shape", false), hook_shape, ai_hook_shape },
		{ "ndim", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_LONG), hook_ndim, ai_hook_ndim },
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
	expr_handlers.do_operation = expr_do_operation;
	expr_handlers.get_debug_info = expr_get_debug_info;
	expr_handlers.get_gc = expr_get_gc;
	expr_handlers.get_constructor = expr_get_constructor;
#if PHP_VERSION_ID < 80400
	expr_handlers.read_property = expr_read_property;
	expr_handlers.write_property = expr_write_property;
	expr_handlers.has_property = expr_has_property;
	expr_handlers.unset_property = expr_unset_property;
	expr_handlers.get_property_ptr_ptr = expr_get_property_ptr_ptr;
#endif

	INIT_CLASS_ENTRY(ce, "Skein\\Expression", class_Skein_Expression_methods);
	ps_ce_expression = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_expression->ce_flags |= ZEND_ACC_EXPLICIT_ABSTRACT_CLASS | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_expression->create_object = expr_create;
	ps_ce_expression->get_iterator = ps_not_iterable;
	buffers_declare_virtual_props(ps_ce_expression, props, 7);
	zend_class_implements(ps_ce_expression, 3, buffers_get_class(BUFFERS_CE_TENSOR_AGGREGATE), zend_ce_arrayaccess, php_json_serializable_ce);

	INIT_CLASS_ENTRY(ce, "Skein\\Operation", class_Skein_Operation_methods);
	ps_ce_operation = zend_register_internal_class_ex(&ce, ps_ce_expression);
	ps_ce_operation->ce_flags |= ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;   /* (sealed: expr_get_constructor refuses a class of userland) */
	ps_ce_operation->create_object = expr_create;
	{
		const buffers_virtual_prop rp = { "results", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY), hook_results, ai_hook_array };
		buffers_declare_virtual_props(ps_ce_operation, &rp, 1);
	}
	for (size_t i = 0; i < ps_nop_enums; i++) {
		zend_class_entry *en = zend_register_internal_enum(ps_op_enums[i].name, IS_STRING, NULL);
		for (int c = 0; ps_op_enums[i].cases[c]; c++) {
			ZVAL_STR(&v, zend_string_init_interned(ps_op_enums[i].values[c], strlen(ps_op_enums[i].values[c]), 1));
			zend_enum_add_case_cstr(en, ps_op_enums[i].cases[c], &v);
		}
	}
	for (size_t i = 0; i < ps_nop_classes; i++) {
		zend_class_entry oc;
		INIT_CLASS_ENTRY_EX(oc, ps_op_classes[i].cls, strlen(ps_op_classes[i].cls), ps_op_classes[i].methods);
		zend_class_entry *c = zend_register_internal_class_ex(&oc, ps_ce_operation);
		c->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
		c->create_object = expr_create;
		op_ce[ps_op_classes[i].op] = c;
		op_row[ps_op_classes[i].op] = &ps_op_classes[i];
		/* the results of an operation of several, by name (->y, ->kCache, ->vCache), and control flow's groups (->carries, ->values; $results
		 * is Operation's) */
		for (int k = 0; ps_op_classes[i].results && ps_op_classes[i].results[k]; k++) {
			buffers_virtual_prop rp = { ps_op_classes[i].results[k], class_type("Skein\\Expression", false), hook_results, ai_hook_expr };
			buffers_declare_virtual_props(c, &rp, 1);
		}
		for (int k = 0; ps_op_classes[i].groups && ps_op_classes[i].groups[k]; k++) {
			if (!strcmp(ps_op_classes[i].groups[k], "results")) continue;
			buffers_virtual_prop rp = { ps_op_classes[i].groups[k], (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY), hook_results, ai_hook_array };
			buffers_declare_virtual_props(c, &rp, 1);
		}
	}

	INIT_CLASS_ENTRY(ce, "Skein\\Quantized", class_Skein_Quantized_methods);
	ps_ce_quantized = zend_register_internal_class_ex(&ce, ps_ce_expression);
	ps_ce_quantized->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_quantized->create_object = expr_create;

	INIT_CLASS_ENTRY(ce, "Skein\\Tensor", class_Skein_Tensor_methods);
	ps_ce_tensor = zend_register_internal_class_ex(&ce, ps_ce_expression);
	ps_ce_tensor->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_tensor->create_object = expr_create;
	op_ce[PS_OP_Tensor] = ps_ce_tensor;

	{
		const char *names[3] = { "Skein\\Transpose", "Skein\\Squeeze", "Skein\\Unsqueeze" };
		const zend_function_entry *methods[3] = { class_Skein_Transpose_methods, class_Skein_Squeeze_methods, class_Skein_Unsqueeze_methods };
		for (int i = 0; i < 3; i++) {
			zend_class_entry mc, *c;
			INIT_CLASS_ENTRY_EX(mc, names[i], strlen(names[i]), methods[i]);
			c = zend_register_internal_class_ex(&mc, ps_ce_expression);
			c->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
			c->create_object = expr_create;
		}
	}

	INIT_CLASS_ENTRY(ce, "Skein\\Input", class_Skein_Input_methods);
	ps_ce_input = zend_register_internal_class_ex(&ce, ps_ce_expression);
	ps_ce_input->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_input->create_object = expr_create;

	INIT_CLASS_ENTRY(ce, "Skein\\Callback", class_Skein_Callback_methods);
	ps_ce_callback = zend_register_internal_class_ex(&ce, ps_ce_expression);
	ps_ce_callback->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_callback->create_object = expr_create;
	op_ce[PS_OP_Callback] = ps_ce_callback;

	INIT_CLASS_ENTRY(ce, "Skein\\Parameter", class_Skein_Parameter_methods);
	ps_ce_parameter = zend_register_internal_class_ex(&ce, ps_ce_expression);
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
