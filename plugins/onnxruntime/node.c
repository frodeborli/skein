/* ONNX element types, and ONNX operators as external nodes (the attributes onnx_node, onnx_op, ... that the importer gives them): what the
 * backend reads of them. Writing them into a model is libskein's writer (core/src/onnxw). */
#include "bo.h"

const sk_attr *bo_attr(const sk_step *s, const char *name)
{
	for (uint32_t i = 0; i < s->nattrs; i++) if (!strcmp(s->attrs[i].name, name)) return &s->attrs[i];
	return NULL;
}

int64_t bo_attr_int(const sk_step *s, const char *name, int64_t def)
{
	const sk_attr *a = bo_attr(s, name);

	if (!a) return def;
	switch (a->kind) {
	case SK_ATTR_INT: return a->u.i;
	case SK_ATTR_BOOL: return a->u.b;
	case SK_ATTR_FLOAT: return (int64_t)a->u.f;
	default: return def;
	}
}

double bo_attr_dbl(const sk_step *s, const char *name, double def)
{
	const sk_attr *a = bo_attr(s, name);

	if (!a) return def;
	switch (a->kind) {
	case SK_ATTR_FLOAT: return a->u.f;
	case SK_ATTR_INT: return (double)a->u.i;
	default: return def;
	}
}

bool bo_node_of(const sk_step *s, bo_node *n)
{
	const sk_attr *raw, *op, *dom, *pres;

	if (!s || s->op != SKOP_EXTERNAL || !(raw = bo_attr(s, "onnx_node")) || raw->kind != SK_ATTR_BYTES) return false;
	op = bo_attr(s, "onnx_op");
	dom = bo_attr(s, "onnx_domain");
	pres = bo_attr(s, "onnx_present");
	memset(n, 0, sizeof *n);
	n->raw = raw->u.bytes.data;
	n->rawlen = raw->u.bytes.size;
	n->op = op && op->kind == SK_ATTR_STRING ? op->u.s : "";
	n->domain = dom && dom->kind == SK_ATTR_STRING ? dom->u.s : "";
	n->opset = bo_attr_int(s, "onnx_opset", 0);
	if (pres && pres->kind == SK_ATTR_INTS) { n->present = pres->u.ints.data; n->nin = (uint32_t)pres->u.ints.count; }
	n->nout = (uint32_t)bo_attr_int(s, "onnx_noutputs", 0);
	return true;
}

/* ONNX element types (TensorProto.DataType) */
int bo_onnx_type(int dt)
{
	switch (dt) {
	case SK_BOOL: return 9;
	case SK_INT8: return 3; case SK_INT16: return 5; case SK_INT32: return 6; case SK_INT64: return 7;
	case SK_UINT8: return 2; case SK_UINT16: return 4; case SK_UINT32: return 12; case SK_UINT64: return 13;
	case SK_FLOAT16: return 10; case SK_FLOAT32: return 1; case SK_FLOAT64: return 11; case SK_BFLOAT16: return 16;
	}
	return 0;
}

int bo_dtype_from_onnx(int t)
{
	for (int dt = 0; dt < SK_DTYPE_COUNT; dt++) if (bo_onnx_type(dt) == t) return dt;
	return -1;
}
