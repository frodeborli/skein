// SPDX-License-Identifier: MIT OR Apache-2.0
/* ONNX operators as external nodes: an operator the primitives cannot express (opaque), or one that is better kept whole, such as
 * com.microsoft.GroupQueryAttention (the importer gives it a decomposition into primitives for the other backends, which do not claim it). The node's
 * attributes carry the NodeProto of the original model (onnx_node) and what is needed to emit it again inside one session. */
#include "onnxw.h"
#include "../pbr.h"

const sk_attr *ow_attr(const sk_step *s, const char *name)
{
	for (uint32_t i = 0; i < s->nattrs; i++) if (!strcmp(s->attrs[i].name, name)) return &s->attrs[i];
	return NULL;
}

int64_t ow_attr_int(const sk_step *s, const char *name, int64_t def)
{
	const sk_attr *a = ow_attr(s, name);

	if (!a) return def;
	switch (a->kind) {
	case SK_ATTR_INT: return a->u.i;
	case SK_ATTR_BOOL: return a->u.b;
	case SK_ATTR_FLOAT: return (int64_t)a->u.f;
	default: return def;
	}
}

double ow_attr_dbl(const sk_step *s, const char *name, double def)
{
	const sk_attr *a = ow_attr(s, name);

	if (!a) return def;
	switch (a->kind) {
	case SK_ATTR_FLOAT: return a->u.f;
	case SK_ATTR_INT: return (double)a->u.i;
	default: return def;
	}
}

bool ow_node_of(const sk_step *s, ow_node *n)
{
	const sk_attr *raw, *op, *dom, *pres;

	if (!s || s->op != SKOP_EXTERNAL || !(raw = ow_attr(s, "onnx_node")) || raw->kind != SK_ATTR_BYTES) return false;
	op = ow_attr(s, "onnx_op");
	dom = ow_attr(s, "onnx_domain");
	pres = ow_attr(s, "onnx_present");
	memset(n, 0, sizeof *n);
	n->raw = raw->u.bytes.data;
	n->rawlen = raw->u.bytes.size;
	n->op = op && op->kind == SK_ATTR_STRING ? op->u.s : "";
	n->domain = dom && dom->kind == SK_ATTR_STRING ? dom->u.s : "";
	n->opset = ow_attr_int(s, "onnx_opset", 0);
	if (pres && pres->kind == SK_ATTR_INTS) { n->present = pres->u.ints.data; n->nin = (uint32_t)pres->u.ints.count; }
	n->nout = (uint32_t)ow_attr_int(s, "onnx_noutputs", 0);
	return true;
}

/* the NodeProto again, with the names of its operands and results replaced: ins[i] for the slots that have an operand ("" otherwise), outs[k] ("" for a result nobody uses) */
void ow_node_emit(const ow_node *n, const char *const *ins, const char *const *outs, const char *name, pb *out)
{
	pbr r = { n->raw, n->raw + n->rawlen, false };
	uint32_t field, wire;

	for (uint32_t i = 0; i < n->nin; i++) pb_str(out, 1, ins[i]);
	for (uint32_t k = 0; k < n->nout; k++) pb_str(out, 2, outs[k]);
	pb_str(out, 3, name);
	while (true) {
		const uint8_t *start = r.p;

		if (!pbr_field(&r, &field, &wire)) break;
		if (!pbr_skip(&r, wire)) break;
		if (field == 1 || field == 2 || field == 3) continue;
		pb_raw(out, start, (size_t)(r.p - start));
	}
}
