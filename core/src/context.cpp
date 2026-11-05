/* Contexts and the operation registry (the schema of every operation). */
#include "graph.h"
#include <cstdlib>

namespace sk {

namespace {

struct OpDef {
	const char *name;
	sk_op_kind kind;
	const char *doc;
	std::vector<sk_param_schema> operands;
	std::vector<sk_attr_schema> attrs;
	std::vector<const char *> outputs;
	const char *contract;
	const char *onnx, *stablehlo;
};

sk_param_schema P(const char *name, const char *dt = "any", bool optional = false, bool variadic = false)
{
	sk_param_schema p{};
	p.name = name; p.doc = ""; p.optional = optional; p.variadic = variadic; p.dtype_constraint = dt; p.min_rank = -1; p.max_rank = -1;
	return p;
}

sk_attr_schema A(const char *name, sk_attr_kind kind, const char *doc, bool has_default = false, int64_t def = 0)
{
	sk_attr_schema a{};
	a.name = name; a.doc = doc; a.kind = kind; a.has_default = has_default;
	a.default_value.name = name; a.default_value.kind = kind;
	if (kind == SK_ATTR_BOOL) a.default_value.u.b = def != 0; else a.default_value.u.i = def;
	return a;
}

std::vector<OpDef> &defs()
{
	static std::vector<OpDef> d;
	static std::once_flag once;

	std::call_once(once, [] {
		auto unary = [](const char *n, const char *dt, const char *onnx, const char *hlo) {
			return OpDef{ n, SK_OP_PRIMITIVE, "", { P("x", dt) }, {}, { "y" }, "float: computed in double precision, rounded once", onnx, hlo };
		};
		auto binary = [](const char *n, const char *onnx, const char *hlo, const char *contract) {
			return OpDef{ n, SK_OP_PRIMITIVE, "", { P("a"), P("b") }, {}, { "y" }, contract, onnx, hlo };
		};
		const char *exact = "exact";
		const char *flt = "float: computed in double precision, rounded once";
		d = {
			{ "reshape", SK_OP_PRIMITIVE, "", { P("x") }, { A("shape", SK_ATTR_DIMS, "target shape; one -1 is inferred; symbols are dynamic dimensions") }, { "y" }, exact, "Reshape", "stablehlo.reshape" },
			{ "permute_dims", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "a permutation") }, { "y" }, exact, "Transpose", "stablehlo.transpose" },
			{ "broadcast_to", SK_OP_PRIMITIVE, "", { P("x") }, { A("shape", SK_ATTR_DIMS, "target shape") }, { "y" }, exact, "Expand", "stablehlo.broadcast_in_dim" },
			{ "slice", SK_OP_PRIMITIVE, "", { P("x") }, { A("start", SK_ATTR_DIMS, "per leading axis; symbols are dynamic"), A("stop", SK_ATTR_DIMS, "per leading axis"), A("step", SK_ATTR_INTS, "per leading axis, not 0"), A("omit", SK_ATTR_INTS, "per axis: bit 0 start is None, bit 1 stop is None", true) }, { "y" }, exact, "Slice", "stablehlo.slice" },
			{ "pad", SK_OP_PRIMITIVE, "", { P("x") }, { A("widths", SK_ATTR_INTS, "lo0, hi0, lo1, hi1, ..."), A("value", SK_ATTR_FLOAT, "a weak scalar (bool, int or float)", true) }, { "y" }, exact, "Pad", "stablehlo.pad" },
			{ "flip", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "absent: all axes", true) }, { "y" }, exact, "Slice (negative steps)", "stablehlo.reverse" },
			{ "update_slice", SK_OP_PRIMITIVE, "", { P("x"), P("values") }, { A("start", SK_ATTR_DIMS, "per axis; symbols are dynamic") }, { "y" }, exact, "ScatterND", "stablehlo.dynamic_update_slice" },
			unary("neg", "number", "Neg", "stablehlo.negate"),
			unary("exp", "float|complex", "Exp", "stablehlo.exponential"),
			unary("log", "float|complex", "Log", "stablehlo.log"),
			unary("sqrt", "float|complex", "Sqrt", "stablehlo.sqrt"),
			unary("sin", "float|complex", "Sin", "stablehlo.sine"),
			unary("reciprocal", "float|complex", "Reciprocal", "stablehlo.divide"),
			binary("add", "Add", "stablehlo.add", flt),
			binary("sub", "Sub", "stablehlo.subtract", flt),
			binary("mul", "Mul", "stablehlo.multiply", flt),
			binary("div", "Div", "stablehlo.divide", flt),
			binary("pow", "Pow", "stablehlo.power", flt),
			binary("maximum", "Max", "stablehlo.maximum", exact),
			binary("less", "Less", "stablehlo.compare LT", exact),
			binary("equal", "Equal", "stablehlo.compare EQ", exact),
			binary("floor_divide", "Div + Floor", "stablehlo.divide + floor", exact),
			binary("remainder", "Mod", "stablehlo.remainder", exact),
			binary("bitwise_and", "BitwiseAnd", "stablehlo.and", exact),
			binary("bitwise_or", "BitwiseOr", "stablehlo.or", exact),
			binary("bitwise_xor", "BitwiseXor", "stablehlo.xor", exact),
			binary("bitwise_left_shift", "BitShift", "stablehlo.shift_left", exact),
			binary("bitwise_right_shift", "BitShift", "stablehlo.shift_right_arithmetic", exact),
			{ "where", SK_OP_PRIMITIVE, "", { P("cond", "bool"), P("a"), P("b") }, {}, { "y" }, exact, "Where", "stablehlo.select" },
			{ "cast", SK_OP_PRIMITIVE, "", { P("x") }, { A("dtype", SK_ATTR_DTYPE, "the target dtype") }, { "y" }, exact, "Cast", "stablehlo.convert" },
			{ "sum", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "absent: all", true), A("keepdims", SK_ATTR_BOOL, "", true, 0) }, { "y" }, "float: summation order is free", "ReduceSum", "stablehlo.reduce add" },
			{ "max", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "absent: all", true), A("keepdims", SK_ATTR_BOOL, "", true, 0) }, { "y" }, exact, "ReduceMax", "stablehlo.reduce max" },
			{ "prod", SK_OP_PRIMITIVE, "", { P("x") }, { A("axes", SK_ATTR_INTS, "absent: all", true), A("keepdims", SK_ATTR_BOOL, "", true, 0) }, { "y" }, "float: order is free", "ReduceProd", "stablehlo.reduce multiply" },
			{ "matmul", SK_OP_PRIMITIVE, "", { P("a", "number"), P("b", "number") }, {}, { "y" }, "float: summation order is free", "MatMul", "stablehlo.dot_general" },
			{ "take", SK_OP_PRIMITIVE, "", { P("x"), P("indices", "integer") }, { A("axis", SK_ATTR_INT, "", true, 0) }, { "y" }, exact, "Gather", "stablehlo.gather" },
			{ "full", SK_OP_PRIMITIVE, "", {}, { A("shape", SK_ATTR_DIMS, ""), A("value", SK_ATTR_FLOAT, "bool, int or float"), A("dtype", SK_ATTR_DTYPE, "default: from the value", true) }, { "y" }, exact, "ConstantOfShape", "stablehlo.broadcast_in_dim" },
			{ "arange", SK_OP_PRIMITIVE, "", { P("start", "integer", true), P("stop", "integer"), P("step", "integer", true) }, { A("dtype", SK_ATTR_DTYPE, "", true) }, { "y" }, exact, "Range", "stablehlo.iota" },
			unary("contiguous", "any", "Identity", "(none)"),
			{ "scatter_add", SK_OP_PRIMITIVE, "", { P("x"), P("indices", "integer"), P("updates") }, { A("axis", SK_ATTR_INT, "", true, 0) }, { "y" }, "float: accumulation order is free", "ScatterElements add", "stablehlo.scatter add" },
			unary("shape_of", "any", "Shape", "stablehlo.get_dimension_size"),
			{ "concat", SK_OP_PRIMITIVE, "", { P("tensors", "any", false, true) }, { A("axis", SK_ATTR_INT, "", true, 0) }, { "y" }, exact, "Concat", "stablehlo.concatenate" },
			unary("cos", "float", "Cos", "stablehlo.cosine"),
			unary("tanh", "float", "Tanh", "stablehlo.tanh"),
			unary("erf", "float", "Erf", "chlo.erf"),
			unary("sigmoid", "float", "Sigmoid", "stablehlo.logistic"),
			{ "external", SK_OP_PSEUDO, "an external node (sk_external)", {}, {}, {}, "", "", "" },
			{ "external_output", SK_OP_PSEUDO, "an output of an external node", { P("node") }, { A("index", SK_ATTR_INT, "") }, { "y" }, "", "", "" },
			{ "input", SK_OP_PSEUDO, "a named placeholder (sk_input)", {}, {}, { "y" }, "", "", "" },
			{ "constant", SK_OP_PSEUDO, "a weak scalar", {}, { A("value", SK_ATTR_FLOAT, "") }, { "y" }, "", "", "" },
			{ "dim", SK_OP_PSEUDO, "one dimension of a tensor, 0-d Int64", { P("x") }, { A("axis", SK_ATTR_INT, "") }, { "y" }, exact, "Shape + Gather", "stablehlo.get_dimension_size" },
			{ "topk_values", SK_OP_PRIMITIVE, "", { P("x", "integer|float") }, { A("k", SK_ATTR_INT, ""), A("axis", SK_ATTR_INT, ""), A("largest", SK_ATTR_BOOL, "") }, { "values" }, exact, "TopK", "chlo.top_k" },
			{ "topk_indices", SK_OP_PRIMITIVE, "", { P("x", "integer|float") }, { A("k", SK_ATTR_INT, ""), A("axis", SK_ATTR_INT, ""), A("largest", SK_ATTR_BOOL, "") }, { "indices" }, exact, "TopK", "chlo.top_k" },
			{ "tensor", SK_OP_PSEUDO, "a captured tensor (sk_constant)", {}, {}, { "y" }, "", "", "" },
			{ "topk", SK_OP_PRIMITIVE, "the k largest (or smallest) along an axis, best first; ties by the lower index; NaN greater than every number", { P("x", "integer|float") },
				{ A("k", SK_ATTR_INT, ""), A("axis", SK_ATTR_INT, "", true, -1), A("largest", SK_ATTR_BOOL, "", true, 1) }, { "values", "indices" }, exact, "TopK", "chlo.top_k" },
		};
	});
	return d;
}

} // namespace

void schemas_init(sk_context *ctx)
{
	std::vector<OpDef> &d = defs();

	ctx->schemas.resize(d.size());
	for (size_t i = 0; i < d.size(); i++) {
		sk_op_schema &s = ctx->schemas[i];
		OpDef &o = d[i];

		memset(&s, 0, sizeof s);
		s.id = (sk_op_id)i;
		s.name = o.name;
		s.doc = o.doc;
		s.kind = o.kind;
		s.effect = SK_EFFECT_PURE;
		s.noperands = o.operands.size(); s.operands = o.operands.data();
		s.nattrs = o.attrs.size(); s.attrs = o.attrs.data();
		s.noutputs = o.outputs.size(); s.output_names = o.outputs.data();
		s.numerical_contract = o.contract;
		s.deterministic = true;
		s.onnx = o.onnx;
		s.stablehlo = o.stablehlo;
		s.since = "0.1.0";
	}
}

} // namespace sk

using namespace sk;

extern "C" {

SK_API sk_status sk_context_create(const sk_context_options *o, sk_context **out)
{
	sk_context *ctx;

	if (!out) return fail(SK_E_INVALID_ARGUMENT, "sk_context_create(): NULL argument");
	ctx = new sk_context;
	ctx->plans = new PlanCache;
	if (o) {
		ctx->hint = o->hint;
		ctx->hint_user_data = o->hint_user_data;
		if (o->cache_dir) ctx->cache_dir = o->cache_dir;
		if (o->options) {
			for (const char *const *p = o->options; *p; p++) {
				const char *eq = strchr(*p, '=');
				if (eq) ctx->options[std::string(*p, eq - *p)] = eq + 1;
			}
		}
	}
	backends_init(o ? o->plugin_paths : nullptr);
	schemas_init(ctx);
	*out = ctx;
	return SK_OK;
}

SK_API void sk_context_retain(sk_context *ctx) { if (ctx) ctx->rc.fetch_add(1); }

SK_API void sk_context_release(sk_context *ctx)
{
	if (!ctx || ctx->rc.fetch_sub(1) != 1) return;
	jobs_quiesce(ctx);
	plans_clear(ctx);
	delete ctx->plans;
	delete ctx->jobs;
	delete ctx;
}

SK_API sk_status sk_context_set_option(sk_context *ctx, const char *kv)
{
	const char *eq = kv ? strchr(kv, '=') : nullptr;

	if (!ctx || !eq) return fail(SK_E_INVALID_ARGUMENT, "sk_context_set_option(): expected key=value");
	std::lock_guard<std::mutex> g(ctx->mu);
	if (!eq[1]) ctx->options.erase(std::string(kv, eq - kv));
	else ctx->options[std::string(kv, eq - kv)] = eq + 1;
	return SK_OK;
}

SK_API void sk_set_call_site(sk_context *ctx, const char *file, int32_t line) { (void)ctx; (void)file; (void)line; }

SK_API void sk_memory_stats_get(sk_context *ctx, sk_memory_stats *out) { (void)ctx; memset(out, 0, sizeof *out); }

SK_API sk_status sk_op_count(sk_context *ctx, size_t *out) { *out = ctx->schemas.size(); return SK_OK; }

SK_API sk_status sk_op_describe(sk_context *ctx, sk_op_id op, const sk_op_schema **out)
{
	if (op < 0 || (size_t)op >= ctx->schemas.size()) return fail(SK_E_INVALID_ARGUMENT, "sk_op_describe(): no operation %d", (int)op);
	*out = &ctx->schemas[op];
	return SK_OK;
}

}
