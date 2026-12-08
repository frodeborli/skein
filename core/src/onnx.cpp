// SPDX-License-Identifier: MIT OR Apache-2.0
/* The ONNX importer: sk_onnx_load() reads a ModelProto (pbr.h: framing-checked, no libprotobuf) and turns its nodes into expressions:
 * one primitive per operator where the primitives can say it, an external node with a decomposition (the original node, which a backend may claim, plus a decomposition into primitives for every other backend) for
 * the operators that are better run whole (LayerNormalization, RotaryEmbedding, GroupQueryAttention ...), and an opaque external node
 * (no backend runs them) for the rest. Ported from php-skein's importer.php, which it replaces: the same mappings, the same folding of
 * constant subgraphs, the same graphs. Weights are never read into memory: initializers of 4 KiB or more are views of the mapped model
 * file or of their external data file (sk_constant_file), so a backend may hand the files to its runtime.
 *
 * Shapes and indices that the model computes stay vectors of integers ("SV": known ints and 0-d Int64 expressions) while they can, as
 * in the PHP importer: a Reshape whose target comes from Shape -> Gather -> Concat ends up with static dimensions where they are known. */
#include "core.h"
#include "build.h"
#include "pbr.h"
#include "onnxw/onnxw.h"
#include "mapped.h"
#include <algorithm>
#include <array>

#include <cinttypes>
#include <cmath>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <climits>
#include <cstdlib>
#include <functional>
#include <set>
#include <unordered_map>

namespace {

using namespace sk;
using namespace sk::bld;

/* ---- the model: the parts of the protobuf the importer reads ---- */

int dtype_from_onnx(int t)
{
	switch (t) {
	case 1: return SK_FLOAT32; case 2: return SK_UINT8; case 3: return SK_INT8; case 4: return SK_UINT16; case 5: return SK_INT16;
	case 6: return SK_INT32; case 7: return SK_INT64; case 9: return SK_BOOL; case 10: return SK_FLOAT16; case 11: return SK_FLOAT64;
	case 12: return SK_UINT32; case 13: return SK_UINT64; case 16: return SK_BFLOAT16;
	}
	return -1;
}

uint32_t dtype_size(int dt)
{
	sk_dtype_info i;
	return dt >= 0 && sk_dtype_describe((sk_dtype)dt, &i) == SK_OK ? i.size : 0;
}

struct TensorD {
	std::string name;
	std::vector<int64_t> dims;
	int onnx_type = 0, dtype = -1;
	bool in_file = false;                 /* bytes in a file: file, offset, length (-1: as many as the dims say) */
	std::string file;
	int64_t offset = 0, length = -1;
	std::string data;                     /* else the bytes, in the layout of the dtype */
};

enum { A_FLOAT = 1, A_INT, A_STRING, A_TENSOR, A_GRAPH, A_FLOATS, A_INTS, A_STRINGS };

struct Attr {
	int type = 0;
	double f = 0;
	int64_t i = 0;
	std::string s;
	TensorD t;
	std::vector<double> floats;
	std::vector<int64_t> ints;
	std::vector<std::string> strings;
	std::string g;   /* A_GRAPH: the GraphProto (If's branches, Loop's body), parsed when the node is imported */
};
using Attrs = std::map<std::string, Attr>;

struct NodeD {
	std::string op, domain, name;
	std::vector<std::string> inputs, outputs;
	Attrs attrs;
	std::string raw;                      /* the NodeProto: an opaque node or one with a decomposition carries it (the writer writes it back) */
};

struct DimD { bool known = false, named = false; int64_t v = 0; std::string name; };
struct ValueInfoD {
	std::string name;
	int onnx_type = 0, dtype = -1;
	bool has_shape = false;
	std::vector<DimD> shape;
};

struct ModelD {
	std::map<std::string, int64_t> opsets;
	std::vector<NodeD> nodes;
	std::vector<std::pair<std::string, TensorD>> inits;   /* in file order */
	std::vector<ValueInfoD> inputs, outputs;
	std::map<std::string, ValueInfoD> vinfo;
};

struct Parser {
	const uint8_t *base = nullptr;
	size_t len = 0;
	std::string path, dir;

	[[noreturn]] void bad(const char *what) { raise(SK_E_IO, "The ONNX file is damaged (%s)", what); }

	static std::string str(const pbr &s) { return std::string((const char *)s.p, (size_t)(s.e - s.p)); }

	bool ints(pbr *r, uint32_t wire, std::vector<int64_t> &out)
	{
		uint64_t v;

		if (wire == 2) {
			pbr sub;
			if (!pbr_len(r, &sub)) return false;
			while (sub.p < sub.e) { if (!pbr_varint(&sub, &v)) return false; out.push_back((int64_t)v); }
			return true;
		}
		if (!pbr_varint(r, &v)) return false;
		out.push_back((int64_t)v);
		return true;
	}

	bool floats(pbr *r, uint32_t wire, std::vector<double> &out)
	{
		uint32_t u;
		float f;

		if (wire == 2) {
			pbr sub;
			if (!pbr_len(r, &sub)) return false;
			while (sub.p < sub.e) { if (!pbr_fixed32(&sub, &u)) return false; memcpy(&f, &u, 4); out.push_back(f); }
			return true;
		}
		if (!pbr_fixed32(r, &u)) return false;
		memcpy(&f, &u, 4);
		out.push_back(f);
		return true;
	}

	void tensor(pbr t, TensorD &out, bool initializer)
	{
		std::string fdata, ddata, ext_loc;
		std::vector<int64_t> i32, i64;
		pbr name = {}, raw = {};
		bool have_raw = false, external = false, have_f = false, have_d = false, have_i32 = false, have_i64 = false;
		int64_t ext_off = 0, ext_len = -1;
		uint32_t field, wire;

		while (pbr_field(&t, &field, &wire)) {
			pbr sub;
			uint64_t v;

			switch (field) {
			case 1: if (!ints(&t, wire, out.dims)) bad("a TensorProto"); break;
			case 2: if (!pbr_varint(&t, &v)) bad("a TensorProto"); out.onnx_type = (int)v; break;
			case 4:
				if (wire == 2) { if (!pbr_len(&t, &sub)) bad("a TensorProto"); fdata.append((const char *)sub.p, (size_t)(sub.e - sub.p)); }
				else { uint32_t u; if (!pbr_fixed32(&t, &u)) bad("a TensorProto"); fdata.append((const char *)&u, 4); }
				have_f = true;
				break;
			case 5: if (!ints(&t, wire, i32)) bad("a TensorProto"); have_i32 = true; break;
			case 7: case 11: if (!ints(&t, wire, i64)) bad("a TensorProto"); have_i64 = true; break;
			case 8: if (!pbr_len(&t, &name)) bad("a TensorProto"); break;
			case 9: if (!pbr_len(&t, &raw)) bad("a TensorProto"); have_raw = true; break;
			case 10:
				if (wire == 2) { if (!pbr_len(&t, &sub)) bad("a TensorProto"); ddata.append((const char *)sub.p, (size_t)(sub.e - sub.p)); }
				else { if (t.e - t.p < 8) bad("a TensorProto"); ddata.append((const char *)t.p, 8); t.p += 8; }
				have_d = true;
				break;
			case 13: {   /* external_data: key/value strings */
				pbr e, k = {}, val = {};
				uint32_t f2, w2;

				if (!pbr_len(&t, &e)) bad("a TensorProto");
				while (pbr_field(&e, &f2, &w2)) {
					if (f2 == 1 && w2 == 2) { if (!pbr_len(&e, &k)) bad("a TensorProto"); }
					else if (f2 == 2 && w2 == 2) { if (!pbr_len(&e, &val)) bad("a TensorProto"); }
					else if (!pbr_skip(&e, w2)) bad("a TensorProto");
				}
				if (e.bad) bad("a TensorProto");
				if (k.p) {
					std::string ks = str(k), vs = val.p ? str(val) : "";
					if (ks == "location") ext_loc = vs;
					else if (ks == "offset") ext_off = strtoll(vs.c_str(), nullptr, 10);
					else if (ks == "length") ext_len = strtoll(vs.c_str(), nullptr, 10);
				}
				external = true;
				break;
			}
			case 14: if (!pbr_varint(&t, &v)) bad("a TensorProto"); external = v == 1; break;
			default: if (!pbr_skip(&t, wire)) bad("a TensorProto");
			}
		}
		if (t.bad) bad("a TensorProto");
		if (out.dims.size() > SK_MAX_NDIM) bad("a TensorProto with too many dimensions");
		if (name.p) out.name = str(name);
		out.dtype = dtype_from_onnx(out.onnx_type);
		size_t es = dtype_size(out.dtype);
		if (external && !ext_loc.empty()) {
			out.in_file = true;
			out.file = ext_loc[0] == '/' ? ext_loc : dir + "/" + ext_loc;
			out.offset = ext_off;
			out.length = ext_len;
		} else if (have_raw) {
			size_t n = (size_t)(raw.e - raw.p);

			if (initializer && n >= 4096 && base && raw.p >= base && raw.e <= base + len) {
				out.in_file = true;
				out.file = path;
				out.offset = (int64_t)(raw.p - base);
				out.length = (int64_t)n;
			} else out.data = str(raw);
		} else if (have_f) out.data = fdata;
		else if (have_d) out.data = ddata;
		else if ((have_i32 || have_i64) && es) {
			const std::vector<int64_t> &src = have_i32 ? i32 : i64;
			for (int64_t v : src) out.data.append((const char *)&v, have_i32 && es > 4 ? 4 : es);   /* little endian: the low bytes */
		}
	}

	void attribute(pbr a, Attrs &attrs)
	{
		pbr name = {}, s = {}, tensor_b = {};
		Attr at;
		bool have_t = false;
		uint32_t field, wire;
		int type = 0;

		while (pbr_field(&a, &field, &wire)) {
			uint64_t v;
			pbr sub;

			switch (field) {
			case 1: if (!pbr_len(&a, &name)) bad("an AttributeProto"); break;
			case 2: { uint32_t u; float fl; if (!pbr_fixed32(&a, &u)) bad("an AttributeProto"); memcpy(&fl, &u, 4); at.f = fl; break; }
			case 3: if (!pbr_varint(&a, &v)) bad("an AttributeProto"); at.i = (int64_t)v; break;
			case 4: if (!pbr_len(&a, &s)) bad("an AttributeProto"); break;
			case 5: if (!pbr_len(&a, &tensor_b)) bad("an AttributeProto"); have_t = true; break;
			case 6: if (!pbr_len(&a, &sub)) bad("an AttributeProto"); at.g = str(sub); break;
			case 7: if (!floats(&a, wire, at.floats)) bad("an AttributeProto"); break;
			case 8: if (!ints(&a, wire, at.ints)) bad("an AttributeProto"); break;
			case 9: if (!pbr_len(&a, &sub)) bad("an AttributeProto"); at.strings.push_back(str(sub)); break;
			case 20: if (!pbr_varint(&a, &v)) bad("an AttributeProto"); type = (int)v; break;
			default: if (!pbr_skip(&a, wire)) bad("an AttributeProto");
			}
		}
		if (a.bad || !name.p) bad("an AttributeProto");
		at.type = type;
		if (type == A_STRING && s.p) at.s = str(s);
		if (type == A_TENSOR) {
			if (!have_t) bad("an AttributeProto");
			tensor(tensor_b, at.t, false);
		}
		attrs[str(name)] = std::move(at);
	}

	void node(const uint8_t *p, size_t n, NodeD &out)
	{
		pbr r = { p, p + n, false }, op = {}, domain = {}, name = {};
		uint32_t field, wire;

		while (pbr_field(&r, &field, &wire)) {
			pbr sub;

			switch (field) {
			case 1: if (!pbr_len(&r, &sub)) bad("a NodeProto"); out.inputs.push_back(str(sub)); break;
			case 2: if (!pbr_len(&r, &sub)) bad("a NodeProto"); out.outputs.push_back(str(sub)); break;
			case 3: if (!pbr_len(&r, &name)) bad("a NodeProto"); break;
			case 4: if (!pbr_len(&r, &op)) bad("a NodeProto"); break;
			case 5: if (!pbr_len(&r, &sub)) bad("a NodeProto"); attribute(sub, out.attrs); break;
			case 7: if (!pbr_len(&r, &domain)) bad("a NodeProto"); break;
			default: if (!pbr_skip(&r, wire)) bad("a NodeProto");
			}
		}
		if (r.bad || !op.p) bad("a NodeProto");
		out.op = str(op);
		if (domain.p) out.domain = str(domain);
		if (name.p) out.name = str(name);
		out.raw.assign((const char *)p, n);
	}

	void value_info(pbr v, ValueInfoD &out)
	{
		pbr name = {}, type = {}, tt = {}, sh = {};
		uint32_t field, wire;

		while (pbr_field(&v, &field, &wire)) {
			if (field == 1 && wire == 2) { if (!pbr_len(&v, &name)) bad("a ValueInfoProto"); }
			else if (field == 2 && wire == 2) { if (!pbr_len(&v, &type)) bad("a ValueInfoProto"); }
			else if (!pbr_skip(&v, wire)) bad("a ValueInfoProto");
		}
		if (v.bad) bad("a ValueInfoProto");
		while (type.p && pbr_field(&type, &field, &wire)) {
			if (field == 1 && wire == 2) { if (!pbr_len(&type, &tt)) bad("a ValueInfoProto"); }
			else if (!pbr_skip(&type, wire)) bad("a ValueInfoProto");
		}
		if (type.bad) bad("a ValueInfoProto");
		while (tt.p && pbr_field(&tt, &field, &wire)) {
			uint64_t x;

			if (field == 1 && wire == 0) { if (!pbr_varint(&tt, &x)) bad("a ValueInfoProto"); out.onnx_type = (int)x; }
			else if (field == 2 && wire == 2) { if (!pbr_len(&tt, &sh)) bad("a ValueInfoProto"); out.has_shape = true; }
			else if (!pbr_skip(&tt, wire)) bad("a ValueInfoProto");
		}
		if (tt.bad) bad("a ValueInfoProto");
		while (sh.p && pbr_field(&sh, &field, &wire)) {
			pbr d;
			DimD dim;

			if (field != 1 || wire != 2) { if (!pbr_skip(&sh, wire)) bad("a ValueInfoProto"); continue; }
			if (!pbr_len(&sh, &d)) bad("a ValueInfoProto");
			while (pbr_field(&d, &field, &wire)) {
				uint64_t x;
				pbr s;

				if (field == 1 && wire == 0) { if (!pbr_varint(&d, &x)) bad("a ValueInfoProto"); dim.known = true; dim.named = false; dim.v = (int64_t)x; }
				else if (field == 2 && wire == 2) { if (!pbr_len(&d, &s)) bad("a ValueInfoProto"); dim.known = false; dim.named = true; dim.name = str(s); }
				else if (!pbr_skip(&d, wire)) bad("a ValueInfoProto");
			}
			if (d.bad) bad("a ValueInfoProto");
			out.shape.push_back(dim);
		}
		if (sh.bad) bad("a ValueInfoProto");
		if (name.p) out.name = str(name);
		out.dtype = dtype_from_onnx(out.onnx_type);
	}

	void graph(pbr g, ModelD &m)
	{
		uint32_t field, wire;

		while (pbr_field(&g, &field, &wire)) {
			pbr sub;

			if (wire != 2) { if (!pbr_skip(&g, wire)) bad("a GraphProto"); continue; }
			if (!pbr_len(&g, &sub)) bad("a GraphProto");
			switch (field) {
			case 1: m.nodes.emplace_back(); node(sub.p, (size_t)(sub.e - sub.p), m.nodes.back()); break;
			case 5: {
				TensorD t;
				tensor(sub, t, true);
				bool replaced = false;
				for (auto &e : m.inits) if (e.first == t.name) { e.second = t; replaced = true; }   /* a later one of the same name wins (as PHP's array did) */
				if (!replaced) m.inits.emplace_back(t.name, t);
				break;
			}
			case 11: m.inputs.emplace_back(); value_info(sub, m.inputs.back()); break;
			case 12: m.outputs.emplace_back(); value_info(sub, m.outputs.back()); break;
			case 13: { ValueInfoD vi; value_info(sub, vi); m.vinfo[vi.name] = vi; break; }
			default: break;
			}
		}
		if (g.bad) bad("a GraphProto");
	}

	/* the whole ModelProto; false: not a model */
	bool model(ModelD &m)
	{
		pbr r = { base, base + len, false };
		uint32_t field, wire;
		bool have_graph = false;

		while (pbr_field(&r, &field, &wire)) {
			pbr sub;
			uint64_t v;

			if (field == 1 && wire == 0) { if (!pbr_varint(&r, &v)) break; }
			else if (field == 7 && wire == 2) {
				if (!pbr_len(&r, &sub)) break;
				graph(sub, m);
				have_graph = true;
			} else if (field == 8 && wire == 2) {
				pbr d = {}, o;
				uint64_t ver = 0;
				uint32_t f2, w2;

				if (!pbr_len(&r, &o)) break;
				while (pbr_field(&o, &f2, &w2)) {
					if (f2 == 1 && w2 == 2) { if (!pbr_len(&o, &d)) break; }
					else if (f2 == 2 && w2 == 0) { if (!pbr_varint(&o, &ver)) break; }
					else if (!pbr_skip(&o, w2)) break;
				}
				m.opsets[d.p ? str(d) : ""] = (int64_t)ver;
			} else if (!pbr_skip(&r, wire)) break;
		}
		return !r.bad && have_graph;
	}
};

struct B : Builder {
	using Builder::Builder;

	/* a read-only Int64 vector (or 0-d) of known values: Importer::makeInts */
	Ref ints(const std::vector<int64_t> &v, bool scalar)
	{
		std::vector<int64_t> shape;
		if (!scalar) shape.push_back((int64_t)v.size());
		ConstTensor *c = const_new(SK_INT64, shape);
		c->own = (uint8_t *)malloc(v.empty() ? 8 : v.size() * 8);
		if (v.empty()) memset(c->own, 0, 8); else memcpy(c->own, v.data(), v.size() * 8);
		c->m.dl_tensor.data = c->own;
		return constant(c);
	}

	/* a read-only Float32 tensor of known values and shape */
	Ref floats(const std::vector<float> &v, const std::vector<int64_t> &shape)
	{
		ConstTensor *c = const_new(SK_FLOAT32, shape);
		c->own = (uint8_t *)malloc(v.empty() ? 4 : v.size() * 4);
		if (v.empty()) memset(c->own, 0, 4); else memcpy(c->own, v.data(), v.size() * 4);
		c->m.dl_tensor.data = c->own;
		return constant(c);
	}

	Ref constant(ConstTensor *c, const char *file = nullptr, uint64_t off = 0)
	{
		sk_expr *e = nullptr;
		sk_status st = file ? sk_constant_file(ctx, &c->m, file, off, &e) : sk_constant(ctx, &c->m, &e);

		if (st != SK_OK) { const_deleter(&c->m); raise_last(); }
		return Ref(e);
	}
};

/* ---- values of the model: expressions, or integer vectors ("SV") while they are shapes and indices ---- */

struct SV {
	Items items;
	bool scalar = false;
	int dt = -1;   /* -1: not said (Int64) */
	bool known() const { for (const Item &i : items) if (!i.is_int) return false; return true; }
};

struct Val {
	enum { NONE, EXPR, VEC } k = NONE;
	Ref e;
	SV s;
	Val() = default;
	Val(const Ref &r) : k(r ? EXPR : NONE), e(r) {}
	Val(const SV &v) : k(VEC), s(v) {}
	bool none() const { return k == NONE; }
	bool vec() const { return k == VEC; }
};

bool small_int_dtype(int dt) { return dt == SK_INT32 || dt == SK_INT64 || dt == SK_INT8 || dt == SK_INT16 || dt == SK_UINT8 || dt == SK_UINT16 || dt == SK_UINT32; }
bool float_dtype(int dt) { return dt == SK_FLOAT16 || dt == SK_FLOAT32 || dt == SK_FLOAT64 || dt == SK_BFLOAT16; }
bool complex_dtype(int dt) { return dt >= SK_COMPLEX32 && dt <= SK_BCOMPLEX32; }

/* the elements of a host constant as int64 (count of them) */
std::vector<int64_t> tensor_ints(const DLManagedTensorVersioned *t, int dt, int64_t count)
{
	std::vector<int64_t> v((size_t)count);
	const DLTensor *d = &t->dl_tensor;
	int64_t st = d->ndim == 1 && d->strides ? d->strides[0] : 1;
	if (count) sk_convert((sk_dtype)dt, (const uint8_t *)d->data + d->byte_offset, st, SK_INT64, v.data(), 1, count);
	return v;
}

/* the first element of a constant as a weak scalar of its kind */
Opd tensor_scalar(const Ref &e)
{
	Info inf(e);
	const DLManagedTensorVersioned *t = inf.i.tensor;
	int dt = inf.i.dtype;
	int64_t n = 1;

	if (!t) raise(SK_E_VALUE, "A value that must be a constant is computed by the model");
	for (int a = 0; a < inf.i.ndim; a++) n *= inf.i.dims[a].value;
	if (n < 1) raise(SK_E_VALUE, "An empty tensor where a scalar is expected");
	const uint8_t *p = (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;
	if (dt == SK_BOOL) return Opd(*p != 0);
	if (float_dtype(dt)) { double d; sk_convert((sk_dtype)dt, p, 1, SK_FLOAT64, &d, 1, 1); return Opd(d); }
	int64_t i;
	sk_convert((sk_dtype)dt, p, 1, SK_INT64, &i, 1, 1);
	return Opd(i);
}

/* ---- attributes of a node ---- */

const Attr *attr(const Attrs &a, const char *k) { auto it = a.find(k); return it == a.end() ? nullptr : &it->second; }
int64_t ai(const Attrs &a, const char *k, int64_t def)
{
	const Attr *x = attr(a, k);
	if (!x) return def;
	if (x->type == A_FLOAT) return (int64_t)x->f;
	if (x->type == A_STRING) return strtoll(x->s.c_str(), nullptr, 10);
	return x->i;
}
double af(const Attrs &a, const char *k, double def)
{
	const Attr *x = attr(a, k);
	if (!x) return def;
	if (x->type == A_INT) return (double)x->i;
	if (x->type == A_STRING) return strtod(x->s.c_str(), nullptr);
	return x->f;
}
std::string as(const Attrs &a, const char *k, const char *def) { const Attr *x = attr(a, k); return x && x->type == A_STRING ? x->s : def; }
const std::vector<int64_t> *aints(const Attrs &a, const char *k) { const Attr *x = attr(a, k); return x && x->type == A_INTS ? &x->ints : nullptr; }

/* ---- ONNX nodes with a decomposition: the decompositions into primitives (what a backend that does not run the ONNX node computes) ---- */

using In = std::vector<Ref>;   /* per input slot of the node; empty Ref for an absent optional input */
using Out = std::vector<Ref>;

Ref comp_mean(B &b, const Ref &x, const std::vector<int64_t> &axes)
{
	Item count(1);
	for (int64_t ax : axes) {
		Item d = b.dim(x, (int)ax);
		if (count.is_int && d.is_int) count = Item(wmul(count.v, d.v));
		else count = Item(b.mul(count.opd(), d.opd()));
	}
	return b.div(b.sum(x, axes, true), count.opd());
}

std::vector<int64_t> norm_axes_from(B &b, const Ref &x, int64_t axis)
{
	int rank = ndim(x);
	std::vector<int64_t> r;
	if (axis < 0) axis += rank;
	for (int64_t a = axis; a < rank; a++) r.push_back(a);
	return r;
}

Ref comp_rms(B &b, const Ref &x, const std::vector<int64_t> &axes, double eps)
{
	return b.mul(x, b.un("reciprocal", b.un("sqrt", b.add(comp_mean(b, b.mul(x, x), axes), eps))));
}

Ref need(const In &in, size_t i, const char *what)
{
	if (i >= in.size() || !in[i]) raise(SK_E_VALUE, "%s: a required input is missing", what);
	return in[i];
}
Ref opt(const In &in, size_t i) { return i < in.size() ? in[i] : Ref(); }

/* the named rms_norm (statistics in Float32, the result in the dtype of x) over the last axis */
Ref rms_last(B &b, const Ref &x, const Ref &w, double eps)
{
	Ref ww = w && dtype(w) != dtype(x) ? b.cast(w, dtype(x)) : w;
	std::vector<Opd> ops{ x };
	if (ww) ops.push_back(ww);
	return b.apply("rms_norm", ops, { Builder::a_float("eps", eps) });
}
Ref layer_last(B &b, const Ref &x, const Ref &w, const Ref &bias, double eps)
{
	std::vector<Opd> ops{ x, dtype(w) != dtype(x) ? b.cast(w, dtype(x)) : w };
	if (bias) ops.push_back(dtype(bias) != dtype(x) ? b.cast(bias, dtype(x)) : bias);
	return b.apply("layer_norm", ops, { Builder::a_float("eps", eps) });
}
bool last_axis(const Ref &x, int64_t axis) { int r = ndim(x); return r > 0 && (axis == -1 || axis == r - 1); }

Out SimplifiedLayerNormalization(B &b, const In &in, const Attrs &a)
{
	Ref x = need(in, 0, "SimplifiedLayerNormalization"), w = need(in, 1, "SimplifiedLayerNormalization");
	if (last_axis(x, ai(a, "axis", -1)) && ndim(w) <= 1) return { rms_last(b, x, w, af(a, "epsilon", 1e-5)), Ref() };
	Ref y = b.mul(comp_rms(b, x, norm_axes_from(b, x, ai(a, "axis", -1)), af(a, "epsilon", 1e-5)), w);
	return { y, Ref() };
}

Out LayerNormalization(B &b, const In &in, const Attrs &a)
{
	Ref x = need(in, 0, "LayerNormalization");
	std::vector<int64_t> axes = norm_axes_from(b, x, ai(a, "axis", -1));
	Ref mean = comp_mean(b, x, axes);
	Ref d = b.sub(x, mean);
	Ref inv = b.un("reciprocal", b.un("sqrt", b.add(comp_mean(b, b.mul(d, d), axes), af(a, "epsilon", 1e-5))));
	Ref y;
	if (last_axis(x, ai(a, "axis", -1)) && ndim(need(in, 1, "LayerNormalization")) <= 1 && (!opt(in, 2) || ndim(in[2]) <= 1)) y = layer_last(b, x, in[1], opt(in, 2), af(a, "epsilon", 1e-5));
	else {
		y = b.mul(b.mul(d, inv), need(in, 1, "LayerNormalization"));
		if (opt(in, 2)) y = b.add(y, in[2]);
	}
	return { y, mean, inv };
}

Out SkipSimplifiedLayerNormalization(B &b, const In &in, const Attrs &a)
{
	Ref s = b.add(need(in, 0, "SkipSimplifiedLayerNormalization"), need(in, 1, "SkipSimplifiedLayerNormalization"));
	if (opt(in, 3)) s = b.add(s, in[3]);
	Ref y = rms_last(b, s, need(in, 2, "SkipSimplifiedLayerNormalization"), af(a, "epsilon", 1e-5));
	return { y, Ref(), Ref(), s };
}

Out SkipLayerNormalization(B &b, const In &in, const Attrs &a)
{
	Ref s = b.add(need(in, 0, "SkipLayerNormalization"), need(in, 1, "SkipLayerNormalization"));
	if (opt(in, 4)) s = b.add(s, in[4]);
	std::vector<int64_t> axes{ ndim(s) - 1 };
	Ref mean = comp_mean(b, s, axes);
	Ref d = b.sub(s, mean);
	Ref inv = b.un("reciprocal", b.un("sqrt", b.add(comp_mean(b, b.mul(d, d), axes), af(a, "epsilon", 1e-12))));
	Ref y = layer_last(b, s, need(in, 2, "SkipLayerNormalization"), opt(in, 3), af(a, "epsilon", 1e-12));
	return { y, mean, inv, s };
}

int64_t known(const Item &i, const char *what) { if (!i.is_int) raise(SK_E_VALUE, "%s must be known", what); return i.v; }

/* com.microsoft.RotaryEmbedding: input [B,S,hidden] or [B,heads,S,head], position_ids [B,S] (or [1]: the first position), cos/sin caches [positions, rotary_dim/2] */
Out RotaryEmbedding(B &b, const In &in, const Attrs &a)
{
	Ref x = need(in, 0, "RotaryEmbedding"), pos = need(in, 1, "RotaryEmbedding"), cosc = need(in, 2, "RotaryEmbedding"), sinc = need(in, 3, "RotaryEmbedding");

	if (ai(a, "is_packed_batching", 0) || af(a, "scale", 1.0) != 1.0) raise(SK_E_BACKEND, "RotaryEmbedding with is_packed_batching or scale is not supported by the decomposition");
	bool interleaved = ai(a, "interleaved", 0) != 0;
	int64_t half = known(b.dim(cosc, 1), "The size of the rotary cache");
	int64_t rot = ai(a, "rotary_embedding_dim", 0);
	if (!rot) rot = wmul(half, 2);
	if (rot <= 0 || half <= 0) raise(SK_E_VALUE, "RotaryEmbedding: the rotary dimension must be positive");
	int64_t heads = ai(a, "num_heads", 0), head;
	bool three = ndim(x) == 3;
	Items dims = b.dims(x);
	Item bb, s;
	Ref x4;

	if (three) {
		bb = dims[0]; s = dims[1];
		int64_t hidden = known(dims[2], "The hidden size");
		if (!heads) heads = hidden / rot;
		if (heads <= 0) raise(SK_E_VALUE, "RotaryEmbedding: the number of heads must be positive");
		head = hidden / heads;
		x4 = b.reshape(x, { bb, s, heads, head });
	} else {
		bb = dims[0]; heads = known(dims[1], "The number of heads"); s = dims[2]; head = known(dims[3], "The head size");
		x4 = b.permute(x, { 0, 2, 1, 3 });
	}
	if (ndim(pos) == 1) {
		Item p0 = b.dim(pos, 0);
		if (p0.is_int && p0.v == 1) pos = b.add(b.arange(int64_t(0), s.opd(), int64_t(1), SK_INT64), b.cast(pos, SK_INT64));
	}
	Ref cs = b.reshape(b.take(cosc, pos, 0), { bb, s, 1, half });
	Ref sn = b.reshape(b.take(sinc, pos, 0), { bb, s, 1, half });
	/* the named rope_tables: tables of rot features, the halves repeated (pairs: each value twice) */
	auto full = [&](const Ref &t) {
		if (!interleaved) return b.concat({ t, t }, 3);
		Ref t5 = b.reshape(t, { bb, s, 1, half, 1 });
		return b.reshape(b.concat({ t5, t5 }, 4), { bb, s, 1, rot });
	};
	Ref y4 = b.apply("rope_tables", { x4, full(cs), full(sn) }, { Builder::a_int("rotary_dim", rot), Builder::a_bool("interleaved", interleaved) });
	return { three ? b.reshape(y4, { bb, s, heads * head }) : b.permute(y4, { 0, 2, 1, 3 }) };
}

/* com.microsoft.GroupQueryAttention without rotary embedding inside and without a local window: causal attention over past + new keys.
 * shared: the key/value buffer is shared between past and present (ONNX Runtime GenAI): the new keys and values are written at position
 * seqlens_k + 1 - sequence_length of the first batch entry, present_key and present_value are the buffers again. */
Out gqa(B &b, const In &in, const Attrs &a, bool shared)
{
	Ref q = need(in, 0, "GroupQueryAttention"), k = opt(in, 1), v = opt(in, 2), pastK = opt(in, 3), pastV = opt(in, 4), seqlensK = need(in, 5, "GroupQueryAttention");

	if (!k || !v) raise(SK_E_BACKEND, "GroupQueryAttention with packed query/key/value is not supported by the decomposition");
	if (ai(a, "do_rotary", 0) || ai(a, "local_window_size", -1) != -1 || opt(in, 10) || ai(a, "smooth_softmax", 0) || opt(in, 11))
		raise(SK_E_BACKEND, "GroupQueryAttention with do_rotary, local_window_size, attention_bias or smooth_softmax is not supported by the decomposition");
	int64_t heads = ai(a, "num_heads", 0), kvHeads = ai(a, "kv_num_heads", 0);
	if (heads <= 0 || kvHeads <= 0) raise(SK_E_VALUE, "GroupQueryAttention needs num_heads and kv_num_heads");
	int64_t group = heads / kvHeads;
	Items qd = b.dims(q);
	if (qd.size() != 3) raise(SK_E_VALUE, "GroupQueryAttention: the query must be [batch, sequence, hidden]");
	Item bb = qd[0], s = qd[1];
	if (!qd[2].is_int) raise(SK_E_BACKEND, "The hidden size of the query must be known");
	int64_t hidden = qd[2].v, d = hidden / heads;
	double scale = af(a, "scale", 0.0);
	if (scale == 0.0) scale = 1.0 / std::sqrt((double)d);
	Ref q4 = b.permute(b.reshape(q, { bb, s, heads, d }), { 0, 2, 1, 3 });
	Ref k4 = b.permute(b.reshape(k, { bb, s, kvHeads, d }), { 0, 2, 1, 3 });
	Ref v4 = b.permute(b.reshape(v, { bb, s, kvHeads, d }), { 0, 2, 1, 3 });
	Ref presentK, presentV;
	if (shared) {
		Ref pos = b.reshape(b.sub(b.add(b.take(b.reshape(b.cast(seqlensK, SK_INT64), { -1 }), b.ints({ 0 }, true), 0), int64_t(1)), s.opd()), {});
		if (!pastK || !pastV) raise(SK_E_VALUE, "GroupQueryAttention with a shared buffer needs past_key and past_value");
		presentK = b.update_slice(pastK, k4, { 0, 0, Item(pos), 0 });
		presentV = b.update_slice(pastV, v4, { 0, 0, Item(pos), 0 });
	} else {
		presentK = pastK ? b.concat({ pastK, k4 }, 2) : k4;
		presentV = pastV ? b.concat({ pastV, v4 }, 2) : v4;
	}
	Item total = b.dim(presentK, 2);
	auto expand = [&](const Ref &t) -> Ref {
		if (group == 1) return t;
		return b.reshape(b.broadcast_to(b.reshape(t, { bb, kvHeads, 1, total, d }), { bb, kvHeads, group, total, d }), { bb, heads, total, d });
	};
	/* query i of batch b is at position seqlens_k[b] + 1 - s + i: it sees the keys at positions up to its own (masked: those after it) */
	Ref qpos0 = b.add(b.reshape(b.cast(seqlensK, SK_INT64), { bb, 1, 1, 1 }), b.sub(b.reshape(b.arange(int64_t(0), s.opd(), int64_t(1), SK_INT64), { 1, 1, s, 1 }), b.sub(s.opd(), int64_t(1))));
	Ref kpos0 = b.reshape(b.arange(int64_t(0), total.opd(), int64_t(1), SK_INT64), { 1, 1, 1, total });
	double softcap = af(a, "softcap", 0.0);
	if (softcap <= 0.0) {   /* the named attention (grouped heads, a Bool mask) */
		Ref out = b.apply("attention", { q4, presentK, presentV, b.less(qpos0, kpos0) }, { Builder::a_float("scale", scale) });
		return { b.reshape(b.permute(out, { 0, 2, 1, 3 }), { bb, s, hidden }), presentK, presentV };
	}
	Ref kk = expand(presentK), vv = expand(presentV);
	Ref scores = b.mul(b.matmul(q4, b.permute(kk, { 0, 1, 3, 2 })), scale);
	if (softcap > 0.0) scores = b.mul(b.un("tanh", b.div(scores, softcap)), softcap);
	/* query i of batch b is at position seqlens_k[b] + 1 - s + i: it sees the keys at positions up to its own (masked: those after it) */
	Ref qpos = b.add(b.reshape(b.cast(seqlensK, SK_INT64), { bb, 1, 1, 1 }), b.sub(b.reshape(b.arange(int64_t(0), s.opd(), int64_t(1), SK_INT64), { 1, 1, s, 1 }), b.sub(s.opd(), int64_t(1))));
	Ref kpos = b.reshape(b.arange(int64_t(0), total.opd(), int64_t(1), SK_INT64), { 1, 1, 1, total });
	scores = b.where(b.less(kpos, b.add(qpos, int64_t(1))), scores, -INFINITY);
	Ref m = b.max1(scores, 3, true);
	Ref e = b.un("exp", b.sub(scores, m));
	Ref p = b.div(e, b.sum1(e, 3, true));
	Ref out = b.matmul(p, vv);
	return { b.reshape(b.permute(out, { 0, 2, 1, 3 }), { bb, s, hidden }), presentK, presentV };
}

Out GroupQueryAttention(B &b, const In &in, const Attrs &a) { return gqa(b, in, a, false); }
Out GroupQueryAttentionShared(B &b, const In &in, const Attrs &a) { return gqa(b, in, a, true); }

using Decomposer = Out (*)(B &, const In &, const Attrs &);

/* an ONNX node as an external node: what its decomposition needs */
struct NodeData {
	Decomposer decompose = nullptr;
	std::string op;
	Attrs attrs;
	std::vector<bool> present;
};

void node_free(void *p) { delete (NodeData *)p; }

sk_status node_decompose(void *user_data, sk_context *ctx, const sk_expr *const *operands, size_t n, const sk_attr *attrs, size_t nattrs, sk_expr **outputs, size_t noutputs)
{
	NodeData *nd = (NodeData *)user_data;
	B b(ctx);
	In in;
	size_t k = 0;

	(void)attrs; (void)nattrs;
	try {
		for (bool p : nd->present) {
			if (p && k < n) in.push_back(Ref::borrow(operands[k++]));
			else in.push_back(Ref());
		}
		Out out = nd->decompose(b, in, nd->attrs);
		for (size_t o = 0; o < noutputs && o < out.size(); o++) if (out[o]) { outputs[o] = out[o].p; out[o].p = nullptr; }
		return SK_OK;
	} catch (const Fail &f) {
		for (size_t o = 0; o < noutputs; o++) if (outputs[o]) { sk_expr_release(outputs[o]); outputs[o] = nullptr; }
		return sk::fail(f.st, "%s", f.msg.c_str());
	}
}

/* ---- the importer ---- */

const std::set<std::string> SAME_TYPE = { "Floor", "Ceil", "Round", "Trilu", "CumSum", "Softplus", "Elu", "Selu", "Celu", "HardSigmoid", "HardSwish", "Mish", "Asin", "Acos", "Atan",
	"Sinh", "Cosh", "Asinh", "Acosh", "Atanh", "Tan", "Softsign", "ThresholdedRelu", "PRelu", "Hardmax" };

struct Importer {
	B b;
	ModelD model;
	std::map<std::string, Val> vals;
	std::map<std::string, FileMap *> maps;   /* the files constants are views of (one reference each, released at the end) */
	bool fold = true, shared_kv = false;
	int folded = 0, serial = 0;
	std::string path, dir;   /* the model's file and directory (a subgraph's external tensors) */

	explicit Importer(sk_context *ctx) : b(ctx) {}
	~Importer() { for (auto &m : maps) map_release(m.second); }

	FileMap *file(const std::string &path)
	{
		auto it = maps.find(path);
		if (it != maps.end()) return it->second;
		FileMap *m = map_file(path);
		if (!m) raise(SK_E_IO, "Cannot read the weights file '%s'", path.c_str());
		maps[path] = m;
		return m;
	}

	int64_t opset(const char *domain)
	{
		auto it = model.opsets.find(domain);
		if (it != model.opsets.end()) return it->second;
		if (!*domain) { it = model.opsets.find("ai.onnx"); if (it != model.opsets.end()) return it->second; return 13; }
		return -1;
	}

	/* ---- values ---- */

	const Val &value(const std::string &name)
	{
		auto it = vals.find(name);
		if (it == vals.end()) raise(SK_E_BACKEND, "The ONNX graph uses '%s' before it is defined", name.c_str());
		return it->second;
	}

	/* a small integer constant may be a shape, an index or an axis: it stays a vector of known ints */
	bool small_ints(const Ref &t, SV &out)
	{
		Info inf(t);
		if (!inf.i.tensor || !small_int_dtype(inf.i.dtype) || inf.i.ndim > 1) return false;
		int64_t n = inf.i.ndim == 0 ? 1 : inf.i.dims[0].value;
		if (n > 64 || n < 0) return false;
		out.items.clear();
		for (int64_t v : tensor_ints(inf.i.tensor, inf.i.dtype, n)) out.items.push_back(Item(v));
		out.scalar = inf.i.ndim == 0;
		out.dt = inf.i.dtype;
		return true;
	}

	/* the value as known/dynamic ints if it is one (or a small constant) */
	bool sv(const Val &v, SV &out)
	{
		if (v.vec()) { out = v.s; return true; }
		if (v.k == Val::EXPR && is_tensor(v.e)) return small_ints(v.e, out);
		return false;
	}
	SV sv_or_fail(const Val &v, const char *what)
	{
		SV s;
		if (sv(v, s)) return s;
		/* a few integers that the graph computes (a Slice's end from the length of an input of any length): 0-d Int64 expressions, one per element */
		if (v.k == Val::EXPR && v.e && (dtype(v.e) == SK_INT64 || dtype(v.e) == SK_INT32) && ndim(v.e) <= 1) {
			Items d = b.dims(v.e);
			if (d.empty() || (d[0].is_int && d[0].v <= 16)) {
				Ref e = dtype(v.e) == SK_INT64 ? v.e : b.cast(v.e, SK_INT64);
				if (d.empty()) { s.scalar = true; s.items.push_back(Item(e)); }
				else for (int64_t i = 0; i < d[0].v; i++) s.items.push_back(Item(b.reshape(b.slice(e, { Range{ Bound(i), Bound(i + 1), 1 } }), Items{})));
				s.dt = SK_INT64;
				return s;
			}
		}
		raise(SK_E_BACKEND, "%s must be constants", what);
	}

	Val constant(const TensorD &d)
	{
		if (d.dtype < 0) raise(SK_E_BACKEND, "The tensor '%s' has an element type that libskein does not know (ONNX type %d)", d.name.c_str(), d.onnx_type);
		int64_t count = 1;
		size_t size = dtype_size(d.dtype);
		for (int64_t x : d.dims) if (x < 0 || __builtin_mul_overflow(count, x, &count)) raise(SK_E_IO, "The tensor '%s' has an impossible shape", d.name.c_str());
		if (size == 0) raise(SK_E_BACKEND, "The tensor '%s' has a packed element type", d.name.c_str());
		size_t need;
		if (__builtin_mul_overflow((size_t)count, (size_t)size, &need) || need > ((size_t)1 << 48)) raise(SK_E_IO, "The tensor '%s' is impossibly large", d.name.c_str());
		ConstTensor *c = const_new(d.dtype, d.dims);
		Ref t;
		if (d.in_file) {
			size_t len = d.length >= 0 ? (size_t)d.length : need;
			if (len < need) { const_deleter(&c->m); raise(SK_E_IO, "The tensor '%s' is shorter in its file than its dimensions say", d.name.c_str()); }
			if (len >= 4096) {   /* mapped: it costs no memory until it is read, and a backend may hand the file to its runtime */
				FileMap *m = file(d.file);
				if (d.offset < 0 || (uint64_t)d.offset + len > m->len) { const_deleter(&c->m); raise(SK_E_IO, "The tensor '%s' lies outside '%s'", d.name.c_str(), d.file.c_str()); }
				m->rc.fetch_add(1);
				c->map = m;
				c->m.dl_tensor.data = m->base;
				c->m.dl_tensor.byte_offset = (uint64_t)d.offset;
				t = b.constant(c, d.file.c_str(), (uint64_t)d.offset);
			} else {   /* small: read */
				FILE *f = fopen(d.file.c_str(), "rb");
				c->own = (uint8_t *)calloc(1, len ? len : 1);
				bool ok = f && fseek(f, (long)d.offset, SEEK_SET) == 0 && fread(c->own, 1, len, f) == len;
				if (f) fclose(f);
				if (!ok) { const_deleter(&c->m); raise(SK_E_IO, "Cannot read the tensor '%s' from '%s'", d.name.c_str(), d.file.c_str()); }
				c->m.dl_tensor.data = c->own;
				t = b.constant(c);
			}
		} else {
			if (!d.data.empty() && d.data.size() < need) { const_deleter(&c->m); raise(SK_E_IO, "The tensor '%s' has fewer bytes than its dimensions say", d.name.c_str()); }
			c->own = (uint8_t *)calloc(1, need ? need : 1);   /* no data: zeros */
			if (!d.data.empty()) memcpy(c->own, d.data.data(), need);
			c->m.dl_tensor.data = c->own;
			t = b.constant(c);
		}
		SV s;
		if (small_ints(t, s)) return Val(s);
		return Val(t);
	}

	/* an SV, a constant or an expression as something the primitives accept */
	Ref tensor(const Val &v)
	{
		if (v.k == Val::EXPR) return v.e;
		if (!v.vec()) raise(SK_E_BACKEND, "An optional input that is absent is used");
		int dt = v.s.dt >= 0 ? v.s.dt : SK_INT64;
		if (v.s.known()) {
			std::vector<int64_t> items;
			for (const Item &i : v.s.items) items.push_back(i.v);
			if (!(small_int_dtype(dt) || dt == SK_UINT64 || dt == SK_BOOL)) return b.cast(b.ints(items, v.s.scalar), dt);
			std::vector<int64_t> shape;
			if (!v.s.scalar) shape.push_back((int64_t)items.size());
			ConstTensor *c = const_new(dt, shape);
			size_t es = dtype_size(dt);
			c->own = (uint8_t *)calloc(1, items.empty() ? 1 : items.size() * es);
			for (size_t i = 0; i < items.size(); i++) memcpy(c->own + i * es, &items[i], es);   /* little endian: the value wrapped to the element size */
			c->m.dl_tensor.data = c->own;
			return b.constant(c);
		}
		if (v.s.scalar) return as_int64(v.s.items[0], dt);
		std::vector<Ref> parts;
		for (const Item &i : v.s.items) parts.push_back(i.is_int ? b.ints({ i.v }, false) : b.reshape(i.e, { 1 }));
		return cast_to(b.concat(parts, 0), dt);
	}

	Ref as_int64(const Item &i, int dt) { return i.is_int ? b.cast(b.ints({ i.v }, true), dt) : cast_to(i.e, dt); }
	Ref cast_to(const Ref &x, int dt) { return dtype(x) == dt ? x : b.cast(x, dt); }
	Ref as_expr(const Item &d) { return d.is_int ? b.ints({ d.v }, true) : d.e; }

	/* ---- the graph ---- */

	std::vector<const NodeD *> sorted(const std::vector<NodeD> &nodes)
	{
		std::unordered_map<std::string, size_t> producer;
		std::vector<char> state(nodes.size(), 0);
		std::vector<const NodeD *> out;

		for (size_t i = 0; i < nodes.size(); i++) for (const std::string &o : nodes[i].outputs) if (!o.empty()) producer[o] = i;
		for (size_t root = 0; root < nodes.size(); root++) {
			if (state[root]) continue;
			std::vector<std::pair<size_t, size_t>> stack{ { root, 0 } };
			state[root] = 1;
			while (!stack.empty()) {
				auto &top = stack.back();
				const NodeD &n = nodes[top.first];
				if (top.second < n.inputs.size()) {
					const std::string &in = n.inputs[top.second++];
					if (in.empty()) continue;
					auto p = producer.find(in);
					if (p != producer.end() && !state[p->second]) { state[p->second] = 1; stack.push_back({ p->second, 0 }); }
					continue;
				}
				out.push_back(&n);
				stack.pop_back();
			}
		}
		return out;
	}

	sk_graph *run(const char *const *keep_backend_note)
	{
		(void)keep_backend_note;
		for (const ValueInfoD &o : model.outputs) model.vinfo[o.name] = o;
		for (auto &e : model.inits) vals[e.first] = constant(e.second);
		for (const ValueInfoD &i : model.inputs) {
			if (vals.count(i.name)) continue;   /* an initializer with a default: a constant here */
			if (i.dtype < 0) raise(SK_E_BACKEND, "The input '%s' has an element type that libskein does not know (ONNX type %d)", i.name.c_str(), i.onnx_type);
			std::vector<sk_dim> d(i.shape.size());
			for (size_t k = 0; k < i.shape.size(); k++) {
				memset(&d[k], 0, sizeof d[k]);
				d[k].value = i.shape[k].known ? i.shape[k].v : -1;
				d[k].name = i.shape[k].named ? i.shape[k].name.c_str() : nullptr;
			}
			sk_expr *e = nullptr;
			if (sk_input(b.ctx, i.name.c_str(), (sk_dtype)i.dtype, i.has_shape ? (int32_t)d.size() : -1, d.data(), &e) != SK_OK) raise_last();
			vals[i.name] = Val(Ref(e));
		}
		for (const NodeD *n : sorted(model.nodes)) node(*n);
		std::vector<Ref> keep;
		std::vector<sk_named_expr> outs;
		for (const ValueInfoD &o : model.outputs) {
			keep.push_back(tensor(value(o.name)));
			outs.push_back({ o.name.c_str(), keep.back().p });
		}
		sk_graph *g = nullptr;
		if (sk_graph_create(b.ctx, outs.data(), outs.size(), nullptr, 0, &g) != SK_OK) raise_last();
		return g;
	}

	void node(const NodeD &n)
	{
		std::vector<Val> in;
		for (const std::string &name : n.inputs) in.push_back(name.empty() ? Val() : value(name));
		std::vector<Val> out;
		bool mapped = false;
		if ((n.domain.empty() || n.domain == "ai.onnx") && (n.op == "If" || n.op == "Loop")) {   /* cond and while_loop; what they cannot express stays an opaque node */
			auto saved = vals;
			try { mapped = control(n, in, out); }
			catch (const Fail &) { vals = saved; mapped = false; clear_error(); }
		} else if (n.domain.empty() || n.domain == "ai.onnx") mapped = standard(n, in, out);
		else if (n.domain == "com.microsoft") mapped = microsoft(n, in, out);
		if (!mapped) out = opaque(n, in);
		for (size_t k = 0; k < n.outputs.size(); k++) {
			if (!n.outputs[k].empty() && k < out.size() && !out[k].none()) vals[n.outputs[k]] = maybe_fold(out[k], in);
		}
	}

	/* a subgraph (If's branch, Loop's body): its nodes over the enclosing scope's values and its inputs (formal); its outputs */
	std::vector<Ref> subgraph(const Attr *g, const std::vector<Val> &formal, const char *what)
	{
		if (!g || g->type != A_GRAPH) raise(SK_E_BACKEND, "%s without its graph", what);
		ModelD sub;
		Parser p;
		p.path = path; p.dir = dir;
		pbr r = { (const uint8_t *)g->g.data(), (const uint8_t *)g->g.data() + g->g.size(), false };
		p.graph(r, sub);
		if (sub.inputs.size() != formal.size()) raise(SK_E_BACKEND, "%s has %zu inputs, %zu expected", what, sub.inputs.size(), formal.size());
		for (auto &e : sub.inits) vals[e.first] = constant(e.second);
		for (size_t k = 0; k < formal.size(); k++) vals[sub.inputs[k].name] = formal[k];
		for (auto &kv : sub.vinfo) model.vinfo.insert(kv);
		for (const ValueInfoD &o : sub.outputs) model.vinfo.insert({ o.name, o });
		for (const NodeD *n : sorted(sub.nodes)) node(*n);
		std::vector<Ref> outs;
		for (const ValueInfoD &o : sub.outputs) outs.push_back(tensor(value(o.name)));
		return outs;
	}

	/* If as cond, Loop (without scan outputs) as while_loop; false: not one of them */
	bool control(const NodeD &n, const std::vector<Val> &in, std::vector<Val> &out)
	{
		auto pred_of = [&](const Ref &c) { return b.reshape(dtype(c) == SK_BOOL ? c : b.cast(c, SK_BOOL), {}); };
		std::vector<sk_expr *> res;
		if (n.op == "If") {
			auto saved = vals;
			std::vector<Ref> t = subgraph(attr(n.attrs, "then_branch"), {}, "If's then_branch");
			vals = saved;
			std::vector<Ref> f = subgraph(attr(n.attrs, "else_branch"), {}, "If's else_branch");
			vals = saved;
			if (t.size() != f.size() || t.empty()) raise(SK_E_BACKEND, "If: the branches give %zu and %zu values", t.size(), f.size());
			std::vector<sk_expr *> tp, fp;
			for (size_t k = 0; k < t.size(); k++) { tp.push_back(t[k].p); fp.push_back(f[k].p); }
			Ref pr = pred_of(T(in, 0));
			res.assign(t.size(), nullptr);
			if (sk_cond(b.ctx, pr.p, tp.data(), fp.data(), t.size(), nullptr, 0, nullptr, res.data()) != SK_OK) raise_last();
		} else {
			size_t nv = in.size() >= 2 ? in.size() - 2 : 0;
			Ref m = in.size() > 0 && !in[0].none() ? T(in, 0) : Ref(), c0 = in.size() > 1 && !in[1].none() ? pred_of(T(in, 1)) : b.full({}, true, SK_BOOL);
			int64_t mt = -1;
			if (m && is_tensor(m)) { Opd v = tensor_scalar(m); mt = v.kind == 2 ? v.i : -1; if (mt < 0) mt = -1; }
			std::vector<Ref> init{ b.full({}, 0, SK_INT64), c0 }, params;
			for (size_t k = 0; k < nv; k++) init.push_back(T(in, 2 + k));
			std::vector<Val> formal;
			for (size_t k = 0; k < init.size(); k++) {
				Info inf(init[k]);
				std::vector<sk_dim> d((size_t)std::max(inf.i.ndim, 0));
				for (size_t a = 0; a < d.size(); a++) { memset(&d[a], 0, sizeof d[a]); d[a].value = inf.i.dims[a].value; }
				std::string name = "loop." + std::to_string(serial++) + "." + std::to_string(k);
				sk_expr *e = nullptr;
				if (sk_input(b.ctx, name.c_str(), (sk_dtype)inf.i.dtype, inf.i.ndim, d.data(), &e) != SK_OK) raise_last();
				params.push_back(Ref(e));
				formal.push_back(Val(params.back()));
			}
			auto saved = vals;
			std::vector<Ref> o = subgraph(attr(n.attrs, "body"), formal, "Loop's body");
			vals = saved;
			if (o.size() < 1 + nv) raise(SK_E_BACKEND, "Loop: its body gives %zu values for %zu carried", o.size(), nv);
			if (o.size() > 1 + nv) {   /* scan outputs: a scan of the constant trip count, when the condition cannot stop it early (passed through, true) */
				bool cond_true = in.size() < 2 || in[1].none() || (is_tensor(T(in, 1)) && tensor_scalar(T(in, 1)).i != 0);
				if (mt < 0 || !cond_true || o[0].p != params[1].p)
					raise(SK_E_BACKEND, "Loop with scan outputs whose trip count is not a constant or whose condition may stop it early (its results would grow with the iterations)");
				std::vector<Ref> body{ b.add(params[0], 1), params[1] };
				for (size_t k = 1; k < o.size(); k++) body.push_back(o[k]);
				std::vector<sk_expr *> bp, pp, ip;
				for (const Ref &r : body) bp.push_back(r.p);
				for (size_t k = 0; k < params.size(); k++) { pp.push_back(params[k].p); ip.push_back(init[k].p); }
				res.assign(bp.size(), nullptr);
				if (sk_scan(b.ctx, bp.data(), bp.size(), pp.data(), pp.size(), nullptr, 0, ip.data(), nullptr, mt, 0, res.data()) != SK_OK) raise_last();
				sk_expr_release(res[0]); sk_expr_release(res[1]);   /* (the counter and the condition) */
				res.erase(res.begin(), res.begin() + 2);
				out.clear();
				for (sk_expr *e : res) out.push_back(Val(Ref(e)));
				return true;
			}
			std::vector<Ref> next{ b.add(params[0], 1), pred_of(o[0]) };
			for (size_t k = 0; k < nv; k++) next.push_back(o[1 + k]);
			Ref pr = m && mt < 0 ? b.where(params[1], b.less(params[0], b.cast(b.reshape(m, {}), SK_INT64)), params[1]) : params[1];
			std::vector<sk_expr *> np, pp, ip;
			for (size_t k = 0; k < next.size(); k++) { np.push_back(next[k].p); pp.push_back(params[k].p); ip.push_back(init[k].p); }
			res.assign(next.size(), nullptr);
			if (sk_while_loop(b.ctx, pr.p, np.data(), pp.data(), np.size(), ip.data(), mt, res.data()) != SK_OK) raise_last();
			sk_expr_release(res[0]); sk_expr_release(res[1]);   /* (the counter and the condition) */
			res.erase(res.begin(), res.begin() + 2);
		}
		out.clear();
		for (sk_expr *e : res) out.push_back(Val(Ref(e)));
		return true;
	}

	/* a node whose operands are all constants is computed now, once (weights that are transposed or reshaped in the model are not redone at every run) */
	Val maybe_fold(const Val &v, const std::vector<Val> &in)
	{
		if (!fold || v.k != Val::EXPR || is_tensor(v.e)) return v;
		for (const Val &i : in) {
			if (i.k == Val::EXPR && !is_tensor(i.e)) return v;
			if (i.vec() && !i.s.known()) return v;
		}
		Info inf(v.e);
		if (inf.i.ndim == 0 || !strcmp(inf.i.op_name, "result")) return v;
		int64_t count = 1;
		for (int a = 0; a < inf.i.ndim; a++) { if (inf.i.dims[a].value < 0 || __builtin_mul_overflow(count, inf.i.dims[a].value, &count)) return v; }
		if (inf.i.ndim < 0 || count > (1 << 27) || count < 64) return v;   /* small results stay expressions (shape arithmetic); huge ones are not worth keeping */
		folded++;
		sk_named_expr ne = { "v", v.e.p };
		sk_graph *g = nullptr;
		DLManagedTensorVersioned *res = nullptr;
		if (sk_graph_create(b.ctx, &ne, 1, nullptr, 0, &g) != SK_OK) raise_last();
		sk_status st = sk_run_sync(g, nullptr, 0, nullptr, &res, 1);
		sk_graph_release(g);
		if (st != SK_OK) raise_last();
		res->flags |= DLPACK_FLAG_BITMASK_READ_ONLY;   /* read-only: a plan bakes it into its session instead of uploading it at every run */
		sk_expr *e = nullptr;
		if (sk_constant(b.ctx, res, &e) != SK_OK) { if (res->deleter) res->deleter(res); raise_last(); }
		return Val(Ref(e));
	}

	/* ---- nodes with a decomposition, and opaque nodes ---- */

	struct OutSpec { bool used = false; int dtype = -1; bool has_shape = false; std::vector<int64_t> dims; };

	static OutSpec spec_of(B &bb, const Ref &x)
	{
		OutSpec o;
		Info inf(x);
		o.used = true;
		o.dtype = inf.i.dtype;
		if (inf.i.ndim >= 0) { o.has_shape = true; for (int a = 0; a < inf.i.ndim; a++) o.dims.push_back(inf.i.dims[a].value >= 0 ? inf.i.dims[a].value : -1); }
		(void)bb;
		return o;
	}

	std::vector<Val> external(const NodeD &n, const std::vector<Val> &in, const std::vector<OutSpec> &specs, int64_t op_set, Decomposer dec)
	{
		NodeData *nd = new NodeData;
		std::vector<Ref> ops;
		std::vector<sk_operand> vals_;
		std::vector<int64_t> pres;
		size_t nout = n.outputs.size();
		std::vector<sk_dtype> dts(nout ? nout : 1, SK_DTYPE_UNKNOWN);
		std::vector<int32_t> nds(nout ? nout : 1, -1);
		std::vector<std::vector<int64_t>> dims(nout ? nout : 1);
		std::vector<const int64_t *> dimp(nout ? nout : 1, nullptr);
		std::string key = "onnx-node:" + n.op + ":" + std::to_string(op_set);
		sk_attr at[6];

		nd->decompose = dec;
		nd->op = n.op;
		nd->attrs = n.attrs;
		try {
			for (const Val &v : in) {
				nd->present.push_back(!v.none());
				pres.push_back(!v.none());
				if (!v.none()) ops.push_back(tensor(v));
			}
		} catch (...) { delete nd; throw; }
		for (const Ref &r : ops) { sk_operand x; memset(&x, 0, sizeof x); x.kind = SK_OPERAND_EXPR; x.u.expr = r.p; vals_.push_back(x); }
		for (size_t k = 0; k < nout; k++) {
			if (k < specs.size() && specs[k].used && !n.outputs[k].empty()) {
				dts[k] = (sk_dtype)specs[k].dtype;
				if (specs[k].has_shape && specs[k].dims.size() <= SK_MAX_NDIM) { nds[k] = (int32_t)specs[k].dims.size(); dims[k] = specs[k].dims; }
			}
			dimp[k] = dims[k].data();
		}
		memset(at, 0, sizeof at);
		at[0].name = "onnx_op"; at[0].kind = SK_ATTR_STRING; at[0].u.s = n.op.c_str();
		at[1].name = "onnx_domain"; at[1].kind = SK_ATTR_STRING; at[1].u.s = n.domain.c_str();
		at[2].name = "onnx_opset"; at[2].kind = SK_ATTR_INT; at[2].u.i = op_set;
		at[3].name = "onnx_present"; at[3].kind = SK_ATTR_INTS; at[3].u.ints.data = pres.data(); at[3].u.ints.count = pres.size();
		at[4].name = "onnx_noutputs"; at[4].kind = SK_ATTR_INT; at[4].u.i = (int64_t)nout;
		at[5].name = "onnx_node"; at[5].kind = SK_ATTR_BYTES; at[5].u.bytes.data = n.raw.data(); at[5].u.bytes.size = n.raw.size();
		sk_external_def def;
		memset(&def, 0, sizeof def);
		def.struct_size = sizeof def;
		def.name = n.op.c_str();
		def.key = key.c_str();
		def.attrs = at;
		def.nattrs = 6;
		def.noutputs = nout;
		def.output_dtypes = dts.data();
		def.output_ndims = nds.data();
		def.output_dims = dimp.data();
		def.user_data = nd;
		def.free_user_data = node_free;
		std::vector<sk_expr *> outs(nout ? nout : 1, nullptr);
		if (external_decomposable(b.ctx, &def, dec ? node_decompose : nullptr, vals_.data(), vals_.size(), outs.data(), nout) != SK_OK) { delete nd; raise_last(); }   /* a failed call does not take user_data */
		std::vector<Val> r;
		for (size_t k = 0; k < nout; k++) r.push_back(Val(Ref(outs[k])));
		return r;
	}

	std::vector<Val> composite(const NodeD &n, const std::vector<Val> &in, Decomposer dec, const std::vector<OutSpec> &outs, int64_t op_set)
	{
		return external(n, in, outs, op_set, dec);
	}

	std::vector<Val> opaque(const NodeD &n, const std::vector<Val> &in)
	{
		std::vector<OutSpec> outs;
		for (const std::string &oname : n.outputs) {
			OutSpec o;
			if (oname.empty()) { outs.push_back(o); continue; }
			auto vi = model.vinfo.find(oname);
			if (vi == model.vinfo.end() && n.domain.empty() && SAME_TYPE.count(n.op) && !in.empty() && !in[0].none()) {   /* elementwise: the type of the operand */
				outs.push_back(spec_of(b, tensor(in[0])));
				continue;
			}
			if (vi == model.vinfo.end() || vi->second.dtype < 0)
				raise(SK_E_BACKEND, "The operator %s::%s (node '%s') has no mapping to primitives, and the model does not say the type of its result '%s', which an opaque node needs. Run onnx.shape_inference.infer_shapes() on the model first.",
					n.domain.c_str(), n.op.c_str(), n.name.c_str(), oname.c_str());
			o.used = true;
			o.dtype = vi->second.dtype;
			o.has_shape = vi->second.has_shape;
			for (const DimD &d : vi->second.shape) o.dims.push_back(d.known ? d.v : -1);
			outs.push_back(o);
		}
		/* the opset of the node's domain, else the default domain's (as php-skein's importer chose it) */
		auto it = model.opsets.find(n.domain);
		if (it == model.opsets.end()) it = model.opsets.find("");
		return external(n, in, outs, it != model.opsets.end() ? it->second : 13, nullptr);
	}

	std::vector<OutSpec> same_as_first(const std::vector<Val> &in, size_t nout)
	{
		std::vector<OutSpec> o(nout);
		if (nout) o[0] = spec_of(b, tensor(in.at(0)));
		return o;
	}

	std::vector<OutSpec> layer_norm_outputs(const std::vector<Val> &in, const Attrs &a)
	{
		OutSpec x = spec_of(b, tensor(in.at(0))), st = x;
		int64_t axis = ai(a, "axis", -1);
		if (axis < 0) axis += (int64_t)x.dims.size();
		for (size_t i = (size_t)std::max<int64_t>(axis, 0); i < st.dims.size(); i++) st.dims[i] = 1;
		st.dtype = SK_FLOAT32;
		return { x, st, st };
	}

	std::vector<OutSpec> gqa_outputs(const std::vector<Val> &in, const Attrs &a, size_t nout)
	{
		OutSpec q = spec_of(b, tensor(in.at(0)));
		std::vector<OutSpec> o{ q };
		Ref pk = in.size() > 3 && !in[3].none() ? tensor(in[3]) : Ref();
		int64_t kvh = ai(a, "kv_num_heads", 0), heads = ai(a, "num_heads", 1), hs;
		Info pki = pk ? Info(pk) : Info(tensor(in[0]));
		if (pk && pki.i.ndim == 4 && pki.i.dims[3].value >= 0) hs = pki.i.dims[3].value;
		else { if (q.dims.size() < 3 || heads == 0) raise(SK_E_VALUE, "GroupQueryAttention: the query must be [batch, sequence, hidden]"); hs = q.dims[2] / heads; }
		OutSpec present;
		present.used = true;
		present.dtype = q.dtype;
		present.has_shape = true;
		present.dims = { q.dims.empty() ? -1 : q.dims[0], kvh, shared_kv && pk && pki.i.ndim == 4 && pki.i.dims[2].value >= 0 ? pki.i.dims[2].value : -1, hs };
		o.push_back(present);
		o.push_back(present);
		while (o.size() < nout) o.push_back(OutSpec());
		return o;
	}

	/* ---- operator mappings ---- */

	Ref T(const std::vector<Val> &in, size_t i) { if (i >= in.size() || in[i].none()) raise(SK_E_BACKEND, "A required input of a node is missing"); return tensor(in[i]); }
	bool has(const std::vector<Val> &in, size_t i) { return i < in.size() && !in[i].none(); }

	bool standard(const NodeD &n, const std::vector<Val> &in, std::vector<Val> &out)
	{
		const std::string &op = n.op;
		const Attrs &a = n.attrs;
		int64_t os = opset("");
		auto one = [&](const Ref &r) { out = { Val(r) }; return true; };
		auto onev = [&](const Val &v) { out = { v }; return true; };

		if (op == "Identity" || op == "Dropout") { out = { in.at(0), Val() }; return true; }
		if (op == "Constant") return onev(constant_node(a));
		if (op == "Add" || op == "Sub" || op == "Mul") return onev(arith(op, in.at(0), in.at(1)));
		if (op == "Div") return onev(divide(in.at(0), in.at(1)));
		if (op == "Pow") return one(b.bin("pow", T(in, 0), T(in, 1)));
		if (op == "Neg") {
			if (in.at(0).vec() && in[0].s.known()) { SV s = in[0].s; for (Item &i : s.items) i.v = -i.v; return onev(Val(s)); }
			return one(b.un("neg", T(in, 0)));
		}
		static const std::map<std::string, const char *> unary = { { "Exp", "exp" }, { "Log", "log" }, { "Sqrt", "sqrt" }, { "Sin", "sin" }, { "Cos", "cos" }, { "Tanh", "tanh" },
			{ "Erf", "erf" }, { "Sigmoid", "sigmoid" }, { "Reciprocal", "reciprocal" } };
		auto u = unary.find(op);
		if (u != unary.end()) return one(b.un(u->second, T(in, 0)));
		if (op == "Abs") {
			Ref x = T(in, 0);
			int dt = dtype(x);
			return one(dt >= SK_UINT2 && dt <= SK_UINT64 ? x : b.where(b.less(x, int64_t(0)), b.un("neg", x), x));
		}
		if (op == "Relu") return one(b.maximum(T(in, 0), int64_t(0)));
		if (op == "LeakyRelu") { Ref x = T(in, 0); return one(b.where(b.less(x, int64_t(0)), b.mul(x, af(a, "alpha", 0.01)), x)); }
		if (op == "Gelu") return one(b.apply("gelu", { T(in, 0) }, { Builder::a_bool("approximate", as(a, "approximate", "none") == "tanh") }));
		if (op == "Clip") return one(clip(in, a, os));
		if (op == "Not") return one(b.equal(T(in, 0), false));
		if (op == "And" || op == "BitwiseAnd") return one(b.bin("bitwise_and", T(in, 0), T(in, 1)));
		if (op == "Or" || op == "BitwiseOr") return one(b.bin("bitwise_or", T(in, 0), T(in, 1)));
		if (op == "Xor" || op == "BitwiseXor") return one(b.bin("bitwise_xor", T(in, 0), T(in, 1)));
		if (op == "Equal") return one(b.equal(T(in, 0), T(in, 1)));
		if (op == "Less") return one(b.less(T(in, 0), T(in, 1)));
		if (op == "Greater") return one(b.less(T(in, 1), T(in, 0)));
		if (op == "LessOrEqual") return one(b.equal(b.less(T(in, 1), T(in, 0)), false));
		if (op == "GreaterOrEqual") return one(b.equal(b.less(T(in, 0), T(in, 1)), false));
		if (op == "Where") return one(b.where(T(in, 0), T(in, 1), T(in, 2)));
		if (op == "Max") return one(variadic(in, [&](const Ref &x, const Ref &y) { return b.maximum(x, y); }));
		if (op == "Min") return one(variadic(in, [&](const Ref &x, const Ref &y) { return b.where(b.less(y, x), y, x); }));
		if (op == "Sum") return one(variadic(in, [&](const Ref &x, const Ref &y) { return b.add(x, y); }));
		if (op == "Mean") return one(b.div(variadic(in, [&](const Ref &x, const Ref &y) { return b.add(x, y); }), (int64_t)in.size()));
		if (op == "Mod") return one(mod(in.at(0), in.at(1), ai(a, "fmod", 0)));
		if (op == "MatMul") return one(b.matmul(T(in, 0), T(in, 1)));
		if (op == "Gemm") return one(gemm(in, a));
		if (op == "Cast") return onev(cast(in.at(0), onnx_dtype(ai(a, "to", 0))));
		if (op == "CastLike") return onev(cast(in.at(0), dtype(T(in, 1))));
		if (op == "Shape") return onev(shape_op(in.at(0), a));
		if (op == "Size") return onev(size_op(in.at(0)));
		if (op == "ConstantOfShape") return one(constant_of_shape(in.at(0), a));
		if (op == "Range") return one(range(in));
		if (op == "Reshape") return onev(reshape_op(in.at(0), in.at(1), ai(a, "allowzero", 0)));
		if (op == "Transpose") {
			Ref x = T(in, 0);
			const std::vector<int64_t> *p = aints(a, "perm");
			std::vector<int64_t> perm;
			if (p) perm = *p; else for (int i = ndim(x) - 1; i >= 0; i--) perm.push_back(i);
			return one(b.permute(x, perm));
		}
		if (op == "Unsqueeze") { std::vector<int64_t> ax; bool h = axes_arg(in, a, 1, os >= 13, ax); return onev(unsqueeze(in.at(0), h ? &ax : nullptr)); }
		if (op == "Squeeze") { std::vector<int64_t> ax; bool h = axes_arg(in, a, 1, os >= 13, ax); return onev(squeeze(in.at(0), h ? &ax : nullptr)); }
		if (op == "Flatten") return one(flatten(T(in, 0), ai(a, "axis", 1)));
		if (op == "Expand") return one(expand(in.at(0), in.at(1)));
		if (op == "Gather") return onev(gather(in.at(0), in.at(1), ai(a, "axis", 0)));
		if (op == "Slice") return onev(slice_op(in, a, os));
		if (op == "Concat") { if (!attr(a, "axis")) raise(SK_E_BACKEND, "Concat without an axis"); return onev(concat_op(in, ai(a, "axis", 0))); }
		if (op == "Split") { for (const Ref &r : split(in, a, n, os)) out.push_back(Val(r)); return true; }
		if (op == "Tile") return one(tile(T(in, 0), in.at(1)));
		if (op == "Pad") return one(pad_op(in, a, os));
		if (op == "ReduceSum" || op == "ReduceMean" || op == "ReduceMax" || op == "ReduceMin" || op == "ReduceProd" || op == "ReduceL1" || op == "ReduceL2" || op == "ReduceSumSquare" || op == "ReduceLogSumExp")
			return one(reduce(op, in, a, os));
		if (op == "ArgMax" || op == "ArgMin") return one(argmax(T(in, 0), ai(a, "axis", 0), ai(a, "keepdims", 1) != 0, op == "ArgMin"));
		if (op == "Softmax" || op == "LogSoftmax") return one(softmax_op(T(in, 0), ai(a, "axis", os >= 13 ? -1 : 1), op == "LogSoftmax", os));
		if (op == "LayerNormalization") {
			if (os < 17) return false;
			out = composite(n, in, LayerNormalization, layer_norm_outputs(in, a), os);
			return true;
		}
		if (op == "SimplifiedLayerNormalization") { out = composite(n, in, SimplifiedLayerNormalization, same_as_first(in, n.outputs.size()), os); return true; }
		if (op == "IsNaN") { Ref x = T(in, 0); return one(b.equal(b.equal(x, x), false)); }
		if (op == "Sign") { Ref x = T(in, 0); return one(b.where(b.less(int64_t(0), x), int64_t(1), b.where(b.less(x, int64_t(0)), int64_t(-1), int64_t(0)))); }
		if (op == "BitShift") {
			Ref x = T(in, 0), y = T(in, 1);
			return one(b.bin(as(a, "direction", "LEFT") == "LEFT" ? "bitwise_left_shift" : "bitwise_right_shift", x, y));
		}
		return elementwise(op, in, a, out) || more(n, in, out, os) || vision(n, in, out);
	}

	/* ---- the operators that used to be opaque nodes: compositions of primitives and named operations ---- */

	Ref floor_(const Ref &x) { return is_float_dt(x) ? b.bin("floor_divide", x, 1.0) : x; }
	static bool is_float_dt(const Ref &x) { int d = dtype(x); return d == SK_FLOAT16 || d == SK_FLOAT32 || d == SK_FLOAT64 || d == SK_BFLOAT16; }
	Ref abs_(const Ref &x) { return b.where(b.less(x, int64_t(0)), b.un("neg", x), x); }
	Ref min_(const Opd &x, const Opd &y) { return b.where(b.less(y, x), y, x); }
	/* round half to even */
	Ref round_(const Ref &x)
	{
		if (!is_float_dt(x)) return x;
		Ref f = floor_(x), d = b.sub(x, f);
		Ref up = b.add(f, 1.0);
		Ref even = b.add(f, b.bin("remainder", f, 2.0));   /* f, or f + 1 when f is odd */
		return b.where(b.less(0.5, d), up, b.where(b.less(d, 0.5), f, even));
	}

	/* atan: three halvings (atan x = 2 atan(x / (1 + sqrt(1 + x^2))): |t| <= tan(pi / 16)), then its series to t^23 (error below 1e-19 there); infinities:
	 * +-pi/2 (t = 0 after the first halving of an infinity would be NaN: inf / inf, so they are selected) */
	Ref atan_(const Ref &x)
	{
		Ref t = x;
		for (int k = 0; k < 3; k++) t = b.div(t, b.add(b.un("sqrt", b.add(b.mul(t, t), 1.0)), 1.0));
		Ref u = b.mul(t, t), p = b.full({}, 1.0 / 23, dtype(x));
		for (int j = 10; j >= 0; j--) p = b.add(b.mul(p, u), (j % 2 ? -1.0 : 1.0) / (2 * j + 1));
		Ref r = b.mul(b.mul(t, p), 8.0);
		return b.where(b.equal(x, INFINITY), 1.5707963267948966, b.where(b.equal(x, -INFINITY), -1.5707963267948966, r));
	}

	bool elementwise(const std::string &op, const std::vector<Val> &in, const Attrs &a, std::vector<Val> &out)
	{
		auto one = [&](const Ref &r) { out = { Val(r) }; return true; };
		if (op == "Floor") return one(floor_(T(in, 0)));
		if (op == "Ceil") { Ref x = T(in, 0); return one(is_float_dt(x) ? b.un("neg", floor_(b.un("neg", x))) : x); }
		if (op == "Round") return one(round_(T(in, 0)));
		if (op == "Softplus") return one(b.apply("softplus", { T(in, 0) }));
		if (op == "Softsign") { Ref x = T(in, 0); return one(b.div(x, b.add(abs_(x), 1.0))); }
		if (op == "Elu") { Ref x = T(in, 0); return one(b.where(b.less(x, 0.0), b.mul(b.sub(b.un("exp", x), 1.0), af(a, "alpha", 1.0)), x)); }
		if (op == "Selu") {
			Ref x = T(in, 0);
			double al = af(a, "alpha", 1.67326319217681884765625), ga = af(a, "gamma", 1.05070102214813232421875);
			return one(b.mul(b.where(b.less(0.0, x), x, b.mul(b.sub(b.un("exp", x), 1.0), al)), ga));
		}
		if (op == "Celu") { Ref x = T(in, 0); double al = af(a, "alpha", 1.0); return one(b.add(b.maximum(x, 0.0), min_(0.0, b.mul(b.sub(b.un("exp", b.div(x, al)), 1.0), al)))); }
		if (op == "HardSigmoid" || op == "HardSwish") {
			Ref x = T(in, 0);
			double al = op == "HardSwish" ? 1.0 / 6 : af(a, "alpha", 0.2), be = op == "HardSwish" ? 0.5 : af(a, "beta", 0.5);
			Ref h = min_(1.0, b.maximum(b.add(b.mul(x, al), be), 0.0));
			return one(op == "HardSwish" ? b.mul(x, h) : h);
		}
		if (op == "Mish") { Ref x = T(in, 0); return one(b.mul(x, b.un("tanh", b.apply("softplus", { x })))); }
		if (op == "ThresholdedRelu") { Ref x = T(in, 0); return one(b.where(b.less(af(a, "alpha", 1.0), x), x, 0.0)); }
		if (op == "PRelu") { Ref x = T(in, 0), sl = T(in, 1); return one(b.where(b.less(x, 0.0), b.mul(x, sl), x)); }
		if (op == "Tan") { Ref x = T(in, 0); return one(b.div(b.un("sin", x), b.un("cos", x))); }
		if (op == "Sinh" || op == "Cosh") { Ref x = T(in, 0), e = b.un("exp", x), f = b.un("exp", b.un("neg", x)); return one(b.mul(op == "Sinh" ? b.sub(e, f) : b.add(e, f), 0.5)); }
		if (op == "Asinh") { Ref x = T(in, 0); return one(b.un("log", b.add(x, b.un("sqrt", b.add(b.mul(x, x), 1.0))))); }
		if (op == "Acosh") { Ref x = T(in, 0); return one(b.un("log", b.add(x, b.un("sqrt", b.sub(b.mul(x, x), 1.0))))); }
		if (op == "Atanh") { Ref x = T(in, 0); return one(b.mul(b.un("log", b.div(b.add(x, 1.0), b.sub(1.0, x))), 0.5)); }
		if (op == "Atan") return one(atan_(T(in, 0)));
		if (op == "Asin" || op == "Acos") {   /* asin x = atan(x / sqrt(1 - x^2)) (|x| = 1: +-inf, atan +-pi/2); acos = pi/2 - asin */
			Ref x = T(in, 0), as = atan_(b.div(x, b.un("sqrt", b.sub(1.0, b.mul(x, x)))));
			return one(op == "Asin" ? as : b.sub(1.5707963267948966, as));
		}
		if (op == "IsInf") {
			Ref x = T(in, 0);
			Ref p = b.equal(x, INFINITY), m = b.equal(x, -INFINITY);
			bool dp = ai(a, "detect_positive", 1) != 0, dn = ai(a, "detect_negative", 1) != 0;
			return one(dp && dn ? b.bin("bitwise_or", p, m) : dp ? p : dn ? m : b.less(x, x));
		}
		if (op == "Swish") { Ref x = T(in, 0); return one(b.mul(x, b.un("sigmoid", b.mul(x, af(a, "alpha", 1.0))))); }
		return false;
	}

	/* the elements along an axis moved last: [.., n] (and back: unlast) */
	Ref to_last(const Ref &x, int64_t axis)
	{
		int r = ndim(x);
		if (axis == r - 1) return x;
		std::vector<int64_t> p;
		for (int i = 0; i < r; i++) if (i != axis) p.push_back(i);
		p.push_back(axis);
		return b.permute(x, p);
	}
	Ref from_last(const Ref &x, int64_t axis)
	{
		int r = ndim(x);
		if (axis == r - 1) return x;
		std::vector<int64_t> p(r);
		for (int i = 0, k = 0; i < r; i++) p[i] = i == axis ? r - 1 : k++;
		return b.permute(x, p);
	}
	int64_t axis_of(int64_t axis, const Ref &x) { int r = ndim(x); if (axis < 0) axis += r; if (axis < 0 || axis >= r) raise(SK_E_VALUE, "An axis is out of range"); return axis; }

	/* constant integers of an input (an axis, k) */
	int64_t const_int(const std::vector<Val> &in, size_t i, const char *what)
	{
		SV v = sv_or_fail(in.at(i), what);
		if (v.items.empty() || !v.items[0].is_int) raise(SK_E_BACKEND, "%s must be a constant", what);
		return v.items[0].v;
	}

	/* a tensor's bytes seen as another dtype and shape: a view of the same mapping (or a copy of the bytes) */
	Ref reinterpret(const Ref &t, int dt, const std::vector<int64_t> &shape)
	{
		Info inf(t);
		const DLManagedTensorVersioned *m = inf.i.tensor;
		if (!m || !device_is_host(m->dl_tensor.device)) raise(SK_E_BACKEND, "A packed weight that is not a constant of the model");
		int64_t n = 1;
		for (int64_t d : shape) n *= d;
		uint64_t need = bytes_of(dt, n), have = bytes_of(inf.i.dtype, [&] { int64_t e = 1; for (int k = 0; k < inf.i.ndim; k++) e *= inf.i.dims[k].value; return e; }());
		if (need > have) raise(SK_E_VALUE, "A packed weight has fewer bytes than its dimensions say");
		const uint8_t *data = (const uint8_t *)m->dl_tensor.data + m->dl_tensor.byte_offset;
		ConstTensor *c = const_new(dt, shape);
		const sk_expr *e = t.p;
		if (e->origin_path && maps.count(e->origin_path) && maps[e->origin_path]->base == (const uint8_t *)m->dl_tensor.data) {
			FileMap *fm = maps[e->origin_path];
			fm->rc.fetch_add(1);
			c->map = fm;
			c->m.dl_tensor.data = fm->base;
			c->m.dl_tensor.byte_offset = m->dl_tensor.byte_offset;
			return b.constant(c, e->origin_path, e->origin_off);
		}
		c->own = (uint8_t *)malloc(need ? need : 1);
		memcpy(c->own, data, need);
		c->m.dl_tensor.data = c->own;
		return b.constant(c);
	}

	/* the dequantised weight [N, K] of MatMulNBits (any bits, zero points packed or of the scales' dtype, g_idx) */
	Ref nbits_dense(const std::vector<Val> &in, int64_t N, int64_t K, int64_t bits, int64_t block)
	{
		int64_t nb = (K + block - 1) / block, kp = nb * block;
		int cdt = bits == 4 ? SK_UINT4 : bits == 8 ? SK_UINT8 : bits == 2 ? SK_UINT2 : -1;
		if (cdt < 0) raise(SK_E_UNSUPPORTED, "MatMulNBits with %" PRId64 " bits", bits);
		Ref q = b.cast(reinterpret(T(in, 1), cdt, { N, kp }), SK_FLOAT32);
		Ref sc = b.cast(b.reshape(T(in, 2), { N, nb }), SK_FLOAT32);
		Ref z;   /* zero points: packed like B (UInt8), or of the scales' dtype; value = (q - zero) * scale */
		if (has(in, 3)) {
			Ref zp = T(in, 3);
			Info zi(zp);
			if (dtype(zp) == SK_UINT8) z = b.slice(b.cast(reinterpret(zp, cdt, { N, zi.i.dims[zi.i.ndim - 1].value * 8 / bits }), SK_FLOAT32), { Range(), Range{ Bound(0), Bound(nb), 1 } });
			else z = b.cast(b.reshape(zp, { N, nb }), SK_FLOAT32);
		}
		std::vector<int64_t> gi((size_t)kp);
		for (int64_t k = 0; k < kp; k++) gi[k] = k / block;
		Ref gidx = has(in, 4) ? b.cast(T(in, 4), SK_INT64) : b.ints(gi, false);
		Ref w = b.mul(z ? b.sub(q, b.take(z, gidx, 1)) : b.sub(q, (double)(1 << (bits - 1))), b.take(sc, gidx, 1));
		if (kp != K) w = b.slice(w, { Range(), Range{ Bound(0), Bound(K), 1 } });
		return w;
	}

	std::vector<int64_t> static_dims(const Ref &x, const char *what)
	{
		std::vector<int64_t> r;
		for (const Item &i : b.dims(x)) { if (!i.is_int) raise(SK_E_UNSUPPORTED, "%s of a dimension of unknown size", what); r.push_back(i.v); }
		return r;
	}
	/* the windows of x [N, C, D1 .. Dn] (padded with padv): [N, C, K, O1 .. On], K the kernel's offsets (row-major), O (osz) the output's sizes: one
	 * strided slice per offset (im2col) */
	Ref windows(Ref x, const std::vector<int64_t> &k, const std::vector<int64_t> &st, const std::vector<int64_t> &dil, const std::vector<int64_t> &pads, double padv,
		std::vector<int64_t> &osz, const char *what)
	{
		Items o;
		Ref r = windows(x, k, st, dil, pads, padv, o, what);
		osz.clear();
		for (const Item &i : o) osz.push_back(known(i, what));
		return r;
	}
	/* (the same with the output's sizes as Items: a spatial axis of unknown size (a sequence's length) gives a symbolic one) */
	Ref windows(Ref x, const std::vector<int64_t> &k, const std::vector<int64_t> &st, const std::vector<int64_t> &dil, const std::vector<int64_t> &pads, double padv,
		Items &osz, const char *what)
	{
		Items d = b.dims(x);
		const size_t n = k.size();
		if (d.size() != n + 2) raise(SK_E_VALUE, "%s: an input of %zu dimensions for a kernel of %zu", what, d.size(), n);
		bool any = false;
		for (int64_t p : pads) any = any || p;
		if (any) {
			std::vector<int64_t> w(2 * (n + 2), 0);
			for (size_t a = 0; a < n; a++) { w[2 * (a + 2)] = pads[a]; w[2 * (a + 2) + 1] = pads[a + n]; }
			x = float_dtype(dtype(x)) ? b.pad(x, w, padv) : b.pad(x, w, (int64_t)padv);
		}
		osz.assign(n, Item(0));
		for (size_t a = 0; a < n; a++) {
			const int64_t extra = pads[a] + pads[a + n] - dil[a] * (k[a] - 1) - 1;
			if (d[a + 2].is_int) {
				osz[a] = Item((d[a + 2].v + extra) / st[a] + 1);
				if (osz[a].v < 1) raise(SK_E_VALUE, "%s: the kernel is larger than the padded input", what);
			} else {
				Ref span = b.add(d[a + 2].opd(), extra);
				osz[a] = Item(b.add(st[a] == 1 ? span : b.bin("floor_divide", span, st[a]), int64_t(1)));
			}
		}
		int64_t K = 1;
		for (int64_t v : k) K *= v;
		Items one{ d[0], d[1], Item(1) };
		for (const Item &o : osz) one.push_back(o);
		std::vector<Ref> parts;
		for (int64_t q = 0; q < K; q++) {
			std::vector<Range> rg(n + 2);
			for (size_t a = n, r = (size_t)q; a-- > 0; r /= (size_t)k[a]) {
				const int64_t s0 = (int64_t)(r % (size_t)k[a]) * dil[a];
				rg[a + 2].start = Bound(s0);
				/* the last window's start plus one: s0 + st (osz - 1) + 1 */
				rg[a + 2].stop = osz[a].is_int ? Bound(s0 + st[a] * (osz[a].v - 1) + 1)
				                               : Bound(Item(b.add(b.mul(b.sub(osz[a].opd(), int64_t(1)), st[a]), s0 + 1)));
				rg[a + 2].step = st[a];
			}
			parts.push_back(b.reshape(b.slice(x, rg), one));
		}
		return parts.size() == 1 ? parts[0] : b.concat(parts, 2);
	}
	/* the convolution of x [N, C, D..] (N and D may be symbolic) with w [M, C / g, k..] and bias [M] (or none): the windows of x [N, C, K, P], then one
	 * product for all groups ([g, M / g, Cg K] times [N, g, Cg K, P]); a depthwise one (one channel in and out per group: Mamba's, a ConvNeXt's) is
	 * products and a sum over the K taps */
	Ref conv_nd(const Ref &x, const Ref &w, const Ref &bias, const std::vector<int64_t> &st, const std::vector<int64_t> &dil, const std::vector<int64_t> &pads, int64_t g)
	{
		Items dxi = b.dims(x);
		std::vector<int64_t> dw = static_dims(w, "Conv"), k(dw.begin() + 2, dw.end());
		if (dxi.size() < 3 || !dxi[1].is_int) raise(SK_E_VALUE, "Conv: the number of input channels must be known");
		const int64_t C = dxi[1].v, M = dw[0], Cg = dw[1];
		const Item N = dxi[0];
		if (g < 1 || C != Cg * g || M % g) raise(SK_E_VALUE, "Conv: %" PRId64 " channels, %" PRId64 " per group of %" PRId64, C, Cg, g);
		int64_t K = 1;
		for (int64_t v : k) K *= v;
		Items osz;
		Ref cols = windows(x, k, st, dil, pads, 0.0, osz, "Conv");
		Item P(1);
		for (const Item &o : osz) P = P.is_int && o.is_int ? Item(wmul(P.v, o.v)) : Item(b.mul(P.opd(), o.opd()));
		Ref y;
		if (g > 1 && Cg == 1 && M == g) y = b.sum1(b.mul(b.reshape(cols, { N, Item(C), Item(K), P }), b.reshape(w, { Item(M), Item(K), Item(1) })), 2, false);
		else y = b.matmul(b.reshape(w, { Item(g), Item(M / g), Item(Cg * K) }), b.reshape(cols, { N, Item(g), Item(Cg * K), P }));
		Items sy{ N, Item(M) };
		for (const Item &o : osz) sy.push_back(o);
		y = b.reshape(y, sy);
		if (bias) {
			Items sb{ Item(1), Item(M) };
			for (size_t q = 0; q < osz.size(); q++) sb.push_back(Item(1));
			y = b.add(y, b.reshape(bias, sb));
		}
		return y;
	}
	/* the pads of a convolution or pool (attribute pads, or auto_pad), its strides and dilations */
	void conv_geometry(const Attrs &a, const std::vector<int64_t> &d, const std::vector<int64_t> &k, std::vector<int64_t> &st, std::vector<int64_t> &dil, std::vector<int64_t> &pads, const char *what)
	{
		const size_t n = k.size();
		const std::vector<int64_t> *s_ = aints(a, "strides"), *d_ = aints(a, "dilations"), *p_ = aints(a, "pads");
		if (s_) st = *s_; else st.assign(n, 1);   /* (assign, not a conditional of temporaries: GCC 14 warns -Wfree-nonheap-object about that) */
		if (d_) dil = *d_; else dil.assign(n, 1);
		if (p_) pads = *p_; else pads.assign(2 * n, 0);
		if (st.size() != n || dil.size() != n || pads.size() != 2 * n) raise(SK_E_VALUE, "%s: strides, dilations or pads of another rank than the kernel's", what);
		std::string ap = as(a, "auto_pad", "NOTSET");
		if (ap == "VALID") pads.assign(2 * n, 0);
		else if (ap == "SAME_UPPER" || ap == "SAME_LOWER") {
			for (size_t q = 0; q < n; q++) {
				int64_t D = d[q + 2], o = (D + st[q] - 1) / st[q], tot = std::max<int64_t>(0, (o - 1) * st[q] + (k[q] - 1) * dil[q] + 1 - D);
				pads[q] = ap == "SAME_UPPER" ? tot / 2 : tot - tot / 2;
				pads[q + n] = tot - pads[q];
			}
		} else if (ap != "NOTSET") raise(SK_E_VALUE, "%s: auto_pad %s", what, ap.c_str());
		if (ai(a, "ceil_mode", 0) && strcmp(what, "MaxPool") && strcmp(what, "AveragePool")) raise(SK_E_VALUE, "%s with ceil_mode", what);
	}
	/* ceil_mode: the extra padding at the end of each axis that makes the last, partial window (one that starts inside the input or its padding at
	 * the start) an output */
	std::vector<int64_t> ceil_extra(const std::vector<int64_t> &d, const std::vector<int64_t> &k, const std::vector<int64_t> &st, const std::vector<int64_t> &dil,
		const std::vector<int64_t> &pads)
	{
		const size_t n = k.size();
		std::vector<int64_t> extra(n, 0);
		for (size_t q = 0; q < n; q++) {
			int64_t D = d[q + 2], span = D + pads[q] + pads[q + n] - dil[q] * (k[q] - 1) - 1;
			if (span < 0) continue;
			int64_t o = (span + st[q] - 1) / st[q] + 1;
			if ((o - 1) * st[q] >= D + pads[q]) o--;
			extra[q] = std::max<int64_t>(0, (o - 1) * st[q] + dil[q] * (k[q] - 1) + 1 - (D + pads[q] + pads[q + n]));
		}
		return extra;
	}

	/* numpy's einsum of one or two operands (more: pairwise, left to right): letters of both kept in the result are a batch, of both and not kept are
	 * summed by the product, of one only and not kept are summed first; "..." stands for the leading dimensions (aligned from the right). A letter
	 * twice in one operand is its diagonal */
	Ref einsum(std::vector<Ref> xs, std::string eq)
	{
		eq.erase(std::remove(eq.begin(), eq.end(), ' '), eq.end());
		size_t arrow = eq.find("->");
		std::string lhs = arrow == std::string::npos ? eq : eq.substr(0, arrow);
		std::vector<std::string> subs;
		for (size_t p = 0, q; ; p = q + 1) { q = lhs.find(',', p); subs.push_back(lhs.substr(p, q == std::string::npos ? q : q - p)); if (q == std::string::npos) break; }
		if (subs.size() != xs.size()) raise(SK_E_VALUE, "Einsum: %zu operands for an equation of %zu", xs.size(), subs.size());
		/* "...": the leading dimensions as capital letters (from the right: the shorter operand's are the last of them) */
		int ell = 0;
		for (size_t i = 0; i < xs.size(); i++) if (subs[i].find("...") != std::string::npos) ell = std::max(ell, ndim(xs[i]) - (int)subs[i].size() + 3);
		auto expand = [&](const std::string &sub, int nd) {
			size_t e = sub.find("...");
			if (e == std::string::npos) return sub;
			int k = nd - (int)sub.size() + 3;
			std::string caps;
			for (int c = ell - k; c < ell; c++) caps += (char)('A' + c);
			return sub.substr(0, e) + caps + sub.substr(e + 3);
		};
		for (size_t i = 0; i < xs.size(); i++) { subs[i] = expand(subs[i], ndim(xs[i])); if ((int)subs[i].size() != ndim(xs[i])) raise(SK_E_VALUE, "Einsum: '%s' for an operand of %d dimensions", subs[i].c_str(), ndim(xs[i])); }
		std::string out;
		if (arrow != std::string::npos) out = expand(eq.substr(arrow + 2), ell + (int)eq.substr(arrow + 2).size() - 3);
		else {   /* implicit: the letters that occur once, in order (the ellipsis first) */
			std::string all;
			for (auto &s_ : subs) all += s_;
			for (int c = 0; c < ell; c++) out += (char)('A' + c);
			for (char c = 'a'; c <= 'z'; c++) if (std::count(all.begin(), all.end(), c) == 1) out += c;
		}
		for (size_t i = 0; i < xs.size(); i++) {   /* a letter twice in one operand: the diagonal of its two dimensions (a product with the identity, summed) */
			for (size_t j2 = 1; j2 < subs[i].size(); j2++) {
				size_t j1 = subs[i].find(subs[i][j2]);
				if (j1 == j2) continue;
				std::vector<int64_t> d = static_dims(xs[i], "Einsum");
				if (d[j1] != d[j2]) raise(SK_E_VALUE, "Einsum: the diagonal of dimensions of sizes %" PRId64 " and %" PRId64, d[j1], d[j2]);
				Items s1(d.size(), Item(1)), s2(d.size(), Item(1));
				s1[j1] = Item(d[j1]); s2[j2] = Item(d[j2]);
				Ref r = b.arange((int64_t)0, d[j1], (int64_t)1, SK_INT64);
				Ref eye = b.cast(b.equal(b.reshape(r, s1), b.reshape(r, s2)), dtype(xs[i]));
				xs[i] = b.sum(b.mul(xs[i], eye), { (int64_t)j2 }, false);
				subs[i].erase(j2, 1);
				j2--;
			}
		}
		/* one operand: what is not kept summed, then the result's order */
		auto reduce_to = [&](Ref x, std::string sub, const std::string &keep) {
			std::vector<int64_t> ax;
			std::string rest;
			for (size_t q = 0; q < sub.size(); q++) { if (keep.find(sub[q]) == std::string::npos) ax.push_back((int64_t)q); else rest += sub[q]; }
			if (!ax.empty()) x = b.sum(x, ax, false);
			return std::make_pair(x, rest);
		};
		while (xs.size() > 1) {
			std::string later = out;
			for (size_t i = 2; i < subs.size(); i++) later += subs[i];
			/* letters of x0 or x1 that only it has and nothing later needs: summed now */
			auto [x0, s0] = reduce_to(xs[0], subs[0], later + subs[1]);
			auto [x1, s1] = reduce_to(xs[1], subs[1], later + s0);
			std::string batch, con, a_only, b_only;
			for (char c : s0) { if (s1.find(c) != std::string::npos) (later.find(c) != std::string::npos ? batch : con) += c; else a_only += c; }
			for (char c : s1) if (s0.find(c) == std::string::npos) b_only += c;
			auto perm = [&](const std::string &from, const std::string &to) { std::vector<int64_t> p; for (char c : to) p.push_back((int64_t)from.find(c)); return p; };
			/* (sizes as Items: a dimension of unknown size, a sequence's length, stays symbolic) */
			Items d0 = b.dims(x0), d1 = b.dims(x1);
			auto size = [&](const std::string &letters, const std::string &from, const Items &d) {
				Item z(1);
				for (char c : letters) { const Item &v = d[from.find(c)]; z = z.is_int && v.is_int ? Item(wmul(z.v, v.v)) : Item(b.mul(z.opd(), v.opd())); }
				return z;
			};
			auto wider = [](const Item &p, const Item &q) { return p.is_int && q.is_int ? Item(std::max(p.v, q.v)) : p.is_int && p.v == 1 ? q : p; };   /* a broadcast batch letter */
			Ref a2 = b.permute(x0, perm(s0, batch + a_only + con)), b2 = b.permute(x1, perm(s1, batch + con + b_only));
			Items ba, bb;
			for (char c : batch) { ba.push_back(d0[s0.find(c)]); bb.push_back(d1[s1.find(c)]); }
			Items sa = ba, sb = bb;
			sa.push_back(size(a_only, s0, d0)); sa.push_back(size(con, s0, d0));
			sb.push_back(size(con, s1, d1)); sb.push_back(size(b_only, s1, d1));
			Ref y = b.matmul(b.reshape(a2, sa), b.reshape(b2, sb));   /* [batch (broadcast), M, N] */
			Items sy;
			for (char c : batch) sy.push_back(wider(d0[s0.find(c)], d1[s1.find(c)]));
			for (char c : a_only) sy.push_back(d0[s0.find(c)]);
			for (char c : b_only) sy.push_back(d1[s1.find(c)]);
			xs.erase(xs.begin(), xs.begin() + 2);
			subs.erase(subs.begin(), subs.begin() + 2);
			xs.insert(xs.begin(), b.reshape(y, sy));
			subs.insert(subs.begin(), batch + a_only + b_only);
		}
		auto [x, s_] = reduce_to(xs[0], subs[0], out);
		for (char c : out) if (s_.find(c) == std::string::npos) raise(SK_E_VALUE, "Einsum: the result's letter '%c' is in no operand", c);
		std::vector<int64_t> p;
		for (char c : out) p.push_back((int64_t)s_.find(c));
		bool id = true;
		for (size_t q = 0; q < p.size(); q++) id = id && p[q] == (int64_t)q;
		return id ? x : b.permute(x, p);
	}

	bool vision(const NodeD &n, const std::vector<Val> &in, std::vector<Val> &out)
	{
		const std::string &op = n.op;
		const Attrs &a = n.attrs;
		auto one = [&](const Ref &r) { out = { Val(r) }; return true; };
		if (op == "Einsum") {
			std::vector<Ref> xs;
			for (size_t i = 0; i < in.size(); i++) xs.push_back(T(in, i));
			return one(einsum(xs, as(a, "equation", "")));
		}
		if (op == "Resize" || op == "Upsample") {   /* nearest and linear (per axis: one take, or two and a blend), the coordinate transformations of ONNX,
		                                               * over axes of known sizes; cubic and antialias stay unmapped */
			Ref x = T(in, 0);
			const int r = ndim(x);
			const std::string mode = as(a, "mode", "nearest"), ct = op == "Upsample" ? "asymmetric" : as(a, "coordinate_transformation_mode", "half_pixel"),
				nm = op == "Upsample" ? "floor" : as(a, "nearest_mode", "round_prefer_floor");
			if ((mode != "nearest" && mode != "linear") || ai(a, "antialias", 0) || as(a, "keep_aspect_ratio_policy", "stretch") != "stretch") return false;
			if (ct != "half_pixel" && ct != "pytorch_half_pixel" && ct != "align_corners" && ct != "asymmetric") return false;
			std::vector<int64_t> axes;
			if (const std::vector<int64_t> *ax = aints(a, "axes")) for (int64_t v : *ax) axes.push_back(v < 0 ? v + r : v);
			else for (int i = 0; i < r; i++) axes.push_back(i);
			Items d = b.dims(x);
			std::vector<double> scale(r, 1.0);
			std::vector<int64_t> outn(r, -1);
			const size_t si = op == "Upsample" ? 1 : 2;
			if (op == "Resize" && has(in, 3)) {
				SV sz = sv_or_fail(in[3], "The sizes of a Resize");
				if (sz.items.size() != axes.size()) raise(SK_E_VALUE, "Resize: %zu sizes for %zu axes", sz.items.size(), axes.size());
				for (size_t q = 0; q < axes.size(); q++) {
					int64_t ax = axes[q], n0 = known(d[ax], "The size of an axis that Resize resizes");
					outn[ax] = known(sz.items[q], "The sizes of a Resize");
					scale[ax] = n0 ? (double)outn[ax] / (double)n0 : 1.0;
				}
			} else if (has(in, si)) {
				Info inf(T(in, si));
				if (!inf.i.tensor || inf.i.dtype != SK_FLOAT32 || inf.i.ndim != 1 || inf.i.dims[0].value != (int64_t)axes.size()) raise(SK_E_BACKEND, "Resize: the scales must be a Float32 constant, one per axis");
				const float *sc = (const float *)((const uint8_t *)inf.i.tensor->dl_tensor.data + inf.i.tensor->dl_tensor.byte_offset);
				for (size_t q = 0; q < axes.size(); q++) {
					int64_t ax = axes[q], n0 = known(d[ax], "The size of an axis that Resize resizes");
					scale[ax] = sc[q];
					outn[ax] = (int64_t)std::floor((double)n0 * sc[q]);
				}
			} else raise(SK_E_VALUE, "Resize without scales or sizes");
			for (int ax = 0; ax < r; ax++) {
				if (outn[ax] < 0 || (outn[ax] == d[ax].v && scale[ax] == 1.0)) continue;
				const int64_t n0 = d[ax].v, n1 = outn[ax];
				std::vector<int64_t> i0, i1;
				std::vector<float> w;
				for (int64_t o = 0; o < n1; o++) {
					double xo = ct == "align_corners" ? (n1 == 1 ? 0.0 : (double)o * (double)(n0 - 1) / (double)(n1 - 1))
					          : ct == "asymmetric" ? (double)o / scale[ax]
					          : ct == "pytorch_half_pixel" && n1 == 1 ? 0.0 : ((double)o + 0.5) / scale[ax] - 0.5;
					if (mode == "nearest") {
						double f = std::floor(xo), fr = xo - f;
						int64_t k = nm == "floor" ? (int64_t)f : nm == "ceil" ? (int64_t)std::ceil(xo)
						          : nm == "round_prefer_ceil" ? (int64_t)(fr >= 0.5 ? f + 1 : f) : (int64_t)(fr > 0.5 ? f + 1 : f);
						i0.push_back(std::min(std::max<int64_t>(k, 0), n0 - 1));
					} else {
						double c = std::min(std::max(xo, 0.0), (double)(n0 - 1)), f = std::floor(c);
						i0.push_back((int64_t)f);
						i1.push_back(std::min((int64_t)f + 1, n0 - 1));
						w.push_back((float)(c - f));
					}
				}
				if (mode == "nearest") { x = b.take(x, b.ints(i0, false), ax); continue; }
				std::vector<int64_t> ws((size_t)r, 1);
				ws[ax] = n1;
				Ref wt = b.floats(w, ws);
				if (dtype(x) != SK_FLOAT32) wt = b.cast(wt, dtype(x));
				Ref lo = b.take(x, b.ints(i0, false), ax), hi = b.take(x, b.ints(i1, false), ax);
				x = b.add(lo, b.mul(b.sub(hi, lo), wt));
			}
			return one(x);
		}
		if (op == "Conv") {   /* x [N, C, D..], w [M, C / group, k..], bias [M] */
			Ref x = T(in, 0), w = T(in, 1);
			/* (the batch and the spatial sizes may be symbolic: a convolution over a sequence of any length; the channels and the kernel are known) */
			std::vector<int64_t> dx, dw = static_dims(w, "Conv"), k(dw.begin() + 2, dw.end()), st, dil, pads;
			for (const Item &i : b.dims(x)) dx.push_back(i.is_int ? i.v : -1);
			if (as(a, "auto_pad", "NOTSET").rfind("SAME", 0) == 0) for (size_t q = 2; q < dx.size(); q++) if (dx[q] < 0) raise(SK_E_VALUE, "Conv: auto_pad SAME of a dimension of unknown size");
			const std::vector<int64_t> *ks = aints(a, "kernel_shape");
			if (ks && *ks != k) raise(SK_E_VALUE, "Conv: kernel_shape is not the weight's");
			conv_geometry(a, dx, k, st, dil, pads, "Conv");
			return one(conv_nd(x, w, has(in, 2) ? T(in, 2) : Ref(), st, dil, pads, ai(a, "group", 1)));
		}
		if (op == "ConvTranspose") {   /* x [N, C, D..], w [C, M / group, k..], bias [M]: the convolution with the kernel flipped and its channels swapped per
		                                  * group, over x with stride - 1 zeros between its elements and dilation (k - 1) - pad at each end (output_padding
		                                  * more at the end; a negative width crops) */
			Ref x = T(in, 0), w = T(in, 1);
			std::vector<int64_t> dw = static_dims(w, "ConvTranspose"), k(dw.begin() + 2, dw.end());
			const size_t n = k.size();
			const int64_t g = ai(a, "group", 1), C = dw[0], Mg = dw[1];
			if (g < 1 || C % g) raise(SK_E_VALUE, "ConvTranspose: %" PRId64 " input channels in %" PRId64 " groups", C, g);
			if (attr(a, "output_shape")) return false;
			std::string ap = as(a, "auto_pad", "NOTSET");
			if (ap != "NOTSET" && ap != "VALID") return false;
			auto list = [&](const char *name, int64_t def, size_t len) {
				const std::vector<int64_t> *v = aints(a, name);
				std::vector<int64_t> r = v ? *v : std::vector<int64_t>(len, def);
				if (r.size() != len) raise(SK_E_VALUE, "ConvTranspose: %s of another rank than the kernel's", name);
				return r;
			};
			std::vector<int64_t> st = list("strides", 1, n), dil = list("dilations", 1, n), pads = ap == "VALID" ? std::vector<int64_t>(2 * n, 0) : list("pads", 0, 2 * n),
				op_ = list("output_padding", 0, n);
			for (size_t q = 0; q < n; q++) {   /* the zeros between the elements: [.., D, 1, ..] padded to [.., D, s, ..], merged, the last s - 1 cut */
				if (st[q] == 1) continue;
				Items d = b.dims(x), wide = d, merged = d;
				wide.insert(wide.begin() + 3 + q, Item(1));
				merged[2 + q] = d[2 + q].is_int ? Item(d[2 + q].v * st[q]) : Item(b.mul(d[2 + q].opd(), st[q]));
				std::vector<int64_t> pw(2 * wide.size(), 0);
				pw[2 * (3 + q) + 1] = st[q] - 1;
				x = b.reshape(b.pad(b.reshape(x, wide), pw, 0.0), merged);
				std::vector<Range> cut(d.size());
				cut[2 + q].stop = merged[2 + q].is_int ? Bound(merged[2 + q].v - (st[q] - 1)) : Bound(Item(b.sub(merged[2 + q].opd(), st[q] - 1)));
				x = b.slice(x, cut);
			}
			std::vector<int64_t> cp(2 * n);
			for (size_t q = 0; q < n; q++) { cp[q] = dil[q] * (k[q] - 1) - pads[q]; cp[q + n] = dil[q] * (k[q] - 1) - pads[q + n] + op_[q]; }
			std::vector<Range> crop(n + 2);
			bool any_crop = false;
			std::vector<int64_t> pw(2 * (n + 2), 0);
			for (size_t q = 0; q < n; q++) {
				if (cp[q] < 0) { crop[2 + q].start = Bound(-cp[q]); any_crop = true; } else pw[2 * (2 + q)] = cp[q];
				if (cp[q + n] < 0) {
					Item d = b.dim(x, 2 + (int)q);
					crop[2 + q].stop = d.is_int ? Bound(d.v + cp[q + n]) : Bound(Item(b.add(d.opd(), cp[q + n])));
					any_crop = true;
				} else pw[2 * (2 + q) + 1] = cp[q + n];
			}
			if (any_crop) x = b.slice(x, crop);
			x = b.pad(x, pw, 0.0);
			/* w [C, M / g, k..] -> [g, C / g, M / g, k..] -> [g, M / g, C / g, k..] -> [M, C / g, k..], every spatial axis reversed */
			Items w4{ Item(g), Item(C / g), Item(Mg) }, wf{ Item(g * Mg), Item(C / g) };
			std::vector<int64_t> perm{ 0, 2, 1 };
			for (size_t q = 0; q < n; q++) { w4.push_back(Item(k[q])); wf.push_back(Item(k[q])); perm.push_back(3 + (int64_t)q); }
			Ref wt = b.reshape(b.permute(b.reshape(w, w4), perm), wf);
			std::vector<Range> rev(n + 2);
			for (size_t q = 0; q < n; q++) rev[2 + q].step = -1;
			wt = b.slice(wt, rev);
			return one(conv_nd(x, wt, has(in, 2) ? T(in, 2) : Ref(), std::vector<int64_t>(n, 1), dil, std::vector<int64_t>(2 * n, 0), g));
		}
		if (op == "MaxPool" || op == "AveragePool" || op == "LpPool") {
			if (op == "LpPool") return false;
			Ref x = T(in, 0);
			std::vector<int64_t> dx = static_dims(x, op.c_str()), st, dil, pads, osz;
			const std::vector<int64_t> *ks = aints(a, "kernel_shape");
			if (!ks) raise(SK_E_VALUE, "%s without kernel_shape", op.c_str());
			conv_geometry(a, dx, *ks, st, dil, pads, op.c_str());
			const size_t nk = ks->size();
			std::vector<int64_t> extra = ai(a, "ceil_mode", 0) ? ceil_extra(dx, *ks, st, dil, pads) : std::vector<int64_t>(nk, 0), pw = pads;
			for (size_t q = 0; q < nk; q++) pw[q + nk] += extra[q];
			std::vector<int64_t> kax{ 2 };
			if (op == "MaxPool") {
				Ref win = windows(x, *ks, st, dil, pw, -INFINITY, osz, op.c_str());
				Ref y = b.reduce("max", win, &kax, false);
				if (n.outputs.size() < 2 || n.outputs[1].empty()) return one(y);
				/* Indices: the flat position in x (row-major over N, C, D1 .. Dn; storage_order 1 swaps the last two spatial axes) of the first
				 * maximum of each window: the same windows of the positions, the smallest where the value is the maximum */
				if (ai(a, "storage_order", 0) && nk != 2) raise(SK_E_VALUE, "MaxPool: storage_order 1 for a kernel of %zu axes", nk);
				int64_t total = 1;
				Items shp;
				for (int64_t v : dx) { total *= v; shp.push_back(Item(v)); }
				Ref pos = b.reshape(b.arange((int64_t)0, total, (int64_t)1, SK_INT64), shp);
				if (ai(a, "storage_order", 0)) {   /* column-major over the two spatial axes: h + w H */
					int64_t H = dx[2], W = dx[3];
					Ref h = b.reshape(b.arange((int64_t)0, H, (int64_t)1, SK_INT64), { Item(1), Item(1), Item(H), Item(1) });
					Ref w = b.reshape(b.arange((int64_t)0, W, (int64_t)1, SK_INT64), { Item(1), Item(1), Item(1), Item(W) });
					Ref nc = b.mul(b.reshape(b.arange((int64_t)0, dx[0] * dx[1], (int64_t)1, SK_INT64), { Item(dx[0]), Item(dx[1]), Item(1), Item(1) }), H * W);
					pos = b.add(nc, b.add(h, b.mul(w, H)));
				}
				/* (the first offset of the maximum in Int32, then the position at it: no 64-bit integer maximum, which ONNX Runtime gets wrong) */
				Ref pwin = windows(pos, *ks, st, dil, pw, 0.0, osz, op.c_str());
				Ref hit = b.equal(win, b.reduce("max", win, &kax, true));
				int64_t K = 1;
				for (int64_t v : *ks) K *= v;
				Items oshape{ Item(1), Item(1), Item(K) };
				for (size_t q = 0; q < nk; q++) oshape.push_back(Item(1));
				Ref offs = b.reshape(b.arange((int64_t)0, K, (int64_t)1, SK_INT32), oshape);
				Ref first = b.un("neg", b.reduce("max", b.where(hit, b.un("neg", offs), b.full({}, (int64_t)INT32_MIN, SK_INT32)), &kax, true));
				Ref at = b.where(b.equal(offs, first), pwin, b.full({}, (int64_t)0, SK_INT64));
				out = { Val(y), Val(b.sum(at, kax, false)) };
				return true;
			}
			Ref s_ = b.sum(windows(x, *ks, st, dil, pw, 0.0, osz, op.c_str()), { 2 }, false);
			bool padded = false;
			for (int64_t p : pw) padded = padded || p;
			int64_t K = 1;
			for (int64_t v : *ks) K *= v;
			if (!padded) return one(b.div(s_, (double)K));
			/* the divisor: the elements of each window inside the input, or (count_include_pad) inside the input and its explicit padding; the
			 * padding of ceil_mode never counts. The same windows of ones */
			bool incl = ai(a, "count_include_pad", 0) != 0;
			Items ones{ Item(1), Item(1) };
			std::vector<int64_t> cp(2 * nk, 0);
			for (size_t q = 0; q < nk; q++) {
				ones.push_back(Item(dx[q + 2] + (incl ? pads[q] + pads[q + nk] : 0)));
				cp[q] = incl ? 0 : pads[q];
				cp[q + nk] = (incl ? 0 : pads[q + nk]) + extra[q];
			}
			Ref cnt = b.sum(windows(b.full(ones, 1.0, dtype(x)), *ks, st, dil, cp, 0.0, osz, op.c_str()), { 2 }, false);
			return one(b.div(s_, cnt));
		}
		if (op == "GlobalAveragePool" || op == "GlobalMaxPool") {
			Ref x = T(in, 0);
			std::vector<int64_t> ax;
			for (int q = 2; q < ndim(x); q++) ax.push_back(q);
			if (op == "GlobalMaxPool") return one(b.reduce("max", x, &ax, true));
			std::vector<int64_t> d = static_dims(x, op.c_str());
			int64_t cnt = 1;
			for (size_t q = 2; q < d.size(); q++) cnt *= d[q];
			return one(b.div(b.sum(x, ax, true), (double)cnt));
		}
		return false;
	}

	bool more(const NodeD &n, const std::vector<Val> &in, std::vector<Val> &out, int64_t os)
	{
		const std::string &op = n.op;
		const Attrs &a = n.attrs;
		auto one = [&](const Ref &r) { out = { Val(r) }; return true; };
		if (op == "Trilu") {
			Ref x = T(in, 0);
			int64_t k = has(in, 1) ? const_int(in, 1, "Trilu's k") : 0;
			int r = ndim(x);
			Items d = b.dims(x);
			Ref row = b.reshape(b.arange(int64_t(0), d[r - 2].opd(), int64_t(1), SK_INT64), { d[r - 2], 1 });
			Ref col = b.reshape(b.arange(int64_t(0), d[r - 1].opd(), int64_t(1), SK_INT64), { 1, d[r - 1] });
			Ref diff = b.sub(col, row);   /* j - i */
			Ref keep = ai(a, "upper", 1) ? b.equal(b.less(diff, k), false) : b.equal(b.less(k, diff), false);
			return one(b.where(keep, x, int64_t(0)));
		}
		if (op == "CumSum") {
			Ref x = T(in, 0);
			int64_t axis = axis_of(const_int(in, 1, "CumSum's axis"), x);
			bool excl = ai(a, "exclusive", 0) != 0, rev = ai(a, "reverse", 0) != 0;
			Ref xl = to_last(x, axis);
			Item n_ = b.dim(xl, ndim(xl) - 1);
			/* a product with a triangle of ones (Float64 for integers: exact below 2^53) */
			int dt = dtype(x), wdt = is_float_dt(x) ? dt : SK_FLOAT64;
			Ref i = b.reshape(b.arange(int64_t(0), n_.opd(), int64_t(1), SK_INT64), { n_, 1 }), j = b.reshape(b.arange(int64_t(0), n_.opd(), int64_t(1), SK_INT64), { 1, n_ });
			/* out[j] = sum over i of x[i] * T[i, j]: T[i, j] = i <= j (i < j exclusive); reversed: i >= j (i > j) */
			Ref tri = rev ? (excl ? b.less(j, i) : b.equal(b.less(i, j), false)) : (excl ? b.less(i, j) : b.equal(b.less(j, i), false));
			Ref y = b.matmul(b.cast(xl, wdt), b.cast(tri, wdt));
			if (wdt != dt) y = b.cast(y, dt);
			return one(from_last(y, axis));
		}
		if (op == "Hardmax") {
			Ref x = T(in, 0);
			int64_t axis = axis_of(ai(a, "axis", os >= 13 ? -1 : 1), x);
			Ref idx = argmax(x, axis, true, false);
			Item n_ = b.dim(x, (int)axis);
			Items shape((size_t)ndim(x), Item(1));
			shape[axis] = n_;
			Ref pos = b.reshape(b.arange(int64_t(0), n_.opd(), int64_t(1), SK_INT64), shape);
			return one(b.where(b.equal(pos, b.cast(idx, SK_INT64)), b.cast(b.full({}, 1.0, SK_FLOAT64), dtype(x)), b.cast(b.full({}, 0.0, SK_FLOAT64), dtype(x))));
		}
		if (op == "TopK") {
			Ref x = T(in, 0);
			int64_t k = os >= 10 ? const_int(in, 1, "TopK's k") : ai(a, "k", 1);
			sk_attr at[3] = { Builder::a_int("k", k), Builder::a_int("axis", ai(a, "axis", -1)), Builder::a_bool("largest", ai(a, "largest", 1) != 0) };
			sk_operand v;
			memset(&v, 0, sizeof v);
			v.kind = SK_OPERAND_EXPR; v.u.expr = x.p;
			sk_expr *r[2] = { nullptr, nullptr };
			if (sk_apply(b.ctx, b.id("topk"), &v, 1, at, 3, r, 2) != SK_OK) raise_last();
			out = { Val(Ref(r[0])), Val(b.cast(Ref(r[1]), SK_INT64)) };
			return true;
		}
		if (op == "GatherElements") {
			Ref x = T(in, 0), idx = b.cast(T(in, 1), SK_INT64);
			int r = ndim(x);
			int64_t axis = axis_of(ai(a, "axis", 0), x);
			Items xd = b.dims(x), id = b.dims(idx);
			Item axn = xd[axis];
			idx = b.where(b.less(idx, int64_t(0)), b.add(idx, axn.opd()), idx);
			/* the flat index into x of each element: its own coordinates, but idx along the axis */
			Ref lin;
			Item stride(1);
			for (int k = r - 1; k >= 0; k--) {
				Ref c;
				if (k == axis) c = idx;
				else { Items sh((size_t)r, Item(1)); sh[k] = id[k]; c = b.reshape(b.arange(int64_t(0), id[k].opd(), int64_t(1), SK_INT64), sh); }
				Ref term = b.mul(c, stride.opd());
				lin = lin ? b.add(lin, term) : term;
				stride = stride.is_int && xd[k].is_int ? Item(wmul(stride.v, xd[k].v)) : Item(b.mul(stride.opd(), xd[k].opd()));
			}
			return one(b.reshape(b.take(b.reshape(x, { -1 }), b.reshape(b.broadcast_to(lin, id), { -1 }), 0), id));
		}
		if (op == "ScatterElements") {   /* x with updates at the positions that idx names along the axis (its own coordinates elsewhere), as flat
		                                    * positions into x (GatherElements' linearisation): add and max are scatter_add/max of the flat values, min
		                                    * the max of the negated ones (max and min include x itself, as ONNX's); none: the last update that reaches a
		                                    * position (ONNX leaves duplicates undefined; ONNX Runtime and libskein's writer, which encodes scatter_max as
		                                    * none then max, take the last), x elsewhere */
			Ref x = T(in, 0), idx = b.cast(T(in, 1), SK_INT64), up = T(in, 2);
			const int r = ndim(x);
			const int64_t axis = axis_of(ai(a, "axis", 0), x);
			const std::string red = as(a, "reduction", "none");
			if (red == "mul") return false;
			if (dtype(up) != dtype(x)) up = b.cast(up, dtype(x));
			Items xd = b.dims(x), id = b.dims(idx);
			idx = b.where(b.less(idx, int64_t(0)), b.add(idx, xd[axis].opd()), idx);
			Ref lin;
			Item stride(1);
			for (int k = r - 1; k >= 0; k--) {
				Ref c;
				if (k == axis) c = idx;
				else { Items sh((size_t)r, Item(1)); sh[k] = id[k]; c = b.reshape(b.arange(int64_t(0), id[k].opd(), int64_t(1), SK_INT64), sh); }
				Ref term = b.mul(c, stride.opd());
				lin = lin ? b.add(lin, term) : term;
				stride = stride.is_int && xd[k].is_int ? Item(wmul(stride.v, xd[k].v)) : Item(b.mul(stride.opd(), xd[k].opd()));
			}
			lin = b.reshape(b.broadcast_to(lin, id), { -1 });
			Ref flat = b.reshape(x, { -1 }), u = b.reshape(up, { -1 });
			auto scat = [&](const char *op, const Ref &into, const Ref &v) { return b.apply(op, { into, lin, v }, { Builder::a_int("axis", 0) }); };
			Ref y;
			if (red == "add") y = scat("scatter_add", flat, u);
			else if (red == "max") y = b.maximum(flat, scat("scatter_max", flat, u));
			else if (red == "min") { Ref nf = b.un("neg", flat); y = b.un("neg", b.maximum(nf, scat("scatter_max", nf, b.un("neg", u)))); }
			else {   /* the last update to reach a position wins (as ONNX Runtime): the largest ordinal of the updates there */
				Items n{ Item(-1) };
				Ref ord = b.arange(int64_t(0), b.dim(lin, 0).opd(), int64_t(1), SK_INT32);   /* (Int32: what ggml scatters exactly) */
				Ref win = scat("scatter_max", b.reshape(b.full(xd, int64_t(-1), SK_INT32), n), ord);
				y = b.where(b.less(win, int64_t(0)), flat, b.take(u, b.maximum(win, int64_t(0)), 0));
			}
			return one(b.reshape(y, xd));
		}
		if (op == "InstanceNormalization") {   /* group_norm with a group per channel (torch's GroupNorm in the legacy exporter's form) */
			Ref x = T(in, 0), sc = T(in, 1), bi = T(in, 2);
			const int64_t C = known(b.dim(x, 1), "InstanceNormalization's channels");
			int xd = dtype(x);
			return one(b.apply("group_norm", { x, dtype(sc) == xd ? sc : b.cast(sc, xd), dtype(bi) == xd ? bi : b.cast(bi, xd) },
				{ Builder::a_int("groups", C), Builder::a_float("eps", af(a, "epsilon", 1e-5)) }));
		}
		if (op == "GroupNormalization") {   /* the named group_norm; opset 18's scale and bias per group, 21's per channel */
			Ref x = T(in, 0), sc = T(in, 1), bi = T(in, 2);
			const int64_t g = ai(a, "num_groups", 0);
			if (g < 1) raise(SK_E_VALUE, "GroupNormalization without num_groups");
			if (os < 21) {
				const int64_t C = known(b.dim(x, 1), "GroupNormalization's channels (opset 18: scale and bias per group)");
				Ref rep = b.arange(int64_t(0), C, int64_t(1), SK_INT64);
				rep = b.bin("floor_divide", rep, C / g);
				sc = b.take(sc, rep, 0);
				bi = b.take(bi, rep, 0);
			}
			if (ai(a, "stash_type", 1) != 1) return false;
			int xd = dtype(x);
			if (dtype(sc) != xd) sc = b.cast(sc, xd);
			if (dtype(bi) != xd) bi = b.cast(bi, xd);
			return one(b.apply("group_norm", { x, sc, bi }, { Builder::a_int("groups", g), Builder::a_float("eps", af(a, "epsilon", 1e-5)) }));
		}
		if (op == "GatherND") {   /* the slices of x that the index tuples (idx's last axis, k long) name, after batch_dims leading axes that x and idx
		                             * share: the batch coordinates and the tuple linearised into a row of x [-1, the axes after them], then take() */
			Ref x = T(in, 0), idx = b.cast(T(in, 1), SK_INT64);
			const int r = ndim(x), ir = ndim(idx);
			const int64_t bd = ai(a, "batch_dims", 0);
			Items xd = b.dims(x), id = b.dims(idx);
			if (ir < 1 || !id[ir - 1].is_int) return false;
			const int64_t k = id[ir - 1].v;
			if (bd < 0 || bd >= ir || bd + k > r) raise(SK_E_VALUE, "GatherND: index tuples of %" PRId64 " after %" PRId64 " batch axes, data of rank %d", k, bd, r);
			Items lead(id.begin(), id.end() - 1), rest(xd.begin() + bd + k, xd.end());
			Ref lin;
			Item stride(1);
			for (int64_t i = bd + k - 1; i >= 0; i--) {
				Ref c;
				if (i >= bd) {
					std::vector<Range> rg((size_t)ir);
					rg[ir - 1] = Range{ Bound(i - bd), Bound(i - bd + 1), 1 };
					c = b.reshape(b.slice(idx, rg), lead.empty() ? Items{ Item(1) } : lead);
					c = b.where(b.less(c, int64_t(0)), b.add(c, xd[i].opd()), c);
				} else {
					Items sh(lead.size(), Item(1));
					sh[i] = id[i];
					c = b.reshape(b.arange(int64_t(0), id[i].opd(), int64_t(1), SK_INT64), sh);
				}
				Ref term = b.mul(c, stride.opd());
				lin = lin ? b.add(lin, term) : term;
				stride = stride.is_int && xd[i].is_int ? Item(wmul(stride.v, xd[i].v)) : Item(b.mul(stride.opd(), xd[i].opd()));
			}
			Items rows{ Item(-1) };
			rows.insert(rows.end(), rest.begin(), rest.end());
			Ref y = b.take(b.reshape(x, rows), b.reshape(lead.empty() ? lin : b.broadcast_to(lin, lead), { -1 }), 0);
			Items out = lead;
			out.insert(out.end(), rest.begin(), rest.end());
			return one(out.empty() ? b.reshape(y, Items{}) : b.reshape(y, out));
		}
		if (op == "OneHot") {   /* values[1] where the position along the new axis is the index (negative ones count from depth), values[0] elsewhere */
			Ref idx = b.cast(T(in, 0), SK_INT64), vals = T(in, 2);
			const int64_t depth = const_int(in, 1, "OneHot's depth");
			const int r = ndim(idx) + 1;
			int64_t axis = ai(a, "axis", -1);
			if (axis < 0) axis += r;
			if (axis < 0 || axis >= r) raise(SK_E_VALUE, "OneHot: axis %" PRId64 " of a result of rank %d", ai(a, "axis", -1), r);
			idx = b.where(b.less(idx, int64_t(0)), b.add(idx, depth), idx);
			Items ish = b.dims(idx), pos((size_t)r, Item(1));
			ish.insert(ish.begin() + axis, Item(1));
			pos[axis] = Item(depth);
			Ref hit = b.equal(b.reshape(idx, ish), b.reshape(b.arange(int64_t(0), depth, int64_t(1), SK_INT64), pos));
			Ref v = b.reshape(vals, { 2 });
			return one(b.where(hit, b.reshape(b.slice(v, { Range{ Bound(1), Bound(2), 1 } }), Items{}), b.reshape(b.slice(v, { Range{ Bound(0), Bound(1), 1 } }), Items{})));
		}
		if (op == "ScatterND") {   /* reduction none: the rows of the leading k dimensions that the index tuples name take the updates (set_rows) */
			if (as(a, "reduction", "none") != "none") return false;
			Ref x = T(in, 0), idx = b.cast(T(in, 1), SK_INT64), up = T(in, 2);
			int r = ndim(x), ir = ndim(idx);
			Items xd = b.dims(x), id = b.dims(idx);
			if (!id[ir - 1].is_int) return false;
			int64_t k = id[ir - 1].v;
			Items rows{ Item(-1) }, rest;
			for (int i = (int)k; i < r; i++) rest.push_back(xd[i]);
			rows.insert(rows.end(), rest.begin(), rest.end());
			Ref lin;
			Item stride(1);
			for (int64_t i = k - 1; i >= 0; i--) {
				std::vector<Range> rg(ir);
				rg[ir - 1] = Range{ Bound(i), Bound(i + 1), 1 };
				Ref c = b.slice(idx, rg);
				c = b.where(b.less(c, int64_t(0)), b.add(c, xd[i].opd()), c);
				Ref term = b.mul(c, stride.opd());
				lin = lin ? b.add(lin, term) : term;
				stride = stride.is_int && xd[i].is_int ? Item(wmul(stride.v, xd[i].v)) : Item(b.mul(stride.opd(), xd[i].opd()));
			}
			Ref pool = b.reshape(x, rows);
			Ref upd = b.reshape(up, rows);
			Ref y = b.apply("set_rows", { pool, b.reshape(lin, { -1 }), upd });
			return one(b.reshape(y, xd));
		}
		if (op == "DequantizeLinear") {
			Ref x = T(in, 0), sc = T(in, 1);
			int odt = attr(a, "output_dtype") && ai(a, "output_dtype", 0) ? onnx_dtype(ai(a, "output_dtype", 0)) : dtype(sc);
			int64_t blk = ai(a, "block_size", 0);
			Ref y = b.cast(x, SK_FLOAT32);
			if (has(in, 2)) y = b.sub(y, expand_q(b.cast(T(in, 2), SK_FLOAT32), x, ai(a, "axis", 1), blk));
			y = b.mul(y, expand_q(b.cast(sc, SK_FLOAT32), x, ai(a, "axis", 1), blk));
			return one(b.cast(y, odt));
		}
		if (op == "QuantizeLinear") {
			Ref x = T(in, 0), sc = T(in, 1);
			int odt = has(in, 2) ? dtype(T(in, 2)) : SK_UINT8;
			int64_t blk = ai(a, "block_size", 0);
			Ref y = round_(b.div(b.cast(x, SK_FLOAT32), expand_q(b.cast(sc, SK_FLOAT32), x, ai(a, "axis", 1), blk)));
			if (has(in, 2)) y = b.add(y, expand_q(b.cast(T(in, 2), SK_FLOAT32), x, ai(a, "axis", 1), blk));
			if (odt == SK_UINT8 || odt == SK_INT8 || odt == SK_UINT16 || odt == SK_INT16 || odt == SK_UINT4 || odt == SK_INT4) {   /* saturate */
				double lo = odt == SK_UINT8 || odt == SK_UINT16 || odt == SK_UINT4 ? 0 : odt == SK_INT8 ? -128 : odt == SK_INT16 ? -32768 : -8;
				double hi = odt == SK_UINT8 ? 255 : odt == SK_INT8 ? 127 : odt == SK_UINT16 ? 65535 : odt == SK_INT16 ? 32767 : odt == SK_UINT4 ? 15 : 7;
				y = min_(hi, b.maximum(y, lo));
			}
			return one(b.cast(y, odt));
		}
		if (op == "RMSNormalization") {   /* opset 23 */
			Ref x = T(in, 0), w = T(in, 1);
			if (!last_axis(x, ai(a, "axis", -1))) return false;
			return one(rms_last(b, x, w, af(a, "epsilon", 1e-5)));
		}
		return false;
	}

	/* a scale or zero point of (De)QuantizeLinear against x: a scalar, per axis (1-D), or per block along the axis */
	Ref expand_q(const Ref &s, const Ref &x, int64_t axis, int64_t blk)
	{
		int r = ndim(x), sr = ndim(s);
		if (sr == 0 || (sr == 1 && Info(s).i.dims[0].value == 1)) return b.reshape(s, Items{});
		if (axis < 0) axis += r;
		if (sr == 1 && !blk) { Items sh((size_t)r, Item(1)); sh[axis] = b.dim(s, 0); return b.reshape(s, sh); }
		if (blk > 0) {   /* blocked: s has x's shape but the axis in blocks */
			Item n_ = b.dim(x, (int)axis);
			return b.take(s, b.cast(b.bin("floor_divide", b.arange(int64_t(0), n_.opd(), int64_t(1), SK_INT64), blk), SK_INT64), axis);
		}
		return s;
	}

	bool microsoft(const NodeD &n, const std::vector<Val> &in, std::vector<Val> &out)
	{
		auto it = model.opsets.find("com.microsoft");
		int64_t os = it != model.opsets.end() ? it->second : 1;
		const std::string &op = n.op;

		if (op == "SimplifiedLayerNormalization") { out = composite(n, in, SimplifiedLayerNormalization, same_as_first(in, n.outputs.size()), os); return true; }
		if (op == "SkipSimplifiedLayerNormalization" || op == "SkipLayerNormalization") {
			OutSpec x = spec_of(b, tensor(in.at(0)));
			out = composite(n, in, op == "SkipLayerNormalization" ? SkipLayerNormalization : SkipSimplifiedLayerNormalization, { x, OutSpec(), OutSpec(), x }, os);
			return true;
		}
		if (op == "RotaryEmbedding") { out = composite(n, in, RotaryEmbedding, { spec_of(b, tensor(in.at(0))) }, os); return true; }
		if (op == "GroupQueryAttention") {
			out = composite(n, in, shared_kv ? GroupQueryAttentionShared : GroupQueryAttention, gqa_outputs(in, n.attrs, n.outputs.size()), os);
			return true;
		}
		if (op == "MatMulNBits") {   /* the named matmul_nbits (4 bits, packed zero points or none, no g_idx), else the dequantised weight */
			const Attrs &a = n.attrs;
			int64_t N = ai(a, "N", 0), K = ai(a, "K", 0), bits = ai(a, "bits", 4), block = ai(a, "block_size", 32);
			if (N <= 0 || K <= 0 || block <= 0) raise(SK_E_VALUE, "MatMulNBits needs N, K and block_size");
			Ref x = T(in, 0), y;
			int64_t nb = (K + block - 1) / block;
			bool packed_zp = !has(in, 3) || dtype(T(in, 3)) == SK_UINT8;
			if (bits == 4 && K % block == 0 && packed_zp && !has(in, 4) && (!has(in, 3) || nb % 2 == 0)) {
				std::vector<Opd> ops{ x, reinterpret(T(in, 1), SK_UINT4, { N, K }), b.cast(b.reshape(T(in, 2), { N, nb }), dtype(x)) };
				if (has(in, 3)) ops.push_back(reinterpret(T(in, 3), SK_UINT4, { N, nb }));
				y = b.apply("matmul_nbits", ops, { Builder::a_int("N", N), Builder::a_int("K", K), Builder::a_int("bits", 4), Builder::a_int("block_size", block) });
			} else y = b.matmul(x, b.permute(b.cast(nbits_dense(in, N, K, bits, block), dtype(x)), { 1, 0 }));
			if (has(in, 5)) y = b.add(y, T(in, 5));
			out = { Val(y) };
			return true;
		}
		if (op == "Gelu" || op == "FastGelu" || op == "BiasGelu") {
			Ref x = T(in, 0);
			if (has(in, 1)) x = b.add(x, T(in, 1));
			out = { Val(b.apply("gelu", { x }, { Builder::a_bool("approximate", op == "FastGelu") })) };
			return true;
		}
		return false;
	}

	int onnx_dtype(int64_t t)
	{
		int dt = dtype_from_onnx((int)t);
		if (dt < 0) raise(SK_E_BACKEND, "The ONNX element type %d is not supported", (int)t);
		return dt;
	}

	Val constant_node(const Attrs &a)
	{
		const Attr *v;
		if ((v = attr(a, "value")) && v->type == A_TENSOR) return constant(v->t);
		TensorD d;
		if ((v = attr(a, "value_float"))) { float f = (float)af(a, "value_float", 0); d.onnx_type = 1; d.dtype = SK_FLOAT32; d.data.assign((const char *)&f, 4); return constant(d); }
		if ((v = attr(a, "value_int"))) { int64_t i = ai(a, "value_int", 0); d.onnx_type = 7; d.dtype = SK_INT64; d.data.assign((const char *)&i, 8); return constant(d); }
		if ((v = attr(a, "value_floats"))) {
			d.onnx_type = 1; d.dtype = SK_FLOAT32; d.dims = { (int64_t)v->floats.size() };
			for (double x : v->floats) { float f = (float)x; d.data.append((const char *)&f, 4); }
			return constant(d);
		}
		if ((v = attr(a, "value_ints"))) {
			d.onnx_type = 7; d.dtype = SK_INT64; d.dims = { (int64_t)v->ints.size() };
			for (int64_t x : v->ints) d.data.append((const char *)&x, 8);
			return constant(d);
		}
		raise(SK_E_BACKEND, "Unsupported Constant node");
	}

	/* Add, Sub, Mul: on known ints and 0-d Int64 expressions they stay integer vectors (shape arithmetic) */
	Val arith(const std::string &op, const Val &x, const Val &y)
	{
		SV sx, sy;
		if (sv(x, sx) && sv(y, sy) && (sx.scalar || sy.scalar || sx.items.size() == sy.items.size())) {
			size_t len = sx.scalar ? sy.items.size() : sx.items.size();
			SV r;
			for (size_t i = 0; i < len; i++) {
				const Item &p = sx.scalar ? sx.items.at(0) : sx.items[i], &q = sy.scalar ? sy.items.at(0) : sy.items[i];
				if (p.is_int && q.is_int) r.items.push_back(Item(op == "Add" ? wadd(p.v, q.v) : op == "Sub" ? wsub(p.v, q.v) : wmul(p.v, q.v)));
				else r.items.push_back(Item(op == "Add" ? b.add(p.opd(), q.opd()) : op == "Sub" ? b.sub(p.opd(), q.opd()) : b.mul(p.opd(), q.opd())));
			}
			r.scalar = sx.scalar && sy.scalar;
			r.dt = sx.dt >= 0 ? sx.dt : sy.dt;
			return Val(r);
		}
		Ref p = tensor(x), q = tensor(y);
		return Val(op == "Add" ? b.add(p, q) : op == "Sub" ? b.sub(p, q) : b.mul(p, q));
	}

	/* ONNX Div: floating point division, and for integers a division that rounds toward zero */
	Val divide(const Val &x, const Val &y)
	{
		SV sx, sy;
		if (sv(x, sx) && sv(y, sy) && sx.known() && sy.known() && (sx.scalar || sy.scalar || sx.items.size() == sy.items.size())) {
			size_t len = sx.scalar ? sy.items.size() : sx.items.size();
			SV r;
			for (size_t i = 0; i < len; i++) {
				int64_t p = (sx.scalar ? sx.items.at(0) : sx.items[i]).v, q = (sy.scalar ? sy.items.at(0) : sy.items[i]).v;
				if (q == 0 || (p == INT64_MIN && q == -1)) raise(SK_E_VALUE, "Div: an integer division by zero (or overflow) in the model's shape arithmetic");
				r.items.push_back(Item(p / q));
			}
			r.scalar = sx.scalar && sy.scalar;
			r.dt = sx.dt;
			return Val(r);
		}
		Ref p = tensor(x), q = tensor(y);
		int dt = dtype(p) >= 0 ? dtype(p) : dtype(q);
		if (dt >= 0 && !float_dtype(dt) && !complex_dtype(dt)) {
			Ref qq = b.bin("floor_divide", p, q), r = b.bin("remainder", p, q);
			Ref adjust = b.bin("bitwise_and", b.equal(b.equal(r, int64_t(0)), false), b.equal(b.less(p, int64_t(0)), b.equal(b.less(q, int64_t(0)), false)));
			return Val(b.where(adjust, b.add(qq, int64_t(1)), qq));
		}
		return Val(b.div(p, q));
	}

	Ref mod(const Val &x, const Val &y, int64_t fmod)
	{
		Ref p = tensor(x), q = tensor(y), r = b.bin("remainder", p, q);
		if (!fmod) return r;
		Ref adjust = b.bin("bitwise_and", b.equal(b.equal(r, int64_t(0)), false), b.equal(b.less(r, int64_t(0)), b.equal(b.less(p, int64_t(0)), false)));
		return b.where(adjust, b.sub(r, q), r);
	}

	Ref variadic(const std::vector<Val> &in, const std::function<Ref(const Ref &, const Ref &)> &f)
	{
		Ref acc = T(in, 0);
		for (size_t i = 1; i < in.size(); i++) acc = f(acc, T(in, i));
		return acc;
	}

	Ref clip(const std::vector<Val> &in, const Attrs &a, int64_t os)
	{
		Ref x = T(in, 0);
		if (os >= 11) {
			if (has(in, 1)) x = b.maximum(x, tensor(in[1]));
			if (has(in, 2)) { Ref h = tensor(in[2]); x = b.where(b.less(h, x), h, x); }
		} else {
			if (attr(a, "min")) x = b.maximum(x, af(a, "min", 0));
			if (attr(a, "max")) { double h = af(a, "max", 0); x = b.where(b.less(h, x), h, x); }
		}
		return x;
	}

	Ref gelu(const Ref &x, bool tanh_approx)
	{
		if (tanh_approx) {
			Ref inner = b.mul(b.add(x, b.mul(b.bin("pow", x, int64_t(3)), 0.044715)), 0.7978845608028654);
			return b.mul(b.mul(x, 0.5), b.add(b.un("tanh", inner), 1.0));
		}
		return b.mul(b.mul(x, 0.5), b.add(b.un("erf", b.mul(x, 0.7071067811865476)), 1.0));
	}

	Ref gemm(const std::vector<Val> &in, const Attrs &a)
	{
		Ref x = T(in, 0), y = T(in, 1);
		if (ai(a, "transA", 0)) x = b.permute(x, { 1, 0 });
		if (ai(a, "transB", 0)) y = b.permute(y, { 1, 0 });
		Ref r = b.matmul(x, y);
		double alpha = af(a, "alpha", 1.0);
		if (alpha != 1.0) r = b.mul(r, alpha);
		if (has(in, 2)) {
			Ref c = tensor(in[2]);
			double beta = af(a, "beta", 1.0);
			r = b.add(r, beta != 1.0 ? b.mul(c, beta) : c);
		}
		return r;
	}

	Val cast(const Val &x, int dt)
	{
		if (x.vec()) {
			if (x.s.known() && small_int_dtype(dt)) { SV s = x.s; s.dt = dt; return Val(s); }
			if (!x.s.known() && (dt == SK_INT32 || dt == SK_INT64)) { SV s = x.s; s.dt = dt; return Val(s); }
		}
		return Val(cast_to(tensor(x), dt));
	}

	Items dims_of_val(const Val &x) { return x.vec() ? Items{ Item((int64_t)x.s.items.size()) } : b.dims(tensor(x)); }

	Val shape_op(const Val &x, const Attrs &a)
	{
		Items dims = dims_of_val(x);
		int64_t n = (int64_t)dims.size(), start = ai(a, "start", 0), end = attr(a, "end") ? ai(a, "end", n) : n;
		start = start < 0 ? std::max<int64_t>(0, wadd(start, n)) : std::min(start, n);
		end = end < 0 ? std::max<int64_t>(0, wadd(end, n)) : std::min(end, n);
		SV r;
		for (int64_t i = start; i < end; i++) r.items.push_back(dims[i]);
		r.dt = SK_INT64;
		return Val(r);
	}

	Val size_op(const Val &x)
	{
		Item p(1);
		for (const Item &d : dims_of_val(x)) {
			if (p.is_int && d.is_int) p = Item(wmul(p.v, d.v));
			else p = Item(b.mul(p.opd(), d.opd()));
		}
		SV r;
		r.items.push_back(p);
		r.scalar = true;
		r.dt = SK_INT64;
		return Val(r);
	}

	Ref constant_of_shape(const Val &shape, const Attrs &a)
	{
		Items dims = dim_list(shape);
		int dt = SK_FLOAT32;
		Opd value(int64_t(0));
		const Attr *v = attr(a, "value");
		if (v && v->type == A_TENSOR) {
			dt = v->t.dtype;
			if (dt < 0) raise(SK_E_BACKEND, "ConstantOfShape: an element type that libskein does not know");
			if (!v->t.data.empty() || v->t.in_file) {
				Val c = constant(v->t);
				value = c.vec() ? Opd(c.s.items.at(0).v) : tensor_scalar(c.e);
			}
		}
		Opd val = float_dtype(dt) ? Opd(value.kind == 3 ? value.d : (double)value.i) : dt == SK_BOOL ? Opd(value.kind == 3 ? value.d != 0 : value.i != 0) : Opd(value.kind == 3 ? (int64_t)value.d : value.i);
		return b.full(dims, val, dt);
	}

	Ref range(const std::vector<Val> &in)
	{
		auto arg = [&](size_t i) -> Opd {
			const Val &v = in.at(i);
			if (v.vec()) { if (v.s.known()) return Opd(v.s.items.at(0).v); return tensor(v); }
			return T(in, i);
		};
		int dt = in.at(0).vec() ? in[0].s.dt : dtype(T(in, 0));
		if (dt < 0) dt = SK_INT64;
		return b.arange(arg(0), arg(1), arg(2), dt);
	}

	/* a list of dims (ints and 0-d expressions) from a shape tensor value */
	Items dim_list(const Val &shape)
	{
		SV s;
		if (sv(shape, s)) return s.items;
		Ref t = tensor(shape);
		Item n = b.dim(t, 0);
		if (!n.is_int) raise(SK_E_BACKEND, "A shape tensor of unknown length cannot be used");
		Items items;
		for (int64_t i = 0; i < n.v; i++) items.push_back(Item(b.take(t, i, 0)));
		return items;
	}

	Val reshape_op(const Val &xv, const Val &shape, int64_t allowzero)
	{
		if (xv.vec()) {   /* a shape value as a scalar or a vector (a dimension unsqueezed by Reshape, as exporters write it): it stays a shape value */
			SV t;
			if (sv(shape, t) && t.known() && t.items.size() <= 1) {
				int64_t n = t.items.empty() ? 1 : t.items[0].v;
				if (n == -1 || n == (int64_t)xv.s.items.size()) { SV r = xv.s; r.scalar = t.items.empty(); return Val(r); }
			}
		}
		Ref x = tensor(xv);
		Items dims = dim_list(shape);
		if (!allowzero) {
			Items xd = b.dims(x);
			for (size_t i = 0; i < dims.size(); i++) if (dims[i].is_int && dims[i].v == 0) { if (i >= xd.size()) raise(SK_E_VALUE, "Reshape: a 0 beyond the rank of the input"); dims[i] = xd[i]; }
		}
		return Val(b.reshape(x, dims));
	}

	bool axes_arg(const std::vector<Val> &in, const Attrs &a, size_t i, bool as_input, std::vector<int64_t> &out)
	{
		if (as_input) {
			if (!has(in, i)) return false;
			SV s;
			if (!sv(in[i], s) || !s.known()) raise(SK_E_BACKEND, "The axes of an operator must be constants");
			for (const Item &x : s.items) out.push_back(x.v);
			return true;
		}
		const std::vector<int64_t> *p = aints(a, "axes");
		if (!p) return false;
		out = *p;
		return true;
	}

	Val unsqueeze(const Val &xv, const std::vector<int64_t> *axes)
	{
		if (xv.vec()) {
			if (xv.s.scalar && axes && axes->size() == 1 && (*axes)[0] == 0) { SV s = xv.s; s.scalar = false; return Val(s); }
			raise(SK_E_BACKEND, "Unsqueeze of a shape value other than a scalar");
		}
		if (!axes) raise(SK_E_BACKEND, "Unsqueeze without axes");
		Ref x = tensor(xv);
		Items dims = b.dims(x);
		int64_t rank = (int64_t)(dims.size() + axes->size());
		std::set<int64_t> ax;
		for (int64_t a : *axes) ax.insert(a < 0 ? a + rank : a);
		Items out;
		size_t j = 0;
		for (int64_t i = 0; i < rank; i++) {
			if (ax.count(i)) out.push_back(Item(1));
			else { if (j >= dims.size()) raise(SK_E_VALUE, "Unsqueeze: invalid axes"); out.push_back(dims[j++]); }
		}
		return Val(b.reshape(x, out));
	}

	Val squeeze(const Val &xv, const std::vector<int64_t> *axes)
	{
		if (xv.vec()) { SV s = xv.s; s.scalar = true; return Val(s); }
		Ref x = tensor(xv);
		Items dims = b.dims(x);
		int64_t rank = (int64_t)dims.size();
		std::set<int64_t> ax;
		if (!axes) { for (int64_t i = 0; i < rank; i++) if (dims[i].is_int && dims[i].v == 1) ax.insert(i); }
		else for (int64_t a : *axes) ax.insert(a < 0 ? a + rank : a);
		Items out;
		for (int64_t i = 0; i < rank; i++) if (!ax.count(i)) out.push_back(dims[i]);
		return Val(b.reshape(x, out));
	}

	Item product(const Items &l)
	{
		Item c(1);
		for (const Item &d : l) {
			if (c.is_int && d.is_int) c = Item(wmul(c.v, d.v));
			else c = Item(b.mul(c.opd(), d.opd()));
		}
		return c;
	}

	Ref flatten(const Ref &x, int64_t axis)
	{
		Items dims = b.dims(x);
		if (axis < 0) axis += (int64_t)dims.size();
		axis = std::max<int64_t>(0, std::min<int64_t>(axis, (int64_t)dims.size()));
		return b.reshape(x, { product(Items(dims.begin(), dims.begin() + axis)), product(Items(dims.begin() + axis, dims.end())) });
	}

	Ref expand(const Val &xv, const Val &shape)
	{
		Ref x = tensor(xv);
		Items target = dim_list(shape), xd = b.dims(x);
		size_t rank = std::max(xd.size(), target.size());
		while (xd.size() < rank) xd.insert(xd.begin(), Item(1));
		while (target.size() < rank) target.insert(target.begin(), Item(1));
		Items out;
		for (size_t i = 0; i < rank; i++) {
			const Item &t = target[i], &d = xd[i];
			/* a dimension that is 1 on one side takes the other side; dynamic ones are resolved with maximum() (equal dimensions, or one of them 1) */
			if (t.is_int && d.is_int) out.push_back(t.v == 1 ? d : t);
			else if (t.is_int && t.v == 1) out.push_back(d);
			else if (d.is_int && d.v == 1) out.push_back(t);
			else out.push_back(Item(b.maximum(as_expr(t), as_expr(d))));
		}
		return b.broadcast_to(x, out);
	}

	Val gather(const Val &xv, const Val &idx, int64_t axis)
	{
		SV si;
		bool have_si = sv(idx, si);
		if (xv.vec() && have_si && si.known()) {
			Items items;
			int64_t n = (int64_t)xv.s.items.size();
			for (const Item &i : si.items) {
				int64_t k = i.v < 0 ? i.v + n : i.v;
				if (k < 0 || k >= n) raise(SK_E_VALUE, "Gather: an index is out of range in the model's shape arithmetic");
				items.push_back(xv.s.items[k]);
			}
			SV r;
			r.dt = xv.s.dt;
			if (si.scalar) { r.items = { items.at(0) }; r.scalar = true; } else r.items = items;
			return Val(r);
		}
		Ref x = tensor(xv);
		Ref i = have_si && si.known() ? tensor(Val(si)) : tensor(idx);
		return Val(b.take(x, i, axis));
	}

	static std::vector<int64_t> py_range(int64_t n, int64_t start, int64_t stop, int64_t step)
	{
		std::vector<int64_t> r;
		if (step == 0) raise(SK_E_VALUE, "Slice: a step of 0");
		start = start < 0 ? std::max<int64_t>(step < 0 ? -1 : 0, wadd(start, n)) : std::min(start, step < 0 ? n - 1 : n);
		stop = stop < 0 ? std::max<int64_t>(step < 0 ? -1 : 0, wadd(stop, n)) : std::min(stop, step < 0 ? n - 1 : n);
		if (start < 0 && step > 0) start = 0;
		if (step > 0) for (int64_t i = start; i < stop; i += step) { r.push_back(i); if (step >= stop - i) break; }
		else for (int64_t i = start; i > stop; i += step) { r.push_back(i); if (-(step + 1) >= i - stop - 1) break; }
		return r;
	}

	Val slice_op(const std::vector<Val> &in, const Attrs &a, int64_t os)
	{
		Items starts, ends, axes, steps;
		bool have_axes = false, have_steps = false;
		if (os >= 10) {
			starts = sv_or_fail(in.at(1), "The starts of a Slice").items;
			ends = sv_or_fail(in.at(2), "The ends of a Slice").items;
			if (has(in, 3)) { axes = sv_or_fail(in[3], "The axes of a Slice").items; have_axes = true; }
			if (has(in, 4)) { steps = sv_or_fail(in[4], "The steps of a Slice").items; have_steps = true; }
		} else {
			const std::vector<int64_t> *s = aints(a, "starts"), *e = aints(a, "ends"), *x = aints(a, "axes");
			if (!s || !e) raise(SK_E_BACKEND, "Slice without starts or ends");
			for (int64_t v : *s) starts.push_back(Item(v));
			for (int64_t v : *e) ends.push_back(Item(v));
			if (x) { for (int64_t v : *x) axes.push_back(Item(v)); have_axes = true; }
		}
		if (!have_axes) for (size_t i = 0; i < starts.size(); i++) axes.push_back(Item((int64_t)i));
		if (!have_steps) for (size_t i = 0; i < starts.size(); i++) steps.push_back(Item(1));
		if (ends.size() < starts.size() || axes.size() < starts.size() || steps.size() < starts.size()) raise(SK_E_BACKEND, "Slice: starts, ends, axes and steps differ in length");
		const Val &xv = in.at(0);
		if (xv.vec()) {
			if (starts.empty()) raise(SK_E_BACKEND, "Slice of a shape value without bounds");
			if (!starts[0].is_int || !ends[0].is_int || !steps[0].is_int) raise(SK_E_BACKEND, "Slice of a shape value with dynamic bounds");
			SV r;
			for (int64_t i : py_range((int64_t)xv.s.items.size(), starts[0].v, ends[0].v, steps[0].v)) r.items.push_back(xv.s.items[i]);
			r.dt = xv.s.dt;
			return Val(r);
		}
		Ref x = tensor(xv);
		int rank = ndim(x);
		if (rank < 0) raise(SK_E_BACKEND, "Slice of a value of unknown rank");
		std::vector<Range> ranges((size_t)rank);
		Items dims = b.dims(x);
		for (size_t k = 0; k < starts.size(); k++) {
			if (!axes[k].is_int) raise(SK_E_BACKEND, "Slice with axes that are not constant");
			int64_t ax = axes[k].v < 0 ? axes[k].v + rank : axes[k].v;
			if (ax < 0 || ax >= rank) raise(SK_E_VALUE, "Slice: axis %" PRId64 " is out of range", axes[k].v);
			if (!steps[k].is_int) raise(SK_E_BACKEND, "Slice with a step that is not constant");
			int64_t st = steps[k].v;
			Bound s(starts[k]), e(ends[k]);
			const Item &dim = dims[ax];
			if (dim.is_int) {
				/* ONNX clamps its bounds into the tensor before it counts: start into [0, dim] (dim - 1 when stepping down), end into [0, dim] ([-1, dim - 1] down) */
				if (s.it.is_int) {
					int64_t v = s.it.v < 0 ? wadd(s.it.v, dim.v) : s.it.v;
					v = st > 0 ? std::min(std::max<int64_t>(v, 0), dim.v) : std::min(std::max<int64_t>(v, 0), dim.v - 1);
					s = Bound(v);
				}
				if (e.it.is_int) {
					int64_t v = e.it.v < 0 ? wadd(e.it.v, dim.v) : e.it.v;
					v = st > 0 ? std::min(std::max<int64_t>(v, 0), dim.v) : std::min(std::max<int64_t>(v, -1), dim.v - 1);
					e = v == -1 ? Bound() : Bound(v);   /* -1: down to and including the first element */
				}
			} else {
				const int64_t big = (int64_t)1 << 31;   /* a dynamic dimension: limits like INT64_MAX mean "to the end" */
				if (e.it.is_int && (e.it.v >= big || e.it.v <= -big)) e = st > 0 ? (e.it.v > 0 ? Bound() : Bound(0)) : (e.it.v < 0 ? Bound() : Bound(big));
				if (s.it.is_int && (s.it.v >= big || s.it.v <= -big)) s = st > 0 ? (s.it.v > 0 ? Bound(big) : Bound(0)) : (s.it.v > 0 ? Bound() : Bound(-big));
			}
			ranges[ax].start = s; ranges[ax].stop = e; ranges[ax].step = st;
		}
		return Val(b.slice(x, ranges));
	}

	Val concat_op(const std::vector<Val> &in, int64_t axis)
	{
		bool all_sv = true;
		for (const Val &v : in) {
			SV s;
			if (!(v.vec() || (v.k == Val::EXPR && is_tensor(v.e) && small_ints(v.e, s)))) all_sv = false;
		}
		if (all_sv && axis == 0) {
			SV r;
			for (const Val &v : in) {
				SV s;
				sv(v, s);
				r.items.insert(r.items.end(), s.items.begin(), s.items.end());
				if (r.dt < 0) r.dt = s.dt;
			}
			return Val(r);
		}
		std::vector<Ref> parts;
		for (size_t i = 0; i < in.size(); i++) parts.push_back(T(in, i));
		return Val(b.concat(parts, axis));
	}

	std::vector<Ref> split(const std::vector<Val> &in, const Attrs &a, const NodeD &n, int64_t os)
	{
		Ref x = T(in, 0);
		int rank = ndim(x);
		int64_t axis = ai(a, "axis", 0);
		if (axis < 0) axis += rank;
		if (axis < 0 || axis >= rank) raise(SK_E_VALUE, "Split: the axis is out of range");
		std::vector<int64_t> sizes;
		bool have = false;
		if (os >= 13) {
			if (has(in, 1)) { for (const Item &i : sv_or_fail(in[1], "The sizes of a Split").items) sizes.push_back(known(i, "The sizes of a Split")); have = true; }
		} else if (const std::vector<int64_t> *p = aints(a, "split")) { sizes = *p; have = true; }
		if (!have) {
			Item dim = b.dim(x, (int)axis);
			if (!dim.is_int) raise(SK_E_BACKEND, "Split of a dynamic dimension into equal parts");
			int64_t parts = ai(a, "num_outputs", (int64_t)n.outputs.size());
			if (parts <= 0) raise(SK_E_VALUE, "Split into no parts");
			int64_t each = (dim.v + parts - 1) / parts;
			if (parts > 4096) raise(SK_E_BACKEND, "Split into more than 4096 parts");
			for (int64_t i = 0; i < parts; i++) sizes.push_back(std::min(each, dim.v - i * each));
		}
		std::vector<Ref> outs;
		int64_t at = 0;
		for (int64_t s : sizes) {
			std::vector<Range> ranges((size_t)rank);
			ranges[axis].start = Bound(at);
			ranges[axis].stop = Bound(wadd(at, s));
			outs.push_back(b.slice(x, ranges));
			at = wadd(at, s);
		}
		return outs;
	}

	Ref tile(Ref x, const Val &repeats)
	{
		SV r;
		if (!sv(repeats, r) || !r.known()) raise(SK_E_BACKEND, "Tile with repeats that are not constant");
		for (size_t axis = 0; axis < r.items.size(); axis++) {
			int64_t times = r.items[axis].v;
			if (times > 64) raise(SK_E_BACKEND, "Tile with more than 64 repeats along an axis");   /* concat takes at most 64 tensors */
			if (times > 1) x = b.concat(std::vector<Ref>((size_t)times, x), (int64_t)axis);
		}
		return x;
	}

	Ref pad_op(const std::vector<Val> &in, const Attrs &a, int64_t os)
	{
		Ref x = T(in, 0);
		const std::string mode = as(a, "mode", "constant");
		if (mode != "constant" && mode != "reflect" && mode != "edge" && mode != "wrap") raise(SK_E_BACKEND, "Pad: the mode '%s'", mode.c_str());
		std::vector<int64_t> pads;
		Items pitems;
		if (os >= 11) pitems = sv_or_fail(in.at(1), "The pads of a Pad").items;
		else if (const std::vector<int64_t> *p = aints(a, "pads")) for (int64_t v : *p) pitems.push_back(Item(v));
		bool symbolic = false;
		for (const Item &i : pitems) { symbolic = symbolic || !i.is_int; pads.push_back(i.is_int ? i.v : 0); }
		Opd value(int64_t(0));
		if (os >= 11 && has(in, 2)) {
			const Val &cv = in[2];
			value = cv.vec() ? Opd(known(cv.s.items.at(0), "The value of a Pad")) : tensor_scalar(cv.e);
		} else if (const Attr *v = attr(a, "value")) value = v->type == A_INT ? Opd(v->i) : Opd(v->f);
		int rank = ndim(x);
		if (symbolic) {   /* widths the graph computes (a sequence padded to a multiple of a chunk; a token shift's 1 and -1): per end, max(-w, 0) cut, then
		                     * a block of max(w, 0) of the value concatenated */
			if (mode != "constant") raise(SK_E_VALUE, "Pad: the %s mode with widths that are not constants", mode.c_str());
			if ((int)pitems.size() < 2 * rank) raise(SK_E_BACKEND, "Pad: fewer pads than twice the rank");
			auto pos = [&](const Item &w, bool neg) -> Item {   /* max(w, 0), or max(-w, 0) */
				if (w.is_int) return Item(std::max<int64_t>(neg ? -w.v : w.v, 0));
				return Item(b.maximum(neg ? b.un("neg", w.e) : w.e, int64_t(0)));
			};
			for (int i = 0; i < rank; i++) {
				const Item &lo = pitems[i], &hi = pitems[i + rank];
				if (lo.is_int && hi.is_int && !lo.v && !hi.v) continue;
				Item clo = pos(lo, true), chi = pos(hi, true), plo = pos(lo, false), phi = pos(hi, false);
				if (!(clo.is_int && !clo.v && chi.is_int && !chi.v)) {
					std::vector<Range> cut((size_t)rank);
					Item d = b.dim(x, i);
					cut[i].start = Bound(clo);
					cut[i].stop = d.is_int && chi.is_int ? Bound(d.v - chi.v) : Bound(Item(b.sub(d.opd(), chi.opd())));
					x = b.slice(x, cut);
				}
				std::vector<Ref> cat;
				Items dl = b.dims(x), dh = dl;
				dl[i] = plo;
				dh[i] = phi;
				if (!(plo.is_int && !plo.v)) cat.push_back(b.full(dl, value, dtype(x)));
				cat.push_back(x);
				if (!(phi.is_int && !phi.v)) cat.push_back(b.full(dh, value, dtype(x)));
				if (cat.size() > 1) x = b.concat(cat, i);
			}
			return x;
		}
		if ((int)pads.size() < 2 * rank) raise(SK_E_BACKEND, "Pad: fewer pads than twice the rank");
		/* negative widths remove elements (torch's F.pad(x, (0, 0, 1, -1)), a token shift): a slice first, then the positive widths */
		std::vector<Range> cut((size_t)rank);
		bool any_cut = false;
		for (int i = 0; i < rank; i++) {
			if (pads[i] >= 0 && pads[i + rank] >= 0) continue;
			any_cut = true;
			if (pads[i] < 0) cut[i].start = Bound(-pads[i]);
			if (pads[i + rank] < 0) {
				Item d = b.dim(x, i);
				cut[i].stop = d.is_int ? Bound(d.v + pads[i + rank]) : Bound(Item(b.add(d.opd(), pads[i + rank])));
			}
		}
		if (any_cut) x = b.slice(x, cut);
		if (mode != "constant") {   /* reflect (no repeat of the edge), edge (the edge repeated), wrap: one take() per padded axis, the indices constants */
			for (int i = 0; i < rank; i++) {
				const int64_t lo = std::max<int64_t>(pads[i], 0), hi = std::max<int64_t>(pads[i + rank], 0);
				if (!lo && !hi) continue;
				const int64_t n = known(b.dim(x, i), "The size of an axis that Pad pads by reflection, edge or wrap");
				if (n < 1 || (mode == "reflect" && n < 2 && (lo || hi))) raise(SK_E_VALUE, "Pad: %s of an axis of %" PRId64, mode.c_str(), n);
				SV ix;
				ix.dt = SK_INT64;
				for (int64_t j = -lo; j < n + hi; j++) {
					int64_t k = j;
					if (mode == "edge") k = std::min(std::max<int64_t>(k, 0), n - 1);
					else if (mode == "wrap") k = ((k % n) + n) % n;
					else { const int64_t per = 2 * (n - 1); k = ((k % per) + per) % per; if (k >= n) k = per - k; }
					ix.items.push_back(Item(k));
				}
				x = b.take(x, tensor(Val(ix)), i);
			}
			return x;
		}
		std::vector<int64_t> widths;
		bool any = false;
		for (int i = 0; i < rank; i++) {
			widths.push_back(std::max<int64_t>(pads[i], 0));
			widths.push_back(std::max<int64_t>(pads[i + rank], 0));
			any = any || widths[2 * i] || widths[2 * i + 1];
		}
		return any ? b.pad(x, widths, value) : x;
	}

	Ref reduce(const std::string &op, const std::vector<Val> &in, const Attrs &a, int64_t os)
	{
		Ref x = T(in, 0);
		bool keep = ai(a, "keepdims", 1) != 0;
		bool as_input = op == "ReduceSum" ? os >= 13 : os >= 18;
		std::vector<int64_t> axes;
		bool have = axes_arg(in, a, 1, as_input, axes);
		if (!have && ai(a, "noop_with_empty_axes", 0)) return x;
		int rank = ndim(x);
		if (have) for (int64_t &ax : axes) if (ax < 0) ax += rank;
		const std::vector<int64_t> *ap = have ? &axes : nullptr;
		auto count = [&]() -> Opd {
			Item c(1);
			std::vector<int64_t> all;
			if (!have) for (int i = 0; i < rank; i++) all.push_back(i);
			for (int64_t ax : have ? axes : all) {
				Item d = b.dim(x, (int)ax);
				if (c.is_int && d.is_int) c = Item(wmul(c.v, d.v)); else c = Item(b.mul(c.opd(), d.opd()));
			}
			return c.opd();
		};
		if (op == "ReduceSum") return b.reduce("sum", x, ap, keep);
		if (op == "ReduceMean") return b.div(b.reduce("sum", x, ap, keep), count());
		if (op == "ReduceMax") return b.reduce("max", x, ap, keep);
		if (op == "ReduceMin") return b.un("neg", b.reduce("max", b.un("neg", x), ap, keep));
		if (op == "ReduceProd") return b.reduce("prod", x, ap, keep);
		if (op == "ReduceL1") return b.reduce("sum", b.where(b.less(x, int64_t(0)), b.un("neg", x), x), ap, keep);
		if (op == "ReduceL2") return b.un("sqrt", b.reduce("sum", b.mul(x, x), ap, keep));
		if (op == "ReduceSumSquare") return b.reduce("sum", b.mul(x, x), ap, keep);
		/* ReduceLogSumExp */
		Ref m = b.reduce("max", x, ap, true);
		Ref r = b.add(b.un("log", b.reduce("sum", b.un("exp", b.sub(x, m)), ap, true)), m);
		if (keep) return r;
		std::vector<int64_t> drop;
		if (have) drop = axes; else for (int i = 0; i < rank; i++) drop.push_back(i);
		Items out, dims = b.dims(r);
		for (int i = 0; i < (int)dims.size(); i++) if (std::find(drop.begin(), drop.end(), i) == drop.end()) out.push_back(dims[i]);
		return b.reshape(r, out);
	}

	/* before opset 13 the operand was flattened to 2-D at the axis, and the softmax taken over the second dimension */
	Ref softmax_op(const Ref &x, int64_t axis, bool log, int64_t os)
	{
		int rank = ndim(x);
		if (axis < 0) axis += rank;
		if (os >= 13 || axis == rank - 1) return softmax(x, axis, log);
		return b.reshape(softmax(flatten(x, axis), 1, log), b.dims(x));
	}

	Ref softmax(const Ref &x, int64_t axis, bool log)
	{
		Ref m = b.max1(x, axis, true);
		Ref z = b.sub(x, m);
		Ref e = b.un("exp", z);
		Ref s = b.sum1(e, axis, true);
		return log ? b.sub(z, b.un("log", s)) : b.div(e, s);
	}

	/* the first index of the largest (smallest) value along an axis */
	Ref argmax(const Ref &x, int64_t axis, bool keep, bool min)
	{
		int rank = ndim(x);
		if (axis < 0) axis += rank;
		Item n = b.dim(x, (int)axis);
		Ref v = min ? b.un("neg", x) : x;
		Items shape((size_t)rank, Item(1));
		shape[axis] = n;
		Ref idx = b.reshape(b.flip(b.arange(int64_t(0), n.opd(), int64_t(1), SK_INT32)), shape);   /* n-1-i (Int32: the maximum of Int64 values is not exact on every backend) */
		Ref score = b.where(b.equal(v, b.max1(v, axis, true)), idx, int64_t(-1));
		Opd last = n.is_int ? Opd(n.v - 1) : Opd(b.sub(n.opd(), int64_t(1)));
		return b.cast(b.sub(last, b.max1(score, axis, keep)), SK_INT64);
	}
};

} // namespace

/* ---- the API ---- */

SK_API sk_status sk_onnx_load(sk_context *ctx, const char *path, const sk_backend_spec *spec, sk_graph **out)
{
	if (!ctx || !path || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_onnx_load(): NULL argument");
	*out = nullptr;
	Importer imp(ctx);
	std::vector<std::string> rest;   /* the spec's options that are not the importer's */
	try {
		if (spec) {
			for (size_t i = 0; i < spec->noptions; i++) {
				std::string o = spec->options[i], k = o.substr(0, o.find('=')), v = o.find('=') == std::string::npos ? "" : o.substr(o.find('=') + 1);
				if (k == "fold") imp.fold = !(v == "false" || v == "0" || v == "\"\"" || v == "null");
				else if (k == "kv_cache") imp.shared_kv = v == "\"shared\"" || v == "shared";
				else rest.push_back(o);
			}
		}
		FileMap *m = map_file(path);
		if (!m) raise(SK_E_IO, "Cannot read the ONNX model '%s'", path);
		char resolved[PATH_MAX];
		std::string real = realpath(path, resolved) ? resolved : path;
		imp.maps[real] = m;
		Parser p;
		p.base = m->base;
		p.len = m->len;
		p.path = real;
		p.dir = real.find('/') == std::string::npos ? "." : real.substr(0, real.rfind('/'));
		if (p.dir.empty()) p.dir = "/";
		if (!p.model(imp.model)) raise(SK_E_IO, "'%s' is not an ONNX model (no graph found)", path);
		imp.path = p.path; imp.dir = p.dir;
		sk_graph *g = imp.run(nullptr);
		if (spec && spec->backend) {
			std::vector<const char *> ov;
			for (const std::string &o : rest) ov.push_back(o.c_str());
			sk_backend_spec s2 = *spec;
			s2.options = ov.data();
			s2.noptions = ov.size();
			sk_graph *g2 = nullptr;
			sk_status st = sk_graph_with_backend(g, &s2, &g2);
			sk_graph_release(g);
			if (st != SK_OK) return st;
			g = g2;
		}
		*out = g;
		return SK_OK;
	} catch (const Fail &f) {
		return fail(f.st, "%s", f.msg.c_str());
	} catch (const std::bad_alloc &) {
		return fail(SK_E_OUT_OF_MEMORY, "Out of memory while importing '%s'", path);
	} catch (const std::exception &e) {
		return fail(SK_E_IO, "The ONNX file '%s' could not be imported: %s", path, e.what());
	}
}

/* ---- saving: the program of a graph through the ONNX writer (onnxw/) ---- */

namespace {

struct SaveConsts {
	const sk_graph_program *e;
	std::vector<DLManagedTensorVersioned *> host;     /* per slot: a host copy of a captured tensor that is not contiguous host memory */
	std::vector<std::array<uint8_t, 16>> sb;          /* per slot: the bytes of a scalar */
	int64_t dims[SK_MAX_NDIM];
	~SaveConsts() { for (DLManagedTensorVersioned *t : host) if (t && t->deleter) t->deleter(t); }
};

bool save_const_get(void *ctx, int32_t slot, int *dt, const int64_t **dims, int *ndim, const void **raw, size_t *len)
{
	SaveConsts *sc = (SaveConsts *)ctx;
	const sk_step *s = &sc->e->program->steps[slot];

	if (s->kind == SK_STEP_PARAM) {
		const DLManagedTensorVersioned *t = sc->e->params[s->index];
		int64_t count = 1, acc = 1;
		bool contiguous = true;

		for (int i = t->dl_tensor.ndim - 1; i >= 0; i--) {
			int64_t st = t->dl_tensor.strides ? t->dl_tensor.strides[i] : acc;
			if (t->dl_tensor.shape[i] > 1 && st != acc) contiguous = false;
			acc *= t->dl_tensor.shape[i] ? t->dl_tensor.shape[i] : 1;
			count *= t->dl_tensor.shape[i];
		}
		if (!device_is_host(t->dl_tensor.device) || !contiguous) {   /* a contiguous host copy, made once */
			if (!sc->host[slot]) {
				DLManagedTensorVersioned *h = nullptr;
				if (device_is_host(t->dl_tensor.device)) {
					std::vector<int64_t> shape(t->dl_tensor.shape, t->dl_tensor.shape + t->dl_tensor.ndim);
					ConstTensor *c = const_new(s->dtype, shape);
					size_t n = (size_t)bytes_of(s->dtype, count);
					c->own = (uint8_t *)malloc(n ? n : 1);
					c->m.dl_tensor.data = c->own;
					if (copy_host(&c->m, t, "a captured tensor") != SK_OK) { const_deleter(&c->m); return false; }
					h = &c->m;
				} else if (sk_transfer(nullptr, t, "cpu", &h) != SK_OK) return false;
				sc->host[slot] = h;
			}
			t = sc->host[slot];
		}
		for (int i = 0; i < s->ndim; i++) sc->dims[i] = s->dims[i];
		*dt = s->dtype; *dims = sc->dims; *ndim = s->ndim;
		*raw = (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;
		*len = (size_t)bytes_of(s->dtype, count);
		if (s->dtype == SK_UINT4 || s->dtype == SK_INT4) {   /* two values to a byte, the first in the low nibble: UInt8 as MatMulNBits takes it */
			if (s->ndim < 1 || (sc->dims[s->ndim - 1] & 1)) return false;
			sc->dims[s->ndim - 1] /= 2;
			*dt = SK_UINT8;
		}
		return true;
	}
	if (s->kind == SK_STEP_OP && s->op == SKOP_CONSTANT) {
		const sk_scalar *v = &sc->e->scalars[s->index];
		if (float_dtype(s->dtype)) sk_convert(SK_FLOAT64, &v->d, 1, (sk_dtype)s->dtype, sc->sb[slot].data(), 1, 1);
		else sk_convert(SK_INT64, &v->i, 1, (sk_dtype)s->dtype, sc->sb[slot].data(), 1, 1);
		*dt = s->dtype; *dims = nullptr; *ndim = 0; *raw = sc->sb[slot].data();
		*len = dtype_size(s->dtype);
		return true;
	}
	return false;
}

} // namespace

/* one attempt of sk_onnx_save: the program of the graph as it is, or (primitives) with its named operations as their decompositions. *retry: it failed
 * on a named operation (or an ONNX node) that has a decomposition */
static sk_status onnx_save_program(const sk_graph *g, const char *path, bool primitives, bool *retry)
{
	sk_graph_program e;
	char why[200], err[300];
	sk_status st = SK_OK;
	bool decomposable = false;

	*retry = false;
	if ((st = primitives ? graph_program_primitives(g, &e) : graph_program(g, &e)) != SK_OK) return st;
	const sk_program *p = e.program;
	std::vector<int32_t> steps;
	std::vector<const char *> slot_names(p->nsteps ? p->nsteps : 1, nullptr);
	SaveConsts sc;
	sc.e = &e;
	sc.host.assign(p->nsteps ? p->nsteps : 1, nullptr);
	sc.sb.resize(p->nsteps ? p->nsteps : 1);
	for (uint32_t i = 0; i < p->nsteps; i++) decomposable = decomposable || p->steps[i].decomposable;
	for (uint32_t i = 0; i < p->nsteps && st == SK_OK; i++) {
		const sk_step *s = &p->steps[i];
		if (s->kind != SK_STEP_OP || s->op == SKOP_CONSTANT) continue;
		if ((s->op == SKOP_EXTERNAL && ow_attr(s, "onnx_model")) || (s->op == SKOP_RESULT && ow_attr(&p->steps[s->operands[0]], "onnx_model")))
			st = fail(SK_E_BACKEND, "save(): graphs that contain a whole loaded ONNX model (load() with import false) are not supported");
		else if (!ow_step_supported(p, i, why, sizeof why)) { st = fail(SK_E_BACKEND, "save(): cannot be written as ONNX: %s", why); *retry = s->decomposable; }
		steps.push_back((int32_t)i);
	}
	for (uint32_t i = 0; i < e.ninputs && st == SK_OK; i++) {
		if (e.input_names[i][0] == '_') st = fail(SK_E_VALUE, "save(): the input name '%s' starts with an underscore, which is reserved", e.input_names[i]);
		else if (!ow_onnx_type(p->steps[e.input_steps[i]].dtype)) st = fail(SK_E_VALUE, "save(): input '%s' has a dtype ONNX cannot represent", e.input_names[i]);
		else slot_names[e.input_steps[i]] = e.input_names[i];
	}
	for (uint32_t i = 0; i < e.noutputs && st == SK_OK; i++) {
		for (uint32_t j = 0; j < e.ninputs && st == SK_OK; j++)
			if (!strcmp(e.output_names[i], e.input_names[j])) st = fail(SK_E_VALUE, "save(): the output '%s' has the name of an input; a model cannot have both", e.output_names[i]);
		if (st != SK_OK) break;
		if (e.output_names[i][0] == '_') st = fail(SK_E_VALUE, "save(): the output name '%s' starts with an underscore, which is reserved", e.output_names[i]);
		else if (!ow_onnx_type(p->steps[e.output_steps[i]].dtype)) st = fail(SK_E_VALUE, "save(): output '%s' has a dtype ONNX cannot represent", e.output_names[i]);
	}
	if (st == SK_OK) {
		sk_onnx_consts consts = { save_const_get, &sc };
		/* large constants go to <model>.data next to the model (a ModelProto is limited to 2 GB) */
		std::string blob = std::string(path) + ".data", blob_name = blob.substr(blob.rfind('/') == std::string::npos ? 0 : blob.rfind('/') + 1);
		sk_onnx_job job = { steps.data(), (uint32_t)steps.size(), e.output_steps, e.output_names, e.noutputs, slot_names.data(), &consts, blob_name.c_str() };
		sk_onnx_model m;
		clear_error();
		if (!ow_translate(p, &job, &m, err, sizeof err)) { st = last_status() != SK_OK ? last_status() : fail(SK_E_BACKEND, "save(): cannot be written as ONNX: %s", err); *retry = decomposable; }
		else {
			FILE *f = fopen(path, "wb");
			if (!f) st = fail(SK_E_IO, "save(): cannot open '%s' for writing", path);
			else {
				if (fwrite(m.model, 1, m.model_len, f) != m.model_len) st = fail(SK_E_IO, "save(): could not write %s", path);
				if (fclose(f) != 0 && st == SK_OK) st = fail(SK_E_IO, "save(): could not write %s", path);
			}
			if (st == SK_OK && m.blob_len) {
				FILE *b = fopen(blob.c_str(), "wb");
				bool ok = b != nullptr;
				uint64_t at = 0;
				static const char zeros[64] = { 0 };

				for (uint32_t i = 0; ok && i < m.next; i++) {
					while (ok && at < m.ext[i].blob_off) { size_t k = (size_t)std::min<uint64_t>(sizeof zeros, m.ext[i].blob_off - at); ok = fwrite(zeros, 1, k, b) == k; at += k; }
					ok = ok && fwrite(m.ext[i].ptr, 1, m.ext[i].len, b) == m.ext[i].len;
					at += m.ext[i].len;
				}
				if (b && fclose(b) != 0) ok = false;
				if (!ok) st = fail(SK_E_IO, "save(): could not write %s", blob.c_str());
			} else if (st == SK_OK) unlink(blob.c_str());   /* none: no stale data file from an earlier save */
			ow_model_free(&m);
		}
	}
	graph_program_release(&e);
	return st;
}

SK_API sk_status sk_onnx_save(const sk_graph *g, const char *path)
{
	bool retry;

	if (!g || !path) return fail(SK_E_INVALID_ARGUMENT, "sk_onnx_save(): NULL argument");
	sk_status st = onnx_save_program(g, path, false, &retry);
	if (st != SK_OK && retry) st = onnx_save_program(g, path, true, &retry);   /* a named operation without an ONNX operator of its own: the whole program in primitives */
	return st;
}
