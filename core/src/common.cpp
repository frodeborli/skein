/* Errors, attribute lists, versions. */
#include "core.h"
#include <cstdio>

namespace sk {

namespace {
struct ErrorState {
	sk_error e = { SK_OK, "", nullptr, nullptr, 0, nullptr };
	std::string msg, detail;
};
thread_local ErrorState tls_error;
}

sk_status fail(sk_status st, const char *fmt, ...)
{
	char buf[1024];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	tls_error.msg = buf;
	tls_error.e.status = st;
	tls_error.e.message = tls_error.msg.c_str();
	tls_error.e.detail = nullptr;
	return st;
}

sk_status fail_detail(sk_status st, const char *message, const char *detail)
{
	fail(st, "%s", message ? message : "");
	if (detail) { tls_error.detail = detail; tls_error.e.detail = tls_error.detail.c_str(); }
	return st;
}

sk_status fail_err(const Err &e) { return fail(e.st, "%s", e.msg); }

void clear_error()
{
	tls_error.msg.clear();
	tls_error.e.status = SK_OK;
	tls_error.e.message = "";
	tls_error.e.detail = nullptr;
}

const sk_error *last_error() { return &tls_error.e; }
sk_status last_status() { return tls_error.e.status; }

/* ---- AttrList ---- */

void AttrList::add(const sk_attr &a)
{
	sk_attr c = a;
	auto keep = [this](const void *p, size_t n) -> void * {
		std::unique_ptr<char[]> b(new char[n ? n : 1]);
		if (n) memcpy(b.get(), p, n);
		void *r = b.get();
		blobs.push_back(std::move(b));
		return r;
	};

	c.name = (const char *)keep(a.name, strlen(a.name) + 1);
	switch (a.kind) {
	case SK_ATTR_STRING: c.u.s = (const char *)keep(a.u.s ? a.u.s : "", strlen(a.u.s ? a.u.s : "") + 1); break;
	case SK_ATTR_INTS: c.u.ints.data = (const int64_t *)keep(a.u.ints.data, a.u.ints.count * sizeof(int64_t)); break;
	case SK_ATTR_DIMS: {
		sk_dim *d = (sk_dim *)keep(a.u.dims.data, a.u.dims.count * sizeof(sk_dim));
		for (size_t i = 0; i < a.u.dims.count; i++) {
			d[i].symbol = nullptr;   /* attributes of external nodes are data: a symbolic entry keeps its value and name only */
			if (d[i].name) d[i].name = (const char *)keep(d[i].name, strlen(d[i].name) + 1);
		}
		c.u.dims.data = d;
		break;
	}
	case SK_ATTR_BYTES: c.u.bytes.data = keep(a.u.bytes.data, a.u.bytes.size); break;
	default: break;
	}
	v.push_back(c);
}

const sk_attr *AttrList::find(const char *name) const
{
	for (const sk_attr &a : v) if (!strcmp(a.name, name)) return &a;
	return nullptr;
}

void AttrList::key(std::string &k) const
{
	for (const sk_attr &a : v) {
		k.append(a.name);
		k.push_back(0);
		k.push_back((char)a.kind);
		switch (a.kind) {
		case SK_ATTR_INT: k.append((const char *)&a.u.i, 8); break;
		case SK_ATTR_FLOAT: k.append((const char *)&a.u.f, 8); break;
		case SK_ATTR_BOOL: k.push_back(a.u.b ? 1 : 0); break;
		case SK_ATTR_DTYPE: k.append((const char *)&a.u.dtype, sizeof a.u.dtype); break;
		case SK_ATTR_STRING: k.append(a.u.s); k.push_back(0); break;
		case SK_ATTR_INTS: k.append((const char *)&a.u.ints.count, sizeof(size_t)); k.append((const char *)a.u.ints.data, a.u.ints.count * 8); break;
		case SK_ATTR_DIMS:
			k.append((const char *)&a.u.dims.count, sizeof(size_t));
			for (size_t i = 0; i < a.u.dims.count; i++) { k.append((const char *)&a.u.dims.data[i].value, 8); if (a.u.dims.data[i].name) k.append(a.u.dims.data[i].name); k.push_back(0); }
			break;
		case SK_ATTR_BYTES: k.append((const char *)&a.u.bytes.size, sizeof(size_t)); k.append((const char *)a.u.bytes.data, a.u.bytes.size); break;
		}
	}
}

} // namespace sk

extern "C" {

SK_API const sk_error *sk_last_error(void) { return sk::last_error(); }
SK_API uint32_t sk_abi_version(void) { return SKEIN_ABI_VERSION; }
SK_API const char *sk_version(void) { return "0.1.0"; }

SK_API sk_status sk_dtype_promote(sk_dtype a, sk_dtype b, sk_dtype *out)
{
	sk::Err e;
	int r;

	if (a < 0 || a >= SK_DTYPE_COUNT || b < 0 || b >= SK_DTYPE_COUNT) return sk::fail(SK_E_INVALID_ARGUMENT, "sk_dtype_promote(): not a dtype");
	r = sk::promote(a, b, &e);
	if (r < 0) { *out = SK_DTYPE_UNKNOWN; return sk::fail_err(e); }
	*out = (sk_dtype)r;
	return SK_OK;
}

SK_API sk_status sk_dtype_describe(sk_dtype t, sk_dtype_info *out)
{
	if (t < 0 || t >= SK_DTYPE_COUNT) return sk::fail(SK_E_INVALID_ARGUMENT, "sk_dtype_describe(): not a dtype");
	out->name = sk::dtypes[t].name;
	out->value = sk::dtypes[t].value;
	out->kind = (sk_dtype_kind)sk::dtypes[t].kind;
	out->bits = sk::dtypes[t].bits;
	out->size = sk::dtypes[t].size;
	return SK_OK;
}

SK_API void sk_convert(sk_dtype src_dtype, const void *src, int64_t src_stride, sk_dtype dst_dtype, void *dst, int64_t dst_stride, int64_t n)
{
	sk::convert(src_dtype, (const uint8_t *)src, src_stride, dst_dtype, (uint8_t *)dst, dst_stride, n);
}

/* ---- not implemented in 0.1 ---- */

#define NOT_IMPLEMENTED(what) sk::fail(SK_E_UNSUPPORTED, "%s is not implemented in libskein %s", what, "0.1")

SK_API sk_status sk_profile_run(sk_context *, sk_profile_mode, const char *) { return NOT_IMPLEMENTED("sk_profile_run()"); }
SK_API sk_status sk_callback(sk_context *, const sk_callback_def *, const sk_value *, size_t, sk_expr **, size_t) { return NOT_IMPLEMENTED("sk_callback()"); }
SK_API sk_status sk_composite_register(sk_context *, const sk_composite_def *, sk_op_id *) { return NOT_IMPLEMENTED("sk_composite_register()"); }
SK_API sk_status sk_composite_load_file(sk_context *, const char *) { return NOT_IMPLEMENTED("sk_composite_load_file()"); }
SK_API sk_status sk_graph_call(const sk_graph *, const sk_binding *, size_t, sk_named_expr **, size_t *) { return NOT_IMPLEMENTED("sk_graph_call()"); }
SK_API sk_status sk_graph_plan(sk_graph *, char **) { return NOT_IMPLEMENTED("sk_graph_plan()"); }
SK_API void sk_free_string(char *s) { free(s); }
SK_API sk_status sk_onnx_load(sk_context *, const char *, const sk_backend_spec *, sk_graph **) { return NOT_IMPLEMENTED("sk_onnx_load()"); }
SK_API sk_status sk_onnx_save(const sk_graph *, const char *) { return NOT_IMPLEMENTED("sk_onnx_save()"); }
SK_API sk_status sk_node_register(sk_context *, const char *, const char *, const char *const *) { return NOT_IMPLEMENTED("sk_node_register()"); }
SK_API sk_status sk_node_unregister(sk_context *, const char *) { return NOT_IMPLEMENTED("sk_node_unregister()"); }

}
