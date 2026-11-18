// SPDX-License-Identifier: MIT OR Apache-2.0
/* A reader for the NodeProto of an ONNX node into a PHP array: Expression::$attributes of an ONNX node shows its operator's attributes. (The importer
 * itself is libskein's sk_onnx_load.) */
#include "../php_skein.h"
#include "onnx.h"
#include "pbr.h"
#include "zend_exceptions.h"
#include "ext/spl/spl_exceptions.h"
#include "ext/standard/php_string.h"
#include "zend_smart_str.h"
#include <fcntl.h>
#include <sys/stat.h>
#ifndef _WIN32
# include <sys/mman.h>
# include <unistd.h>
#endif

typedef struct { const uint8_t *base; size_t len; const char *path; char *dir; } pctx;

#define BAD(...) do { zend_throw_exception_ex(spl_ce_RuntimeException, 0, __VA_ARGS__); return false; } while (0)

static void add_str(zval *arr, const char *key, pbr s) { add_assoc_stringl(arr, key, (const char *)s.p, (size_t)(s.e - s.p)); }

static void put_dtype(zval *arr, int onnx_type)
{
	int dt = bo_dtype_from_onnx(onnx_type);
	zval z;

	if (dt >= 0) { buffers_dtype_to_zval(dt, &z); add_assoc_zval(arr, "dtype", &z); }
	else add_assoc_null(arr, "dtype");
	add_assoc_long(arr, "onnx_type", onnx_type);
}

/* a repeated int64 field, packed or not, appended to list */
static bool rd_ints(pbr *r, uint32_t wire, zval *list)
{
	if (wire == 2) {
		pbr sub;
		uint64_t v;

		if (!pbr_len(r, &sub)) return false;
		while (sub.p < sub.e) { if (!pbr_varint(&sub, &v)) return false; add_next_index_long(list, (zend_long)v); }
		return true;
	} else {
		uint64_t v;

		if (!pbr_varint(r, &v)) return false;
		add_next_index_long(list, (zend_long)v);
		return true;
	}
}

static bool rd_floats(pbr *r, uint32_t wire, zval *list)
{
	uint32_t u;
	float f;

	if (wire == 2) {
		pbr sub;

		if (!pbr_len(r, &sub)) return false;
		while (sub.p < sub.e) { if (!pbr_fixed32(&sub, &u)) return false; memcpy(&f, &u, 4); add_next_index_double(list, (double)f); }
		return true;
	}
	if (!pbr_fixed32(r, &u)) return false;
	memcpy(&f, &u, 4);
	add_next_index_double(list, (double)f);
	return true;
}

/* TensorProto into a descriptor array: name, dims, dtype, onnx_type and the bytes as "data" (a string in the layout of the dtype), or "file", "offset", "length" */
static bool parse_tensor(pctx *c, pbr t, zval *out, bool initializer)
{
	zval dims, ints32, ints64, extkeys;
	smart_str fdata = {0}, ddata = {0};
	pbr name = {0}, raw = {0};
	bool have_raw = false, external = false, have_f = false, have_d = false, have_i32 = false, have_i64 = false, have_u64 = false;
	int dtype = 0;
	char *ext_loc = NULL;
	zend_long ext_off = 0, ext_len = -1;
	uint32_t field, wire;

	array_init(&dims); array_init(&ints32); array_init(&ints64); array_init(&extkeys);
	while (pbr_field(&t, &field, &wire)) {
		pbr sub;
		uint64_t v;

		switch (field) {
		case 1: if (!rd_ints(&t, wire, &dims)) goto bad; break;
		case 2: if (!pbr_varint(&t, &v)) goto bad; dtype = (int)v; break;
		case 4:   /* float_data */
			if (wire == 2) { if (!pbr_len(&t, &sub)) goto bad; smart_str_appendl(&fdata, (const char *)sub.p, (size_t)(sub.e - sub.p)); }
			else { uint32_t u; if (!pbr_fixed32(&t, &u)) goto bad; smart_str_appendl(&fdata, (const char *)&u, 4); }
			have_f = true;
			break;
		case 5: if (!rd_ints(&t, wire, &ints32)) goto bad; have_i32 = true; break;
		case 7: if (!rd_ints(&t, wire, &ints64)) goto bad; have_i64 = true; break;
		case 11: if (!rd_ints(&t, wire, &ints64)) goto bad; have_u64 = true; break;
		case 8: if (!pbr_len(&t, &name)) goto bad; break;
		case 9: if (!pbr_len(&t, &raw)) goto bad; have_raw = true; break;
		case 10:  /* double_data */
			if (wire == 2) { if (!pbr_len(&t, &sub)) goto bad; smart_str_appendl(&ddata, (const char *)sub.p, (size_t)(sub.e - sub.p)); }
			else { if (t.e - t.p < 8) goto bad; smart_str_appendl(&ddata, (const char *)t.p, 8); t.p += 8; }
			have_d = true;
			break;
		case 13: {   /* external_data: key/value strings */
			pbr e, k = {0}, val = {0};
			uint32_t f2, w2;

			if (!pbr_len(&t, &e)) goto bad;
			while (pbr_field(&e, &f2, &w2)) {
				if (f2 == 1 && w2 == 2) { if (!pbr_len(&e, &k)) goto bad; }
				else if (f2 == 2 && w2 == 2) { if (!pbr_len(&e, &val)) goto bad; }
				else if (!pbr_skip(&e, w2)) goto bad;
			}
			if (k.p) {
				char *vs = estrndup((const char *)val.p, (size_t)(val.e - val.p));

				if ((size_t)(k.e - k.p) == 8 && !memcmp(k.p, "location", 8)) { if (ext_loc) efree(ext_loc); ext_loc = vs; vs = NULL; }
				else if ((size_t)(k.e - k.p) == 6 && !memcmp(k.p, "offset", 6)) ext_off = (zend_long)strtoll(vs, NULL, 10);
				else if ((size_t)(k.e - k.p) == 6 && !memcmp(k.p, "length", 6)) ext_len = (zend_long)strtoll(vs, NULL, 10);
				if (vs) efree(vs);
			}
			external = true;
			break;
		}
		case 14: if (!pbr_varint(&t, &v)) goto bad; external = v == 1; break;
		default: if (!pbr_skip(&t, wire)) goto bad;
		}
	}
	if (t.bad) goto bad;
	array_init(out);
	if (name.p) add_str(out, "name", name); else add_assoc_string(out, "name", "");
	add_assoc_zval(out, "dims", &dims);
	put_dtype(out, dtype);
	{
		int dt = bo_dtype_from_onnx(dtype);
		size_t es = dt >= 0 ? buffers_dtype_describe(dt)->size : 0;

		if (external && ext_loc) {
			char *full = ext_loc[0] == '/' ? estrdup(ext_loc) : NULL;

			if (!full) spprintf(&full, 0, "%s/%s", c->dir, ext_loc);
			add_assoc_string(out, "file", full);
			add_assoc_long(out, "offset", ext_off);
			add_assoc_long(out, "length", ext_len);
			efree(full);
		} else if (have_raw) {
			size_t n = (size_t)(raw.e - raw.p);

			if (initializer && n >= 4096 && c->base && raw.p >= c->base && raw.e <= c->base + c->len) {
				add_assoc_string(out, "file", c->path);
				add_assoc_long(out, "offset", (zend_long)(raw.p - c->base));
				add_assoc_long(out, "length", (zend_long)n);
			} else add_str(out, "data", raw);
		} else if (have_f) { smart_str_0(&fdata); add_assoc_str(out, "data", fdata.s ? fdata.s : ZSTR_EMPTY_ALLOC()); memset(&fdata, 0, sizeof fdata); }
		else if (have_d) { smart_str_0(&ddata); add_assoc_str(out, "data", ddata.s ? ddata.s : ZSTR_EMPTY_ALLOC()); memset(&ddata, 0, sizeof ddata); }
		else if ((have_i32 || have_i64 || have_u64) && es) {
			smart_str s = {0};
			zval *z;
			HashTable *src = Z_ARRVAL(have_i32 ? ints32 : ints64);

			ZEND_HASH_FOREACH_VAL(src, z) {
				int64_t v = Z_LVAL_P(z);
				uint8_t b[8];

				memcpy(b, &v, 8);   /* little endian: the low bytes are the value, truncated to the element size */
				smart_str_appendl(&s, (const char *)b, have_i32 && es > 4 ? 4 : es);
			} ZEND_HASH_FOREACH_END();
			smart_str_0(&s);
			add_assoc_str(out, "data", s.s ? s.s : ZSTR_EMPTY_ALLOC());
		} else add_assoc_string(out, "data", "");
	}
	zval_ptr_dtor(&ints32); zval_ptr_dtor(&ints64); zval_ptr_dtor(&extkeys);
	smart_str_free(&fdata); smart_str_free(&ddata);
	if (ext_loc) efree(ext_loc);
	return true;
bad:
	zval_ptr_dtor(&dims); zval_ptr_dtor(&ints32); zval_ptr_dtor(&ints64); zval_ptr_dtor(&extkeys);
	smart_str_free(&fdata); smart_str_free(&ddata);
	if (ext_loc) efree(ext_loc);
	BAD("The ONNX file is damaged (a TensorProto)");
}

/* AttributeProto: stores name => value into attrs */
static bool parse_attribute(pctx *c, pbr a, zval *attrs)
{
	pbr name = {0}, s = {0}, tensor = {0};
	zval floats, ints, strings, val;
	double f = 0;
	zend_long i = 0;
	int type = 0;
	bool have_t = false, have_g = false;
	uint32_t field, wire;

	array_init(&floats); array_init(&ints); array_init(&strings);
	while (pbr_field(&a, &field, &wire)) {
		uint64_t v;
		pbr sub;

		switch (field) {
		case 1: if (!pbr_len(&a, &name)) goto bad; break;
		case 2: { uint32_t u; float fl; if (!pbr_fixed32(&a, &u)) goto bad; memcpy(&fl, &u, 4); f = (double)fl; break; }
		case 3: if (!pbr_varint(&a, &v)) goto bad; i = (zend_long)v; break;
		case 4: if (!pbr_len(&a, &s)) goto bad; break;
		case 5: if (!pbr_len(&a, &tensor)) goto bad; have_t = true; break;
		case 6: if (!pbr_len(&a, &sub)) goto bad; have_g = true; break;
		case 7: if (!rd_floats(&a, wire, &floats)) goto bad; break;
		case 8: if (!rd_ints(&a, wire, &ints)) goto bad; break;
		case 9: if (!pbr_len(&a, &sub)) goto bad; add_next_index_stringl(&strings, (const char *)sub.p, (size_t)(sub.e - sub.p)); break;
		case 20: if (!pbr_varint(&a, &v)) goto bad; type = (int)v; break;
		default: if (!pbr_skip(&a, wire)) goto bad;
		}
	}
	if (a.bad || !name.p) goto bad;
	switch (type) {
	case 1: ZVAL_DOUBLE(&val, f); break;
	case 2: ZVAL_LONG(&val, i); break;
	case 3: ZVAL_STRINGL(&val, (const char *)s.p, s.p ? (size_t)(s.e - s.p) : 0); break;
	case 4:
		if (!have_t || !parse_tensor(c, tensor, &val, false)) goto bad;
		add_assoc_bool(&val, "__tensor", 1);
		break;
	case 5: array_init(&val); add_assoc_bool(&val, "__graph", 1); (void)have_g; break;
	case 6: ZVAL_COPY(&val, &floats); break;
	case 7: ZVAL_COPY(&val, &ints); break;
	case 8: ZVAL_COPY(&val, &strings); break;
	default:   /* attributes of other kinds (tensors, graphs, type protos) are left to the opaque path: the raw node carries them */
		array_init(&val); add_assoc_bool(&val, "__unsupported", 1); add_assoc_long(&val, "type", type);
	}
	add_assoc_zval_ex(attrs, (const char *)name.p, (size_t)(name.e - name.p), &val);
	zval_ptr_dtor(&floats); zval_ptr_dtor(&ints); zval_ptr_dtor(&strings);
	return true;
bad:
	zval_ptr_dtor(&floats); zval_ptr_dtor(&ints); zval_ptr_dtor(&strings);
	BAD("The ONNX file is damaged (an AttributeProto)");
}

/* NodeProto into ['op', 'domain', 'name', 'inputs', 'outputs', 'attrs', 'raw'] */
static bool parse_node(pctx *c, const uint8_t *p, size_t n, zval *out)
{
	pbr r = { p, p + n, false };
	zval in, outs, attrs;
	pbr op = {0}, domain = {0}, name = {0};
	uint32_t field, wire;

	array_init(&in); array_init(&outs); array_init(&attrs);
	while (pbr_field(&r, &field, &wire)) {
		pbr sub;

		switch (field) {
		case 1: if (!pbr_len(&r, &sub)) goto bad; add_next_index_stringl(&in, (const char *)sub.p, (size_t)(sub.e - sub.p)); break;
		case 2: if (!pbr_len(&r, &sub)) goto bad; add_next_index_stringl(&outs, (const char *)sub.p, (size_t)(sub.e - sub.p)); break;
		case 3: if (!pbr_len(&r, &name)) goto bad; break;
		case 4: if (!pbr_len(&r, &op)) goto bad; break;
		case 5: if (!pbr_len(&r, &sub)) goto bad; if (!parse_attribute(c, sub, &attrs)) goto fail; break;
		case 7: if (!pbr_len(&r, &domain)) goto bad; break;
		default: if (!pbr_skip(&r, wire)) goto bad;
		}
	}
	if (r.bad || !op.p) goto bad;
	array_init(out);
	add_str(out, "op", op);
	if (domain.p) add_str(out, "domain", domain); else add_assoc_string(out, "domain", "");
	if (name.p) add_str(out, "name", name); else add_assoc_string(out, "name", "");
	add_assoc_zval(out, "inputs", &in);
	add_assoc_zval(out, "outputs", &outs);
	add_assoc_zval(out, "attrs", &attrs);
	add_assoc_stringl(out, "raw", (const char *)p, n);
	return true;
bad:
	zend_throw_exception_ex(spl_ce_RuntimeException, 0, "The ONNX file is damaged (a NodeProto)");
fail:
	zval_ptr_dtor(&in); zval_ptr_dtor(&outs); zval_ptr_dtor(&attrs);
	return false;
}

bool bo_parse_node_public(const uint8_t *p, size_t n, zval *out)
{
	pctx c = { NULL, 0, "", "." };

	return parse_node(&c, p, n, out);
}

