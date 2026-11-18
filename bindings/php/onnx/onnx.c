// SPDX-License-Identifier: MIT OR Apache-2.0
/* Skein\onnx\: load() over libskein's ONNX importer (sk_onnx_load) and save() over its writer (sk_onnx_save): ONNX the file format, no ONNX
 * Runtime (the onnxruntime plugin was removed in round 37; its last commit is tagged pre-ort-iree-removal). */
#include "../php_skein.h"
#include "onnx.h"
#include "zend_exceptions.h"
#include "zend_smart_str.h"
#include "ext/json/php_json.h"
#include "onnx_arginfo.h"

int bo_dtype_from_onnx(int t)
{
	switch (t) {
	case 1: return BUFFERS_DT_FLOAT32; case 2: return BUFFERS_DT_UINT8; case 3: return BUFFERS_DT_INT8; case 4: return BUFFERS_DT_UINT16; case 5: return BUFFERS_DT_INT16;
	case 6: return BUFFERS_DT_INT32; case 7: return BUFFERS_DT_INT64; case 9: return BUFFERS_DT_BOOL; case 10: return BUFFERS_DT_FLOAT16; case 11: return BUFFERS_DT_FLOAT64;
	case 12: return BUFFERS_DT_UINT32; case 13: return BUFFERS_DT_UINT64; case 16: return BUFFERS_DT_BFLOAT16;
	}
	return -1;
}

/* an option's value as JSON (the importer's kv_cache) */
static bool encode(zval *v, smart_str *s)
{
	return php_json_encode(s, v, PHP_JSON_UNESCAPED_SLASHES | PHP_JSON_UNESCAPED_UNICODE | PHP_JSON_PRESERVE_ZERO_FRACTION) == SUCCESS;
}

zend_object *ps_graph_wrap(sk_graph *g);   /* graph.c */
sk_graph *ps_graph_handle(zend_object *o);

/* Skein\onnx\load(): libskein's sk_onnx_load() turns the file into expressions; $options: the importer's (fold, kv_cache) */
ZEND_FUNCTION(Skein_onnx_load)
{
	zend_string *path;
	HashTable *options = NULL;
	smart_str *opts;
	const char **optv;
	uint32_t n = 0;
	sk_backend_spec spec;
	sk_graph *g = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 2)
		Z_PARAM_PATH_STR(path)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT(options)
	ZEND_PARSE_PARAMETERS_END();
	opts = ecalloc((options ? zend_hash_num_elements(options) : 0) + 1, sizeof *opts);
	optv = ecalloc((options ? zend_hash_num_elements(options) : 0) + 1, sizeof *optv);
	if (options) {
		zend_string *k;
		zval *v;

		ZEND_HASH_FOREACH_STR_KEY_VAL(options, k, v) {
			if (!k || (!zend_string_equals_literal(k, "fold") && !zend_string_equals_literal(k, "kv_cache"))) {
				for (uint32_t i = 0; i < n; i++) smart_str_free(&opts[i]);
				efree(opts); efree(optv);
				zend_argument_value_error(2, "has an option %s%s%s: the importer's are 'fold' and 'kv_cache'", k ? "'" : "", k ? ZSTR_VAL(k) : "without a name", k ? "'" : "");
				RETURN_THROWS();
			}
			smart_str_append(&opts[n], k);
			smart_str_appendc(&opts[n], '=');
			if (zend_string_equals_literal(k, "fold")) smart_str_appends(&opts[n], zend_is_true(v) ? "true" : "false");
			else encode(v, &opts[n]);
			smart_str_0(&opts[n]);
			n++;
		} ZEND_HASH_FOREACH_END();
	}
	for (uint32_t i = 0; i < n; i++) optv[i] = ZSTR_VAL(opts[i].s);
	memset(&spec, 0, sizeof spec);
	spec.struct_size = sizeof spec;
	spec.options = optv;
	spec.noptions = n;
	if (sk_onnx_load(ps_ctx(), ZSTR_VAL(path), &spec, &g) != SK_OK) ps_throw();
	for (uint32_t i = 0; i < n; i++) smart_str_free(&opts[i]);
	efree(opts); efree(optv);
	if (g) RETVAL_OBJ(ps_graph_wrap(g));
}

ZEND_FUNCTION(Skein_onnx_save)
{
	zval *graph;
	zend_string *path;
	sk_graph *g;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_OBJECT_OF_CLASS(graph, ps_ce_graph)
		Z_PARAM_PATH_STR(path)
	ZEND_PARSE_PARAMETERS_END();
	if (!(g = ps_graph_handle(Z_OBJ_P(graph)))) { zend_throw_error(NULL, "This Graph was not constructed"); RETURN_THROWS(); }
	if (sk_onnx_save(g, ZSTR_VAL(path)) != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

/* Expression::$attributes of an ONNX node: its operator's attributes, parsed from the NodeProto */
static void describe_node(const sk_attr *a, zval *attrs)
{
	zval node, *at;

	if (strcmp(a->name, "onnx_node")) return;
	if (bo_parse_node_public(a->u.bytes.data, a->u.bytes.size, &node)) {
		at = zend_hash_str_find(Z_ARRVAL(node), "attrs", 5);
		if (at) { Z_TRY_ADDREF_P(at); add_assoc_zval(attrs, "onnx_attributes", at); }
		zval_ptr_dtor(&node);
	} else zend_clear_exception();
}
extern void (*ps_describe_bytes)(const sk_attr *a, zval *attrs);

void ps_onnx_minit(void)
{
	zend_register_functions(NULL, ext_functions, NULL, MODULE_PERSISTENT);
	ps_describe_bytes = describe_node;
}

void ps_onnx_mshutdown(void)
{
	zend_unregister_functions(ext_functions, -1, NULL);
}
