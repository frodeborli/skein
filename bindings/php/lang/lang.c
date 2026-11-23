// SPDX-License-Identifier: MIT OR Apache-2.0
/* Skein\lang\build(): a SkeinLang script built into Expressions (libskein's sk_lang_build). */
#include "../php_skein.h"
#include "lang.h"
#include "zend_exceptions.h"
#include "zend_smart_str.h"
#include "lang_arginfo.h"

/* one argument: a plain tensor (key NULL) or a field of a record */
typedef struct { zend_string *name, *key; ps_operand op; } lang_arg;

static bool add_arg(lang_arg **v, uint32_t *n, uint32_t *cap, zend_string *name, zend_string *key, zval *val)
{
	ps_operand o;
	if (!ps_operand_from_zval(val, 2, &o)) return false;
	if (!o.e) {
		zend_argument_type_error(2, "must hold Skein\\Expression or Buffers\\Tensor values (or arrays of them: records), '%s'%s%s%s is %s", ZSTR_VAL(name),
			key ? "[\"" : "", key ? ZSTR_VAL(key) : "", key ? "\"]" : "", zend_zval_type_name(val));
		return false;
	}
	if (*n == *cap) *v = erealloc(*v, (*cap = *cap ? 2 * *cap : 8) * sizeof **v);
	(*v)[*n].name = zend_string_copy(name);
	(*v)[*n].key = key ? zend_string_copy(key) : NULL;
	(*v)[*n].op = o;
	(*n)++;
	return true;
}

static void args_free(lang_arg *v, uint32_t n)
{
	for (uint32_t i = 0; i < n; i++) { zend_string_release(v[i].name); if (v[i].key) zend_string_release(v[i].key); ps_operand_release(&v[i].op); }
	efree(v);
}

ZEND_FUNCTION(Skein_lang_build)
{
	zend_string *path, *source = NULL, *name, *key;
	HashTable *args = NULL, *options = NULL;
	zval *z, *f;
	lang_arg *av = NULL;
	uint32_t na = 0, cap = 0, no = 0;
	smart_str *opts = NULL;
	const char **optv = NULL;
	sk_named_expr *outs = NULL;
	sk_lang_run_check *checks = NULL;
	size_t nout = 0, nchk = 0;
	char *json = NULL;
	bool ok = false;

	ZEND_PARSE_PARAMETERS_START(1, 4)
		Z_PARAM_PATH_STR(path)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT(args)
		Z_PARAM_STR_OR_NULL(source)
		Z_PARAM_ARRAY_HT(options)
	ZEND_PARSE_PARAMETERS_END();

	if (args) ZEND_HASH_FOREACH_STR_KEY_VAL(args, name, z) {
		if (!name) { zend_argument_value_error(2, "must be keyed by the script's parameter names"); goto done; }
		ZVAL_DEREF(z);
		if (Z_TYPE_P(z) == IS_ARRAY) {
			ZEND_HASH_FOREACH_STR_KEY_VAL(Z_ARRVAL_P(z), key, f) {
				if (!key) { zend_argument_value_error(2, "'%s' is a record: its fields are keyed by name", ZSTR_VAL(name)); goto done; }
				ZVAL_DEREF(f);
				if (!add_arg(&av, &na, &cap, name, key, f)) goto done;
			} ZEND_HASH_FOREACH_END();
		} else if (!add_arg(&av, &na, &cap, name, NULL, z)) goto done;
	} ZEND_HASH_FOREACH_END();

	if (options) {
		uint32_t m = zend_hash_num_elements(options);
		zval *pv;
		if ((pv = zend_hash_str_find(options, "policy", sizeof "policy" - 1)) && Z_TYPE_P(pv) == IS_ARRAY) m += zend_hash_num_elements(Z_ARRVAL_P(pv));
		opts = ecalloc(m + 1, sizeof *opts);
		optv = ecalloc(m + 1, sizeof *optv);
		ZEND_HASH_FOREACH_STR_KEY_VAL(options, key, z) {
			if (key && zend_string_equals_literal(key, "policy") && Z_TYPE_P(z) == IS_ARRAY) {
				zend_string *pk;
				zval *pz;
				ZEND_HASH_FOREACH_STR_KEY_VAL(Z_ARRVAL_P(z), pk, pz) {
					if (!pk) { zend_argument_value_error(4, "'policy' is keyed by the policy's keys"); goto done; }
					zend_string *s = zval_get_string(pz);
					smart_str_appends(&opts[no], "policy.");
					smart_str_append(&opts[no], pk);
					smart_str_appendc(&opts[no], '=');
					smart_str_append(&opts[no], s);
					zend_string_release(s);
					smart_str_0(&opts[no]);
					optv[no] = ZSTR_VAL(opts[no].s);
					no++;
				} ZEND_HASH_FOREACH_END();
				continue;
			}
			if (!key || !(zend_string_equals_literal(key, "merge_check") || zend_string_equals_literal(key, "explain") || zend_string_equals_literal(key, "pushdown")
				|| zend_string_equals_literal(key, "prune"))) {
				zend_argument_value_error(4, "has an option %s%s%s: they are 'merge_check', 'explain', 'pushdown', 'prune' and 'policy'", key ? "'" : "", key ? ZSTR_VAL(key) : "without a name", key ? "'" : "");
				goto done;
			}
			smart_str_append(&opts[no], key);
			smart_str_appends(&opts[no], zend_is_true(z) ? "=true" : "=false");
			smart_str_0(&opts[no]);
			optv[no] = ZSTR_VAL(opts[no].s);
			no++;
		} ZEND_HASH_FOREACH_END();
	}

	{
		sk_lang_arg *ca = ecalloc(na ? na : 1, sizeof *ca);
		for (uint32_t i = 0; i < na; i++) { ca[i].name = ZSTR_VAL(av[i].name); ca[i].key = av[i].key ? ZSTR_VAL(av[i].key) : NULL; ca[i].expr = av[i].op.e; }
		sk_status st = sk_lang_build(ps_ctx(), ZSTR_VAL(path), source ? ZSTR_VAL(source) : NULL, source ? ZSTR_LEN(source) : 0, ca, na, optv, no, &outs, &nout,
			&checks, &nchk, &json);
		efree(ca);
		if (st != SK_OK) { ps_throw(); goto done; }
	}

	{
		zval o, c;
		array_init_size(return_value, 2);
		array_init_size(&o, (uint32_t)nout);
		for (size_t i = 0; i < nout; i++) {
			zval e;
			ZVAL_OBJ(&e, ps_expr_object(outs[i].expr));
			zend_hash_str_update(Z_ARRVAL(o), outs[i].name, strlen(outs[i].name), &e);
		}
		array_init_size(&c, (uint32_t)nchk);
		for (size_t i = 0; i < nchk; i++) {
			zval r, e;
			array_init_size(&r, 6);
			ZVAL_OBJ(&e, ps_expr_object(checks[i].bad)); add_assoc_zval(&r, "bad", &e);
			ZVAL_OBJ(&e, ps_expr_object(checks[i].value)); add_assoc_zval(&r, "value", &e);
			add_assoc_string(&r, "message", checks[i].message ? checks[i].message : "");
			add_assoc_string(&r, "file", checks[i].file ? checks[i].file : "");
			add_assoc_long(&r, "line", checks[i].line);
			add_assoc_long(&r, "column", checks[i].column);
			add_next_index_zval(&c, &r);
		}
		add_assoc_zval(return_value, "outputs", &o);
		add_assoc_zval(return_value, "checks", &c);
		ok = true;
	}

done:
	sk_lang_free_built(outs, nout, checks, nchk);
	sk_free_string(json);
	if (av) args_free(av, na);
	if (opts) { for (uint32_t i = 0; i <= no; i++) smart_str_free(&opts[i]); efree(opts); efree(optv); }
	if (!ok) RETURN_THROWS();
}

void ps_lang_minit(void) { zend_register_functions(NULL, ext_functions, NULL, MODULE_PERSISTENT); }
void ps_lang_mshutdown(void) { zend_unregister_functions(ext_functions, -1, NULL); }
