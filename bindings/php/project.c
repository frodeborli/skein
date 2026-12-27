// SPDX-License-Identifier: MIT OR Apache-2.0
/* Skein\Project (docs/design/project.md): a thin layer over libskein's sk_project_* (the runtime of recipes and the one place for devices and
 * settings). Expressions and Graphs are recipes; a project runs them (compute(), computeInto(): sk_project_graph, then the graph's run), new
 * Project(...) gives the settings of everything it runs, add() a recipe's own (sk_project_add). The default project (Project::default(), what
 * Graph::compute() and Expression::compute() use) has every device found and default settings; nothing changes it. */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "zend_interfaces.h"
#include "ext/json/php_json.h"
#include "zend_smart_str.h"
#include "skein_arginfo.h"

zend_class_entry *ps_ce_project;
static zend_object_handlers project_handlers;

typedef struct {
	sk_project *p;
	zend_object std;
} ps_project;

static ps_project *proj_from(zend_object *o) { return (ps_project *)((char *)o - XtOffsetOf(ps_project, std)); }

static zend_object *project_create(zend_class_entry *ce)
{
	ps_project *p = zend_object_alloc(sizeof(ps_project), ce);
	zend_object_std_init(&p->std, ce);
	p->std.handlers = &project_handlers;
	return &p->std;
}

static void project_free(zend_object *o)
{
	if (proj_from(o)->p) sk_project_release(proj_from(o)->p);
	zend_object_std_dtor(o);
}

sk_project *ps_project_handle(zend_object *o) { return proj_from(o)->p; }

/* "20G", "512M", "1.5T", "123456" (bytes); false after throwing */
static bool parse_bytes(const char *what, zend_string *s, uint64_t *out)
{
	char *end;
	double v = strtod(ZSTR_VAL(s), &end);
	double m = 1;
	if (end == ZSTR_VAL(s) || v < 0) goto bad;
	while (*end == ' ') end++;
	switch (*end) {
	case 0: break;
	case 'k': case 'K': m = 1024.0; end++; break;
	case 'm': case 'M': m = 1048576.0; end++; break;
	case 'g': case 'G': m = 1073741824.0; end++; break;
	case 't': case 'T': m = 1099511627776.0; end++; break;
	default: goto bad;
	}
	if (*end == 'B' || *end == 'b') end++;
	if (*end) goto bad;
	if (!(v * m < 9.2e18)) goto bad;   /* (NaN, infinite, or more than 2^63 bytes: (uint64_t) of it is undefined) */
	*out = (uint64_t)(v * m);
	return true;
bad:
	zend_value_error("%s must be a size such as '20G', '512M' or a number of bytes, not '%s'", what, ZSTR_VAL(s));
	return false;
}

/* "background", "normal", "interactive"; -1 after throwing */
int ps_rank_of(zend_string *s)
{
	if (zend_string_equals_literal(s, "background")) return SK_RANK_BACKGROUND;
	if (zend_string_equals_literal(s, "normal")) return SK_RANK_NORMAL;
	if (zend_string_equals_literal(s, "interactive")) return SK_RANK_INTERACTIVE;
	zend_value_error("A rank is 'background', 'normal' or 'interactive', not '%s'", ZSTR_VAL(s));
	return -1;
}

static bool set_device(sk_project *p, const char *target, zend_string *budget, double fraction, zend_string *reserve, zend_string *role)
{
	uint64_t b = 0, r = 0;
	int ro = SK_ROLE_COMPUTE;
	if (budget && !parse_bytes("The budget", budget, &b)) return false;
	if (reserve && !parse_bytes("The reserve", reserve, &r)) return false;
	if (role && zend_string_equals_literal(role, "overflow")) ro = SK_ROLE_OVERFLOW;
	else if (role && !zend_string_equals_literal(role, "compute")) { zend_value_error("A device's role is 'compute' or 'overflow', not '%s'", ZSTR_VAL(role)); return false; }
	(void)ps_ctx();   /* (the context loads the backend plugins: a Project made before anything else names their devices) */
	if (sk_project_set_device(p, target, b, fraction, r, ro) != SK_OK) { ps_throw(); return false; }
	return true;
}

/* new Project(devices: ...): the devices string, or an array: device => ['budget' => '20G', 'fraction' => 0.9, 'reserve' => '2G', 'role' =>
 * 'compute' | 'overflow'], or a device's name alone (no budget); false after throwing */
static bool set_devices(sk_project *p, zval *devices, uint32_t arg)
{
	zend_string *k;
	zval *v;
	if (Z_TYPE_P(devices) == IS_STRING) {
		(void)ps_ctx();
		if (sk_project_set_devices(p, Z_STRVAL_P(devices), "new Project(devices: ...)") != SK_OK) { ps_throw(); return false; }
		return true;
	}
	ZEND_HASH_FOREACH_STR_KEY_VAL(Z_ARRVAL_P(devices), k, v) {
		if (!k && Z_TYPE_P(v) == IS_STRING) { if (!set_device(p, Z_STRVAL_P(v), NULL, 0, NULL, NULL)) return false; continue; }
		if (!k || Z_TYPE_P(v) != IS_ARRAY) { zend_argument_value_error(arg, "must map devices to ['budget' => '20G', 'fraction' => 0.9, 'reserve' => '2G', 'role' => 'compute' | 'overflow'], or list devices, or be a devices string ('cuda:0=20G, cpu:overflow')"); return false; }
		zval *b = zend_hash_str_find(Z_ARRVAL_P(v), "budget", 6), *f = zend_hash_str_find(Z_ARRVAL_P(v), "fraction", 8);
		zval *r = zend_hash_str_find(Z_ARRVAL_P(v), "reserve", 7), *ro = zend_hash_str_find(Z_ARRVAL_P(v), "role", 4);
		zend_string *key;
		ZEND_HASH_FOREACH_STR_KEY(Z_ARRVAL_P(v), key) {
			if (!key || !(zend_string_equals_literal(key, "budget") || zend_string_equals_literal(key, "fraction") || zend_string_equals_literal(key, "reserve") || zend_string_equals_literal(key, "role"))) {
				zend_argument_value_error(arg, "has a device setting '%s' (budget, fraction, reserve, role)", key ? ZSTR_VAL(key) : "(a list entry)");
				return false;
			}
		} ZEND_HASH_FOREACH_END();
		if ((b && Z_TYPE_P(b) != IS_STRING) || (r && Z_TYPE_P(r) != IS_STRING) || (ro && Z_TYPE_P(ro) != IS_STRING) || (f && Z_TYPE_P(f) != IS_DOUBLE && Z_TYPE_P(f) != IS_LONG)) {
			zend_argument_type_error(arg, "device settings: 'budget' and 'reserve' are sizes as strings ('20G'), 'fraction' a float, 'role' a string");
			return false;
		}
		if (!set_device(p, ZSTR_VAL(k), b ? Z_STR_P(b) : NULL, f ? zval_get_double(f) : 0, r ? Z_STR_P(r) : NULL, ro ? Z_STR_P(ro) : NULL)) return false;
	} ZEND_HASH_FOREACH_END();
	return true;
}

/* ---- settings ---- */

/* the settings of new Project() and add() (libskein's keys), by their parameters' order there */
static const char *const SET_KEYS[] = { "prefer", "matmul_precision", "deterministic", "fused_kernels", "require_kernels", "numerics", "batching", "max_batch", "max_batch_tokens" };
#define NSET (sizeof SET_KEYS / sizeof *SET_KEYS)

/* "key=value" for libskein (a bool as true/false, an int as digits, a string as it is), added to *kv; false after throwing */
static bool put_kv(char ***kv, size_t *n, const char *key, zval *v)
{
	char *s;
	if (Z_TYPE_P(v) == IS_TRUE || Z_TYPE_P(v) == IS_FALSE) spprintf(&s, 0, "%s=%s", key, Z_TYPE_P(v) == IS_TRUE ? "true" : "false");
	else if (Z_TYPE_P(v) == IS_LONG) spprintf(&s, 0, "%s=" ZEND_LONG_FMT, key, Z_LVAL_P(v));
	else if (Z_TYPE_P(v) == IS_DOUBLE) spprintf(&s, 0, "%s=%.17g", key, Z_DVAL_P(v));
	else if (Z_TYPE_P(v) == IS_STRING) spprintf(&s, 0, "%s=%s", key, Z_STRVAL_P(v));
	else { zend_type_error("The setting %s is %s, not a bool, int or string", key, zend_zval_type_name(v)); return false; }
	*kv = erealloc(*kv, sizeof(char *) * (*n + 1));
	(*kv)[(*n)++] = s;
	return true;
}

/* backend options as "option.<key>=<json>"; false after throwing */
static bool put_options(char ***kv, size_t *n, HashTable *options)
{
	char **o = NULL;
	size_t no = 0;
	if (!ps_encode_options(options, &o, &no)) { ps_free_options(o, no); return false; }
	for (size_t i = 0; i < no; i++) {
		*kv = erealloc(*kv, sizeof(char *) * (*n + 1));
		spprintf(&(*kv)[(*n)++], 0, "option.%s", o[i]);
	}
	ps_free_options(o, no);
	return true;
}

/* ---- the default project ---- */

/* the default project's object (borrowed; per request): every device found, default settings */
static zend_object *default_object(void)
{
	if (Z_TYPE(PSG(default_project)) == IS_OBJECT) return Z_OBJ(PSG(default_project));
	(void)ps_ctx();   /* (the plugins loaded: its devices are theirs) */
	zend_object *o = project_create(ps_ce_project);
	if (sk_project_default(&proj_from(o)->p) != SK_OK) { OBJ_RELEASE(o); ps_throw(); return NULL; }
	ZVAL_OBJ(&PSG(default_project), o);
	return o;
}

static bool is_recipe(zend_object *o, uint32_t arg)
{
	if (o->ce == ps_ce_graph || instanceof_function(o->ce, ps_ce_expression)) return true;
	zend_argument_type_error(arg, "must be of type Skein\\Graph|Skein\\Expression, %s given", ZSTR_VAL(o->ce->name));
	return false;
}

/* the graph project p runs for recipe o (libskein's sk_project_graph: made and attached on first use), a new reference; NULL after throwing */
static sk_graph *runtime(sk_project *p, zend_object *o)
{
	sk_graph *base = ps_recipe_graph(o), *rt = NULL;
	if (!base) return NULL;
	sk_status st = sk_project_graph(p, base, &rt);
	sk_graph_release(base);
	if (st != SK_OK) { ps_throw(); return NULL; }
	return rt;
}

/* (ternary round 9: Skein\Call) the graph project object po runs for recipe o, a new reference; NULL after throwing */
sk_graph *ps_project_runtime(zend_object *po, zend_object *o)
{
	if (!proj_from(po)->p) { zend_throw_error(NULL, "Skein\\Project is not constructed"); return NULL; }
	return runtime(proj_from(po)->p, o);
}

/* compute() and computeInto() of a project (NULL: the default): a Graph's named outputs, or an Expression's value; into: computeInto()'s */
void ps_project_compute(zend_object *project, zend_object *recipe, HashTable *inputs, zval *names, int nnames, zval *into, zval *return_value)
{
	zend_object *po = project ? project : default_object();
	if (!po) return;
	if (!proj_from(po)->p) { zend_throw_error(NULL, "Skein\\Project is not constructed"); return; }
	bool graph = recipe->ce == ps_ce_graph;
	if (!graph && nnames) { zend_value_error("An Expression has one value: compute() takes no output names for it"); return; }
	if (into && graph && Z_TYPE_P(into) != IS_ARRAY) { zend_type_error("computeInto(): a Graph's outputs are an array of output name => Buffers\\Tensor, %s given", zend_zval_type_name(into)); return; }
	if (into && !graph && (Z_TYPE_P(into) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(into)))) { zend_type_error("computeInto(): an Expression's value goes into a Buffers\\Tensor, %s given", zend_zval_type_name(into)); return; }
	sk_graph *rt = runtime(proj_from(po)->p, recipe);
	if (!rt) return;
	ps_run_recipe(recipe, rt, inputs, names, nnames, into, return_value);
	sk_graph_release(rt);
}

/* ---- methods ---- */

PHP_METHOD(Skein_Project, __construct)
{
	ps_project *P = proj_from(Z_OBJ_P(ZEND_THIS));
	zval *devices = NULL, *set[NSET] = { 0 };
	zend_string *backend = NULL, *placement = NULL, *spill = NULL, *cache = NULL;
	HashTable *options = NULL;
	double timeout = 30, hold = -1;
	bool movable = false, hold_null = true;
	zval *replan = NULL;
	ZEND_PARSE_PARAMETERS_START(0, 19)
		Z_PARAM_OPTIONAL
		Z_PARAM_ZVAL(devices)
		Z_PARAM_ZVAL(set[0]) Z_PARAM_ZVAL(set[1]) Z_PARAM_ZVAL(set[2]) Z_PARAM_ZVAL(set[3]) Z_PARAM_ZVAL(set[4]) Z_PARAM_ZVAL(set[5]) Z_PARAM_ZVAL(set[6]) Z_PARAM_ZVAL(set[7]) Z_PARAM_ZVAL(set[8])
		Z_PARAM_STR_OR_NULL(backend) Z_PARAM_ARRAY_HT(options) Z_PARAM_STR_OR_NULL(placement)
		Z_PARAM_DOUBLE(timeout) Z_PARAM_STR_OR_NULL(spill) Z_PARAM_BOOL(movable) Z_PARAM_STR_OR_NULL(cache) Z_PARAM_DOUBLE_OR_NULL(hold, hold_null)
		Z_PARAM_ZVAL(replan)
	ZEND_PARSE_PARAMETERS_END();
	if (!hold_null && !(hold >= 0)) { zend_argument_value_error(18, "is a number of seconds of 0 or more, or null (automatic)"); RETURN_THROWS(); }
	if (P->p) { zend_throw_error(NULL, "Skein\\Project is already constructed"); RETURN_THROWS(); }
	(void)ps_ctx();
	if (sk_project_create(&P->p) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	if (sk_project_set_lease_timeout(P->p, timeout) != SK_OK || (spill && sk_project_set_spill(P->p, ZSTR_VAL(spill)) != SK_OK)
		|| sk_project_set_movable(P->p, NULL, movable) != SK_OK || sk_project_set_hold_window(P->p, hold_null ? -1 : hold) != SK_OK || (cache && sk_project_set_cache_dir(P->p, ZSTR_VAL(cache)) != SK_OK)) { ps_throw(); RETURN_THROWS(); }
	char **kv = NULL;
	size_t n = 0;
	bool ok = true;
	zval z;
	for (size_t i = 0; ok && i < NSET; i++) if (set[i] && Z_TYPE_P(set[i]) != IS_NULL) ok = put_kv(&kv, &n, SET_KEYS[i], set[i]);
	if (ok && replan && Z_TYPE_P(replan) != IS_NULL) ok = put_kv(&kv, &n, "replan", replan);
	if (ok && backend) { ZVAL_STR(&z, backend); ok = put_kv(&kv, &n, "backend", &z); }
	if (ok && placement) { ZVAL_STR(&z, placement); ok = put_kv(&kv, &n, "placement", &z); }
	if (ok && options) ok = put_options(&kv, &n, options);
	for (size_t i = 0; ok && i < n; i++) {
		char *eq = strchr(kv[i], '=');
		*eq = 0;
		if (sk_project_set_setting(P->p, kv[i], eq + 1, "new Project()") != SK_OK) { ps_throw(); ok = false; }
	}
	ps_free_options(kv, n);
	if (!ok) RETURN_THROWS();
	if (devices && Z_TYPE_P(devices) != IS_NULL) {
		if (Z_TYPE_P(devices) != IS_ARRAY && Z_TYPE_P(devices) != IS_STRING) { zend_argument_type_error(1, "must be of type array|string, %s given", zend_zval_type_name(devices)); RETURN_THROWS(); }
		if (!set_devices(P->p, devices, 1)) RETURN_THROWS();
	}
}

static sk_project *this_project(zval *self)
{
	ps_project *p = proj_from(Z_OBJ_P(self));
	if (!p->p) zend_throw_error(NULL, "Skein\\Project is not constructed");
	return p->p;
}

PHP_METHOD(Skein_Project, default)
{
	ZEND_PARSE_PARAMETERS_NONE();
	zend_object *o = default_object();
	if (!o) RETURN_THROWS();
	RETURN_OBJ_COPY(o);
}

/* add(): the recipe's name, rank and settings of its own in this project (sk_project_add; null: as before) */
PHP_METHOD(Skein_Project, add)
{
	zend_object *recipe;
	zend_string *name = NULL, *rank = NULL, *backend = NULL, *placement = NULL;
	zval *devices = NULL, *set[NSET] = { 0 }, *options = NULL, *stages = NULL, *replan = NULL, z;
	double runs = 0;
	bool runs_null = true;
	ZEND_PARSE_PARAMETERS_START(1, 19)
		Z_PARAM_OBJ(recipe)
		Z_PARAM_OPTIONAL
		Z_PARAM_STR_OR_NULL(name) Z_PARAM_STR_OR_NULL(rank)
		Z_PARAM_ZVAL(devices) Z_PARAM_STR_OR_NULL(backend) Z_PARAM_ZVAL(options) Z_PARAM_STR_OR_NULL(placement)
		Z_PARAM_ZVAL(set[0]) Z_PARAM_ZVAL(set[1]) Z_PARAM_ZVAL(set[2]) Z_PARAM_ZVAL(set[3]) Z_PARAM_ZVAL(set[4]) Z_PARAM_ZVAL(set[5]) Z_PARAM_ZVAL(set[6]) Z_PARAM_ZVAL(set[7]) Z_PARAM_ZVAL(set[8])
		Z_PARAM_ZVAL(stages) Z_PARAM_DOUBLE_OR_NULL(runs, runs_null) Z_PARAM_ZVAL(replan)
	ZEND_PARSE_PARAMETERS_END();
	if (!is_recipe(recipe, 1)) RETURN_THROWS();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	int r = -1;
	if (rank && (r = ps_rank_of(rank)) < 0) RETURN_THROWS();
	char **kv = NULL;
	size_t n = 0;
	bool ok = true;
	for (size_t i = 0; ok && i < NSET; i++) if (set[i] && Z_TYPE_P(set[i]) != IS_NULL) ok = put_kv(&kv, &n, SET_KEYS[i], set[i]);
	if (ok && replan && Z_TYPE_P(replan) != IS_NULL) ok = put_kv(&kv, &n, "replan", replan);
	if (ok && backend) { ZVAL_STR(&z, backend); ok = put_kv(&kv, &n, "backend", &z); }
	if (ok && placement) { ZVAL_STR(&z, placement); ok = put_kv(&kv, &n, "placement", &z); }
	if (ok && options && Z_TYPE_P(options) != IS_NULL) {
		if (Z_TYPE_P(options) != IS_ARRAY) { zend_argument_type_error(6, "must be of type ?array, %s given", zend_zval_type_name(options)); ok = false; }
		else ok = put_options(&kv, &n, Z_ARRVAL_P(options));
	}
	if (ok && devices && Z_TYPE_P(devices) != IS_NULL) {   /* the devices it runs on, by name ("a, b" or a list); budgets are the project's */
		if (Z_TYPE_P(devices) == IS_STRING) ok = put_kv(&kv, &n, "devices", devices);
		else if (Z_TYPE_P(devices) == IS_ARRAY) {
			smart_str s = {0};
			zval *d;
			ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(devices), d) {
				if (Z_TYPE_P(d) != IS_STRING) { zend_argument_type_error(4, "lists devices by name (budgets are the project's: new Project(devices: ...))"); ok = false; break; }
				if (s.s) smart_str_appendc(&s, ',');
				smart_str_append(&s, Z_STR_P(d));
			} ZEND_HASH_FOREACH_END();
			smart_str_0(&s);
			if (ok) { ZVAL_STR(&z, s.s ? s.s : ZSTR_EMPTY_ALLOC()); ok = put_kv(&kv, &n, "devices", &z); }
			smart_str_free(&s);
		} else { zend_argument_type_error(4, "must be of type array|string|null, %s given", zend_zval_type_name(devices)); ok = false; }
	}
	if (ok && stages && Z_TYPE_P(stages) != IS_NULL) {   /* a stage (its index or its device) => its max_batch, max_batch_tokens, numerics */
		zend_string *sk, *k2;
		zend_ulong si;
		zval *sv, *v2;
		if (Z_TYPE_P(stages) != IS_ARRAY) { zend_argument_type_error(17, "maps a stage (its index or its device) to its settings"); ok = false; }
		else ZEND_HASH_FOREACH_KEY_VAL(Z_ARRVAL_P(stages), si, sk, sv) {
			if (Z_TYPE_P(sv) != IS_ARRAY) { zend_argument_type_error(17, "maps a stage to an array of its settings"); ok = false; break; }
			ZEND_HASH_FOREACH_STR_KEY_VAL(Z_ARRVAL_P(sv), k2, v2) {
				char key[256];
				if (!k2) { zend_argument_value_error(17, "has a stage setting without a name"); ok = false; break; }
				if (sk) snprintf(key, sizeof key, "stage.%s.%s", ZSTR_VAL(sk), ZSTR_VAL(k2)); else snprintf(key, sizeof key, "stage." ZEND_ULONG_FMT ".%s", si, ZSTR_VAL(k2));
				zval none;
				if (Z_TYPE_P(v2) == IS_NULL) { ZVAL_EMPTY_STRING(&none); v2 = &none; }   /* (null: the stage's own value removed, the recipe's applies) */
				if (!(ok = put_kv(&kv, &n, key, v2))) break;
			} ZEND_HASH_FOREACH_END();
			if (!ok) break;
		} ZEND_HASH_FOREACH_END();
	}
	if (ok && !runs_null) { ZVAL_DOUBLE(&z, runs); ok = put_kv(&kv, &n, "runs_per_round", &z); }
	sk_graph *base = ok ? ps_recipe_graph(recipe) : NULL;
	if (base) {
		if (sk_project_add(p, base, name ? ZSTR_VAL(name) : NULL, r, (const char *const *)kv, n, "add()") != SK_OK) { ps_throw(); ok = false; }
		sk_graph_release(base);
	} else ok = false;
	ps_free_options(kv, n);
	if (!ok) RETURN_THROWS();
}

PHP_METHOD(Skein_Project, compute)
{
	zend_object *recipe;
	HashTable *inputs = NULL;
	zval *names = NULL;
	int nnames = 0;
	HashTable empty;
	ZEND_PARSE_PARAMETERS_START(1, -1) Z_PARAM_OBJ(recipe) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) Z_PARAM_VARIADIC('*', names, nnames) ZEND_PARSE_PARAMETERS_END();
	if (!is_recipe(recipe, 1) || !this_project(ZEND_THIS)) RETURN_THROWS();
	zend_hash_init(&empty, 0, NULL, NULL, 0);
	ps_project_compute(Z_OBJ_P(ZEND_THIS), recipe, inputs ? inputs : &empty, names, nnames, NULL, return_value);
	zend_hash_destroy(&empty);
}

PHP_METHOD(Skein_Project, computeInto)
{
	zend_object *recipe;
	zval *into, unused;
	HashTable *inputs = NULL;
	HashTable empty;
	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_OBJ(recipe) Z_PARAM_ZVAL(into) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) ZEND_PARSE_PARAMETERS_END();
	if (!is_recipe(recipe, 1) || !this_project(ZEND_THIS)) RETURN_THROWS();
	zend_hash_init(&empty, 0, NULL, NULL, 0);
	ZVAL_UNDEF(&unused);
	ps_project_compute(Z_OBJ_P(ZEND_THIS), recipe, inputs ? inputs : &empty, NULL, 0, into, &unused);
	zval_ptr_dtor(&unused);
	zend_hash_destroy(&empty);
}

PHP_METHOD(Skein_Project, prepare)
{
	zend_object *recipe;
	HashTable *into, *inputs = NULL;
	HashTable empty;
	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_OBJ_OF_CLASS(recipe, ps_ce_graph) Z_PARAM_ARRAY_HT(into) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) ZEND_PARSE_PARAMETERS_END();
	if (!this_project(ZEND_THIS)) RETURN_THROWS();
	zend_hash_init(&empty, 0, NULL, NULL, 0);
	ps_call_new(Z_OBJ_P(ZEND_THIS), recipe, into, inputs ? inputs : &empty, return_value);
	zend_hash_destroy(&empty);
}

/* the graph this project runs for the recipe argument (made, attached, if it was not yet); NULL after throwing */
static sk_graph *recipe_runtime(zval *self, zend_object *recipe)
{
	if (!is_recipe(recipe, 1)) return NULL;
	sk_project *p = this_project(self);
	return p ? runtime(p, recipe) : NULL;
}

static void json_out(zval *rv, char *json)
{
	php_json_decode_ex(rv, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

PHP_METHOD(Skein_Project, placement)
{
	zend_object *recipe;
	HashTable *inputs = NULL;
	sk_binding *b = NULL;
	uint32_t n = 0;
	zend_string **names = NULL;
	ps_operand *ops = NULL;
	char *json = NULL;
	HashTable *into = NULL;   /* (widen round 15) output name => the Tensor a run writes it into (computeInto()'s $into) */
	sk_binding *ib = NULL;
	uint32_t ni = 0;
	zend_string **inames = NULL;
	ps_operand *iops = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_OBJ(recipe) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) Z_PARAM_ARRAY_HT_OR_NULL(into) ZEND_PARSE_PARAMETERS_END();
	sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
	if (!rt) RETURN_THROWS();
	PSG(by_reference) = true;   /* a placement plans from shapes and never reads tensor data */
	bool bound = !inputs || ps_bindings(inputs, &b, &n, &names, &ops);
	if (bound && into && !ps_bindings(into, &ib, &ni, &inames, &iops)) { if (inputs) ps_bindings_free(b, n, names, ops); bound = false; }
	PSG(by_reference) = false;
	if (!bound) { sk_graph_release(rt); RETURN_THROWS(); }
	sk_status st = sk_graph_placement_into(rt, b, n, ib, ni, &json);
	if (inputs) ps_bindings_free(b, n, names, ops);
	if (into) ps_bindings_free(ib, ni, inames, iops);
	sk_graph_release(rt);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	json_out(return_value, json);
}

/* (compiler round 4, item 0) compile(): the plan a run of these inputs would use, compiled, nothing computed (sk_graph_compile); $outputs the
 * output names the run asks for, in its order (null: all) */
PHP_METHOD(Skein_Project, compile)
{
	zend_object *recipe;
	HashTable *inputs = NULL, *outs = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_OBJ(recipe) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) Z_PARAM_ARRAY_HT_OR_NULL(outs) ZEND_PARSE_PARAMETERS_END();
	const char **on = NULL;
	uint32_t no = 0;
	if (outs) {
		on = ecalloc(zend_hash_num_elements(outs) + 1, sizeof *on);
		zval *z;
		ZEND_HASH_FOREACH_VAL(outs, z) {
			if (Z_TYPE_P(z) != IS_STRING) { efree(on); zend_argument_type_error(3, "must be a list of output names (strings)"); RETURN_THROWS(); }
			on[no++] = Z_STRVAL_P(z);
		} ZEND_HASH_FOREACH_END();
	}
	sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
	if (!rt) { if (on) efree(on); RETURN_THROWS(); }
	HashTable empty;
	zend_hash_init(&empty, 0, NULL, NULL, 0);
	bool ok = ps_compile_recipe(rt, inputs ? inputs : &empty, on, no);
	zend_hash_destroy(&empty);
	if (on) efree(on);
	sk_graph_release(rt);
	if (!ok) RETURN_THROWS();
}

/* (compiler 4, item ii) compileInBackground(): compile()'s plan, compiled on libskein's compile thread; a Skein\Compiling */
PHP_METHOD(Skein_Project, compileInBackground)
{
	zend_object *recipe;
	HashTable *inputs = NULL, *outs = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_OBJ(recipe) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) Z_PARAM_ARRAY_HT_OR_NULL(outs) ZEND_PARSE_PARAMETERS_END();
	const char **on = NULL;
	uint32_t no = 0;
	if (outs) {
		on = ecalloc(zend_hash_num_elements(outs) + 1, sizeof *on);
		zval *z;
		ZEND_HASH_FOREACH_VAL(outs, z) {
			if (Z_TYPE_P(z) != IS_STRING) { efree(on); zend_argument_type_error(3, "must be a list of output names (strings)"); RETURN_THROWS(); }
			on[no++] = Z_STRVAL_P(z);
		} ZEND_HASH_FOREACH_END();
	}
	sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
	if (!rt) { if (on) efree(on); RETURN_THROWS(); }
	HashTable empty;
	zend_hash_init(&empty, 0, NULL, NULL, 0);
	bool ok = ps_compiling_new(rt, inputs ? inputs : &empty, on, no, return_value);
	zend_hash_destroy(&empty);
	if (on) efree(on);
	sk_graph_release(rt);
	if (!ok) RETURN_THROWS();
}

/* (compiler 4) readyInBackground(): compileInBackground(), then runs of these inputs and destinations made ready (sk_graph_ready_async); a Skein\Compiling */
PHP_METHOD(Skein_Project, readyInBackground)
{
	zend_object *recipe;
	HashTable *into, *inputs = NULL;
	bool runs = true;
	ZEND_PARSE_PARAMETERS_START(2, 4) Z_PARAM_OBJ(recipe) Z_PARAM_ARRAY_HT(into) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) Z_PARAM_BOOL(runs) ZEND_PARSE_PARAMETERS_END();
	const uint32_t n = zend_hash_num_elements(into);
	const char **on = ecalloc(n + 1, sizeof *on);
	zend_object **dst = ecalloc(n + 1, sizeof *dst);
	uint32_t i = 0;
	zend_string *k;
	zval *z;
	ZEND_HASH_FOREACH_STR_KEY_VAL(into, k, z) {
		ZVAL_DEREF(z);
		if (!k || Z_TYPE_P(z) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(z))) { efree(on); efree(dst); zend_argument_type_error(2, "must map output names to Buffers\\Tensor objects"); RETURN_THROWS(); }
		on[i] = ZSTR_VAL(k); dst[i] = Z_OBJ_P(z); i++;
	} ZEND_HASH_FOREACH_END();
	sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
	if (!rt) { efree(on); efree(dst); RETURN_THROWS(); }
	HashTable empty;
	zend_hash_init(&empty, 0, NULL, NULL, 0);
	bool ok = ps_ready_new(rt, inputs ? inputs : &empty, on, dst, n, runs, return_value);
	zend_hash_destroy(&empty);
	efree(on); efree(dst);
	sk_graph_release(rt);
	if (!ok) RETURN_THROWS();
}

PHP_METHOD(Skein_Project, stats)
{
	zend_object *recipe;
	char *json = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_OBJ(recipe) ZEND_PARSE_PARAMETERS_END();
	sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
	if (!rt) RETURN_THROWS();
	sk_status st = sk_graph_stats(rt, &json);
	sk_graph_release(rt);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	json_out(return_value, json);
}

/* (round 104) leave(): a caller of the recipe's dynamic batching makes no more calls (sk_graph_batch_leave) */
PHP_METHOD(Skein_Project, leave)
{
	zend_object *recipe;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_OBJ(recipe) ZEND_PARSE_PARAMETERS_END();
	sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
	if (!rt) RETURN_THROWS();
	sk_status st = sk_graph_batch_leave(rt);
	sk_graph_release(rt);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

/* (round 99) plan(): the recipe's plans as recorded (sk_graph_plan_json) */
PHP_METHOD(Skein_Project, plan)
{
	zend_object *recipe;
	char *json = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_OBJ(recipe) ZEND_PARSE_PARAMETERS_END();
	if (!is_recipe(recipe, 1)) RETURN_THROWS();
	sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
	if (!rt) RETURN_THROWS();
	sk_status st = sk_graph_plan_json(rt, &json);
	sk_graph_release(rt);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	json_out(return_value, json);
}

/* (round 99) replay(): the recipe deterministic, replaying a recorded plan (an array as plan() gives it, its JSON, or a file of it) */
PHP_METHOD(Skein_Project, replay)
{
	zend_object *recipe;
	zval *plan;
	bool replan = false;
	ZEND_PARSE_PARAMETERS_START(2, 3) Z_PARAM_OBJ(recipe) Z_PARAM_ZVAL(plan) Z_PARAM_OPTIONAL Z_PARAM_BOOL(replan) ZEND_PARSE_PARAMETERS_END();
	if (!is_recipe(recipe, 1)) RETURN_THROWS();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	smart_str s = {0};
	if (Z_TYPE_P(plan) == IS_ARRAY) {
		smart_str_appends(&s, "plan=");
		if (php_json_encode(&s, plan, PHP_JSON_UNESCAPED_SLASHES | PHP_JSON_UNESCAPED_UNICODE | PHP_JSON_PRESERVE_ZERO_FRACTION) == FAILURE) { smart_str_free(&s); zend_argument_value_error(2, "cannot be encoded as JSON"); RETURN_THROWS(); }
	} else if (Z_TYPE_P(plan) == IS_STRING) {
		const char *v = Z_STRVAL_P(plan);
		while (*v == ' ' || *v == '\n' || *v == '\t' || *v == '\r') v++;
		smart_str_appends(&s, "plan=");
		if (*v == '{') smart_str_appends(&s, v);
		else {   /* a file */
			zend_string *c = NULL;
			php_stream *f = php_stream_open_wrapper(Z_STRVAL_P(plan), "rb", REPORT_ERRORS, NULL);
			if (f) { c = php_stream_copy_to_mem(f, PHP_STREAM_COPY_ALL, 0); php_stream_close(f); }
			if (!c) { smart_str_free(&s); zend_argument_value_error(2, "is neither a recorded plan's JSON nor a readable file of it ('%s')", Z_STRVAL_P(plan)); RETURN_THROWS(); }
			smart_str_append(&s, c);
			zend_string_release(c);
		}
	} else { zend_argument_type_error(2, "must be of type array|string, %s given", zend_zval_type_name(plan)); RETURN_THROWS(); }
	smart_str_0(&s);
	const char *kv[3] = { "deterministic=true", ZSTR_VAL(s.s), replan ? "replan=true" : "replan=false" };
	sk_graph *g = ps_recipe_graph(recipe);
	sk_status st = g ? sk_project_add(p, g, NULL, -1, kv, 3, "replay()") : SK_E_STATE;
	if (g) sk_graph_release(g);
	smart_str_free(&s);
	if (!g) RETURN_THROWS();
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

PHP_METHOD(Skein_Project, memory)
{
	zend_object *recipe = NULL;
	char *json = NULL;
	sk_status st;
	ZEND_PARSE_PARAMETERS_START(0, 1) Z_PARAM_OPTIONAL Z_PARAM_OBJ_OR_NULL(recipe) ZEND_PARSE_PARAMETERS_END();
	if (!recipe) {
		sk_project *p = this_project(ZEND_THIS);
		if (!p) RETURN_THROWS();
		st = sk_project_json(p, &json);
	} else {
		sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
		if (!rt) RETURN_THROWS();
		st = sk_graph_memory(rt, &json);
		sk_graph_release(rt);
	}
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	json_out(return_value, json);
}

PHP_METHOD(Skein_Project, reside)
{
	zend_object *recipe;
	zend_string *where;
	int w;
	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_OBJ(recipe) Z_PARAM_STR(where) ZEND_PARSE_PARAMETERS_END();
	if (zend_string_equals_literal(where, "device")) w = SK_RESIDE_DEVICE;
	else if (zend_string_equals_literal(where, "host")) w = SK_RESIDE_HOST;
	else if (zend_string_equals_literal(where, "drop")) w = SK_RESIDE_DROP;
	else if (zend_string_equals_literal(where, "spill")) w = SK_RESIDE_SPILL;
	else { zend_argument_value_error(2, "must be 'device', 'host', 'drop' or 'spill', not '%s'", ZSTR_VAL(where)); RETURN_THROWS(); }
	sk_graph *rt = recipe_runtime(ZEND_THIS, recipe);
	if (!rt) RETURN_THROWS();
	sk_status st = sk_graph_reside(rt, w);
	sk_graph_release(rt);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

PHP_METHOD(Skein_Project, settings)
{
	zend_object *recipe = NULL;
	char *json = NULL;
	sk_graph *base = NULL;
	ZEND_PARSE_PARAMETERS_START(0, 1) Z_PARAM_OPTIONAL Z_PARAM_OBJ_OR_NULL(recipe) ZEND_PARSE_PARAMETERS_END();
	sk_project *p = this_project(ZEND_THIS);
	if (!p || (recipe && (!is_recipe(recipe, 1) || !(base = ps_recipe_graph(recipe))))) RETURN_THROWS();
	sk_status st = sk_project_settings(p, base, &json);
	if (base) sk_graph_release(base);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	json_out(return_value, json);
}

PHP_METHOD(Skein_Project, jsonSerialize)
{
	ZEND_PARSE_PARAMETERS_NONE();
	zend_throw_error(NULL, "a Project is the runtime, not data; explain() describes it");
}

PHP_METHOD(Skein_Project, __toString)
{
	ZEND_PARSE_PARAMETERS_NONE();
	zend_call_method_with_0_params(Z_OBJ_P(ZEND_THIS), ps_ce_project, NULL, "explain", return_value);
}

PHP_METHOD(Skein_Project, explain)
{
	zend_object *recipe = NULL;
	char *text = NULL;
	sk_graph *base = NULL;
	ZEND_PARSE_PARAMETERS_START(0, 1) Z_PARAM_OPTIONAL Z_PARAM_OBJ_OR_NULL(recipe) ZEND_PARSE_PARAMETERS_END();
	sk_project *p = this_project(ZEND_THIS);
	if (!p || (recipe && (!is_recipe(recipe, 1) || !(base = ps_recipe_graph(recipe))))) RETURN_THROWS();
	sk_status st = sk_project_explain(p, base, &text);
	if (base) sk_graph_release(base);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	ps_host_counts c = ps_host_counts_get();
	const char *ev = strstr(text, "\nEvents\n");
	if ((c.downloads || c.uploads) && ev) {   /* (the host copies of PHP reads: libskein does not see them; they join its copies section) */
		smart_str out = {0};
		bool head = strstr(text, "\nCopies made to read inputs (this process)\n") != NULL;
		smart_str_appendl(&out, text, ev - text);
		if (!head) smart_str_appends(&out, "\nCopies made to read inputs (this process)\n");
		if (c.downloads) smart_str_append_printf(&out, "  device results read from PHP, downloaded once each into a host copy: %" PRIu64 " tensors, %.1f MB\n", c.downloads, c.download_bytes / 1e6);
		if (c.uploads) smart_str_append_printf(&out, "  PHP writes to those host copies, uploaded before the next run: %" PRIu64 " tensors, %.1f MB\n", c.uploads, c.upload_bytes / 1e6);
		smart_str_appends(&out, ev);
		smart_str_0(&out);
		RETVAL_STR(out.s);
	} else RETVAL_STRING(text);
	sk_free_string(text);
}

PHP_METHOD(Skein_Project, setBudget)
{
	zend_string *device, *budget = NULL, *reserve = NULL, *role = NULL;
	double fraction = 0;
	bool fraction_null = true;

	ZEND_PARSE_PARAMETERS_START(1, 5)
		Z_PARAM_STR(device) Z_PARAM_OPTIONAL Z_PARAM_STR_OR_NULL(budget) Z_PARAM_DOUBLE_OR_NULL(fraction, fraction_null) Z_PARAM_STR_OR_NULL(reserve) Z_PARAM_STR(role)
	ZEND_PARSE_PARAMETERS_END();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	if (!set_device(p, ZSTR_VAL(device), budget, fraction_null ? 0 : fraction, reserve, role)) RETURN_THROWS();
}

PHP_METHOD(Skein_Project, movable)
{
	ZEND_PARSE_PARAMETERS_NONE();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	RETURN_BOOL(sk_project_movable(p, NULL));
}

PHP_METHOD(Skein_Project, cacheDir)
{
	ZEND_PARSE_PARAMETERS_NONE();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	const char *d = sk_project_cache_dir(p);
	if (!d || !*d) RETURN_NULL();
	RETURN_STRING(d);
}

PHP_METHOD(Skein_Project, setRunsPerRound)
{
	zend_string *name;
	double runs;

	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_STR(name) Z_PARAM_DOUBLE(runs) ZEND_PARSE_PARAMETERS_END();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	if (sk_project_set_runs_per_round(p, ZSTR_VAL(name), runs) != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

/* Skein\models\load($path, ...$options, project: $this, name: ..., rank: ..., devices: ...): the model attached to this project (its runtime) */
PHP_METHOD(Skein_Project, load)
{
	zend_string *path, *name = NULL, *rank = NULL, *devices = NULL;
	HashTable *options = NULL;
	zval fn, args[1], model, refs;

	ZEND_PARSE_PARAMETERS_START(1, 5) Z_PARAM_STR(path) Z_PARAM_OPTIONAL Z_PARAM_STR_OR_NULL(name) Z_PARAM_STR_OR_NULL(rank) Z_PARAM_ARRAY_HT(options) Z_PARAM_STR_OR_NULL(devices) ZEND_PARSE_PARAMETERS_END();
	if (devices && !zend_string_equals_literal(devices, "any")) { zend_argument_value_error(5, "is 'any' (its Generators may be placed over the project's devices) or null, not '%s'", ZSTR_VAL(devices)); RETURN_THROWS(); }
	sk_project *sp = this_project(ZEND_THIS);
	if (!sp) RETURN_THROWS();
	if (rank && ps_rank_of(rank) < 0) RETURN_THROWS();
	bool any = devices != NULL;
	/* a model the project refers to (an opened folder's) by its name, when no file is at `path`: its path, rank and devices */
	ZVAL_UNDEF(&refs);
	zend_stat_t sb = {0};
	if (VCWD_STAT(ZSTR_VAL(path), &sb) != 0) {
		char *mj = NULL;
		if (sk_project_models(sp, &mj) == SK_OK) { php_json_decode_ex(&refs, mj, strlen(mj), PHP_JSON_OBJECT_AS_ARRAY, 8); sk_free_string(mj); }
		zval *r = Z_TYPE(refs) == IS_ARRAY ? zend_hash_find(Z_ARRVAL(refs), path) : NULL, *rp, *rr;
		if (r && Z_TYPE_P(r) == IS_ARRAY && (rp = zend_hash_str_find(Z_ARRVAL_P(r), "path", 4)) && Z_TYPE_P(rp) == IS_STRING) {
			if (!name) name = path;
			if (!rank && (rr = zend_hash_str_find(Z_ARRVAL_P(r), "rank", 4)) && Z_TYPE_P(rr) == IS_STRING) rank = Z_STR_P(rr);
			if (zend_hash_str_find(Z_ARRVAL_P(r), "devices", 7)) any = true;
			path = Z_STR_P(rp);   /* (refs holds them until the end) */
		}
	}
	/* its name in the project: given, else the file's or folder's name */
	zend_string *mname;
	if (name) mname = zend_string_copy(name);
	else {
		const char *base = strrchr(ZSTR_VAL(path), '/');
		const char *b = base && base[1] ? base + 1 : ZSTR_VAL(path);
		size_t n = strlen(b);
		while (n > 1 && b[n - 1] == '/') n--;
		mname = zend_string_init(b, n, 0);
	}
	ZVAL_STRING(&fn, "Skein\\models\\load");
	ZVAL_STR_COPY(&args[0], path);
	ZVAL_UNDEF(&model);
	zend_fcall_info fci = empty_fcall_info;
	zend_fcall_info_cache fcc = empty_fcall_info_cache;
	if (zend_fcall_info_init(&fn, 0, &fci, &fcc, NULL, NULL) != SUCCESS) {
		zval_ptr_dtor(&fn); zval_ptr_dtor(&args[0]); zval_ptr_dtor(&refs); zend_string_release(mname);
		zend_throw_error(NULL, "Skein\\Project::load() needs skein-std (the function Skein\\models\\load())");
		RETURN_THROWS();
	}
	/* its runtime: this project, its name, rank and devices, with the options (slots, settings, numerics, dtype ...) */
	HashTable *named = options ? zend_array_dup(options) : zend_new_array(4);
	zval zv;
	ZVAL_OBJ_COPY(&zv, Z_OBJ_P(ZEND_THIS)); zend_hash_str_update(named, "project", 7, &zv);
	ZVAL_STR_COPY(&zv, mname); zend_hash_str_update(named, "name", 4, &zv);
	if (rank) { ZVAL_STR_COPY(&zv, rank); zend_hash_str_update(named, "rank", 4, &zv); }
	if (any) { ZVAL_STRING(&zv, "any"); zend_hash_str_update(named, "devices", 7, &zv); }
	fci.retval = &model;
	fci.params = args;
	fci.param_count = 1;
	fci.named_params = named;
	zend_call_function(&fci, &fcc);
	zend_array_release(named);
	zval_ptr_dtor(&fn);
	zval_ptr_dtor(&args[0]);
	/* what a saved project refers to */
	if (!EG(exception) && Z_TYPE(model) == IS_OBJECT && (sk_project_add_model(sp, ZSTR_VAL(mname), ZSTR_VAL(path), rank ? ps_rank_of(rank) : SK_RANK_NORMAL) != SK_OK
		|| (any && sk_project_set_movable(sp, ZSTR_VAL(mname), 1) != SK_OK))) ps_throw();
	zval_ptr_dtor(&refs);
	zend_string_release(mname);
	if (EG(exception) || Z_TYPE(model) != IS_OBJECT) { zval_ptr_dtor(&model); RETURN_THROWS(); }
	RETURN_COPY_VALUE(&model);
}

/* step 10: the project folder */
PHP_METHOD(Skein_Project, open)
{
	zend_string *dir;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_PATH_STR(dir) ZEND_PARSE_PARAMETERS_END();
	(void)ps_ctx();   /* (the plugins loaded: the folder's devices are looked up among theirs) */
	zend_object *o = project_create(ps_ce_project);
	if (sk_project_open(ZSTR_VAL(dir), &proj_from(o)->p) != SK_OK) { OBJ_RELEASE(o); ps_throw(); RETURN_THROWS(); }
	RETURN_OBJ(o);
}

PHP_METHOD(Skein_Project, save)
{
	zend_string *dir = NULL;
	bool copy = false;
	ZEND_PARSE_PARAMETERS_START(0, 2) Z_PARAM_OPTIONAL Z_PARAM_PATH_STR_OR_NULL(dir) Z_PARAM_BOOL(copy) ZEND_PARSE_PARAMETERS_END();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	if (sk_project_save(p, dir ? ZSTR_VAL(dir) : NULL, copy) != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

PHP_METHOD(Skein_Project, folder)
{
	ZEND_PARSE_PARAMETERS_NONE();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	const char *d = sk_project_folder(p);
	if (!d || !*d) RETURN_NULL();
	RETURN_STRING(d);
}

PHP_METHOD(Skein_Project, models)
{
	ZEND_PARSE_PARAMETERS_NONE();
	sk_project *p = this_project(ZEND_THIS);
	char *mj = NULL;
	if (!p) RETURN_THROWS();
	if (sk_project_models(p, &mj) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, mj, strlen(mj), PHP_JSON_OBJECT_AS_ARRAY, 8);
	sk_free_string(mj);
}

PHP_METHOD(Skein_Project, setHoldWindow)
{
	double h = -1;
	bool h_null = true;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_DOUBLE_OR_NULL(h, h_null) ZEND_PARSE_PARAMETERS_END();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	if (!h_null && !(h >= 0)) { zend_argument_value_error(1, "is a number of seconds of 0 or more, or null (automatic)"); RETURN_THROWS(); }
	if (sk_project_set_hold_window(p, h_null ? -1 : h) != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

PHP_METHOD(Skein_Project, holdWindow)
{
	ZEND_PARSE_PARAMETERS_NONE();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	double h = sk_project_hold_window(p);
	if (h < 0) RETURN_NULL();
	RETURN_DOUBLE(h);
}

void ps_project_minit(void)
{
	zend_class_entry ce;
	memcpy(&project_handlers, &std_object_handlers, sizeof project_handlers);
	project_handlers.offset = XtOffsetOf(ps_project, std);
	project_handlers.free_obj = project_free;
	project_handlers.clone_obj = NULL;
	project_handlers.compare = zend_objects_not_comparable;
	INIT_CLASS_ENTRY(ce, "Skein\\Project", class_Skein_Project_methods);
	ps_ce_project = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_project->get_iterator = ps_not_iterable;
	zend_class_implements(ps_ce_project, 1, php_json_serializable_ce);
	ps_ce_project->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_project->create_object = project_create;
}
