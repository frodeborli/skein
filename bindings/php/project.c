/* Skein\Project (docs/design/project.md): the devices and memory a set of graphs may use. Graphs are attached with Graph::withProject() or
 * Project::attach(), models with Project::load(); each run of an attached graph takes a lease that is checked against the budgets (libskein's
 * sk_project_*). Graphs that are not attached belong to the default project (Project::default()), which has no budgets unless set. */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "zend_interfaces.h"
#include "ext/json/php_json.h"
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

PHP_METHOD(Skein_Project, __construct)
{
	ps_project *p = proj_from(Z_OBJ_P(ZEND_THIS));
	HashTable *devices = NULL;
	zend_string *k, *spill = NULL;
	zval *v;
	double timeout = 30;
	bool movable = false;
	zend_string *cache = NULL;

	double hold = -1;
	bool hold_null = true;
	ZEND_PARSE_PARAMETERS_START(0, 6) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(devices) Z_PARAM_DOUBLE(timeout) Z_PARAM_STR_OR_NULL(spill) Z_PARAM_BOOL(movable) Z_PARAM_STR_OR_NULL(cache) Z_PARAM_DOUBLE_OR_NULL(hold, hold_null) ZEND_PARSE_PARAMETERS_END();
	if (!hold_null && !(hold >= 0)) { zend_argument_value_error(6, "is a number of seconds of 0 or more, or null (automatic)"); RETURN_THROWS(); }
	if (p->p) { zend_throw_error(NULL, "Skein\\Project is already constructed"); RETURN_THROWS(); }
	if (sk_project_create(&p->p) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	if (sk_project_set_lease_timeout(p->p, timeout) != SK_OK || (spill && sk_project_set_spill(p->p, ZSTR_VAL(spill)) != SK_OK)
		|| sk_project_set_movable(p->p, NULL, movable) != SK_OK || sk_project_set_hold_window(p->p, hold_null ? -1 : hold) != SK_OK || (cache && sk_project_set_cache_dir(p->p, ZSTR_VAL(cache)) != SK_OK)) { ps_throw(); RETURN_THROWS(); }
	if (!devices) return;
	ZEND_HASH_FOREACH_STR_KEY_VAL(devices, k, v) {
		if (!k || Z_TYPE_P(v) != IS_ARRAY) { zend_argument_value_error(1, "must map devices to ['budget' => '20G', 'fraction' => 0.9, 'reserve' => '2G', 'role' => 'compute' | 'overflow']"); RETURN_THROWS(); }
		zval *b = zend_hash_str_find(Z_ARRVAL_P(v), "budget", 6), *f = zend_hash_str_find(Z_ARRVAL_P(v), "fraction", 8);
		zval *r = zend_hash_str_find(Z_ARRVAL_P(v), "reserve", 7), *ro = zend_hash_str_find(Z_ARRVAL_P(v), "role", 4);
		zend_string *key;
		ZEND_HASH_FOREACH_STR_KEY(Z_ARRVAL_P(v), key) {
			if (!key || !(zend_string_equals_literal(key, "budget") || zend_string_equals_literal(key, "fraction") || zend_string_equals_literal(key, "reserve") || zend_string_equals_literal(key, "role"))) {
				zend_argument_value_error(1, "has a device setting '%s' (budget, fraction, reserve, role)", key ? ZSTR_VAL(key) : "(a list entry)");
				RETURN_THROWS();
			}
		} ZEND_HASH_FOREACH_END();
		if ((b && Z_TYPE_P(b) != IS_STRING) || (r && Z_TYPE_P(r) != IS_STRING) || (ro && Z_TYPE_P(ro) != IS_STRING) || (f && Z_TYPE_P(f) != IS_DOUBLE && Z_TYPE_P(f) != IS_LONG)) {
			zend_argument_type_error(1, "device settings: 'budget' and 'reserve' are sizes as strings ('20G'), 'fraction' a float, 'role' a string");
			RETURN_THROWS();
		}
		if (!set_device(p->p, ZSTR_VAL(k), b ? Z_STR_P(b) : NULL, f ? zval_get_double(f) : 0, r ? Z_STR_P(r) : NULL, ro ? Z_STR_P(ro) : NULL)) RETURN_THROWS();
	} ZEND_HASH_FOREACH_END();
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
	zend_object *o = project_create(ps_ce_project);
	if (sk_project_default(&proj_from(o)->p) != SK_OK) { OBJ_RELEASE(o); ps_throw(); RETURN_THROWS(); }
	RETURN_OBJ(o);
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

PHP_METHOD(Skein_Project, attach)
{
	zend_object *g;
	zend_string *name = NULL, *rank = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_OBJ_OF_CLASS(g, ps_ce_graph) Z_PARAM_OPTIONAL Z_PARAM_STR_OR_NULL(name) Z_PARAM_STR(rank) ZEND_PARSE_PARAMETERS_END();
	if (!this_project(ZEND_THIS)) RETURN_THROWS();
	int r = rank ? ps_rank_of(rank) : SK_RANK_NORMAL;
	if (r < 0) RETURN_THROWS();
	zend_object *ng = ps_graph_with_project(g, Z_OBJ_P(ZEND_THIS), name ? ZSTR_VAL(name) : NULL, r);
	if (!ng) RETURN_THROWS();
	RETURN_OBJ(ng);
}

/* Skein\models\load($path, ...$options), then the model's config(['project' => $this, 'name' => ..., 'rank' => ...]) */
PHP_METHOD(Skein_Project, load)
{
	zend_string *path, *name = NULL, *rank = NULL, *devices = NULL;
	HashTable *options = NULL;
	zval fn, args[1], model, cfg, ret, refs;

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
	fci.retval = &model;
	fci.params = args;
	fci.param_count = 1;
	fci.named_params = options && zend_hash_num_elements(options) ? options : NULL;
	zend_call_function(&fci, &fcc);
	zval_ptr_dtor(&fn);
	zval_ptr_dtor(&args[0]);
	if (!EG(exception) && Z_TYPE(model) == IS_OBJECT) {
		array_init(&cfg);
		Z_ADDREF_P(ZEND_THIS);
		add_assoc_zval(&cfg, "project", ZEND_THIS);
		add_assoc_str(&cfg, "name", zend_string_copy(mname));
		if (rank) add_assoc_str(&cfg, "rank", zend_string_copy(rank));
		if (any) add_assoc_string(&cfg, "devices", "any");
		ZVAL_UNDEF(&ret);
		zend_call_method_with_1_params(Z_OBJ(model), Z_OBJCE(model), NULL, "config", &ret, &cfg);
		zval_ptr_dtor(&cfg);
		zval_ptr_dtor(&ret);
		/* what a saved project refers to */
		if (!EG(exception) && (sk_project_add_model(sp, ZSTR_VAL(mname), ZSTR_VAL(path), rank ? ps_rank_of(rank) : SK_RANK_NORMAL) != SK_OK
			|| (any && sk_project_set_movable(sp, ZSTR_VAL(mname), 1) != SK_OK))) ps_throw();
	}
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

PHP_METHOD(Skein_Project, explain)
{
	char *text = NULL;
	ZEND_PARSE_PARAMETERS_NONE();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	if (sk_project_explain(p, &text) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	RETVAL_STRING(text);
	sk_free_string(text);
}

PHP_METHOD(Skein_Project, memory)
{
	char *json = NULL;
	ZEND_PARSE_PARAMETERS_NONE();
	sk_project *p = this_project(ZEND_THIS);
	if (!p) RETURN_THROWS();
	if (sk_project_json(p, &json) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

void ps_project_minit(void)
{
	zend_class_entry ce;
	memcpy(&project_handlers, &std_object_handlers, sizeof project_handlers);
	project_handlers.offset = XtOffsetOf(ps_project, std);
	project_handlers.free_obj = project_free;
	project_handlers.clone_obj = NULL;
	INIT_CLASS_ENTRY(ce, "Skein\\Project", class_Skein_Project_methods);
	ps_ce_project = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_project->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_project->create_object = project_create;
}
