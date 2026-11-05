/* Skein\iree\: the plugin API of the iree backend (skein_iree.h: StableHLO, devices, compiled modules, the placement planner) and
 * Skein\iree\Device (a Buffers\Device for the memory of an IREE GPU). Ported from ext-buffers-iree (buffers_iree.c, device.c, aot.c);
 * the backend itself is the plugin. */
#include "../php_skein.h"
#include "skein_iree.h"
#include "zend_exceptions.h"
#include "ext/json/php_json.h"
#include "ext/spl/spl_exceptions.h"
#include "iree_arginfo.h"

static zend_class_entry *ce_device;
static zend_object_handlers device_handlers;
typedef struct { int id; char name[48]; zend_object std; } iree_dev;
static iree_dev *dev_from(zend_object *o) { return (iree_dev *)((char *)o - XtOffsetOf(iree_dev, std)); }

static void *plugin_fn(const char *name)
{
	void *f = NULL;

	if (sk_plugin_symbol(ps_ctx(), "iree", name, &f) != SK_OK) {
		zend_throw_exception(spl_ce_RuntimeException, "The iree plugin is not loaded (libskein-backend-iree.so: the INI setting skein.plugins or SKEIN_PLUGIN_PATH)", 0);
		return NULL;
	}
	return f;
}

/* a JSON string of the plugin (taken) as a PHP value */
static void json_value(char *json, zval *rv)
{
	skein_iree_free_fn fr = (skein_iree_free_fn)plugin_fn("skein_iree_free");

	if (!json) { ZVAL_NULL(rv); return; }
	php_json_decode_ex(rv, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	if (fr) fr(json);
}

static sk_graph *graph_arg(zend_object *o)
{
	sk_graph *g = ps_graph_handle(o);

	if (!g) zend_argument_type_error(1, "must be a Skein\\Graph");
	return g;
}

ZEND_FUNCTION(Skein_iree_stablehlo)
{
	zend_object *go;
	bool checks = true;
	skein_iree_stablehlo_fn f;
	skein_iree_free_fn fr;
	sk_graph *g;
	char *out = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 2)
		Z_PARAM_OBJ_OF_CLASS(go, ps_ce_graph)
		Z_PARAM_OPTIONAL
		Z_PARAM_BOOL(checks)
	ZEND_PARSE_PARAMETERS_END();
	if (!(g = graph_arg(go)) || !(f = (skein_iree_stablehlo_fn)plugin_fn("skein_iree_stablehlo")) || !(fr = (skein_iree_free_fn)plugin_fn("skein_iree_free"))) RETURN_THROWS();
	if (f(g, checks, &out) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	RETVAL_STRING(out);
	fr(out);
}

ZEND_FUNCTION(Skein_iree_devices)
{
	skein_iree_devices_fn f;

	ZEND_PARSE_PARAMETERS_NONE();
	if (!(f = (skein_iree_devices_fn)plugin_fn("skein_iree_devices"))) RETURN_THROWS();
	json_value(f(), return_value);
}

ZEND_FUNCTION(Skein_iree_info)
{
	skein_iree_info_fn f;

	ZEND_PARSE_PARAMETERS_NONE();
	if (!(f = (skein_iree_info_fn)plugin_fn("skein_iree_info"))) RETURN_THROWS();
	json_value(f(), return_value);
}

ZEND_FUNCTION(Skein_iree_fingerprint)
{
	skein_iree_fingerprint_fn f;
	skein_iree_free_fn fr;
	char *s;

	ZEND_PARSE_PARAMETERS_NONE();
	if (!(f = (skein_iree_fingerprint_fn)plugin_fn("skein_iree_fingerprint")) || !(fr = (skein_iree_free_fn)plugin_fn("skein_iree_free"))) RETURN_THROWS();
	s = f();
	RETVAL_STRING(s ? s : "");
	fr(s);
}

ZEND_FUNCTION(Skein_iree_compile)
{
	zend_object *go;
	zend_string *path, *target = NULL;
	HashTable *options = NULL;
	skein_iree_compile_fn f;
	sk_graph *g;
	char **opts = NULL;
	size_t nopts = 0;
	sk_status st;

	ZEND_PARSE_PARAMETERS_START(2, 4)
		Z_PARAM_OBJ_OF_CLASS(go, ps_ce_graph)
		Z_PARAM_PATH_STR(path)
		Z_PARAM_OPTIONAL
		Z_PARAM_STR(target)
		Z_PARAM_ARRAY_HT(options)
	ZEND_PARSE_PARAMETERS_END();
	if (!(g = graph_arg(go)) || !(f = (skein_iree_compile_fn)plugin_fn("skein_iree_compile"))) RETURN_THROWS();
	if (options && !ps_encode_options(options, &opts, &nopts)) { ps_free_options(opts, nopts); RETURN_THROWS(); }
	st = f(g, ZSTR_VAL(path), target ? ZSTR_VAL(target) : "cpu", (const char *const *)opts, nopts);
	ps_free_options(opts, nopts);
	if (st != SK_OK) {
		if (st == SK_E_VALUE && strstr(sk_last_error()->message, "The target must be")) { zend_argument_value_error(3, "must be cpu, cuda, vulkan, hip or metal, optionally with an architecture (cuda:sm_80, vulkan:gfx906) or a device index (cuda:0)"); RETURN_THROWS(); }
		ps_throw();
		RETURN_THROWS();
	}
}

ZEND_FUNCTION(Skein_iree_load)
{
	zend_string *path;
	skein_iree_load_fn f;
	sk_graph *g;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_PATH_STR(path)
	ZEND_PARSE_PARAMETERS_END();
	if (!(f = (skein_iree_load_fn)plugin_fn("skein_iree_load"))) RETURN_THROWS();
	if (f(ps_ctx(), ZSTR_VAL(path), &g) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	RETURN_OBJ(ps_graph_wrap(g));
}

ZEND_FUNCTION(Skein_iree_placement)
{
	zend_object *go;
	HashTable *options = NULL, *inputs = NULL;
	skein_iree_placement_fn f;
	sk_graph *g;
	char **opts = NULL, *json = NULL;
	size_t nopts = 0, nin = 0;
	const char **names = NULL;
	ps_dl *dls = NULL;
	const DLManagedTensorVersioned **ts = NULL;
	sk_status st;

	ZEND_PARSE_PARAMETERS_START(1, 3)
		Z_PARAM_OBJ_OF_CLASS(go, ps_ce_graph)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT(options)
		Z_PARAM_ARRAY_HT(inputs)
	ZEND_PARSE_PARAMETERS_END();
	if (!(g = graph_arg(go)) || !(f = (skein_iree_placement_fn)plugin_fn("skein_iree_placement"))) RETURN_THROWS();
	if (!options || !zend_hash_str_exists(options, "devices", 7)) { zend_argument_value_error(2, "needs the key 'devices' (a list of device names, or a map of names to memory caps)"); RETURN_THROWS(); }
	if (!ps_encode_options(options, &opts, &nopts)) { ps_free_options(opts, nopts); RETURN_THROWS(); }
	if (inputs && zend_hash_num_elements(inputs)) {
		zend_string *k;
		zval *v;

		names = ecalloc(zend_hash_num_elements(inputs), sizeof *names);
		dls = ecalloc(zend_hash_num_elements(inputs), sizeof *dls);
		ts = ecalloc(zend_hash_num_elements(inputs), sizeof *ts);
		ZEND_HASH_FOREACH_STR_KEY_VAL(inputs, k, v) {
			ZVAL_DEREF(v);
			if (!k || Z_TYPE_P(v) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(v))) continue;
			if (!ps_tensor_dlpack(Z_OBJ_P(v), &dls[nin])) goto out;
			names[nin] = ZSTR_VAL(k);
			ts[nin] = &dls[nin].m;
			nin++;
		} ZEND_HASH_FOREACH_END();
	}
	st = f(g, (const char *const *)opts, nopts, names, ts, nin, &json);
	if (st != SK_OK) ps_throw();
	else json_value(json, return_value);
out:
	ps_free_options(opts, nopts);
	if (names) efree(names);
	if (dls) efree(dls);
	if (ts) efree(ts);
}

/* ---- Skein\iree\Device ---- */

static zend_object *device_create(zend_class_entry *ce)
{
	iree_dev *d = zend_object_alloc(sizeof(iree_dev), ce);

	zend_object_std_init(&d->std, ce);
	d->std.handlers = &device_handlers;
	return &d->std;
}

/* the device of that name or DLPack id among the plugin's devices: fills id and name; false if there is none (or it is the host CPU) */
static bool find_device(const char *name, int id, iree_dev *out)
{
	skein_iree_devices_fn f = NULL;
	zval list, *e;
	bool found = false;

	if (sk_plugin_symbol(ps_ctx(), "iree", "skein_iree_devices", (void **)&f) != SK_OK) return false;
	json_value(f(), &list);
	if (Z_TYPE(list) == IS_ARRAY) {
		ZEND_HASH_FOREACH_VAL(Z_ARRVAL(list), e) {
			zval *n = zend_hash_str_find(Z_ARRVAL_P(e), "name", 4), *i = zend_hash_str_find(Z_ARRVAL_P(e), "id", 2), *k = zend_hash_str_find(Z_ARRVAL_P(e), "kind", 4);
			const char *nm = n && Z_TYPE_P(n) == IS_STRING ? Z_STRVAL_P(n) : "";
			bool match;

			if (!k || Z_TYPE_P(k) != IS_STRING || !strcmp(Z_STRVAL_P(k), "cpu")) continue;
			if (name) {   /* "iree-cuda:0", "cuda:0", "cuda" (the first) */
				const char *a = strncmp(name, "iree-", 5) ? name : name + 5, *b = nm + 5;
				match = !strcmp(a, b) || (!strchr(a, ':') && !strncmp(b, a, strlen(a)) && b[strlen(a)] == ':' && !strcmp(b + strlen(a) + 1, "0"));
			} else match = i && Z_TYPE_P(i) == IS_LONG && Z_LVAL_P(i) == id;
			if (match) {
				out->id = i && Z_TYPE_P(i) == IS_LONG ? (int)Z_LVAL_P(i) : 0;
				snprintf(out->name, sizeof out->name, "%s", nm);
				found = true;
				break;
			}
		} ZEND_HASH_FOREACH_END();
	}
	zval_ptr_dtor(&list);
	return found;
}

ZEND_METHOD(Skein_iree_Device, __construct)
{
	zend_string *name;
	iree_dev *d = dev_from(Z_OBJ_P(ZEND_THIS));

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_STR(name)
	ZEND_PARSE_PARAMETERS_END();
	if (!plugin_fn("skein_iree_devices")) RETURN_THROWS();
	if (!find_device(ZSTR_VAL(name), -1, d)) {
		zend_throw_exception_ex(spl_ce_InvalidArgumentException, 0, "No IREE device '%s' (Skein\\iree\\devices() lists them; the host CPU needs no Device object)", ZSTR_VAL(name));
		RETURN_THROWS();
	}
}

static ZEND_NAMED_FUNCTION(dev_get_name) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_STRING(dev_from(Z_OBJ_P(ZEND_THIS))->name); }
static ZEND_NAMED_FUNCTION(dev_get_id) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_LONG(dev_from(Z_OBJ_P(ZEND_THIS))->id); }
static ZEND_NAMED_FUNCTION(dev_get_host) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_FALSE; }

/* Tensor::to(): libskein moves it (the plugin copies the span of the tensor: its layout is kept) */
static zend_object *device_transfer(zend_object *view, zend_object *device)
{
	ps_dl src;
	DLManagedTensorVersioned *out = NULL;
	bool upload = instanceof_function(device->ce, ce_device);

	if (!upload && device != buffers_cpu_device()) { zend_throw_error(NULL, "IREE transfers go to an iree Device or to the CPU"); return NULL; }
	if (!ps_tensor_dlpack(view, &src)) return NULL;
	if (!upload && src.m.dl_tensor.device.device_type != kDLExtDev) { zend_throw_error(NULL, "The tensor is not on an IREE device"); return NULL; }
	if (sk_transfer(ps_ctx(), &src.m, upload ? dev_from(device)->name : "cpu", &out) != SK_OK) { ps_throw(); return NULL; }
	return ps_tensor_from_dlpack(out, "iree");
}

/* the Device object of a result on an IREE device; other devices: the hook that was there before */
static zend_object *(*prev_device_object)(const DLDevice *d);
static zend_object *device_for(const DLDevice *d)
{
	zval z;
	iree_dev tmp;

	if (d->device_type != kDLExtDev) return prev_device_object ? prev_device_object(d) : NULL;
	if (!find_device(NULL, d->device_id, &tmp)) return NULL;
	object_init_ex(&z, ce_device);
	dev_from(Z_OBJ(z))->id = tmp.id;
	memcpy(dev_from(Z_OBJ(z))->name, tmp.name, sizeof tmp.name);
	return Z_OBJ(z);
}
extern zend_object *(*ps_device_object)(const DLDevice *d);

void ps_iree_minit(void)
{
	zend_class_entry ce;

	zend_register_functions(NULL, ext_functions, NULL, MODULE_PERSISTENT);
	INIT_CLASS_ENTRY(ce, "Skein\\iree\\Device", class_Skein_iree_Device_methods);
	ce_device = zend_register_internal_class_ex(&ce, NULL);
	ce_device->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ce_device->create_object = device_create;
	memcpy(&device_handlers, zend_get_std_object_handlers(), sizeof device_handlers);
	device_handlers.offset = XtOffsetOf(iree_dev, std);
	device_handlers.clone_obj = NULL;
	buffers_implement_device(ce_device, dev_get_name, dev_get_id, dev_get_host);
	buffers_register_transfer(ce_device, device_transfer);   /* no DLPack device type: tensors on it are kDLExtDev with the device's id */
	prev_device_object = ps_device_object;
	ps_device_object = device_for;
	/* the plugin reads its settings from the environment: the INI settings set it before the plugin loads */
	{
		const char *c = INI_STR("skein.iree_compiler"), *cd = INI_STR("skein.iree_cache_dir"), *pr = INI_STR("skein.profile");

		if (c && *c) setenv("SKEIN_IREE_COMPILER", c, 1);
		if (cd && *cd) setenv("SKEIN_IREE_CACHE_DIR", cd, 1);
		if (pr && *pr) setenv("SKEIN_PROFILE", pr, 1);
	}
}

void ps_iree_mshutdown(void)
{
	zend_unregister_functions(ext_functions, -1, NULL);
}
