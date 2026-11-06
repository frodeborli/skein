/* Skein\ggml\Device: a Buffers\Device for the memory of a GPU of the ggml backend (the plugin's tensors are kDLExtDev with id 100 + its device index). */
#include "../php_skein.h"
#include "zend_exceptions.h"
#include "ext/spl/spl_exceptions.h"
#include "ggml_arginfo.h"

static zend_class_entry *ce_device;
static zend_object_handlers device_handlers;
typedef struct { int id; char name[48]; zend_object std; } ggml_dev;
static ggml_dev *dev_from(zend_object *o) { return (ggml_dev *)((char *)o - XtOffsetOf(ggml_dev, std)); }

static zend_object *device_create(zend_class_entry *ce)
{
	ggml_dev *d = zend_object_alloc(sizeof(ggml_dev), ce);

	zend_object_std_init(&d->std, ce);
	d->std.handlers = &device_handlers;
	return &d->std;
}

/* the ggml device of that name ("ggml-vulkan:0", or "vulkan:0") or DLPack id: fills id and name */
static bool find_device(const char *name, int id, ggml_dev *out)
{
	const sk_device_info *ds = NULL;
	size_t n = 0;

	if (sk_devices(ps_ctx(), &ds, &n) != SK_OK) return false;
	for (size_t i = 0; i < n; i++) {
		if (strcmp(ds[i].backend, "ggml") || ds[i].dlpack_device_type != kDLExtDev) continue;
		bool match = name ? (!strcmp(ds[i].name, name) || (!strncmp(ds[i].name, "ggml-", 5) && !strcmp(ds[i].name + 5, name))) : ds[i].dlpack_device_id == id;
		if (!match) continue;
		out->id = ds[i].dlpack_device_id;
		snprintf(out->name, sizeof out->name, "%s", ds[i].name);
		return true;
	}
	return false;
}

ZEND_METHOD(Skein_ggml_Device, __construct)
{
	zend_string *name;
	ggml_dev *d = dev_from(Z_OBJ_P(ZEND_THIS));

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_STR(name)
	ZEND_PARSE_PARAMETERS_END();
	if (!find_device(ZSTR_VAL(name), -1, d)) {
		zend_throw_exception_ex(spl_ce_InvalidArgumentException, 0, "No ggml device '%s' (Skein\\devices() lists them; is the ggml plugin loaded?)", ZSTR_VAL(name));
		RETURN_THROWS();
	}
}

static ZEND_NAMED_FUNCTION(dev_get_name) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_STRING(dev_from(Z_OBJ_P(ZEND_THIS))->name); }
static ZEND_NAMED_FUNCTION(dev_get_id) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_LONG(dev_from(Z_OBJ_P(ZEND_THIS))->id); }
static ZEND_NAMED_FUNCTION(dev_get_host) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_FALSE; }

/* Tensor::to(): libskein moves it through the plugin */
static zend_object *device_transfer(zend_object *view, zend_object *device)
{
	ps_dl src;
	DLManagedTensorVersioned *out = NULL;
	bool upload = instanceof_function(device->ce, ce_device);

	if (!upload && device != buffers_cpu_device()) { zend_throw_error(NULL, "ggml transfers go to a ggml Device or to the CPU"); return NULL; }
	if (!ps_tensor_dlpack(view, &src)) return NULL;
	if (sk_transfer(ps_ctx(), &src.m, upload ? dev_from(device)->name : "cpu", &out) != SK_OK) { ps_throw(); return NULL; }
	return ps_tensor_from_dlpack(out, "ggml");
}

static zend_object *(*prev_device_object)(const DLDevice *d);
static zend_object *device_for(const DLDevice *d)
{
	zval z;
	ggml_dev tmp;

	if (d->device_type != kDLExtDev || d->device_id < 100 || !find_device(NULL, d->device_id, &tmp)) return prev_device_object ? prev_device_object(d) : NULL;
	object_init_ex(&z, ce_device);
	dev_from(Z_OBJ(z))->id = tmp.id;
	memcpy(dev_from(Z_OBJ(z))->name, tmp.name, sizeof tmp.name);
	return Z_OBJ(z);
}
extern zend_object *(*ps_device_object)(const DLDevice *d);

void ps_ggml_minit(void)
{
	zend_class_entry ce;

	INIT_CLASS_ENTRY(ce, "Skein\\ggml\\Device", class_Skein_ggml_Device_methods);
	ce_device = zend_register_internal_class_ex(&ce, NULL);
	ce_device->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ce_device->create_object = device_create;
	memcpy(&device_handlers, zend_get_std_object_handlers(), sizeof device_handlers);
	device_handlers.offset = XtOffsetOf(ggml_dev, std);
	device_handlers.clone_obj = NULL;
	buffers_implement_device(ce_device, dev_get_name, dev_get_id, dev_get_host);
	buffers_register_transfer(ce_device, device_transfer);
	prev_device_object = ps_device_object;
	ps_device_object = device_for;
}
