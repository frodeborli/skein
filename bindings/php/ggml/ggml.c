// SPDX-License-Identifier: MIT OR Apache-2.0
/* Skein\ggml\Device, Skein\pjrt\Device and Skein\node\Device: Buffers\Devices for the memory of a GPU of a backend whose tensors are kDLExtDev
 * (ggml: id 100 + its device index; pjrt: 200 + its device index; node: 300 + its device index). One implementation, a class per backend. */
#include "../php_skein.h"
#include "zend_exceptions.h"
#include "ext/spl/spl_exceptions.h"
#include "ggml_arginfo.h"

typedef struct { zend_class_entry *ce; const char *backend; int base; } dev_kind;
#define NKINDS 3
static dev_kind kinds[NKINDS] = { { NULL, "ggml", 100 }, { NULL, "pjrt", 200 }, { NULL, "node", 300 } };
static zend_object_handlers device_handlers;
typedef struct { int id; char name[48]; zend_object std; } ggml_dev;
static const dev_kind *kind_of(zend_class_entry *ce) { for (int k = 0; k < NKINDS; k++) if (kinds[k].ce == ce) return &kinds[k]; return NULL; }
static ggml_dev *dev_from(zend_object *o) { return (ggml_dev *)((char *)o - XtOffsetOf(ggml_dev, std)); }

static zend_object *device_create(zend_class_entry *ce)
{
	ggml_dev *d = zend_object_alloc(sizeof(ggml_dev), ce);

	zend_object_std_init(&d->std, ce);
	d->std.handlers = &device_handlers;
	return &d->std;
}

/* the device of the backend of that name ("ggml-vulkan:0", or "vulkan:0") or DLPack id: fills id and name */
static bool find_device(const dev_kind *k, const char *name, int id, ggml_dev *out)
{
	size_t pl = strlen(k->backend);
	const sk_device_info *ds = NULL;
	size_t n = 0;

	if (sk_devices(ps_ctx(), &ds, &n) != SK_OK) return false;
	for (size_t i = 0; i < n; i++) {
		if (strcmp(ds[i].backend, k->backend) || ds[i].dlpack_device_type != kDLExtDev) continue;
		bool match = name ? (!strcmp(ds[i].name, name) || (!strncmp(ds[i].name, k->backend, pl) && ds[i].name[pl] == '-' && !strcmp(ds[i].name + pl + 1, name))) : ds[i].dlpack_device_id == id;
		if (!match) continue;
		out->id = ds[i].dlpack_device_id;
		snprintf(out->name, sizeof out->name, "%s", ds[i].name);
		return true;
	}
	return false;
}

static void device_construct(INTERNAL_FUNCTION_PARAMETERS)
{
	zend_string *name;
	ggml_dev *d = dev_from(Z_OBJ_P(ZEND_THIS));

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_STR(name)
	ZEND_PARSE_PARAMETERS_END();
	const dev_kind *k = kind_of(Z_OBJCE_P(ZEND_THIS));
	if (!find_device(k, ZSTR_VAL(name), -1, d)) {
		zend_throw_exception_ex(spl_ce_InvalidArgumentException, 0, "No %s device '%s' (Skein\\devices() lists them; is the %s plugin loaded?)", k->backend, ZSTR_VAL(name), k->backend);
		RETURN_THROWS();
	}
}

static ZEND_NAMED_FUNCTION(dev_get_name) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_STRING(dev_from(Z_OBJ_P(ZEND_THIS))->name); }
static ZEND_NAMED_FUNCTION(dev_get_id) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_LONG(dev_from(Z_OBJ_P(ZEND_THIS))->id); }
static ZEND_NAMED_FUNCTION(dev_get_host) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_FALSE; }

ZEND_METHOD(Skein_ggml_Device, __construct) { device_construct(INTERNAL_FUNCTION_PARAM_PASSTHRU); }
ZEND_METHOD(Skein_pjrt_Device, __construct) { device_construct(INTERNAL_FUNCTION_PARAM_PASSTHRU); }
ZEND_METHOD(Skein_node_Device, __construct) { device_construct(INTERNAL_FUNCTION_PARAM_PASSTHRU); }

/* Tensor::to(): libskein moves it through the plugin */
static zend_object *device_transfer(zend_object *view, zend_object *device)
{
	ps_dl src;
	DLManagedTensorVersioned *out = NULL;
	const dev_kind *k = kind_of(device->ce);

	if (!k && device != buffers_cpu_device()) { zend_throw_error(NULL, "transfers of a backend's device memory go to a Device of that backend or to the CPU"); return NULL; }
	if (!ps_tensor_dlpack(view, &src)) return NULL;
	if (sk_transfer(ps_ctx(), &src.m, k ? dev_from(device)->name : "cpu", &out) != SK_OK) { ps_throw(); return NULL; }
	return ps_tensor_from_dlpack(out, k ? k->backend : "device");
}

static zend_object *(*prev_device_object)(const DLDevice *d);
static zend_object *device_for(const DLDevice *d)
{
	zval z;
	ggml_dev tmp;

	/* (a device's name and kind stay what they are: found once through sk_devices(), which reads the devices' live free memory (the cgroup's files,
	 * the driver) and is not what every result tensor of a run should cost: 0.1 ms and 80 system calls) */
	static struct { int id; const dev_kind *k; ggml_dev dev; } known[16];
	static int nknown;
	const dev_kind *k = NULL;
	if (d->device_type == kDLExtDev) {
		for (int i = 0; i < nknown && !k; i++) if (known[i].id == d->device_id) { k = known[i].k; tmp = known[i].dev; }
		for (int j = NKINDS - 1; j >= 0 && !k; j--)
			if (d->device_id >= kinds[j].base && find_device(&kinds[j], NULL, d->device_id, &tmp)) {
				k = &kinds[j];
				if (nknown < 16) { known[nknown].id = d->device_id; known[nknown].k = k; known[nknown].dev = tmp; nknown++; }
			}
	}
	if (!k) return prev_device_object ? prev_device_object(d) : NULL;
	object_init_ex(&z, k->ce);
	dev_from(Z_OBJ(z))->id = tmp.id;
	memcpy(dev_from(Z_OBJ(z))->name, tmp.name, sizeof tmp.name);
	return Z_OBJ(z);
}
extern zend_object *(*ps_device_object)(const DLDevice *d);

void ps_ggml_minit(void)
{
	zend_class_entry ce;

	memcpy(&device_handlers, zend_get_std_object_handlers(), sizeof device_handlers);
	device_handlers.offset = XtOffsetOf(ggml_dev, std);
	device_handlers.clone_obj = NULL;
	for (int k = 0; k < NKINDS; k++) {
		if (k == 0) { INIT_CLASS_ENTRY(ce, "Skein\\ggml\\Device", class_Skein_ggml_Device_methods); }
		else if (k == 1) { INIT_CLASS_ENTRY(ce, "Skein\\pjrt\\Device", class_Skein_pjrt_Device_methods); }
		else { INIT_CLASS_ENTRY(ce, "Skein\\node\\Device", class_Skein_node_Device_methods); }
		kinds[k].ce = zend_register_internal_class_ex(&ce, NULL);
		kinds[k].ce->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
		kinds[k].ce->create_object = device_create;
		buffers_implement_device(kinds[k].ce, dev_get_name, dev_get_id, dev_get_host);
		buffers_register_transfer(kinds[k].ce, device_transfer);
	}
	prev_device_object = ps_device_object;
	ps_device_object = device_for;
}
