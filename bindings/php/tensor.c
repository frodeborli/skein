/* Tensors at the boundary: ext-buffers Tensors as DLPack (captured, or borrowed for a call), DLPack results as Tensors, operands. */
#include "php_skein.h"
#include "zend_exceptions.h"

#define PKEY(p) ((zend_ulong)(uintptr_t)(p))

/* ---- a Tensor as DLPack ---- */

static bool fill_dlpack(zend_object *tensor, DLManagedTensorVersioned *m, int64_t *shape, int64_t *strides, buffers_tensor_info *ti_out, buffers_buffer_info *bi_out)
{
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	const buffers_dtype_desc *d;

	if (buffers_tensor_get_info(tensor, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) return false;
	if (bi.host_accessible && buffers_buffer_ensure_ready(ti.buffer) == FAILURE) return false;
	d = buffers_dtype_describe(ti.dtype);
	if (d->size > 1 && (uintptr_t)ti.data % d->size) {
		/* backends read elements through typed pointers; a view at an odd byte offset is copied by the caller first */
		zend_value_error("Skein needs tensors aligned to their element size (%d bytes); this view starts at a misaligned address: pass $tensor->convert($tensor->dtype), an aligned copy", (int)d->size);
		return false;
	}
	memset(m, 0, sizeof *m);
	m->version.major = DLPACK_MAJOR_VERSION;
	m->version.minor = DLPACK_MINOR_VERSION;
	m->flags = ti.writable && bi.writable ? 0 : DLPACK_FLAG_BITMASK_READ_ONLY;
	m->dl_tensor.data = bi.base;
	m->dl_tensor.byte_offset = (uint64_t)(ti.data - bi.base);
	if (bi.host_accessible) {
		m->dl_tensor.device.device_type = kDLCPU;
		m->dl_tensor.device.device_id = 0;
	} else if (bi.device_type >= 0) {
		m->dl_tensor.device.device_type = (DLDeviceType)bi.device_type;
		m->dl_tensor.device.device_id = bi.device_id;
	} else {
		m->dl_tensor.device.device_type = kDLExtDev;
		m->dl_tensor.device.device_id = bi.device_id;
	}
	m->dl_tensor.ndim = ti.ndim;
	m->dl_tensor.dtype.code = d->dlpack_code;
	m->dl_tensor.dtype.bits = d->bits;
	m->dl_tensor.dtype.lanes = 1;
	for (int i = 0; i < ti.ndim; i++) { shape[i] = ti.shape[i]; strides[i] = ti.strides[i]; }
	m->dl_tensor.shape = shape;
	m->dl_tensor.strides = strides;
	if (ti_out) *ti_out = ti;
	if (bi_out) *bi_out = bi;
	return true;
}

bool ps_tensor_dlpack(zend_object *tensor, ps_dl *out)
{
	return fill_dlpack(tensor, &out->m, out->shape, out->strides, NULL, NULL);
}

/* a captured Tensor: the DLPack tensor holds the object; its deleter (run on this thread when the expression goes) releases it */
typedef struct {
	DLManagedTensorVersioned m;
	int64_t shape[BUFFERS_MAX_NDIM], strides[BUFFERS_MAX_NDIM];
	zend_object *tensor;
} ps_captured;

static void captured_deleter(DLManagedTensorVersioned *m)
{
	ps_captured *c = (ps_captured *)m->manager_ctx;

	zend_hash_index_del(&PSG(leaves), PKEY(c->tensor));
	OBJ_RELEASE(c->tensor);
	free(c);
}

sk_expr *ps_tensor_leaf(zend_object *tensor)
{
	zval *hit = zend_hash_index_find(&PSG(leaves), PKEY(tensor));
	ps_captured *c;
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	const char *path = NULL;
	uint64_t off = 0;
	sk_expr *e;
	sk_status st;

	if (hit) {
		e = Z_PTR_P(hit);
		sk_expr_retain(e);
		return e;
	}
	c = calloc(1, sizeof *c);
	if (!fill_dlpack(tensor, &c->m, c->shape, c->strides, &ti, &bi)) { free(c); return NULL; }
	c->m.manager_ctx = c;
	c->m.deleter = captured_deleter;
	c->tensor = tensor;
	if (bi.host_accessible && buffers_buffer_file_origin(ti.buffer, &path, &off)) {
		off += (uint64_t)(ti.data - bi.base);
		st = sk_constant_file(ps_ctx(), &c->m, path, off, &e);
	} else {
		st = sk_constant(ps_ctx(), &c->m, &e);
	}
	if (st != SK_OK) { free(c); ps_throw(); return NULL; }
	GC_ADDREF(tensor);
	zend_hash_index_add_ptr(&PSG(leaves), PKEY(tensor), e);
	return e;
}

/* a block-quantised tensor over the bytes of a Tensor (contiguous UInt8, or Int8: the blocks, as a GGUF file stores them): a captured leaf of
 * libskein's dtype `dt` and the logical shape; the Tensor is held (zero copy: a view of a mapped file stays one, and says its origin) */
sk_expr *ps_quantized_leaf(zend_object *tensor, int dt, const int64_t *shape, int nd)
{
	ps_captured *c;
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	const char *path = NULL;
	uint64_t off = 0, n = 1, want;
	DLDataType dl;
	sk_expr *e;
	sk_status st;

	c = calloc(1, sizeof *c);
	if (!fill_dlpack(tensor, &c->m, c->shape, c->strides, &ti, &bi)) { free(c); return NULL; }
	if (ti.dtype != BUFFERS_DT_UINT8 && ti.dtype != BUFFERS_DT_INT8) { free(c); zend_argument_type_error(1, "must be a Tensor of bytes (UInt8)"); return NULL; }
	for (int i = 0; i < ti.ndim; i++) n *= (uint64_t)ti.shape[i];
	{
		int64_t acc = 1;
		for (int i = ti.ndim - 1; i >= 0; i--) { if (ti.shape[i] > 1 && ti.strides[i] != acc) { free(c); zend_argument_value_error(1, "must be contiguous"); return NULL; } acc *= ti.shape[i]; }
	}
	{
		int64_t elems = 1;
		sk_dtype_info di;
		sk_dtype_describe((sk_dtype)dt, &di);
		if (nd < 1 || shape[nd - 1] % di.block_elems) { free(c); zend_argument_value_error(3, "must end in a whole number of blocks of %u", di.block_elems); return NULL; }
		for (int i = 0; i < nd; i++) elems *= shape[i];
		want = sk_dtype_bytes((sk_dtype)dt, elems);
	}
	if (n != want) { free(c); zend_argument_value_error(1, "has %" PRIu64 " bytes; the shape needs %" PRIu64, n, want); return NULL; }
	sk_dtype_to_dlpack((sk_dtype)dt, &dl);
	c->m.dl_tensor.dtype = dl;
	c->m.dl_tensor.ndim = nd;
	for (int i = 0; i < nd; i++) c->shape[i] = shape[i];
	c->m.dl_tensor.strides = NULL;
	c->m.manager_ctx = c;
	c->m.deleter = captured_deleter;
	c->tensor = tensor;
	if (bi.host_accessible && buffers_buffer_file_origin(ti.buffer, &path, &off)) {
		off += (uint64_t)(ti.data - bi.base);
		st = sk_constant_file(ps_ctx(), &c->m, path, off, &e);
	} else {
		st = sk_constant(ps_ctx(), &c->m, &e);
	}
	if (st != SK_OK) { free(c); ps_throw(); return NULL; }
	GC_ADDREF(tensor);
	return e;
}

/* ---- DLPack results as Tensors ---- */

static void dlpack_buffer_deleter(void *ctx)
{
	DLManagedTensorVersioned *m = ctx;

	if (m->deleter) m->deleter(m);
}

typedef struct { DLManagedTensorVersioned m; int64_t shape[BUFFERS_MAX_NDIM], strides[BUFFERS_MAX_NDIM]; sk_expr *e; } leaf_view;

static void leaf_view_deleter(DLManagedTensorVersioned *m)
{
	leaf_view *v = (leaf_view *)m->manager_ctx;

	sk_expr_release(v->e);
	free(v);
}

zend_object *ps_leaf_tensor(sk_expr *leaf)
{
	sk_expr_info info;
	const DLManagedTensorVersioned *m;
	leaf_view *v;

	sk_expr_get_info(leaf, &info);
	m = info.tensor;
	if (m && m->deleter == captured_deleter) {
		zend_object *t = ((ps_captured *)m->manager_ctx)->tensor;
		GC_ADDREF(t);
		return t;
	}
	/* a tensor that libskein or a plugin captured: a view that keeps the expression alive */
	v = calloc(1, sizeof *v);
	v->m = *m;
	{
		int64_t acc = 1;
		for (int i = m->dl_tensor.ndim - 1; i >= 0; i--) {
			v->shape[i] = m->dl_tensor.shape[i];
			v->strides[i] = m->dl_tensor.strides ? m->dl_tensor.strides[i] : acc;
			acc *= m->dl_tensor.shape[i] ? m->dl_tensor.shape[i] : 1;
		}
	}
	v->m.dl_tensor.shape = v->shape;
	v->m.dl_tensor.strides = v->strides;
	v->m.manager_ctx = v;
	v->m.deleter = leaf_view_deleter;
	v->e = leaf;
	sk_expr_retain(leaf);
	return ps_tensor_from_dlpack(&v->m, NULL);
}

/* the Device object for a result on a device: set by the parts that know devices (onnx.c: CUDA), NULL for host memory */
zend_object *(*ps_device_object)(const DLDevice *d) = NULL;

zend_object *ps_tensor_from_dlpack(DLManagedTensorVersioned *m, const char *backend)
{
	const DLTensor *t = &m->dl_tensor;
	int dt = buffers_dtype_from_dlpack(t->dtype.code, t->dtype.bits);
	const buffers_dtype_desc *d;
	int64_t lo = 0, hi = 0, shape[BUFFERS_MAX_NDIM], strides[BUFFERS_MAX_NDIM], acc = 1;
	size_t length;
	uint8_t *base;
	zend_object *buf, *view, *dev = NULL;
	bool empty = false;

	(void)backend;
	if (dt < 0 || t->dtype.lanes != 1 || t->ndim > BUFFERS_MAX_NDIM) {
		if (m->deleter) m->deleter(m);
		zend_throw_error(NULL, "A result has a dtype or rank that ext-buffers does not support");
		return NULL;
	}
	d = buffers_dtype_describe(dt);
	for (int i = t->ndim - 1; i >= 0; i--) {
		shape[i] = t->shape[i];
		strides[i] = t->strides && t->shape[i] > 1 ? t->strides[i] : acc;   /* (an axis of one or no elements: its stride means nothing; a backend's may be 0) */
		acc *= t->shape[i] ? t->shape[i] : 1;
		if (t->shape[i] == 0) empty = true;
	}
	for (int i = 0; i < t->ndim; i++) {
		if (strides[i] < 0) lo += strides[i] * (shape[i] - 1); else hi += strides[i] * (shape[i] - 1);
	}
	if (d->size) {
		length = empty ? 0 : (size_t)(hi + 1) * d->size;
		lo *= d->size;
	} else {
		length = empty ? 0 : (size_t)(((hi + 1) * d->bits + 7) / 8);
		lo = (lo * d->bits) / 8;
	}
	if (t->device.device_type != kDLCPU && t->device.device_type != kDLCUDAHost) {
		if (ps_device_object) dev = ps_device_object(&t->device);
		if (!dev) {
			if (m->deleter) m->deleter(m);
			zend_throw_error(NULL, "A result is on a device (DLPack type %d) that this build of php-skein cannot wrap", (int)t->device.device_type);
			return NULL;
		}
	}
	base = (uint8_t *)t->data + t->byte_offset + lo;
	buf = buffers_buffer_create_foreign(base, length, !(m->flags & DLPACK_FLAG_BITMASK_READ_ONLY), dev, dlpack_buffer_deleter, m);
	if (dev) OBJ_RELEASE(dev);   /* the buffer holds the device */
	if (!buf) return NULL;   /* the buffer's deleter released m */
	view = buffers_tensor_create(buf, dt, t->ndim, shape, t->ndim && !empty ? strides : NULL, -lo);   /* (no elements: no strides) */
	OBJ_RELEASE(buf);
	return view;
}

/* ---- operands ---- */

bool ps_operand_from_zval(zval *arg, int argno, ps_operand *out)
{
	memset(out, 0, sizeof *out);
	ZVAL_DEREF(arg);
	switch (Z_TYPE_P(arg)) {
	case IS_TRUE: out->kind = 1; out->i = 1; out->d = 1; return true;
	case IS_FALSE: out->kind = 1; return true;
	case IS_LONG: out->kind = 2; out->i = Z_LVAL_P(arg); out->d = (double)out->i; return true;
	case IS_DOUBLE: out->kind = 3; out->d = Z_DVAL_P(arg); out->i = out->d >= -9.2e18 && out->d <= 9.2e18 ? (zend_long)out->d : 0; return true;
	case IS_OBJECT:
		if (ps_is_expr(Z_OBJ_P(arg))) {
			out->e = ps_expr_from(Z_OBJ_P(arg))->e;
			if (!out->e) { zend_throw_error(NULL, "This %s was not built: its constructor must pass the Expression it built to parent::__construct()", ZSTR_VAL(Z_OBJCE_P(arg)->name)); return false; }
			sk_expr_retain(out->e);
			return true;
		}
		if (buffers_is_tensor(Z_OBJ_P(arg))) {
			out->e = ps_tensor_leaf(Z_OBJ_P(arg));
			return out->e != NULL;
		}
		break;
	default: break;
	}
	if (argno > 0) zend_argument_type_error(argno, "must be of type Buffers\\Tensor|Skein\\Expression|int|float|bool, %s given", zend_zval_type_name(arg));
	return false;
}

void ps_operand_release(ps_operand *o)
{
	if (o->e) sk_expr_release(o->e);
	o->e = NULL;
}

sk_value ps_operand_value(const ps_operand *o)
{
	sk_value v;

	memset(&v, 0, sizeof v);
	switch (o->kind) {
	case 1: v.kind = SK_VALUE_BOOL; v.u.b = o->i != 0; break;
	case 2: v.kind = SK_VALUE_INT; v.u.i = o->i; break;
	case 3: v.kind = SK_VALUE_FLOAT; v.u.f = o->d; break;
	default: v.kind = SK_VALUE_EXPR; v.u.expr = o->e; break;
	}
	return v;
}

bool ps_type_of(zval *operand, int *dtype, int *ndim, int64_t *dims)
{
	ZVAL_DEREF(operand);
	if (Z_TYPE_P(operand) != IS_OBJECT) return false;
	if (ps_is_expr(Z_OBJ_P(operand))) {
		sk_expr_info info;

		sk_expr_get_info(ps_expr_from(Z_OBJ_P(operand))->e, &info);
		*dtype = info.dtype;
		*ndim = info.ndim;
		for (int i = 0; i < info.ndim && dims; i++) dims[i] = info.dims[i].value;
		return true;
	}
	if (buffers_is_tensor(Z_OBJ_P(operand))) {
		buffers_tensor_info ti;

		if (buffers_tensor_get_info(Z_OBJ_P(operand), &ti) == FAILURE) { zend_clear_exception(); return false; }
		*dtype = ti.dtype;
		*ndim = ti.ndim;
		for (int i = 0; i < ti.ndim && dims; i++) dims[i] = ti.shape[i];
		return true;
	}
	return false;
}
