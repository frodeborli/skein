/* Tensors on IREE devices. A result on a GPU (or another accelerator) is a DLPack tensor of device type kDLExtDev whose device id is the
 * position of the device in the device list: a pointer into an IREE buffer is not a device pointer another library could use. Its data
 * pointer is an address of a private range given to each allocation (registered here), so a tensor that comes back (bindings rebuild the
 * DLPack structure, losing the deleter) is found again by its address, with any byte offset of a view into it. The host CPU device needs
 * none of this: its results are host memory (the mapped IREE buffer). */
#include "ir.h"
#include <unistd.h>

typedef struct {
	DLManagedTensorVersioned m;
	int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM];
	iree_hal_buffer_view_t *view;
	iree_hal_buffer_mapping_t map;
	bool mapped;
	uintptr_t base;                   /* device memory: the registered address */
} dev_tensor;

typedef struct { uintptr_t base; size_t len; iree_hal_buffer_t *buf; ir_dev *dev; } reg_entry;
static reg_entry *reg;
static size_t nreg, capreg;
static uintptr_t next_addr = (uintptr_t)1 << 44;
static pthread_mutex_t reg_lock = PTHREAD_MUTEX_INITIALIZER;

static uintptr_t reg_add(iree_hal_buffer_t *buf, size_t len, ir_dev *d)
{
	uintptr_t a;

	pthread_mutex_lock(&reg_lock);
	a = next_addr;
	next_addr += ((len ? len : 1) + 4095 + 4096) & ~(uintptr_t)4095;   /* a gap: one past the end is not the next allocation */
	if (nreg == capreg) { capreg = capreg ? capreg * 2 : 64; reg = realloc(reg, capreg * sizeof *reg); }
	reg[nreg++] = (reg_entry){ a, len, buf, d };
	pthread_mutex_unlock(&reg_lock);
	return a;
}

static void reg_remove(uintptr_t a)
{
	pthread_mutex_lock(&reg_lock);
	for (size_t i = 0; i < nreg; i++) if (reg[i].base == a) { reg[i] = reg[--nreg]; break; }
	pthread_mutex_unlock(&reg_lock);
}

/* the allocation that holds the address: false if none (the buffer is retained in *out) */
static bool reg_find(uintptr_t addr, reg_entry *out)
{
	bool ok = false;

	pthread_mutex_lock(&reg_lock);
	for (size_t i = 0; i < nreg; i++) {
		if (addr >= reg[i].base && addr <= reg[i].base + reg[i].len) { *out = reg[i]; iree_hal_buffer_retain(out->buf); ok = true; break; }
	}
	pthread_mutex_unlock(&reg_lock);
	return ok;
}

/* ---- host tensors ---- */

int ir_dtype_of(const DLManagedTensorVersioned *t)
{
	sk_dtype dt;
	return sk_dtype_from_dlpack(t->dl_tensor.dtype, &dt) == SK_OK ? (int)dt : -1;
}

bool ir_is_host(const DLManagedTensorVersioned *t)
{
	int d = t->dl_tensor.device.device_type;
	return d == kDLCPU || d == kDLCUDAHost || d == kDLCUDAManaged;
}

static void strides_of(const DLTensor *t, int64_t *st)
{
	int64_t acc = 1;
	for (int i = t->ndim - 1; i >= 0; i--) { st[i] = t->strides ? t->strides[i] : acc; acc *= t->shape[i] ? t->shape[i] : 1; }
}

bool ir_contiguous(const DLManagedTensorVersioned *t, int64_t *count)
{
	int64_t st[SK_MAX_NDIM], acc = 1;
	bool c = true;

	strides_of(&t->dl_tensor, st);
	*count = 1;
	for (int i = t->dl_tensor.ndim - 1; i >= 0; i--) {
		if (t->dl_tensor.shape[i] > 1 && st[i] != acc) c = false;
		acc *= t->dl_tensor.shape[i] ? t->dl_tensor.shape[i] : 1;
		*count *= t->dl_tensor.shape[i];
	}
	return c;
}

/* element by element in C order, between a strided tensor's memory and a contiguous array */
static void strided_copy(const DLTensor *t, uint8_t *mem, uint8_t *flat, size_t es, bool to_flat)
{
	int64_t idx[SK_MAX_NDIM] = {0}, st[SK_MAX_NDIM], off = 0, count = 1;

	strides_of(t, st);
	for (int i = 0; i < t->ndim; i++) count *= t->shape[i];
	for (int64_t k = 0; k < count; k++) {
		if (to_flat) memcpy(flat + (size_t)k * es, mem + off * (int64_t)es, es); else memcpy(mem + off * (int64_t)es, flat + (size_t)k * es, es);
		for (int a = t->ndim - 1; a >= 0; a--) {
			off += st[a];
			if (++idx[a] < t->shape[a]) break;
			off -= st[a] * t->shape[a];
			idx[a] = 0;
		}
	}
}

void ir_gather(const DLManagedTensorVersioned *t, uint8_t *dst)
{
	if (ir_packed(ir_dtype_of(t))) { int64_t n; ir_contiguous(t, &n); memcpy(dst, (uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset, ir_bytes(ir_dtype_of(t), n)); return; }   /* packed: contiguous */
	strided_copy(&t->dl_tensor, (uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset, dst, ir_dt_size(ir_dtype_of(t)), true);
}

void ir_scatter(DLManagedTensorVersioned *t, const uint8_t *src)
{
	if (ir_packed(ir_dtype_of(t))) { int64_t n; ir_contiguous(t, &n); memcpy((uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset, src, ir_bytes(ir_dtype_of(t), n)); return; }
	strided_copy(&t->dl_tensor, (uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset, (uint8_t *)src, ir_dt_size(ir_dtype_of(t)), false);
}

/* the bytes a tensor spans from its first element: [lo, hi) relative to data + byte_offset (lo <= 0 with negative strides) */
static void span_of(const DLTensor *t, size_t es, int64_t *lo, int64_t *hi)
{
	int64_t st[SK_MAX_NDIM];

	strides_of(t, st);
	*lo = 0; *hi = 0;
	for (int i = 0; i < t->ndim; i++) {
		if (t->shape[i] == 0) { *lo = 0; *hi = 0; return; }
		if (st[i] < 0) *lo += st[i] * (t->shape[i] - 1); else *hi += st[i] * (t->shape[i] - 1);
	}
	*lo *= (int64_t)es;
	*hi = (*hi + 1) * (int64_t)es;
}

/* ---- tensors over buffer views ---- */

static void dev_deleter(DLManagedTensorVersioned *m)
{
	dev_tensor *c = m->manager_ctx;

	if (c->base) reg_remove(c->base);
	if (c->mapped) iree_hal_buffer_unmap_range(&c->map);
	iree_hal_buffer_view_release(c->view);
	free(c);
}

/* a tensor over the view's buffer with the given layout (shape, strides in elements, byte offset into the buffer) */
static DLManagedTensorVersioned *wrap(ir_dev *d, iree_hal_buffer_view_t *view, int dt, int nd, const int64_t *shape, const int64_t *strides, uint64_t byte_offset, bool host_only)
{
	iree_hal_buffer_t *b = iree_hal_buffer_view_buffer(view);
	size_t bytes = (size_t)iree_hal_buffer_byte_length(b);
	dev_tensor *c = calloc(1, sizeof *c);
	DLDataType dl;

	c->view = view;
	sk_dtype_to_dlpack((sk_dtype)dt, &dl);
	if ((d->kind == IR_CPU || d->unified) && bytes) {
		iree_status_t st = iree_hal_buffer_map_range(b, IREE_HAL_MAPPING_MODE_PERSISTENT, IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE, 0, bytes, &c->map);

		if (iree_status_is_ok(st)) c->mapped = true; else iree_status_ignore(st);
	}
	if (c->mapped || (d->kind == IR_CPU && !bytes)) {
		static uint8_t empty[64] __attribute__((aligned(64)));

		c->m.dl_tensor.data = c->mapped ? c->map.contents.data : empty;
		c->m.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
	} else {
		if (host_only) { ir_fail(SK_E_DEVICE, "Cannot map the memory of the IREE device %s", d->name); iree_hal_buffer_view_release(view); free(c); return NULL; }
		c->base = reg_add(b, bytes, d);
		c->m.dl_tensor.data = (void *)c->base;
		c->m.dl_tensor.device = (DLDevice){ kDLExtDev, d->global };
	}
	for (int i = 0; i < nd; i++) { c->shape[i] = shape[i]; c->strides[i] = strides[i]; }
	c->m.version.major = DLPACK_MAJOR_VERSION;
	c->m.version.minor = DLPACK_MINOR_VERSION;
	c->m.manager_ctx = c;
	c->m.deleter = dev_deleter;
	c->m.dl_tensor.ndim = nd;
	c->m.dl_tensor.dtype = dl;
	c->m.dl_tensor.shape = c->shape;
	c->m.dl_tensor.strides = c->strides;
	c->m.dl_tensor.byte_offset = byte_offset;
	return &c->m;
}

DLManagedTensorVersioned *ir_tensor_from_view(ir_dev *d, iree_hal_buffer_view_t *view)
{
	int nd = (int)iree_hal_buffer_view_shape_rank(view), dt = ir_dtype_from_element(iree_hal_buffer_view_element_type(view));
	int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM], acc = 1;

	if (dt < 0 || nd > SK_MAX_NDIM) {
		ir_fail(SK_E_VALUE, "IREE returned a result of element type %x with %d dimensions, which has no dtype here", (unsigned)iree_hal_buffer_view_element_type(view), nd);
		iree_hal_buffer_view_release(view);
		return NULL;
	}
	for (int i = 0; i < nd; i++) shape[i] = (int64_t)iree_hal_buffer_view_shape_dim(view, (iree_host_size_t)i);
	for (int i = nd - 1; i >= 0; i--) { strides[i] = acc; acc *= shape[i] ? shape[i] : 1; }
	return wrap(d, view, dt, nd, shape, strides, 0, false);
}

ir_dev *ir_dev_of_tensor(const DLManagedTensorVersioned *t)
{
	reg_entry e;

	if (t->dl_tensor.device.device_type != kDLExtDev) return NULL;
	if (!reg_find((uintptr_t)t->dl_tensor.data + t->dl_tensor.byte_offset, &e)) return NULL;
	iree_hal_buffer_release(e.buf);
	return e.dev;
}

iree_hal_buffer_view_t *ir_view_of_device_tensor(ir_dev *d, const DLManagedTensorVersioned *t, char *err, size_t errlen)
{
	iree_hal_dim_t dims[SK_MAX_NDIM];
	iree_hal_buffer_t *sub = NULL;
	iree_hal_buffer_view_t *view = NULL;
	int64_t count;
	int dt = ir_dtype_of(t);
	size_t es = ir_dt_size(dt);
	uintptr_t addr = (uintptr_t)t->dl_tensor.data + t->dl_tensor.byte_offset;
	reg_entry e;
	iree_status_t st;

	(void)d;
	if (!reg_find(addr, &e)) { snprintf(err, errlen, "the tensor is not in the memory of an IREE device"); return NULL; }
	if (!ir_contiguous(t, &count)) { iree_hal_buffer_release(e.buf); snprintf(err, errlen, "a tensor on an IREE device must be contiguous (it is a strided view): copy it with Tensor::to() first"); return NULL; }
	for (int i = 0; i < t->dl_tensor.ndim; i++) dims[i] = (iree_hal_dim_t)t->dl_tensor.shape[i];
	(void)es;
	st = iree_hal_buffer_subspan(e.buf, (iree_device_size_t)(addr - e.base), (iree_device_size_t)ir_bytes(dt, count), iree_allocator_system(), &sub);
	iree_hal_buffer_release(e.buf);
	if (!iree_status_is_ok(st)) { char b[300]; snprintf(err, errlen, "%s", ir_status_text(st, b, sizeof b)); return NULL; }
	st = iree_hal_buffer_view_create(sub, (iree_host_size_t)t->dl_tensor.ndim, dims, ir_element_of(dt), IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(), &view);
	iree_hal_buffer_release(sub);
	if (!iree_status_is_ok(st)) { char b[300]; snprintf(err, errlen, "%s", ir_status_text(st, b, sizeof b)); return NULL; }
	return view;
}

/* ---- transfers: the whole span of the tensor moves, so strides and offset stay valid ---- */

static void free_deleter(DLManagedTensorVersioned *m) { free(m->manager_ctx); }

typedef struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM]; void *mem; } host_tensor;
static void host_deleter(DLManagedTensorVersioned *m) { host_tensor *h = m->manager_ctx; free(h->mem); free(h); }

DLManagedTensorVersioned *ir_host_copy(const DLManagedTensorVersioned *t)
{
	host_tensor *h = calloc(1, sizeof *h);
	int64_t count, acc = 1;
	ir_contiguous(t, &count);
	size_t bytes = ir_bytes(ir_dtype_of(t), count);

	h->mem = aligned_alloc(64, ((bytes ? bytes : 1) + 63) & ~(size_t)63);
	ir_gather(t, h->mem);
	for (int i = t->dl_tensor.ndim - 1; i >= 0; i--) { h->shape[i] = t->dl_tensor.shape[i]; h->strides[i] = acc; acc *= h->shape[i] ? h->shape[i] : 1; }
	h->m.version.major = DLPACK_MAJOR_VERSION; h->m.version.minor = DLPACK_MINOR_VERSION;
	h->m.manager_ctx = h; h->m.deleter = host_deleter;
	h->m.dl_tensor.data = h->mem;
	h->m.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
	h->m.dl_tensor.ndim = t->dl_tensor.ndim; h->m.dl_tensor.dtype = t->dl_tensor.dtype;
	h->m.dl_tensor.shape = h->shape; h->m.dl_tensor.strides = h->strides;
	return &h->m;
}

sk_status ir_transfer(const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out)
{
	const DLTensor *t = &src->dl_tensor;
	int dt = ir_dtype_of(src);
	size_t es = dt >= 0 ? ir_dt_size(dt) : 0;
	ir_dev *dst = strcmp(dst_device, "cpu") ? ir_dev_find(dst_device) : NULL, *sd = ir_dev_of_tensor(src);
	int64_t lo, hi, strides[SK_MAX_NDIM];
	char err[400];
	uint8_t *staging = NULL;
	const uint8_t *from;
	size_t len;
	reg_entry e;

	(void)free_deleter;
	if (strcmp(dst_device, "cpu") && (!dst || dst->kind == IR_CPU)) return SK_E_UNSUPPORTED;
	if (!sd && !ir_is_host(src)) return SK_E_UNSUPPORTED;
	if (!dst && !sd) return SK_E_UNSUPPORTED;   /* host to host: not ours */
	if (!es && !ir_packed(dt)) return ir_fail(SK_E_TYPE, "The iree backend has no kernels for dtype %s", ir_dt_name(dt)), SK_E_TYPE;
	if (ir_packed(dt)) { int64_t n; ir_contiguous(src, &n); lo = 0; hi = (int64_t)ir_bytes(dt, n); }   /* packed: contiguous */
	else span_of(t, es, &lo, &hi);
	len = (size_t)(hi - lo);
	strides_of(t, strides);
	if (sd) {   /* from device memory: read the span */
		uintptr_t addr = (uintptr_t)t->data + t->byte_offset;

		if (sd == dst) {   /* the same device: a view of the same memory */
			iree_hal_buffer_view_t *v;
			iree_hal_dim_t one = 1;

			if (!reg_find(addr, &e)) return ir_fail(SK_E_DEVICE, "The tensor's memory on %s is gone", sd->name), SK_E_DEVICE;
			iree_status_t vst;
			if (!iree_status_is_ok(vst = iree_hal_buffer_view_create(e.buf, 1, &one, IREE_HAL_ELEMENT_TYPE_UINT_8, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(), &v))) { iree_status_ignore(vst); iree_hal_buffer_release(e.buf); return ir_fail(SK_E_DEVICE, "IREE could not create a buffer view"), SK_E_DEVICE; }
			iree_hal_buffer_release(e.buf);
			*out = wrap(sd, v, dt, t->ndim, t->shape, strides, (uint64_t)(addr - e.base), false);
			return *out ? SK_OK : SK_E_DEVICE;
		}
		if (!reg_find(addr, &e)) return ir_fail(SK_E_DEVICE, "The tensor's memory on %s is gone", sd->name), SK_E_DEVICE;
		staging = aligned_alloc(64, ((len ? len : 1) + 63) & ~(size_t)63);
		if (!ir_open(sd, err, sizeof err) || !ir_read(sd, e.buf, (size_t)((int64_t)(addr - e.base) + lo), staging, len, err, sizeof err)) {
			iree_hal_buffer_release(e.buf); free(staging);
			return ir_fail(SK_E_DEVICE, "%s", err), SK_E_DEVICE;
		}
		iree_hal_buffer_release(e.buf);
		from = staging;
	} else from = (const uint8_t *)t->data + t->byte_offset + lo;
	if (!dst) {   /* to the host */
		host_tensor *h = calloc(1, sizeof *h);

		h->mem = staging;
		for (int i = 0; i < t->ndim; i++) { h->shape[i] = t->shape[i]; h->strides[i] = strides[i]; }
		h->m.version.major = DLPACK_MAJOR_VERSION; h->m.version.minor = DLPACK_MINOR_VERSION;
		h->m.manager_ctx = h; h->m.deleter = host_deleter;
		h->m.dl_tensor.data = staging; h->m.dl_tensor.byte_offset = (uint64_t)-lo;
		h->m.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
		h->m.dl_tensor.ndim = t->ndim; h->m.dl_tensor.dtype = t->dtype;
		h->m.dl_tensor.shape = h->shape; h->m.dl_tensor.strides = h->strides;
		*out = &h->m;
		return SK_OK;
	}
	{   /* to an IREE device */
		iree_hal_buffer_params_t p;
		iree_hal_buffer_t *b = NULL;
		iree_hal_buffer_view_t *v = NULL;
		iree_hal_dim_t d1 = (iree_hal_dim_t)(len ? len : 1);
		iree_status_t st;

		if (!ir_open(dst, err, sizeof err)) { free(staging); return ir_fail(SK_E_DEVICE, "%s", err), SK_E_DEVICE; }
		memset(&p, 0, sizeof p);
		p.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
		p.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | (dst->unified ? IREE_HAL_BUFFER_USAGE_MAPPING : 0);
		st = iree_hal_allocator_allocate_buffer(dst->alloc, p, len ? len : 1, &b);
		if (!iree_status_is_ok(st)) { char e2[360]; free(staging); return ir_fail(SK_E_OUT_OF_MEMORY, "IREE transfer to %s failed: %s", dst->name, ir_status_text(st, e2, sizeof e2)), SK_E_OUT_OF_MEMORY; }
		if (len && !ir_write(dst, b, 0, from, len, err, sizeof err)) { free(staging); iree_hal_buffer_release(b); return ir_fail(SK_E_DEVICE, "IREE transfer to %s failed: %s", dst->name, err), SK_E_DEVICE; }
		free(staging);
		st = iree_hal_buffer_view_create(b, 1, &d1, IREE_HAL_ELEMENT_TYPE_UINT_8, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(), &v);
		iree_hal_buffer_release(b);
		if (!iree_status_is_ok(st)) { iree_status_ignore(st); return ir_fail(SK_E_DEVICE, "IREE could not create a buffer view"), SK_E_DEVICE; }
		*out = wrap(dst, v, dt, t->ndim, t->shape, strides, (uint64_t)-lo, false);
		return *out ? SK_OK : SK_E_DEVICE;
	}
}

sk_status ir_copy(DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src)
{
	ir_dev *dd = ir_dev_of_tensor(dst), *sd = ir_dev_of_tensor(src);
	int dt = ir_dtype_of(src);
	size_t es = dt >= 0 ? ir_dt_size(dt) : 0, len;
	int64_t count;
	char err[400];
	uint8_t *tmp;

	if (!dd && !sd) return SK_E_UNSUPPORTED;
	if ((!dd && !ir_is_host(dst)) || (!sd && !ir_is_host(src))) return SK_E_UNSUPPORTED;
	if (ir_dtype_of(dst) != dt || dst->dl_tensor.ndim != src->dl_tensor.ndim) return ir_fail(SK_E_VALUE, "The copy needs tensors of the same dtype and shape"), SK_E_VALUE;
	for (int i = 0; i < src->dl_tensor.ndim; i++) if (dst->dl_tensor.shape[i] != src->dl_tensor.shape[i]) return ir_fail(SK_E_VALUE, "The copy needs tensors of the same shape"), SK_E_VALUE;
	if (!es && !ir_packed(dt)) return ir_fail(SK_E_TYPE, "The iree backend cannot copy dtype %s", ir_dt_name(dt)), SK_E_TYPE;
	ir_contiguous(src, &count);
	len = ir_bytes(dt, count);
	if (dd && !ir_contiguous(dst, &count)) return ir_fail(SK_E_VALUE, "A destination on an IREE device must be contiguous"), SK_E_VALUE;
	tmp = malloc(len ? len : 1);
	if (sd) {   /* the source's elements, contiguous, on the host */
		iree_hal_buffer_view_t *v = ir_view_of_device_tensor(sd, src, err, sizeof err);

		if (v && dd == sd) {   /* on one device: a device copy */
			iree_hal_buffer_view_t *dv = ir_view_of_device_tensor(dd, dst, err, sizeof err);
			if (dv && iree_hal_buffer_allocated_buffer(iree_hal_buffer_view_buffer(v)) == iree_hal_buffer_allocated_buffer(iree_hal_buffer_view_buffer(dv))
				&& iree_hal_buffer_byte_offset(iree_hal_buffer_view_buffer(v)) == iree_hal_buffer_byte_offset(iree_hal_buffer_view_buffer(dv))) {
				/* the same memory (a module that updated its input in place): nothing to copy */
				iree_hal_buffer_view_release(dv); iree_hal_buffer_view_release(v); free(tmp);
				return SK_OK;
			}
			if (dv && getenv("SKEIN_IREE_DEBUG2")) fprintf(stderr, "d2d src alloc %p off %llu dst alloc %p off %llu len %zu\n", (void *)iree_hal_buffer_allocated_buffer(iree_hal_buffer_view_buffer(v)), (unsigned long long)iree_hal_buffer_byte_offset(iree_hal_buffer_view_buffer(v)), (void *)iree_hal_buffer_allocated_buffer(iree_hal_buffer_view_buffer(dv)), (unsigned long long)iree_hal_buffer_byte_offset(iree_hal_buffer_view_buffer(dv)), len);
			iree_status_t st = dv ? iree_hal_device_transfer_d2d(dd->dev, iree_hal_buffer_view_buffer(v), 0, iree_hal_buffer_view_buffer(dv), 0, len, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()) : iree_ok_status();
			bool ok = dv && iree_status_is_ok(st);

			if (!ok && getenv("SKEIN_IREE_DEBUG")) { char b[400]; fprintf(stderr, "iree: device copy refused (%s), through host memory\n", dv ? ir_status_text(st, b, sizeof b) : err); st = iree_ok_status(); }   /* (ir_status_text frees it) */
			if (!ok) iree_status_ignore(st);
			if (dv) iree_hal_buffer_view_release(dv);
			if (ok) { iree_hal_buffer_view_release(v); free(tmp); return SK_OK; }   /* else (e.g. both are parts of one pool allocation and the driver refuses): through host memory */
		}
		if (!v || !ir_read(sd, iree_hal_buffer_view_buffer(v), 0, tmp, len, err, sizeof err)) { if (v) iree_hal_buffer_view_release(v); free(tmp); return ir_fail(SK_E_DEVICE, "%s", err), SK_E_DEVICE; }
		iree_hal_buffer_view_release(v);
	} else ir_gather(src, tmp);
	if (dd) {
		iree_hal_buffer_view_t *dv = ir_view_of_device_tensor(dd, dst, err, sizeof err);
		bool ok = dv && ir_write(dd, iree_hal_buffer_view_buffer(dv), 0, tmp, len, err, sizeof err);

		if (dv) iree_hal_buffer_view_release(dv);
		free(tmp);
		return ok ? SK_OK : (ir_fail(SK_E_DEVICE, "%s", err), SK_E_DEVICE);
	}
	strided_copy(&dst->dl_tensor, (uint8_t *)dst->dl_tensor.data + dst->dl_tensor.byte_offset, tmp, es, false);
	free(tmp);
	return SK_OK;
}
