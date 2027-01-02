// SPDX-License-Identifier: MIT OR Apache-2.0
/* Tensors at the boundary: ext-buffers Tensors as DLPack (captured, or borrowed for a call), DLPack results as Tensors, operands. */
#include <time.h>
#include "php_skein.h"
#include <dlfcn.h>
#include "zend_weakrefs.h"
#include "zend_exceptions.h"
#include "zend_interfaces.h"

#define PKEY(p) ((zend_ulong)(uintptr_t)(p))

/* ---- a Tensor as DLPack ---- */

void ps_too_many_dims(int ndim) { zend_value_error("Skein supports up to %d dimensions; reshape first (this tensor has %d)", SK_MAX_NDIM, ndim); }

static bool upload_host_copy(zend_object *buffer, const buffers_buffer_info *bi);

static bool fill_dlpack(zend_object *tensor, DLManagedTensorVersioned *m, int64_t *shape, int64_t *strides, buffers_tensor_info *ti_out, buffers_buffer_info *bi_out)
{
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	const buffers_dtype_desc *d;

	memset(&bi, 0, sizeof bi);   /* (the fields of API 4 stay false with API 3) */
	if (buffers_tensor_get_info(tensor, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) return false;
	if (ti.ndim > SK_MAX_NDIM) { ps_too_many_dims(ti.ndim); return false; }
	if (bi.host_accessible && buffers_buffer_ensure_ready(ti.buffer) == FAILURE) return false;
	if (!bi.host_accessible && bi.has_host_copy && bi.host_copy_dirty && !upload_host_copy(ti.buffer, &bi)) return false;   /* (PHP wrote it) */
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

/* (residency) the identity libskein counts a host tensor's runs by (sk_residency_forget): one number per Buffer object, the same as long as it lives and never
 * another Buffer's. Not the Tensor object (ext-buffers hands the same pooled object out for the next view) nor the memory's address (freed, handed out again).
 * The entry goes with its Buffer, and then libskein is told */
static HashTable res_ids;   /* weak: Buffer -> its number */
static bool res_ids_on;
static uint64_t res_next_id = 1;

static void res_id_gone(zval *z) { sk_residency_forget((uint64_t)Z_LVAL_P(z)); }

static uint64_t res_identity(zend_object *buffer)
{
	if (!res_ids_on) { zend_hash_init(&res_ids, 64, NULL, res_id_gone, 0); res_ids_on = true; }
	zval *z = zend_hash_index_find(&res_ids, zend_object_to_weakref_key(buffer));
	if (z) return (uint64_t)Z_LVAL_P(z);
	zval v;
	ZVAL_LONG(&v, (zend_long)res_next_id);
	if (!zend_weakrefs_hash_add(&res_ids, buffer, &v)) return 0;
	return res_next_id++;
}

bool ps_tensor_dlpack(zend_object *tensor, ps_dl *out)
{
	buffers_tensor_info ti;

	if (!fill_dlpack(tensor, &out->m, out->shape, out->strides, &ti, NULL)) return false;
	if (out->m.dl_tensor.device.device_type == kDLCPU) out->m.manager_ctx = (void *)(uintptr_t)res_identity(ti.buffer);   /* (no deleter: borrowed for the call) */
	return true;
}

/* (ternary round 9: Skein\Call) a buffer exported before, at base, made ready again as fill_dlpack() makes it: its pending work waited for, a
 * host copy PHP wrote uploaded. 1: ready; 0: its memory is elsewhere now (export it again); -1: after throwing */
int ps_buffer_ready(zend_object *buffer, const uint8_t *base)
{
	buffers_buffer_info bi;

	memset(&bi, 0, sizeof bi);
	if (buffers_buffer_get_info(buffer, &bi) == FAILURE) return -1;
	if (bi.base != base) return 0;
	if (bi.host_accessible && bi.pending && buffers_buffer_ensure_ready(buffer) == FAILURE) return -1;
	if (!bi.host_accessible && bi.has_host_copy && bi.host_copy_dirty && !upload_host_copy(buffer, &bi)) return -1;
	return 1;
}

/* a captured Tensor: the DLPack tensor holds the object; its deleter (run on this thread when the expression goes) releases it */
typedef struct {
	DLManagedTensorVersioned m;
	int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM];
	zend_object *tensor;
	zend_object *origin;   /* a snapshot: the Tensor it was copied from (held: PSG(snapshots) finds the snapshot by it while it lives) */
	sk_expr *leaf;         /* (not counted) */
} ps_captured;

static void captured_deleter(DLManagedTensorVersioned *m)
{
	ps_captured *c = (ps_captured *)m->manager_ctx;

	if (c->origin) {
		zval *z = PSG(snapshots_on) ? zend_hash_index_find(&PSG(snapshots), PKEY(c->origin)) : NULL;
		if (z && Z_PTR_P(z) == m) zend_hash_index_del(&PSG(snapshots), PKEY(c->origin));   /* (if it is still this one: the latest snapshot of the origin) */
		OBJ_RELEASE(c->origin);
	} else zend_hash_index_del(&PSG(leaves), PKEY(c->tensor));
	OBJ_RELEASE(c->tensor);
	free(c);
}

void ps_snapshots_rshutdown(void)
{
	ps_residency_rshutdown();
	PSG(snapshots_on) = false;
	zend_hash_destroy(&PSG(snapshots));
	ps_devbufs_rshutdown();
}

/* whether the numbers of tensor t are those of the snapshot leaf (the same dtype, shape and bytes; t C-contiguous, a dtype of whole bytes) */
static bool same_numbers(zend_object *t, sk_expr *leaf)
{
	sk_expr_info li;
	buffers_tensor_info ti, si;
	const buffers_dtype_desc *d;
	int64_t n = 1, acc = 1;

	sk_expr_get_info(leaf, &li);
	if (!li.tensor || li.tensor->deleter != captured_deleter) return false;
	if (buffers_tensor_get_info(t, &ti) == FAILURE) { zend_clear_exception(); return false; }
	if (buffers_tensor_get_info(((ps_captured *)li.tensor->manager_ctx)->tensor, &si) == FAILURE) { zend_clear_exception(); return false; }
	d = buffers_dtype_describe(ti.dtype);
	if (!d->size || ti.dtype != si.dtype || ti.ndim != si.ndim) return false;
	for (int i = ti.ndim - 1; i >= 0; i--) {
		if (ti.shape[i] != si.shape[i] || (ti.shape[i] > 1 && ti.strides[i] != acc)) return false;
		acc *= ti.shape[i];
		n *= ti.shape[i];
	}
	if (buffers_buffer_ensure_ready(ti.buffer) == FAILURE) { zend_clear_exception(); return false; }
	return !n || !memcmp(ti.data, si.data, (size_t)n * d->size);
}

static sk_expr *capture(zend_object *tensor, bool share);

/* A Tensor as an operand, or held by a Skein\Tensor: a snapshot (docs/design/semantics.md). Writable host memory is copied now, so a later write to
 * the Tensor does not change what is computed; read-only memory (ext-buffers' constants) and device memory are held as they are (one node for every
 * use of the same Tensor object). */
sk_expr *ps_tensor_leaf(zend_object *tensor)
{
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	zval copy;
	sk_expr *e;

	if (buffers_tensor_get_info(tensor, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) return NULL;
	/* held as it is: device memory, and read-only memory (ext-buffers' constants: a mapped file, fromString(..., false)); a copy: writable host memory */
	if (PSG(by_reference)) return capture(tensor, false);   /* (a snapshot would read every byte of it) */
	if (!bi.host_accessible || !bi.writable) return capture(tensor, true);
	if (PSG(snapshots_on)) {   /* its last snapshot, while the numbers have not changed: one leaf for $t * $t, and grad() with respect to $t finds it */
		zval *z = zend_hash_index_find(&PSG(snapshots), PKEY(tensor));
		sk_expr *hit = z ? ((ps_captured *)((DLManagedTensorVersioned *)Z_PTR_P(z))->manager_ctx)->leaf : NULL;
		if (hit && same_numbers(tensor, hit)) { sk_expr_retain(hit); return hit; }
	}
	zend_call_method_with_0_params(tensor, tensor->ce, NULL, "copy", &copy);
	if (EG(exception)) { zval_ptr_dtor(&copy); return NULL; }
	e = capture(Z_OBJ(copy), false);
	zval_ptr_dtor(&copy);
	if (e && PSG(snapshots_on)) {
		sk_expr_info li;
		sk_expr_get_info(e, &li);
		ps_captured *c = li.tensor->manager_ctx;
		GC_ADDREF(tensor);
		c->origin = tensor;
		c->leaf = e;
		zend_hash_index_update_ptr(&PSG(snapshots), PKEY(tensor), (void *)li.tensor);
	}
	return e;
}

/* the leaf of a Tensor, held by reference (share: one node per Tensor object) */
static sk_expr *capture(zend_object *tensor, bool share)
{
	zval *hit = share ? zend_hash_index_find(&PSG(leaves), PKEY(tensor)) : NULL;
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
	if (share) zend_hash_index_add_ptr(&PSG(leaves), PKEY(tensor), e);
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

/* ---- host copies of device results (ext-buffers C API 4) ----
 * A result on a device is a Buffer over its device memory. PHP code reads it through a host copy that ext-buffers keeps: ps_buffer_host_copy()
 * downloads it once (the backend converts what it holds in another form, so the download goes through the result's own DLPack tensor, which
 * devbufs finds by the buffer's base address). PHP writes go to the copy; fill_dlpack() uploads a written copy before the tensor is used. */
typedef struct {
	DLManagedTensorVersioned *m;   /* the result (released by the buffer's deleter) */
	uint8_t *base;                 /* the buffer's byte 0; element 0 of m is at base + view_off */
	int64_t view_off;
	size_t length;
	zend_object *buf;              /* the Buffer (its deleter frees this) */
	bool copied;                   /* PHP read it: it has had a host copy */
} ps_devbuf;

ps_buffers4_api ps_b4;
static struct { uint64_t downloads, download_bytes, uploads, upload_bytes; } host_counts;   /* (this process) */

ps_host_counts ps_host_counts_get(void)
{
	ps_host_counts c = { __atomic_load_n(&host_counts.downloads, __ATOMIC_RELAXED), __atomic_load_n(&host_counts.download_bytes, __ATOMIC_RELAXED),
		__atomic_load_n(&host_counts.uploads, __ATOMIC_RELAXED), __atomic_load_n(&host_counts.upload_bytes, __ATOMIC_RELAXED) };
	return c;
}

static void devbuf_deleter(void *ctx)
{
	ps_devbuf *d = ctx;
	zval *z = PSG(devbufs_on) ? zend_hash_index_find(&PSG(devbufs), PKEY(d->base)) : NULL;

	if (z && Z_PTR_P(z) == d) zend_hash_index_del(&PSG(devbufs), PKEY(d->base));
	if (d->copied && PSG(devcopies)) PSG(devcopies)--;
	if (d->m->deleter) d->m->deleter(d->m);
	free(d);
}

void ps_devbufs_rshutdown(void)
{
	PSG(devbufs_on) = false;
	zend_hash_destroy(&PSG(devbufs));
}

static ps_devbuf *devbuf_of(const buffers_buffer_info *bi)
{
	zval *z = PSG(devbufs_on) ? zend_hash_index_find(&PSG(devbufs), PKEY(bi->base)) : NULL;
	ps_devbuf *d = z ? Z_PTR_P(z) : NULL;

	return d && d->length == bi->length ? d : NULL;
}

/* element i (C order) of m in the buffer's bytes: its byte offset from base (dtypes of whole bytes) */
static int64_t devbuf_elem(const ps_devbuf *d, int64_t i, int64_t size)
{
	const DLTensor *t = &d->m->dl_tensor;
	int64_t off = d->view_off;

	for (int k = t->ndim - 1; k >= 0; k--) {
		int64_t n = t->shape[k] ? t->shape[k] : 1, j = i % n;
		i /= n;
		off += j * (t->strides ? t->strides[k] : 0) * size;
	}
	return off;
}

/* whether m's elements fill the buffer from byte 0 in C order (then the host copy is the host tensor's bytes) */
static bool devbuf_dense(const ps_devbuf *d)
{
	const DLTensor *t = &d->m->dl_tensor;
	int64_t acc = 1;

	if (d->view_off) return false;
	if (!t->strides) return true;
	for (int k = t->ndim - 1; k >= 0; k--) {
		if (t->shape[k] > 1 && t->strides[k] != acc) return false;
		acc *= t->shape[k] ? t->shape[k] : 1;
	}
	return true;
}

static int64_t numel_of(const DLTensor *t) { int64_t n = 1; for (int k = 0; k < t->ndim; k++) n *= t->shape[k]; return n; }

/* the buffer holds m's bytes in the layout of the strides st (a backend's host copy, the packed dtypes' rows starting on a byte): copied as they are */
static bool devbuf_laid_as(const ps_devbuf *d, const int64_t *st)
{
	const DLTensor *t = &d->m->dl_tensor;

	if (d->view_off || !t->strides || !st) return false;
	for (int k = 0; k < t->ndim; k++) if (t->shape[k] > 1 && t->strides[k] != st[k]) return false;
	return true;
}

zend_result ps_buffer_host_copy(zend_object *buffer, void **data, void (**dtor)(void *))
{
	buffers_buffer_info bi;
	ps_devbuf *d;
	DLManagedTensorVersioned *h = NULL;

	memset(&bi, 0, sizeof bi);
	if (buffers_buffer_get_info(buffer, &bi) == FAILURE) return FAILURE;
	if (!(d = devbuf_of(&bi))) {
		zend_throw_error(NULL, "Cannot read this buffer from PHP: its memory is on a device and Skein does not know the result it holds; transfer it with Tensor::to() first");
		return FAILURE;
	}
	if (!bi.length) { *data = NULL; *dtor = NULL; return SUCCESS; }
	if (ps_waiter() && EG(active_fiber) && !ps_wait_tensor(d->m)) return FAILURE;   /* (a deferred run that writes it: in a fiber, the fiber waits through the readable-suspend closure; elsewhere the copy below waits for it on this thread, which keeps its core: a sleep on the waiter's pipe made the host code after it run 2.6x slower) */
	if (!(d = devbuf_of(&bi))) { zend_throw_error(NULL, "The buffer was freed while its host copy was made"); return FAILURE; }
	if (sk_transfer(ps_ctx(), d->m, "cpu", &h) != SK_OK) { ps_throw(); return FAILURE; }
	const DLTensor *ht = &h->dl_tensor;
	const uint8_t *src = (const uint8_t *)ht->data + ht->byte_offset;
	int64_t n = numel_of(ht), size = (ht->dtype.bits * ht->dtype.lanes) / 8;
	uint8_t *mem = calloc(1, bi.length);
	if (!mem) { if (h->deleter) h->deleter(h); zend_throw_error(NULL, "Out of memory for the host copy of a device result (%zu bytes)", bi.length); return FAILURE; }
	if (devbuf_laid_as(d, ht->strides)) memcpy(mem, src, bi.length);   /* (0.1.0-beta2: as the backend lays it out: Int4 rows padded to a byte) */
	else if (devbuf_dense(d)) memcpy(mem, src, (size_t)((n * ht->dtype.bits * ht->dtype.lanes + 7) / 8) < bi.length ? (size_t)((n * ht->dtype.bits * ht->dtype.lanes + 7) / 8) : bi.length);
	else if (size > 0 && (ht->dtype.bits % 8) == 0) for (int64_t i = 0; i < n; i++) memcpy(mem + devbuf_elem(d, i, size), src + i * size, (size_t)size);   /* (the host tensor is C-contiguous) */
	else { free(mem); if (h->deleter) h->deleter(h); zend_throw_error(NULL, "A strided device result of a packed dtype cannot be read from PHP; transfer it with Tensor::to() first"); return FAILURE; }
	if (h->deleter) h->deleter(h);
	__atomic_add_fetch(&host_counts.downloads, 1, __ATOMIC_RELAXED);
	__atomic_add_fetch(&host_counts.download_bytes, bi.length, __ATOMIC_RELAXED);
	if (!d->copied) { d->copied = true; PSG(devcopies)++; }
	*data = mem;
	*dtor = free;
	return SUCCESS;
}

/* a written host copy into the device memory (through the result's DLPack tensor), then marked uploaded; false after throwing */
static bool upload_host_copy(zend_object *buffer, const buffers_buffer_info *bi)
{
	ps_devbuf *d = devbuf_of(bi);
	const DLTensor *t;
	int64_t n, size;
	struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM]; } h;
	uint8_t *tmp = NULL;

	if (!d) { zend_throw_error(NULL, "This buffer's memory is on a device and Skein does not know the result it holds: its PHP writes cannot be uploaded"); return false; }
	t = &d->m->dl_tensor;
	n = numel_of(t);
	size = (t->dtype.bits * t->dtype.lanes) / 8;
	memset(&h, 0, sizeof h);
	h.m.version.major = DLPACK_MAJOR_VERSION;
	h.m.version.minor = DLPACK_MINOR_VERSION;
	h.m.dl_tensor.device.device_type = kDLCPU;
	h.m.dl_tensor.dtype = t->dtype;
	h.m.dl_tensor.ndim = t->ndim;
	for (int k = 0; k < t->ndim; k++) h.shape[k] = t->shape[k];
	h.m.dl_tensor.shape = h.shape;
	if (devbuf_dense(d)) h.m.dl_tensor.data = bi->host_copy;
	else if (!d->view_off && t->strides && (t->dtype.bits % 8) != 0) { h.m.dl_tensor.data = bi->host_copy; h.m.dl_tensor.strides = t->strides; }   /* (packed rows on a byte: the same layout) */
	else if (size > 0 && (t->dtype.bits % 8) == 0) {
		tmp = emalloc(n > 0 ? (size_t)(n * size) : 1);
		for (int64_t i = 0; i < n; i++) memcpy(tmp + i * size, bi->host_copy + devbuf_elem(d, i, size), (size_t)size);
		h.m.dl_tensor.data = tmp;
	} else { zend_throw_error(NULL, "PHP writes to a strided device result of a packed dtype cannot be uploaded"); return false; }
	sk_status st = sk_copy(ps_ctx(), d->m, &h.m);
	if (tmp) efree(tmp);
	if (st != SK_OK) { ps_throw(); return false; }
	ps_b4.uploaded(buffer);
	__atomic_add_fetch(&host_counts.uploads, 1, __ATOMIC_RELAXED);
	__atomic_add_fetch(&host_counts.upload_bytes, bi->length, __ATOMIC_RELAXED);
	return true;
}

bool ps_upload_dirty(void)
{
	ps_devbuf *d;

	if (!PSG(devcopies) || !PSG(devbufs_on) || !ps_b4.uploaded) return true;
	ZEND_HASH_FOREACH_PTR(&PSG(devbufs), d) {
		buffers_buffer_info bi;

		if (!d->copied || !d->buf) continue;
		memset(&bi, 0, sizeof bi);
		if (buffers_buffer_get_info(d->buf, &bi) == FAILURE) return false;
		if (bi.has_host_copy && bi.host_copy_dirty && !upload_host_copy(d->buf, &bi)) return false;
	} ZEND_HASH_FOREACH_END();
	return true;
}

void ps_tensor_written(zend_object *tensor)
{
	buffers_tensor_info ti;

	if (!ps_b4.invalidate) return;
	if (buffers_tensor_get_info(tensor, &ti) == FAILURE) { zend_clear_exception(); return; }
	ps_b4.invalidate(ti.buffer);
}

/* (residency) libskein found this host Tensor read or written by a plan on a device in run after run (sk_residency_take; it counts them by the identity
 * ps_tensor_dlpack() gave the tensor, one per Buffer object, so a new tensor at a freed one's address is a new one): its memory becomes the device's (the
 * object stays, its buffer is the device's; PHP reads go through the buffer's host copy). Not a Tensor an expression captured (its plan may read the host
 * memory where it is), not one whose buffer anything else holds (buffers_tensor_rehome() says so), and nothing if the device has no room or no class here:
 * it stays where it is */
extern zend_object *(*ps_device_object)(const DLDevice *d);
static HashTable res_declined;   /* how often an operator took each Tensor back from the device, weakly */
static bool res_declined_on;
static HashTable res_promoted;   /* the Tensors made resident, weakly (by the engine's weak references: gone with the object) */
static bool res_promoted_on;

void ps_residency_rshutdown(void)
{
	if (res_promoted_on) {
		zval *z;
		zend_hash_internal_pointer_reset(&res_promoted);
		while ((z = zend_hash_get_current_data(&res_promoted))) { zend_weakrefs_hash_del(&res_promoted, Z_PTR_P(z)); zend_hash_internal_pointer_reset(&res_promoted); }
		zend_hash_destroy(&res_promoted);
		res_promoted_on = false;
	}
	if (res_declined_on) {
		zval *z;
		zend_hash_internal_pointer_reset(&res_declined);
		while ((z = zend_hash_get_current_data(&res_declined))) { zend_weakrefs_hash_del(&res_declined, ((zend_object **)Z_PTR_P(z))[0]); zend_hash_internal_pointer_reset(&res_declined); }
		zend_hash_destroy(&res_declined);
		res_declined_on = false;
	}
	if (res_ids_on) {
		zend_ulong k;
		zend_hash_internal_pointer_reset(&res_ids);
		while (zend_hash_get_current_key(&res_ids, NULL, &k) == HASH_KEY_IS_LONG) { zend_weakrefs_hash_del(&res_ids, zend_weakref_key_to_object(k)); zend_hash_internal_pointer_reset(&res_ids); }
		zend_hash_destroy(&res_ids);
		res_ids_on = false;
	}
}

/* libskein offers a tensor it has seen run after run (by the identity this binding gave it): its device copy is made. NULL: not now (held, captured by an
 * expression, no device, the copy threw) */
static zend_object *res_prepare(zend_object *tensor, const sk_residency *res)
{
	zend_object *dev_obj, *there;

	if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: offered %p (#%u, refs %u), %" PRIu64 " bytes, room %" PRIu64 "\n", (void *)tensor, tensor->handle, GC_REFCOUNT(tensor), res->bytes, res->room);
	if (zend_hash_index_find(&PSG(leaves), PKEY(tensor)) || (PSG(snapshots_on) && zend_hash_index_find(&PSG(snapshots), PKEY(tensor)))) {
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: not made resident: an expression captured it\n");
		return NULL;
	}
	if (!ps_device_object || !(dev_obj = ps_device_object(&res->device))) { if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: no device object for %d:%d\n", (int)res->device.device_type, (int)res->device.device_id); return NULL; }
	if (res->token) sk_residency_prepare(res->token);   /* (the stages' copies of it go first: the device copy then takes their memory) */
	there = buffers_tensor_to(tensor, dev_obj);
	OBJ_RELEASE(dev_obj);
	if (!there) { if (getenv("SKEIN_PLACE_DEBUG") && EG(exception)) fprintf(stderr, "residency: the copy threw\n"); zend_clear_exception(); return NULL; }
	return there;
}

static zend_result (*ps_show_as)(zend_object *buffer, zend_object *device);   /* (ext-buffers API 6; NULL: the Tensor reports the device it is on) */

/* the Device object the Tensor's buffer reports (a new reference), or NULL */
static zend_object *res_shown_device(zend_object *tensor)
{
	buffers_tensor_info ti;
	zval rv, *d;

	if (!ps_show_as || buffers_tensor_get_info(tensor, &ti) == FAILURE) { zend_clear_exception(); return NULL; }
	d = zend_read_property(ti.buffer->ce, ti.buffer, "device", sizeof("device") - 1, 1, &rv);
	if (EG(exception) || Z_TYPE_P(d) != IS_OBJECT) { zend_clear_exception(); return NULL; }
	GC_ADDREF(Z_OBJ_P(d));
	return Z_OBJ_P(d);
}

/* the tensor takes the device copy as its memory; the project counts it on that device until the storage is freed, whoever frees it */
static bool res_commit(zend_object *tensor, zend_object *there, const sk_residency *res)
{
	zend_object *shown = res_shown_device(tensor);   /* (the device its owner put it on: PHP keeps being told it) */
	if (buffers_tensor_rehome(tensor, there) != SUCCESS) {
		if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: not made resident: its buffer is held elsewhere or it is not the whole of it\n");
		zend_clear_exception();
		if (shown) OBJ_RELEASE(shown);
		return false;
	}
	buffers_tensor_info ti;
	if (buffers_tensor_get_info(tensor, &ti) == FAILURE) { zend_clear_exception(); if (shown) OBJ_RELEASE(shown); return true; }   /* (rehomed: its old buffer is gone) */
	if (shown) {
		if (ps_show_as(ti.buffer, shown) != SUCCESS) zend_clear_exception();
		OBJ_RELEASE(shown);
	}
	void *charge = sk_residency_charge(res->token, ti.data);
	if (!res_promoted_on) { zend_hash_init(&res_promoted, 8, NULL, NULL, 0); res_promoted_on = true; }
	zend_weakrefs_hash_add_ptr(&res_promoted, tensor, tensor);   /* (every tensor made resident, charged to a budget or not: an operator asks for it back) */
	if (charge && buffers_buffer_on_release(ti.buffer, sk_residency_release, charge) == FAILURE) {
		zend_clear_exception();
		sk_residency_release(charge);
	}
	return true;
}

/* (residency) libskein found these host Tensors read or written by a plan on a device in run after run: made resident on it where the project's budget has
 * room, as a model's weights live on the device and not in the host's memory. What they cost is memory, not time: a host tensor a plan reads in every run
 * is crossed in every run, and a copy that stays is crossed once. (A timing rule, the crossing against the run's own time, flipped with the card's load: a
 * run another process slowed made the same weights stay on the host.) Where the budget cannot hold them all, the biggest crossing per run (bytes times
 * directions) goes first. One that does not fit is offered again after 2, 4, 8 ... runs (libskein backs it off) */
size_t ps_tensors_promote(zend_object **os, const sk_residency *ds, size_t n)
{
	size_t *order = emalloc(n * sizeof *order);
	zend_object **there = ecalloc(n, sizeof *there);
	uint64_t taken = 0;
	size_t m = 0, made = 0;

	for (size_t q = 0; q < n; q++) if (ds[q].device.device_type) order[m++] = q;
	for (size_t i = 1; i < m; i++) {   /* (insertion sort: a few hundred at most, mostly in order) */
		size_t v = order[i];
		size_t k = i;
		while (k > 0 && ds[order[k - 1]].bytes * (uint64_t)ds[order[k - 1]].directions < ds[v].bytes * (uint64_t)ds[v].directions) { order[k] = order[k - 1]; k--; }
		order[k] = v;
	}
	for (size_t i = 0; i < m; i++) {
		const size_t q = order[i];
		if (ds[q].room != UINT64_MAX && (ds[q].bytes > ds[q].room || taken > ds[q].room - ds[q].bytes)) {
			if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: %" PRIu64 " bytes: no room (%" PRIu64 ", %" PRIu64 " taken by the others): stays on the host\n", ds[q].bytes, ds[q].room, taken);
			continue;
		}
		if ((there[q] = res_prepare(os[q], &ds[q]))) {
			taken += ds[q].bytes;
			made += res_commit(os[q], there[q], &ds[q]);
			OBJ_RELEASE(there[q]);
		}
	}
	efree(there);
	efree(order);
	return made;
}

typedef struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM]; sk_expr *e; } leaf_view;

static void leaf_view_deleter(DLManagedTensorVersioned *m)
{
	leaf_view *v = (leaf_view *)m->manager_ctx;

	sk_expr_release(v->e);
	free(v);
}

/* t itself if it is read-only, else a read-only view of it (new reference; NULL after throwing) */
static zend_object *read_only(zend_object *t)
{
	buffers_tensor_info ti;
	zval ro;
	zend_object *v;

	if (buffers_tensor_get_info(t, &ti) == FAILURE) { OBJ_RELEASE(t); return NULL; }
	if (!ti.writable) return t;
	zend_call_method_with_0_params(ti.buffer, ti.buffer->ce, NULL, "readonly", &ro);
	if (EG(exception)) { zval_ptr_dtor(&ro); OBJ_RELEASE(t); return NULL; }
	v = buffers_tensor_create(Z_OBJ(ro), ti.dtype, ti.ndim, ti.shape, ti.ndim ? ti.strides : NULL, ti.byte_offset);
	zval_ptr_dtor(&ro);
	OBJ_RELEASE(t);
	return v;
}

/* the numbers of a Skein\Tensor: a read-only Tensor (new reference; NULL after throwing) */
zend_object *ps_leaf_tensor_read_only(sk_expr *leaf) { return read_only(ps_leaf_tensor(leaf)); }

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
	int64_t lo = 0, hi = 0, shape[SK_MAX_NDIM], strides[SK_MAX_NDIM], acc = 1;
	size_t length;
	uint8_t *base;
	zend_object *buf, *view, *dev = NULL;
	bool empty = false;

	(void)backend;
	if (dt < 0 || t->dtype.lanes != 1 || t->ndim > SK_MAX_NDIM) {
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
	if (dev && ps_b4.register_host_access) {   /* (API 4) PHP reads it through a host copy; the memory is found again by its base address */
		ps_devbuf *db = malloc(sizeof *db);
		if (!db) { OBJ_RELEASE(dev); if (m->deleter) m->deleter(m); zend_throw_error(NULL, "Out of memory"); return NULL; }
		*db = (ps_devbuf){ m, base, -lo, length, NULL, false };
		ps_b4.register_host_access(dev->ce, ps_buffer_host_copy);   /* (the device classes ps_device_object makes: once per class, later calls fail) */
		buf = buffers_buffer_create_foreign(base, length, !(m->flags & DLPACK_FLAG_BITMASK_READ_ONLY), dev, devbuf_deleter, db);
		if (buf) db->buf = buf;
		if (buf && PSG(devbufs_on) && !zend_hash_index_exists(&PSG(devbufs), PKEY(base))) zend_hash_index_add_ptr(&PSG(devbufs), PKEY(base), db);
	} else buf = buffers_buffer_create_foreign(base, length, !(m->flags & DLPACK_FLAG_BITMASK_READ_ONLY), dev, dlpack_buffer_deleter, m);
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
		if (instanceof_function(Z_OBJCE_P(arg), buffers_get_class(BUFFERS_CE_TENSOR_AGGREGATE))) {
			out->e = ps_aggregate_leaf(Z_OBJ_P(arg));
			return out->e != NULL;
		}
		break;
	case IS_ARRAY:
		if (argno >= 0) { zend_type_error("a PHP array is not a tensor; use Tensor::fromArray()"); return false; }
		break;
	default: break;
	}
	if (argno > 0) zend_argument_type_error(argno, "must be of type Buffers\\TensorAggregate|int|float|bool, %s given", zend_zval_type_name(arg));
	return false;
}

void ps_operand_release(ps_operand *o)
{
	if (o->e) sk_expr_release(o->e);
	o->e = NULL;
}

sk_operand ps_operand_value(const ps_operand *o)
{
	sk_operand v;

	memset(&v, 0, sizeof v);
	switch (o->kind) {
	case 1: v.kind = SK_OPERAND_BOOL; v.u.b = o->i != 0; break;
	case 2: v.kind = SK_OPERAND_INT; v.u.i = o->i; break;
	case 3: v.kind = SK_OPERAND_FLOAT; v.u.f = o->d; break;
	default: v.kind = SK_OPERAND_EXPR; v.u.expr = o->e; break;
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
		if (ti.ndim > SK_MAX_NDIM) return false;
		*dtype = ti.dtype;
		*ndim = ti.ndim;
		for (int i = 0; i < ti.ndim && dims; i++) dims[i] = ti.shape[i];
		return true;
	}
	return false;
}

/* (residency) a compile ran out of device memory and libskein asked for promoted tensors back (sk_residency_giveback): each goes back to host memory, on this
 * thread. True if any was asked for: the run that failed is worth making again */
/* how often an operator took each Tensor back from the device (weakly: gone with the object); the count of this time, after it is added */
typedef struct { zend_object *obj; int times; } res_decl;
static void res_decl_dtor(zval *z) { efree(Z_PTR_P(z)); }
static int res_decline_count(zend_object *t)
{
	zval *z;
	res_decl *d = NULL;

	if (!res_declined_on) { zend_hash_init(&res_declined, 8, NULL, res_decl_dtor, 0); res_declined_on = true; }
	ZEND_HASH_FOREACH_VAL(&res_declined, z) { if (((res_decl *)Z_PTR_P(z))->obj == t) { d = Z_PTR_P(z); break; } } ZEND_HASH_FOREACH_END();
	if (!d) {
		d = emalloc(sizeof *d);
		d->obj = t;
		d->times = 0;
		zend_weakrefs_hash_add_ptr(&res_declined, t, d);
	}
	return ++d->times;
}

/* (ext-buffers API 6) PHP code asks for an operation only host memory can do (an operator) of a Tensor libskein made resident: it goes back to the host here, and
 * the operation goes on there, as for any host Tensor. True if it came back */
static bool ps_host_demand(zend_object *t)
{
	if (!res_promoted_on) return false;
	bool mine = false;
	zval *z;
	ZEND_HASH_FOREACH_VAL(&res_promoted, z) { if (Z_PTR_P(z) == t) { mine = true; break; } } ZEND_HASH_FOREACH_END();
	if (!mine) return false;
	zend_object *host = buffers_tensor_to(t, buffers_cpu_device());
	if (!host) { zend_clear_exception(); return false; }
	const bool ok = buffers_tensor_rehome(t, host) == SUCCESS;
	OBJ_RELEASE(host);
	if (!ok) { zend_clear_exception(); return false; }
	zend_weakrefs_hash_del(&res_promoted, t);
	{   /* (plans and operators in turn on one tensor: not copied both ways at every step: it is offered again after 2, 4, 8 ... runs) */
		ps_dl dl;
		const int times = res_decline_count(t);
		if (ps_tensor_dlpack(t, &dl)) sk_residency_declined(&dl.m, times);
		else zend_clear_exception();
	}
	if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: given back to the host: an operator asked for host memory\n");
	return true;
}

/* Skein\resident(): whether libskein made the Tensor resident on a device */
PHP_FUNCTION(Skein_resident)
{
	zend_object *t;
	zval *z;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR))
	ZEND_PARSE_PARAMETERS_END();
	if (res_promoted_on) ZEND_HASH_FOREACH_VAL(&res_promoted, z) { if (Z_PTR_P(z) == t) RETURN_TRUE; } ZEND_HASH_FOREACH_END();
	RETURN_FALSE;
}

void ps_residency_register(void)
{
	void (*set)(bool (*)(zend_object *)) = (void (*)(bool (*)(zend_object *)))dlsym(RTLD_DEFAULT, "buffers_set_host_demand");
	if (set) set(ps_host_demand);
	ps_show_as = (zend_result (*)(zend_object *, zend_object *))dlsym(RTLD_DEFAULT, "buffers_buffer_show_as");
}

bool ps_residency_giveback(void)
{
	const void *keys[64];
	size_t n = sk_residency_giveback(keys, 64);
	zend_object *back[64];
	size_t nb = 0;
	zval *z;

	if (!n || !res_promoted_on) return false;
	ZEND_HASH_FOREACH_VAL(&res_promoted, z) {
		zend_object *t = Z_PTR_P(z);
		buffers_tensor_info ti;
		if (nb >= 64) break;
		if (buffers_tensor_get_info(t, &ti) == FAILURE) { zend_clear_exception(); continue; }
		for (size_t i = 0; i < n; i++) if ((const void *)ti.data == keys[i]) { back[nb++] = t; break; }
	} ZEND_HASH_FOREACH_END();
	for (size_t i = 0; i < nb; i++) {
		zend_object *host = buffers_tensor_to(back[i], buffers_cpu_device());
		if (!host) { zend_clear_exception(); continue; }
		(void)buffers_tensor_rehome(back[i], host);
		OBJ_RELEASE(host);
		zend_weakrefs_hash_del(&res_promoted, back[i]);
	}
	return nb > 0;
}
