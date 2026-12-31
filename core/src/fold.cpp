// SPDX-License-Identifier: MIT OR Apache-2.0
/* (ternary round 5) Parameter and constant folding.
 *
 * A part of a program whose values come only from read-only captured tensors (weights) and constants (CONSTANT, FULL, ARANGE) is the same at
 * every run. bound_folded() computes each such part once and puts its value in the program as a captured tensor of its own, a derived weight:
 * placement, compile and run then see an ordinary weight (the memory estimate counts it as one, a backend uploads it once), and the part no
 * longer runs at every step (an index table made by arange, a weight reordered by a take: Qwen3.5's tiled value heads).
 *
 * What folds: the largest such part below a step that reads a value of the run (an input), when it has a real operation (not only reshapes,
 * permutations, broadcasts, slices and casts of a weight or of a FULL or ARANGE, which the backends read as they are: a block-quantised weight
 * under a cast is what a product reads; ggml fuses a rope with its iota positions and proves integer ranges from an arange's literals), reads a weight or makes a table (FULL, ARANGE), and its result is no larger than the weights it reads (or 1 MiB for a table
 * made from nothing). Else the largest parts below it that are. Products (MATMUL) and the named operations stay: their precision is the
 * policy's and the device's. A captured tensor that may change between runs (writable) or that is not in host memory is not a constant here.
 *
 * Where it is computed: on the host, by the reference backend (the definition of every operation), one part at a time, from the weights as
 * they are mapped. That is deterministic (the same bits on every machine: a skein-node computes the same value from its own copy of the file)
 * and needs no device memory beyond the result; the parts are copies and index arithmetic, where the host is not slower than an upload of
 * the inputs would be (runs/ternary/round5.md has the measurements). A value is computed once per process for the same part and the same
 * weights (the key: the part's structure, its constants and the identity of the tensors it reads), however many graphs hold it.
 *
 * A folded tensor keeps its recipe (sk_fold_recipe): the part's program over the original weights. A skein-node gets the recipe instead of
 * the bytes and computes the tensor from its own files (sk_program_evaluate): nothing derived crosses the link, no cache files are needed.
 *
 * SKEIN_NO_FOLD=1 turns folding off. */
#include "core.h"
#include "graph.h"
#include "dtype.h"
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef __APPLE__
#define st_mtim st_mtimespec   /* (macOS names the modification time so) */
#endif
#include <unistd.h>

namespace sk {

namespace {

struct Folded {
	DLManagedTensorVersioned *t = nullptr;   /* the value (owned) */
	std::unique_ptr<Bound> recipe;           /* the part it was computed from (its program's params, paths, offsets and scalars set) */
	std::vector<sk_scalar> scalars;
	std::string key;
	~Folded();
};

std::mutex fold_mu;
std::unordered_map<std::string, std::weak_ptr<Folded>> by_key;
std::unordered_map<const void *, Folded *> by_data;
std::atomic<uint64_t> evaluations{0}, evaluated_bytes{0}, loads{0}, sweeps{0};

Folded::~Folded()
{
	{
		std::lock_guard<std::mutex> l(fold_mu);
		auto it = by_key.find(key);
		if (it != by_key.end() && it->second.expired()) by_key.erase(it);
		auto d = by_data.find(t ? t->dl_tensor.data : nullptr);
		if (d != by_data.end() && d->second == this) by_data.erase(d);
	}
	if (t && t->deleter) t->deleter(t);
}

bool no_fold() { static const bool off = getenv("SKEIN_NO_FOLD") && strcmp(getenv("SKEIN_NO_FOLD"), "0"); return off; }
bool fold_debug() { static const bool on = getenv("SKEIN_FOLD_DEBUG") != nullptr; return on; }

bool trivial(int op)   /* what a backend reads a weight through as it is */
{
	switch (op) {
	case SKOP_RESHAPE: case SKOP_PERMUTE_DIMS: case SKOP_BROADCAST_TO: case SKOP_SLICE: case SKOP_CAST: case SKOP_BITCAST: case SKOP_CONTIGUOUS:
	case SKOP_DIM: case SKOP_SHAPE_OF: case SKOP_CONSTANT:
		return true;
	}
	return false;
}

bool foldable_op(int op)
{
	return op < SKOP_FIRST_NAMED && op != SKOP_EXTERNAL && op != SKOP_RESULT && op != SKOP_INPUT && op != SKOP_MATMUL;
}

uint64_t step_bytes(const sk_step &s)
{
	int64_t n = 1;
	for (int a = 0; a < s.ndim; a++) n *= s.dims[a];
	return s.dtype >= 0 ? bytes_of(s.dtype, n) : 0;
}

void identity(std::string &k, const DLManagedTensorVersioned *m)
{
	const DLTensor &t = m->dl_tensor;
	uintptr_t p = (uintptr_t)t.data;
	k.append((const char *)&p, sizeof p);
	k.append((const char *)&t.byte_offset, sizeof t.byte_offset);
	k.append((const char *)&t.dtype, sizeof t.dtype);
	k.append((const char *)&t.ndim, sizeof t.ndim);
	if (t.ndim > 0) {
		k.append((const char *)t.shape, sizeof(int64_t) * t.ndim);
		if (t.strides) k.append((const char *)t.strides, sizeof(int64_t) * t.ndim);
	}
}

uint64_t tbytes(const DLManagedTensorVersioned *m)
{
	Type t;
	if (!m || !type_of_tensor(m, &t) || t.dtype < 0) return 0;
	int64_t n = 1;
	for (int a = 0; a < t.ndim; a++) n *= t.dims[a];
	return bytes_of(t.dtype, n);
}

void folded_release(void *p) { delete (std::shared_ptr<Folded> *)p; }

/* ---- the parts that only move data: reshapes, takes, permutations and casts of weights, on their bytes ----
 * The reference backend computes every element in a wide type (8 bytes each): a take of a 63 MB weight of 4-bit values took it 5.4 s and 1 GB
 * (Qwen3.8-27B's reorder, 48 layers: minutes). These parts are copies: done here on the bytes, the same bits (a take and a permutation copy
 * values; a cast converts each value with dtype.cpp's convert(), as the reference backend writes its results). Anything else: the reference. */
struct Host { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM]; std::vector<uint8_t> mem; };
void host_deleter(DLManagedTensorVersioned *m) { delete (Host *)m->manager_ctx; }

struct BV { std::shared_ptr<std::vector<uint8_t>> own; const uint8_t *data = nullptr; int dt = -1, nd = 0; int64_t sh[SK_MAX_NDIM]; int64_t n() const { int64_t k = 1; for (int a = 0; a < nd; a++) k *= sh[a]; return k; } };

bool row_major(const DLTensor &t)
{
	if (!t.strides) return true;
	int64_t acc = 1;
	for (int a = t.ndim - 1; a >= 0; a--) { if (t.shape[a] > 1 && t.strides[a] != acc) return false; acc *= t.shape[a]; }
	return true;
}

DLManagedTensorVersioned *evaluate_moves(const sk_program *p, const DLManagedTensorVersioned *const *params)
{
	std::vector<BV> v(p->nsteps);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &s = p->steps[i];
		BV &r = v[i];
		r.dt = s.dtype; r.nd = s.ndim;
		if (s.ndim < 0 || s.ndim > SK_MAX_NDIM || s.dtype < 0) return nullptr;
		for (int a = 0; a < s.ndim; a++) { if (s.dims[a] < 0) return nullptr; r.sh[a] = s.dims[a]; }
		if (s.kind == SK_STEP_PARAM) {
			const DLManagedTensorVersioned *t = params[s.index];
			Type ty;
			if (!t || !device_is_host(t->dl_tensor.device) || !row_major(t->dl_tensor) || !type_of_tensor(t, &ty) || ty.dtype != s.dtype) return nullptr;
			r.data = (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset;
			continue;
		}
		if (s.kind != SK_STEP_OP) return nullptr;
		const BV &x = v[s.noperands ? s.operands[0] : 0];
		const DTypeDesc &d = desc(s.dtype);
		switch (s.op) {
		case SKOP_RESHAPE: case SKOP_CONTIGUOUS:
			if (x.dt != s.dtype) return nullptr;
			r.data = x.data; r.own = x.own;
			break;
		case SKOP_TAKE: {
			const BV &ix = v[s.operands[1]];
			if (x.dt != s.dtype || (ix.dt != SK_INT64 && ix.dt != SK_INT32)) return nullptr;
			int ax = (int)(s.iv[0] < 0 ? s.iv[0] + x.nd : s.iv[0]);
			if (ax < 0 || ax >= x.nd) return nullptr;
			int64_t outer = 1, inner = 1, dim = x.sh[ax], nix = ix.n();
			for (int a = 0; a < ax; a++) outer *= x.sh[a];
			for (int a = ax + 1; a < x.nd; a++) inner *= x.sh[a];
			if (d.block || (!d.size && (inner * d.bits) % 8)) return nullptr;   /* (rows of whole bytes) */
			uint64_t row = bytes_of(s.dtype, inner);
			r.own = std::make_shared<std::vector<uint8_t>>((size_t)(outer * nix * row));
			for (int64_t o = 0; o < outer; o++)
				for (int64_t t = 0; t < nix; t++) {
					int64_t k = ix.dt == SK_INT64 ? ((const int64_t *)ix.data)[t] : ((const int32_t *)ix.data)[t];
					if (k < 0) k += dim;
					if (k < 0 || k >= dim) return nullptr;   /* (the reference says why) */
					memcpy(r.own->data() + (o * nix + t) * row, x.data + (o * dim + k) * row, row);
				}
			r.data = r.own->data();
			break;
		}
		case SKOP_PERMUTE_DIMS: {
			if (x.dt != s.dtype || !d.size || (int)s.niv != x.nd) return nullptr;
			int64_t xs[SK_MAX_NDIM], idx[SK_MAX_NDIM] = {0}, acc = 1, n = r.n();
			for (int a = x.nd - 1; a >= 0; a--) { xs[a] = acc; acc *= x.sh[a]; }
			r.own = std::make_shared<std::vector<uint8_t>>((size_t)(n * d.size));
			for (int64_t e = 0; e < n; e++) {
				int64_t off = 0;
				for (int a = 0; a < r.nd; a++) off += idx[a] * xs[s.iv[a]];
				memcpy(r.own->data() + e * d.size, x.data + off * d.size, d.size);
				for (int a = r.nd - 1; a >= 0 && ++idx[a] == r.sh[a]; a--) idx[a] = 0;
			}
			r.data = r.own->data();
			break;
		}
		case SKOP_CAST: {
			if (d.block || desc(x.dt).block || is_complex(x.dt) || is_complex(s.dtype)) return nullptr;
			r.own = std::make_shared<std::vector<uint8_t>>((size_t)bytes_of(s.dtype, r.n()) + 1);
			convert(x.dt, x.data, 1, s.dtype, r.own->data(), 1, r.n());
			r.data = r.own->data();
			break;
		}
		default:
			return nullptr;
		}
	}
	const BV &o = v[p->outputs[0]];
	Host *h = new Host;
	size_t nb = (size_t)bytes_of(o.dt, o.n());
	h->mem.assign(o.data, o.data + nb);
	memset(&h->m, 0, sizeof h->m);
	h->m.version = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
	h->m.manager_ctx = h;
	h->m.deleter = host_deleter;
	h->m.dl_tensor.data = h->mem.data();
	h->m.dl_tensor.device = { kDLCPU, 0 };
	h->m.dl_tensor.ndim = o.nd;
	h->m.dl_tensor.dtype = { desc(o.dt).dlpack_code, desc(o.dt).bits, 1 };
	for (int a = 0; a < o.nd; a++) h->shape[a] = o.sh[a];
	h->m.dl_tensor.shape = h->shape;
	return &h->m;
}

/* the part's value on the host (its moves on the bytes, else the reference backend); NULL after fail() */
DLManagedTensorVersioned *evaluate(const sk_program *p, const DLManagedTensorVersioned *const *params, const sk_scalar *scalars)
{
	void *plan = nullptr;
	if (p->noutputs == 1) {
		if (DLManagedTensorVersioned *m = evaluate_moves(p, params)) {
			m->flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
			evaluations++;
			evaluated_bytes += tbytes(m);
			return m;
		}
	}
	if (p->noutputs != 1) { fail(SK_E_INVALID_ARGUMENT, "A folded part has one result (this program has %u)", p->noutputs); return nullptr; }
	if (reference_backend.compile(nullptr, p, nullptr, 0, &plan) != SK_OK) return nullptr;
	DLManagedTensorVersioned *out[1] = { nullptr };
	sk_status st = reference_backend.run(nullptr, plan, params, nullptr, scalars, out);
	reference_backend.free_plan(nullptr, plan);
	if (st != SK_OK) { if (out[0] && out[0]->deleter) out[0]->deleter(out[0]); return nullptr; }
	out[0]->flags |= DLPACK_FLAG_BITMASK_READ_ONLY;   /* (a weight: a backend may bake it into its plan) */
	evaluations++;
	evaluated_bytes += tbytes(out[0]);
	return out[0];
}

/* ---- (ternary round 6) the fold cache: a folded value in a file of its own, mapped read-only ----
 * The values were anonymous memory, computed at every load: Qwen3.8-27B AWQ's 671 parts are 3.35 GB, 14.6 s, held for the life of the process
 * besides their device copies. A part that reads a weight file and otherwise files (each named by its path, size, modification time and
 * offset) or small tables (their bytes, up to 1 MiB) is written to <cache dir>/fold/<hash>.bin, and its value is the file mapped: page cache, which the kernel drops
 * and reads again as it needs, and the next load maps it instead of computing it. The file holds the whole key (the part's structure, its
 * constants, its weights' identities, libskein's build): one whose key differs is not used. SKEIN_FOLD_CACHE=0 turns it off. */
bool cache_off() { static const bool off = getenv("SKEIN_FOLD_CACHE") && !strcmp(getenv("SKEIN_FOLD_CACHE"), "0"); return off; }

/* a weight file a cached part was made from: its path, size and modification time (the file's record, for the sweep) */
struct FileId { std::string path; int64_t id[3]; };

/* the key of a part on disk; false when one of its weights has no identity outside this process, or none is a file. files: the weight files */
bool disk_key(const Bound &rb, std::string &dk, std::vector<FileId> &files)
{
	const Prog &rp = *rb.prog;
	dk = "skein-fold 1\n" + skein_build();
	dk.push_back(0);
	dk += rb.key;   /* (the structure; the weights' identities follow) */
	dk.push_back(0);
	dk.append((const char *)rb.scalars.data(), rb.scalars.size() * sizeof(sk_scalar));
	bool file = false;
	for (size_t i = 0; i < rp.params.size(); i++) {
		const DLManagedTensorVersioned *t = rp.params[i];
		const DLTensor &d = t->dl_tensor;
		if (!device_is_host(d.device)) return false;
		dk.push_back(1);
		dk.append((const char *)&d.dtype, sizeof d.dtype);
		dk.append((const char *)&d.ndim, sizeof d.ndim);
		if (d.ndim > 0) {
			dk.append((const char *)d.shape, sizeof(int64_t) * d.ndim);
			if (d.strides) dk.append((const char *)d.strides, sizeof(int64_t) * d.ndim);
		}
		const char *path = i < rp.param_paths.size() ? rp.param_paths[i] : nullptr;
		struct stat st;
		if (path && stat(path, &st) == 0) {
			int64_t id[3] = { (int64_t)st.st_size, (int64_t)st.st_mtim.tv_sec, (int64_t)st.st_mtim.tv_nsec };
			dk.append(path);
			dk.push_back(0);
			dk.append((const char *)id, sizeof id);
			uint64_t off = i < rp.param_offsets.size() ? rp.param_offsets[i] : 0;
			dk.append((const char *)&off, sizeof off);
			files.push_back({ path, { id[0], id[1], id[2] } });
			file = true;
			continue;
		}
		uint64_t nb = tbytes(t);
		if (!nb || nb > (1u << 20) || !row_major(d)) return false;   /* (a weight of this process only: not cached) */
		dk.push_back(2);
		dk.append((const char *)&nb, sizeof nb);
		dk.append((const char *)d.data + d.byte_offset, (size_t)nb);
	}
	return file;   /* (a part of tables and constants only is cheap to make again: not a file of its own: a few phpt runs left 214 such files) */
}

uint64_t fnv(const std::string &s, uint64_t h)
{
	for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
	return h;
}

/* the file of a key: named by the key without libskein's build (its first line), so that a part made by another build replaces the file of the
 * build before (the cache holds one value per part and weights, not one per build: a developer's rebuilds of the 27B wrote 3.2 GB each) */
std::string cache_path(const std::string &dk)
{
	size_t nl = dk.find('\0');
	const std::string body = nl == std::string::npos ? dk : dk.substr(nl + 1);
	char name[48];
	snprintf(name, sizeof name, "/fold/%016" PRIx64 "%016" PRIx64 ".bin", fnv(body, 1469598103934665603ull), fnv(body, 0x9e3779b97f4a7c15ull));
	return std::string(host_api.cache_dir()) + name;
}

/* the file: "SKFOLD2\0", the key's length (8 bytes), the key, the weight files it was made from (their number (4 bytes), each its path's length
 * (4), path, size, modification seconds and nanoseconds (8 each): what the sweep checks), the value's dtype (DLPack), ndim, shape; its bytes
 * from the next 4096 */
struct Mapped { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM]; void *base; size_t len; };
void mapped_deleter(DLManagedTensorVersioned *m) { Mapped *h = (Mapped *)m->manager_ctx; munmap(h->base, h->len); delete h; }

DLManagedTensorVersioned *cache_map(const std::string &path, const std::string &dk)
{
	int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0) return nullptr;
	struct stat st;
	void *base = MAP_FAILED;
	if (fstat(fd, &st) == 0 && st.st_size > 0) base = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
	close(fd);
	if (base == MAP_FAILED) return nullptr;
	const uint8_t *p = (const uint8_t *)base, *end = p + st.st_size;
	uint64_t kl = 0;
	DLDataType dt;
	int32_t nd = 0;
	auto bad = [&]() -> DLManagedTensorVersioned * { munmap(base, (size_t)st.st_size); return nullptr; };
	if (end - p < 16 || memcmp(p, "SKFOLD2", 8)) return bad();
	memcpy(&kl, p + 8, 8);
	p += 16;
	if (kl != dk.size() || (uint64_t)(end - p) < kl + 4 || memcmp(p, dk.data(), kl)) return bad();
	p += kl;
	uint32_t nf = 0;
	memcpy(&nf, p, 4); p += 4;
	for (uint32_t i = 0; i < nf; i++) {
		uint32_t pl = 0;
		if (end - p < 4) return bad();
		memcpy(&pl, p, 4);
		if ((uint64_t)(end - p) < 4 + (uint64_t)pl + 24) return bad();
		p += 4 + pl + 24;
	}
	if ((uint64_t)(end - p) < sizeof dt + 4) return bad();
	memcpy(&dt, p, sizeof dt); p += sizeof dt;
	memcpy(&nd, p, 4); p += 4;
	if (nd < 0 || nd > SK_MAX_NDIM || end - p < 8 * nd) return bad();
	Mapped *h = new Mapped;
	memset(&h->m, 0, sizeof h->m);
	memcpy(h->shape, p, 8 * (size_t)nd);
	h->base = base; h->len = (size_t)st.st_size;
	h->m.version = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
	h->m.manager_ctx = h;
	h->m.deleter = mapped_deleter;
	h->m.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
	const uint64_t at = 4096 * (((uint64_t)(p - (const uint8_t *)base) + 8 * (uint64_t)nd + 4095) / 4096);
	h->m.dl_tensor.data = (uint8_t *)base + at;   /* (byte_offset 0: by_data and the recipes find a value by its data) */
	h->m.dl_tensor.device = { kDLCPU, 0 };
	h->m.dl_tensor.ndim = nd;
	h->m.dl_tensor.dtype = dt;
	h->m.dl_tensor.shape = h->shape;
	if (at + tbytes(&h->m) != (uint64_t)st.st_size) { mapped_deleter(&h->m); return nullptr; }
	return &h->m;
}

/* v written to the cache (a new file, renamed into place); false if it cannot be (a full disk, no permission: the value stays in memory) */
bool cache_write(const std::string &path, const std::string &dk, const std::vector<FileId> &files, const DLManagedTensorVersioned *v)
{
	const DLTensor &d = v->dl_tensor;
	if (!device_is_host(d.device) || !row_major(d)) return false;
	std::string dir = path.substr(0, path.rfind('/'));
	mkdir(std::string(host_api.cache_dir()).c_str(), 0755);
	mkdir(dir.c_str(), 0755);
	std::string hdr("SKFOLD2\0", 8);
	uint64_t kl = dk.size();
	int32_t nd = d.ndim;
	hdr.append((const char *)&kl, 8);
	hdr += dk;
	const uint32_t nf = (uint32_t)files.size();
	hdr.append((const char *)&nf, 4);
	for (const FileId &f : files) {
		const uint32_t pl = (uint32_t)f.path.size();
		hdr.append((const char *)&pl, 4);
		hdr += f.path;
		hdr.append((const char *)f.id, 24);
	}
	hdr.append((const char *)&d.dtype, sizeof d.dtype);
	hdr.append((const char *)&nd, 4);
	hdr.append((const char *)d.shape, 8 * (size_t)nd);
	hdr.resize(4096 * ((hdr.size() + 4095) / 4096), '\0');
	char tmp[32];
	snprintf(tmp, sizeof tmp, ".%d.%p.tmp", (int)getpid(), (const void *)v);
	std::string tp = path + tmp;
	int fd = open(tp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
	if (fd < 0) return false;
	bool ok = true;
	auto put = [&](const char *p, size_t n) { while (ok && n) { ssize_t w = write(fd, p, n); if (w <= 0) ok = false; else { p += w; n -= (size_t)w; } } };
	put(hdr.data(), hdr.size());
	put((const char *)d.data + d.byte_offset, (size_t)tbytes(v));
	ok = close(fd) == 0 && ok;
	if (ok) ok = rename(tp.c_str(), path.c_str()) == 0;
	if (!ok) unlink(tp.c_str());
	return ok;
}

/* (ternary round 7) the cache's housekeeping, once a process, at its first use of the cache: a file whose weight files are gone or changed (another
 * size or modification time: a part of them would be another file) can never be mapped again, and is removed; so are files of another format
 * (an older libskein's) and temporary files a writer left more than an hour ago (a process that died while writing). A file of a weight that
 * changed back is not kept: it is made again. Files of the weights that exist stay, whatever build made them (that build's next part replaces
 * its file). Returns the files removed */
size_t cache_sweep(const std::string &dir)
{
	DIR *dp = opendir(dir.c_str());
	if (!dp) return 0;
	size_t removed = 0;
	const time_t now = time(nullptr);
	while (const dirent *e = readdir(dp)) {
		const std::string name = e->d_name, path = dir + "/" + name;
		if (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) {
			struct stat st;
			if (stat(path.c_str(), &st) == 0 && st.st_mtime < now - 3600 && unlink(path.c_str()) == 0) removed++;
			continue;
		}
		if (name.size() < 5 || name.compare(name.size() - 4, 4, ".bin") != 0) continue;
		int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
		if (fd < 0) continue;
		bool keep = false;
		char head[16];
		uint64_t kl = 0;
		if (pread(fd, head, 16, 0) == 16 && !memcmp(head, "SKFOLD2", 8)) {
			memcpy(&kl, head + 8, 8);
			uint64_t at = 16 + kl;
			uint32_t nf = 0;
			keep = kl < (1u << 30) && pread(fd, &nf, 4, (off_t)at) == 4;
			at += 4;
			for (uint32_t i = 0; keep && i < nf; i++) {
				uint32_t pl = 0;
				int64_t id[3];
				std::string wp;
				keep = pread(fd, &pl, 4, (off_t)at) == 4 && pl < 65536;
				if (keep) { wp.resize(pl); keep = pread(fd, &wp[0], pl, (off_t)(at + 4)) == (ssize_t)pl && pread(fd, id, 24, (off_t)(at + 4 + pl)) == 24; }
				at += 4 + (uint64_t)pl + 24;
				struct stat st;
				keep = keep && stat(wp.c_str(), &st) == 0 && st.st_size == id[0] && st.st_mtim.tv_sec == id[1] && st.st_mtim.tv_nsec == id[2];
			}
		}
		close(fd);
		if (!keep && unlink(path.c_str()) == 0) removed++;
	}
	closedir(dp);
	return removed;
}

/* the folded value of the part whose root is x (a part of b's program), shared by every graph that folds the same part of the same weights;
 * nullptr when it cannot be computed (the part then stays in the program) */
std::shared_ptr<Folded> fold_part(sk_expr *x)
{
	std::unique_ptr<Bound> rb(bound_build({ x }, {}));
	if (!rb) { clear_error(); return nullptr; }
	std::string key = rb->key;
	key.push_back(0);
	for (const DLManagedTensorVersioned *t : rb->prog->params) identity(key, t);
	key.push_back(0);
	key.append((const char *)rb->scalars.data(), rb->scalars.size() * sizeof(sk_scalar));
	{
		std::lock_guard<std::mutex> l(fold_mu);
		auto it = by_key.find(key);
		if (it != by_key.end()) if (std::shared_ptr<Folded> f = it->second.lock()) return f;
	}
	auto t0 = std::chrono::steady_clock::now();
	Prog &rp = *rb->prog;
	std::string dk, path;
	std::vector<FileId> files;
	if (!cache_off() && disk_key(*rb, dk, files)) path = cache_path(dk);
	if (!path.empty()) {
		static std::once_flag swept;
		std::call_once(swept, [&] { sweeps += cache_sweep(path.substr(0, path.rfind('/'))); });
	}
	DLManagedTensorVersioned *v = path.empty() ? nullptr : cache_map(path, dk);
	const bool loaded = v != nullptr;
	if (loaded) loads++;
	else if ((v = evaluate(&rp.p, rp.params.data(), rb->scalars.data())) && !path.empty() && cache_write(path, dk, files, v)) {
		if (DLManagedTensorVersioned *m = cache_map(path, dk)) { v->deleter(v); v = m; }   /* (the file's pages, not anonymous memory) */
	}
	if (!v) {
		if (fold_debug()) fprintf(stderr, "fold: a part of %u steps is not folded: %s\n", rp.p.nsteps, last_error() && last_error()->message ? last_error()->message : "?");
		clear_error();
		return nullptr;
	}
	auto f = std::make_shared<Folded>();
	f->t = v;
	f->key = key;
	f->scalars = rb->scalars;
	rp.p.params = rp.params.data();   /* (the recipe: complete, as a skein-node reads it) */
	rp.p.param_paths = rp.param_paths.data();
	rp.p.param_offsets = rp.param_offsets.data();
	rp.p.scalar_values = f->scalars.data();
	f->recipe = std::move(rb);
	if (fold_debug()) {
		char sh[96];
		shape_fmt(sh, sizeof sh, v->dl_tensor.shape, v->dl_tensor.ndim);
		fprintf(stderr, "fold: %s of %u steps (%u weights) %s: %s, %.2f MB, %.1f ms\n", x->op < SKOP_COUNT ? op_names[x->op] : "?", rp.p.nsteps, rp.p.nparams, loaded ? "mapped from the fold cache" : path.empty() ? "computed once" : "computed once, cached", sh,
			tbytes(v) / 1e6, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
	}
	std::lock_guard<std::mutex> l(fold_mu);
	auto it = by_key.find(key);
	if (it != by_key.end()) if (std::shared_ptr<Folded> g = it->second.lock()) return g;   /* (made by another thread meanwhile) */
	by_key[key] = f;
	by_data[v->dl_tensor.data] = f.get();
	return f;
}

} // namespace

uint64_t fold_evaluations() { return evaluations.load(); }
uint64_t fold_loads() { return loads.load(); }
uint64_t fold_swept() { return sweeps.load(); }

Bound *folded_of(Bound *b)
{
	auto it = b->expanded.find("\x01fold");
	return it != b->expanded.end() && it->second ? it->second.get() : b;
}

const sk_program *fold_recipe_of(const DLManagedTensorVersioned *t)
{
	if (!t) return nullptr;
	std::lock_guard<std::mutex> l(fold_mu);
	auto it = by_data.find(t->dl_tensor.data);
	return it == by_data.end() ? nullptr : &it->second->recipe->prog->p;
}

Bound *bound_folded(sk_context *ctx, Bound *b, bool stage)
{
	if (no_fold()) return b;
	/* (gate fix) each kind of folding its own entry: a placed stage's (parts that read a weight) and a whole compile's (the tables made from
	 * nothing too). One entry for both gave a one-stage plan the stage's folding a bound had been asked for before */
	const char *key = stage ? "\x01fold-stage" : "\x01fold";
	auto have = b->expanded.find(key);
	if (have != b->expanded.end()) return have->second ? have->second.get() : b;
	const Prog &P = *b->prog;
	const uint32_t n = (uint32_t)P.steps.size();
	std::vector<char> cst(n, 0), real(n, 0), leaf(n, 0), used_live(n, 0), out(n, 0);
	for (int32_t o : P.outs) if (o >= 0 && (uint32_t)o < n) out[o] = 1;
	for (uint32_t i = 0; i < n; i++) {
		const sk_step &s = P.steps[i];
		bool known = s.dtype >= 0 && s.ndim >= 0;
		for (int a = 0; known && a < s.ndim; a++) if (s.dims[a] < 0) known = false;
		if (s.kind == SK_STEP_PARAM) {
			const DLManagedTensorVersioned *t = P.params[s.index];
			cst[i] = known && t && (t->flags & DLPACK_FLAG_BITMASK_READ_ONLY) && device_is_host(t->dl_tensor.device);
			leaf[i] = cst[i];
		} else if (s.kind == SK_STEP_OP && s.op == SKOP_CONSTANT) {
			cst[i] = 1;
		} else if (s.kind == SK_STEP_OP && foldable_op(s.op) && known && i < P.step_expr.size() && P.step_expr[i]) {
			bool all = true;
			for (uint32_t j = 0; j < s.noperands && all; j++) all = cst[s.operands[j]];
			cst[i] = all;
			if (all) {
				real[i] = !trivial(s.op) && s.op != SKOP_FULL && s.op != SKOP_ARANGE;   /* (a bare table stays: backends fuse an iota and prove integer ranges from its literals) */
				leaf[i] = s.op == SKOP_FULL || s.op == SKOP_ARANGE;
				for (uint32_t j = 0; j < s.noperands; j++) { real[i] |= real[s.operands[j]]; leaf[i] |= leaf[s.operands[j]]; }
			}
		}
		if (s.kind == SK_STEP_OP && !cst[i]) for (uint32_t j = 0; j < s.noperands; j++) used_live[s.operands[j]] = 1;
	}
	/* the weights a part reads, each once */
	auto in_bytes = [&](uint32_t r) {
		std::vector<char> seen(n, 0);
		std::vector<uint32_t> st{ r };
		uint64_t sum = 0;
		seen[r] = 1;
		while (!st.empty()) {
			uint32_t i = st.back(); st.pop_back();
			const sk_step &s = P.steps[i];
			if (s.kind == SK_STEP_PARAM) { sum += tbytes(P.params[s.index]); continue; }
			for (uint32_t j = 0; j < s.noperands; j++) if (!seen[s.operands[j]]) { seen[s.operands[j]] = 1; st.push_back((uint32_t)s.operands[j]); }
		}
		return sum;
	};
	std::vector<char> tried(n, 0);
	std::vector<uint32_t> roots;
	std::function<void(uint32_t)> choose = [&](uint32_t i) {
		if (tried[i]) return;
		tried[i] = 1;
		const sk_step &s = P.steps[i];
		if (s.kind != SK_STEP_OP || s.op == SKOP_CONSTANT || !cst[i]) return;
		/* (a permute, broadcast or slice on top stays in the program: the backends read a weight through them as it is (a product of a permuted
		 * weight reads the weight); folded in, the result was a new layout the ggml plugin copied back at upload, a weight made there that
		 * reside('drop') kept in host memory: ProjectTest 'weights moved to host memory and back', qwen3_5-tiny's reordered GDN weights) */
		const bool layout = s.op == SKOP_PERMUTE_DIMS || s.op == SKOP_BROADCAST_TO || s.op == SKOP_SLICE;
		/* (ternary round 8) a placed stage's: only parts that read a weight. A table made from nothing (an attention's causal mask) depends only
		 * on the shapes; folded per stage it was a captured tensor per shape, held and uploaded besides the weights */
		const uint64_t wb = in_bytes(i);
		if (real[i] && leaf[i] && !layout && (!stage || wb > 0) && step_bytes(s) <= std::max(wb, (uint64_t)1 << 20)) { roots.push_back(i); return; }
		for (uint32_t j = 0; j < s.noperands; j++) choose((uint32_t)s.operands[j]);
	};
	for (uint32_t i = 0; i < n; i++) if (cst[i] && used_live[i] && !out[i]) choose(i);
	if (roots.empty()) { b->expanded[key].reset(); return b; }
	std::map<const sk_expr *, sk_expr *> rep;
	std::vector<sk_expr *> made;
	/* (ternary round 8) one captured tensor per folded value: the same part made by several decompositions (each attention's mask, each layer's
	 * 1 + w of one weight) is one weight of the program, not one per use (a plan held and uploaded each separately) */
	std::map<const Folded *, sk_expr *> one;
	for (uint32_t r : roots) {
		sk_expr *x = P.step_expr[r];
		std::shared_ptr<Folded> f = fold_part(x);
		if (!f) continue;
		if (auto it = one.find(f.get()); it != one.end()) { rep[x] = it->second; continue; }
		DLManagedTensorVersioned *v = view_of(f->t, folded_release, new std::shared_ptr<Folded>(f));
		sk_expr *e = tensor_new(ctx, v);
		if (!e) { v->deleter(v); clear_error(); continue; }
		rep[x] = e;
		one[f.get()] = e;
		made.push_back(e);
	}
	Bound *nb = nullptr;
	if (!rep.empty()) {
		std::vector<sk_expr *> res;
		if (substitute(ctx, nullptr, 0, b->roots, res, nullptr, nullptr, &rep)) nb = bound_build(res, P.ranges);
		for (sk_expr *r : res) release(r);
		if (!nb) clear_error();
	}
	for (sk_expr *e : made) release(e);
	if (!nb) { b->expanded[key].reset(); return b; }
	nb->decomposed = b->decomposed;
	nb->kernels_declined = b->kernels_declined;   /* (compiler round 4: the plan is made of nb) */
	nb->fusion_peak[0] = b->fusion_peak[0]; nb->fusion_peak[1] = b->fusion_peak[1];
	nb->expanded[key].reset();   /* (folded: nothing more, until a decomposition makes new parts) */
	b->expanded[key].reset(nb);
	return nb;
}

} // namespace sk

using namespace sk;

extern "C" SK_API const sk_program *sk_fold_recipe(const DLManagedTensorVersioned *t) { return fold_recipe_of(t); }

extern "C" SK_API sk_status sk_program_evaluate(const sk_program *p, const DLManagedTensorVersioned *const *params, DLManagedTensorVersioned **out)
{
	if (!p || !out || (p->nparams && !params)) return fail(SK_E_INVALID_ARGUMENT, "sk_program_evaluate(): NULL argument");
	clear_error();
	std::vector<sk_scalar> sc(p->scalar_values ? p->scalar_values : nullptr, p->scalar_values ? p->scalar_values + p->nscalars : nullptr);
	if (!p->scalar_values && p->nscalars) return fail(SK_E_INVALID_ARGUMENT, "sk_program_evaluate(): a program of %u constants without their values", p->nscalars);
	if (p->ninputs) return fail(SK_E_INVALID_ARGUMENT, "sk_program_evaluate(): a program with inputs (a folded part has none)");
	*out = evaluate(p, params, sc.data());
	return *out ? SK_OK : last_status();
}
