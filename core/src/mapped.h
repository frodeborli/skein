// SPDX-License-Identifier: MIT OR Apache-2.0
/* Read-only tensors over mapped files or bytes of their own: the constants of the ONNX importer and of the tensor file readers (tensorfile.cpp). */
#pragma once

#include "core.h"
#include <algorithm>
#include <fcntl.h>
#include <vector>
#include <sys/mman.h>
#include <tuple>
#include <sys/stat.h>
#include <unistd.h>

namespace sk {

/* the live mappings by address: a tensor whose memory lies in one has that file as its origin (sk_constant, a view handed back by a binding) */
struct FileMap;
/* (round 84) and the live mappings by file (device, inode, size, modification time): a file loaded again while a load of it lives is the
 * same memory, so the plans of its tensors share what they keep of them (SkeinLang's prefill and decode programs each mapped the
 * checkpoint: two copies of its 2273 MiB of weights on the device) */
struct MapKey { uint64_t dev, ino, size; int64_t mtime, mtime_ns; bool operator<(const MapKey &o) const { return std::tie(dev, ino, size, mtime, mtime_ns) < std::tie(o.dev, o.ino, o.size, o.mtime, o.mtime_ns); } };
struct MapRegistry { std::mutex mu; std::map<uintptr_t, std::pair<size_t, std::string>> m; std::map<MapKey, FileMap *> files; };
inline MapRegistry &map_registry() { static MapRegistry r; return r; }
/* the file and offset of memory at p, if it lies in a mapping made here */
inline bool mapped_origin(const void *p, std::string &path, uint64_t &off)
{
	MapRegistry &r = map_registry();
	std::lock_guard<std::mutex> g(r.mu);
	auto it = r.m.upper_bound((uintptr_t)p);
	if (it == r.m.begin()) return false;
	--it;
	if ((uintptr_t)p >= it->first + it->second.first) return false;
	path = it->second.second;
	off = (uint64_t)((uintptr_t)p - it->first);
	return true;
}

/* one mapping per file, shared by the tensors that are views of it */
struct FileMap {
	std::atomic<int> rc{1};
	uint8_t *base = nullptr;
	size_t len = 0;
	std::string path;
	MapKey key{};
	~FileMap()
	{
		if (!base || !len) return;
		{
			MapRegistry &r = map_registry(); std::lock_guard<std::mutex> g(r.mu); r.m.erase((uintptr_t)base);
			auto it = r.files.find(key);
			if (it != r.files.end() && it->second == this) r.files.erase(it);
		}
		munmap(base, len);
	}
};

inline FileMap *map_file(const std::string &path)
{
	int fd = open(path.c_str(), O_RDONLY);
	struct stat st;
	void *p;

	if (fd < 0) return nullptr;
	if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return nullptr; }
#ifdef __APPLE__
	const struct timespec mt = st.st_mtimespec;
#else
	const struct timespec mt = st.st_mtim;
#endif
	MapKey key{ (uint64_t)st.st_dev, (uint64_t)st.st_ino, (uint64_t)st.st_size, (int64_t)mt.tv_sec, (int64_t)mt.tv_nsec };
	MapRegistry &r = map_registry();
	{   /* a live mapping of the same file: shared (one whose last holder is letting it go is not: rc 0) */
		std::lock_guard<std::mutex> g(r.mu);
		auto it = r.files.find(key);
		if (it != r.files.end()) {
			int c = it->second->rc.load();
			while (c > 0 && !it->second->rc.compare_exchange_weak(c, c + 1)) {}
			if (c > 0) { close(fd); return it->second; }
		}
	}
	p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (p == MAP_FAILED) return nullptr;
	FileMap *m = new FileMap;
	m->base = (uint8_t *)p;
	m->len = (size_t)st.st_size;
	m->path = path;
	m->key = key;
	{ std::lock_guard<std::mutex> g(r.mu); r.m[(uintptr_t)p] = { m->len, path }; r.files[key] = m; }
	return m;
}

inline void map_release(FileMap *m) { if (m && m->rc.fetch_sub(1) == 1) delete m; }

/* (cleanup round 1, runs/prof35) a table read only by row lookups where it is mapped (the lookup front's host tables): its pages read as a row needs
 * them, without the readahead around each fault. Qwen4-35B-A3B's n-gram table (11.5 GB, rows of 72 bytes): about 90 KB read a row, 550-780 ms of a
 * 512-token chunk's lookups on a new prompt */
inline void advise_random(const void *p, size_t len)
{
	const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE), a = (uintptr_t)p & ~(pg - 1), e = ((uintptr_t)p + len + pg - 1) & ~(pg - 1);
	if (len) madvise((void *)a, e - a, MADV_RANDOM);
}

/* the pages of n rows (row ids[k] at base + ids[k] * rowbytes) asked for at once, sorted and merged, before they are copied: their reads queue
 * together on the disk instead of one fault after another (a no-op for pages in memory) */
inline void prefetch_rows(const uint8_t *base, size_t rowbytes, const int64_t *ids, int64_t n)
{
	if (n <= 0 || !rowbytes) return;
	const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
	std::vector<std::pair<uintptr_t, uintptr_t>> r((size_t)n);
	for (int64_t k = 0; k < n; k++) { uintptr_t a = (uintptr_t)(base + (size_t)ids[k] * rowbytes); r[(size_t)k] = { a & ~(pg - 1), (a + rowbytes + pg - 1) & ~(pg - 1) }; }
	std::sort(r.begin(), r.end());
	uintptr_t a = r[0].first, e = r[0].second;
	for (size_t k = 1; k <= r.size(); k++) {
		if (k < r.size() && r[k].first <= e) { e = std::max(e, r[k].second); continue; }
		madvise((void *)a, e - a, MADV_WILLNEED);
		if (k < r.size()) { a = r[k].first; e = r[k].second; }
	}
}

/* a read-only tensor: a view of a mapping, or bytes of its own */
struct ConstTensor {
	DLManagedTensorVersioned m;
	int64_t shape[SK_MAX_NDIM];
	FileMap *map = nullptr;
	uint8_t *own = nullptr;
};

inline void const_deleter(DLManagedTensorVersioned *t)
{
	ConstTensor *c = (ConstTensor *)t->manager_ctx;
	map_release(c->map);
	free(c->own);
	delete c;
}

inline ConstTensor *const_new(int dtype, const std::vector<int64_t> &dims)
{
	ConstTensor *c = new ConstTensor;
	DLDataType dl;

	memset(&c->m, 0, sizeof c->m);
	sk_dtype_to_dlpack((sk_dtype)dtype, &dl);
	for (size_t i = 0; i < dims.size(); i++) c->shape[i] = dims[i];
	c->m.version.major = DLPACK_MAJOR_VERSION;
	c->m.version.minor = DLPACK_MINOR_VERSION;
	c->m.flags = DLPACK_FLAG_BITMASK_READ_ONLY;   /* a constant of the model never changes: a plan may bake it in */
	c->m.manager_ctx = c;
	c->m.deleter = const_deleter;
	c->m.dl_tensor.device = { kDLCPU, 0 };
	c->m.dl_tensor.ndim = (int32_t)dims.size();
	c->m.dl_tensor.dtype = dl;
	c->m.dl_tensor.shape = c->shape;
	return c;
}

} // namespace sk
