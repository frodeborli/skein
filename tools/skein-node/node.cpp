// SPDX-License-Identifier: MIT OR Apache-2.0
/* skein-node (round 104): serves this machine's devices to a remote libskein, which places whole stages of its graphs here. The stages compile
 * once with the backends of this machine (its plugins, so all of Skein's own kernels) and stay here with their weights, which the node maps
 * from its own disk; a run brings only a stage's activations and takes its results back (or keeps them here: a slot pool, a result the next
 * pass reads). The wire format: plugins/node/wire.h; the client: plugins/node/client.cpp (the backend "node").
 *
 *   skein-node --secret FILE --models DIR [--models DIR]... [--listen 127.0.0.1:7341] [--name NAME] [--memory 46G] [--backend ggml]
 *              [--timeout 15] [--max-inline 64M] [--verify-weights] [--link-delay-us N] [--config FILE]
 *
 * --listen: the address it binds (default 127.0.0.1:7341: nothing listens on every interface unless asked to, e.g. --listen 0.0.0.0:7341).
 * --secret: a file whose contents are the shared secret; a client proves it knows it (HMAC-SHA256 of a nonce) before anything else. The link
 *   itself is not encrypted (no TLS yet): use it on a network you trust, or under a tunnel (ssh -L, WireGuard).
 * --models (required, one or more): the only directories weight files are served from. A file the client names is used where its real path
 *   (symlinks resolved) is inside one of them; otherwise a file there of the same size and sampled hash is looked for. Anything else is refused:
 *   a client that knows the secret could otherwise read any file the node's user can (computing on it and reading the results back).
 * --memory: the budget of what the clients' plans and tensors may hold here (all devices together); past it a compile or a run is refused.
 * --timeout: a client that sends nothing (not even its heartbeat) for this many seconds is dropped, and everything it held is freed.
 * --max-inline: the largest captured tensor that is not a view of a file a client may send as bytes (tables a decomposition made).
 * --verify-weights: a file found by its sampled hash is also hashed whole and compared with the client's full hash (slow; the client must
 *   send one: SKEIN_NODE_VERIFY_WEIGHTS=1).
 * --link-delay-us: each reply waits this long before it is sent (a slower link, for tests).
 * --config: a file of `key = value` lines with the same keys (listen, secret, name, models, memory, backend, timeout, max-inline). */
#include "../../plugins/node/wire.h"
#include <atomic>
#include <cstdarg>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <dirent.h>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>

using namespace node;

namespace {

struct Config {
	std::string listen = "127.0.0.1:7341", secret_file, name, backend = "ggml";
	std::vector<std::string> models;
	uint64_t memory = 0;        /* 0: the devices' memory */
	int timeout_s = 15;
	uint64_t max_inline = 64ull << 20;
	bool verify = false;
	int64_t link_delay_us = 0;
} cfg;
std::string secret;
const sk_backend *be = nullptr;
std::vector<sk_backend_device> devs;

uint64_t parse_bytes(const std::string &s)
{
	char *e;
	double v = strtod(s.c_str(), &e);
	switch (*e) { case 'k': case 'K': v *= 1024; break; case 'm': case 'M': v *= 1024 * 1024; break; case 'g': case 'G': v *= 1024.0 * 1024 * 1024; break; case 't': case 'T': v *= 1024.0 * 1024 * 1024 * 1024; break; }
	return (uint64_t)v;
}
std::string gb(uint64_t b) { char s[32]; if (b >= 1000000000) snprintf(s, sizeof s, "%.2f GB", b / 1e9); else if (b >= 1000000) snprintf(s, sizeof s, "%.1f MB", b / 1e6); else snprintf(s, sizeof s, "%.1f kB", b / 1e3); return s; }
void say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void say(const char *fmt, ...)
{
	char b[1024]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
	auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
	char ts[32]; strftime(ts, sizeof ts, "%H:%M:%S", localtime(&t));
	fprintf(stderr, "skein-node %s: %s\n", ts, b);
}

/* ---- the budget: what all clients' plans and tensors hold here ---- */
std::mutex budget_mu;
uint64_t held = 0;
bool budget_take(uint64_t n, std::string &why)
{
	std::lock_guard<std::mutex> g(budget_mu);
	if (cfg.memory && held + n > cfg.memory) {
		why = "skein-node " + cfg.name + ": its memory budget (" + gb(cfg.memory) + ") is full: " + gb(held) + " held, " + gb(n) + " more asked";
		return false;
	}
	held += n;
	return true;
}
void budget_give(uint64_t n) { std::lock_guard<std::mutex> g(budget_mu); held -= std::min(held, n); }
/* (archs round 6) the weights of a plan are held once however many plans read them (a model's prefill and decode plans, one buffer an id: sk_plan_memory): the budget takes a
 * weight buffer's bytes with its first plan and gives them back with its last. Taking each plan's whole memory refused the second plan of a 25 GB model on a 43 GB node */
std::map<uint64_t, std::pair<uint64_t, int>> wheld;   /* a weight buffer's id: its bytes, the plans reading it (under budget_mu) */
bool budget_take_plan(uint64_t working, const std::vector<std::pair<uint64_t, uint64_t>> &w, std::string &why)
{
	std::lock_guard<std::mutex> g(budget_mu);
	uint64_t n = working;
	for (auto &x : w) if (!wheld.count(x.first)) n += x.second;
	if (cfg.memory && held + n > cfg.memory) {
		why = "skein-node " + cfg.name + ": its memory budget (" + gb(cfg.memory) + ") is full: " + gb(held) + " held, " + gb(n) + " more asked";
		return false;
	}
	for (auto &x : w) { auto &e = wheld[x.first]; e.first = x.second; e.second++; }
	held += n;
	return true;
}
void budget_give_plan(uint64_t working, const std::vector<std::pair<uint64_t, uint64_t>> &w)
{
	std::lock_guard<std::mutex> g(budget_mu);
	uint64_t n = working;
	for (auto &x : w) { auto it = wheld.find(x.first); if (it != wheld.end() && --it->second.second <= 0) { n += it->second.first; wheld.erase(it); } }
	held -= std::min(held, n);
}

/* ---- weight files: mapped once, found by path or in the model directories ---- */
struct Mapped { std::string path; uint64_t size = 0; char *base = nullptr; };
std::mutex files_mu;
std::map<std::string, std::shared_ptr<Mapped>> by_ident;               /* "size:samplehash" -> the mapping */
std::map<std::string, std::string> ident_of_path;                     /* path -> "size:samplehash" (path, size, mtime of when hashed) */
std::string ident(const std::string &path, uint64_t *size_out, bool full, std::string *full_hash)
{
	int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0) return "";
	struct stat st;
	if (fstat(fd, &st) || !S_ISREG(st.st_mode)) { close(fd); return ""; }
#ifdef __APPLE__
	const struct timespec mt = st.st_mtimespec;
#else
	const struct timespec mt = st.st_mtim;
#endif
	std::string key = path + "|" + std::to_string(st.st_size) + "|" + std::to_string(mt.tv_sec) + "." + std::to_string(mt.tv_nsec);
	std::string id;
	auto it = ident_of_path.find(key);
	if (it != ident_of_path.end()) id = it->second;
	else { id = std::to_string((uint64_t)st.st_size) + ":" + file_sample_hash(fd, (uint64_t)st.st_size); ident_of_path[key] = id; }
	if (full && full_hash) *full_hash = file_full_hash(fd, (uint64_t)st.st_size);
	close(fd);
	if (size_out) *size_out = (uint64_t)st.st_size;
	return id;
}
void walk(const std::string &dir, uint64_t size, std::vector<std::string> &out, int depth)
{
	if (depth > 6) return;
	DIR *d = opendir(dir.c_str());
	if (!d) return;
	struct dirent *e;
	while ((e = readdir(d))) {
		if (e->d_name[0] == '.') continue;
		std::string p = dir + "/" + e->d_name;
		struct stat st;
		if (stat(p.c_str(), &st)) continue;
		if (S_ISDIR(st.st_mode)) walk(p, size, out, depth + 1);
		else if (S_ISREG(st.st_mode) && (uint64_t)st.st_size == size) out.push_back(p);
	}
	closedir(d);
}
/* the real path of a file under one of the model directories (symlinks resolved), or "" */
std::string inside_models(const std::string &path)
{
	char *r = realpath(path.c_str(), nullptr);
	if (!r) return "";
	std::string rp = r;
	free(r);
	for (const std::string &d : cfg.models) if (rp.size() > d.size() && !rp.compare(0, d.size(), d) && (d == "/" || rp[d.size()] == '/')) return rp;
	return "";
}

/* the mapping of the file the client names (its path there, its size and sampled hash; full: its whole hash, to verify), or null with why */
std::shared_ptr<Mapped> find_file(const std::string &cpath, uint64_t size, const std::string &sample, const std::string &full, std::string &why)
{
	std::lock_guard<std::mutex> g(files_mu);
	std::string want = std::to_string(size) + ":" + sample;
	auto m = by_ident.find(want);
	if (m != by_ident.end()) return m->second;
	/* (only files under the model directories, symlinks resolved: a client that knows the secret reads no other file of the node's) */
	std::vector<std::string> found = { cpath }, cands;
	for (const std::string &d : cfg.models) walk(d, size, found, 0);
	bool outside = false;
	for (size_t i = 0; i < found.size(); i++) {
		std::string r = inside_models(found[i]);
		if (!r.empty()) cands.push_back(r);
		else if (i == 0 && access(cpath.c_str(), F_OK) == 0) outside = true;
	}
	for (const std::string &c : cands) {
		uint64_t sz = 0;
		std::string fh;
		if (ident(c, &sz, false, nullptr) != want) continue;
		if (cfg.verify) {
			if (full.empty()) { why = "skein-node " + cfg.name + " verifies weights (--verify-weights) and the client sent no full hash of " + cpath + " (SKEIN_NODE_VERIFY_WEIGHTS=1)"; return nullptr; }
			ident(c, &sz, true, &fh);
			if (fh != full) continue;
		}
		int fd = open(c.c_str(), O_RDONLY | O_CLOEXEC);
		if (fd < 0) continue;
		void *p = mmap(nullptr, (size_t)size, PROT_READ, MAP_PRIVATE, fd, 0);
		close(fd);
		if (p == MAP_FAILED) continue;
		std::shared_ptr<Mapped> mp(new Mapped{ c, size, (char *)p }, [](Mapped *x) { munmap(x->base, (size_t)x->size); delete x; });
		by_ident[want] = mp;
		say("mapped %s (%s) for the client's %s", c.c_str(), gb(size).c_str(), cpath.c_str());
		return mp;
	}
	if (outside) {
		why = "skein-node " + cfg.name + " serves only weight files under its --models directories (their real paths, symlinks resolved): " + cpath +
			" is outside them, and no file of its size and sampled hash is inside";
		return nullptr;
	}
	why = "skein-node " + cfg.name + " does not have the weight file " + cpath + " (" + std::to_string(size) + " bytes, sampled hash " + sample.substr(0, 16) +
		"): not at that path, nor in its model directories. Weights are never sent over the link: copy the file to the node";
	return nullptr;
}

/* a view of a mapped file as a tensor (the node's own pointer; the mapping lives as long as the view) */
struct FileView { DLManagedTensorVersioned m{}; std::vector<int64_t> shape, strides; std::shared_ptr<Mapped> file; };
DLManagedTensorVersioned *file_view(const std::shared_ptr<Mapped> &f, uint64_t offset, const Meta &md, const std::vector<int64_t> &strides)
{
	FileView *v = new FileView;
	v->shape = md.shape; v->strides = strides; v->file = f;
	v->m.version = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
	v->m.manager_ctx = v;
	v->m.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
	v->m.deleter = [](DLManagedTensorVersioned *m) { delete (FileView *)m->manager_ctx; };
	DLTensor &t = v->m.dl_tensor;
	t.data = f->base + offset; t.device = { kDLCPU, 0 }; t.ndim = (int32_t)v->shape.size(); t.dtype = md.dtype;
	t.shape = v->shape.data(); t.strides = strides.empty() ? nullptr : v->strides.data(); t.byte_offset = 0;
	return &v->m;
}
/* a view of a tensor of the node's (a device tensor: the backend resolves its rows), its own shape and strides */
struct View { DLManagedTensorVersioned m{}; std::vector<int64_t> shape, strides; };
DLManagedTensorVersioned *view_of(const DLManagedTensorVersioned *of, uint64_t byte_offset, const Meta &md, const std::vector<int64_t> &strides)
{
	View *v = new View;
	v->shape = md.shape; v->strides = strides;
	v->m.version = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
	v->m.manager_ctx = v;
	v->m.deleter = [](DLManagedTensorVersioned *m) { delete (View *)m->manager_ctx; };
	DLTensor &t = v->m.dl_tensor;
	t = of->dl_tensor;
	t.byte_offset = of->dl_tensor.byte_offset + byte_offset; t.ndim = (int32_t)v->shape.size(); t.dtype = md.dtype;
	t.shape = v->shape.data(); t.strides = strides.empty() ? nullptr : v->strides.data();
	return &v->m;
}

/* inline captured tensors, kept by their bytes' hash: the same table in two programs is the same memory (a plan shared, a weight held once) */
std::mutex inline_mu;
std::map<std::string, std::weak_ptr<DLManagedTensorVersioned>> inline_by_hash;
std::mutex derived_mu;   /* (ternary round 5) the tensors computed from recipes, by recipe and the tensors it read */
std::map<std::string, std::weak_ptr<DLManagedTensorVersioned>> derived_by_key;

/* ---- the device workers: a device runs one thing at a time, in order ---- */
struct Worker {
	std::mutex mu; std::condition_variable cv; std::deque<std::function<void()>> q;
	std::thread t;
	void push(std::function<void()> f) { { std::lock_guard<std::mutex> g(mu); q.push_back(std::move(f)); } cv.notify_one(); }
	void loop() { for (;;) { std::function<void()> f; { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return !q.empty(); }); f = std::move(q.front()); q.pop_front(); } f(); } }
};
std::vector<std::unique_ptr<Worker>> workers;

/* the device an options list names (device="..."), or -1 */
int option_dev(const std::vector<std::string> &opts)
{
	for (const std::string &o : opts) {
		if (o.compare(0, 7, "device=")) continue;
		std::string v = o.substr(7);
		if (v.size() >= 2 && v[0] == '"') v = v.substr(1, v.size() - 2);
		for (size_t i = 0; i < devs.size(); i++) if (v == devs[i].name) return (int)i;
	}
	return -1;
}

/* ---- a client ---- */
struct Plan {
	double parse_ms = 0;   /* (SKEIN_NODE_TRACE) the compile request's program and captured tensors read */
	void *plan = nullptr; int dev = 0; uint64_t mem = 0;   /* mem: what the plan holds alone; wids: its weight buffers (id, bytes), held once for all plans */
	std::vector<std::pair<uint64_t, uint64_t>> wids;
	std::unique_ptr<Program> prog;
	std::vector<std::shared_ptr<DLManagedTensorVersioned>> params;   /* (views of files, inline tables) */
	std::vector<const DLManagedTensorVersioned *> param_ptrs;
	std::vector<std::string> paths; std::vector<const char *> path_ptrs; std::vector<uint64_t> offsets;
	std::vector<std::string> options;
};
struct Tensor { DLManagedTensorVersioned *t = nullptr; int dev = -1; uint64_t bytes = 0; };

struct Client {
	int fd;
	std::string peer;
	std::mutex wmu;
	std::atomic<bool> gone{false};
	std::mutex mu;   /* plans, tensors */
	std::unordered_map<uint64_t, std::shared_ptr<Plan>> plans;
	std::unordered_map<uint64_t, Tensor> tensors;
	std::atomic<int> busy{0};   /* (tasks queued on the workers: the client is freed after the last) */
	std::atomic<uint64_t> n_compiles{0}, n_runs{0}, bytes_in{0}, bytes_out{0};   /* (said when it goes) */
	std::atomic<uint64_t> by_type[32] = {};

	/* replies go out on the client's sender thread, in order (a worker never waits on the socket); --link-delay-us holds each one back that
	 * long from when it was made (a slower link: the next replies are not held behind it) */
	std::condition_variable wcv;
	std::deque<std::pair<std::chrono::steady_clock::time_point, std::string>> outq;
	bool stop_sender = false;
	std::thread sender;
	void send(uint8_t type, uint64_t id, const std::string &payload)
	{
		auto due = std::chrono::steady_clock::now() + std::chrono::microseconds(type == M_PONG ? 0 : cfg.link_delay_us);
		bytes_out += payload.size() + 13;
		{ std::lock_guard<std::mutex> g(wmu); if (gone) return; outq.emplace_back(due, frame(type, id, payload)); }
		wcv.notify_one();
	}
	void send_loop()
	{
		for (;;) {
			std::pair<std::chrono::steady_clock::time_point, std::string> f;
			{
				std::unique_lock<std::mutex> l(wmu);
				wcv.wait(l, [&] { return stop_sender || !outq.empty(); });
				if (outq.empty()) return;
				f = std::move(outq.front()); outq.pop_front();
			}
			std::this_thread::sleep_until(f.first);
			if (!write_all(fd, f.second.data(), f.second.size(), cfg.timeout_s * 1000)) { std::lock_guard<std::mutex> g(wmu); gone = true; outq.clear(); }
		}
	}
	void error(uint64_t id, sk_status st, const std::string &msg, const char *detail = nullptr)
	{
		Out o; o.i32((int32_t)st); o.str(msg); o.str(detail);
		send(M_ERROR, id, o.b);
	}
	void error_last(uint64_t id, sk_status st, const char *what)
	{
		const sk_error *e = sk_last_error();
		std::string m = std::string("skein-node ") + cfg.name + ": " + what + (e && e->status != SK_OK && e->message ? std::string(": ") + e->message : std::string());
		error(id, e && e->status != SK_OK ? e->status : st, m, e && e->status != SK_OK ? e->detail : nullptr);
	}
	Tensor take_tensor(uint64_t h) { std::lock_guard<std::mutex> g(mu); auto it = tensors.find(h); return it == tensors.end() ? Tensor() : it->second; }
	void put_tensor(uint64_t h, DLManagedTensorVersioned *t, int dev, uint64_t bytes)
	{
		std::lock_guard<std::mutex> g(mu);
		auto it = tensors.find(h);
		if (it != tensors.end()) { if (it->second.t) it->second.t->deleter(it->second.t); budget_give(it->second.bytes); }
		tensors[h] = Tensor{ t, dev, bytes };
	}
};

void run_task(const std::shared_ptr<Client> &c, uint64_t id, std::string body);
/* SKEIN_NODE_TRACE=1: every input of a run that comes from the client and every result that goes to it, of 1 kB or more (what a step moves over the wire) */
bool trace_runs() { static const bool t = getenv("SKEIN_NODE_TRACE") != nullptr; return t; }
std::string shape_str(const std::vector<int64_t> &sh) { std::string r = "["; for (size_t i = 0; i < sh.size(); i++) r += (i ? "," : "") + std::to_string(sh[i]); return r + "]"; }

/* a captured tensor of a COMPILE: a view of a file here, or the bytes the client sent */
bool get_param(Client &c, In &in, Plan &P, std::string &why)
{
	Meta md = get_meta(in);
	uint32_t ns = in.u32();
	std::vector<int64_t> strides;
	for (uint32_t k = 0; k < ns; k++) strides.push_back(in.i64());
	uint8_t kind = in.u8();
	if (kind == 1) {   /* a view of a file */
		std::string path = in.str(); uint64_t off = in.u64(), size = in.u64(); std::string sample = in.str(), full = in.str();
		std::shared_ptr<Mapped> f = find_file(path, size, sample, full, why);
		if (!f) return false;
		uint64_t span = meta_bytes(md);
		if (off > f->size || span > f->size - off) { why = "a captured tensor past the end of " + path + " (offset " + std::to_string(off) + ", " + std::to_string(span) + " bytes, file " + std::to_string(f->size) + ")"; return false; }
		std::shared_ptr<DLManagedTensorVersioned> t(file_view(f, off, md, strides), [](DLManagedTensorVersioned *m) { m->deleter(m); });
		P.params.push_back(t);
		P.paths.push_back(f->path); P.offsets.push_back(off);
		return true;
	}
	if (kind == 2) {   /* (ternary round 5) a tensor the client folded: its recipe, computed here from this machine's own files (sk_program_evaluate) */
		std::unique_ptr<Program> R(new Program);
		get_program(in, *R);
		Plan sub;
		for (uint32_t k = 0; k < R->p.nparams; k++) if (!get_param(c, in, sub, why)) return false;
		HashOut hk; put_program(hk, &R->p);
		std::string key = "recipe:" + std::to_string(hk.h);
		for (auto &t : sub.params) { const DLTensor &d = t->dl_tensor; key += ':' + std::to_string((uintptr_t)d.data) + '+' + std::to_string(d.byte_offset); for (int a = 0; a < d.ndim; a++) key += ',' + std::to_string(d.shape[a]); }
		std::shared_ptr<DLManagedTensorVersioned> t;
		std::lock_guard<std::mutex> g(derived_mu);   /* (held while it is computed: another compile of the same weights waits for it, not computes it again) */
		t = derived_by_key[key].lock();
		if (!t) {
			std::vector<const DLManagedTensorVersioned *> ptrs;
			for (auto &q : sub.params) ptrs.push_back(q.get());
			DLManagedTensorVersioned *out = nullptr;
			auto t0 = std::chrono::steady_clock::now();
			if (sk_program_evaluate(&R->p, ptrs.data(), &out) != SK_OK) {
				const sk_error *e = sk_last_error();
				why = std::string("skein-node ") + cfg.name + ": a folded tensor's recipe did not compute: " + (e && e->message ? e->message : "?");
				return false;
			}
			t.reset(out, [](DLManagedTensorVersioned *m) { m->deleter(m); });
			bool same = md.shape.size() == (size_t)out->dl_tensor.ndim && md.dtype.code == out->dl_tensor.dtype.code && md.dtype.bits == out->dl_tensor.dtype.bits;
			for (int a = 0; same && a < out->dl_tensor.ndim; a++) same = md.shape[a] == out->dl_tensor.shape[a];
			if (!same) { why = "a folded tensor's recipe computed another dtype or shape than the client's"; return false; }
			derived_by_key[key] = t;
			say("derived a folded tensor from its recipe (%u steps over %u tensors): %.1f MB in %.0f ms", R->p.nsteps, R->p.nparams, meta_bytes(md) / 1e6,
				std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
		}
		P.params.push_back(t);
		P.paths.push_back(""); P.offsets.push_back(0);
		return true;
	}
	uint64_t n; const char *b = in.bytes(&n);
	if (n != meta_bytes(md)) { why = "a captured tensor of the wrong size"; return false; }
	if (n > cfg.max_inline) { why = "skein-node " + cfg.name + ": a captured tensor of " + gb(n) + " that is not a view of a file (past --max-inline " + gb(cfg.max_inline) + "): weights are never sent over the link"; return false; }
	Sha256 s; s.add(&md.dtype, sizeof md.dtype); for (int64_t d : md.shape) s.add(&d, 8); s.add(b, (size_t)n);
	uint8_t d[32]; s.done(d);
	std::string key = hex(d, 32);
	std::shared_ptr<DLManagedTensorVersioned> t;
	{
		std::lock_guard<std::mutex> g(inline_mu);
		t = inline_by_hash[key].lock();
		if (!t) { t.reset(host_tensor(md, b), [](DLManagedTensorVersioned *m) { m->deleter(m); }); inline_by_hash[key] = t; }
	}
	P.params.push_back(t);
	P.paths.push_back(""); P.offsets.push_back(0);
	return true;
}

void compile_task(const std::shared_ptr<Client> &cp, uint64_t id, std::shared_ptr<Plan> P, uint64_t plan_id)
{
	Client &c = *cp;
	sk_program &p = P->prog->p;
	for (size_t i = 0; i < P->paths.size(); i++) P->path_ptrs.push_back(P->paths[i].empty() ? nullptr : P->paths[i].c_str());
	for (auto &t : P->params) P->param_ptrs.push_back(t.get());
	if (be->flags & SK_BACKEND_CONST_PARAMS) { p.params = P->param_ptrs.data(); p.param_paths = P->path_ptrs.data(); p.param_offsets = P->offsets.data(); }
	std::vector<const char *> o;
	for (const std::string &s : P->options) o.push_back(s.c_str());
	void *plan = nullptr;
	auto tc0 = std::chrono::steady_clock::now();
	if (be->compile(be->state, &p, o.data(), o.size(), &plan) != SK_OK) { c.error_last(id, SK_E_BACKEND, "compile"); return; }
	double compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
	if (trace_runs()) { std::string in; for (uint32_t k = 0; k < p.nsteps; k++) if (p.steps[k].kind == SK_STEP_INPUT && p.steps[k].ndim > 0 && in.size() < 120) { in += " ["; for (int d = 0; d < p.steps[k].ndim; d++) in += (d ? "," : "") + std::to_string(p.steps[k].dims[d]); in += "]"; } say("compile of plan %llu: %u steps, request read in %.0f ms, the backend compiled it in %.0f ms; inputs%s", (unsigned long long)plan_id, p.nsteps, P->parse_ms, compile_ms, in.c_str()); }
	uint64_t mem = 0, shared = 0;
	if (be->plan_memory) be->plan_memory(be->state, plan, &mem);
	if (be->plan_memory_shared) be->plan_memory_shared(be->state, plan, &shared);
	std::string why;
	{
		sk_plan_memory m;
		memset(&m, 0, sizeof m);
		m.struct_size = sizeof m;
		if (be->struct_size >= offsetof(sk_backend, plan_memory_kinds) + sizeof be->plan_memory_kinds && be->plan_memory_kinds && be->plan_memory_kinds(be->state, plan, &m) == SK_OK) {
			uint64_t wsum = 0;
			for (size_t i = 0; i < m.nweights; i++) { P->wids.push_back({ m.weight_ids[i], m.weight_bytes[i] }); wsum += m.weight_bytes[i]; }
			mem = mem > wsum ? mem - wsum : 0;
		}
	}
	if (!budget_take_plan(mem, P->wids, why)) { be->free_plan(be->state, plan); c.error(id, SK_E_OUT_OF_MEMORY, why); return; }
	P->plan = plan; P->mem = mem;
	{ std::lock_guard<std::mutex> g(c.mu); c.plans[plan_id] = P; }
	Out r;
	r.u64(mem); r.u64(shared);
	sk_plan_memory k{}; k.struct_size = sizeof k;
	bool kinds = be->plan_memory_kinds && be->plan_memory_kinds(be->state, plan, &k) == SK_OK;
	r.u8(kinds);
	if (kinds) { r.u64(k.weights); r.u64(k.working); r.u64(k.nweights); for (size_t i = 0; i < k.nweights; i++) { r.u64(k.weight_ids[i]); r.u64(k.weight_bytes[i]); } r.u8(k.resident); }
	char info[8192] = "";
	if (be->plan_info) be->plan_info(be->state, plan, info, sizeof info);
	r.str(info);
	c.send(M_OK, id, r.b);
}

/* a request, on the receiving thread: cheap ones answered here, the rest queued on their device's worker */
void handle(const std::shared_ptr<Client> &cp, Frame &f)
{
	Client &c = *cp;
	uint64_t id = f.id;
	try {
		In in(f.body.data(), f.body.size());
		switch (f.type) {
		case M_PING: c.send(M_PONG, id, ""); return;
		case M_SUPPORTS: {
			auto ts0 = std::chrono::steady_clock::now();
			Program P; get_program(in, P);
			char why[1024] = "";
			bool ok = !be->supports || be->supports(be->state, &P.p, why, sizeof why);
			if (trace_runs()) say("supports of a program of %u steps: %.0f ms", P.p.nsteps, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count());
			if (!ok) say("%s: ERROR: the backend does not take a program of %u steps: %s%s", c.peer.c_str(), P.p.nsteps, why, strstr(why, "ggml refused the shapes") ? " (a ggml assert caught while translating: a bug to report, not a normal refusal)" : "");
			Out o; o.u8(ok); o.str(why); c.send(M_OK, id, o.b); return;
		}
		case M_CLAIMS: {
			auto tk0 = std::chrono::steady_clock::now();
			Program P; get_program(in, P);
			uint32_t n = in.u32();
			Out o; o.u32(n);
			for (uint32_t k = 0; k < n; k++) {
				uint32_t s = in.u32();
				char why[512] = "";
				bool ok = be->claims && s < P.p.nsteps && be->claims(be->state, &P.p, s, why, sizeof why);
				o.u8(ok); o.str(why);
			}
			if (trace_runs()) say("claims of %u steps of a program of %u steps: %.0f ms", n, P.p.nsteps, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tk0).count());
			c.send(M_OK, id, o.b); return;
		}
		case M_UNITS: {
			Program P; get_program(in, P);
			std::vector<int32_t> u(P.p.nsteps, -1);
			if (be->units) be->units(be->state, &P.p, u.data());
			Out o; o.u32((uint32_t)u.size()); for (int32_t x : u) o.i32(x); c.send(M_OK, id, o.b); return;
		}
		case M_COMPILE: {
			auto tp0 = std::chrono::steady_clock::now();
			uint64_t plan_id = in.u64();
			std::shared_ptr<Plan> P(new Plan);
			P->prog.reset(new Program);
			get_program(in, *P->prog);
			uint32_t no = in.u32();
			for (uint32_t k = 0; k < no; k++) P->options.push_back(in.str());
			uint32_t np = in.u32();
			if (np != P->prog->p.nparams) { c.error(id, SK_E_INVALID_ARGUMENT, "a compile whose captured tensors do not match its program"); return; }
			std::string why;
			for (uint32_t k = 0; k < np; k++) if (!get_param(c, in, *P, why)) { c.error(id, SK_E_IO, why); return; }
			int d = option_dev(P->options);
			if (d < 0) { c.error(id, SK_E_DEVICE, "skein-node " + cfg.name + ": a compile that names none of its devices"); return; }
			P->dev = d;
			P->parse_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
			c.busy++;
			workers[d]->push([cp, id, P, plan_id] { compile_task(cp, id, P, plan_id); cp->busy--; });
			return;
		}
		case M_FREE_PLAN: {
			uint64_t pid = in.u64();
			std::shared_ptr<Plan> P;
			{ std::lock_guard<std::mutex> g(c.mu); auto it = c.plans.find(pid); if (it != c.plans.end()) { P = it->second; c.plans.erase(it); } }
			if (P) { c.busy++; workers[P->dev]->push([cp, P] { be->free_plan(be->state, P->plan); budget_give_plan(P->mem, P->wids); cp->busy--; }); }
			return;
		}
		case M_RUN: {
			uint64_t pid = in.u64();
			std::shared_ptr<Plan> P;
			{ std::lock_guard<std::mutex> g(c.mu); auto it = c.plans.find(pid); if (it != c.plans.end()) P = it->second; }
			if (!P) { c.error(id, SK_E_STATE, "skein-node " + cfg.name + ": a run of a plan it does not have"); return; }
			c.busy++;
			workers[P->dev]->push([cp, id, body = std::move(f.body)]() mutable { run_task(cp, id, std::move(body)); cp->busy--; });
			return;
		}
		case M_PUT: {   /* a new tensor on a device: the client's handle, the device, its bytes (no reply: an error says so on the tensor's use) */
			uint64_t h = in.u64(); uint32_t d = in.u32();
			Meta md = get_meta(in);
			bool zero = in.u8();   /* (zeros: not sent) */
			uint64_t n = meta_bytes(md); const char *b = nullptr;
			if (!zero) { uint64_t got; b = in.bytes(&got); if (got != n) n = UINT64_MAX; }
			if (d >= devs.size() || n == UINT64_MAX) { c.error(id, SK_E_INVALID_ARGUMENT, "a tensor of the wrong size or device"); return; }
			DLManagedTensorVersioned *host = host_tensor(md, b);
			if (zero) memset(host->dl_tensor.data, 0, (size_t)n);
			c.busy++;
			workers[d]->push([cp, id, h, d, host, n] {
				DLManagedTensorVersioned *t = nullptr;
				std::string why;
				if (!budget_take(n, why)) { cp->error(id, SK_E_OUT_OF_MEMORY, why); }
				else if (!be->transfer || be->transfer(be->state, host, devs[d].name, &t) != SK_OK) { budget_give(n); cp->error_last(id, SK_E_BACKEND, "a tensor to its device"); }
				else cp->put_tensor(h, t, (int)d, n);
				host->deleter(host);
				cp->busy--;
			});
			return;
		}
		case M_GET: {
			uint64_t h = in.u64();
			Tensor t = c.take_tensor(h);
			if (!t.t) { c.error(id, SK_E_STATE, "skein-node " + cfg.name + ": no tensor " + std::to_string(h) + " (freed, or its making failed)"); return; }
			c.busy++;
			workers[t.dev >= 0 ? t.dev : 0]->push([cp, id, h] {
				Tensor t = cp->take_tensor(h);
				DLManagedTensorVersioned *host = nullptr;
				if (!t.t) cp->error(id, SK_E_STATE, "skein-node: the tensor was freed");
				else if (t.t->dl_tensor.device.device_type == kDLCPU) host = nullptr;
				else if (!be->transfer || be->transfer(be->state, t.t, "cpu", &host) != SK_OK) { cp->error_last(id, SK_E_BACKEND, "a tensor to the host"); cp->busy--; return; }
				if (t.t) {
					const DLTensor &x = host ? host->dl_tensor : t.t->dl_tensor;
					Out o; put_meta(o, x);
					std::vector<char> d((size_t)nbytes(x)); strided_copy(x, d.data(), true); o.bytes(d.data(), d.size());
					cp->send(M_OK, id, o.b);
				}
				if (host) host->deleter(host);
				cp->busy--;
			});
			return;
		}
		case M_FREE: {
			uint64_t h = in.u64();
			Tensor t;
			{ std::lock_guard<std::mutex> g(c.mu); auto it = c.tensors.find(h); if (it != c.tensors.end()) { t = it->second; c.tensors.erase(it); } }
			if (t.t) { c.busy++; workers[t.dev >= 0 ? t.dev : 0]->push([cp, t] { t.t->deleter(t.t); budget_give(t.bytes); cp->busy--; }); }
			return;
		}
		case M_COPY: {   /* into an existing tensor: from another of the node's (kind 0) or from bytes (kind 1) */
			uint64_t dst = in.u64(); uint8_t kind = in.u8();
			Tensor d = c.take_tensor(dst);
			if (!d.t) { c.error(id, SK_E_STATE, "skein-node: a copy into a tensor it does not have"); return; }
			DLManagedTensorVersioned *src = nullptr; uint64_t sh = 0;
			if (kind == 0) sh = in.u64();
			else { Meta md = get_meta(in); uint64_t n; const char *b = in.bytes(&n); if (n != meta_bytes(md)) { c.error(id, SK_E_INVALID_ARGUMENT, "a copy of the wrong size"); return; } src = host_tensor(md, b); }
			c.busy++;
			workers[d.dev >= 0 ? d.dev : 0]->push([cp, id, dst, kind, sh, src] {
				Tensor d = cp->take_tensor(dst), s = kind == 0 ? cp->take_tensor(sh) : Tensor();
				const DLManagedTensorVersioned *from = kind == 0 ? s.t : src;
				if (!d.t || !from) cp->error(id, SK_E_STATE, "skein-node: a copy of a tensor it does not have");
				else if (!be->copy || be->copy(be->state, d.t, from) != SK_OK) cp->error_last(id, SK_E_BACKEND, "a copy");
				else cp->send(M_OK, id, "");
				if (src) src->deleter(src);
				cp->busy--;
			});
			return;
		}
		case M_STATS: {
			Out o;
			{ std::lock_guard<std::mutex> g(budget_mu); o.u64(held); o.u64(cfg.memory); }
			c.send(M_OK, id, o.b); return;
		}
		default: c.error(id, SK_E_INVALID_ARGUMENT, "skein-node: an unknown request " + std::to_string(f.type)); return;
		}
	} catch (const std::exception &e) {
		c.error(id, SK_E_INVALID_ARGUMENT, std::string("skein-node ") + cfg.name + ": a malformed request: " + e.what());
	}
}

/* a run: inputs (a tensor here, or bytes), scalars, and per result: kept here under the client's handle, or sent back; into a tensor here */
void run_task(const std::shared_ptr<Client> &cp, uint64_t id, std::string body)
{
	Client &c = *cp;
	try {
		In in(body.data(), body.size());
		uint64_t pid = in.u64();
		std::shared_ptr<Plan> P;
		{ std::lock_guard<std::mutex> g(c.mu); auto it = c.plans.find(pid); if (it != c.plans.end()) P = it->second; }
		if (!P) { c.error(id, SK_E_STATE, "skein-node: the plan was freed"); return; }
		const sk_program &p = P->prog->p;
		uint32_t ni = in.u32();
		if (ni != p.ninputs) { c.error(id, SK_E_INVALID_ARGUMENT, "a run whose inputs do not match its plan"); return; }
		std::vector<DLManagedTensorVersioned *> own;
		std::vector<const DLManagedTensorVersioned *> ins(ni, nullptr);
		auto cleanup = [&] { for (DLManagedTensorVersioned *m : own) m->deleter(m); };
		for (uint32_t k = 0; k < ni; k++) {
			uint8_t kind = in.u8();
			if (kind == 0) { Tensor t = c.take_tensor(in.u64()); if (!t.t) { cleanup(); c.error(id, SK_E_STATE, "skein-node: a run reads a tensor it does not have (freed, or its making failed)"); return; } ins[k] = t.t; }
			else if (kind == 1) { Meta md = get_meta(in); uint64_t n; const char *b = in.bytes(&n); if (trace_runs() && n >= 1024) say("run of plan %llu: input %u from the client, %llu bytes, shape %s", (unsigned long long)pid, k, (unsigned long long)n, shape_str(md.shape).c_str()); if (n != meta_bytes(md)) { cleanup(); c.error(id, SK_E_INVALID_ARGUMENT, "an input of the wrong size"); return; } own.push_back(host_tensor(md, b)); ins[k] = own.back(); }
			else if (kind == 4) {   /* a view of a tensor here (a pipeline piece's rows): its byte offset, shape and strides over the tensor's memory */
				Tensor t = c.take_tensor(in.u64()); uint64_t off = in.u64(); Meta md = get_meta(in); uint32_t nst = in.u32(); std::vector<int64_t> st; for (uint32_t q = 0; q < nst; q++) st.push_back(in.i64());
				if (!t.t) { cleanup(); c.error(id, SK_E_STATE, "skein-node: a run reads a tensor it does not have"); return; }
				own.push_back(view_of(t.t, off, md, st)); ins[k] = own.back();
			}
		}
		uint32_t ns = in.u32();
		std::vector<sk_scalar> sc(ns);
		for (uint32_t k = 0; k < ns; k++) { sc[k].i = in.i64(); sc[k].d = in.f64(); }
		uint32_t no = in.u32();
		if (no != p.noutputs) { cleanup(); c.error(id, SK_E_INVALID_ARGUMENT, "a run whose results do not match its plan"); return; }
		std::vector<DLManagedTensorVersioned *> outs(no, nullptr);
		std::vector<uint8_t> okind(no); std::vector<uint64_t> oh(no, 0);
		for (uint32_t k = 0; k < no; k++) {
			okind[k] = in.u8();
			if (okind[k] == 0) oh[k] = in.u64();   /* a new result: kept here as this handle (sent back when it is host memory) */
			else if (okind[k] == 2) { oh[k] = in.u64(); Tensor t = c.take_tensor(oh[k]); if (!t.t) { cleanup(); c.error(id, SK_E_STATE, "skein-node: a run writes into a tensor it does not have"); return; } outs[k] = t.t; }
			else if (okind[k] == 3) { Meta md = get_meta(in); own.push_back(host_tensor(md, nullptr)); outs[k] = own.back(); }
		}
		std::vector<DLManagedTensorVersioned *> given = outs;
		sk_status st = be->run(be->state, P->plan, P->param_ptrs.data(), ins.data(), sc.data(), outs.data());
		if (st != SK_OK) { cleanup(); c.error_last(id, st, "a run"); return; }
		Out o;
		o.u32(no);
		for (uint32_t k = 0; k < no; k++) {
			DLManagedTensorVersioned *t = outs[k];
			if (okind[k] == 0 && t && t->dl_tensor.device.device_type != kDLCPU) {
				uint64_t n = nbytes(t->dl_tensor);
				std::string why;
				if (!budget_take(n, why)) { t->deleter(t); o.u8(9); o.str(why); continue; }
				o.u8(0); put_meta(o, t->dl_tensor);
				c.put_tensor(oh[k], t, P->dev, n);
			} else if ((okind[k] == 0 || okind[k] == 3) && t) {
				if (trace_runs() && nbytes(t->dl_tensor) >= 1024) say("run of plan %llu: result %u to the client, %llu bytes", (unsigned long long)pid, k, (unsigned long long)nbytes(t->dl_tensor));
				o.u8(1); put_meta(o, t->dl_tensor);
				std::vector<char> d((size_t)nbytes(t->dl_tensor)); strided_copy(t->dl_tensor, d.data(), true); o.bytes(d.data(), d.size());
				if (okind[k] == 0) t->deleter(t);
			} else o.u8(2);   /* (written into the tensor here) */
		}
		cleanup();
		c.send(M_OK, id, o.b);
	} catch (const std::exception &e) {
		c.error(id, SK_E_INVALID_ARGUMENT, std::string("skein-node: a malformed run: ") + e.what());
	}
}

/* everything a client held: freed on its device workers, after the tasks it queued */
void drop_client(const std::shared_ptr<Client> &cp)
{
	std::unordered_map<uint64_t, std::shared_ptr<Plan>> plans;
	std::unordered_map<uint64_t, Tensor> tensors;
	{ std::lock_guard<std::mutex> g(cp->mu); plans.swap(cp->plans); tensors.swap(cp->tensors); }
	for (auto &e : tensors) { Tensor t = e.second; if (t.t) workers[t.dev >= 0 ? t.dev : 0]->push([t] { t.t->deleter(t.t); budget_give(t.bytes); }); }
	for (auto &e : plans) { std::shared_ptr<Plan> P = e.second; workers[P->dev]->push([P] { be->free_plan(be->state, P->plan); budget_give_plan(P->mem, P->wids); }); }
}

void serve(int fd, std::string peer)
{
	std::shared_ptr<Client> cp(new Client);
	cp->fd = fd; cp->peer = peer;
	uint8_t nonce[32];
	{ int r = open("/dev/urandom", O_RDONLY | O_CLOEXEC); ssize_t got = r >= 0 ? read(r, nonce, 32) : -1; if (r >= 0) close(r); if (got != 32) { close(fd); return; } }
	cp->sender = std::thread([cp] { cp->send_loop(); });
	auto finish = [&] { { std::lock_guard<std::mutex> g(cp->wmu); cp->stop_sender = true; } cp->wcv.notify_one(); cp->sender.join(); close(fd); };
	Out h; h.u32(PROTOCOL); h.raw(nonce, 32); h.str(cfg.name);
	cp->send(M_HELLO, 0, h.b);
	Frame f;
	if (!read_frame(fd, f, 5000, 5000) || f.type != M_AUTH) { say("%s: no authentication within 5 s: dropped", peer.c_str()); finish(); return; }
	try {
		In in(f.body.data(), f.body.size());
		uint32_t v = in.u32();
		const char *mac = in.raw(32);
		uint8_t want[32];
		std::string msg((const char *)nonce, 32); msg += "skein-node";
		hmac_sha256(secret, msg.data(), msg.size(), want);
		if (v != PROTOCOL) { cp->error(0, SK_E_STATE, "skein-node " + cfg.name + " speaks protocol " + std::to_string(PROTOCOL) + ", the client " + std::to_string(v) + ": update the older side"); finish(); return; }
		if (!same32(want, (const uint8_t *)mac)) { say("%s: wrong secret: refused", peer.c_str()); cp->error(0, SK_E_STATE, "skein-node " + cfg.name + " refused the connection: the shared secret differs"); finish(); return; }
	} catch (...) { finish(); return; }
	Out w;
	w.str(cfg.name); w.str(be->name); w.u32(be->flags); w.u64(cfg.memory);
	w.u32((uint32_t)devs.size());
	for (const sk_backend_device &d : devs) { w.str(d.name); w.str(d.physical_id); w.u64(d.memory_bytes); w.u8(d.host_accessible); w.u32(d.flags); w.u32(d.kind); w.u64(d.free_memory); }
	cp->send(M_WELCOME, 0, w.b);
	say("%s: connected", peer.c_str());
	while (!cp->gone) {
		Frame r;
		if (!read_frame(fd, r, cfg.timeout_s * 1000, cfg.timeout_s * 1000)) break;
		cp->bytes_in += r.body.size() + 13;
		cp->by_type[r.type & 31] += r.body.size() + 13;
		if (r.type == M_COMPILE) cp->n_compiles++;
		else if (r.type == M_RUN) cp->n_runs++;
		handle(cp, r);
	}
	{ std::lock_guard<std::mutex> g(cp->wmu); cp->gone = true; cp->outq.clear(); }
	shutdown(fd, SHUT_RDWR);
	/* (what is queued for it runs first: its tasks hold it; then its plans and tensors go) */
	while (cp->busy > 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
	drop_client(cp);
	{ std::string bt; for (int t = 0; t < 32; t++) if (cp->by_type[t]) bt += " " + std::to_string(t) + ":" + std::to_string(cp->by_type[t] / 1000) + "kB"; say("%s: received by type:%s", peer.c_str(), bt.c_str()); }
	for (auto &w : workers) { std::mutex m; std::condition_variable cv; bool done = false; w->push([&] { std::lock_guard<std::mutex> g(m); done = true; cv.notify_one(); }); std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return done; }); }
	finish();
	say("%s: gone after %llu compiles and %llu runs (%.1f MB in, %.1f MB out); everything it held is freed (%s held now)", peer.c_str(), (unsigned long long)cp->n_compiles,
		(unsigned long long)cp->n_runs, cp->bytes_in / 1e6, cp->bytes_out / 1e6, gb(held).c_str());
}

void read_config(const std::string &path)
{
	FILE *f = fopen(path.c_str(), "r");
	if (!f) { fprintf(stderr, "skein-node: cannot read %s\n", path.c_str()); exit(2); }
	char line[4096];
	while (fgets(line, sizeof line, f)) {
		std::string s = line;
		size_t h = s.find('#'); if (h != std::string::npos) s = s.substr(0, h);
		size_t e = s.find('='); if (e == std::string::npos) continue;
		auto trim = [](std::string x) { while (!x.empty() && isspace((unsigned char)x.back())) x.pop_back(); size_t a = 0; while (a < x.size() && isspace((unsigned char)x[a])) a++; return x.substr(a); };
		std::string k = trim(s.substr(0, e)), v = trim(s.substr(e + 1));
		if (k == "listen") cfg.listen = v; else if (k == "secret") cfg.secret_file = v; else if (k == "name") cfg.name = v;
		else if (k == "models") cfg.models.push_back(v); else if (k == "memory") cfg.memory = parse_bytes(v); else if (k == "backend") cfg.backend = v;
		else if (k == "timeout") cfg.timeout_s = atoi(v.c_str()); else if (k == "max-inline") cfg.max_inline = parse_bytes(v);
		else { fprintf(stderr, "skein-node: %s: unknown key '%s'\n", path.c_str(), k.c_str()); exit(2); }
	}
	fclose(f);
}

} // namespace

int main(int argc, char **argv)
{
	for (int i = 1; i < argc; i++) {
		std::string a = argv[i];
		auto val = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "skein-node: %s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
		if (a == "--config") read_config(val());
		else if (a == "--listen") cfg.listen = val(); else if (a == "--secret") cfg.secret_file = val(); else if (a == "--name") cfg.name = val();
		else if (a == "--models") cfg.models.push_back(val()); else if (a == "--memory") cfg.memory = parse_bytes(val()); else if (a == "--backend") cfg.backend = val();
		else if (a == "--timeout") cfg.timeout_s = atoi(val().c_str()); else if (a == "--max-inline") cfg.max_inline = parse_bytes(val());
		else if (a == "--verify-weights") cfg.verify = true; else if (a == "--link-delay-us") cfg.link_delay_us = atoll(val().c_str());
		else if (a == "--help" || a == "-h") { fprintf(stderr, "usage: skein-node --secret FILE --models DIR [--models DIR]... [--listen 127.0.0.1:7341] [--name NAME] [--memory 46G] [--backend ggml] [--timeout 15] [--max-inline 64M] [--verify-weights] [--link-delay-us N] [--config FILE]\n"); return 0; }
		else { fprintf(stderr, "skein-node: unknown option %s (--help)\n", a.c_str()); return 2; }
	}
	if (cfg.secret_file.empty()) { fprintf(stderr, "skein-node: --secret FILE is required (the shared secret clients prove they know)\n"); return 2; }
	secret = read_secret(cfg.secret_file);
	if (secret.size() < 16) { fprintf(stderr, "skein-node: the secret in %s is missing or shorter than 16 bytes\n", cfg.secret_file.c_str()); return 2; }
	if (cfg.models.empty()) { fprintf(stderr, "skein-node: --models DIR is required: the node serves weight files from its model directories only\n"); return 2; }
	for (std::string &d : cfg.models) {
		char *r = realpath(d.c_str(), nullptr);
		struct stat st;
		if (!r || stat(r, &st) || !S_ISDIR(st.st_mode)) { fprintf(stderr, "skein-node: --models %s is not a directory\n", d.c_str()); free(r); return 2; }
		d = r; free(r);
		while (d.size() > 1 && d.back() == '/') d.pop_back();
	}
	if (cfg.timeout_s < 2) cfg.timeout_s = 2;
	if (cfg.name.empty()) { char h[256] = "node"; gethostname(h, sizeof h - 1); cfg.name = h; }
	signal(SIGPIPE, SIG_IGN);
	be = sk_backend_get(cfg.backend.c_str());
	if (!be) { fprintf(stderr, "skein-node: no backend '%s' (its plugin: SKEIN_PLUGIN_PATH)\n", cfg.backend.c_str()); return 2; }
	const sk_backend_device *ds = nullptr; size_t nd = 0;
	if (!be->devices || be->devices(be->state, &ds, &nd) != SK_OK || !nd) { fprintf(stderr, "skein-node: the backend '%s' has no devices\n", cfg.backend.c_str()); return 2; }
	size_t sz = ds[0].struct_size ? ds[0].struct_size : sizeof(sk_backend_device);
	uint64_t total = 0;
	for (size_t i = 0; i < nd; i++) { sk_backend_device d{}; memcpy(&d, (const char *)ds + i * sz, std::min(sz, sizeof d)); devs.push_back(d); total += d.memory_bytes; }
	for (size_t i = 0; i < devs.size(); i++) { workers.emplace_back(new Worker); Worker *w = workers.back().get(); w->t = std::thread([w] { w->loop(); }); w->t.detach(); }
	std::string host, port;
	if (!split_addr(cfg.listen, host, port)) { fprintf(stderr, "skein-node: --listen is host:port, not '%s'\n", cfg.listen.c_str()); return 2; }
	struct addrinfo hints = {}, *res = nullptr;
	hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
	if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) || !res) { fprintf(stderr, "skein-node: cannot resolve %s\n", cfg.listen.c_str()); return 2; }
	int ls = socket(res->ai_family, SOCK_STREAM | SOCK_CLOEXEC, 0), one = 1;
	setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
	if (ls < 0 || bind(ls, res->ai_addr, res->ai_addrlen) || listen(ls, 16)) { fprintf(stderr, "skein-node: cannot listen on %s: %s\n", cfg.listen.c_str(), strerror(errno)); return 2; }
	freeaddrinfo(res);
	say("'%s' listening on %s; backend %s, %zu device(s):", cfg.name.c_str(), cfg.listen.c_str(), be->name, devs.size());
	for (const sk_backend_device &d : devs) say("  %s (%s)", d.name, gb(d.memory_bytes).c_str());
	{ std::string ms; for (const std::string &d : cfg.models) ms += (ms.empty() ? "" : ", ") + d; say("memory budget %s; weight files served only from %s", cfg.memory ? gb(cfg.memory).c_str() : "none (the devices' memory)", ms.c_str()); }
	if (!cfg.memory) cfg.memory = 0;
	for (;;) {
		struct sockaddr_storage sa; socklen_t sl = sizeof sa;
		int fd = accept(ls, (struct sockaddr *)&sa, &sl);
		if (fd >= 0) fcntl(fd, F_SETFD, FD_CLOEXEC);
		if (fd < 0) { if (errno == EINTR) continue; std::this_thread::sleep_for(std::chrono::milliseconds(100)); continue; }
		tune_socket(fd);
		char hb[NI_MAXHOST] = "?", pb[NI_MAXSERV] = "?";
		getnameinfo((struct sockaddr *)&sa, sl, hb, sizeof hb, pb, sizeof pb, NI_NUMERICHOST | NI_NUMERICSERV);
		std::string peer = std::string(hb) + ":" + pb;
		std::thread(serve, fd, peer).detach();
	}
}
