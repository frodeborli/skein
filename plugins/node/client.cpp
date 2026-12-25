// SPDX-License-Identifier: MIT OR Apache-2.0
/* The backend "node" (round 104): the devices of a skein-node (tools/skein-node) as devices of this process. A stage placed on one compiles
 * there once (its program travels once; its weights never: the node maps its own copy of each file) and each run sends only the plan's id, its
 * activations (or the ids of tensors that stay on the node: slot pools, results the next pass reads) and scalars. Runs pipeline: run_async
 * sends at once and returns, and the next pass's activations go out while the node computes this one.
 *
 * SKEIN_NODE=host:port (one node), SKEIN_NODE_SECRET=<file with the shared secret>. The connection is made when the plugin loads (a node that
 * cannot be reached: a warning, no devices). A node that goes quiet (no reply to the heartbeat for SKEIN_NODE_TIMEOUT seconds, default 15) or
 * whose connection breaks is gone: every call in flight fails with SK_E_DEVICE naming it, and so does every later one (no reconnecting yet).
 * Devices are named "<node name>/<its device>" (e.g. "black/ggml-cuda:0"); their physical ids "node:<node name>/<its physical id>". */
#include "wire.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <cstdarg>

using namespace node;

namespace {

const sk_host_api *host;
constexpr int DEV_BASE = 300;   /* (DLPack kDLExtDev ids: ggml 100+, pjrt 200+, node 300+; php-skein's Skein\\node\\Device) */
sk_status failf(sk_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
sk_status failf(sk_status st, const char *fmt, ...)
{
	char b[2048]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
	return host->fail(st, b);
}

/* ---- the connection ---- */
struct Reply { bool done = false; Frame f; };
struct Conn {
	int fd = -1;
	std::string addr, name, backend_name, why_gone;
	uint32_t backend_flags = 0;
	uint64_t budget = 0;
	std::atomic<bool> gone{false};
	std::atomic<uint64_t> next_id{1};
	std::mutex wmu;
	std::mutex mu; std::condition_variable cv;
	std::unordered_map<uint64_t, std::shared_ptr<Reply>> waiting;
	std::unordered_map<uint64_t, std::function<void(const Frame *)>> callbacks;   /* (asynchronous runs: called with the reply, or null when the node is gone) */
	std::chrono::steady_clock::time_point last_heard;
	int timeout_ms = 15000;
	std::thread reader, beat;
	std::vector<sk_backend_device> devs;
	std::vector<std::string> dev_names, remote_names, phys;

	std::string gone_msg() { std::lock_guard<std::mutex> g(mu); return "the node " + name + " (" + addr + ") is gone: " + why_gone; }
	void die(const std::string &why)
	{
		std::unordered_map<uint64_t, std::function<void(const Frame *)>> cbs;
		{
			std::lock_guard<std::mutex> g(mu);
			if (gone) return;
			gone = true; why_gone = why;
			for (auto &w : waiting) w.second->done = true;
			cbs.swap(callbacks);
		}
		cv.notify_all();
		shutdown(fd, SHUT_RDWR);
		for (auto &c : cbs) c.second(nullptr);
		if (host) { std::string m = "skein node " + name + " (" + addr + ") is gone: " + why; host->log(SK_HINT_WARNING, m.c_str()); }
	}
	bool send(uint8_t type, uint64_t id, const std::string &payload)
	{
		std::string f = frame(type, id, payload);
		std::lock_guard<std::mutex> g(wmu);
		if (gone) return false;
		if (!write_all(fd, f.data(), f.size(), timeout_ms)) { die("a send did not complete within the timeout"); return false; }
		return true;
	}
	/* a request and its reply (waits for it; the node's heartbeat bounds the wait: a node that stops answering is gone) */
	bool call(uint8_t type, const std::string &payload, Frame &reply)
	{
		uint64_t id = next_id++;
		std::shared_ptr<Reply> r(new Reply);
		{ std::lock_guard<std::mutex> g(mu); if (gone) return false; waiting[id] = r; }
		if (!send(type, id, payload)) { std::lock_guard<std::mutex> g(mu); waiting.erase(id); return false; }
		std::unique_lock<std::mutex> l(mu);
		cv.wait(l, [&] { return r->done; });
		waiting.erase(id);
		if (gone && r->f.type == 0) return false;
		reply = std::move(r->f);
		return true;
	}
	void read_loop()
	{
		for (;;) {
			Frame f;
			if (!read_frame(fd, f, 1000, timeout_ms)) {
				if (gone) return;
				auto quiet = std::chrono::steady_clock::now() - last_heard;
				if (quiet > std::chrono::milliseconds(timeout_ms)) { die("no reply to the heartbeat for " + std::to_string(timeout_ms / 1000) + " s"); return; }
				/* (read_frame fails at once on a closed connection: told apart from a quiet one) */
				char c; ssize_t r = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
				if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) { die("the connection was closed"); return; }
				continue;
			}
			last_heard = std::chrono::steady_clock::now();
			if (f.type == M_PONG) continue;
			std::function<void(const Frame *)> cb;
			{
				std::lock_guard<std::mutex> g(mu);
				auto w = waiting.find(f.id);
				if (w != waiting.end()) { w->second->f = std::move(f); w->second->done = true; cv.notify_all(); continue; }
				auto c = callbacks.find(f.id);
				if (c != callbacks.end()) { cb = std::move(c->second); callbacks.erase(c); }
			}
			if (cb) cb(&f);
			else if (f.type == M_ERROR && host) {   /* (an error of something sent without waiting: a PUT, a FREE) */
				try { In in(f.body.data(), f.body.size()); in.i32(); std::string m = in.str(); host->log(SK_HINT_WARNING, m.c_str()); } catch (...) {}
			}
		}
	}
	void beat_loop()
	{
		while (!gone) {
			std::this_thread::sleep_for(std::chrono::milliseconds(std::max(200, timeout_ms / 10)));
			if (!gone) send(M_PING, 0, "");
		}
	}
};
Conn *conn = nullptr;

/* an ERROR reply as this thread's error */
sk_status reply_error(const Frame &f)
{
	try {
		In in(f.body.data(), f.body.size());
		sk_status st = (sk_status)in.i32();
		bool ok; std::string m = in.str(), d = in.str(&ok);
		if (ok && !d.empty() && host->fail_detail) return host->fail_detail(st, m.c_str(), d.c_str());
		return host->fail(st, m.c_str());
	} catch (...) { return failf(SK_E_BACKEND, "skein node %s: a malformed error reply", conn->name.c_str()); }
}
sk_status gone_error() { return host->fail(SK_E_DEVICE, conn->gone_msg().c_str()); }

/* ---- tensors that live on the node ---- */
struct Proxy {
	DLManagedTensorVersioned m{};
	uint64_t handle = 0; int dev = 0;
	std::vector<int64_t> shape;
	char tag = 0;   /* (its data pointer: this byte; the address is the proxy's identity) */
};
std::mutex px_mu;
std::unordered_map<const void *, Proxy *> proxies;   /* by data pointer */
std::atomic<uint64_t> next_handle{1};
Proxy *proxy_of(const DLTensor &t) { std::lock_guard<std::mutex> g(px_mu); auto it = proxies.find(t.data); return it == proxies.end() ? nullptr : it->second; }
DLManagedTensorVersioned *make_proxy(uint64_t handle, int dev, const Meta &md)
{
	Proxy *p = new Proxy;
	p->handle = handle; p->dev = dev; p->shape = md.shape;
	p->m.version = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
	p->m.manager_ctx = p;
	p->m.deleter = [](DLManagedTensorVersioned *m) {
		Proxy *p = (Proxy *)m->manager_ctx;
		{ std::lock_guard<std::mutex> g(px_mu); proxies.erase(&p->tag); }
		if (conn && !conn->gone) { Out o; o.u64(p->handle); conn->send(M_FREE, conn->next_id++, o.b); }
		delete p;
	};
	DLTensor &t = p->m.dl_tensor;
	t.data = &p->tag; t.device = { kDLExtDev, DEV_BASE + dev }; t.ndim = (int32_t)p->shape.size(); t.dtype = md.dtype; t.shape = p->shape.data(); t.strides = nullptr; t.byte_offset = 0;
	std::lock_guard<std::mutex> g(px_mu);
	proxies[&p->tag] = p;
	return &p->m;
}
/* a tensor of a run (an input, a destination): the node's tensor (a view of it: its byte offset, shape and strides) or bytes; false when it is
 * neither host memory nor the node's (another backend's device: libskein moves it first) */
bool put_operand(Out &o, const DLManagedTensorVersioned *m, bool as_input)
{
	const DLTensor &t = m->dl_tensor;
	if (Proxy *p = proxy_of(t)) {
		bool whole = t.byte_offset == 0 && contiguous(t) && (int)p->shape.size() == t.ndim && std::equal(p->shape.begin(), p->shape.end(), t.shape);
		if (whole) { o.u8(0); o.u64(p->handle); return true; }
		o.u8(4); o.u64(p->handle); o.u64(t.byte_offset); put_meta(o, t);
		o.u32(t.strides ? (uint32_t)t.ndim : 0); if (t.strides) for (int i = 0; i < t.ndim; i++) o.i64(t.strides[i]);
		return true;
	}
	if (t.device.device_type != kDLCPU && t.device.device_type != kDLCUDAHost) return false;
	if (as_input) { o.u8(1); put_meta(o, t); std::vector<char> d((size_t)nbytes(t)); strided_copy(t, d.data(), true); o.bytes(d.data(), d.size()); }
	else { o.u8(3); put_meta(o, t); }
	return true;
}

/* ---- weight files: their identity, computed once per file (path, size, modification time) ---- */
std::mutex id_mu;
std::map<std::string, std::pair<std::string, std::string>> ids;   /* key -> (sampled hash, full hash) */
bool file_identity(const std::string &path, uint64_t &size, std::string &sample, std::string &full)
{
	int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0) return false;
	struct stat st;
	if (fstat(fd, &st)) { close(fd); return false; }
#ifdef __APPLE__
	const struct timespec mt = st.st_mtimespec;
#else
	const struct timespec mt = st.st_mtim;
#endif
	size = (uint64_t)st.st_size;
	std::string key = path + "|" + std::to_string(size) + "|" + std::to_string(mt.tv_sec) + "." + std::to_string(mt.tv_nsec);
	bool want_full = getenv("SKEIN_NODE_VERIFY_WEIGHTS") && *getenv("SKEIN_NODE_VERIFY_WEIGHTS") == '1';
	std::lock_guard<std::mutex> g(id_mu);
	auto &e = ids[key];
	if (e.first.empty()) e.first = file_sample_hash(fd, size);
	if (want_full && e.second.empty()) e.second = file_full_hash(fd, size);
	close(fd);
	sample = e.first; full = e.second;
	return true;
}

/* ---- plans ---- */
struct Plan {
	uint64_t id = 0; int dev = 0;
	uint64_t mem = 0, shared = 0;
	bool kinds = false; uint64_t weights = 0, working = 0; std::vector<uint64_t> wids, wbytes; std::vector<uint64_t> droppable, hosted; bool resident = true;
	std::string info, dev_name;
	std::vector<const void *> params;   /* (the captured tensors it was compiled with: a run must pass the same) */
	uint32_t ninputs = 0, nscalars = 0, noutputs = 0;
};

/* the node's device an options list names, rewritten to the node's own name; -1: none named */
int rewrite_device(const char *const *options, size_t n, std::vector<std::string> &out)
{
	int dev = -1;
	for (size_t i = 0; i < n; i++) {
		std::string o = options[i];
		if (!o.compare(0, 7, "device=")) {
			std::string v = o.substr(7);
			if (v.size() >= 2 && v[0] == '"') v = v.substr(1, v.size() - 2);
			for (size_t k = 0; k < conn->dev_names.size(); k++) if (v == conn->dev_names[k]) { dev = (int)k; o = "device=\"" + conn->remote_names[k] + "\""; }
		}
		out.push_back(o);
	}
	return dev;
}

sk_status n_devices(void *, const sk_backend_device **out, size_t *count)
{
	*out = conn->devs.data(); *count = conn->devs.size();
	return SK_OK;
}

/* (compiler round 3) the device a program is for (sk_program.device: "<node>/<its device>") as the node names it; null: none, or not this node's.
 * Without it the node's backend was asked about a program for no device, and claimed no generated kernel: a stage here ran its fusion groups as
 * their operations */
const char *remote_device(const sk_program *p)
{
	if (p->device) for (size_t k = 0; k < conn->dev_names.size(); k++) if (conn->dev_names[k] == p->device) return conn->remote_names[k].c_str();
	return nullptr;
}

/* claims: the node's answers for every named or external step of a program, asked once per program (the program's bytes as the key) */
std::mutex claims_mu;
std::map<std::string, std::vector<std::pair<bool, std::string>>> claim_cache;
/* SKEIN_NODE_TRACE=1: stderr, how long a request of a program took here: building it, the node's answer */
struct Trace {
	const char *what; uint32_t steps; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(), t1;
	bool on = getenv("SKEIN_NODE_TRACE") != nullptr;
	Trace(const char *w, uint32_t n) : what(w), steps(n) {}
	void sent() { t1 = std::chrono::steady_clock::now(); }
	~Trace() { if (on) { auto t2 = std::chrono::steady_clock::now(); fprintf(stderr, "skein node client: %s of %u steps: %.0f ms to build and send, %.0f ms to the answer\n", what, steps, std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count()); } }
};
bool n_claims(void *, const sk_program *p, uint32_t step, char *why, size_t whylen)
{
	if (conn->gone) return true;   /* (gone: the compile says so, SK_E_DEVICE; not "cannot run this graph") */
	HashOut hk; put_program(hk, p, remote_device(p));   /* (asked once a step: the program's hash, its bytes only when it is new) */
	char keybuf[24]; snprintf(keybuf, sizeof keybuf, "%016llx", (unsigned long long)hk.h);
	std::string key = keybuf;
	{
		std::lock_guard<std::mutex> g(claims_mu);
		auto it = claim_cache.find(key);
		if (it != claim_cache.end() && step < it->second.size()) { snprintf(why, whylen, "%s", it->second[step].second.c_str()); return it->second[step].first; }
	}
	Trace tr("claims", p->nsteps);
	Out o; put_program(o, p, remote_device(p));
	std::vector<uint32_t> asked;
	for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_OP && (SKOP_IS_NAMED(p->steps[i].op) || p->steps[i].op == SKOP_EXTERNAL)) asked.push_back(i);
	if (std::find(asked.begin(), asked.end(), step) == asked.end()) asked.push_back(step);
	o.u32((uint32_t)asked.size()); for (uint32_t s : asked) o.u32(s);
	Frame r;
	tr.sent();
	if (!conn->call(M_CLAIMS, o.b, r)) return true;   /* (gone: as above) */
	if (r.type != M_OK) { snprintf(why, whylen, "skein node %s: its claims failed", conn->name.c_str()); return false; }
	std::vector<std::pair<bool, std::string>> v(p->nsteps);
	try { In in(r.body.data(), r.body.size()); uint32_t n = in.u32(); for (uint32_t k = 0; k < n && k < asked.size(); k++) { bool ok = in.u8(); v[asked[k]] = { ok, in.str() }; } } catch (...) {}
	std::lock_guard<std::mutex> g(claims_mu);
	if (claim_cache.size() > 256) claim_cache.clear();
	claim_cache[key] = v;
	snprintf(why, whylen, "%s", v[step].second.c_str());
	return v[step].first;
}
bool n_supports(void *, const sk_program *p, char *why, size_t whylen)
{
	if (conn->gone) return true;   /* (gone: the compile says so, SK_E_DEVICE; not "cannot run this graph") */
	Trace tr("supports", p->nsteps);
	Out o; put_program(o, p, remote_device(p));
	Frame r;
	tr.sent();
	if (!conn->call(M_SUPPORTS, o.b, r)) return true;
	if (r.type != M_OK) { snprintf(why, whylen, "skein node %s: supports failed", conn->name.c_str()); return false; }
	In in(r.body.data(), r.body.size());
	bool ok = in.u8();
	snprintf(why, whylen, "%s", in.str().c_str());
	return ok;
}
void n_units(void *, const sk_program *p, int32_t *unit_of)
{
	if (conn->gone) return;
	Out o; put_program(o, p, remote_device(p));
	Frame r;
	if (!conn->call(M_UNITS, o.b, r) || r.type != M_OK) return;
	try { In in(r.body.data(), r.body.size()); uint32_t n = in.u32(); for (uint32_t k = 0; k < n && k < p->nsteps; k++) unit_of[k] = in.i32(); } catch (...) {}
}

sk_status n_compile(void *, const sk_program *p, const char *const *options, size_t n, void **plan_out)
{
	if (conn->gone) return gone_error();
	std::vector<std::string> opts;
	int dev = rewrite_device(options, n, opts);
	if (dev < 0) return failf(SK_E_DEVICE, "skein node %s: a compile that names none of its devices", conn->name.c_str());
	std::unique_ptr<Plan> P(new Plan);
	P->id = next_handle++; P->dev = dev; P->dev_name = conn->dev_names[dev];
	P->ninputs = p->ninputs; P->nscalars = p->nscalars; P->noutputs = p->noutputs;
	Trace tr("compile", p->nsteps);
	Out o;
	o.u64(P->id);
	put_program(o, p, remote_device(p));
	o.u32((uint32_t)opts.size()); for (const std::string &s : opts) o.str(s);
	o.u32(p->nparams);
	const uint64_t max_inline = getenv("SKEIN_NODE_MAX_INLINE") ? strtoull(getenv("SKEIN_NODE_MAX_INLINE"), nullptr, 10) : (64ull << 20);
	/* a captured tensor: a view of a file (kind 1), the recipe of a tensor libskein folded (kind 2: the node computes it from its own files),
	 * or its bytes (kind 0: a small table) */
	std::function<sk_status(const DLManagedTensorVersioned *, const char *, uint64_t, uint32_t)> put_param = [&](const DLManagedTensorVersioned *pt, const char *path, uint64_t off, uint32_t k) -> sk_status {
		const DLTensor &t = pt->dl_tensor;
		put_meta(o, t);
		o.u32(t.strides ? (uint32_t)t.ndim : 0); if (t.strides) for (int i = 0; i < t.ndim; i++) o.i64(t.strides[i]);
		uint64_t size; std::string sample, full;
		if (path && *path && file_identity(path, size, sample, full)) {
			o.u8(1); o.str(path); o.u64(off); o.u64(size); o.str(sample); o.str(full);
			return SK_OK;
		}
		if (const sk_program *rc = sk_fold_recipe(pt)) {   /* (ternary round 5) */
			if (getenv("SKEIN_NODE_DEBUG")) fprintf(stderr, "skein node: captured tensor %u sent as its recipe (%u steps over %u tensors)\n", k, rc->nsteps, rc->nparams);
			o.u8(2);
			put_program(o, rc, remote_device(rc));
			for (uint32_t q = 0; q < rc->nparams; q++) {
				sk_status st = put_param(rc->params[q], rc->param_paths ? rc->param_paths[q] : nullptr, rc->param_offsets ? rc->param_offsets[q] : 0, k);
				if (st != SK_OK) return st;
			}
			return SK_OK;
		}
		if (t.device.device_type != kDLCPU) return failf(SK_E_UNSUPPORTED, "skein node %s: captured tensor %u is on a device here (%d), not a view of a file the node can map", conn->name.c_str(), k, (int)t.device.device_type);
		uint64_t nb = nbytes(t);
		if (nb > max_inline)
			return failf(SK_E_UNSUPPORTED, "skein node %s: captured tensor %u (%.1f MB, %s) is not a view of a file on disk, and weights are never sent over the link (tables up to %.0f MB are: SKEIN_NODE_MAX_INLINE). Load the weights from a file both machines have",
				conn->name.c_str(), k, nb / 1e6, path && *path ? path : "made in memory", max_inline / 1e6);
		if (getenv("SKEIN_NODE_DEBUG")) {
			std::string sh; for (int i = 0; i < t.ndim; i++) sh += (i ? "x" : "") + std::to_string(t.shape[i]);
			fprintf(stderr, "skein node: captured tensor %u (%s, dtype %d/%d, %llu bytes) sent inline (%s)\n", k, sh.c_str(), t.dtype.code, t.dtype.bits, (unsigned long long)nb, !p->param_paths ? "no paths given" : path ? path : "no path");
		}
		o.u8(0);
		std::vector<char> d((size_t)nb); strided_copy(t, d.data(), true); o.bytes(d.data(), d.size());
		return SK_OK;
	};
	for (uint32_t k = 0; k < p->nparams; k++) {
		if (!p->params || !p->params[k]) return failf(SK_E_UNSUPPORTED, "skein node %s: a program whose captured tensors are not given at compile", conn->name.c_str());
		P->params.push_back(p->params[k]->dl_tensor.data);
		sk_status st = put_param(p->params[k], p->param_paths ? p->param_paths[k] : nullptr, p->param_offsets ? p->param_offsets[k] : 0, k);
		if (st != SK_OK) return st;
	}
	Frame r;
	tr.sent();
	if (!conn->call(M_COMPILE, o.b, r)) return gone_error();
	if (r.type != M_OK) return reply_error(r);
	try {
		In in(r.body.data(), r.body.size());
		P->mem = in.u64(); P->shared = in.u64();
		P->kinds = in.u8();
		if (P->kinds) {
			P->weights = in.u64(); P->working = in.u64(); uint64_t nw = in.u64();
			for (uint64_t i = 0; i < nw; i++) { P->wids.push_back(in.u64() ^ 0x6e6f6465ull << 40); P->wbytes.push_back(in.u64()); }
			P->resident = in.u8();
			P->droppable.assign(P->wids.size(), 0); P->hosted.assign(P->wids.size(), 0);
		}
		P->info = in.str();
	} catch (...) { return failf(SK_E_BACKEND, "skein node %s: a malformed compile reply", conn->name.c_str()); }
	*plan_out = P.release();
	return SK_OK;
}
void n_free_plan(void *, void *plan)
{
	Plan *P = (Plan *)plan;
	if (conn && !conn->gone) { Out o; o.u64(P->id); conn->send(M_FREE_PLAN, conn->next_id++, o.b); }
	delete P;
}
sk_status n_plan_memory(void *, void *plan, uint64_t *bytes) { *bytes = ((Plan *)plan)->mem; return SK_OK; }
sk_status n_plan_memory_shared(void *, void *plan, uint64_t *bytes) { *bytes = ((Plan *)plan)->shared; return SK_OK; }
sk_status n_plan_memory_kinds(void *, void *plan, sk_plan_memory *out)
{
	Plan *P = (Plan *)plan;
	if (!P->kinds) return SK_E_UNSUPPORTED;
	out->device = P->dev_name.c_str();
	out->weights = P->weights; out->working = P->working;
	out->weight_ids = P->wids.data(); out->weight_bytes = P->wbytes.data(); out->nweights = P->wids.size();
	out->resident = P->resident;
	if (out->struct_size >= offsetof(sk_plan_memory, weight_droppable) + sizeof(void *)) out->weight_droppable = P->droppable.data();
	if (out->struct_size >= offsetof(sk_plan_memory, weight_host) + sizeof(void *)) out->weight_host = P->hosted.data();
	return SK_OK;
}
void n_plan_info(void *, void *plan, char *buf, size_t n)
{
	Plan *P = (Plan *)plan;
	std::string s = P->info;
	std::string node = "\"node\":\"" + conn->name + "\",\"node_addr\":\"" + conn->addr + "\",\"node_device\":\"" + conn->remote_names[P->dev] + "\"";
	if (s.size() >= 2 && s[0] == '{') s = "{" + node + (s.size() > 2 ? "," : "") + s.substr(1);
	else s = "{" + node + "}";
	snprintf(buf, n, "%s", s.c_str());
}

/* a run's request: the plan, inputs, scalars, and what to do with each result */
struct RunReq { std::string body; std::vector<uint8_t> okind; std::vector<uint64_t> handles; };
sk_status make_run(Plan *P, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, RunReq &rq)
{
	for (size_t k = 0; k < P->params.size(); k++) if (!params || !params[k] || params[k]->dl_tensor.data != P->params[k])
		return failf(SK_E_UNSUPPORTED, "skein node %s: a run with other captured tensors than its plan was compiled with", conn->name.c_str());
	Out o;
	o.u64(P->id);
	o.u32(P->ninputs);
	for (uint32_t k = 0; k < P->ninputs; k++) if (!inputs[k] || !put_operand(o, inputs[k], true))
		return failf(SK_E_UNSUPPORTED, "skein node %s: input %u is on another backend's device", conn->name.c_str(), k);
	o.u32(P->nscalars);
	for (uint32_t k = 0; k < P->nscalars; k++) { o.i64(scalars[k].i); o.f64(scalars[k].d); }
	o.u32(P->noutputs);
	rq.okind.assign(P->noutputs, 0); rq.handles.assign(P->noutputs, 0);
	for (uint32_t k = 0; k < P->noutputs; k++) {
		if (!outputs[k]) { rq.handles[k] = next_handle++; o.u8(0); o.u64(rq.handles[k]); continue; }
		const DLTensor &t = outputs[k]->dl_tensor;
		if (Proxy *px = proxy_of(t)) {
			if (t.byte_offset || (int)px->shape.size() != t.ndim) return failf(SK_E_UNSUPPORTED, "skein node %s: a destination that is part of a tensor on the node", conn->name.c_str());
			rq.okind[k] = 2; o.u8(2); o.u64(px->handle); continue;
		}
		if (t.device.device_type != kDLCPU) return failf(SK_E_UNSUPPORTED, "skein node %s: destination %u is on another backend's device", conn->name.c_str(), k);
		rq.okind[k] = 3; o.u8(3); put_meta(o, t);
	}
	rq.body = std::move(o.b);
	return SK_OK;
}
/* the reply of a run: results made (kept on the node: proxies; sent back: host tensors), destinations written */
sk_status take_run(Plan *P, const Frame &r, const RunReq &rq, DLManagedTensorVersioned **outputs)
{
	if (r.type != M_OK) return reply_error(r);
	std::vector<DLManagedTensorVersioned *> made;
	try {
		In in(r.body.data(), r.body.size());
		uint32_t n = in.u32();
		for (uint32_t k = 0; k < n && k < P->noutputs; k++) {
			uint8_t tag = in.u8();
			if (tag == 9) { for (auto *m : made) m->deleter(m); return failf(SK_E_OUT_OF_MEMORY, "%s", in.str().c_str()); }
			if (tag == 0) { Meta md = get_meta(in); outputs[k] = make_proxy(rq.handles[k], P->dev, md); made.push_back(outputs[k]); }
			else if (tag == 1) {
				Meta md = get_meta(in); uint64_t nb; const char *b = in.bytes(&nb);
				if (rq.okind[k] == 3) strided_copy(outputs[k]->dl_tensor, (char *)b, false);
				else { outputs[k] = host_tensor(md, b); made.push_back(outputs[k]); }
			}
		}
	} catch (...) { for (auto *m : made) m->deleter(m); return failf(SK_E_BACKEND, "skein node %s: a malformed run reply", conn->name.c_str()); }
	return SK_OK;
}

sk_status n_run(void *, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	if (conn->gone) return gone_error();
	Plan *P = (Plan *)plan;
	RunReq rq;
	sk_status st = make_run(P, params, inputs, scalars, outputs, rq);
	if (st != SK_OK) return st;
	Frame r;
	if (!conn->call(M_RUN, rq.body, r)) return gone_error();
	return take_run(P, r, rq, outputs);
}
/* sent now; completed by the reader thread when the reply comes (the next pass's request can go out meanwhile) */
sk_status n_run_async(void *, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, sk_completion *done)
{
	if (conn->gone) return gone_error();
	Plan *P = (Plan *)plan;
	std::shared_ptr<RunReq> rq(new RunReq);
	sk_status st = make_run(P, params, inputs, scalars, outputs, *rq);
	if (st != SK_OK) return st;
	uint64_t id = conn->next_id++;
	{
		std::lock_guard<std::mutex> g(conn->mu);
		if (conn->gone) return gone_error();
		conn->callbacks[id] = [P, rq, outputs, done](const Frame *f) {
			if (!f) { host->complete(done, SK_E_DEVICE, conn->gone_msg().c_str()); return; }
			sk_status s = take_run(P, *f, *rq, outputs);
			if (s == SK_OK) host->complete(done, SK_OK, nullptr);
			else { const sk_error *e = sk_last_error(); host->complete(done, s, e && e->message ? e->message : "skein node: the run failed"); }
		};
	}
	if (!conn->send(M_RUN, id, rq->body)) {
		std::lock_guard<std::mutex> g(conn->mu);
		if (conn->callbacks.erase(id)) return gone_error();   /* (not sent: the caller's error; the node's death already completed it otherwise) */
	}
	return SK_OK;
}

sk_status n_transfer(void *, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out)
{
	const DLTensor &t = src->dl_tensor;
	Proxy *px = proxy_of(t);
	int d = -1;
	for (size_t k = 0; k < conn->dev_names.size(); k++) if (conn->dev_names[k] == dst_device) d = (int)k;
	if (!px && d < 0) return SK_E_UNSUPPORTED;
	if (conn->gone) return gone_error();
	if (px && !strcmp(dst_device, "cpu")) {   /* to the host */
		if (t.byte_offset || !contiguous(t) || (int)px->shape.size() != t.ndim) return failf(SK_E_UNSUPPORTED, "skein node %s: part of a tensor on the node to the host", conn->name.c_str());
		Out o; o.u64(px->handle);
		Frame r;
		if (!conn->call(M_GET, o.b, r)) return gone_error();
		if (r.type != M_OK) return reply_error(r);
		In in(r.body.data(), r.body.size());
		Meta md = get_meta(in); uint64_t nb; const char *b = in.bytes(&nb);
		*out = host_tensor(md, b);
		return SK_OK;
	}
	if (d < 0) return SK_E_UNSUPPORTED;
	if (px) {   /* (on the node already: to another of its devices through the host here) */
		DLManagedTensorVersioned *h = nullptr;
		sk_status st = sk_transfer(nullptr, src, "cpu", &h);
		if (st != SK_OK) return st;
		st = n_transfer(nullptr, h, dst_device, out);
		h->deleter(h);
		return st;
	}
	if (t.device.device_type != kDLCPU) return SK_E_UNSUPPORTED;
	/* to the node: sent without waiting (an error comes back on its use) */
	Meta md; md.dtype = t.dtype; md.shape.assign(t.shape, t.shape + t.ndim);
	uint64_t h = next_handle++;
	Out o; o.u64(h); o.u32((uint32_t)d); put_meta(o, t);
	std::vector<char> bytes((size_t)nbytes(t)); strided_copy(t, bytes.data(), true);
	/* (zeros, a new slot pool's: said, not sent: a 27B's pools are gigabytes) */
	bool zero = true;
	for (size_t i = 0; i < bytes.size() && zero; i += 8) { uint64_t w = 0; memcpy(&w, bytes.data() + i, std::min<size_t>(8, bytes.size() - i)); zero = !w; }
	o.u8(zero);
	if (!zero) o.bytes(bytes.data(), bytes.size());
	if (getenv("SKEIN_NODE_DEBUG")) {
		std::string sh; for (int i = 0; i < t.ndim; i++) sh += (i ? "x" : "") + std::to_string(t.shape[i]);
		fprintf(stderr, "skein node: a tensor to %s (%s, dtype %d/%d, %zu bytes%s)\n", dst_device, sh.c_str(), t.dtype.code, t.dtype.bits, bytes.size(), zero ? ", zeros" : "");
	}
	if (!conn->send(M_PUT, conn->next_id++, o.b)) return gone_error();
	*out = make_proxy(h, d, md);
	return SK_OK;
}
sk_status n_copy(void *, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src)
{
	Proxy *pd = proxy_of(dst->dl_tensor), *ps = proxy_of(src->dl_tensor);
	if (!pd && !ps) return SK_E_UNSUPPORTED;
	if (conn->gone) return gone_error();
	if (!pd) {   /* node to host */
		DLManagedTensorVersioned *h = nullptr;
		sk_status st = n_transfer(nullptr, src, "cpu", &h);
		if (st != SK_OK) return st;
		if (nbytes(h->dl_tensor) != nbytes(dst->dl_tensor)) { h->deleter(h); return failf(SK_E_SHAPE, "skein node: a copy between tensors of other sizes"); }
		strided_copy(dst->dl_tensor, (char *)h->dl_tensor.data, false);
		h->deleter(h);
		return SK_OK;
	}
	if (dst->dl_tensor.byte_offset) return failf(SK_E_UNSUPPORTED, "skein node %s: a copy into part of a tensor on the node", conn->name.c_str());
	Out o; o.u64(pd->handle);
	if (ps) { o.u8(0); o.u64(ps->handle); }
	else {
		const DLTensor &t = src->dl_tensor;
		if (t.device.device_type != kDLCPU) return SK_E_UNSUPPORTED;
		o.u8(1); put_meta(o, t);
		std::vector<char> bytes((size_t)nbytes(t)); strided_copy(t, bytes.data(), true); o.bytes(bytes.data(), bytes.size());
	}
	Frame r;
	if (!conn->call(M_COPY, o.b, r)) return gone_error();
	return r.type == M_OK ? SK_OK : reply_error(r);
}
void n_shutdown(void *) {}

bool connect_node(const std::string &addr, const std::string &secret, std::string &why)
{
	int fd = dial(addr, 3000, why);
	if (fd < 0) return false;
	Frame h;
	if (!read_frame(fd, h, 5000, 5000) || h.type != M_HELLO) { close(fd); why = "no greeting from " + addr + " (not a skein-node?)"; return false; }
	Conn *c = new Conn;
	c->fd = fd; c->addr = addr;
	if (getenv("SKEIN_NODE_TIMEOUT")) c->timeout_ms = std::max(2, atoi(getenv("SKEIN_NODE_TIMEOUT"))) * 1000;
	try {
		In in(h.body.data(), h.body.size());
		uint32_t v = in.u32();
		const char *nonce = in.raw(32);
		c->name = in.str();
		if (v != PROTOCOL) { why = "skein-node at " + addr + " speaks protocol " + std::to_string(v) + ", this client " + std::to_string(PROTOCOL); close(fd); delete c; return false; }
		std::string msg(nonce, 32); msg += "skein-node";
		uint8_t mac[32]; hmac_sha256(secret, msg.data(), msg.size(), mac);
		Out a; a.u32(PROTOCOL); a.raw(mac, 32);
		std::string f = frame(M_AUTH, 0, a.b);
		if (!write_all(fd, f.data(), f.size(), 5000)) { why = "the connection to " + addr + " broke"; close(fd); delete c; return false; }
		Frame w;
		if (!read_frame(fd, w, 10000, 10000)) { why = "no answer from " + addr + " after authenticating"; close(fd); delete c; return false; }
		if (w.type == M_ERROR) { In e(w.body.data(), w.body.size()); e.i32(); why = e.str(); close(fd); delete c; return false; }
		In wi(w.body.data(), w.body.size());
		c->name = wi.str(); c->backend_name = wi.str(); c->backend_flags = wi.u32(); c->budget = wi.u64();
		uint32_t nd = wi.u32();
		c->dev_names.resize(nd); c->remote_names.resize(nd); c->phys.resize(nd);
		for (uint32_t i = 0; i < nd; i++) {
			c->remote_names[i] = wi.str(); std::string ph = wi.str();
			sk_backend_device d{};
			d.struct_size = sizeof d;
			d.memory_bytes = wi.u64(); d.host_accessible = false; wi.u8(); d.flags = wi.u32(); d.kind = wi.u32(); d.free_memory = wi.u64();
			if (c->budget && c->budget < d.memory_bytes) d.memory_bytes = c->budget;   /* (the node's budget bounds what a placement puts there) */
			c->dev_names[i] = c->name + "/" + c->remote_names[i];
			c->phys[i] = "node:" + c->name + "/" + ph;
			d.dlpack_device_type = kDLExtDev; d.dlpack_device_id = DEV_BASE + (int)i;
			d.max_in_flight = getenv("SKEIN_NODE_IN_FLIGHT") ? (uint32_t)std::max(1, atoi(getenv("SKEIN_NODE_IN_FLIGHT"))) : 4;   /* (the node runs them in order) */
			c->devs.push_back(d);
		}
		for (uint32_t i = 0; i < nd; i++) { c->devs[i].name = c->dev_names[i].c_str(); c->devs[i].physical_id = c->phys[i].c_str(); }
	} catch (const std::exception &e) { why = std::string("a malformed greeting from ") + addr + ": " + e.what(); close(fd); delete c; return false; }
	c->last_heard = std::chrono::steady_clock::now();
	conn = c;
	c->reader = std::thread([c] { c->read_loop(); }); c->reader.detach();
	c->beat = std::thread([c] { c->beat_loop(); }); c->beat.detach();
	return true;
}

} // namespace

extern "C" __attribute__((visibility("default"))) sk_status skein_plugin_init(const sk_host_api *h, sk_register_backend_fn reg)
{
	host = h;
	const char *addr = getenv("SKEIN_NODE");
	if (!addr || !*addr) return SK_OK;   /* (no node: no backend) */
	const char *sf = getenv("SKEIN_NODE_SECRET");
	std::string secret = sf ? read_secret(sf) : "";
	if (secret.empty()) { h->log(SK_HINT_WARNING, "SKEIN_NODE is set but SKEIN_NODE_SECRET names no readable secret file: the node is not used"); return SK_OK; }
	std::string why;
	if (!connect_node(addr, secret, why)) { h->log(SK_HINT_WARNING, ("skein node " + std::string(addr) + " is not used: " + why).c_str()); return SK_OK; }
	sk_backend b;
	memset(&b, 0, sizeof b);
	b.struct_size = sizeof b;
	b.name = "node";
	b.priority = 0;
	/* (compiler round 4) not a plan made for a bound: the wire (wire.h) carries no classes of sizes (sk_step.dim_class, sk_program.dim_classes), so the
	 * node would get the program at its bound and runs of fewer tokens (the node's ggml read an input past what was sent:
	 * tests/ggml/node_pipeline.phpt). Such a program is specialised per input shape for the node */
	b.flags = conn->backend_flags & ~SK_BACKEND_BOUNDED_SHAPES;
	b.devices = n_devices; b.supports = n_supports; b.compile = n_compile; b.free_plan = n_free_plan; b.plan_memory = n_plan_memory;
	b.run = n_run; b.run_async = n_run_async; b.transfer = n_transfer; b.copy = n_copy; b.shutdown = n_shutdown;
	b.claims = n_claims; b.units = n_units; b.plan_info = n_plan_info; b.plan_memory_shared = n_plan_memory_shared; b.plan_memory_kinds = n_plan_memory_kinds;
	return reg(&b);
}
