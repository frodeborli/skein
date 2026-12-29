// SPDX-License-Identifier: MIT OR Apache-2.0
/* The backend registry (the built-in reference backend and the plugins, process-wide), plugin loading, the host API, devices and
 * transfers. */
#include "graph.h"
#include <algorithm>
#include <cstddef>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <dlfcn.h>
#include <sys/stat.h>

namespace sk {

std::atomic<uint64_t> selection_gen{0};

namespace {

std::mutex reg_mu;
std::vector<std::unique_ptr<BackendRec>> registry;   /* sorted by priority, highest first */
std::vector<std::string> loaded_paths;
std::vector<void *> handles;
void *loading_dl = nullptr;                          /* the plugin whose init runs */
bool builtin_done = false;


sk_status register_backend(const sk_backend *b)
{
	sk::selection_gen++;
	if (!b || !b->name || !b->compile || !b->run || !b->free_plan || b->struct_size > sizeof(sk_backend)) return fail(SK_E_INVALID_ARGUMENT, "register_backend(): incomplete backend");
	for (auto &r : registry) if (r->name == b->name) return fail(SK_E_STATE, "A backend named '%s' is registered already", b->name);
	std::unique_ptr<BackendRec> r(new BackendRec);
	memset(&r->b, 0, sizeof r->b);
	memcpy(&r->b, b, b->struct_size ? b->struct_size : sizeof(sk_backend));
	r->name = b->name;
	r->b.name = r->name.c_str();
	r->dl = loading_dl;
	r->builtin = loading_dl == nullptr;
	auto at = std::find_if(registry.begin(), registry.end(), [&](const std::unique_ptr<BackendRec> &x) { return x->b.priority < b->priority; });
	registry.insert(at, std::move(r));
	return SK_OK;
}

/* a plugin's warning or notice: the hint function of the context whose sk_run() is on this thread's stack, else (SKEIN_DEBUG) stderr */
void host_log(int level, const char *message) { hint_code(level, "backend", message); }
sk_status host_fail(sk_status st, const char *message) { return fail(st, "%s", message ? message : ""); }
sk_status host_fail_detail(sk_status st, const char *message, const char *detail) { return fail_detail(st, message, detail); }


void load_plugin(const std::string &path)
{
	void *dl;
	skein_plugin_init_fn init;

	for (const std::string &p : loaded_paths) if (p == path) return;
	loaded_paths.push_back(path);
	dl = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
	/* (issue #15) a plugin whose libraries are missing (the ggml plugin of a build with CUDA on a machine without the NVIDIA driver) has a fallback
	 * built without them beside it: <dir>/libskein-backend-<name>.so, <dir>/libskein-fallback-<name>.so */
	if (!dl) {
		std::string why = dlerror(), fb;
		size_t slash = path.rfind('/'), at = path.find("libskein-backend-", slash == std::string::npos ? 0 : slash + 1);
		struct stat st;
		if (at != std::string::npos) fb = path.substr(0, at) + "libskein-fallback-" + path.substr(at + 17);
		if (!fb.empty() && stat(fb.c_str(), &st) == 0) {
			dl = dlopen(fb.c_str(), RTLD_NOW | RTLD_LOCAL);
			if (dl) host_log(SK_HINT_HINT, (std::string("the plugin ") + path + " does not load (" + why + "): its fallback " + fb + " is used").c_str());
			else why += "; its fallback " + fb + " does not load either: " + dlerror();
		}
		/* (warnings: a plugin that does not load leaves its devices out, and nothing else would say why) */
		if (!dl) { host_log(SK_HINT_WARNING, (std::string("the plugin ") + path + " does not load: " + why).c_str()); return; }
	}
	init = (skein_plugin_init_fn)dlsym(dl, "skein_plugin_init");
	if (!init) { host_log(SK_HINT_WARNING, ("no skein_plugin_init in " + path).c_str()); dlclose(dl); return; }
	handles.push_back(dl);
	loading_dl = dl;
	sk_status st;
	try { st = init(&host_api, register_backend); }   /* (a plugin's exception is its failure: none crosses into the caller) */
	catch (const std::bad_alloc &) { st = fail(SK_E_OUT_OF_MEMORY, "out of memory"); }
	catch (const std::exception &e) { st = fail(SK_E_BACKEND, "%s", e.what()); }
	catch (...) { st = fail(SK_E_BACKEND, "an exception"); }
	if (st != SK_OK) host_log(SK_HINT_WARNING, ("the plugin failed to initialise: " + path + ": " + last_error()->message).c_str());
	loading_dl = nullptr;
}

void load_path(const std::string &p)
{
	struct stat st;

	if (stat(p.c_str(), &st) != 0) return;
	if (S_ISDIR(st.st_mode)) {
		DIR *d = opendir(p.c_str());
		std::vector<std::string> files;
		struct dirent *e;

		if (!d) return;
		while ((e = readdir(d))) {
			std::string n = e->d_name;
			/* (round 97: the prefix was compared over 15 of its 16 characters, so a directory loaded nothing; only files named directly did) */
			static const std::string prefix = "libskein-backend";
			if (n.size() > 3 && n.compare(n.size() - 3, 3, ".so") == 0 && n.compare(0, prefix.size(), prefix) == 0) files.push_back(p + "/" + n);
		}
		closedir(d);
		std::sort(files.begin(), files.end());
		for (const std::string &f : files) load_plugin(f);
	} else {
		load_plugin(p);
	}
}

} // namespace

const char *host_cache_dir()
{
	static std::string dir;
	static std::once_flag once;
	std::call_once(once, [] {
		const char *e = getenv("SKEIN_CACHE_DIR"), *x = getenv("XDG_CACHE_HOME"), *h = getenv("HOME");
		dir = e && *e ? e : x && *x ? std::string(x) + "/skein" : h ? std::string(h) + "/.cache/skein" : "/tmp/skein-cache";
	});
	return dir.c_str();
}

thread_local sk_context *tl_hint_ctx = nullptr;
thread_local std::vector<HintRec> *tl_hint_sink = nullptr;
void hint_code(int level, const char *code, const char *message)
{
	sk_context *c = tl_hint_ctx;

	if (tl_hint_sink) { tl_hint_sink->push_back({ level, code, message ? message : "" }); return; }   /* (item ii: the compile thread's, given to the caller's thread) */
	if (c && c->hint) c->hint(c->hint_user_data, (sk_hint_level)level, code, message, nullptr, 0);
	else if (getenv("SKEIN_DEBUG")) fprintf(stderr, "skein[%d]: %s\n", level, message);
}
void hint(int level, const char *message) { host_log(level, message); }

void complete_from_host(sk_completion *c, sk_status status, const char *message);
void host_value_ranges(const sk_program *p, int64_t bound, int32_t *has, int64_t *lo, int64_t *hi);

uint64_t host_memory_left_api(void);   /* (memory.cpp) */
uint32_t host_threads_api(void);       /* (memory.cpp) */
uint64_t host_run_owner_api(void);     /* (graph.cpp) */
uint64_t device_memory_left_api(const char *backend, const char *device);   /* (project.cpp) */
const sk_host_api host_api = {
	sizeof(sk_host_api), SKEIN_PLUGIN_ABI_VERSION,
	complete_from_host, host_fail, host_log, host_cache_dir, host_fail_detail, host_value_ranges, host_memory_left_api, device_memory_left_api, host_threads_api, host_run_owner_api,
};

void backends_init(const char *const *paths)
{
	std::lock_guard<std::mutex> g(reg_mu);

	if (!builtin_done) {
		register_backend(&reference_backend);
		builtin_done = true;
	}
	if (paths) {
		for (const char *const *p = paths; *p; p++) load_path(*p);
	} else {
		const char *env = getenv("SKEIN_PLUGIN_PATH");
		std::string list = env ? env : "";
#ifdef SKEIN_PLUGIN_DIR
		if (list.empty()) list = SKEIN_PLUGIN_DIR;
#endif
		size_t a = 0;
		while (a <= list.size() && !list.empty()) {
			size_t b = list.find(':', a);
			if (b == std::string::npos) b = list.size();
			if (b > a) load_path(list.substr(a, b - a));
			a = b + 1;
		}
	}
}

size_t backend_count() { return registry.size(); }

AutoCopies &auto_copies() { static AutoCopies *a = new AutoCopies; return *a; }

sk_status backend_devices(BackendRec *be, const sk_backend_device **out, size_t *count)
{
	const sk_backend_device *ds = nullptr;
	size_t n = 0;
	*out = nullptr; *count = 0;
	if (!be->b.devices) return fail(SK_E_UNSUPPORTED, "The backend '%s' lists no devices", be->name.c_str());
	sk_status st = be->b.devices(be->b.state, &ds, &n);
	if (st != SK_OK) return st;
	if (!n || !ds) { *out = ds; *count = n; return SK_OK; }
	size_t sz = ds[0].struct_size;
	if (sz < offsetof(sk_backend_device, flags) + sizeof(uint32_t))
		return fail(SK_E_UNSUPPORTED, "The backend '%s' gives devices of %zu bytes (struct_size), fewer than libskein reads", be->name.c_str(), sz);
	thread_local std::map<const BackendRec *, std::vector<sk_backend_device>> copies;
	std::vector<sk_backend_device> &v = copies[be];
	v.assign(n, sk_backend_device{});
	const uint64_t host = host_memory_total();
	for (size_t i = 0; i < n; i++) {
		memcpy(&v[i], (const char *)ds + i * sz, std::min(sz, sizeof v[i]));
		v[i].struct_size = sizeof v[i];
		/* (cleanup round 1) a device of this process's host memory has what the process may hold (under MemoryMax=5G the plugin's ggml-cpu said
		 * the machine's 67 GB): the placement's host target, a project's device, devices() all read it here */
		if (local_host_device(v[i]) && host && (!v[i].memory_bytes || v[i].memory_bytes > host)) v[i].memory_bytes = host;
	}
	*out = v.data(); *count = n;
	return SK_OK;
}

void backends_shutdown()
{
	std::lock_guard<std::mutex> g(reg_mu);
	static bool done;

	if (done) return;
	done = true;
	timing_stop();   /* (compiler 4, item ii: the compile thread's measurements run the backends' plans) */
	for (size_t i = registry.size(); i-- > 0;) if (registry[i]->b.shutdown) registry[i]->b.shutdown(registry[i]->b.state);
}
static std::vector<void *> &plugin_handles() { return handles; }
BackendRec *backend_at(size_t i) { return registry[i].get(); }
BackendRec *backend_find(const char *name)
{
	for (auto &r : registry) if (r->name == name) return r.get();
	return nullptr;
}

/* ---- the program of a whole graph, for plugins' own APIs ---- */

struct GraphProgram {
	std::unique_ptr<Bound> b;
	std::vector<const char *> in_names, out_names;
	std::vector<const DLManagedTensorVersioned *> params;
};

static sk_status graph_program_mode(const sk_graph *g, sk_graph_program *out, bool primitives);
sk_status graph_program(const sk_graph *g, sk_graph_program *out) { return graph_program_mode(g, out, false); }
sk_status graph_program_primitives(const sk_graph *g, sk_graph_program *out) { return graph_program_mode(g, out, true); }

static sk_status graph_program_mode(const sk_graph *g, sk_graph_program *out, bool primitives)
{
	GraphProgram *gp = new GraphProgram;
	std::vector<sk_dim_range> ranges;

	for (const DimBound &d : g->dims) ranges.push_back({ d.name.c_str(), d.min, d.typical, d.max });
	gp->b.reset(bound_graph(g->outs, ranges, quantised_level(g), autocast_level(g)));
	if (!gp->b) { delete gp; return last_status(); }
	{   /* for a plugin's own compiler (an AOT export): the named operations (and the ONNX nodes of a loaded model that have one) as their decompositions (
		 * the plugin, rms_norm, ...); opaque nodes without a decomposition stay */
		bool any = false;

		for (const sk_step &s : gp->b->prog->steps) if (primitives && s.decomposable) any = true;
		if (any) {
			Bound *d = bound_decomposed(g->ctx, gp->b.get());

			if (!d) { delete gp; return last_status(); }
			gp->b.reset(d);
		}
	}
	for (const std::string &n : gp->b->names) gp->in_names.push_back(n.c_str());
	for (const std::string &n : g->out_names) gp->out_names.push_back(n.c_str());
	for (sk_expr *p : gp->b->params) gp->params.push_back(p->tensor);
	memset(out, 0, sizeof *out);
	out->program = &gp->b->prog->p;
	gp->b->prog->p.params = gp->params.data();
	gp->b->prog->p.param_paths = gp->b->prog->param_paths.data();
	gp->b->prog->p.param_offsets = gp->b->prog->param_offsets.data();
	out->ninputs = (uint32_t)gp->in_names.size();
	out->input_names = gp->in_names.data();
	out->input_steps = gp->b->in_step.data();
	out->params = gp->params.data();
	out->scalars = gp->b->scalars.data();
	out->noutputs = (uint32_t)gp->out_names.size();
	out->output_names = gp->out_names.data();
	out->output_steps = gp->b->out_slot.data();
	out->priv = gp;
	return SK_OK;
}

void graph_program_release(sk_graph_program *p)
{
	delete (GraphProgram *)p->priv;
	p->priv = nullptr;
}

} // namespace sk

using namespace sk;

extern "C" {

SK_API sk_status sk_devices(sk_context *ctx, const sk_device_info **out, size_t *count)
{
	const std::string preferred = default_device_of("");
	std::map<std::string, std::string> defaults;   /* (asked first: it reads the backends' devices, which reuses this thread's copies) */
	for (size_t i = 0; i < backend_count(); i++) defaults[backend_at(i)->b.name] = default_device_of(backend_at(i)->b.name);
	std::lock_guard<std::mutex> g(ctx->mu);

	ctx->devinfo.clear();
	ctx->devstrings.clear();
	ctx->devstrings.reserve(backend_count() * 64);
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		const sk_backend_device *ds;
		size_t n = 0;

		if (!r->b.devices) {
			sk_device_info d{};
			d.name = "cpu"; d.backend = r->b.name; d.physical_id = "host"; d.dlpack_device_type = kDLCPU; d.host_accessible = true; d.kind = "";
			ctx->devinfo.push_back(d);
			continue;
		}
		if (backend_devices(r, &ds, &n) != SK_OK) continue;
		for (size_t k = 0; k < n; k++) {
			sk_device_info d{};
			d.name = ds[k].name;
			d.backend = r->b.name;
			d.physical_id = ds[k].physical_id;
			d.dlpack_device_type = ds[k].dlpack_device_type;
			d.dlpack_device_id = ds[k].dlpack_device_id;
			d.memory_bytes = ds[k].memory_bytes;
			d.host_accessible = ds[k].host_accessible;
			d.kind = ds[k].kind == SK_DEVICE_KIND_GPU ? "gpu" : ds[k].kind == SK_DEVICE_KIND_CPU ? "cpu" : "";
			d.free_memory_bytes = ds[k].free_memory;
			d.is_default = defaults[r->b.name] == std::string(r->b.name) + ":" + ds[k].name;
			d.is_preferred = d.is_default && preferred == defaults[r->b.name];
			d.deferred_runs = (ds[k].flags & SK_DEVICE_DEFERRED_RUNS) && r->b.struct_size >= offsetof(sk_backend, run_deferred) + sizeof r->b.run_deferred && r->b.run_deferred;
			if (!local_host_device(ds[k])) {   /* free_memory is what the device has free now, asked of its backend as a placement asks it (device_room(): sk_backend.device_memory),
				 * every call. Not the figure the backend gave when it found the device (ds[k].free_memory): that one stays the start-up profile
				 * (device order, the default project's pick, explain()'s "free when Skein found it") and is the answer where the backend cannot
				 * say now (no device_memory, or 0: not known). A device of this process's host memory has its own live figure, below */
				const DeviceRoom room = device_room(r, ds[k].name, true);
				if (room.free_now) d.free_memory_bytes = room.free_now;
			}
			if (local_host_device(ds[k])) {   /* (compiler round 20, issue #24) a device of this process's host memory (backend_devices(): its memory is the
				                               * process's limit) has free what the process may still take */
				const uint64_t left = host_memory_left(false);
				if (left != UINT64_MAX && (!d.free_memory_bytes || left < d.free_memory_bytes)) d.free_memory_bytes = left;
			}
			ctx->devinfo.push_back(d);
		}
	}
	*out = ctx->devinfo.data();
	*count = ctx->devinfo.size();
	return SK_OK;
}

SK_API sk_status sk_backends(sk_context *ctx, const char *const **names, size_t *count)
{
	std::lock_guard<std::mutex> g(ctx->mu);

	ctx->backend_names.clear();
	for (size_t i = 0; i < backend_count(); i++) ctx->backend_names.push_back(backend_at(i)->b.name);
	*names = ctx->backend_names.data();
	*count = ctx->backend_names.size();
	return SK_OK;
}

/* the backend that owns a device name */
static BackendRec *owner_of(const char *device)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		const sk_backend_device *ds;
		size_t n = 0;

		if (!r->b.devices || backend_devices(r, &ds, &n) != SK_OK) continue;
		for (size_t k = 0; k < n; k++) if (!strcmp(ds[k].name, device) && strcmp(device, "cpu")) return r;
	}
	return nullptr;
}

SK_API void sk_shutdown(void) { backends_shutdown(); }

SK_API sk_status sk_transfer(sk_context *ctx, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out)
{
	(void)ctx;
	if (!src || !dst_device || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_transfer(): NULL argument");
	if (strcmp(dst_device, "cpu")) {
		BackendRec *r = owner_of(dst_device);

		if (!r) return fail(SK_E_VALUE, "Unknown device '%s'", dst_device);
		if (!r->b.transfer) return fail(SK_E_UNSUPPORTED, "Backend '%s' cannot transfer tensors", r->b.name);
		clear_error();
		sk_status st = r->b.transfer(r->b.state, src, dst_device, out);
		if (st == SK_E_UNSUPPORTED && !device_is_host(src->dl_tensor.device)) {   /* from another backend's device: through host memory */
			DLManagedTensorVersioned *h = nullptr;
			if (sk_transfer(ctx, src, "cpu", &h) != SK_OK) return last_status();
			clear_error();
			st = r->b.transfer(r->b.state, h, dst_device, out);
			h->deleter(h);
		}
		return st;
	}
	for (size_t i = 0; i < backend_count(); i++) {   /* a download: the backend that owns the tensor */
		BackendRec *r = backend_at(i);
		sk_status st;

		if (!r->b.transfer) continue;
		clear_error();
		st = r->b.transfer(r->b.state, src, "cpu", out);
		if (st != SK_E_UNSUPPORTED) return st;
	}
	return fail(SK_E_UNSUPPORTED, "No backend can move this tensor (on %s) to the host", device_name_of(src->dl_tensor.device).c_str());
}

SK_API sk_status sk_tensor_ready(sk_context *ctx, const DLManagedTensorVersioned *t, sk_waitable *out)
{
	(void)ctx;
	if (!t || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_tensor_ready(): NULL argument");
	out->handle = -1; out->kind = 0;
	if (device_is_host(t->dl_tensor.device)) return SK_OK;
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		if (r->b.struct_size < offsetof(sk_backend, tensor_ready) + sizeof r->b.tensor_ready || !r->b.tensor_ready) continue;
		int64_t fd = -1;
		sk_status st = r->b.tensor_ready(r->b.state, t->dl_tensor.data, &fd);
		if (st == SK_E_UNSUPPORTED) continue;
		out->handle = fd;
		return st;
	}
	return SK_OK;
}

SK_API sk_status sk_copy(sk_context *ctx, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src)
{
	if (!dst || !src) return fail(SK_E_INVALID_ARGUMENT, "sk_copy(): NULL argument");
	return copy_any(ctx, dst, src, "the source");
}

/* (round 104) a backend of the process's registry, for a host of programs other than libskein's own runs (skein-node): its sk_backend as
 * registered (the plugins loaded from SKEIN_PLUGIN_PATH on the first call of a process without a context yet) */
SK_API const sk_backend *sk_backend_get(const char *name)
{
	backends_init(nullptr);
	BackendRec *r = name ? backend_find(name) : nullptr;
	return r ? &r->b : nullptr;
}

SK_API sk_status sk_plugin_symbol(sk_context *ctx, const char *backend, const char *symbol, void **out)
{
	BackendRec *r = backend_find(backend);

	(void)ctx;
	*out = nullptr;
	if (r && r->dl) {
		*out = dlsym(r->dl, symbol);
		if (!*out) return fail(SK_E_UNSUPPORTED, "The plugin of backend '%s' has no symbol '%s'", backend, symbol);
		return SK_OK;
	}
	for (void *dl : plugin_handles()) if ((*out = dlsym(dl, symbol))) return SK_OK;   /* a plugin that registered no backend (its runtime is missing) can still say why */
	return fail(SK_E_UNSUPPORTED, "No plugin registered a backend named '%s' or exports '%s'", backend, symbol);
}

}
