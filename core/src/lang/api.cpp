// SPDX-License-Identifier: MIT OR Apache-2.0
/* SkeinLang's experimental C ABI (skein.h): check a source, run a script with named tensor inputs. */
#include "lang.h"
#include "../core.h"
#include "../build.h"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

using namespace sk;
using namespace sk::lang;

namespace {

char *dup(const std::string &s)
{
	char *p = (char *)malloc(s.size() + 1);
	if (p) memcpy(p, s.c_str(), s.size() + 1);
	return p;
}

/* the source: given, or read from path */
bool source_of(const char *path, const char *source, size_t len, std::string &out)
{
	if (source) { out.assign(source, len); return true; }
	if (!path) return false;
	std::ifstream in(path, std::ios::binary);
	if (!in) return false;
	std::stringstream ss;
	ss << in.rdbuf();
	out = ss.str();
	return true;
}

struct Hold {
	DLManagedTensorVersioned t;
	std::vector<int64_t> shape;
	std::vector<uint8_t> data;
};
void hold_delete(DLManagedTensorVersioned *t) { delete (Hold *)t->manager_ctx; }

DLManagedTensorVersioned *to_dl(const HostTensor &h)
{
	Hold *x = new Hold;
	memset(&x->t, 0, sizeof x->t);
	x->shape = h.shape;
	x->data = h.data;
	if (x->data.empty()) x->data.resize(1);
	x->t.version.major = DLPACK_MAJOR_VERSION; x->t.version.minor = DLPACK_MINOR_VERSION;
	x->t.manager_ctx = x; x->t.deleter = hold_delete;
	x->t.dl_tensor.data = x->data.data();
	x->t.dl_tensor.device.device_type = kDLCPU;
	x->t.dl_tensor.ndim = (int32_t)h.shape.size();
	sk_dtype_to_dlpack((sk_dtype)h.dtype, &x->t.dl_tensor.dtype);
	x->t.dl_tensor.shape = x->shape.empty() ? nullptr : x->shape.data();
	return &x->t;
}

bool from_dl(const DLManagedTensorVersioned *dl, HostTensor &h, std::string &why)
{
	if (!dl || !dl->dl_tensor.data) { why = "a NULL tensor"; return false; }
	if (dl->dl_tensor.device.device_type != kDLCPU && dl->dl_tensor.device.device_type != kDLCUDAHost) { why = "a tensor not in host memory"; return false; }
	sk_dtype dt;
	if (sk_dtype_from_dlpack(dl->dl_tensor.dtype, &dt) != SK_OK) { why = "a tensor of an unknown dtype"; return false; }
	sk_dtype_info info;
	sk_dtype_describe(dt, &info);
	if (!info.size || info.block_elems) { why = std::string("a tensor of ") + sk_dtype_name(dt) + " (the interpreter takes whole-byte element types)"; return false; }
	h.dtype = dt;
	h.shape.assign(dl->dl_tensor.shape, dl->dl_tensor.shape + dl->dl_tensor.ndim);
	int64_t n = 1;
	for (int64_t d : h.shape) n *= d;
	h.data.resize((size_t)n * info.size);
	const uint8_t *src = (const uint8_t *)dl->dl_tensor.data + dl->dl_tensor.byte_offset;
	if (!dl->dl_tensor.strides) { memcpy(h.data.data(), src, h.data.size()); return true; }
	std::vector<int64_t> idx(h.shape.size(), 0);
	for (int64_t k = 0; k < n; k++) {
		int64_t off = 0;
		for (size_t a = 0; a < h.shape.size(); a++) off += idx[a] * dl->dl_tensor.strides[a];
		memcpy(h.data.data() + (size_t)k * info.size, src + off * (int64_t)info.size, info.size);
		for (size_t a = h.shape.size(); a-- > 0;) { if (++idx[a] < h.shape[a]) break; idx[a] = 0; }
	}
	return true;
}

std::string message_of(const std::vector<Diag> &ds)
{
	for (const Diag &d : ds) if (d.severity == "error") return d.phase + " error: " + d.file + ":" + std::to_string(d.line) + ":" + std::to_string(d.col) + ": " + d.message;
	return "";
}

bool options_of(const char *const *options, size_t noptions, RunOptions &opt, const char *fn)
{
	for (size_t i = 0; i < noptions; i++) {
		std::string o = options[i] ? options[i] : "";
		if (o == "merge_check=true" || o == "merge_check=1") opt.merge_check = true;
		else if (o == "merge_check=false" || o == "merge_check=0") opt.merge_check = false;
		else if (o.compare(0, 6, "lower=") == 0) opt.lower = o.substr(6);
		else if (o == "explain=true" || o == "explain=1") opt.explain = true;
		else if (o == "pushdown=false" || o == "pushdown=0") opt.pushdown = false;
		else if (o == "prune=false" || o == "prune=0") opt.prune = false;
		else if (o == "kernels=true" || o == "kernels=1") opt.kernels = true;
		else if (o == "kernels=false" || o == "kernels=0") opt.kernels = false;
		else if ((o == "checks=false" || o == "checks=0") && !strcmp(fn, "sk_lang_build")) opt.checks = false;
		else if ((o == "checks=true" || o == "checks=1") && !strcmp(fn, "sk_lang_build")) opt.checks = true;
		else if ((o == "numerics=exact" || o == "numerics=llama.cpp" || o == "numerics=auto" || o == "numerics=mixed") && !strcmp(fn, "sk_lang_build")) opt.numerics = o.substr(9);
		else if (o.compare(0, 7, "policy.") == 0 && o.find('=') != std::string::npos) opt.policy.push_back(o.substr(7));
		else if (o.compare(0, 5, "bind.") == 0 && o.find('=') != std::string::npos) opt.binds.push_back({ o.substr(5, o.find('=') - 5), o.substr(o.find('=') + 1) });
		else if (o.compare(0, 6, "state=") == 0 && o.size() > 6 && !strcmp(fn, "sk_lang_compile")) opt.states.push_back(o.substr(6));
		else { fail(SK_E_INVALID_ARGUMENT, "%s(): unknown option '%s' (merge_check=true|false, lower=<target>, explain=true, pushdown=false, prune=false, kernels=true, policy.<key>=<value>, bind.<input>=<path>%s)", fn, o.c_str(), !strcmp(fn, "sk_lang_compile") ? ", state=<name>" : !strcmp(fn, "sk_lang_build") ? ", checks=false, numerics=exact|llama.cpp|auto|mixed" : ""); return false; }
	}
	return true;
}

bool inputs_of(const sk_lang_tensor *inputs, size_t ninputs, std::vector<std::pair<std::string, HostTensor>> &in, const char *fn)
{
	for (size_t i = 0; i < ninputs; i++) {
		HostTensor h;
		std::string why;
		if (!inputs[i].name) { fail(SK_E_INVALID_ARGUMENT, "%s(): an input without a name", fn); return false; }
		if (!from_dl(inputs[i].tensor, h, why)) { fail(SK_E_INVALID_ARGUMENT, "%s(): the input '%s' is %s", fn, inputs[i].name, why.c_str()); return false; }
		in.push_back({ inputs[i].name, std::move(h) });
	}
	return true;
}

void outputs_to(const std::vector<std::pair<std::string, HostTensor>> &out, sk_lang_tensor **outputs, size_t *noutputs)
{
	sk_lang_tensor *o = (sk_lang_tensor *)calloc(out.size() ? out.size() : 1, sizeof *o);
	for (size_t i = 0; i < out.size(); i++) { o[i].name = dup(out[i].first); o[i].tensor = to_dl(out[i].second); }
	*outputs = o; *noutputs = out.size();
}

} // namespace

struct sk_lang_program { std::shared_ptr<Program> p; };

extern "C" {

SK_API sk_status sk_lang_check(const char *path, const char *source, size_t len, char **json_out)
{
	std::string src;
	if (json_out) *json_out = nullptr;
	if (!source_of(path, source, len, src)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_check(): cannot read %s", path ? path : "(no path and no source)");
	try {
		std::unique_ptr<Module> m = load(path, src.data(), src.size());
		if (json_out) *json_out = dup(diags_json(m->diags));
		if (m->failed()) return fail(SK_E_VALUE, "%s", message_of(m->diags).c_str());
	} catch (std::exception &e) {
		return fail(SK_E_INTERNAL, "sk_lang_check(): %s", e.what());
	}
	return SK_OK;
}

SK_API sk_status sk_lang_signatures(const char *path, const char *source, size_t len, char **json_out)
{
	std::string src;
	if (!json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_signatures(): NULL argument");
	*json_out = nullptr;
	if (!source_of(path, source, len, src)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_signatures(): cannot read %s", path ? path : "(no path and no source)");
	try {
		std::unique_ptr<Module> m = load(path, src.data(), src.size());
		if (m->failed()) { *json_out = dup(diags_json(m->diags)); return fail(SK_E_VALUE, "%s", message_of(m->diags).c_str()); }
		*json_out = dup(signatures_json(*m));
	} catch (std::exception &e) {
		return fail(SK_E_INTERNAL, "sk_lang_signatures(): %s", e.what());
	}
	return SK_OK;
}

SK_API sk_status sk_lang_run(const char *path, const char *source, size_t len, const sk_lang_tensor *inputs, size_t ninputs, const char *const *options,
                             size_t noptions, sk_lang_tensor **outputs, size_t *noutputs, char **json_out)
{
	std::string src;
	if (json_out) *json_out = nullptr;
	if (!outputs || !noutputs || (ninputs && !inputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_run(): NULL argument");
	*outputs = nullptr; *noutputs = 0;
	if (!source_of(path, source, len, src)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_run(): cannot read %s", path ? path : "(no path and no source)");
	RunOptions opt;
	std::vector<std::pair<std::string, HostTensor>> in;
	if (!options_of(options, noptions, opt, "sk_lang_run") || !inputs_of(inputs, ninputs, in, "sk_lang_run")) return SK_E_INVALID_ARGUMENT;
	std::vector<Diag> diags;
	try {
		std::unique_ptr<Module> m = load(path, src.data(), src.size());
		diags = m->diags;
		if (!m->failed()) {
			std::vector<std::pair<std::string, HostTensor>> out = run(*m, in, opt);
			diags = m->diags;
			sk_lang_tensor *o = (sk_lang_tensor *)calloc(out.size() ? out.size() : 1, sizeof *o);
			for (size_t i = 0; i < out.size(); i++) { o[i].name = dup(out[i].first); o[i].tensor = to_dl(out[i].second); }
			*outputs = o; *noutputs = out.size();
		}
	} catch (Error &e) {
		diags.push_back(e.d);
	} catch (std::exception &e) {
		return fail(SK_E_INTERNAL, "sk_lang_run(): %s", e.what());
	} catch (bld::Fail &e) {   /* (a builder error the interpreter did not turn into a diagnostic: an internal error) */
		return fail(SK_E_INTERNAL, "sk_lang_run(): %s", e.msg.c_str());
	}
	if (json_out) *json_out = dup(diags_json(diags));
	for (const Diag &d : diags) if (d.severity == "error") return fail(SK_E_VALUE, "%s", message_of(diags).c_str());
	return SK_OK;
}

SK_API sk_status sk_lang_compile(const char *path, const char *source, size_t len, const sk_lang_tensor *inputs, size_t ninputs,
                                 const char *const *options, size_t noptions, sk_lang_program **out, char **json_out)
{
	std::string src;
	if (json_out) *json_out = nullptr;
	if (!out || (ninputs && !inputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_compile(): NULL argument");
	*out = nullptr;
	if (!source_of(path, source, len, src)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_compile(): cannot read %s", path ? path : "(no path and no source)");
	RunOptions opt;
	std::vector<std::pair<std::string, HostTensor>> in;
	if (!options_of(options, noptions, opt, "sk_lang_compile") || !inputs_of(inputs, ninputs, in, "sk_lang_compile")) return SK_E_INVALID_ARGUMENT;
	std::vector<Diag> diags;
	try {
		std::unique_ptr<Module> m = load(path, src.data(), src.size());
		diags = m->diags;
		if (!m->failed()) {
			std::shared_ptr<Program> p = compile(std::move(m), in, opt);
			diags = compile_notes(*p);
			*out = new sk_lang_program{ p };
		}
	} catch (Error &e) {
		diags.push_back(e.d);
	} catch (std::exception &e) {
		return fail(SK_E_INTERNAL, "sk_lang_compile(): %s", e.what());
	} catch (bld::Fail &e) {   /* (a builder error the interpreter did not turn into a diagnostic: an internal error) */
		return fail(SK_E_INTERNAL, "sk_lang_compile(): %s", e.msg.c_str());
	}
	if (json_out) *json_out = dup(diags_json(diags));
	for (const Diag &d : diags) if (d.severity == "error") { delete *out; *out = nullptr; return fail(SK_E_VALUE, "%s", message_of(diags).c_str()); }
	return SK_OK;
}

SK_API sk_status sk_lang_program_run(sk_lang_program *p, const sk_lang_tensor *inputs, size_t ninputs, sk_lang_tensor **outputs, size_t *noutputs,
                                     char **json_out)
{
	if (json_out) *json_out = nullptr;
	if (!p || !outputs || !noutputs || (ninputs && !inputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_program_run(): NULL argument");
	*outputs = nullptr; *noutputs = 0;
	std::vector<std::pair<std::string, HostTensor>> in;
	if (!inputs_of(inputs, ninputs, in, "sk_lang_program_run")) return SK_E_INVALID_ARGUMENT;
	std::vector<Diag> diags;
	try {
		std::vector<std::pair<std::string, HostTensor>> out = run(*p->p, in, diags);
		outputs_to(out, outputs, noutputs);
	} catch (Error &e) {
		diags.push_back(e.d);
	} catch (std::exception &e) {
		return fail(SK_E_INTERNAL, "sk_lang_program_run(): %s", e.what());
	} catch (bld::Fail &e) {   /* (a builder error the interpreter did not turn into a diagnostic: an internal error) */
		return fail(SK_E_INTERNAL, "sk_lang_program_run(): %s", e.msg.c_str());
	}
	if (json_out) *json_out = dup(diags_json(diags));
	for (const Diag &d : diags) if (d.severity == "error") { sk_lang_free_outputs(*outputs, *noutputs); *outputs = nullptr; *noutputs = 0; return fail(SK_E_VALUE, "%s", message_of(diags).c_str()); }
	return SK_OK;
}

SK_API sk_status sk_lang_program_share_states(sk_lang_program *to, sk_lang_program *from)
{
	if (!to || !from) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_program_share_states(): NULL argument");
	try { share_states(*to->p, *from->p); }
	catch (Error &e) { return fail(SK_E_VALUE, "%s", e.d.message.c_str()); }
	return SK_OK;
}

SK_API void sk_lang_program_free(sk_lang_program *p) { delete p; }

SK_API sk_status sk_lang_build(sk_context *ctx, const char *path, const char *source, size_t len, const sk_lang_arg *args, size_t nargs,
                               const char *const *options, size_t noptions, sk_named_expr **outputs, size_t *noutputs, sk_lang_run_check **checks,
                               size_t *nchecks, char **json_out)
{
	std::string src;
	if (json_out) *json_out = nullptr;
	if (!ctx || !outputs || !noutputs || !checks || !nchecks || (nargs && !args)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_build(): NULL argument");
	*outputs = nullptr; *noutputs = 0; *checks = nullptr; *nchecks = 0;
	if (!source_of(path, source, len, src)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_build(): cannot read %s", path ? path : "(no path and no source)");
	RunOptions opt;
	if (!options_of(options, noptions, opt, "sk_lang_build")) return SK_E_INVALID_ARGUMENT;
	if (!opt.lower.empty() || !opt.states.empty() || !opt.binds.empty()) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_build(): lower=, state= and bind. do not apply: the caller places, keeps and binds");
	std::vector<BuildArg> in;
	for (size_t i = 0; i < nargs; i++) {
		if (!args[i].name || (!args[i].expr && !(args[i].key && args[i].resolve))) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_build(): argument %zu has no name, or no expression (only a field may be resolved later)", i);
		in.push_back({ args[i].name, args[i].key ? args[i].key : "", args[i].expr, args[i].resolve, args[i].ctx });
	}
	std::vector<Diag> diags;
	try {
		std::unique_ptr<Module> m = load(path, src.data(), src.size());
		diags = m->diags;
		if (!m->failed()) {
			Built b = build_dims(*m, ctx, in, opt);
			diags = m->diags;
			sk_named_expr *o = (sk_named_expr *)calloc(b.outs.size() ? b.outs.size() : 1, sizeof *o);
			for (size_t i = 0; i < b.outs.size(); i++) { o[i].name = dup(b.outs[i].first); o[i].expr = b.outs[i].second.p; sk_expr_retain(o[i].expr); }
			sk_lang_run_check *c = (sk_lang_run_check *)calloc(b.checks.size() ? b.checks.size() : 1, sizeof *c);
			for (size_t i = 0; i < b.checks.size(); i++) {
				c[i].bad = b.checks[i].bad.p; sk_expr_retain(c[i].bad);
				c[i].value = b.checks[i].val.p; sk_expr_retain(c[i].value);
				c[i].message = dup(b.checks[i].msg); c[i].file = dup(b.checks[i].d.file);
				c[i].line = b.checks[i].d.line; c[i].column = b.checks[i].d.col;
			}
			*outputs = o; *noutputs = b.outs.size(); *checks = c; *nchecks = b.checks.size();
		}
	} catch (Error &e) {
		diags.push_back(e.d);
	} catch (std::exception &e) {
		return fail(SK_E_INTERNAL, "sk_lang_build(): %s", e.what());
	} catch (bld::Fail &e) {
		return fail(SK_E_INTERNAL, "sk_lang_build(): %s", e.msg.c_str());
	}
	if (json_out) *json_out = dup(diags_json(diags));
	for (const Diag &d : diags) if (d.severity == "error") { sk_lang_free_built(*outputs, *noutputs, *checks, *nchecks); *outputs = nullptr; *noutputs = 0; *checks = nullptr; *nchecks = 0; return fail(SK_E_VALUE, "%s", message_of(diags).c_str()); }
	return SK_OK;
}

SK_API void sk_lang_free_built(sk_named_expr *outputs, size_t noutputs, sk_lang_run_check *checks, size_t nchecks)
{
	for (size_t i = 0; outputs && i < noutputs; i++) { free((void *)outputs[i].name); if (outputs[i].expr) sk_expr_release(outputs[i].expr); }
	free(outputs);
	for (size_t i = 0; checks && i < nchecks; i++) {
		if (checks[i].bad) sk_expr_release(checks[i].bad);
		if (checks[i].value) sk_expr_release(checks[i].value);
		free(checks[i].message); free(checks[i].file);
	}
	free(checks);
}

SK_API void sk_lang_free_outputs(sk_lang_tensor *outputs, size_t n)
{
	if (!outputs) return;
	for (size_t i = 0; i < n; i++) {
		free((void *)outputs[i].name);
		if (outputs[i].tensor && outputs[i].tensor->deleter) outputs[i].tensor->deleter(outputs[i].tensor);
	}
	free(outputs);
}

} // extern "C"
