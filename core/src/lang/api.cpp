// SPDX-License-Identifier: MIT OR Apache-2.0
/* SkeinLang's experimental C ABI (skein.h): check a source, run a script with named tensor inputs. */
#include "lang.h"
#include "../core.h"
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

} // namespace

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

SK_API sk_status sk_lang_run(const char *path, const char *source, size_t len, const sk_lang_tensor *inputs, size_t ninputs, const char *const *options,
                             size_t noptions, sk_lang_tensor **outputs, size_t *noutputs, char **json_out)
{
	std::string src;
	if (json_out) *json_out = nullptr;
	if (!outputs || !noutputs || (ninputs && !inputs)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_run(): NULL argument");
	*outputs = nullptr; *noutputs = 0;
	if (!source_of(path, source, len, src)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_run(): cannot read %s", path ? path : "(no path and no source)");
	RunOptions opt;
	for (size_t i = 0; i < noptions; i++) {
		std::string o = options[i] ? options[i] : "";
		if (o == "merge_check=true" || o == "merge_check=1") opt.merge_check = true;
		else if (o == "merge_check=false" || o == "merge_check=0") opt.merge_check = false;
		else if (o.compare(0, 6, "lower=") == 0) opt.lower = o.substr(6);
		else if (o == "explain=true" || o == "explain=1") opt.explain = true;
		else if (o.compare(0, 7, "policy.") == 0 && o.find('=') != std::string::npos) opt.policy.push_back(o.substr(7));
		else if (o.compare(0, 5, "bind.") == 0 && o.find('=') != std::string::npos) opt.binds.push_back({ o.substr(5, o.find('=') - 5), o.substr(o.find('=') + 1) });
		else return fail(SK_E_INVALID_ARGUMENT, "sk_lang_run(): unknown option '%s' (merge_check=true|false, lower=<target>, explain=true, policy.<key>=<value>, bind.<input>=<path>)", o.c_str());
	}
	std::vector<std::pair<std::string, HostTensor>> in;
	for (size_t i = 0; i < ninputs; i++) {
		HostTensor h;
		std::string why;
		if (!inputs[i].name) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_run(): an input without a name");
		if (!from_dl(inputs[i].tensor, h, why)) return fail(SK_E_INVALID_ARGUMENT, "sk_lang_run(): the input '%s' is %s", inputs[i].name, why.c_str());
		in.push_back({ inputs[i].name, std::move(h) });
	}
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
	}
	if (json_out) *json_out = dup(diags_json(diags));
	for (const Diag &d : diags) if (d.severity == "error") return fail(SK_E_VALUE, "%s", message_of(diags).c_str());
	return SK_OK;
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
