// SPDX-License-Identifier: MIT OR Apache-2.0
/* skl: SkeinLang's reference interpreter and its lowering from the command line (libskein's experimental sk_lang_* entry points).
 *
 *   skl check <file.skein>                                  parse and load-phase diagnostics; exit 1 on an error
 *   skl run [options] <file.skein>                          run a script and print its outputs; options: --merge-check, --lower <target>,
 *                                                           --bind <input>=<file> (a checkpoint or tensor file as a record of tensors, a .json
 *                                                           file as a record), --policy <key>=<value>, --explain (the named operations and the
 *                                                           placement of the lowered program, on stderr), --no-pushdown (compute
 *                                                           a foreach's whole result even where only part is read: to compare),
 *                                                           --no-prune (build both branches of an if on a loop's position: to compare)
 *   skl generate [options] --tokens <id,id,...> --steps <n> <file.skein>
 *                                                           greedy decoding: the script's value is a function of `tokens` (Int64 [t]) giving the
 *                                                           next token's id (the argmax of the last token's logits); each step runs it on the
 *                                                           sequence so far; prints the ids and the time per step
 *   skl test [--lower <target> [--kernels | --generated]] <dir> [name ...]
 *                                                           the conformance suite (skeinlang/conformance): every case, the merge check on;
 *                                                           --kernels: lowered with generated kernels (kernels=true), --generated: and each kernel
 *                                                           formed must run as generated code on the target (not its decomposition)
 *
 * A target is "reference", "pjrt" or a ggml device ("ggml-cpu:0", "ggml-cuda:0", "ggml-vulkan:0", "ggml-metal:0"). With --lower, each case
 * also runs lowered onto libskein's graphs on that target and is compared with the interpreter (the oracle): the same outputs (floats
 * within the merge check's tolerance: relative 1e-9 Float64, 1e-4 Float32, 1e-2 16-bit, of the larger value plus the largest magnitude;
 * integers and Bools exactly), or an error of the same phase at the same position. A case the lowering can't build yet ("not lowered
 * yet: ..." build errors) is counted per construct, not failed; so are the cases whose error is the merge check's (the interpreter's
 * checked mode: the lowering runs a merge loop in order).
 *
 * A conformance case is a .skein file with directives in comments that start with //!:
 *   //! error <phase> <line>:<column> <text>   the case must fail in that phase, at that position, with a message containing the text
 *   //! run <path>                            run that file (relative to the case) instead of the case itself
 *   //! input <name> = <NumPy expression>      an input (make.py computes it into <case>.expect)
 *   //! expect [<output>] = <NumPy expression> an expected output: the plain-math or NumPy answer (make.py computes it into <case>.expect)
 *   //! warning <phase> <line>:<column> <text> a warning the run must give (one directive each; any other warning fails the case)
 *   //! bind <input>=<file>                   the input bound to a checkpoint or tensor file, relative to the case (round 80)
 *   //! tol <rtol> [<atol>]                   the tolerance for floats (default: relative 1e-12 Float64, 1e-6 Float32, 1e-3 16-bit)
 *   //! kernels <n>                           (compiler round 1) test --kernels: the lowering forms n generated kernels
 * <case>.expect (written by make.py, never by hand) holds the inputs and expected outputs as numbers. */
#include "skein.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <ctime>
#include <functional>
#include <fstream>
#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Hold {
	DLManagedTensorVersioned t;
	std::vector<int64_t> shape;
	std::vector<uint8_t> data;
};
void hold_delete(DLManagedTensorVersioned *t) { delete (Hold *)t->manager_ctx; }

sk_dtype dtype_of(const std::string &n)
{
	static const std::map<std::string, sk_dtype> m = { { "bool", SK_BOOL }, { "i8", SK_INT8 }, { "i16", SK_INT16 }, { "i32", SK_INT32 }, { "i64", SK_INT64 },
		{ "u8", SK_UINT8 }, { "u16", SK_UINT16 }, { "u32", SK_UINT32 }, { "u64", SK_UINT64 }, { "f16", SK_FLOAT16 }, { "f32", SK_FLOAT32 },
		{ "f64", SK_FLOAT64 }, { "bf16", SK_BFLOAT16 } };
	auto it = m.find(n);
	return it == m.end() ? SK_DTYPE_UNKNOWN : it->second;
}
const char *dtype_name(sk_dtype d)
{
	switch (d) {
	case SK_BOOL: return "bool"; case SK_INT8: return "i8"; case SK_INT16: return "i16"; case SK_INT32: return "i32"; case SK_INT64: return "i64";
	case SK_UINT8: return "u8"; case SK_UINT16: return "u16"; case SK_UINT32: return "u32"; case SK_UINT64: return "u64";
	case SK_FLOAT16: return "f16"; case SK_FLOAT32: return "f32"; case SK_FLOAT64: return "f64"; case SK_BFLOAT16: return "bf16";
	default: return sk_dtype_name(d);
	}
}

struct Tensor {
	sk_dtype dt = SK_FLOAT64;
	std::vector<int64_t> shape;
	std::vector<double> v;   /* the values (integers exactly up to 2^53; the suite's are small) */
	std::vector<std::string> raw;   /* as written: nan, inf, integers beyond 2^53 */
};

size_t esize(sk_dtype d) { sk_dtype_info i; sk_dtype_describe(d, &i); return i.size; }
bool is_float(sk_dtype d) { sk_dtype_info i; sk_dtype_describe(d, &i); return i.kind == SK_KIND_FLOAT; }

DLManagedTensorVersioned *to_dl(const Tensor &t)
{
	Hold *h = new Hold;
	memset(&h->t, 0, sizeof h->t);
	h->shape = t.shape;
	size_t es = esize(t.dt);
	h->data.resize(t.v.size() * es + 1);
	for (size_t k = 0; k < t.v.size(); k++) {
		if (is_float(t.dt)) sk_convert(SK_FLOAT64, &t.v[k], 1, t.dt, h->data.data() + k * es, 1, 1);
		else { int64_t i = strtoll(t.raw[k].c_str(), nullptr, 10); sk_convert(SK_INT64, &i, 1, t.dt, h->data.data() + k * es, 1, 1); }
	}
	h->t.version.major = DLPACK_MAJOR_VERSION; h->t.version.minor = DLPACK_MINOR_VERSION;
	h->t.manager_ctx = h; h->t.deleter = hold_delete;
	h->t.dl_tensor.data = h->data.data();
	h->t.dl_tensor.device.device_type = kDLCPU;
	h->t.dl_tensor.ndim = (int32_t)t.shape.size();
	sk_dtype_to_dlpack(t.dt, &h->t.dl_tensor.dtype);
	h->t.dl_tensor.shape = h->shape.empty() ? nullptr : h->shape.data();
	return &h->t;
}

/* "<dtype> <ndim> <dims...> : <values...>" */
bool parse_tensor(std::istringstream &in, Tensor &t)
{
	std::string dt;
	size_t nd;
	if (!(in >> dt >> nd)) return false;
	t.dt = dtype_of(dt);
	if (t.dt == SK_DTYPE_UNKNOWN) return false;
	t.shape.resize(nd);
	for (size_t i = 0; i < nd; i++) if (!(in >> t.shape[i])) return false;
	std::string colon;
	if (!(in >> colon) || colon != ":") return false;
	std::string w;
	while (in >> w) { t.raw.push_back(w); t.v.push_back(strtod(w.c_str(), nullptr)); }
	int64_t n = 1;
	for (int64_t d : t.shape) n *= d;
	return (int64_t)t.v.size() == n;
}

double value_at(const DLManagedTensorVersioned *t, int64_t k, int64_t *iv)
{
	sk_dtype d;
	sk_dtype_from_dlpack(t->dl_tensor.dtype, &d);
	const uint8_t *p = (const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset + k * (int64_t)esize(d);
	double x;
	sk_convert(d, p, 1, SK_FLOAT64, &x, 1, 1);
	if (iv) sk_convert(d, p, 1, SK_INT64, iv, 1, 1);
	return x;
}

std::string read_file(const std::string &p)
{
	std::ifstream in(p, std::ios::binary);
	std::stringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

std::string dir_of(const std::string &p) { size_t s = p.rfind('/'); return s == std::string::npos ? "." : p.substr(0, s); }

void print_outputs(sk_lang_tensor *o, size_t n)
{
	for (size_t i = 0; i < n; i++) {
		const DLTensor &t = o[i].tensor->dl_tensor;
		sk_dtype d;
		sk_dtype_from_dlpack(t.dtype, &d);
		int64_t cnt = 1;
		printf("%s %s [", *o[i].name ? o[i].name : "-", dtype_name(d));
		for (int a = 0; a < t.ndim; a++) { printf("%s%lld", a ? ", " : "", (long long)t.shape[a]); cnt *= t.shape[a]; }
		printf("]:");
		for (int64_t k = 0; k < cnt && k < 64; k++) {
			int64_t iv;
			double x = value_at(o[i].tensor, k, &iv);
			if (is_float(d)) printf(" %.9g", x); else printf(" %lld", (long long)iv);
		}
		printf(cnt > 64 ? " ...\n" : "\n");
	}
}

/* the warnings in a diagnostics JSON array, each as "<phase> warning: <file>:<line>:<col>: <message>" (round 77) */
std::vector<std::string> warnings_of(const char *json)
{
	std::vector<std::string> w;
	if (!json) return w;
	std::string j = json;
	auto field = [&](size_t from, const char *name, bool str) {
		std::string key = std::string("\"") + name + "\":";
		size_t p = j.find(key, from);
		if (p == std::string::npos) return std::string();
		p += key.size();
		if (!str) { size_t e = j.find_first_of(",}", p); return j.substr(p, e - p); }
		std::string v;
		for (size_t k = p + 1; k < j.size() && j[k] != '"'; k++) {
			if (j[k] == '\\' && k + 1 < j.size()) {
				k++;
				if (j[k] == 'u' && k + 4 < j.size()) { v += (char)strtol(j.substr(k + 1, 4).c_str(), nullptr, 16); k += 4; }   /* (\u000a: ASCII only) */
				else v += j[k] == 'n' ? '\n' : j[k] == 't' ? '\t' : j[k];
			}
			else v += j[k];
		}
		return v;
	};
	for (size_t p = 0; (p = j.find("{\"severity\":", p)) != std::string::npos; p++)
		if (field(p, "severity", true) == "warning")
			w.push_back(field(p, "phase", true) + " warning: " + field(p, "file", true) + ":" + field(p, "line", false) + ":" + field(p, "column", false) + ": " + field(p, "message", true));
	return w;
}

static void skl_env_default(const char *k, const char *v)   /* an environment variable's value where it has none */
{
	if (getenv(k)) return;
#ifdef _WIN32
	_putenv_s(k, v);
#else
	setenv(k, v, 0);
#endif
}
bool g_kernels = false, g_generated = false;   /* (compiler round 1) test --kernels: lowered with generated kernels; --generated: each one must run as one */
int g_formed = 0, g_ran = 0, g_on_host = 0, g_kernel_cases = 0;
struct Run { sk_status st = SK_OK; std::string msg; sk_lang_tensor *out = nullptr; size_t nout = 0; bool split = false; std::vector<std::string> warnings; int formed = 0, ran = 0, on_host = 0; };
/* the explain diagnostic's counts: kernels formed by the lowering ("...: kernel <id>: ...") and run as generated code (the plans' gen_kernels) */
void kernel_counts(const char *json, int &formed, int &ran, int &on_host)
{
	formed = ran = on_host = 0;
	for (const char *p = json; p && (p = strstr(p, "; on reference:cpu: generated kernel")); p++) on_host++;   /* (the placement put their stage on the host's reference backend) */
	for (const char *p = json; p && (p = strstr(p, ": kernel ")); p++) formed++;
	int code = 0;   /* (a placed graph: its stages' generated kernels that ran as code, "...): generated code"; one plan: its gen_kernels) */
	for (const char *p = json; p && (p = strstr(p, "gen_kernels")); p++) { const char *c = strchr(p, ':'); if (c) ran += atoi(c + 1); }
	for (const char *p = json; p && (p = strstr(p, "gen_fused")); p++) { const char *c = strchr(p, ':'); if (c) ran -= atoi(c + 1); }   /* (compiler round 2: fusion's, of a model's graph, not the lowering's) */
	for (const char *p = json; p && (p = strstr(p, "): generated code")); p++) code++;
	ran = std::max(ran, code);
}
Run run_script(const std::string &path, const std::string &src, std::vector<sk_lang_tensor> &in, const std::string &lower, const std::vector<std::string> &binds = {})
{
	Run r;
	std::string lo = "lower=" + lower;
	std::vector<const char *> opts = { "merge_check=true" };
	if (!lower.empty()) opts.push_back(lo.c_str());
	if (!lower.empty() && g_kernels) { opts.push_back("kernels=true"); opts.push_back("explain=true"); }
	for (const std::string &b : binds) opts.push_back(b.c_str());
	char *json = nullptr;
	r.st = sk_lang_run(path.c_str(), src.data(), src.size(), in.data(), in.size(), opts.data(), opts.size(), &r.out, &r.nout, &json);
	if (json && strstr(json, "ran partly on reference:cpu")) r.split = true;
	if (!lower.empty() && g_kernels) kernel_counts(json, r.formed, r.ran, r.on_host);
	if (!lower.empty() && g_kernels && r.ran + r.on_host != r.formed && json && getenv("SKL_KERNELS_DEBUG")) fprintf(stderr, "%s: %s\n", path.c_str(), json);
	r.warnings = warnings_of(json);
	sk_free_string(json);
	if (r.st != SK_OK) r.msg = sk_last_error()->message ? sk_last_error()->message : "";
	return r;
}

/* the lowered run against the interpreter's */
std::string compare(const Run &want, const Run &got)
{
	if (want.st != SK_OK) {
		if (got.st == SK_OK) return "the interpreter fails (" + want.msg + "), the lowered program runs";
		/* "<phase> error: <file>:<line>:<col>: ": the same phase and position */
		size_t a = want.msg.find(": ", want.msg.find(" error: ") + 8), b = got.msg.find(": ", got.msg.find(" error: ") + 8);
		std::string wp = want.msg.substr(0, want.msg.find(' ')), gp = got.msg.substr(0, got.msg.find(' '));
		auto pos = [](const std::string &m, size_t end) { size_t c = m.rfind(':', end - 1); c = m.rfind(':', c - 1); return m.substr(c, end - c); };
		if (wp != gp || a == std::string::npos || b == std::string::npos || pos(want.msg, a) != pos(got.msg, b))
			return "the interpreter: " + want.msg + "; lowered: " + got.msg;
		return "";
	}
	if (got.st != SK_OK) return "lowered: " + got.msg;
	if (want.nout != got.nout) return "the interpreter gives " + std::to_string(want.nout) + " outputs, the lowered program " + std::to_string(got.nout);
	for (size_t i = 0; i < want.nout; i++) {
		const DLTensor &x = want.out[i].tensor->dl_tensor, &y = got.out[i].tensor->dl_tensor;
		std::string nm = *want.out[i].name ? std::string("'") + want.out[i].name + "'" : "the value";
		if (strcmp(want.out[i].name, got.out[i].name)) return std::string("output ") + want.out[i].name + " is " + got.out[i].name + " lowered";
		sk_dtype dx, dy;
		sk_dtype_from_dlpack(x.dtype, &dx); sk_dtype_from_dlpack(y.dtype, &dy);
		if (dx != dy) return nm + " is " + dtype_name(dx) + ", lowered " + dtype_name(dy);
		if (x.ndim != y.ndim || !std::equal(x.shape, x.shape + x.ndim, y.shape)) return nm + ": the lowered shape differs";
		int64_t n = 1;
		for (int k = 0; k < x.ndim; k++) n *= x.shape[k];
		double rt = dx == SK_FLOAT64 ? 1e-9 : dx == SK_FLOAT32 ? 1e-4 : 1e-2, big = 0;
		if (is_float(dx)) for (int64_t k = 0; k < n; k++) { double v = std::fabs(value_at(want.out[i].tensor, k, nullptr)); if (std::isfinite(v)) big = std::max(big, v); }
		for (int64_t k = 0; k < n; k++) {
			int64_t iu, iw;
			double u = value_at(want.out[i].tensor, k, &iu), w = value_at(got.out[i].tensor, k, &iw);
			bool ok = is_float(dx) ? (std::isnan(u) && std::isnan(w)) || u == w || std::fabs(u - w) <= rt * (std::max(std::fabs(u), std::fabs(w)) + big) : iu == iw;
			if (!ok) { char b[200]; snprintf(b, sizeof b, "%s element %lld is %.17g, lowered %.17g", nm.c_str(), (long long)k, u, w); return b; }
		}
	}
	return "";
}

std::string g_lower;
std::map<std::string, int> g_not_lowered;
int g_interp_only = 0, g_not_lowered_cases = 0, g_split = 0;

/* one conformance case: "" when it passes, else why not */
std::string run_case(const std::string &path)
{
	std::string src = read_file(path), line;
	std::istringstream lines(src);
	std::string err_phase, err_text, run_path = path;
	int err_line = -1, err_col = -1;
	double rtol = -1, atol = 0;
	bool has_expect = false;
	std::vector<std::string> binds;
	std::vector<std::string> warns;   /* expected warnings: "<phase> warning: \x01:<line>:<col>: \x02<text>" */
	int want_kernels = -1;            /* //! kernels <n>: lowered with --kernels, the generated kernels formed */
	while (std::getline(lines, line)) {
		if (line.compare(0, 4, "//! ") != 0) continue;
		std::istringstream d(line.substr(4));
		std::string kw;
		d >> kw;
		if (kw == "error") {
			std::string pos;
			d >> err_phase >> pos;
			if (sscanf(pos.c_str(), "%d:%d", &err_line, &err_col) != 2) return "bad directive: " + line;
			std::getline(d, err_text);
			size_t b = err_text.find_first_not_of(' ');
			err_text = b == std::string::npos ? "" : err_text.substr(b);
		} else if (kw == "warning") {   /* //! warning <phase> <line>:<col> <text>: a warning the run gives (round 77); one directive each */
			std::string ph, pos, text;
			d >> ph >> pos;
			std::getline(d, text);
			size_t b = text.find_first_not_of(' ');
			warns.push_back(ph + " warning: \x01:" + pos + ": \x02" + (b == std::string::npos ? "" : text.substr(b)));
		} else if (kw == "run") {
			std::string p; d >> p; run_path = dir_of(path) + "/" + p;
		} else if (kw == "bind") {   /* //! bind <input>=<file>: the input bound to a checkpoint or tensor file next to the case (round 80) */
			std::string b; d >> b;
			size_t eq = b.find('=');
			if (eq == std::string::npos) return "bad directive: " + line;
			binds.push_back("bind." + b.substr(0, eq + 1) + dir_of(path) + "/" + b.substr(eq + 1));
		} else if (kw == "tol") {
			d >> rtol; if (!(d >> atol)) atol = 0;
		} else if (kw == "kernels") {
			d >> want_kernels;
		} else if (kw == "expect" || kw == "input") has_expect = true;
		else return "unknown directive: " + line;
	}
	std::vector<std::pair<std::string, Tensor>> inputs, expects;
	if (has_expect) {
		std::string ex = read_file(path.substr(0, path.size() - 6) + ".expect");
		if (ex.empty()) return "no .expect file (run make.py)";
		std::istringstream el(ex);
		while (std::getline(el, line)) {
			std::istringstream d(line);
			std::string kw, name;
			d >> kw >> name;
			Tensor t;
			if (kw != "input" && kw != "output") continue;
			if (!parse_tensor(d, t)) return "bad .expect line: " + line.substr(0, 80);
			(kw == "input" ? inputs : expects).push_back({ name == "-" ? "" : name, t });
		}
	}
	std::vector<sk_lang_tensor> in;
	for (auto &i : inputs) in.push_back({ i.first.c_str(), to_dl(i.second) });
	std::string rs = read_file(run_path);
	if (rs.empty()) return "cannot read " + run_path;
	Run ir = run_script(run_path, rs, in, "", binds);
	if (!g_lower.empty()) {   /* the lowered program against the interpreter */
		Run lr = run_script(run_path, rs, in, g_lower, binds);
		for (auto &t : in) t.tensor->deleter(t.tensor);
		std::string why;
		size_t nl = lr.msg.find("not lowered yet: ");
		if (ir.st != SK_OK && ir.msg.find("the merge rule for") != std::string::npos) { g_interp_only++; why = "~interpreter only (the merge check)"; }
		else if (lr.st != SK_OK && nl != std::string::npos) {
			std::string what = lr.msg.substr(nl + 17);
			size_t cut = what.find_first_of("(:");
			what = what.substr(0, cut == std::string::npos ? what.size() : cut);
			while (!what.empty() && what.back() == ' ') what.pop_back();
			g_not_lowered[what]++; g_not_lowered_cases++;
			why = "~" + lr.msg.substr(nl);
		} else why = compare(ir, lr);
		if (g_kernels) {
			g_formed += lr.formed; g_ran += lr.ran; g_on_host += lr.on_host; g_kernel_cases += lr.formed > 0;
			if (why.empty() && want_kernels >= 0 && lr.formed != want_kernels) why = "formed " + std::to_string(lr.formed) + " generated kernels, the case expects " + std::to_string(want_kernels);
			if (why.empty() && g_generated && lr.ran + lr.on_host != lr.formed)   /* (a kernel whose stage the placement put on reference:cpu runs as its decomposition there) */
				why = "formed " + std::to_string(lr.formed) + " generated kernels, " + std::to_string(lr.ran) + " ran as generated code, " + std::to_string(lr.on_host) + " in stages placed on reference:cpu";
		}
		if (why.empty() && lr.split) { g_split++; why = "~ok, placed partly on reference:cpu (the target can't run every step)"; }
		sk_lang_free_outputs(ir.out, ir.nout);
		sk_lang_free_outputs(lr.out, lr.nout);
		return why;
	}
	for (auto &t : in) t.tensor->deleter(t.tensor);
	{   /* the warnings: each expected one given (its phase, position and text), no other */
		std::vector<bool> used(ir.warnings.size(), false);
		for (const std::string &w : warns) {
			size_t a = w.find('\x01'), b = w.find('\x02');
			std::string head = w.substr(0, a), pos = w.substr(a + 1, b - a - 1), text = w.substr(b + 1);
			bool found = false;
			for (size_t k = 0; k < ir.warnings.size() && !found; k++) {
				const std::string &g = ir.warnings[k];
				if (!used[k] && g.compare(0, head.size(), head) == 0 && g.find(pos) != std::string::npos && g.find(text) != std::string::npos) { used[k] = true; found = true; }
			}
			if (!found) { sk_lang_free_outputs(ir.out, ir.nout); return "expected the " + head + "at " + pos.substr(1, pos.size() - 3) + " containing '" + text + "'" + (ir.warnings.empty() ? ", got none" : ", got: " + ir.warnings[0]); }
		}
		for (size_t k = 0; k < ir.warnings.size(); k++) if (!used[k]) { sk_lang_free_outputs(ir.out, ir.nout); return "an unexpected " + ir.warnings[k]; }
	}
	sk_status st = ir.st;
	sk_lang_tensor *out = ir.out;
	size_t nout = ir.nout;
	std::string why;
	if (!err_phase.empty()) {
		if (st == SK_OK) { sk_lang_free_outputs(out, nout); return "expected a " + err_phase + " error, but it ran"; }
		std::string msg = ir.msg;
		char want[64];
		snprintf(want, sizeof want, "%s error: ", err_phase.c_str());
		char pos[64];
		snprintf(pos, sizeof pos, ":%d:%d: ", err_line, err_col);
		if (msg.compare(0, strlen(want), want) != 0 || msg.find(pos) == std::string::npos || msg.find(err_text) == std::string::npos)
			return "expected " + err_phase + " error at " + std::to_string(err_line) + ":" + std::to_string(err_col) + " containing '" + err_text + "', got: " + msg;
		return "";
	}
	if (st != SK_OK) return "failed: " + ir.msg;
	if (!has_expect) { sk_lang_free_outputs(out, nout); return "no expectation (//! expect or //! error)"; }
	std::map<std::string, sk_lang_tensor *> got;
	for (size_t i = 0; i < nout; i++) got[out[i].name] = &out[i];
	if (got.size() != expects.size()) why = "expected " + std::to_string(expects.size()) + " outputs, got " + std::to_string(got.size());
	for (auto &e : expects) {
		if (!why.empty()) break;
		auto g = got.find(e.first);
		if (g == got.end()) { why = "no output '" + e.first + "'"; break; }
		const DLTensor &t = g->second->tensor->dl_tensor;
		sk_dtype d;
		sk_dtype_from_dlpack(t.dtype, &d);
		std::vector<int64_t> shape(t.shape, t.shape + t.ndim);
		std::string nm = e.first.empty() ? "the value" : "'" + e.first + "'";
		if (d != e.second.dt) { why = nm + " is " + dtype_name(d) + ", expected " + dtype_name(e.second.dt); break; }
		if (shape != e.second.shape) { why = nm + " has another shape than expected"; break; }
		double rt = rtol >= 0 ? rtol : d == SK_FLOAT64 ? 1e-12 : d == SK_FLOAT32 ? 1e-6 : 1e-3;
		for (size_t k = 0; k < e.second.v.size(); k++) {
			int64_t iv;
			double x = value_at(g->second->tensor, (int64_t)k, &iv), y = e.second.v[k];
			bool ok;
			if (is_float(d)) ok = (std::isnan(x) && std::isnan(y)) || x == y || std::fabs(x - y) <= atol + rt * std::fabs(y);
			else ok = iv == strtoll(e.second.raw[k].c_str(), nullptr, 10);
			if (!ok) { char b[200]; snprintf(b, sizeof b, "%s element %zu is %.17g, expected %.17g", nm.c_str(), k, x, y); why = b; break; }
		}
	}
	sk_lang_free_outputs(out, nout);
	return why;
}

} // namespace

double secs(const struct timespec &a, const struct timespec &b) { return (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9; }

/* skl generate with states (round 73): the script compiled twice with sk_lang_compile, for the prompt (tokens [P], position 0) and for one
 * token (tokens [1]); each run's outputs named as a state are the next run's inputs (a key/value cache of a fixed capacity), its output
 * "next" the next token's id. The loop is the host's. Round 74: the states stay on the device (compile option state=<name>): the prefill
 * takes them as zeros from the host, the decode program shares them (sk_lang_program_share_states) and its runs update them in place;
 * --host-state passes them through the host every run instead (round 73's way, for comparison) */
int decode(const char *path, const std::string &src, const std::vector<const char *> &opts, std::vector<int64_t> tokens, long steps,
           const std::vector<std::string> &states, const std::string &position, const std::function<void(const char *)> &notes, bool host_state)
{
	struct State { std::string name; sk_dtype dt; std::vector<int64_t> shape; DLManagedTensorVersioned *t = nullptr; };
	std::vector<State> st;
	for (const std::string &s : states) {   /* name=dtype[d0,d1,...] */
		size_t eq = s.find('='), lb = s.find('['), rb = s.find(']');
		if (eq == std::string::npos || lb == std::string::npos || rb == std::string::npos || lb < eq) { fprintf(stderr, "skl generate: --state %s: name=dtype[dims]\n", s.c_str()); return 2; }
		State x;
		x.name = s.substr(0, eq);
		x.dt = dtype_of(s.substr(eq + 1, lb - eq - 1));
		if (x.dt == SK_DTYPE_UNKNOWN) { fprintf(stderr, "skl generate: --state %s: unknown dtype\n", s.c_str()); return 2; }
		std::stringstream ss(s.substr(lb + 1, rb - lb - 1));
		std::string w;
		int64_t n = 1;
		while (std::getline(ss, w, ',')) { x.shape.push_back(strtoll(w.c_str(), nullptr, 10)); n *= x.shape.back(); }
		Tensor z;
		z.dt = x.dt; z.shape = x.shape;
		z.v.assign((size_t)n, 0.0); z.raw.assign((size_t)n, "0");
		x.t = to_dl(z);
		st.push_back(x);
	}
	auto ids = [](const std::vector<int64_t> &v) { Tensor t; t.dt = SK_INT64; t.shape = { (int64_t)v.size() }; for (int64_t id : v) { t.raw.push_back(std::to_string(id)); t.v.push_back((double)id); } return to_dl(t); };
	auto scalar = [](int64_t v) { Tensor t; t.dt = SK_INT64; t.raw.push_back(std::to_string(v)); t.v.push_back((double)v); return to_dl(t); };
	auto inputs = [&](DLManagedTensorVersioned *tok, DLManagedTensorVersioned *pos, bool with_states) {
		std::vector<sk_lang_tensor> in = { { "tokens", tok } };
		if (!position.empty()) in.push_back({ position.c_str(), pos });
		if (with_states) for (State &x : st) in.push_back({ x.name.c_str(), x.t });
		return in;
	};
	std::vector<std::string> sopt;
	std::vector<const char *> copts = opts;
	if (!host_state) for (State &x : st) sopt.push_back("state=" + x.name);
	for (const std::string &o : sopt) copts.push_back(o.c_str());
	auto compile = [&](size_t ntok, sk_lang_program **p, double *sec) {
		DLManagedTensorVersioned *tok = ids(std::vector<int64_t>(ntok, 0)), *pos = scalar(0);
		std::vector<sk_lang_tensor> in = inputs(tok, pos, true);
		char *json = nullptr;
		struct timespec t0, t1;
		clock_gettime(CLOCK_MONOTONIC, &t0);
		sk_status s = sk_lang_compile(path, src.data(), src.size(), in.data(), in.size(), copts.data(), copts.size(), p, &json);
		clock_gettime(CLOCK_MONOTONIC, &t1);
		*sec = secs(t0, t1);
		tok->deleter(tok); pos->deleter(pos);
		if (s != SK_OK) { fprintf(stderr, "compile: %s\n", sk_last_error()->message); sk_free_string(json); return false; }
		notes(json);
		sk_free_string(json);
		return true;
	};
	sk_lang_program *pre = nullptr, *dec = nullptr;
	/* one run: the next id, the states replaced by their outputs */
	auto run = [&](sk_lang_program *p, const std::vector<int64_t> &tok, int64_t at, int64_t *next, bool show) {
		DLManagedTensorVersioned *tt = ids(tok), *pp = scalar(at);
		std::vector<sk_lang_tensor> in = inputs(tt, pp, host_state || p == pre);
		sk_lang_tensor *out = nullptr;
		size_t nout = 0;
		char *json = nullptr;
		sk_status s = sk_lang_program_run(p, in.data(), in.size(), &out, &nout, &json);
		tt->deleter(tt); pp->deleter(pp);
		if (s != SK_OK) { fprintf(stderr, "run: %s\n", sk_last_error()->message); sk_free_string(json); return false; }
		if (show) notes(json);
		sk_free_string(json);
		bool have = false;
		for (size_t i = 0; i < nout; i++) {
			std::string n = out[i].name ? out[i].name : "";
			if (n == "next") { value_at(out[i].tensor, 0, next); have = true; continue; }
			for (State &x : st) if (x.name == n) { x.t->deleter(x.t); x.t = out[i].tensor; out[i].tensor = nullptr; }
		}
		sk_lang_free_outputs(out, nout);
		if (!have) { fprintf(stderr, "skl generate: the script has no output 'next'\n"); return false; }
		return true;
	};
	double cp = 0, cd = 0;
	int rc = 1;
	std::vector<int64_t> gen;
	struct timespec t0, t1;
	int64_t next = 0;
	if (!compile(tokens.size(), &pre, &cp)) goto done;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	if (!run(pre, tokens, 0, &next, true)) goto done;
	clock_gettime(CLOCK_MONOTONIC, &t1);
	fprintf(stderr, "prefill: %zu tokens, compiled in %.2f s, ran in %.3f s (the first run: placed and planned)\n", tokens.size(), cp, secs(t0, t1));
	gen.push_back(next);
	if (steps > 1) {
		if (!compile(1, &dec, &cd)) goto done;
		if (!host_state && sk_lang_program_share_states(dec, pre) != SK_OK) { fprintf(stderr, "skl generate: %s\n", sk_last_error()->message); goto done; }
		double first = 0, rest = 0;
		for (long k = 1; k < steps; k++) {
			int64_t at = (int64_t)(tokens.size() + gen.size() - 1);
			clock_gettime(CLOCK_MONOTONIC, &t0);
			if (!run(dec, { gen.back() }, at, &next, k == 1)) goto done;
			clock_gettime(CLOCK_MONOTONIC, &t1);
			(k == 1 ? first : rest) += secs(t0, t1);
			gen.push_back(next);
		}
		fprintf(stderr, "decode: compiled in %.2f s; the first step %.3f s (placed and planned), then %.4f s a token (%.1f tokens/s) over %ld steps\n",
		        cd, first, steps > 2 ? rest / (steps - 2) : 0.0, steps > 2 && rest > 0 ? (steps - 2) / rest : 0.0, steps - 2);
	}
	for (size_t i = 0; i < gen.size(); i++) printf("%s%lld", i ? "," : "", (long long)gen[i]);
	printf("\n");
	rc = 0;
done:
	if (pre) sk_lang_program_free(pre);
	if (dec) sk_lang_program_free(dec);
	for (State &x : st) if (x.t) x.t->deleter(x.t);
	return rc;
}

int skl_main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: skl check <file> | skl run [--merge-check] [--lower <target>] <file> | skl generate [--lower <target>] --tokens <ids> --steps <n> [--state <name>=<dtype>[<dims>] ... --position <input> [--host-state]] <file> | skl test [--lower <target>] <dir> [case ...]\n");
		return 2;
	}
	std::string cmd = argv[1];
	if (cmd == "check") {
		char *json = nullptr;
		sk_status st = sk_lang_check(argv[2], nullptr, 0, &json);
		printf("%s\n", json ? json : "[]");
		sk_free_string(json);
		if (st != SK_OK && !json) fprintf(stderr, "%s\n", sk_last_error()->message);
		return st == SK_OK ? 0 : 1;
	}
	if (cmd == "run" || cmd == "generate") {
		std::vector<std::string> o;
		std::vector<int64_t> tokens;
		bool host_state = false;   /* generate: the states through the host every run (round 73's way) */
		std::vector<std::string> states;   /* generate: name=dtype[dims]: an input that starts as zeros and is the output of that name after each run */
		std::string position;              /* generate: the input that is the number of tokens before this run's (Int64, 0-d) */
		long steps = 0;
		int a = 2;
		for (; a < argc && argv[a][0] == '-'; a++) {
			std::string f = argv[a];
			if (f == "--merge-check") o.push_back("merge_check=true");
			else if (f == "--lower" && a + 1 < argc) o.push_back(std::string("lower=") + argv[++a]);
			else if (f == "--bind" && a + 1 < argc) o.push_back(std::string("bind.") + argv[++a]);
			else if (f == "--policy" && a + 1 < argc) o.push_back(std::string("policy.") + argv[++a]);
			else if (f == "--explain") o.push_back("explain=true");
			else if (f == "--no-pushdown") o.push_back("pushdown=false");
			else if (f == "--no-prune") o.push_back("prune=false");
			else if (f == "--kernels") o.push_back("kernels=true");
			else if (cmd == "generate" && f == "--tokens" && a + 1 < argc) { std::stringstream ss(argv[++a]); std::string w; while (std::getline(ss, w, ',')) tokens.push_back(strtoll(w.c_str(), nullptr, 10)); }
			else if (cmd == "generate" && f == "--steps" && a + 1 < argc) steps = strtol(argv[++a], nullptr, 10);
			else if (cmd == "generate" && f == "--state" && a + 1 < argc) states.push_back(argv[++a]);
			else if (cmd == "generate" && f == "--position" && a + 1 < argc) position = argv[++a];
			else if (cmd == "generate" && f == "--host-state") host_state = true;
			else { fprintf(stderr, "skl %s: unknown option %s\n", cmd.c_str(), argv[a]); return 2; }
		}
		if (a >= argc) { fprintf(stderr, "skl %s: no file\n", cmd.c_str()); return 2; }
		std::vector<const char *> opts;
		for (auto &x : o) opts.push_back(x.c_str());
		auto notes = [](const char *json) {   /* the diagnostics that are not errors (explain=true, placement warnings), on stderr */
			if (!json) return;
			std::string j = json;
			for (size_t p = 0; (p = j.find("\"severity\":\"", p)) != std::string::npos; p++) {
				size_t s0 = p + 12, s1 = j.find('"', s0);
				std::string sev = j.substr(s0, s1 - s0);
				size_t m0 = j.find("\"message\":\"", p), m1 = m0 == std::string::npos ? m0 : j.find("\"}", m0);
				if (sev != "error" && sev != "warning" && m0 != std::string::npos) fprintf(stderr, "%s: %s\n", sev.c_str(), j.substr(m0 + 11, m1 - m0 - 11).c_str());
			}
			for (const std::string &w : warnings_of(json)) fprintf(stderr, "%s\n", w.c_str());   /* (warnings in the one format: located, the source line) */
		};
		if (cmd == "run") {
			sk_lang_tensor *out = nullptr;
			size_t nout = 0;
			char *json = nullptr;
			sk_status st = sk_lang_run(argv[a], nullptr, 0, nullptr, 0, opts.data(), opts.size(), &out, &nout, &json);
			if (st != SK_OK) { fprintf(stderr, "%s\n", sk_last_error()->message); sk_free_string(json); return 1; }
			notes(json);
			sk_free_string(json);
			print_outputs(out, nout);
			sk_lang_free_outputs(out, nout);
			return 0;
		}
		if (tokens.empty() || steps <= 0) { fprintf(stderr, "skl generate: --tokens and --steps are required\n"); return 2; }
		std::string src = read_file(argv[a]);
		if (!states.empty()) return decode(argv[a], src, opts, tokens, steps, states, position, notes, host_state);
		std::vector<int64_t> gen;
		for (long k = 0; k < steps; k++) {
			Tensor t;
			t.dt = SK_INT64;
			t.shape = { (int64_t)tokens.size() };
			for (int64_t id : tokens) { t.raw.push_back(std::to_string(id)); t.v.push_back((double)id); }
			std::vector<sk_lang_tensor> in = { { "tokens", to_dl(t) } };
			sk_lang_tensor *out = nullptr;
			size_t nout = 0;
			char *json = nullptr;
			struct timespec t0, t1;
			clock_gettime(CLOCK_MONOTONIC, &t0);
			sk_status st = sk_lang_run(argv[a], src.data(), src.size(), in.data(), in.size(), opts.data(), opts.size(), &out, &nout, &json);
			clock_gettime(CLOCK_MONOTONIC, &t1);
			in[0].tensor->deleter(in[0].tensor);
			if (st != SK_OK) { fprintf(stderr, "step %ld: %s\n", k, sk_last_error()->message); sk_free_string(json); return 1; }
			if (k == 0) notes(json);
			sk_free_string(json);
			if (nout != 1) { fprintf(stderr, "skl generate: the script gives %zu outputs, not the next token's id\n", nout); sk_lang_free_outputs(out, nout); return 1; }
			int64_t id;
			value_at(out[0].tensor, 0, &id);
			sk_lang_free_outputs(out, nout);
			tokens.push_back(id);
			gen.push_back(id);
			fprintf(stderr, "step %ld: %lld (%.3f s)\n", k, (long long)id, (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9);
		}
		for (size_t i = 0; i < gen.size(); i++) printf("%s%lld", i ? "," : "", (long long)gen[i]);
		printf("\n");
		return 0;
	}
	if (cmd == "test") {
		int a = 2;
		if (std::string(argv[a]) == "--lower" && a + 2 < argc) { g_lower = argv[a + 1]; a += 2; }
		for (;; a++) {
			if (a + 1 < argc && std::string(argv[a]) == "--kernels") g_kernels = true;
			else if (a + 1 < argc && std::string(argv[a]) == "--generated") { g_kernels = g_generated = true; skl_env_default("SKEIN_FUSE_MEASURE", "0"); }   /* (the kernels themselves: fusion's groups formed whether or not they measure faster than their operations here; compiler round 4) */
			else break;
		}
		std::string dir = argv[a];
		std::vector<std::string> cases;
		if (argc > a + 1) for (int i = a + 1; i < argc; i++) cases.push_back(argv[i]);
		else {
			DIR *d = opendir(dir.c_str());
			if (!d) { fprintf(stderr, "skl test: cannot open %s\n", dir.c_str()); return 2; }
			while (dirent *e = readdir(d)) {
				std::string n = e->d_name;
				if (n.size() > 6 && n.compare(n.size() - 6, 6, ".skein") == 0) cases.push_back(n);
			}
			closedir(d);
		}
		std::sort(cases.begin(), cases.end());
		int bad = 0;
		for (const std::string &c : cases) {
			std::string why = run_case(dir + "/" + c);
			bool note = !why.empty() && why[0] == '~';
			printf("%s %s%s%s\n", why.empty() ? "ok  " : note ? "--  " : "FAIL", c.c_str(), why.empty() ? "" : ": ", note ? why.c_str() + 1 : why.c_str());
			if (!why.empty() && !note) bad++;
		}
		if (!g_lower.empty()) {
			printf("lowered on %s: %zu cases, %zu lowered and agreeing with the interpreter (%d of them placed partly on reference:cpu), %d not lowered yet, %d interpreter only (the merge check), %d failed\n",
			       g_lower.c_str(), cases.size(), cases.size() - (size_t)bad - (size_t)g_not_lowered_cases - (size_t)g_interp_only, g_split, g_not_lowered_cases, g_interp_only, bad);
			for (auto &kv : g_not_lowered) printf("  not lowered yet (%d): %s\n", kv.second, kv.first.c_str());
			if (g_kernels) printf("generated kernels: %d formed in %d cases, %d ran as generated code, %d in stages placed on reference:cpu\n", g_formed, g_kernel_cases, g_ran, g_on_host);
		} else printf("%zu cases, %d failed\n", cases.size(), bad);
		return bad ? 1 : 0;
	}
	fprintf(stderr, "skl: unknown command '%s'\n", cmd.c_str());
	return 2;
}

/* sk_shutdown() at the end: the backends release their devices while the process still can (ggml's pooled Metal buffers otherwise
 * outlive the device: GGML_ASSERT in ggml-metal-device.m at exit, round 71) */
int main(int argc, char **argv)
{
	int r = skl_main(argc, argv);
	sk_shutdown();
	return r;
}
