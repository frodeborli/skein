// SPDX-License-Identifier: MIT OR Apache-2.0
/* skl: SkeinLang's reference interpreter from the command line (libskein's experimental sk_lang_* entry points).
 *
 *   skl check <file.skein>                 parse and load-phase diagnostics; exit 1 on an error
 *   skl run [--merge-check] <file.skein>   run a script without inputs and print its outputs
 *   skl test <dir> [name ...]              the conformance suite (skeinlang/conformance): every case, the merge check on
 *
 * A conformance case is a .skein file with directives in comments that start with //!:
 *   //! error <phase> <line>:<column> <text>   the case must fail in that phase, at that position, with a message containing the text
 *   //! run <path>                            run that file (relative to the case) instead of the case itself
 *   //! input <name> = <NumPy expression>      an input (make.py computes it into <case>.expect)
 *   //! expect [<output>] = <NumPy expression> an expected output: the plain-math or NumPy answer (make.py computes it into <case>.expect)
 *   //! tol <rtol> [<atol>]                   the tolerance for floats (default: relative 1e-12 Float64, 1e-6 Float32, 1e-3 16-bit)
 * <case>.expect (written by make.py, never by hand) holds the inputs and expected outputs as numbers. */
#include "skein.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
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

/* one conformance case: "" when it passes, else why not */
std::string run_case(const std::string &path)
{
	std::string src = read_file(path), line;
	std::istringstream lines(src);
	std::string err_phase, err_text, run_path = path;
	int err_line = -1, err_col = -1;
	double rtol = -1, atol = 0;
	bool has_expect = false;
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
		} else if (kw == "run") {
			std::string p; d >> p; run_path = dir_of(path) + "/" + p;
		} else if (kw == "tol") {
			d >> rtol; if (!(d >> atol)) atol = 0;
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
	const char *opts[] = { "merge_check=true" };
	sk_lang_tensor *out = nullptr;
	size_t nout = 0;
	char *json = nullptr;
	std::string rs = read_file(run_path);
	if (rs.empty()) return "cannot read " + run_path;
	sk_status st = sk_lang_run(run_path.c_str(), rs.data(), rs.size(), in.data(), in.size(), opts, 1, &out, &nout, &json);
	for (auto &t : in) t.tensor->deleter(t.tensor);
	std::string diag = json ? json : "";
	sk_free_string(json);
	std::string why;
	if (!err_phase.empty()) {
		if (st == SK_OK) { sk_lang_free_outputs(out, nout); return "expected a " + err_phase + " error, but it ran"; }
		const sk_error *e = sk_last_error();
		std::string msg = e->message ? e->message : "";
		char want[64];
		snprintf(want, sizeof want, "%s error: ", err_phase.c_str());
		char pos[64];
		snprintf(pos, sizeof pos, ":%d:%d: ", err_line, err_col);
		if (msg.compare(0, strlen(want), want) != 0 || msg.find(pos) == std::string::npos || msg.find(err_text) == std::string::npos)
			return "expected " + err_phase + " error at " + std::to_string(err_line) + ":" + std::to_string(err_col) + " containing '" + err_text + "', got: " + msg;
		return "";
	}
	if (st != SK_OK) return std::string("failed: ") + (sk_last_error()->message ? sk_last_error()->message : "");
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

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: skl check <file> | skl run [--merge-check] <file> | skl test <dir> [case ...]\n");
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
	if (cmd == "run") {
		bool mc = false;
		int a = 2;
		if (std::string(argv[a]) == "--merge-check") { mc = true; a++; }
		if (a >= argc) { fprintf(stderr, "skl run: no file\n"); return 2; }
		const char *opts[] = { "merge_check=true" };
		sk_lang_tensor *out = nullptr;
		size_t nout = 0;
		char *json = nullptr;
		sk_status st = sk_lang_run(argv[a], nullptr, 0, nullptr, 0, opts, mc ? 1 : 0, &out, &nout, &json);
		if (st != SK_OK) { fprintf(stderr, "%s\n", sk_last_error()->message); sk_free_string(json); return 1; }
		sk_free_string(json);
		print_outputs(out, nout);
		sk_lang_free_outputs(out, nout);
		return 0;
	}
	if (cmd == "test") {
		std::string dir = argv[2];
		std::vector<std::string> cases;
		if (argc > 3) for (int i = 3; i < argc; i++) cases.push_back(argv[i]);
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
			printf("%s %s%s%s\n", why.empty() ? "ok  " : "FAIL", c.c_str(), why.empty() ? "" : ": ", why.c_str());
			if (!why.empty()) bad++;
		}
		printf("%zu cases, %d failed\n", cases.size(), bad);
		return bad ? 1 : 0;
	}
	fprintf(stderr, "skl: unknown command '%s'\n", cmd.c_str());
	return 2;
}
