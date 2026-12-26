// SPDX-License-Identifier: MIT OR Apache-2.0
/* Tensor files: NumPy .npy and .npz (stored or deflated members), safetensors (one file, a directory, or shards named by
 * model.safetensors.index.json), read and written; and the quantised layouts of safetensors checkpoints on load (AWQ, GPTQ, compressed-tensors,
 * FP8 with block scales, MXFP4, NVFP4, MLX).
 *
 * Reading gives a graph without inputs whose outputs are the tensors (sk_load). Dense tensors that need no conversion are views of the mapped
 * file (sk_constant_file). A quantised layout becomes one logical tensor under the name the dense checkpoint would have used ("<prefix>.weight",
 * [out, in]): converted to a block format of libskein where that is exact or near-exact (the values agree within a Float16 rounding of a scale
 * product), else an expression over the packed constants that is its dequantisation (Float32). tensors_info() lists the logical tensors without
 * reading their data. Graph serialisation (a model directory with config.json) is serial.cpp's. */
#include "tensorfile.h"
#include "graph.h"
#include "build.h"
#include "mapped.h"
#include "zip.h"
#include "place/json.h"
#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <thread>
#include <dirent.h>
#include <functional>
#include <mutex>
#include <set>

namespace sk {
namespace tf {

using namespace bld;

/* ---- small helpers ---- */

std::string jstr(const std::string &s)
{
	std::string o = "\"";
	for (unsigned char c : s) {
		if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
		else if (c == '\n') o += "\\n";
		else if (c == '\t') o += "\\t";
		else if (c == '\r') o += "\\r";
		else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
		else o += (char)c;
	}
	return o + "\"";
}

std::string jints(const std::vector<int64_t> &v)
{
	std::string o = "[";
	for (size_t i = 0; i < v.size(); i++) { if (i) o += ","; o += std::to_string(v[i]); }
	return o + "]";
}

static bool ends_with(const std::string &s, const char *suf) { size_t n = strlen(suf); return s.size() >= n && !s.compare(s.size() - n, n, suf); }
static std::string dir_of(const std::string &p) { size_t k = p.rfind('/'); return k == std::string::npos ? "." : p.substr(0, k); }
static std::string base_of(const std::string &p) { size_t k = p.rfind('/'); return k == std::string::npos ? p : p.substr(k + 1); }

bool read_file(const std::string &path, std::string &out)
{
	FILE *f = fopen(path.c_str(), "rb");
	if (!f) return false;
	char buf[65536];
	size_t n;
	out.clear();
	while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
	bool ok = !ferror(f);
	fclose(f);
	return ok;
}


static int64_t elems(const std::vector<int64_t> &shape) { int64_t n = 1; for (int64_t d : shape) n *= d; return n; }

/* a file's shape as untrusted input: at most SK_MAX_NDIM dimensions, none negative, and an element count and size (in bytes, of dtype dt when it is
 * known) that fit in 63 bits; "" when it holds, else what is wrong */
static thread_local bool too_many_dims;   /* (the last problem was a shape of more dimensions than Skein has: a ValueError, not an I/O error) */
static std::string shape_problem(const std::vector<int64_t> &shape, int dt)
{
	if (shape.size() > SK_MAX_NDIM) {
		too_many_dims = true;
		return std::to_string(shape.size()) + " dimensions: Skein supports up to " + std::to_string(SK_MAX_NDIM) + " dimensions; reshape first";
	}
	int64_t n = 1;
	for (int64_t d : shape) {
		if (d < 0) return "a negative dimension";
		if (__builtin_mul_overflow(n, d, &n)) return "a shape whose element count overflows";
	}
	if (dt >= 0) {
		const DTypeDesc &dd = dtypes[dt];
		int64_t b;
		if (dd.block ? __builtin_mul_overflow(n / dd.block, (int64_t)dd.block_bytes, &b) : dd.size ? __builtin_mul_overflow(n, (int64_t)dd.size, &b) : __builtin_mul_overflow(n, (int64_t)dd.bits, &b))
			return "a shape whose size in bytes overflows";
	}
	return "";
}

/* a JSON number that is a whole number in [0, 2^53] (offsets, dimensions) */
static bool json_count(const skj *x, int64_t &v)
{
	if (!x || x->kind != SKJ_NUM || !(x->num >= 0) || x->num > 9007199254740992.0 || x->num != (double)(int64_t)x->num) return false;
	v = (int64_t)x->num;
	return true;
}

/* ---- dtype names ---- */

struct Name { const char *s; int dt; };
const Name ST_NAMES[] = {
	{ "F64", SK_FLOAT64 }, { "F32", SK_FLOAT32 }, { "F16", SK_FLOAT16 }, { "BF16", SK_BFLOAT16 }, { "I64", SK_INT64 }, { "I32", SK_INT32 }, { "I16", SK_INT16 },
	{ "I8", SK_INT8 }, { "U64", SK_UINT64 }, { "U32", SK_UINT32 }, { "U16", SK_UINT16 }, { "U8", SK_UINT8 }, { "BOOL", SK_BOOL }, { "F8_E4M3", SK_FLOAT8_E4M3FN },
	{ "F8_E5M2", SK_FLOAT8_E5M2 }, { "F8_E8M0", SK_FLOAT8_E8M0FNU }, { "F6_E2M3", SK_FLOAT6_E2M3FN }, { "F6_E3M2", SK_FLOAT6_E3M2FN }, { "F4", SK_FLOAT4_E2M1FN },
	{ "C64", SK_COMPLEX64 }, { "F8_E4M3FNUZ", SK_FLOAT8_E4M3FNUZ }, { "F8_E5M2FNUZ", SK_FLOAT8_E5M2FNUZ },
};
int st_dtype(const char *s) { for (const Name &n : ST_NAMES) if (!strcmp(n.s, s)) return n.dt; return -1; }
const char *st_name(int dt) { for (const Name &n : ST_NAMES) if (n.dt == dt) return n.s; return nullptr; }

/* npy descr: byte order, kind, size */
int npy_dtype(const std::string &d, bool &swap)
{
	if (d.size() < 3) return -1;
	char order = d[0], kind = d[1];
	int size = atoi(d.c_str() + 2);
	swap = order == '>' && size > 1;
	if (order != '<' && order != '>' && order != '|' && order != '=') return -1;
	switch (kind) {
	case 'b': return size == 1 ? SK_BOOL : -1;
	case 'i': return size == 1 ? SK_INT8 : size == 2 ? SK_INT16 : size == 4 ? SK_INT32 : size == 8 ? SK_INT64 : -1;
	case 'u': return size == 1 ? SK_UINT8 : size == 2 ? SK_UINT16 : size == 4 ? SK_UINT32 : size == 8 ? SK_UINT64 : -1;
	case 'f': return size == 2 ? SK_FLOAT16 : size == 4 ? SK_FLOAT32 : size == 8 ? SK_FLOAT64 : -1;
	case 'c': return size == 8 ? SK_COMPLEX64 : size == 16 ? SK_COMPLEX128 : -1;
	}
	return -1;
}
const char *npy_descr(int dt)
{
	switch (dt) {
	case SK_BOOL: return "|b1"; case SK_INT8: return "|i1"; case SK_INT16: return "<i2"; case SK_INT32: return "<i4"; case SK_INT64: return "<i8";
	case SK_UINT8: return "|u1"; case SK_UINT16: return "<u2"; case SK_UINT32: return "<u4"; case SK_UINT64: return "<u8";
	case SK_FLOAT16: return "<f2"; case SK_FLOAT32: return "<f4"; case SK_FLOAT64: return "<f8"; case SK_COMPLEX64: return "<c8"; case SK_COMPLEX128: return "<c16";
	}
	return nullptr;
}

/* ---- the .npy header ---- */

/* parses the header of an .npy file at p (len bytes available): dtype, shape, order and the offset of the data */
static bool npy_header(const uint8_t *p, size_t len, Rec &r, uint64_t &data_off, std::string &err)
{
	if (len < 10 || memcmp(p, "\x93NUMPY", 6)) { err = "not an .npy file"; return false; }
	int major = p[6];
	uint64_t hl, hs;
	if (major == 1) { hl = p[8] | p[9] << 8; hs = 10; }
	else if (major == 2 || major == 3) { if (len < 12) { err = "a short .npy header"; return false; } hl = p[8] | p[9] << 8 | (uint64_t)p[10] << 16 | (uint64_t)p[11] << 24; hs = 12; }
	else { err = "an .npy version this reader does not know"; return false; }
	if (hs + hl > len) { err = "a short .npy header"; return false; }
	std::string h((const char *)p + hs, hl);
	data_off = hs + hl;
	/* a Python dict literal: {'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), } */
	auto field = [&](const char *key) -> size_t { std::string k = std::string("'") + key + "'"; size_t at = h.find(k); if (at == std::string::npos) return at; at = h.find(':', at); return at == std::string::npos ? at : at + 1; };
	size_t d = field("descr"), f = field("fortran_order"), s = field("shape");
	if (d == std::string::npos || f == std::string::npos || s == std::string::npos) { err = "an .npy header without descr, fortran_order or shape"; return false; }
	while (d < h.size() && h[d] == ' ') d++;
	if (d >= h.size() || h[d] != '\'') { err = "an .npy dtype that is not a plain one (a structured or object array)"; return false; }
	size_t de = h.find('\'', d + 1);
	if (de == std::string::npos) { err = "a malformed .npy header"; return false; }
	r.fdtype = h.substr(d + 1, de - d - 1);
	r.dtype = npy_dtype(r.fdtype, r.swap);
	if (r.dtype < 0) { err = "the .npy dtype '" + r.fdtype + "', which libskein does not read"; return false; }
	while (f < h.size() && h[f] == ' ') f++;
	r.fortran = !h.compare(f, 4, "True");
	while (s < h.size() && h[s] == ' ') s++;
	if (s >= h.size() || h[s] != '(') { err = "a malformed .npy shape"; return false; }
	size_t se = h.find(')', s);
	if (se == std::string::npos) { err = "a malformed .npy shape"; return false; }
	r.shape.clear();
	for (const char *q = h.c_str() + s + 1, *qe = h.c_str() + se; q < qe;) {
		while (q < qe && (*q == ' ' || *q == ',')) q++;
		if (q >= qe) break;
		char *end;
		errno = 0;
		long long v = strtoll(q, &end, 10);
		if (end == q || v < 0 || errno == ERANGE) { err = "a malformed .npy shape"; return false; }
		r.shape.push_back(v);
		q = end;
		while (q < qe && (*q == 'L')) q++;
	}
	std::string sp = shape_problem(r.shape, r.dtype);
	if (!sp.empty()) { err = "an .npy array of " + sp; return false; }
	return true;
}

std::string npy_header_bytes(int dt, const std::vector<int64_t> &shape)
{
	std::string sh = "(";
	for (size_t i = 0; i < shape.size(); i++) { sh += std::to_string(shape[i]); sh += shape.size() == 1 ? "," : i + 1 < shape.size() ? ", " : ""; }
	sh += ")";
	std::string d = std::string("{'descr': '") + npy_descr(dt) + "', 'fortran_order': False, 'shape': " + sh + ", }";
	size_t total = 10 + d.size() + 1;
	size_t pad = (64 - total % 64) % 64;
	d += std::string(pad, ' ') + "\n";
	std::string h = "\x93NUMPY";
	h += (char)1; h += (char)0;
	h += (char)(d.size() & 255); h += (char)(d.size() >> 8);
	return h + d;
}

/* ---- sources: the tensors of the files, as stored ---- */

static bool add_safetensors(Source &s, const std::string &file, std::string &err)
{
	FILE *f = fopen(file.c_str(), "rb");
	if (!f) { err = "cannot open '" + file + "'"; return false; }
	uint8_t lb[8];
	if (fread(lb, 1, 8, f) != 8) { fclose(f); err = "'" + file + "' is not a safetensors file"; return false; }
	uint64_t hl = 0;
	for (int i = 7; i >= 0; i--) hl = hl << 8 | lb[i];
	if (hl < 2 || hl > ((uint64_t)100 << 20)) { fclose(f); err = "'" + file + "' is not a safetensors file (header length " + std::to_string(hl) + ")"; return false; }
	std::string h(hl, '\0');
	bool ok = fread(&h[0], 1, hl, f) == hl;
	fseek(f, 0, SEEK_END);
	uint64_t fsize = (uint64_t)ftell(f);
	fclose(f);
	Json j;
	if (!ok || !j.parse(h.c_str()) || j.v->kind != SKJ_OBJ) { err = "'" + file + "' has a malformed safetensors header"; return false; }
	for (skj *e = j.v->child; e; e = e->next) {
		if (!strcmp(e->key, "__metadata__")) {
			if (e->kind != SKJ_OBJ) { err = "'" + file + "': __metadata__ is not an object"; return false; }
			for (skj *m = e->child; m; m = m->next) {
				if (m->kind != SKJ_STR) { err = "'" + file + "': __metadata__ '" + m->key + "' is not a string (safetensors' metadata maps strings to strings)"; return false; }
				s.metadata[file][m->key] = m->str;
			}
			continue;
		}
		skj *dt = skj_get(e, "dtype"), *sh = skj_get(e, "shape"), *off = skj_get(e, "data_offsets");
		if (!dt || dt->kind != SKJ_STR || !sh || sh->kind != SKJ_ARR || !off || off->kind != SKJ_ARR || off->n != 2) { err = "'" + file + "': the entry '" + e->key + "' is malformed"; return false; }
		Rec r;
		r.name = e->key;
		r.fdtype = dt->str;
		r.dtype = st_dtype(dt->str);
		for (skj *d = sh->child; d; d = d->next) {
			int64_t v;
			if (!json_count(d, v)) { err = "'" + file + "': the shape of '" + r.name + "' is not a list of dimensions (whole numbers, not negative)"; return false; }
			r.shape.push_back(v);
		}
		int64_t b0, b1;
		if (!json_count(off->child, b0) || !json_count(off->child->next, b1) || b1 < b0) { err = "'" + file + "': the data_offsets of '" + r.name + "' are not [begin, end] with begin <= end"; return false; }
		r.file = file;
		r.off = 8 + hl + (uint64_t)b0;
		r.len = (uint64_t)(b1 - b0);
		if ((uint64_t)b1 > fsize - 8 - hl) { err = "'" + file + "': the data of '" + r.name + "' lies outside the file"; return false; }
		std::string sp = shape_problem(r.shape, r.dtype);
		if (!sp.empty()) { err = "'" + file + "': '" + r.name + "' has " + sp; return false; }
		if (s.by_name.count(r.name)) { err = "the tensor '" + r.name + "' is in two files"; return false; }
		s.by_name[r.name] = s.recs.size();
		s.recs.push_back(r);
	}
	/* libskein's own entries: tensors of dtypes safetensors has no name for (block formats, 4-bit) stored as bytes */
	auto m = s.metadata[file].find("skein");
	if (m != s.metadata[file].end()) {
		Json sj;
		if (sj.parse(m->second.c_str())) {
			skj *q = skj_get(sj.v, "dtypes");
			for (skj *e = q ? q->child : nullptr; e; e = e->next) {
				auto it = s.by_name.find(e->key);
				skj *d = skj_get(e, "dtype"), *sh = skj_get(e, "shape");
				if (it == s.by_name.end() || !d || d->kind != SKJ_STR || !sh) continue;
				Rec &r = s.recs[it->second];
				for (int t = 0; t < SK_DTYPE_COUNT; t++) if (!strcmp(sk_dtype_name((sk_dtype)t), d->str)) { r.dtype = t; r.fdtype = d->str; }
				r.shape.clear();
				for (skj *x = sh->child; x; x = x->next) r.shape.push_back((int64_t)x->num);
			}
		}
	}
	if (s.metadata[file].empty()) s.metadata.erase(file);
	/* each tensor's bytes as its dtype and shape say, and no two tensors over the same bytes */
	std::vector<std::pair<uint64_t, uint64_t>> spans;
	for (Rec &r : s.recs) {
		if (r.file != file) continue;
		std::string sp = shape_problem(r.shape, r.dtype);
		if (!sp.empty()) { err = "'" + file + "': '" + r.name + "' has " + sp; return false; }
		if (r.dtype >= 0 && bytes_of(r.dtype, elems(r.shape)) != r.len) {
			err = "'" + file + "': '" + r.name + "' is " + std::to_string(r.len) + " bytes, but " + std::to_string(bytes_of(r.dtype, elems(r.shape))) + " as its dtype and shape say"; return false;
		}
		if (r.len) spans.push_back({ r.off, r.off + r.len });
	}
	std::sort(spans.begin(), spans.end());
	for (size_t k = 1; k < spans.size(); k++) if (spans[k].first < spans[k - 1].second) { err = "'" + file + "': two tensors' data overlap"; return false; }
	return true;
}

static bool add_npz(Source &s, const std::string &file, FileMap *m, std::string &err)
{
	std::vector<zip::Entry> es;
	if (!zip::read_dir(m->base, m->len, es, err)) { err = "'" + file + "': " + err; return false; }
	for (const zip::Entry &e : es) {
		if (e.method != 0 && e.method != 8) { err = "'" + file + "': the member '" + e.name + "' is compressed with method " + std::to_string(e.method) + " (stored and deflate are read)"; return false; }
		Rec r;
		r.name = ends_with(e.name, ".npy") ? e.name.substr(0, e.name.size() - 4) : e.name;
		r.file = file;
		r.method = e.method;
		r.usize = e.usize;
		r.crc = e.crc;
		uint64_t data_off = 0;
		std::string herr;
		if (e.method == 0) {
			if (!npy_header(m->base + e.data_off, (size_t)e.csize, r, data_off, herr)) { err = "'" + file + "', member '" + e.name + "': " + herr; return false; }
			r.off = e.data_off + data_off;
			r.len = e.csize - data_off;
		} else {
			/* the header is in the first bytes of the inflated member: inflate a prefix */
			std::vector<uint8_t> head((size_t)std::min<uint64_t>(e.usize, 1 << 16));
			std::string ierr;
			bool ok = false;
			if (head.size() == e.usize) ok = zip::inflate(m->base + e.data_off, (size_t)e.csize, head.data(), head.size(), ierr);
			else {   /* a prefix: inflate everything into a scratch buffer would be the size of the tensor; decode the first 64 KiB of it instead */
				std::vector<uint8_t> all((size_t)e.usize);
				ok = zip::inflate(m->base + e.data_off, (size_t)e.csize, all.data(), all.size(), ierr);
				if (ok) memcpy(head.data(), all.data(), head.size());
			}
			if (!ok) { err = "'" + file + "', member '" + e.name + "': " + ierr; return false; }
			if (!npy_header(head.data(), head.size(), r, data_off, herr)) { err = "'" + file + "', member '" + e.name + "': " + herr; return false; }
			r.off = e.data_off;       /* the compressed member */
			r.len = e.csize;
			r.hdr = data_off;
		}
		uint64_t need = bytes_of(r.dtype, elems(r.shape));
		if ((r.method == 0 ? r.len : r.usize - r.hdr) < need) { err = "'" + file + "', member '" + e.name + "' is shorter than its shape"; return false; }
		s.by_name[r.name] = s.recs.size();
		s.recs.push_back(r);
	}
	return true;
}

bool open_source(const std::string &path, Source &s, std::string &err)
{
	struct stat st;
	if (stat(path.c_str(), &st) != 0) { err = "no such file or directory: '" + path + "'"; return false; }
	s.path = path;
	if (S_ISDIR(st.st_mode)) {
		s.dir = path;
		std::string idx = path + "/model.safetensors.index.json", one = path + "/model.safetensors", cfg;
		if (read_file(path + "/config.json", cfg)) s.config = cfg;
		s.format = "safetensors";
		if (stat(idx.c_str(), &st) == 0) return add_index(s, idx, err);
		if (stat(one.c_str(), &st) == 0) return add_safetensors(s, one, err);
		/* every *.safetensors in the directory, sorted */
		std::vector<std::string> files;
		if (DIR *d = opendir(path.c_str())) {
			while (struct dirent *e = readdir(d)) if (ends_with(e->d_name, ".safetensors")) files.push_back(path + "/" + e->d_name);
			closedir(d);
		}
		if (files.empty()) { err = "no safetensors files in '" + path + "'"; return false; }
		std::sort(files.begin(), files.end());
		for (const std::string &f : files) if (!add_safetensors(s, f, err)) return false;
		return true;
	}
	s.dir = dir_of(path);
	if (ends_with(path, ".index.json")) {
		std::string cfg;
		if (read_file(s.dir + "/config.json", cfg)) s.config = cfg;
		s.format = "safetensors";
		return add_index(s, path, err);
	}
	FileMap *m = map_file(path);
	if (!m) { err = "cannot read '" + path + "'"; return false; }
	bool ok;
	if (m->len >= 6 && !memcmp(m->base, "\x93NUMPY", 6)) {
		Rec r;
		uint64_t off;
		s.format = "npy";
		ok = npy_header(m->base, m->len, r, off, err);
		if (ok) {
			std::string b = base_of(path);
			r.name = ends_with(b, ".npy") ? b.substr(0, b.size() - 4) : b;
			r.file = path; r.off = off; r.len = m->len - off;
			if (r.len < bytes_of(r.dtype, elems(r.shape))) { ok = false; err = "'" + path + "' is shorter than its shape"; }
			else { s.by_name[r.name] = 0; s.recs.push_back(r); }
		} else err = "'" + path + "': " + err;
	} else if (m->len >= 4 && !memcmp(m->base, "PK", 2)) {
		s.format = "npz";
		ok = add_npz(s, path, m, err);
	} else if (m->len < 10 || m->base[8] != '{') {
		ok = false;
		err = "'" + path + "' is not a tensor file (.npy, .npz or safetensors)";
	} else {
		s.format = "safetensors";
		std::string cfg;
		if (read_file(s.dir + "/config.json", cfg)) s.config = cfg;
		ok = add_safetensors(s, path, err);
	}
	map_release(m);
	return ok;
}

bool add_index(Source &s, const std::string &idx, std::string &err)
{
	std::string text;
	Json j;
	if (!read_file(idx, text) || !j.parse(text.c_str())) { err = "cannot read '" + idx + "' as JSON"; return false; }
	skj *wm = skj_get(j.v, "weight_map");
	if (!wm || wm->kind != SKJ_OBJ) { err = "'" + idx + "' has no weight_map"; return false; }
	std::vector<std::string> files;
	std::set<std::string> seen;
	for (skj *e = wm->child; e; e = e->next) {
		if (e->kind != SKJ_STR) { err = "'" + idx + "': the weight_map entry '" + e->key + "' is not a file name"; return false; }
		std::string f = e->str;
		if (f.empty() || f[0] == '/' || f == ".." || !f.compare(0, 3, "../") || f.find("/../") != std::string::npos || (f.size() >= 3 && !f.compare(f.size() - 3, 3, "/.."))) {
			err = "'" + idx + "': the weight_map names '" + f + "', which is not a file beside it"; return false;
		}
		if (seen.insert(f).second) files.push_back(f);
	}
	for (const std::string &f : files) if (!add_safetensors(s, dir_of(idx) + "/" + f, err)) return false;
	for (skj *e = wm->child; e; e = e->next) {   /* each tensor it names is in the file it names */
		auto it = s.by_name.find(e->key);
		if (it == s.by_name.end() || s.recs[it->second].file != dir_of(idx) + "/" + e->str) { err = "'" + idx + "': the weight_map puts '" + e->key + "' in '" + e->str + "', which does not have it"; return false; }
	}
	return true;
}

/* ---- the quantised layouts ---- */

struct Cfg {
	std::string method;          /* quantization_config.quant_method: awq, gptq, compressed-tensors, fp8, mxfp4, modelopt; "mlx" for config.quantization */
	int bits = 4;
	int64_t group = 128;
	bool sym = true, have_sym = false;
	std::string ckpt_format;     /* gptq: checkpoint_format ("gptq": zeros stored minus one; "gptq_v2": as they are) */
	std::string version;         /* awq: version (gemm) */
	int64_t block_r = 0, block_c = 0;   /* fp8: weight_block_size (compressed-tensors: block_structure) */
	Json doc;
};

static void read_cfg(const Source &s, Cfg &c)
{
	if (s.config.empty() || !c.doc.parse(s.config.c_str())) return;
	skj *q = skj_get(c.doc.v, "quantization_config");
	if (q) {
		char buf[64];
		skj *m = skj_get(q, "quant_method");
		c.method = m ? skj_text(m, buf, sizeof buf) : "";
		if (skj *b = skj_get(q, "bits")) c.bits = (int)skj_int(b, 4);
		if (skj *b = skj_get(q, "w_bit")) c.bits = (int)skj_int(b, 4);
		if (skj *g = skj_get(q, "group_size")) c.group = skj_int(g, 128);
		if (skj *g = skj_get(q, "q_group_size")) c.group = skj_int(g, 128);
		if (skj *v = skj_get(q, "sym")) { c.sym = skj_true(v); c.have_sym = true; }
		if (skj *v = skj_get(q, "checkpoint_format")) c.ckpt_format = skj_text(v, buf, sizeof buf);
		if (skj *v = skj_get(q, "version")) c.version = skj_text(v, buf, sizeof buf);
		if (skj *v = skj_get(q, "weight_block_size")) if (v->kind == SKJ_ARR && v->n == 2) { c.block_r = (int64_t)v->child->num; c.block_c = (int64_t)v->child->next->num; }
		/* compressed-tensors: the weights' args of the (first) config group */
		if (skj *cg = skj_get(q, "config_groups")) {
			for (skj *g = cg->child; g; g = g->next) {
				skj *w = skj_get(g, "weights");
				if (!w) continue;
				if (skj *b = skj_get(w, "num_bits")) c.bits = (int)skj_int(b, 4);
				if (skj *v = skj_get(w, "symmetric")) { c.sym = skj_true(v); c.have_sym = true; }
				if (skj *v = skj_get(w, "group_size")) c.group = v->kind == SKJ_NUM ? (int64_t)v->num : 0;
				if (skj *v = skj_get(w, "block_structure")) if (v->kind == SKJ_ARR && v->n == 2) { c.block_r = (int64_t)v->child->num; c.block_c = (int64_t)v->child->next->num; }
				break;
			}
		}
		return;
	}
	if (skj *ml = skj_get(c.doc.v, "quantization")) {   /* MLX */
		c.method = "mlx";
		if (skj *b = skj_get(ml, "bits")) c.bits = (int)skj_int(b, 4);
		if (skj *g = skj_get(ml, "group_size")) c.group = skj_int(g, 64);
	}
}

/* the per-layer bits and group size of an MLX checkpoint (config.quantization may name a layer) */
static void mlx_layer(const Cfg &c, const std::string &prefix, int &bits, int64_t &group)
{
	bits = c.bits; group = c.group;
	skj *ml = c.doc.v ? skj_get(c.doc.v, "quantization") : nullptr;
	skj *l = ml ? skj_get(ml, prefix.c_str()) : nullptr;
	if (l && l->kind == SKJ_OBJ) { bits = (int)skj_int(skj_get(l, "bits"), bits); group = skj_int(skj_get(l, "group_size"), group); }
}

/* finds the logical tensors of the source: a quantised layout's parts become one tensor; everything else stays as stored */
void detect(const Source &s, std::vector<Logical> &out)
{
	Cfg c;
	read_cfg(s, c);
	std::set<std::string> used;
	std::map<std::string, size_t> logical_at;
	auto has = [&](const std::string &n) { return s.by_name.count(n) > 0; };
	auto rec = [&](const std::string &n) -> const Rec & { return s.recs[s.by_name.at(n)]; };
	auto add = [&](Logical &&l) {
		for (auto &p : l.parts) used.insert(p.second);
		logical_at[l.name] = out.size();
		out.push_back(std::move(l));
	};

	for (const Rec &r : s.recs) {
		const std::string &n = r.name;
		auto prefix = [&](const char *suf) { return n.substr(0, n.size() - strlen(suf)); };
		if (ends_with(n, ".qweight") && r.dtype == SK_INT32 && r.shape.size() == 2) {   /* AWQ or GPTQ */
			std::string p = prefix(".qweight");
			if (!has(p + ".scales") || !has(p + ".qzeros")) continue;
			const Rec &sc = rec(p + ".scales");
			if (sc.shape.size() != 2) continue;
			Logical l;
			l.name = p + ".weight";
			l.parts = { { "qweight", n }, { "scales", p + ".scales" }, { "qzeros", p + ".qzeros" } };
			l.bits = c.bits;
			int pf = 32 / l.bits;
			bool awq = c.method == "awq" || (c.method != "gptq" && sc.shape[1] == r.shape[1] * pf);
			if (awq) { l.layout = "awq"; l.shape = { r.shape[1] * pf, r.shape[0] }; }
			else {
				l.layout = "gptq";
				l.shape = { r.shape[1], r.shape[0] * pf };
				if (has(p + ".g_idx")) l.parts["g_idx"] = p + ".g_idx";
			}
			l.group = sc.shape[0] ? l.shape[1] / sc.shape[0] : 0;
			l.sym = c.sym;
			l.zero_minus_one = l.layout == "gptq" && c.ckpt_format != "gptq_v2";
			add(std::move(l));
		} else if (ends_with(n, ".weight_packed")) {   /* compressed-tensors: pack-quantized (Int32) or nvfp4/mxfp4-pack-quantized (UInt8) */
			std::string p = prefix(".weight_packed");
			if (!has(p + ".weight_scale")) continue;
			const Rec &sc = rec(p + ".weight_scale");
			Logical l;
			l.name = p + ".weight";
			l.parts = { { "packed", n }, { "scale", p + ".weight_scale" } };
			if (r.dtype == SK_UINT8 && r.shape.size() >= 2) {
				l.shape = r.shape;
				l.shape.back() *= 2;
				if (sc.dtype == SK_UINT8) { l.layout = "mxfp4"; l.group = 32; }
				else { l.layout = "nvfp4"; l.group = 16; if (has(p + ".weight_global_scale")) l.parts["global"] = p + ".weight_global_scale"; l.global_divides = true; }
			} else if (r.dtype == SK_INT32 && r.shape.size() == 2) {
				l.layout = "compressed-tensors";
				l.bits = c.bits;
				int pf = 32 / l.bits;
				if (has(p + ".weight_shape")) {
					const Rec &ws = rec(p + ".weight_shape");
					std::vector<int64_t> v(2);
					FileMap *m = map_file(ws.file);
					if (m && ws.len >= 2 * (ws.dtype == SK_INT32 ? 4 : 8)) sk_convert((sk_dtype)ws.dtype, m->base + ws.off, 1, SK_INT64, v.data(), 1, 2);
					map_release(m);
					l.shape = v;
					l.parts["shape"] = p + ".weight_shape";
				} else l.shape = { r.shape[0], r.shape[1] * pf };
				if (has(p + ".weight_zero_point")) l.parts["zero"] = p + ".weight_zero_point";
				if (has(p + ".weight_g_idx")) l.parts["g_idx"] = p + ".weight_g_idx";
				l.group = sc.shape.size() == 2 && sc.shape[1] ? l.shape[1] / sc.shape[1] : l.shape[1];
			} else continue;
			add(std::move(l));
		} else if (ends_with(n, "_blocks") && r.dtype == SK_UINT8 && r.shape.size() >= 2 && r.shape.back() == 16) {   /* MXFP4 (gpt-oss) */
			std::string p = prefix("_blocks");
			if (!has(p + "_scales")) continue;
			Logical l;
			l.name = p;
			l.layout = "mxfp4";
			l.parts = { { "packed", n }, { "scale", p + "_scales" } };
			l.shape.assign(r.shape.begin(), r.shape.end() - 2);
			l.shape.push_back(r.shape[r.shape.size() - 2] * 32);
			l.group = 32;
			l.blocks16 = true;
			add(std::move(l));
		} else if (ends_with(n, ".weight") && (has(n + "_scale_inv") || has(n + "_scale") || has(n.substr(0, n.size() - 7) + ".scales"))) {
			std::string p = prefix(".weight");
			Logical l;
			l.name = n;
			l.shape = r.shape;
			if (r.dtype == SK_UINT32 && has(p + ".scales") && has(p + ".biases") && r.shape.size() >= 2) {   /* MLX */
				l.layout = "mlx";
				mlx_layer(c, p, l.bits, l.group);
				l.parts = { { "packed", n }, { "scale", p + ".scales" }, { "bias", p + ".biases" } };
				l.shape.back() = r.shape.back() * 32 / l.bits;
			} else if (r.dtype == SK_UINT8 && has(n + "_scale") && rec(n + "_scale").dtype == SK_FLOAT8_E4M3FN) {   /* NVFP4 (ModelOpt) */
				l.layout = "nvfp4";
				l.group = 16;
				l.shape.back() *= 2;
				l.parts = { { "packed", n }, { "scale", n + "_scale" } };
				if (has(n + "_scale_2")) l.parts["global"] = n + "_scale_2";
			} else if ((r.dtype == SK_FLOAT8_E4M3FN || r.dtype == SK_FLOAT8_E5M2) && (has(n + "_scale_inv") || has(n + "_scale"))) {   /* FP8: per tensor, channel, group or block */
				l.layout = "fp8";
				l.block_r = c.block_r; l.block_c = c.block_c;
				l.parts = { { "weight", n }, { "scale", has(n + "_scale_inv") ? n + "_scale_inv" : n + "_scale" } };
			} else if (r.dtype == SK_INT8 && has(n + "_scale")) {   /* int8 (compressed-tensors int-quantized) */
				l.layout = "int8";
				l.parts = { { "weight", n }, { "scale", n + "_scale" } };
				if (has(n + "_zero_point")) l.parts["zero"] = n + "_zero_point";
				if (has(n + "_g_idx")) l.parts["g_idx"] = n + "_g_idx";
			} else continue;
			add(std::move(l));
		}
	}
	/* the rest as stored (the parts of a layout are left out; a compressed-tensors weight_shape too) */
	std::vector<Logical> dense;
	for (const Rec &r : s.recs) {
		if (used.count(r.name) || logical_at.count(r.name)) continue;
		Logical l;
		l.name = r.name;
		l.layout = "dense";
		l.shape = r.shape;
		l.parts = { { "tensor", r.name } };
		dense.push_back(l);
	}
	/* in file order: dense first where they come first is not kept; the logical ones follow the dense in a stable order by name */
	out.insert(out.begin(), dense.begin(), dense.end());
}

/* ---- loading ---- */

namespace {

struct Ld : Builder {
	using Builder::Builder;
	std::map<std::string, FileMap *> maps;
	~Ld() { for (auto &m : maps) map_release(m.second); }

	FileMap *file(const std::string &path)
	{
		auto it = maps.find(path);
		if (it != maps.end()) return it->second;
		FileMap *m = map_file(path);
		if (!m) raise(SK_E_IO, "Cannot read '%s'", path.c_str());
		return maps[path] = m;
	}

	Ref constant(ConstTensor *c, const char *path = nullptr, uint64_t off = 0)
	{
		sk_expr *e = nullptr;
		sk_status st = path ? sk_constant_file(ctx, &c->m, path, off, &e) : sk_constant(ctx, &c->m, &e);
		if (st != SK_OK) { const_deleter(&c->m); raise_last(); }
		return Ref(e);
	}

	/* a tensor of the file as stored: a view of the mapping where it can be, else bytes of its own */
	Ref stored(const Rec &r, int as_dtype = -1, const std::vector<int64_t> *as_shape = nullptr)
	{
		int dt = as_dtype >= 0 ? as_dtype : r.dtype;
		const std::vector<int64_t> &shape = as_shape ? *as_shape : r.shape;
		if (dt < 0) raise(SK_E_TYPE, "The tensor '%s' has the dtype %s, which libskein does not read", r.name.c_str(), r.fdtype.c_str());
		uint64_t need = bytes_of(dt, elems(shape));
		if (need > (r.method ? r.usize - r.hdr : r.len)) raise(SK_E_IO, "The tensor '%s' has fewer bytes than its shape needs", r.name.c_str());
		ConstTensor *c = const_new(dt, shape);
		FileMap *m = file(r.file);
		size_t esz = desc(dt).size;
		/* a view only where the elements are aligned (an uncompressed .npz member can start at any byte); else a copy */
		if (r.method == 0 && !r.swap && !r.fortran && (esz <= 1 || (uintptr_t)(m->base + r.off) % esz == 0)) {
			m->rc.fetch_add(1);
			c->map = m;
			c->m.dl_tensor.data = m->base;
			c->m.dl_tensor.byte_offset = r.off;
			return constant(c, r.file.c_str(), r.off);
		}
		std::vector<uint8_t> raw;
		const uint8_t *src = m->base + r.off;
		if (r.method == 8) {
			raw.resize((size_t)r.usize);
			std::string err;
			if (!zip::inflate(m->base + r.off, (size_t)r.len, raw.data(), raw.size(), err)) { const_deleter(&c->m); raise(SK_E_IO, "'%s': the member '%s': %s", r.file.c_str(), r.name.c_str(), err.c_str()); }
			if (zip::crc32(0, raw.data(), raw.size()) != r.crc) { const_deleter(&c->m); raise(SK_E_IO, "'%s': the member '%s' fails its CRC check", r.file.c_str(), r.name.c_str()); }
			src = raw.data() + r.hdr;
		}
		c->own = (uint8_t *)malloc(need ? need : 1);
		c->m.dl_tensor.data = c->own;
		memcpy(c->own, src, need);
		size_t es = desc(dt).size;
		if (r.swap) {
			size_t part = desc(dt).kind == K_COMPLEX ? es / 2 : es;
			for (uint64_t k = 0; k + part <= need; k += part) std::reverse(c->own + k, c->own + k + part);
		}
		if (r.fortran && shape.size() > 1) {   /* column-major: element (i0, i1, ...) at sum i_k * prod(d_0 .. d_k-1) */
			if (!es) { const_deleter(&c->m); raise(SK_E_TYPE, "'%s': a Fortran-ordered array of a packed dtype", r.name.c_str()); }
			std::vector<uint8_t> f(c->own, c->own + need);
			int nd = (int)shape.size();
			std::vector<int64_t> idx(nd, 0), fst(nd);
			int64_t acc = 1;
			for (int k = 0; k < nd; k++) { fst[k] = acc; acc *= shape[k]; }
			int64_t n = elems(shape);
			for (int64_t i = 0; i < n; i++) {
				int64_t fo = 0;
				for (int k = 0; k < nd; k++) fo += idx[k] * fst[k];
				memcpy(c->own + i * es, f.data() + fo * es, es);
				for (int k = nd - 1; k >= 0; k--) { if (++idx[k] < shape[k]) break; idx[k] = 0; }
			}
		}
		return constant(c);
	}

	/* a host tensor made here */
	Ref owned(int dt, const std::vector<int64_t> &shape, std::vector<uint8_t> &&bytes)
	{
		ConstTensor *c = const_new(dt, shape);
		c->own = (uint8_t *)malloc(bytes.empty() ? 1 : bytes.size());
		memcpy(c->own, bytes.data(), bytes.size());
		c->m.dl_tensor.data = c->own;
		return constant(c);
	}

	Ref i64(const std::vector<int64_t> &v)
	{
		std::vector<uint8_t> b(v.size() * 8);
		memcpy(b.data(), v.data(), b.size());
		return owned(SK_INT64, { (int64_t)v.size() }, std::move(b));
	}
};

/* the values of a small stored tensor as doubles */
std::vector<double> values(Ld &ld, const Rec &r)
{
	int64_t n = elems(r.shape);
	std::vector<double> v((size_t)n);
	FileMap *m = ld.file(r.file);
	if (r.dtype < 0 || r.method) raise(SK_E_TYPE, "'%s' cannot be read as a scale", r.name.c_str());
	if (n) sk_convert((sk_dtype)r.dtype, m->base + r.off, 1, SK_FLOAT64, v.data(), 1, n);
	return v;
}
std::vector<int64_t> ivalues(Ld &ld, const Rec &r)
{
	int64_t n = elems(r.shape);
	std::vector<int64_t> v((size_t)n);
	FileMap *m = ld.file(r.file);
	if (r.dtype < 0 || r.method) raise(SK_E_TYPE, "'%s' cannot be read as integers", r.name.c_str());
	if (n) sk_convert((sk_dtype)r.dtype, m->base + r.off, 1, SK_INT64, v.data(), 1, n);
	return v;
}

uint16_t f16(double x) { uint16_t h; sk_convert(SK_FLOAT64, &x, 1, SK_FLOAT16, &h, 1, 1); return h; }
double from_f16(uint16_t h) { double d; sk_convert(SK_FLOAT16, &h, 1, SK_FLOAT64, &d, 1, 1); return d; }

/* An integer-coded weight of R rows and C columns: code(r, c) (unsigned), its group gi(c), scale(r, g), zero(r, g) in code units (the value is
 * (code - zero) * scale) and an optional bias(r, g) (MLX: code * scale + bias). Converted to Q4_0 (zero 8, no bias), Q4_1 (4 bits) or Q8_0 (8 bits, zero
 * 128, no bias) when the groups are whole blocks of 32 columns, else its dequantisation as an expression. */
struct IntW {
	int64_t R, C;
	int bits;
	std::function<unsigned(int64_t, int64_t)> code;
	std::vector<int64_t> gi;   /* per column */
	int64_t G;
	std::vector<double> scale, zero, bias;   /* [R, G]; zero / bias empty: none */
	double zero_const = 0;
	bool exact = true;
};

static bool blocks_uniform(const IntW &w)
{
	if (w.C % 32) return false;
	for (int64_t c = 0; c < w.C; c += 32) for (int64_t k = 1; k < 32; k++) if (w.gi[c + k] != w.gi[c]) return false;
	return true;
}

Ref emit_int(Ld &ld, IntW &w, bool convert, std::string &target, bool &exact)
{
	auto Z = [&](int64_t r, int64_t g) { return w.zero.empty() ? w.zero_const : w.zero[r * w.G + g]; };
	bool sym = w.bias.empty();
	for (int64_t r = 0; sym && r < w.R; r++) for (int64_t g = 0; g < w.G; g++) if (Z(r, g) != (w.bits == 4 ? 8 : 128)) { sym = false; break; }
	if (convert && blocks_uniform(w) && (w.bits == 4 || (w.bits == 8 && sym))) {
		int dt = w.bits == 8 ? SK_Q8_0 : sym ? SK_Q4_0 : SK_Q4_1;
		int64_t nb = w.C / 32;
		size_t bb = desc(dt).block_bytes;
		std::vector<uint8_t> out((size_t)(w.R * nb * bb));
		exact = true;
		/* (round 100) the rows in parallel: an 8B AutoAWQ checkpoint took 6 minutes of one core here (two calls of code() a weight, reading a
		 * column-major qweight); each row's blocks are its own */
		unsigned nt = std::max(1u, std::min(32u, host_threads()));   /* (cleanup round 1: the cores the process may run on) */
		if (w.R * w.C < (1 << 22)) nt = 1;
		std::vector<char> rough(nt, 0);
		auto rows = [&](unsigned t, int64_t r0, int64_t r1) {
		for (int64_t r = r0; r < r1; r++) {
			for (int64_t b = 0; b < nb; b++) {
				uint8_t *o = out.data() + (r * nb + b) * bb;
				int64_t g = w.gi[b * 32];
				double s = w.scale[r * w.G + g];
				uint16_t d = f16(s);
				if (from_f16(d) != s) rough[t] = 1;
				o[0] = (uint8_t)d; o[1] = (uint8_t)(d >> 8);
				if (dt == SK_Q8_0) {
					for (int k = 0; k < 32; k++) o[2 + k] = (uint8_t)(int8_t)((int)w.code(r, b * 32 + k) - 128);
					continue;
				}
				int base = 2;
				if (dt == SK_Q4_1) {   /* value q * d + m: m = bias, or -zero * scale */
					double mv = w.bias.empty() ? -Z(r, g) * s : w.bias[r * w.G + g];
					uint16_t m = f16(mv);
					if (from_f16(m) != mv) rough[t] = 1;
					o[2] = (uint8_t)m; o[3] = (uint8_t)(m >> 8);
					base = 4;
				}
				for (int k = 0; k < 16; k++) o[base + k] = (uint8_t)((w.code(r, b * 32 + k) & 15) | (w.code(r, b * 32 + k + 16) & 15) << 4);
			}
		}
		};
		std::vector<std::thread> th;
		int64_t per = (w.R + nt - 1) / nt;
		for (unsigned t = 1; t < nt && t * per < w.R; t++) th.emplace_back(rows, t, t * per, std::min(w.R, (t + 1) * per));
		rows(0, 0, std::min(w.R, per));
		for (auto &x : th) x.join();
		for (char c : rough) if (c) exact = false;
		target = sk_dtype_name((sk_dtype)dt);
		return ld.owned(dt, { w.R, w.C }, std::move(out));
	}
	/* the dequantisation: the codes as UInt4 or UInt8 [R, C], the scales (zeros, biases) [R, G] gathered along the columns by group */
	target = "";
	exact = true;
	int cdt = w.bits <= 2 ? SK_UINT2 : w.bits <= 4 ? SK_UINT4 : SK_UINT8;
	uint64_t rowb = bytes_of(cdt, w.C);
	std::vector<uint8_t> codes((size_t)(rowb * w.R), 0);
	for (int64_t r = 0; r < w.R; r++) {
		uint8_t *row = codes.data() + r * rowb;
		for (int64_t c = 0; c < w.C; c++) {
			unsigned v = w.code(r, c);
			if (cdt == SK_UINT8) row[c] = (uint8_t)v;
			else { int b = desc(cdt).bits; uint64_t bit = (uint64_t)c * b; row[bit >> 3] |= (uint8_t)(v << (bit & 7)); }
		}
	}
	auto mat = [&](const std::vector<double> &v) {
		std::vector<uint8_t> b(v.size() * 4);
		for (size_t i = 0; i < v.size(); i++) { float f = (float)v[i]; memcpy(&b[i * 4], &f, 4); }
		return ld.take(ld.owned(SK_FLOAT32, { w.R, w.G }, std::move(b)), ld.i64(w.gi), 1);
	};
	Ref q = ld.cast(ld.owned(cdt, { w.R, w.C }, std::move(codes)), SK_FLOAT32);
	Ref s = mat(w.scale);
	if (!w.bias.empty()) return ld.add(ld.mul(q, s), mat(w.bias));
	if (!w.zero.empty()) return ld.mul(ld.sub(q, mat(w.zero)), s);
	return ld.mul(ld.sub(q, w.zero_const), s);
}

/* a 32-bit word of a packed Int32 tensor (little endian) */
inline uint32_t word(const uint8_t *base, int64_t i) { const uint8_t *p = base + i * 4; return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

/* the column index of each group of `group` columns (or of a g_idx) */
std::vector<int64_t> groups_of(int64_t C, int64_t group, int64_t G, const std::vector<int64_t> *gidx)
{
	std::vector<int64_t> gi((size_t)C);
	for (int64_t c = 0; c < C; c++) {
		int64_t g = gidx ? (*gidx)[c] : group > 0 ? c / group : 0;
		if (g < 0 || g >= G) raise(SK_E_VALUE, "A group index is out of range");
		gi[c] = g;
	}
	return gi;
}

/* an FP scale [a, b] (block or group or channel or tensor) expanded to [R, C] and multiplied with the weight */
Ref scaled(Ld &ld, const Ref &w, const Rec &sr, int64_t R, int64_t C, bool divide = false, const Ref *global = nullptr, bool global_divides = false, int64_t bh = 0, int64_t bw = 0)
{
	Ref s = ld.stored(sr);
	if (dtype(s) != SK_FLOAT32) s = ld.cast(s, SK_FLOAT32);
	Ref x = dtype(w) == SK_FLOAT32 ? w : ld.cast(w, SK_FLOAT32);
	int64_t a = 1, b = 1;
	if (sr.shape.size() == 2) { a = sr.shape[0]; b = sr.shape[1]; }
	else if (sr.shape.size() == 1) { a = sr.shape[0] == R ? R : 1; b = sr.shape[0] == R ? 1 : sr.shape[0]; }
	else if (sr.shape.size() > 2) raise(SK_E_SHAPE, "The scale '%s' has more than two dimensions", sr.name.c_str());
	if (elems(sr.shape) == 1) s = ld.reshape(s, Items{});
	else {
		s = ld.reshape(s, Items{ a, b });
		if (a != 1 && a != R) { std::vector<int64_t> ri((size_t)R); if (bh <= 0) bh = (R + a - 1) / a; if ((R + bh - 1) / bh != a) raise(SK_E_SHAPE, "The scale '%s' has %" PRId64 " rows of blocks for %" PRId64 " rows", sr.name.c_str(), a, R); for (int64_t r = 0; r < R; r++) ri[r] = r / bh; s = ld.take(s, ld.i64(ri), 0); }
		if (b != 1 && b != C) { std::vector<int64_t> ci((size_t)C); if (bw <= 0) bw = (C + b - 1) / b; if ((C + bw - 1) / bw != b) raise(SK_E_SHAPE, "The scale '%s' has %" PRId64 " columns of blocks for %" PRId64 " columns", sr.name.c_str(), b, C); for (int64_t c = 0; c < C; c++) ci[c] = c / bw; s = ld.take(s, ld.i64(ci), 1); }
	}
	if (global) s = global_divides ? ld.div(s, *global) : ld.mul(s, *global);
	return divide ? ld.div(x, s) : ld.mul(x, s);
}

/* MXFP4 / NVFP4 from FP4 elements packed two to a byte (element 2k the low nibble of byte k) and their scales */
Ref emit_fp4(Ld &ld, const Logical &l, const Source &src, bool convert, std::string &target, bool &exact)
{
	const Rec &pr = src.recs[src.by_name.at(l.parts.at("packed"))], &sr = src.recs[src.by_name.at(l.parts.at("scale"))];
	FileMap *m = ld.file(pr.file);
	const uint8_t *pk = m->base + pr.off, *sc = ld.file(sr.file)->base + sr.off;
	int64_t C = l.shape.back(), R = elems(l.shape) / (C ? C : 1);
	bool nv = l.layout == "nvfp4";
	int gs = nv ? 16 : 32;
	if (pr.method || sr.method || pr.len < (uint64_t)(R * C / 2) || (int64_t)elems(sr.shape) < R * (C / gs)) raise(SK_E_IO, "'%s': the packed elements or scales are too short", l.name.c_str());
	Ref global;
	if (l.parts.count("global")) {
		const Rec &g = src.recs[src.by_name.at(l.parts.at("global"))];
		global = ld.stored(g);
		if (dtype(global) != SK_FLOAT32) global = ld.cast(global, SK_FLOAT32);
		global = ld.reshape(global, Items{});
	}
	bool ok = convert && C % (nv ? 64 : 32) == 0 && (!nv || sr.dtype == SK_FLOAT8_E4M3FN) && (nv || sr.dtype == SK_UINT8 || sr.dtype == SK_FLOAT8_E8M0FNU);
	for (int64_t i = 0; ok && nv && i < R * (C / 16); i++) if (sc[i] & 0x80 || sc[i] == 0x7F) ok = false;   /* (a negative or NaN scale: no UE4M3 for it) */
	if (ok) {
		int dt = nv ? SK_NVFP4 : SK_MXFP4;
		int be = desc(dt).block, bb = desc(dt).block_bytes;
		int64_t nb = C / be;
		std::vector<uint8_t> out((size_t)(R * nb * bb));
		auto el = [&](int64_t r, int64_t c) { uint8_t b = pk[(r * C + c) / 2]; return (c & 1) ? b >> 4 : b & 15; };
		for (int64_t r = 0; r < R; r++) for (int64_t b = 0; b < nb; b++) {
			uint8_t *o = out.data() + (r * nb + b) * bb;
			if (!nv) {
				o[0] = sc[r * (C / 32) + b];
				for (int k = 0; k < 16; k++) o[1 + k] = (uint8_t)(el(r, b * 32 + k) | el(r, b * 32 + k + 16) << 4);
			} else {
				for (int s = 0; s < 4; s++) {
					o[s] = sc[r * (C / 16) + b * 4 + s];
					for (int k = 0; k < 8; k++) o[4 + s * 8 + k] = (uint8_t)(el(r, b * 64 + s * 16 + k) | el(r, b * 64 + s * 16 + k + 8) << 4);
				}
			}
		}
		target = sk_dtype_name((sk_dtype)dt);
		exact = true;
		Ref q = ld.owned(dt, l.shape, std::move(out));
		if (!global) return q;
		return l.global_divides ? ld.div(ld.cast(q, SK_FLOAT32), global) : ld.mul(ld.cast(q, SK_FLOAT32), global);
	}
	/* the dequantisation: the elements as Float4E2M1FN (the same bytes), times the scales */
	target = "";
	exact = true;
	std::vector<int64_t> s2 = { R, C };
	Ref q = ld.stored(pr, SK_FLOAT4_E2M1FN, &s2);
	Rec sr2 = sr;
	sr2.shape = { R, C / gs };
	if (!nv && sr.dtype == SK_UINT8) sr2.dtype = SK_FLOAT8_E8M0FNU;   /* E8M0 exponents */
	Ref w = scaled(ld, q, sr2, R, C, false, global ? &global : nullptr, l.global_divides);
	return l.shape.size() == 2 ? w : ld.reshape(w, [&] { Items it; for (int64_t d : l.shape) it.push_back(d); return it; }());
}

Ref emit(Ld &ld, const Source &src, const Logical &l, bool convert, std::string &target, bool &exact)
{
	auto R_ = [&](const char *role) -> const Rec & { return src.recs[src.by_name.at(l.parts.at(role))]; };
	target = "";
	exact = true;
	if (l.layout == "dense") return ld.stored(R_("tensor"));
	if (l.layout == "mxfp4" || l.layout == "nvfp4") return emit_fp4(ld, l, src, convert, target, exact);
	if (l.layout == "fp8") {
		const Rec &w = R_("weight"), &s = R_("scale");
		if (w.shape.size() != 2) raise(SK_E_SHAPE, "'%s': an FP8 weight of %zu dimensions", l.name.c_str(), w.shape.size());
		return scaled(ld, ld.stored(w), s, w.shape[0], w.shape[1], false, nullptr, false, l.block_r, l.block_c);
	}
	IntW w;
	w.R = l.shape[0]; w.C = l.shape[1]; w.bits = l.bits;
	if (w.bits != 2 && w.bits != 4 && w.bits != 8) raise(SK_E_UNSUPPORTED, "'%s': %d-bit weights (%s) are not read; 2, 4 and 8 bits are", l.name.c_str(), w.bits, l.layout.c_str());
	unsigned mask = (1u << w.bits) - 1, pf = 32 / w.bits;
	if (l.layout == "awq" || l.layout == "gptq") {
		const Rec &qw = R_("qweight"), &qz = R_("qzeros"), &sc = R_("scales");
		const uint8_t *q = ld.file(qw.file)->base + qw.off, *z = ld.file(qz.file)->base + qz.off;
		w.G = sc.shape[0];
		std::vector<double> s = values(ld, sc);   /* [G, out] */
		w.scale.resize((size_t)(w.R * w.G));
		w.zero.resize(w.scale.size());
		int64_t zcols = qz.shape[1];
		static const int AWQ4[8] = { 0, 4, 1, 5, 2, 6, 3, 7 }, AWQ8[4] = { 0, 2, 1, 3 };   /* the nibble that holds element j of a word (AutoAWQ's reverse order) */
		bool awq = l.layout == "awq";
		auto zat = [&](int64_t g, int64_t o) {   /* the zero point of group g, output o */
			uint32_t v = word(z, g * zcols + o / pf);
			int k = (int)(o % pf);
			int slot = awq ? (w.bits == 4 ? AWQ4[k] : w.bits == 8 ? AWQ8[k] : k) : k;
			return (double)((v >> (slot * w.bits)) & mask) + (l.zero_minus_one ? 1 : 0);
		};
		for (int64_t o = 0; o < w.R; o++) for (int64_t g = 0; g < w.G; g++) { w.scale[o * w.G + g] = s[g * w.R + o]; w.zero[o * w.G + g] = zat(g, o); }
		int64_t qcols = qw.shape[1];
		if (awq) w.code = [=](int64_t o, int64_t i) { int k = (int)(o % pf); int slot = w.bits == 4 ? AWQ4[k] : w.bits == 8 ? AWQ8[k] : k; return (word(q, i * qcols + o / pf) >> (slot * w.bits)) & mask; };
		else w.code = [=](int64_t o, int64_t i) { return (word(q, (i / pf) * qcols + o) >> ((i % pf) * w.bits)) & mask; };
		std::vector<int64_t> gidx;
		bool have_g = l.parts.count("g_idx") > 0;
		if (have_g) gidx = ivalues(ld, R_("g_idx"));
		if (have_g && (int64_t)gidx.size() != w.C) raise(SK_E_SHAPE, "'%s': g_idx has %zu entries for %" PRId64 " columns", l.name.c_str(), gidx.size(), w.C);
		w.gi = groups_of(w.C, w.G ? w.C / w.G : w.C, w.G, have_g ? &gidx : nullptr);
	} else if (l.layout == "compressed-tensors" || l.layout == "int8") {
		const Rec &sc = R_("scale");
		std::vector<double> s = values(ld, sc);
		w.G = sc.shape.size() == 2 ? sc.shape[1] : 1;
		if ((int64_t)s.size() == 1) { w.scale.assign((size_t)w.R, s[0]); }
		else if ((int64_t)s.size() == w.R * w.G) w.scale = s;
		else raise(SK_E_SHAPE, "'%s': the scale has %zu elements for %" PRId64 " rows", l.name.c_str(), s.size(), w.R);
		unsigned off = 1u << (w.bits - 1);   /* the codes are stored as unsigned: q + 2^(bits-1) */
		if (l.layout == "int8") {
			const Rec &qr = R_("weight");
			if (qr.method || qr.dtype != SK_INT8) raise(SK_E_TYPE, "'%s': an int8 weight that is not Int8", l.name.c_str());
			const uint8_t *q = ld.file(qr.file)->base + qr.off;
			int64_t C = w.C;
			w.bits = 8; off = 128;
			w.code = [=](int64_t r, int64_t c) { return (unsigned)((int)(int8_t)q[r * C + c] + 128); };
		} else {
			const Rec &pr = R_("packed");
			const uint8_t *q = ld.file(pr.file)->base + pr.off;
			int64_t wc = pr.shape[1];
			w.code = [=](int64_t r, int64_t c) { return (word(q, r * wc + c / pf) >> ((c % pf) * w.bits)) & mask; };
		}
		if (l.parts.count("zero")) {   /* signed zero points: packed along the rows (Int32) for pack-quantized, else as they are */
			const Rec &zr = R_("zero");
			w.zero.resize((size_t)(w.R * w.G));
			if (zr.dtype == SK_INT32 && l.layout == "compressed-tensors") {
				const uint8_t *z = ld.file(zr.file)->base + zr.off;
				for (int64_t r = 0; r < w.R; r++) for (int64_t g = 0; g < w.G; g++) {
					uint32_t v = word(z, (r / pf) * w.G + g);
					w.zero[r * w.G + g] = (double)((v >> ((r % pf) * w.bits)) & mask);   /* (stored + offset: in code units already) */
				}
			} else {
				std::vector<double> zv = values(ld, zr);
				for (int64_t r = 0; r < w.R; r++) for (int64_t g = 0; g < w.G; g++) w.zero[r * w.G + g] = (zv.size() == 1 ? zv[0] : zv[r * w.G + g]) + off;
			}
		} else w.zero_const = off;
		std::vector<int64_t> gidx;
		bool have_g = l.parts.count("g_idx") > 0;
		if (have_g) gidx = ivalues(ld, R_("g_idx"));
		w.gi = groups_of(w.C, w.G ? w.C / w.G : w.C, w.G, have_g ? &gidx : nullptr);
	} else if (l.layout == "mlx") {
		const Rec &pr = R_("packed"), &sc = R_("scale"), &bi = R_("bias");
		if (pr.shape.size() != 2) raise(SK_E_SHAPE, "'%s': an MLX weight of %zu dimensions (two are read)", l.name.c_str(), pr.shape.size());
		const uint8_t *q = ld.file(pr.file)->base + pr.off;
		int64_t wc = pr.shape[1];
		w.G = sc.shape.back();
		w.scale = values(ld, sc);
		w.bias = values(ld, bi);
		w.code = [=](int64_t r, int64_t c) { return (word(q, r * wc + c / pf) >> ((c % pf) * w.bits)) & mask; };
		w.gi = groups_of(w.C, l.group, w.G, nullptr);
	} else raise(SK_E_INTERNAL, "unknown layout %s", l.layout.c_str());
	return emit_int(ld, w, convert, target, exact);
}

} // namespace

/* ---- the cache of opened sources: a sharded checkpoint read one tensor at a time parses its headers once ---- */

static std::mutex cache_mu;
static std::vector<std::pair<std::string, std::shared_ptr<Source>>> cache;

/* what a file is now: its size, inode, times, and a hash of its first and last 64 KiB (a file rewritten in place within the clock's tick, with the same
 * size, has other bytes: its header is read again); a directory: that of each of its files */
static std::string cache_key(const std::string &path)
{
	struct stat st;
	char buf[160];
	if (stat(path.c_str(), &st) != 0) return "";
	if (S_ISDIR(st.st_mode)) {
		std::vector<std::string> names;
		if (DIR *d = opendir(path.c_str())) {
			while (struct dirent *e = readdir(d)) if (ends_with(e->d_name, ".safetensors") || ends_with(e->d_name, ".json")) names.push_back(e->d_name);
			closedir(d);
		}
		std::sort(names.begin(), names.end());
		std::string k = path + "/";
		for (const std::string &n : names) k += "|" + cache_key(path + "/" + n);
		return k;
	}
#ifdef __APPLE__
	const struct timespec &mt = st.st_mtimespec;   /* (macOS names it so; POSIX: st_mtim) */
#else
	const struct timespec &mt = st.st_mtim;
#endif
	size_t h = 0;
	if (FILE *f = fopen(path.c_str(), "rb")) {
		std::string b(65536, '\0');
		size_t n = fread(&b[0], 1, b.size(), f);
		h = std::hash<std::string>()(b.substr(0, n));
		if ((uint64_t)st.st_size > b.size() && fseeko(f, st.st_size > (off_t)b.size() * 2 ? st.st_size - (off_t)b.size() : (off_t)b.size(), SEEK_SET) == 0) {
			n = fread(&b[0], 1, b.size(), f);
			h ^= std::hash<std::string>()(b.substr(0, n)) * 31;
		}
		fclose(f);
	}
	snprintf(buf, sizeof buf, "|%lld|%llu|%lld|%lld|%zx", (long long)st.st_size, (unsigned long long)st.st_ino, (long long)mt.tv_sec, (long long)mt.tv_nsec, h);
	return path + buf;
}

std::shared_ptr<Source> source(const std::string &path, std::string &err)
{
	std::string key = cache_key(path);
	{
		std::lock_guard<std::mutex> g(cache_mu);
		for (auto &e : cache) if (e.first == key) return e.second;
	}
	auto s = std::make_shared<Source>();
	if (!open_source(path, *s, err)) return nullptr;
	detect(*s, s->logical);
	std::lock_guard<std::mutex> g(cache_mu);
	cache.insert(cache.begin(), { key, s });
	if (cache.size() > 4) cache.pop_back();
	return s;
}

bool load(sk_context *ctx, const Source &src, const std::vector<std::string> *names, bool convert, std::vector<std::pair<std::string, sk_expr *>> &out)
{
	Ld ld(ctx);
	std::map<std::string, const Logical *> by;
	for (const Logical &l : src.logical) by[l.name] = &l;
	try {
		std::vector<const Logical *> want;
		if (names) {
			for (const std::string &n : *names) {
				auto it = by.find(n);
				if (it == by.end()) raise(SK_E_VALUE, "No tensor '%s' in '%s'", n.c_str(), src.path.c_str());
				want.push_back(it->second);
			}
		} else for (const Logical &l : src.logical) want.push_back(&l);
		for (const Logical *l : want) {
			std::string target;
			bool exact;
			Ref r = emit(ld, src, *l, convert, target, exact);
			out.push_back({ l->name, r.p });
			r.p = nullptr;
		}
		return true;
	} catch (const Fail &f) {
		for (auto &o : out) sk_expr_release(o.second);
		out.clear();
		fail(f.st, "%s", f.msg.c_str());
		return false;
	}
}

static std::string stored_json(const Rec &r)
{
	return ",\"dtype\":" + jstr(r.dtype >= 0 ? sk_dtype_name((sk_dtype)r.dtype) : r.fdtype) + ",\"file\":" + jstr(r.file) + ",\"offset\":" + std::to_string(r.off) +
		",\"length\":" + std::to_string(r.len) + ",\"compressed\":" + (r.method ? "true" : "false") + ",\"mapped\":" + (!r.method && !r.swap && !r.fortran && (r.dtype < 0 || desc(r.dtype).size <= 1 || r.off % desc(r.dtype).size == 0) ? "true" : "false");
}

/* the JSON of tensors_info(): a logical tensor's dtype is what load() gives (the block format it converts to, or float32 for a dequantisation) */
std::string info_json(sk_context *ctx, const Source &src)
{
	std::string o = "{\"format\":" + jstr(src.format) + ",\"path\":" + jstr(src.path) + ",\"metadata\":{";
	bool first = true;
	for (auto &f : src.metadata) {
		o += (first ? "" : ",") + jstr(f.first) + ":{";
		first = false;
		bool f2 = true;
		for (auto &kv : f.second) { o += (f2 ? "" : ",") + jstr(kv.first) + ":" + jstr(kv.second); f2 = false; }
		o += "}";
	}
	o += "},\"tensors\":{";
	first = true;
	for (const Logical &l : src.logical) {
		o += (first ? "" : ",") + jstr(l.name) + ":{\"layout\":" + jstr(l.layout) + ",\"shape\":" + jints(l.shape);
		first = false;
		if (l.layout == "dense") o += stored_json(src.recs[src.by_name.at(l.parts.at("tensor"))]);
		else {
			/* what the conversion gives, decided without reading the data where the layout says it (the zero points decide Q4_0 or Q4_1) */
			o += ",\"parts\":{";
			bool f2 = true;
			for (auto &p : l.parts) { o += (f2 ? "" : ",") + jstr(p.first) + ":" + jstr(p.second); f2 = false; }
			o += "},\"bits\":" + std::to_string(l.bits) + ",\"group_size\":" + std::to_string(l.group);
		}
		o += "}";
	}
	o += "},\"stored\":{";   /* every tensor as stored (the parts of the layouts too) */
	first = true;
	for (const Rec &r : src.recs) { o += (first ? "" : ",") + jstr(r.name) + ":{\"shape\":" + jints(r.shape) + stored_json(r) + "}"; first = false; }
	(void)ctx;
	return o + "}}";
}

} // namespace tf
} // namespace sk

/* ---- writing ---- */

namespace sk {
namespace tf {

static const uint8_t *bytes(const Out &o) { return (const uint8_t *)o.t->dl_tensor.data + o.t->dl_tensor.byte_offset; }
static uint64_t nbytes(const Out &o) { return bytes_of(o.dtype, elems(o.shape)); }

static bool put(FILE *f, const void *p, size_t n) { return !n || fwrite(p, 1, n, f) == n; }

bool write_npy(const std::string &path, const Out &o)
{
	if (!npy_descr(o.dtype)) { fail(SK_E_TYPE, "save(): '%s' is %s, which .npy has no dtype for (save it as safetensors, or cast it)", o.name.c_str(), dtname(o.dtype)); return false; }
	std::string h = npy_header_bytes(o.dtype, o.shape);
	FILE *f = fopen(path.c_str(), "wb");
	if (!f) { fail(SK_E_IO, "save(): cannot open '%s' for writing", path.c_str()); return false; }
	bool ok = put(f, h.data(), h.size()) && put(f, bytes(o), nbytes(o));
	if (fclose(f) != 0) ok = false;
	if (!ok) fail(SK_E_IO, "save(): could not write '%s'", path.c_str());
	return ok;
}

bool write_npz(const std::string &path, const std::vector<Out> &v, bool compress)
{
	for (const Out &o : v) if (!npy_descr(o.dtype)) { fail(SK_E_TYPE, "save(): '%s' is %s, which .npy has no dtype for (save it as safetensors, or cast it)", o.name.c_str(), dtname(o.dtype)); return false; }
	zip::Writer w;
	w.f = fopen(path.c_str(), "wb");
	if (!w.f) { fail(SK_E_IO, "save(): cannot open '%s' for writing", path.c_str()); return false; }
	bool ok = true;
	for (const Out &o : v) {
		std::string h = npy_header_bytes(o.dtype, o.shape);
		std::vector<uint8_t> member(h.begin(), h.end());
		member.insert(member.end(), bytes(o), bytes(o) + nbytes(o));
		if (!(ok = w.add(o.name + ".npy", member.data(), member.size(), compress))) break;
	}
	ok = ok && w.finish();
	if (fclose(w.f) != 0) ok = false;
	if (!ok) fail(SK_E_IO, "save(): could not write '%s'", path.c_str());
	return ok;
}

bool write_safetensors(const std::string &path, const std::vector<Out> &vin, const std::map<std::string, std::string> &metadata, uint64_t max_shard, std::vector<std::string> *files)
{
	std::vector<const Out *> v;
	for (const Out &o : vin) v.push_back(&o);
	std::vector<std::vector<const Out *>> shards(1);
	uint64_t cur = 0, total = 0;
	for (const Out *o : v) {
		uint64_t n = nbytes(*o);
		if (max_shard && cur && cur + n > max_shard) { shards.emplace_back(); cur = 0; }
		shards.back().push_back(o);
		cur += n;
		total += n;
	}
	std::string stem = ends_with(path, ".safetensors") ? path.substr(0, path.size() - 12) : path;
	std::vector<std::string> names;
	std::string idx = "{\"metadata\":{\"total_size\":" + std::to_string(total) + "},\"weight_map\":{";
	bool first_w = true;
	for (size_t k = 0; k < shards.size(); k++) {
		char suffix[64];
		snprintf(suffix, sizeof suffix, "-%05zu-of-%05zu.safetensors", k + 1, shards.size());
		std::string file = shards.size() == 1 ? path : stem + suffix;
		std::string h = "{\"__metadata__\":{";
		std::string skein;   /* tensors of dtypes safetensors has no name for: their bytes as U8, the dtype and shape here */
		bool first = true;
		std::map<std::string, std::string> md = metadata;
		if (!md.count("format")) md["format"] = "pt";
		for (const Out *o : shards[k]) if (!st_name(o->dtype)) skein += (skein.empty() ? "" : ",") + jstr(o->name) + ":{\"dtype\":" + jstr(sk_dtype_name((sk_dtype)o->dtype)) + ",\"shape\":" + jints(o->shape) + "}";
		if (!skein.empty()) md["skein"] = "{\"dtypes\":{" + skein + "}}";
		for (auto &kv : md) { h += (first ? "" : ",") + jstr(kv.first) + ":" + jstr(kv.second); first = false; }
		h += "}";
		/* the header in the order given; the data with the larger elements first (their offsets stay aligned for views of the mapped file) */
		std::vector<const Out *> data = shards[k];
		std::stable_sort(data.begin(), data.end(), [](const Out *a, const Out *b) { return desc(a->dtype).size > desc(b->dtype).size; });
		std::map<const Out *, uint64_t> at;
		uint64_t off = 0;
		for (const Out *o : data) { at[o] = off; off += nbytes(*o); }
		for (const Out *o : shards[k]) {
			uint64_t n = nbytes(*o);
			const char *dn = st_name(o->dtype);
			h += "," + jstr(o->name) + ":{\"dtype\":\"" + (dn ? dn : "U8") + "\",\"shape\":" + (dn ? jints(o->shape) : jints({ (int64_t)n })) +
				",\"data_offsets\":[" + std::to_string(at[o]) + "," + std::to_string(at[o] + n) + "]}";
			idx += (first_w ? "" : ",") + jstr(o->name) + ":" + jstr(base_of(file));
			first_w = false;
		}
		h += "}";
		h += std::string((8 - h.size() % 8) % 8, ' ');
		FILE *f = fopen(file.c_str(), "wb");
		if (!f) { fail(SK_E_IO, "save(): cannot open '%s' for writing", file.c_str()); return false; }
		uint8_t lb[8];
		uint64_t hl = h.size();
		for (int i = 0; i < 8; i++) lb[i] = (uint8_t)(hl >> (8 * i));
		bool ok = put(f, lb, 8) && put(f, h.data(), h.size());
		for (const Out *o : data) ok = ok && put(f, bytes(*o), nbytes(*o));
		if (fclose(f) != 0) ok = false;
		if (!ok) { fail(SK_E_IO, "save(): could not write '%s'", file.c_str()); return false; }
		names.push_back(base_of(file));
	}
	std::string ipath = stem + ".safetensors.index.json";
	if (shards.size() > 1) {
		idx += "}}\n";
		FILE *f = fopen(ipath.c_str(), "wb");
		bool ok = f && put(f, idx.data(), idx.size());
		if (f && fclose(f) != 0) ok = false;
		if (!ok) { fail(SK_E_IO, "save(): could not write '%s'", ipath.c_str()); return false; }
		names.push_back(base_of(ipath));
	} else unlink(ipath.c_str());   /* (no stale index from an earlier sharded save) */
	if (files) *files = names;
	return true;
}

/* sizes as Hugging Face writes them ("5GB", "500MB") or bytes */
uint64_t parse_size(const std::string &s)
{
	char *end;
	double v = strtod(s.c_str(), &end);
	std::string u(end);
	for (char &c : u) c = (char)toupper((unsigned char)c);
	double m = u == "" || u == "B" ? 1 : u == "KB" ? 1e3 : u == "MB" ? 1e6 : u == "GB" ? 1e9 : u == "KIB" ? 1024.0 : u == "MIB" ? 1048576.0 : u == "GIB" ? 1073741824.0 : -1;
	return m < 0 || v < 0 ? 0 : (uint64_t)(v * m);
}

/* the outputs of a graph without inputs as named host tensors, contiguous (copies where they are not); held: release with the deleters */
bool graph_tensors(const sk_graph *g, std::vector<Out> &out, std::vector<DLManagedTensorVersioned *> &held)
{
	const sk_named_expr *ins, *outs;
	size_t ni, no;
	if (sk_graph_inputs(g, &ins, &ni) != SK_OK || sk_graph_outputs(g, &outs, &no) != SK_OK) return false;
	if (ni) { fail(SK_E_VALUE, "save(): the graph has inputs ('%s' ...); tensor files hold values (save a model directory to keep a graph)", ins[0].name); return false; }
	std::vector<DLManagedTensorVersioned *> res(no, nullptr);
	if (no && sk_run_sync(const_cast<sk_graph *>(g), nullptr, 0, nullptr, res.data(), no) != SK_OK) return false;
	for (size_t i = 0; i < no; i++) {
		DLManagedTensorVersioned *t = res[i];
		held.push_back(t);
		Type ty;
		if (!type_of_tensor(t, &ty)) { fail(SK_E_TYPE, "save(): '%s' has a dtype libskein does not know", outs[i].name); return false; }
		bool cont = true;
		if (t->dl_tensor.strides && !is_quant(ty.dtype)) {
			int64_t acc = 1;
			for (int k = t->dl_tensor.ndim - 1; k >= 0; k--) { if (t->dl_tensor.shape[k] > 1 && t->dl_tensor.strides[k] != acc) cont = false; acc *= t->dl_tensor.shape[k]; }
		}
		if (!device_is_host(t->dl_tensor.device)) {
			DLManagedTensorVersioned *h = nullptr;
			if (sk_transfer(g->ctx, t, "cpu", &h) != SK_OK) return false;
			held.push_back(h);
			t = h;
		} else if (!cont) {
			std::vector<int64_t> shape(t->dl_tensor.shape, t->dl_tensor.shape + t->dl_tensor.ndim);
			ConstTensor *c = const_new(ty.dtype, shape);
			size_t n = bytes_of(ty.dtype, elems(shape));
			c->own = (uint8_t *)malloc(n ? n : 1);
			c->m.dl_tensor.data = c->own;
			c->m.flags = 0;
			if (copy_host(&c->m, t, "save()") != SK_OK) { const_deleter(&c->m); return false; }
			held.push_back(&c->m);
			t = &c->m;
		}
		out.push_back({ outs[i].name, t, ty.dtype, std::vector<int64_t>(ty.dims, ty.dims + ty.ndim) });
	}
	return true;
}

static void release_all(std::vector<DLManagedTensorVersioned *> &held) { for (DLManagedTensorVersioned *t : held) if (t && t->deleter) t->deleter(t); held.clear(); }

/* options "key=value" (values JSON or bare words) */
static std::map<std::string, std::string> options(const char *const *o, size_t n)
{
	std::map<std::string, std::string> m;
	for (size_t i = 0; i < n; i++) {
		if (!o[i]) continue;
		char key[128];
		const char *v = skj_option(o[i], key, sizeof key);
		m[key] = v;
	}
	return m;
}

/* a JSON string value without its quotes, or the text as it is */
static std::string unquote(const std::string &v)
{
	if (v.size() >= 2 && v[0] == '"') { Json j; if (j.parse(v.c_str()) && j.v->kind == SKJ_STR) return j.v->str; }
	return v;
}

static bool config_has_graph(const std::string &dir, std::string &cfg)
{
	if (!read_file(dir + "/config.json", cfg)) return false;
	Json j;
	return j.parse(cfg.c_str()) && skj_get(j.v, "skein") && skj_get(skj_get(j.v, "skein"), "graph");
}

} // namespace tf
} // namespace sk

using namespace sk;

extern "C" {

SK_API sk_status sk_load(sk_context *ctx, const char *path, const char *const *options, size_t noptions, sk_graph **out)
{
	if (!ctx || !path || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_load(): NULL argument");
	*out = nullptr;
	auto o = tf::options(options, noptions);
	struct stat st;
	std::string cfg;
	if (stat(path, &st) == 0 && S_ISDIR(st.st_mode) && o["graph"] != "false") {
		if (tf::config_has_graph(path, cfg)) return tf::model_load(ctx, path, cfg, out);
		tf::Json j;   /* (a config.json that is not JSON, or a "skein" section that is not one save() wrote: an error, not the weights alone) */
		std::string cp = std::string(path) + "/config.json";
		if (cfg.empty() && stat(cp.c_str(), &st) == 0) return fail(SK_E_VALUE, "load(): '%s' is empty; 'graph' => false loads the weights only", cp.c_str());
		if (!cfg.empty() && (!j.parse(cfg.c_str()) || j.v->kind != SKJ_OBJ)) return fail(SK_E_VALUE, "load(): '%s' is not a JSON object; 'graph' => false loads the weights only", cp.c_str());
		if (!cfg.empty() && skj_get(j.v, "skein")) return fail(SK_E_VALUE, "load(): '%s/config.json' has a section \"skein\" that is not a saved model's (no graph in it); 'graph' => false loads the weights only", path);
	}
	std::string err;
	tf::too_many_dims = false;
	auto src = tf::source(path, err);
	if (!src) return fail(tf::too_many_dims ? SK_E_VALUE : SK_E_IO, "load(): %s", err.c_str());
	std::vector<std::string> names;
	bool have_names = o.count("names") > 0;
	if (have_names) {
		tf::Json j;
		if (!j.parse(o["names"].c_str()) || j.v->kind != SKJ_ARR) return fail(SK_E_INVALID_ARGUMENT, "load(): the option names is a JSON list of names");
		for (skj *e = j.v->child; e; e = e->next) if (e->kind == SKJ_STR) names.push_back(e->str);
	}
	bool convert = o.count("convert") ? o["convert"] != "false" && o["convert"] != "0" : true;
	std::vector<std::pair<std::string, sk_expr *>> vals;
	if (!tf::load(ctx, *src, have_names ? &names : nullptr, convert, vals)) return last_status();
	std::vector<sk_named_expr> ne;
	for (auto &v : vals) ne.push_back({ v.first.c_str(), v.second });
	sk_status s = sk_graph_create(ctx, ne.data(), ne.size(), nullptr, 0, out);
	for (auto &v : vals) sk_expr_release(v.second);
	return s;
}

SK_API sk_status sk_tensors_info(sk_context *ctx, const char *path, char **json_out)
{
	if (!path || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_tensors_info(): NULL argument");
	std::string err;
	tf::too_many_dims = false;
	auto src = tf::source(path, err);
	if (!src) return fail(tf::too_many_dims ? SK_E_VALUE : SK_E_IO, "tensors_info(): %s", err.c_str());
	std::string j = tf::info_json(ctx, *src);
	*json_out = strdup(j.c_str());
	return SK_OK;
}

SK_API sk_status sk_save(const sk_graph *g, const char *path, const char *const *options, size_t noptions)
{
	if (!g || !path) return fail(SK_E_INVALID_ARGUMENT, "sk_save(): NULL argument");
	auto o = tf::options(options, noptions);
	std::string p = path, fmt = o.count("format") ? tf::unquote(o["format"]) : "";
	if (fmt.empty()) fmt = tf::ends_with(p, ".npy") ? "npy" : tf::ends_with(p, ".npz") ? "npz" : tf::ends_with(p, ".safetensors") ? "safetensors" : "model";
	if (fmt == "model") return tf::model_save(g, p, o);
	std::vector<tf::Out> outs;
	std::vector<DLManagedTensorVersioned *> held;
	bool ok = tf::graph_tensors(g, outs, held);
	if (ok) {
		if (fmt == "npy") {
			if (outs.size() != 1) ok = !fail(SK_E_VALUE, "save(): an .npy file holds one array; the graph has %zu outputs (save an .npz)", outs.size());
			else ok = tf::write_npy(p, outs[0]);
		} else if (fmt == "npz") ok = tf::write_npz(p, outs, o.count("compress") && o["compress"] != "false" && o["compress"] != "0");
		else if (fmt == "safetensors") {
			std::map<std::string, std::string> md;
			if (o.count("metadata")) {
				tf::Json j;
				if (!j.parse(o["metadata"].c_str()) || (j.v->kind != SKJ_OBJ && !(j.v->kind == SKJ_ARR && j.v->n == 0))) ok = !fail(SK_E_INVALID_ARGUMENT, "save(): the option metadata is a JSON object of strings");
				else for (skj *e = j.v->child; e; e = e->next) { char b[64]; md[e->key] = skj_text(e, b, sizeof b); }
			}
			if (ok) ok = tf::write_safetensors(p, outs, md, o.count("max_shard_size") ? tf::parse_size(tf::unquote(o["max_shard_size"])) : 0, nullptr);
		} else ok = !fail(SK_E_INVALID_ARGUMENT, "save(): the format '%s' is not one of npy, npz, safetensors, model", fmt.c_str());
	}
	tf::release_all(held);
	return ok ? SK_OK : last_status();
}

}
