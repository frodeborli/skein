// SPDX-License-Identifier: MIT OR Apache-2.0
/* Tensor files (tensorfile.cpp) and graph serialisation (serial.cpp): internal declarations. */
#pragma once

#include "core.h"
#include "place/json.h"
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sk {
namespace tf {

/* a tensor as a file stores it */
struct Rec {
	std::string name;
	int dtype = -1;              /* libskein's, -1 if it has none */
	std::string fdtype;          /* the file's name of it ("BF16", "<f4") */
	std::vector<int64_t> shape;
	std::string file;
	uint64_t off = 0, len = 0;   /* the data (a deflated .npz member: the compressed member) */
	int method = 0;              /* .npz: 0 stored, 8 deflated */
	uint64_t usize = 0, hdr = 0; /* deflated: the member's size and the length of its .npy header */
	uint32_t crc = 0;
	bool swap = false, fortran = false;
};

/* a tensor as load() gives it: one stored tensor, or the parts of a quantised layout */
struct Logical {
	std::string name;
	std::string layout;          /* dense, awq, gptq, compressed-tensors, int8, fp8, mxfp4, nvfp4, mlx */
	std::vector<int64_t> shape;
	std::map<std::string, std::string> parts;   /* role -> stored tensor */
	int bits = 4;
	int64_t group = 0;
	int64_t block_r = 0, block_c = 0;   /* fp8: the block of a scale (0: the scale's shape says it) */
	bool sym = true, zero_minus_one = false, blocks16 = false, global_divides = false;
};

struct Source {
	std::string path, dir, format, config;   /* config: config.json next to the files, if any */
	std::vector<Rec> recs;
	std::map<std::string, size_t> by_name;
	std::map<std::string, std::map<std::string, std::string>> metadata;   /* safetensors __metadata__ per file */
	std::vector<Logical> logical;
};

struct Json {   /* an owned parsed document */
	skj *v = nullptr;
	Json() = default;
	Json(const Json &) = delete;
	Json &operator=(const Json &) = delete;
	~Json() { skj_free(v); }
	bool parse(const char *s) { skj_free(v); const char *p = s; v = skj_value(&p, 0); if (!v) return false; skj_ws(&p); if (*p) { skj_free(v); v = nullptr; } return v != nullptr; }
};

std::string jstr(const std::string &s);
std::string jints(const std::vector<int64_t> &v);
bool read_file(const std::string &path, std::string &out);
int st_dtype(const char *s);
const char *st_name(int dt);
bool open_source(const std::string &path, Source &s, std::string &err);
bool add_index(Source &s, const std::string &idx, std::string &err);
void detect(const Source &s, std::vector<Logical> &out);
std::shared_ptr<Source> source(const std::string &path, std::string &err);   /* opened and detected, cached */
/* the logical tensors (names: those, else all) as expressions (new references); convert: to block formats where exact or near-exact */
bool load(sk_context *ctx, const Source &src, const std::vector<std::string> *names, bool convert, std::vector<std::pair<std::string, sk_expr *>> &out);
std::string info_json(sk_context *ctx, const Source &src);

/* writing: named host tensors */
struct Out { std::string name; const DLManagedTensorVersioned *t; int dtype; std::vector<int64_t> shape; };
bool write_npy(const std::string &path, const Out &o);
bool write_npz(const std::string &path, const std::vector<Out> &v, bool compress);
/* one file, or shards of at most max_shard bytes with model.safetensors.index.json (max_shard 0: one file). files: the names written */
bool write_safetensors(const std::string &path, const std::vector<Out> &v, const std::map<std::string, std::string> &metadata, uint64_t max_shard, std::vector<std::string> *files);

/* serial.cpp: a model directory (safetensors + config.json with the graph) */
sk_status model_save(const sk_graph *g, const std::string &dir, const std::map<std::string, std::string> &opts);
sk_status model_load(sk_context *ctx, const std::string &dir, const std::string &config, sk_graph **out);

} // namespace tf
} // namespace sk
