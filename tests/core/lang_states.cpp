// SPDX-License-Identifier: MIT OR Apache-2.0
/* lang_states (round 86): a state of a compiled SkeinLang program that is an output equal to its input (`{ s: sum(q), q: q }`, state=q) is kept
 * in the target's memory after the first run, not in host memory: before, the run returned it in host memory and every later run uploaded it
 * again (kflash: q, k and v, 12.6 MB a run). The target: the first ggml device not in host memory (skipped, exit 77, without one).
 * Round 87, first: the same on the reference backend (host memory) with a state of 16384 x 8 x 128 Float32 (64 MB): it was kept pointing into
 * the first run's input, freed when that run ended, and the next run read freed memory (a segmentation fault at this size; stale values at
 * smaller ones). Its sum must be right at every run. */
#include "skein.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void no_delete(DLManagedTensorVersioned *) {}

static int on_reference(int64_t keys)
{
	const int64_t n = keys * 8 * 128;
	std::vector<float> data((size_t)n);
	for (int64_t i = 0; i < n; i++) data[(size_t)i] = (float)(i % 7) - 3.0f;   /* (sum 0 per 7: exact in Float32 partial sums) */
	double want = 0;
	for (int64_t i = 0; i < n; i++) want += data[(size_t)i];
	int64_t shape[3] = { 8, keys, 128 };
	DLManagedTensorVersioned t;
	memset(&t, 0, sizeof t);
	t.version.major = DLPACK_MAJOR_VERSION; t.version.minor = DLPACK_MINOR_VERSION; t.deleter = no_delete;
	t.dl_tensor.data = data.data(); t.dl_tensor.device.device_type = kDLCPU; t.dl_tensor.ndim = 3; t.dl_tensor.shape = shape;
	t.dl_tensor.dtype.code = kDLFloat; t.dl_tensor.dtype.bits = 32; t.dl_tensor.dtype.lanes = 1;
	sk_lang_tensor in[1] = { { "q", &t } };
	const char *src = "skein 1;\n(q) => { s: sum(sum(sum(q, axis: 0), axis: 0), axis: 0), q: q }\n";
	const char *opts[] = { "lower=reference", "state=q" };
	sk_lang_program *prog = nullptr;
	char *json = nullptr;
	if (sk_lang_compile("<lang_states>", src, strlen(src), in, 1, opts, 2, &prog, &json) != SK_OK) { printf("compile: %s\n", sk_last_error()->message); return 1; }
	sk_free_string(json);
	int bad = 0;
	for (int r = 0; r < 3; r++) {
		sk_lang_tensor *out = nullptr;
		size_t nout = 0;
		json = nullptr;
		if (sk_lang_program_run(prog, in, r == 0 ? 1 : 0, &out, &nout, &json) != SK_OK) { printf("run %d: %s\n", r, sk_last_error()->message); return 1; }
		if (r == 0) for (float &x : data) x = 99.0f;   /* (the caller's own memory changes after the first run: the kept state is not it) */
		float s = nout ? *(const float *)out[0].tensor->dl_tensor.data : -1;
		printf("reference, a state of %lld x 8 x 128, run %d: sum %g (want %g)\n", (long long)keys, r, s, want);
		if (s != (float)want) bad++;
		sk_free_string(json);
		sk_lang_free_outputs(out, nout);
	}
	sk_lang_program_free(prog);
	return bad;
}

int main(int argc, char **argv)
{
	/* (a small state too: freed memory that stays mapped, the stale values the big one did not show; ASan's gate runs `lang_states reference`) */
	if (on_reference(4) || on_reference(16384)) return 1;
	if (argc > 1 && !strcmp(argv[1], "reference")) return 0;
	const char *target = nullptr;
	const sk_device_info *info = nullptr;
	size_t n = 0;
	sk_context *ctx = nullptr;
	if (sk_context_create(nullptr, &ctx) != SK_OK) return 1;
	std::vector<std::string> devs;
	if (sk_devices(ctx, &info, &n) == SK_OK) for (size_t i = 0; i < n; i++) if (!info[i].host_accessible) devs.push_back(info[i].name);
	sk_context_release(ctx);
	for (const std::string &d : devs) if (d.rfind("ggml-", 0) == 0) { target = strdup(d.c_str()); break; }
	if (!target) { printf("no ggml device outside host memory: the device part is skipped\n"); return 0; }
	std::vector<float> data(64);
	for (size_t i = 0; i < data.size(); i++) data[i] = (float)i;
	int64_t shape[1] = { 64 };
	DLManagedTensorVersioned t;
	memset(&t, 0, sizeof t);
	t.version.major = DLPACK_MAJOR_VERSION; t.version.minor = DLPACK_MINOR_VERSION; t.deleter = no_delete;
	t.dl_tensor.data = data.data(); t.dl_tensor.device.device_type = kDLCPU; t.dl_tensor.ndim = 1; t.dl_tensor.shape = shape;
	t.dl_tensor.dtype.code = kDLFloat; t.dl_tensor.dtype.bits = 32; t.dl_tensor.dtype.lanes = 1;
	sk_lang_tensor in[1] = { { "q", &t } };
	const char *src = "skein 1;\n(q) => { s: sum(q), q: q }\n";
	std::string lower = std::string("lower=") + target;
	const char *opts[] = { lower.c_str(), "state=q", "explain=true" };
	sk_lang_program *prog = nullptr;
	char *json = nullptr;
	if (sk_lang_compile("<lang_states>", src, strlen(src), in, 1, opts, 3, &prog, &json) != SK_OK) { printf("compile: %s\n", sk_last_error()->message); return 1; }
	sk_free_string(json);
	int bad = 0;
	for (int r = 0; r < 3; r++) {
		sk_lang_tensor *out = nullptr;
		size_t nout = 0;
		json = nullptr;
		if (sk_lang_program_run(prog, in, r == 0 ? 1 : 0, &out, &nout, &json) != SK_OK) { printf("run %d: %s\n", r, sk_last_error()->message); return 1; }
		std::string j = json ? json : "";
		bool dev = j.find("the state 'q' is kept in device memory") != std::string::npos;
		float s = nout ? *(const float *)out[0].tensor->dl_tensor.data : -1;
		printf("run %d on %s: sum %g, the state %s\n", r, target, s, dev ? "in device memory" : "NOT in device memory");
		if (!dev || s != 2016.0f) bad++;
		sk_free_string(json);
		sk_lang_free_outputs(out, nout);
	}
	sk_lang_program_free(prog);
	sk_shutdown();
	return bad ? 1 : 0;
}
